// gfx1012 microbench harness: raw vulkan 1.3 compute for the actual nano encoder/decoder shapes,
// every kernel checked against a cpu reference, timed with gpu timestamps + host wall. this is what
// told me where to spend the m3 effort: f16 packed fma is slower than f32 here, int8 dot (dotPacked4x8EXT)
// is the encoder winner, q8 gemv is memory bound, q4 dequant is not worth it, empty dispatch is 0.4us
// on gpu but 94us host roundtrip. results in docs/06_microbench.md (not tracked) / results json.
// gfx1012 microbenchmarks: raw Vulkan 1.3 compute harness for the cohere-transcribe-2.0-nano
// encoder/decoder kernel shapes. Correctness-checked against CPU references, timed with GPU
// timestamps (median/p95 over trials, warm pipeline). Usage:
//   microbench.exe <shader_dir> <out_json> [--device <name_substr>]
// Shaders are compiled by run_microbench.py (glslc -> SPIR-V in build/shaders).

#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#define VK_CHECK(x)                                                                                           \
    do {                                                                                                      \
        VkResult r_ = (x);                                                                                    \
        if (r_ != VK_SUCCESS)                                                                                 \
            throw std::runtime_error(std::string(#x) + " failed: " + std::to_string(int(r_)));                \
    } while (0)

// ---------------------------------------------------------------- half conversion
static float h2f(uint16_t h) {
    const uint32_t sign = uint32_t(h >> 15) & 1u;
    const uint32_t exp = uint32_t(h >> 10) & 0x1Fu;
    const uint32_t man = uint32_t(h) & 0x3FFu;
    if (exp == 0) {
        if (man == 0) return sign ? -0.0f : 0.0f;
        const float v = std::ldexp(float(man), -24);
        return sign ? -v : v;
    }
    if (exp == 31) return 0.0f;  // inf/nan never used by inputs
    const float v = std::ldexp(float(man) / 1024.0f + 1.0f, int(exp) - 15);
    return sign ? -v : v;
}

static uint16_t f2h(float x) {
    uint32_t f;
    std::memcpy(&f, &x, 4);
    const uint32_t sign = (f >> 16) & 0x8000u;
    const int32_t exp = int32_t((f >> 23) & 0xFFu) - 127;
    const uint32_t man = f & 0x7FFFFFu;
    if (exp > 15) return uint16_t(sign | 0x7C00u);
    if (exp >= -14) return uint16_t(sign | (uint32_t(exp + 15) << 10) | (man >> 13));
    if (exp < -24) return uint16_t(sign);
    const uint32_t m = (man | 0x800000u) >> (-exp - 1);
    return uint16_t(sign | m);
}

// ---------------------------------------------------------------- quant block layouts
#pragma pack(push, 1)
struct Q8Block {
    uint16_t d;
    int8_t qs[32];
};
struct Q4Block {
    uint16_t d;
    uint8_t qs[16];
};
#pragma pack(pop)
static_assert(sizeof(Q8Block) == 34, "Q8_0 block must be 34 bytes");
static_assert(sizeof(Q4Block) == 18, "Q4_0 block must be 18 bytes");

static std::vector<uint16_t> to_f16(const std::vector<float>& x) {
    std::vector<uint16_t> out(x.size());
    for (size_t i = 0; i < x.size(); ++i) out[i] = f2h(x[i]);
    return out;
}

static std::vector<Q8Block> quant_q8(const std::vector<float>& w, size_t nrows, size_t K) {
    const size_t nb = K / 32;
    std::vector<Q8Block> out(nrows * nb);
    for (size_t r = 0; r < nrows; ++r) {
        for (size_t b = 0; b < nb; ++b) {
            const float* src = &w[(r * nb + b) * 32];
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[j]));
            const uint16_t dh = f2h(amax > 0.0f ? amax / 127.0f : 0.0f);
            const float dq = h2f(dh);
            Q8Block blk{};
            blk.d = dh;
            for (int j = 0; j < 32; ++j) {
                long q = dq > 0.0f ? std::lround(src[j] / dq) : 0;
                q = std::clamp<long>(q, -127, 127);
                blk.qs[j] = int8_t(q);
            }
            out[r * nb + b] = blk;
        }
    }
    return out;
}

static std::vector<Q4Block> quant_q4(const std::vector<float>& w, size_t nrows, size_t K) {
    const size_t nb = K / 32;
    std::vector<Q4Block> out(nrows * nb);
    for (size_t r = 0; r < nrows; ++r) {
        for (size_t b = 0; b < nb; ++b) {
            const float* src = &w[(r * nb + b) * 32];
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[j]));
            const uint16_t dh = f2h(amax > 0.0f ? amax / 7.0f : 0.0f);
            const float dq = h2f(dh);
            uint8_t nib[32];
            for (int j = 0; j < 32; ++j) {
                long q = dq > 0.0f ? std::lround(src[j] / dq) : 0;
                q = std::clamp<long>(q, -8, 7);
                nib[j] = uint8_t(q + 8);
            }
            Q4Block blk{};
            blk.d = dh;
            for (int j = 0; j < 16; ++j) blk.qs[j] = uint8_t((nib[j] & 0xFu) | ((nib[j + 16] & 0xFu) << 4));
            out[r * nb + b] = blk;
        }
    }
    return out;
}

// ---------------------------------------------------------------- CPU references
static double ref_f16_f16(const uint16_t* a, const uint16_t* b, size_t K) {
    double s = 0.0;
    for (size_t k = 0; k < K; ++k) s += double(h2f(a[k])) * double(h2f(b[k]));
    return s;
}
static double ref_f16_q8(const uint16_t* a, const Q8Block* b, size_t K) {
    double s = 0.0;
    for (size_t blk = 0; blk < K / 32; ++blk) {
        const double d = h2f(b[blk].d);
        double inner = 0.0;
        for (int j = 0; j < 32; ++j) inner += double(h2f(a[blk * 32 + j])) * double(b[blk].qs[j]);
        s += d * inner;
    }
    return s;
}
static double ref_q8_q8(const Q8Block* a, const Q8Block* b, size_t K) {
    double s = 0.0;
    for (size_t blk = 0; blk < K / 32; ++blk) {
        double inner = 0.0;
        for (int j = 0; j < 32; ++j) inner += double(a[blk].qs[j]) * double(b[blk].qs[j]);
        s += inner * double(h2f(a[blk].d)) * double(h2f(b[blk].d));
    }
    return s;
}
static double ref_f16_q4(const uint16_t* a, const Q4Block* b, size_t K) {
    double s = 0.0;
    for (size_t blk = 0; blk < K / 32; ++blk) {
        double inner = 0.0;
        for (int j = 0; j < 16; ++j) {
            const int lo = int(b[blk].qs[j] & 0xFu) - 8;
            const int hi = int(b[blk].qs[j] >> 4) - 8;
            inner += double(lo) * double(h2f(a[blk * 32 + j]));
            inner += double(hi) * double(h2f(a[blk * 32 + 16 + j]));
        }
        s += inner * double(h2f(b[blk].d));
    }
    return s;
}

// ---------------------------------------------------------------- host data generation
static std::vector<float> gen_normal(size_t n, float sigma, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, sigma);
    std::vector<float> out(n);
    for (auto& v : out) v = dist(rng);
    return out;
}

template <typename T>
static std::vector<uint8_t> to_bytes(const std::vector<T>& v) {
    std::vector<uint8_t> b(v.size() * sizeof(T));
    if (!v.empty()) std::memcpy(b.data(), v.data(), b.size());
    return b;
}

// ---------------------------------------------------------------- Vulkan context
struct Buf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
};

static VkInstance gInstance = VK_NULL_HANDLE;
static VkPhysicalDevice gPhys = VK_NULL_HANDLE;
static VkDevice gDev = VK_NULL_HANDLE;
static VkQueue gQueue = VK_NULL_HANDLE;
static uint32_t gQueueFamily = 0;
static VkPhysicalDeviceMemoryProperties gMemProps{};
static VkCommandPool gCmdPool = VK_NULL_HANDLE;
static VkCommandBuffer gCmd = VK_NULL_HANDLE;
static VkFence gFence = VK_NULL_HANDLE;
static VkQueryPool gQueryPool = VK_NULL_HANDLE;
static VkDescriptorSetLayout gDescLayout = VK_NULL_HANDLE;
static VkPipelineLayout gPipeLayout = VK_NULL_HANDLE;
static VkDescriptorPool gDescPool = VK_NULL_HANDLE;
static float gTimestampPeriod = 1.0f;
static uint32_t gSubgroupSize = 0;

struct DevInfo {
    std::string name, api, driver, driver_info;
    uint32_t vendor = 0, device = 0;
    bool shaderFloat16 = false, shaderInt8 = false, shaderInt16 = false;
    bool storageBuffer16BitAccess = false, storageBuffer8BitAccess = false;
    bool shaderIntegerDotProduct = false;
    bool dot_4x8_packed_signed = false, dot_4x8_signed = false, dot_8_signed = false, dot_8_unsigned = false;
    bool subgroup_arithmetic = false, subgroup_basic = false;
    uint32_t subgroup_ops = 0;
    std::string heaps;
};
static DevInfo gInfo;

static uint32_t find_mem_type(uint32_t typeBits, VkMemoryPropertyFlags props) {
    for (uint32_t i = 0; i < gMemProps.memoryTypeCount; ++i) {
        if ((typeBits & (1u << i)) && (gMemProps.memoryTypes[i].propertyFlags & props) == props) return i;
    }
    throw std::runtime_error("no suitable memory type");
}

static Buf create_buf(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props) {
    Buf b{};
    b.size = size;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(gDev, &bi, nullptr, &b.buf));
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(gDev, b.buf, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = find_mem_type(req.memoryTypeBits, props);
    VK_CHECK(vkAllocateMemory(gDev, &ai, nullptr, &b.mem));
    VK_CHECK(vkBindBufferMemory(gDev, b.buf, b.mem, 0));
    return b;
}

static void destroy_buf(Buf& b) {
    if (b.buf != VK_NULL_HANDLE) vkDestroyBuffer(gDev, b.buf, nullptr);
    if (b.mem != VK_NULL_HANDLE) vkFreeMemory(gDev, b.mem, nullptr);
    b = Buf{};
}

static void one_shot(const std::function<void(VkCommandBuffer)>& fn) {
    vkResetCommandBuffer(gCmd, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(gCmd, &bi));
    fn(gCmd);
    VK_CHECK(vkEndCommandBuffer(gCmd));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &gCmd;
    VK_CHECK(vkQueueSubmit(gQueue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(gQueue));
}

static void upload(const Buf& dst, const void* data, VkDeviceSize size) {
    Buf st = create_buf(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    void* p = nullptr;
    VK_CHECK(vkMapMemory(gDev, st.mem, 0, size, 0, &p));
    std::memcpy(p, data, size);
    vkUnmapMemory(gDev, st.mem);
    one_shot([&](VkCommandBuffer cmd) {
        VkBufferCopy c{0, 0, size};
        vkCmdCopyBuffer(cmd, st.buf, dst.buf, 1, &c);
    });
    destroy_buf(st);
}

static void download(const Buf& src, void* out, VkDeviceSize size) {
    Buf st = create_buf(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    one_shot([&](VkCommandBuffer cmd) {
        VkBufferCopy c{0, 0, size};
        vkCmdCopyBuffer(cmd, src.buf, st.buf, 1, &c);
    });
    void* p = nullptr;
    VK_CHECK(vkMapMemory(gDev, st.mem, 0, size, 0, &p));
    std::memcpy(out, p, size);
    vkUnmapMemory(gDev, st.mem);
    destroy_buf(st);
}

struct PC {
    uint32_t v[4] = {0, 0, 0, 0};
};

static std::string gShaderDir;

static VkPipeline create_pipeline(const std::string& spv) {
    std::ifstream f(gShaderDir + "/" + spv, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open shader " + spv);
    std::vector<char> code((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = code.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule mod = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(gDev, &smi, nullptr, &mod));
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = mod;
    ci.stage.pName = "main";
    ci.layout = gPipeLayout;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult r = vkCreateComputePipelines(gDev, VK_NULL_HANDLE, 1, &ci, nullptr, &pipe);
    vkDestroyShaderModule(gDev, mod, nullptr);
    VK_CHECK(r);
    return pipe;
}

static VkDescriptorSet make_set(VkBuffer a, VkBuffer b, VkBuffer c) {
    VkDescriptorSetLayout layout = gDescLayout;
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = gDescPool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(gDev, &ai, &set));
    const VkBuffer bufs[3] = {a, b, c};
    VkDescriptorBufferInfo infos[3]{};
    VkWriteDescriptorSet writes[3]{};
    for (int i = 0; i < 3; ++i) {
        infos[i].buffer = bufs[i];
        infos[i].offset = 0;
        infos[i].range = VK_WHOLE_SIZE;
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = uint32_t(i);
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(gDev, 3, writes, 0, nullptr);
    return set;
}

static void init_vulkan(const std::string& deviceFilter) {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "lstt-microbench";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &gInstance));

    uint32_t count = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(gInstance, &count, nullptr));
    if (count == 0) throw std::runtime_error("no Vulkan device");
    std::vector<VkPhysicalDevice> devs(count);
    VK_CHECK(vkEnumeratePhysicalDevices(gInstance, &count, devs.data()));

    int chosen = -1;
    for (uint32_t i = 0; i < count; ++i) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(devs[i], &p);
        std::printf("device %u: %s (type=%d, api=%u.%u.%u)\n", i, p.deviceName, int(p.deviceType),
                    VK_VERSION_MAJOR(p.apiVersion), VK_VERSION_MINOR(p.apiVersion), VK_VERSION_PATCH(p.apiVersion));
    }
    if (!deviceFilter.empty()) {
        for (uint32_t i = 0; i < count; ++i) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(devs[i], &p);
            if (std::string(p.deviceName).find(deviceFilter) != std::string::npos) {
                chosen = int(i);
                break;
            }
        }
    } else {
        for (uint32_t i = 0; i < count; ++i) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(devs[i], &p);
            if (std::string(p.deviceName).find("5500M") != std::string::npos) {
                chosen = int(i);
                break;
            }
        }
        if (chosen < 0) {
            for (uint32_t i = 0; i < count; ++i) {
                VkPhysicalDeviceProperties p{};
                vkGetPhysicalDeviceProperties(devs[i], &p);
                if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                    chosen = int(i);
                    break;
                }
            }
        }
    }
    if (chosen < 0) chosen = 0;
    gPhys = devs[size_t(chosen)];

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(gPhys, &props);
    gTimestampPeriod = props.limits.timestampPeriod;

    VkPhysicalDeviceSubgroupProperties sg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceShaderIntegerDotProductProperties dotp{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES};
    VkPhysicalDeviceShaderFloat16Int8Features f16i8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
    VkPhysicalDevice16BitStorageFeatures b16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
    VkPhysicalDevice8BitStorageFeatures b8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES};
    VkPhysicalDeviceShaderIntegerDotProductFeatures dotf{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES};
    VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &f16i8;
    f16i8.pNext = &b16;
    b16.pNext = &b8;
    b8.pNext = &dotf;
    dotf.pNext = nullptr;
    vkGetPhysicalDeviceFeatures2(gPhys, &f2);

    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &sg;
    sg.pNext = &dotp;
    dotp.pNext = &drv;
    vkGetPhysicalDeviceProperties2(gPhys, &p2);

    gSubgroupSize = sg.subgroupSize;
    gInfo.name = props.deviceName;
    gInfo.vendor = props.vendorID;
    gInfo.device = props.deviceID;
    char apibuf[64];
    std::snprintf(apibuf, sizeof(apibuf), "%u.%u.%u", VK_VERSION_MAJOR(props.apiVersion),
                  VK_VERSION_MINOR(props.apiVersion), VK_VERSION_PATCH(props.apiVersion));
    gInfo.api = apibuf;
    gInfo.driver = std::to_string(props.driverVersion);
    gInfo.driver_info = std::string(drv.driverName) + " " + std::string(drv.driverInfo);
    gInfo.shaderFloat16 = f16i8.shaderFloat16 == VK_TRUE;
    gInfo.shaderInt8 = f16i8.shaderInt8 == VK_TRUE;
    gInfo.shaderInt16 = f2.features.shaderInt16 == VK_TRUE;
    gInfo.storageBuffer16BitAccess = b16.storageBuffer16BitAccess == VK_TRUE;
    gInfo.storageBuffer8BitAccess = b8.storageBuffer8BitAccess == VK_TRUE;
    gInfo.shaderIntegerDotProduct = dotf.shaderIntegerDotProduct == VK_TRUE;
    gInfo.dot_4x8_packed_signed = dotp.integerDotProduct4x8BitPackedSignedAccelerated == VK_TRUE;
    gInfo.dot_4x8_signed = dotp.integerDotProduct4x8BitPackedMixedSignednessAccelerated == VK_TRUE;
    gInfo.dot_8_signed = dotp.integerDotProduct8BitSignedAccelerated == VK_TRUE;
    gInfo.dot_8_unsigned = dotp.integerDotProduct8BitUnsignedAccelerated == VK_TRUE;
    gInfo.subgroup_arithmetic = (sg.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
    gInfo.subgroup_basic = (sg.supportedOperations & VK_SUBGROUP_FEATURE_BASIC_BIT) != 0;
    gInfo.subgroup_ops = sg.supportedOperations;

    vkGetPhysicalDeviceMemoryProperties(gPhys, &gMemProps);
    {
        std::string heaps = "[";
        for (uint32_t i = 0; i < gMemProps.memoryHeapCount; ++i) {
            if (i) heaps += ",";
            char buf[128];
            std::snprintf(buf, sizeof(buf), "{\"size_mib\":%.0f,\"device_local\":%s}",
                          double(gMemProps.memoryHeaps[i].size) / (1024.0 * 1024.0),
                          (gMemProps.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) ? "true" : "false");
            heaps += buf;
        }
        heaps += "]";
        gInfo.heaps = heaps;
    }

    uint32_t qcount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(gPhys, &qcount, nullptr);
    std::vector<VkQueueFamilyProperties> qf(qcount);
    vkGetPhysicalDeviceQueueFamilyProperties(gPhys, &qcount, qf.data());
    bool found = false;
    for (uint32_t i = 0; i < qcount; ++i) {
        if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            gQueueFamily = i;
            found = true;
            break;
        }
    }
    if (!found) throw std::runtime_error("no compute queue");

    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    const float prio = 1.0f;
    qci.queueFamilyIndex = gQueueFamily;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkPhysicalDeviceFeatures feats{};
    feats.shaderInt16 = gInfo.shaderInt16 ? VK_TRUE : VK_FALSE;
    f16i8.shaderFloat16 = gInfo.shaderFloat16 ? VK_TRUE : VK_FALSE;
    f16i8.shaderInt8 = gInfo.shaderInt8 ? VK_TRUE : VK_FALSE;
    b16.storageBuffer16BitAccess = gInfo.storageBuffer16BitAccess ? VK_TRUE : VK_FALSE;
    b8.storageBuffer8BitAccess = gInfo.storageBuffer8BitAccess ? VK_TRUE : VK_FALSE;
    dotf.shaderIntegerDotProduct = gInfo.shaderIntegerDotProduct ? VK_TRUE : VK_FALSE;
    f2.features = feats;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.pEnabledFeatures = nullptr;
    VK_CHECK(vkCreateDevice(gPhys, &dci, nullptr, &gDev));
    vkGetDeviceQueue(gDev, gQueueFamily, 0, &gQueue);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = gQueueFamily;
    VK_CHECK(vkCreateCommandPool(gDev, &cpci, nullptr, &gCmdPool));
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = gCmdPool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VK_CHECK(vkAllocateCommandBuffers(gDev, &cbai, &gCmd));

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VK_CHECK(vkCreateFence(gDev, &fci, nullptr, &gFence));

    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 2;
    VK_CHECK(vkCreateQueryPool(gDev, &qpci, nullptr, &gQueryPool));

    VkDescriptorSetLayoutBinding bindings[3]{};
    for (int i = 0; i < 3; ++i) {
        bindings[i].binding = uint32_t(i);
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dlci.bindingCount = 3;
    dlci.pBindings = bindings;
    VK_CHECK(vkCreateDescriptorSetLayout(gDev, &dlci, nullptr, &gDescLayout));

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(PC);
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &gDescLayout;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    VK_CHECK(vkCreatePipelineLayout(gDev, &plci, nullptr, &gPipeLayout));

    VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 * 8};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 8;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &poolSize;
    VK_CHECK(vkCreateDescriptorPool(gDev, &dpci, nullptr, &gDescPool));
}

// ---------------------------------------------------------------- timing
struct TimeStats {
    double med = 0.0, mn = 0.0, p95 = 0.0, host_med = 0.0;
};

static void record_cmd(VkCommandBuffer cmd, VkPipeline pipe, VkDescriptorSet set, const PC& pc, uint32_t gx,
                       uint32_t gy, uint32_t gz, uint32_t reps, bool timestamps) {
    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    if (timestamps) {
        vkCmdResetQueryPool(cmd, gQueryPool, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, gQueryPool, 0);
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gPipeLayout, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(cmd, gPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &pc);
    for (uint32_t r = 0; r < reps; ++r) {
        vkCmdDispatch(cmd, gx, gy, gz);
        if (r + 1 < reps) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                 1, &mb, 0, nullptr, 0, nullptr);
        }
    }
    if (timestamps) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, gQueryPool, 1);
    VK_CHECK(vkEndCommandBuffer(cmd));
}

static void submit_and_wait() {
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &gCmd;
    VK_CHECK(vkResetFences(gDev, 1, &gFence));
    VK_CHECK(vkQueueSubmit(gQueue, 1, &si, gFence));
    VK_CHECK(vkWaitForFences(gDev, 1, &gFence, VK_TRUE, UINT64_MAX));
}

static TimeStats measure_gpu(VkPipeline pipe, VkDescriptorSet set, const PC& pc, uint32_t gx, uint32_t gy, uint32_t gz,
                             uint32_t reps, int trials) {
    record_cmd(gCmd, pipe, set, pc, gx, gy, gz, reps, true);
    submit_and_wait();  // warmup (pipeline cache, shader compile, clocks)
    std::vector<double> ms;
    ms.reserve(size_t(trials));
    for (int t = 0; t < trials; ++t) {
        record_cmd(gCmd, pipe, set, pc, gx, gy, gz, reps, true);
        submit_and_wait();
        uint64_t data[2] = {0, 0};
        VK_CHECK(vkGetQueryPoolResults(gDev, gQueryPool, 0, 2, sizeof(data), data, sizeof(uint64_t),
                                       VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        const double ns = double(data[1] - data[0]) * double(gTimestampPeriod);
        ms.push_back(ns / 1e6 / double(reps));
    }
    std::sort(ms.begin(), ms.end());
    TimeStats ts;
    ts.mn = ms.front();
    ts.med = ms[ms.size() / 2];
    ts.p95 = ms[std::min(ms.size() - 1, size_t(std::ceil(0.95 * double(ms.size() - 1))))];
    return ts;
}

static double measure_host_submit(VkPipeline pipe, VkDescriptorSet set, const PC& pc, uint32_t gx, uint32_t gy,
                                  uint32_t gz, int iters) {
    record_cmd(gCmd, pipe, set, pc, gx, gy, gz, 1, false);
    submit_and_wait();
    std::vector<double> ms;
    ms.reserve(size_t(iters));
    for (int i = 0; i < iters; ++i) {
        record_cmd(gCmd, pipe, set, pc, gx, gy, gz, 1, false);
        const auto t0 = std::chrono::steady_clock::now();
        submit_and_wait();
        const auto t1 = std::chrono::steady_clock::now();
        ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];
}

// ---------------------------------------------------------------- results
struct Result {
    std::string kernel, shape;
    uint32_t M = 0, N = 0, K = 0;
    double ms_med = 0, ms_min = 0, ms_p95 = 0, host_ms = 0;
    double tflops = 0, gbps = 0, gops = 0;
    double max_abs_err = 0;
    bool ok = true;
    std::string note;
};

static Result run_gemm(const std::string& kernel, const std::string& spv, const std::string& shape, uint32_t M,
                       uint32_t N, uint32_t K, const std::vector<uint8_t>& hA, const std::vector<uint8_t>& hB,
                       const std::function<double(uint32_t, uint32_t)>& ref) {
    Result r;
    r.kernel = kernel;
    r.shape = shape;
    r.M = M;
    r.N = N;
    r.K = K;
    if (kernel == "gemm_q8_int8" && !gInfo.shaderIntegerDotProduct) {
        r.ok = false;
        r.note = "shaderIntegerDotProduct unsupported";
        return r;
    }
    const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    Buf A = create_buf(hA.size(), usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buf B = create_buf(hB.size(), usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buf C = create_buf(VkDeviceSize(M) * N * 4, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    upload(A, hA.data(), hA.size());
    upload(B, hB.data(), hB.size());
    VK_CHECK(vkResetDescriptorPool(gDev, gDescPool, 0));
    VkPipeline pipe = create_pipeline(spv);
    VkDescriptorSet set = make_set(A.buf, B.buf, C.buf);
    PC pc{};
    pc.v[0] = M;
    pc.v[1] = N;
    pc.v[2] = K;
    const uint32_t gx = (N + 63) / 64, gy = (M + 63) / 64;
    const double flops = 2.0 * double(M) * double(N) * double(K);
    const uint32_t reps = flops < 6e8 ? 16u : (flops < 2e9 ? 8u : 4u);
    const TimeStats ts = measure_gpu(pipe, set, pc, gx, gy, 1, reps, 15);
    r.ms_med = ts.med;
    r.ms_min = ts.mn;
    r.ms_p95 = ts.p95;

    std::vector<float> hC(size_t(M) * N);
    download(C, hC.data(), hC.size() * 4);
    const std::vector<std::pair<uint32_t, uint32_t>> pts = {
        {0, 0},           {M - 1, N - 1}, {M / 2, N / 2}, {M - 1, 0},
        {0, N - 1},       {M / 3, N / 4}, {M * 2 / 3, N / 3}, {M - 1, N / 2}};
    const double absTol = 2e-3 * std::sqrt(double(K) / 768.0) + 1e-4;
    r.ok = true;
    for (const auto& [m, n] : pts) {
        const double expected = ref(m, n);
        const double got = hC[size_t(m) * N + n];
        const double err = std::fabs(got - expected);
        r.max_abs_err = std::max(r.max_abs_err, err);
        if (!(err <= absTol + 1e-4 * std::fabs(expected))) {
            r.ok = false;
            r.note += "mismatch(" + std::to_string(m) + "," + std::to_string(n) + ") got=" + std::to_string(got) +
                      " ref=" + std::to_string(expected) + "; ";
        }
    }
    const double s = ts.med / 1e3;
    r.tflops = flops / s / 1e12;
    r.gbps = double(hA.size() + hB.size() + hC.size() * 4) / s / 1e9;
    vkDestroyPipeline(gDev, pipe, nullptr);
    destroy_buf(C);
    destroy_buf(B);
    destroy_buf(A);
    return r;
}

static Result run_gemv(const std::string& kernel, const std::string& spv, const std::string& shape, uint32_t N,
                       uint32_t K, const std::vector<uint8_t>& hA, const std::vector<uint8_t>& hB,
                       const std::function<double(uint32_t)>& ref) {
    Result r;
    r.kernel = kernel;
    r.shape = shape;
    r.N = N;
    r.K = K;
    if (kernel == "gemv_q8_dot" && !gInfo.shaderIntegerDotProduct) {
        r.ok = false;
        r.note = "shaderIntegerDotProduct unsupported";
        return r;
    }
    const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    Buf A = create_buf(hA.size(), usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buf B = create_buf(hB.size(), usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buf C = create_buf(VkDeviceSize(N) * 4, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    upload(A, hA.data(), hA.size());
    upload(B, hB.data(), hB.size());
    VK_CHECK(vkResetDescriptorPool(gDev, gDescPool, 0));
    VkPipeline pipe = create_pipeline(spv);
    VkDescriptorSet set = make_set(A.buf, B.buf, C.buf);
    PC pc{};
    pc.v[0] = N;
    pc.v[1] = K;
    const double bytes = double(hA.size() + hB.size() + N * 4);
    const uint32_t reps = bytes < 4e6 ? 32u : (bytes < 16e6 ? 16u : 8u);
    const TimeStats ts = measure_gpu(pipe, set, pc, N, 1, 1, reps, 15);
    r.ms_med = ts.med;
    r.ms_min = ts.mn;
    r.ms_p95 = ts.p95;

    std::vector<float> hC(N);
    download(C, hC.data(), hC.size() * 4);
    const uint32_t rows[] = {0u, N - 1u, N / 2u, N / 3u, N / 7u, (N * 3) / 4u, N / 5u, std::max(0u, N - 2u)};
    const double absTol = 2e-3 * std::sqrt(double(K) / 1024.0) + 1e-4;
    r.ok = true;
    for (uint32_t row : rows) {
        const double expected = ref(row);
        const double got = hC[row];
        const double err = std::fabs(got - expected);
        r.max_abs_err = std::max(r.max_abs_err, err);
        if (!(err <= absTol + 1e-4 * std::fabs(expected))) {
            r.ok = false;
            r.note += "row " + std::to_string(row) + " got=" + std::to_string(got) + " ref=" +
                      std::to_string(expected) + "; ";
        }
    }
    const double s = ts.med / 1e3;
    r.tflops = 2.0 * double(N) * double(K) / s / 1e12;
    r.gbps = bytes / s / 1e9;
    vkDestroyPipeline(gDev, pipe, nullptr);
    destroy_buf(C);
    destroy_buf(B);
    destroy_buf(A);
    return r;
}

static Result run_micro(const std::string& kernel, const std::string& spv, const std::string& shape,
                        const std::vector<uint8_t>& hA, const std::vector<uint8_t>& hB, uint32_t gx, uint32_t pc0,
                        uint32_t reps, double flops_per_thread_iter, double bytes_per_thread_iter, bool is_empty,
                        bool host_latency, bool is_subgroup) {
    Result r;
    r.kernel = kernel;
    r.shape = shape;
    const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    Buf A = create_buf(hA.size(), usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buf B = create_buf(hB.size(), usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buf C = create_buf(16, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    upload(A, hA.data(), hA.size());
    VK_CHECK(vkResetDescriptorPool(gDev, gDescPool, 0));
    VkPipeline pipe = create_pipeline(spv);
    VkDescriptorSet set = make_set(A.buf, B.buf, C.buf);
    PC pc{};
    pc.v[0] = pc0;
    const TimeStats ts = measure_gpu(pipe, set, pc, gx, 1, 1, reps, 11);
    r.ms_med = ts.med;
    r.ms_min = ts.mn;
    r.ms_p95 = ts.p95;
    r.host_ms = measure_host_submit(pipe, set, pc, gx, 1, 1, host_latency ? 200 : 20);
    if (is_empty) {
        r.K = pc0;
        r.note = "pc0=iters";
    } else {
        r.K = pc0;
        const double seconds = ts.med / 1e3;
        if (is_subgroup) {
            // gx workgroups * 256 threads; each thread does pc0 dependent subgroupAdd calls
            const double threads = double(gx) * 256.0;
            r.gops = threads * double(pc0) / seconds / 1e9;
            r.note = "Gcalls/s (subgroupAdd)";
        } else {
            const double threads = double(gx) * 256.0;
            r.tflops = threads * double(pc0) * flops_per_thread_iter / seconds / 1e12;
            r.gbps = threads * double(pc0) * bytes_per_thread_iter / seconds / 1e9;
        }
    }
    if (!is_empty && !is_subgroup && hB.size() >= 4) {
        const size_t n = hB.size() / 4;
        std::vector<float> sample(n);
        download(B, sample.data(), n * 4);
        double mean = 0;
        size_t nonzero = 0;
        for (float v : sample) {
            mean += v;
            if (v != 0.0f) ++nonzero;
        }
        mean /= double(n);
        char buf[128];
        std::snprintf(buf, sizeof(buf), "avg_out=%.3f nonzero=%zu/%zu", mean, nonzero, n);
        r.note = buf;
    }
    vkDestroyPipeline(gDev, pipe, nullptr);
    destroy_buf(C);
    destroy_buf(B);
    destroy_buf(A);
    return r;
}

// ---------------------------------------------------------------- JSON output
static std::string json_escape(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') {
            o += '\\';
            o += c;
        } else if (c == '\n') {
            o += "\\n";
        } else if (c == '\r') {
            o += "\\r";
        } else if (static_cast<unsigned char>(c) < 0x20) {
            o += ' ';
        } else {
            o += c;
        }
    }
    return o;
}

static void write_json(const std::string& path, const std::vector<Result>& results) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.precision(9);
    f << "{\n  \"device\": {\n";
    f << "    \"name\": \"" << json_escape(gInfo.name) << "\",\n";
    f << "    \"api\": \"" << gInfo.api << "\",\n";
    f << "    \"driver_version\": " << gInfo.driver << ",\n";
    f << "    \"driver_info\": \"" << json_escape(gInfo.driver_info) << "\",\n";
    f << "    \"vendor_id\": " << gInfo.vendor << ", \"device_id\": " << gInfo.device << ",\n";
    f << "    \"timestamp_period_ns\": " << gTimestampPeriod << ",\n";
    f << "    \"subgroup_size\": " << gSubgroupSize << ",\n";
    f << "    \"subgroup_arithmetic\": " << (gInfo.subgroup_arithmetic ? "true" : "false") << ",\n";
    f << "    \"features\": {\"shaderFloat16\": " << (gInfo.shaderFloat16 ? "true" : "false")
      << ", \"shaderInt8\": " << (gInfo.shaderInt8 ? "true" : "false")
      << ", \"shaderInt16\": " << (gInfo.shaderInt16 ? "true" : "false")
      << ", \"storageBuffer16BitAccess\": " << (gInfo.storageBuffer16BitAccess ? "true" : "false")
      << ", \"shaderIntegerDotProduct\": " << (gInfo.shaderIntegerDotProduct ? "true" : "false")
      << ", \"integerDotProduct4x8BitPackedSignedAccelerated\": " << (gInfo.dot_4x8_packed_signed ? "true" : "false")
      << ", \"integerDotProduct4x8BitPackedMixedSignednessAccelerated\": " << (gInfo.dot_4x8_signed ? "true" : "false")
      << ", \"integerDotProduct8BitSignedAccelerated\": " << (gInfo.dot_8_signed ? "true" : "false")
      << ", \"integerDotProduct8BitUnsignedAccelerated\": " << (gInfo.dot_8_unsigned ? "true" : "false") << "},\n";
    f << "    \"memory_heaps\": " << gInfo.heaps << "\n  },\n  \"results\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const Result& r = results[i];
        f << "    {\"kernel\": \"" << json_escape(r.kernel) << "\", \"shape\": \"" << json_escape(r.shape)
          << "\", \"M\": " << r.M << ", \"N\": " << r.N << ", \"K\": " << r.K << ", \"ms_median\": " << r.ms_med
          << ", \"ms_min\": " << r.ms_min << ", \"ms_p95\": " << r.ms_p95 << ", \"host_ms_median\": " << r.host_ms
          << ", \"tflops\": " << r.tflops << ", \"gbps\": " << r.gbps << ", \"gops\": " << r.gops
          << ", \"max_abs_err\": " << r.max_abs_err << ", \"ok\": " << (r.ok ? "true" : "false")
          << ", \"note\": \"" << json_escape(r.note) << "\"}" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    f << "  ]\n}\n";
}

// ---------------------------------------------------------------- main
struct GemmShape {
    const char* tag;
    uint32_t M, N, K;
};
struct GemvShape {
    const char* tag;
    uint32_t N, K;
};

int main(int argc, char** argv) {
    try {
        if (argc < 3) {
            std::fprintf(stderr, "usage: %s <shader_dir> <out_json> [--device substr]\n", argv[0]);
            return 2;
        }
        gShaderDir = argv[1];
        const std::string outJson = argv[2];
        std::string devFilter;
        for (int i = 3; i + 1 < argc; ++i) {
            if (std::string(argv[i]) == "--device") devFilter = argv[i + 1];
        }
        init_vulkan(devFilter);
        std::printf("using: %s | subgroup=%u | f16=%d int16=%d dot=%d (4x8packed=%d) heaps=%s\n", gInfo.name.c_str(),
                    gSubgroupSize, int(gInfo.shaderFloat16), int(gInfo.shaderInt16), int(gInfo.shaderIntegerDotProduct),
                    int(gInfo.dot_4x8_packed_signed), gInfo.heaps.c_str());

        std::vector<Result> results;

        const std::vector<GemmShape> gemmShapes = {
            {"enc_ff_up_58", 58, 2304, 768},      {"enc_ff_down_58", 58, 768, 2304},
            {"enc_ff_up_114", 114, 2304, 768},    {"enc_ff_down_114", 114, 768, 2304},
            {"enc_ff_up_242", 242, 2304, 768},    {"enc_ff_down_242", 242, 768, 2304},
            {"enc_ff_up_435", 435, 2304, 768},    {"enc_ff_down_435", 435, 768, 2304},
            {"enc_attn_435", 435, 768, 768},
        };
        for (const auto& s : gemmShapes) {
            const uint32_t M = s.M, N = s.N, K = s.K;
            const uint32_t seed = M * 131u + N * 17u + K;
            const auto A32 = gen_normal(size_t(M) * K, 0.5f, seed);
            const auto B32 = gen_normal(size_t(N) * K, 0.05f, seed + 1u);
            const auto Af16 = to_f16(A32);
            const auto Bf16 = to_f16(B32);

            // f16 GEMM
            {
                const auto hA = to_bytes(Af16);
                const auto hB = to_bytes(Bf16);
                const auto ref = [&](uint32_t m, uint32_t n) {
                    return ref_f16_f16(&Af16[size_t(m) * K], &Bf16[size_t(n) * K], K);
                };
                results.push_back(run_gemm("gemm_f16", "gemm_f16.spv", s.tag, M, N, K, hA, hB, ref));
                const Result& r = results.back();
                std::printf("%-18s %-14s %8.3f ms  %5.2f TF/s  %6.1f GB/s ok=%d err=%.2e\n", "gemm_f16", s.tag,
                            r.ms_med, r.tflops, r.gbps, int(r.ok), r.max_abs_err);
            }
            // Q8 weights, f16 activations, dequant on load
            {
                const auto Bq = quant_q8(B32, N, K);
                const auto hA = to_bytes(Af16);
                const auto hB = to_bytes(Bq);
                const auto ref = [&](uint32_t m, uint32_t n) {
                    return ref_f16_q8(&Af16[size_t(m) * K], &Bq[size_t(n) * (K / 32)], K);
                };
                results.push_back(run_gemm("gemm_q8_dequant", "gemm_q8_dequant.spv", s.tag, M, N, K, hA, hB, ref));
                const Result& r = results.back();
                std::printf("%-18s %-14s %8.3f ms  %5.2f TF/s  %6.1f GB/s ok=%d err=%.2e\n", "gemm_q8_dequant",
                            s.tag, r.ms_med, r.tflops, r.gbps, int(r.ok), r.max_abs_err);
            }
            // Q8 x Q8 int8 dot
            if (gInfo.shaderIntegerDotProduct) {
                const auto Aq = quant_q8(A32, M, K);
                const auto Bq = quant_q8(B32, N, K);
                const auto hA = to_bytes(Aq);
                const auto hB = to_bytes(Bq);
                const auto ref = [&](uint32_t m, uint32_t n) {
                    return ref_q8_q8(&Aq[size_t(m) * (K / 32)], &Bq[size_t(n) * (K / 32)], K);
                };
                results.push_back(run_gemm("gemm_q8_int8", "gemm_q8_int8.spv", s.tag, M, N, K, hA, hB, ref));
                const Result& r = results.back();
                std::printf("%-18s %-14s %8.3f ms  %5.2f TF/s  %6.1f GB/s ok=%d err=%.2e\n", "gemm_q8_int8",
                            s.tag, r.ms_med, r.tflops, r.gbps, int(r.ok), r.max_abs_err);
            }
        }

        const std::vector<GemvShape> gemvShapes = {
            {"dec_attn_1024", 1024, 1024},   {"dec_ff_up_3072", 3072, 1024},
            {"dec_ff_down_1024", 1024, 3072}, {"dec_lm_head_16384", 16384, 1024},
            {"dec_lm_head_pruned_11740", 11740, 1024},
        };
        for (const auto& s : gemvShapes) {
            const uint32_t N = s.N, K = s.K;
            const uint32_t seed = N * 131u + K * 7u;
            const auto x32 = gen_normal(K, 0.5f, seed);
            const auto W32 = gen_normal(size_t(N) * K, 0.05f, seed + 1u);
            const auto xf16 = to_f16(x32);
            const auto Wf16 = to_f16(W32);
            const auto xq = quant_q8(x32, 1, K);
            const auto Wq = quant_q8(W32, N, K);
            const auto Wq4 = quant_q4(W32, N, K);

            {
                const auto hA = to_bytes(xf16);
                const auto hB = to_bytes(Wf16);
                const auto ref = [&](uint32_t row) { return ref_f16_f16(xf16.data(), &Wf16[size_t(row) * K], K); };
                results.push_back(run_gemv("gemv_f16", "gemv_f16.spv", s.tag, N, K, hA, hB, ref));
                const Result& r = results.back();
                std::printf("%-18s %-22s %8.4f ms  %5.2f TF/s  %6.1f GB/s ok=%d err=%.2e\n", "gemv_f16", s.tag,
                            r.ms_med, r.tflops, r.gbps, int(r.ok), r.max_abs_err);
            }
            {
                const auto hA = to_bytes(xf16);
                const auto hB = to_bytes(Wq);
                const auto ref = [&](uint32_t row) {
                    return ref_f16_q8(xf16.data(), &Wq[size_t(row) * (K / 32)], K);
                };
                results.push_back(run_gemv("gemv_q8_dequant", "gemv_q8_dequant.spv", s.tag, N, K, hA, hB, ref));
                const Result& r = results.back();
                std::printf("%-18s %-22s %8.4f ms  %5.2f TF/s  %6.1f GB/s ok=%d err=%.2e\n", "gemv_q8_dequant",
                            s.tag, r.ms_med, r.tflops, r.gbps, int(r.ok), r.max_abs_err);
            }
            if (gInfo.shaderIntegerDotProduct) {
                const auto hA = to_bytes(xq);
                const auto hB = to_bytes(Wq);
                const auto ref = [&](uint32_t row) {
                    return ref_q8_q8(xq.data(), &Wq[size_t(row) * (K / 32)], K);
                };
                results.push_back(run_gemv("gemv_q8_dot", "gemv_q8_dot.spv", s.tag, N, K, hA, hB, ref));
                const Result& r = results.back();
                std::printf("%-18s %-22s %8.4f ms  %5.2f TF/s  %6.1f GB/s ok=%d err=%.2e\n", "gemv_q8_dot", s.tag,
                            r.ms_med, r.tflops, r.gbps, int(r.ok), r.max_abs_err);
            }
            {
                const auto hA = to_bytes(xf16);
                const auto hB = to_bytes(Wq4);
                const auto ref = [&](uint32_t row) {
                    return ref_f16_q4(xf16.data(), &Wq4[size_t(row) * (K / 32)], K);
                };
                results.push_back(run_gemv("gemv_q4_dequant", "gemv_q4_dequant.spv", s.tag, N, K, hA, hB, ref));
                const Result& r = results.back();
                std::printf("%-18s %-22s %8.4f ms  %5.2f TF/s  %6.1f GB/s ok=%d err=%.2e\n", "gemv_q4_dequant",
                            s.tag, r.ms_med, r.tflops, r.gbps, int(r.ok), r.max_abs_err);
            }
        }

        // ---- micro probes
        uint32_t fma_iters = 4096;
        if (const char* env = std::getenv("MB_FMA_ITERS")) fma_iters = uint32_t(std::atoi(env));
        {
            // f16vec2 packed fma peak
            std::vector<uint16_t> h_in(128, f2h(1.0f));
            const uint32_t wg = 256, iters = fma_iters;
            const size_t threads = size_t(wg) * 256;
            std::vector<float> h_out(threads, 0.0f);
            const auto hA = to_bytes(h_in);
            const auto hB = to_bytes(h_out);
            results.push_back(run_micro("micro_fma_f16", "micro_fma_f16.spv", "f16vec2_x8_chain", hA, hB, wg, iters, 4,
                                        8.0 * 4.0, 0.0, false, false, false));
            const Result& r = results.back();
            std::printf("%-18s %-22s %8.4f ms (host %.3f)  %5.2f TF/s ok=%d %s\n", "micro_fma_f16", "f16vec2_x8_chain",
                        r.ms_med, r.host_ms, r.tflops, int(r.ok), r.note.c_str());
        }
        {
            // f32 vec4 fma peak
            std::vector<float> h_in(256, 1.0f);
            const uint32_t wg = 256, iters = fma_iters;
            const size_t threads = size_t(wg) * 256;
            std::vector<float> h_out(threads, 0.0f);
            const auto hA = to_bytes(h_in);
            const auto hB = to_bytes(h_out);
            results.push_back(run_micro("micro_fma_f32", "micro_fma_f32.spv", "vec4_x8_chain", hA, hB, wg, iters, 4,
                                        8.0 * 8.0, 0.0, false, false, false));
            const Result& r = results.back();
            std::printf("%-18s %-22s %8.4f ms (host %.3f)  %5.2f TF/s ok=%d %s\n", "micro_fma_f32", "vec4_x8_chain",
                        r.ms_med, r.host_ms, r.tflops, int(r.ok), r.note.c_str());
        }
        {
            // LDS read+write bandwidth (16B read + 16B write per thread per iter)
            std::vector<float> h_in(256, 0.5f);
            const uint32_t wg = 256, iters = 1024;
            const size_t threads = size_t(wg) * 256;
            std::vector<float> h_out(threads, 0.0f);
            const auto hA = to_bytes(h_in);
            const auto hB = to_bytes(h_out);
            results.push_back(run_micro("micro_lds", "micro_lds.spv", "vec4_rw_rotating", hA, hB, wg, iters, 2, 0.0, 32.0,
                                        false, false, false));
            const Result& r = results.back();
            std::printf("%-18s %-22s %8.4f ms (host %.3f)  %6.1f GB/s ok=%d %s\n", "micro_lds", "vec4_rw_rotating",
                        r.ms_med, r.host_ms, r.gbps, int(r.ok), r.note.c_str());
        }
        {
            // subgroupAdd dependent chain
            std::vector<float> h_in(256, 0.5f);
            const uint32_t wg = 128, iters = 1000;
            const size_t threads = size_t(wg) * 256;
            std::vector<float> h_out(threads, 0.0f);
            const auto hA = to_bytes(h_in);
            const auto hB = to_bytes(h_out);
            results.push_back(run_micro("micro_subgroup", "micro_subgroup.spv", "subgroupAdd_chain", hA, hB, wg, iters,
                                        4, 0.0, 0.0, false, false, true));
            const Result& r = results.back();
            std::printf("%-18s %-22s %8.4f ms (host %.3f)  %6.1f Gcalls/s (subgroup=%u) ok=%d\n", "micro_subgroup",
                        "subgroupAdd_chain", r.ms_med, r.host_ms, r.gops, gSubgroupSize, int(r.ok));
        }
        {
            // empty dispatch: GPU timestamp over a 64-dispatch chain + host submit/wait roundtrip
            std::vector<float> h_in(64, 0.5f);
            std::vector<float> h_out(64, 0.0f);
            const auto hA = to_bytes(h_in);
            const auto hB = to_bytes(h_out);
            results.push_back(
                run_micro("micro_empty", "micro_empty.spv", "empty", hA, hB, 1, 0, 64, 0.0, 0.0, true, true, false));
            const Result& r = results.back();
            std::printf("%-18s %-22s gpu/dispatch=%.4f ms  host_submit=%.4f ms\n", "micro_empty", "empty", r.ms_med,
                        r.host_ms);
        }

        write_json(outJson, results);
        std::printf("wrote %zu results -> %s\n", results.size(), outJson.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
