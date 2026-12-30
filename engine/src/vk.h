// small raw vulkan 1.3 compute helper for the custom engine - no dependencies, just the boilerplate:
// buffers (device-local + mapped host buffers), one descriptor set per dispatch, 8 storage bindings,
// 32 bytes push constants, gpu timestamps + optional per-dispatch profiling. kept generic so the
// encoder/decoder graph code in main.cpp stays readable.
// Minimal raw Vulkan 1.3 compute context for the custom encoder (M1).
#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#define VK_CHECK(x)                                                                                                      \
    do {                                                                                                                 \
        VkResult r_ = (x);                                                                                               \
        if (r_ != VK_SUCCESS) throw std::runtime_error(std::string(#x) + " failed: " + std::to_string(int(r_)));         \
    } while (0)

struct Buf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
};

struct Bind {
    const Buf* b;
    uint64_t off;
    uint64_t range;  // 0 = whole remainder
};

class VkCtx {
   public:
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfamily = 0;
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    std::vector<VkCommandBuffer> cmdSlots;
    VkCommandBuffer cmdOne = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool qpool = VK_NULL_HANDLE;
    VkDescriptorSetLayout descLayout = VK_NULL_HANDLE;
    VkPipelineLayout pipeLayout = VK_NULL_HANDLE;
    VkDescriptorPool descPool = VK_NULL_HANDLE;
    float tsPeriod = 1.0f;
    VkPhysicalDeviceMemoryProperties memProps{};
    std::string shaderDir;
    std::string devName;
    std::string driverName;
    uint32_t driverVersion = 0;
    std::unordered_map<std::string, VkPipeline> pipes;
    bool profile = false;
    bool pipeInfoExt = false;
    PFN_vkGetPipelineExecutablePropertiesKHR pfnExecProps = nullptr;
    PFN_vkGetPipelineExecutableStatisticsKHR pfnExecStats = nullptr;
    PFN_vkGetPipelineExecutableInternalRepresentationsKHR pfnExecReps = nullptr;
    uint32_t qidx = 0;
    std::vector<std::string> profNames;
    // every makeBuf/makeMappedBuf is tracked so --serve can recycle a request's buffers between
    // utterances (freePool = buffers from earlier requests; smallest fitting buffer is reused).
    mutable std::vector<Buf> trackedBufs;
    mutable std::vector<Buf> freePool;

    static constexpr int kBindings = 8;
    static constexpr uint32_t kPushSize = 32;

    uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags props) const {
        for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i)
            if ((bits & (1u << i)) && (memProps.memoryTypes[i].propertyFlags & props) == props) return i;
        throw std::runtime_error("no suitable memory type");
    }

    void init(const std::string& shaders, const std::string& filter) {
        shaderDir = shaders;
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "lstt-engine";
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));

        uint32_t n = 0;
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &n, nullptr));
        if (!n) throw std::runtime_error("no Vulkan device");
        std::vector<VkPhysicalDevice> devs(n);
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &n, devs.data()));
        int chosen = -1;
        for (uint32_t i = 0; i < n; ++i) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(devs[i], &p);
            if (std::string(p.deviceName).find(filter) != std::string::npos) {
                chosen = int(i);
                break;
            }
        }
        if (chosen < 0) chosen = 0;
        phys = devs[size_t(chosen)];
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(phys, &props);
        devName = props.deviceName;
        tsPeriod = props.limits.timestampPeriod;
        VkPhysicalDeviceDriverProperties dp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
        VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        props2.pNext = &dp;
        vkGetPhysicalDeviceProperties2(phys, &props2);
        driverName = dp.driverName;
        driverVersion = props2.properties.driverVersion;
        vkGetPhysicalDeviceMemoryProperties(phys, &memProps);

        uint32_t qc = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qc, nullptr);
        std::vector<VkQueueFamilyProperties> qf(qc);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qc, qf.data());
        bool ok = false;
        for (uint32_t i = 0; i < qc; ++i)
            if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                qfamily = i;
                ok = true;
                break;
            }
        if (!ok) throw std::runtime_error("no compute queue");

        // optional VK_KHR_pipeline_executable_properties for --pipe-info introspection
        bool hasPep = false;
        {
            uint32_t ec = 0;
            vkEnumerateDeviceExtensionProperties(phys, nullptr, &ec, nullptr);
            std::vector<VkExtensionProperties> exts(ec);
            vkEnumerateDeviceExtensionProperties(phys, nullptr, &ec, exts.data());
            for (const auto& e : exts)
                if (std::strcmp(e.extensionName, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME) == 0) hasPep = true;
        }
        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pepf{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};

        // features needed: f16 in storage structs, int8/16, dot product
        VkPhysicalDeviceShaderFloat16Int8Features f16i8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
        VkPhysicalDevice16BitStorageFeatures b16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
        VkPhysicalDevice8BitStorageFeatures b8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES};
        VkPhysicalDeviceShaderIntegerDotProductFeatures dotf{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES};
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        f2.pNext = &f16i8;
        f16i8.pNext = &b16;
        b16.pNext = &b8;
        b8.pNext = &dotf;
        if (hasPep) dotf.pNext = &pepf;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        f2.features.shaderInt16 = f2.features.shaderInt16 ? VK_TRUE : VK_FALSE;
        f16i8.shaderFloat16 = f16i8.shaderFloat16 ? VK_TRUE : VK_FALSE;
        f16i8.shaderInt8 = f16i8.shaderInt8 ? VK_TRUE : VK_FALSE;
        b16.storageBuffer16BitAccess = b16.storageBuffer16BitAccess ? VK_TRUE : VK_FALSE;
        b8.storageBuffer8BitAccess = b8.storageBuffer8BitAccess ? VK_TRUE : VK_FALSE;
        dotf.shaderIntegerDotProduct = dotf.shaderIntegerDotProduct ? VK_TRUE : VK_FALSE;
        if (hasPep) {
            pepf.pipelineExecutableInfo = pepf.pipelineExecutableInfo ? VK_TRUE : VK_FALSE;
            if (!pepf.pipelineExecutableInfo) hasPep = false;
        }

        const float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = qfamily;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.pNext = &f2;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        const char* pepName = VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME;
        if (hasPep) {
            dci.enabledExtensionCount = 1;
            dci.ppEnabledExtensionNames = &pepName;
        }
        VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &dev));
        vkGetDeviceQueue(dev, qfamily, 0, &queue);
        if (hasPep) {
            pfnExecProps = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(
                vkGetDeviceProcAddr(dev, "vkGetPipelineExecutablePropertiesKHR"));
            pfnExecStats = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(
                vkGetDeviceProcAddr(dev, "vkGetPipelineExecutableStatisticsKHR"));
            pfnExecReps = reinterpret_cast<PFN_vkGetPipelineExecutableInternalRepresentationsKHR>(
                vkGetDeviceProcAddr(dev, "vkGetPipelineExecutableInternalRepresentationsKHR"));
            pipeInfoExt = pfnExecProps && pfnExecStats && pfnExecReps;
        }

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = qfamily;
        VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &cmdPool));
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = cmdPool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 6;  // encoder, cross-KV, single-step, two-step, prefill, one-shot helper
        cmdSlots.resize(6);
        VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, cmdSlots.data()));
        cmd = cmdSlots[0];
        cmdOne = cmdSlots[5];

        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK_CHECK(vkCreateFence(dev, &fci, nullptr, &fence));
        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = 4096;
        VK_CHECK(vkCreateQueryPool(dev, &qpci, nullptr, &qpool));

        VkDescriptorSetLayoutBinding bindings[kBindings]{};
        for (int i = 0; i < kBindings; ++i) {
            bindings[i].binding = uint32_t(i);
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dlci.bindingCount = kBindings;
        dlci.pBindings = bindings;
        VK_CHECK(vkCreateDescriptorSetLayout(dev, &dlci, nullptr, &descLayout));

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = kPushSize;
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &descLayout;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &pipeLayout));

        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kBindings * 4096};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 4096;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &ps;
        VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &descPool));
    }

    Buf takePooled(size_t bytes, bool mapped) const {
        size_t best = SIZE_MAX, bestSize = SIZE_MAX;
        for (size_t i = 0; i < freePool.size(); ++i) {
            const Buf& c = freePool[i];
            if ((c.mapped != nullptr) == mapped && c.size >= bytes && c.size < bestSize) {
                best = i;
                bestSize = c.size;
            }
        }
        if (best == SIZE_MAX) return Buf{};
        Buf b = freePool[best];
        freePool[best] = freePool.back();
        freePool.pop_back();
        trackedBufs.push_back(b);
        return b;
    }

    Buf makeBuf(size_t bytes) const {
        Buf b = takePooled(bytes, false);
        if (b.buf) return b;
        b = Buf{};
        b.size = bytes;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = bytes;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                   VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(dev, &bi, nullptr, &b.buf));
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev, b.buf, &req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = find_mem(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VK_CHECK(vkAllocateMemory(dev, &ai, nullptr, &b.mem));
        VK_CHECK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
        trackedBufs.push_back(b);
        return b;
    }

    // Host-visible coherent buffer that stays mapped (for small dynamic params / readbacks).
    Buf makeMappedBuf(size_t bytes, void** mapped) const {
        Buf b = takePooled(bytes, true);
        if (b.buf) {
            if (mapped) *mapped = b.mapped;
            return b;
        }
        b = Buf{};
        b.size = bytes;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = bytes;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                   VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(dev, &bi, nullptr, &b.buf));
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev, b.buf, &req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        const VkMemoryPropertyFlags pref = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        uint32_t idx = UINT32_MAX;
        for (uint32_t i = 0; i < memProps.memoryTypeCount && idx == UINT32_MAX; ++i) {
            if ((req.memoryTypeBits & (1u << i)) &&
                (memProps.memoryTypes[i].propertyFlags & (pref | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) ==
                    (pref | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
                idx = i;
        }
        if (idx == UINT32_MAX) idx = find_mem(req.memoryTypeBits, pref);
        ai.memoryTypeIndex = idx;
        VK_CHECK(vkAllocateMemory(dev, &ai, nullptr, &b.mem));
        VK_CHECK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
        void* p = nullptr;
        VK_CHECK(vkMapMemory(dev, b.mem, 0, bytes, 0, &p));
        if (mapped) *mapped = p;
        b.mapped = p;
        trackedBufs.push_back(b);
        return b;
    }

    void destroyBuf(Buf& b) const {
        if (b.buf) vkDestroyBuffer(dev, b.buf, nullptr);
        if (b.mapped && b.mem) vkUnmapMemory(dev, b.mem);
        if (b.mem) vkFreeMemory(dev, b.mem, nullptr);
        b = Buf{};
    }

    size_t allocMark() const { return trackedBufs.size(); }
    void freeBufsFrom(size_t mark) const {
        for (size_t i = mark; i < trackedBufs.size(); ++i) freePool.push_back(trackedBufs[i]);
        trackedBufs.resize(mark);
    }

    void upload(const Buf& dst, const void* src, size_t bytes) const {
        Buf st{};
        st.size = bytes;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = bytes;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        VK_CHECK(vkCreateBuffer(dev, &bi, nullptr, &st.buf));
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev, st.buf, &req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex =
            find_mem(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkAllocateMemory(dev, &ai, nullptr, &st.mem));
        VK_CHECK(vkBindBufferMemory(dev, st.buf, st.mem, 0));
        void* p = nullptr;
        VK_CHECK(vkMapMemory(dev, st.mem, 0, bytes, 0, &p));
        std::memcpy(p, src, bytes);
        vkUnmapMemory(dev, st.mem);
        oneShot([&](VkCommandBuffer c) {
            VkBufferCopy cp{0, 0, bytes};
            vkCmdCopyBuffer(c, st.buf, dst.buf, 1, &cp);
        });
        vkDestroyBuffer(dev, st.buf, nullptr);
        vkFreeMemory(dev, st.mem, nullptr);
    }

    void download(const Buf& src, void* dst, size_t bytes) const {
        Buf st{};
        st.size = bytes;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = bytes;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VK_CHECK(vkCreateBuffer(dev, &bi, nullptr, &st.buf));
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev, st.buf, &req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex =
            find_mem(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VK_CHECK(vkAllocateMemory(dev, &ai, nullptr, &st.mem));
        VK_CHECK(vkBindBufferMemory(dev, st.buf, st.mem, 0));
        oneShot([&](VkCommandBuffer c) {
            VkBufferCopy cp{0, 0, bytes};
            vkCmdCopyBuffer(c, src.buf, st.buf, 1, &cp);
        });
        void* p = nullptr;
        VK_CHECK(vkMapMemory(dev, st.mem, 0, bytes, 0, &p));
        std::memcpy(dst, p, bytes);
        vkUnmapMemory(dev, st.mem);
        vkDestroyBuffer(dev, st.buf, nullptr);
        vkFreeMemory(dev, st.mem, nullptr);
    }

    void useCmd(int idx) { cmd = cmdSlots.at(size_t(idx)); }

    template <typename Fn>
    void oneShot(Fn&& fn) const {
        vkResetCommandBuffer(cmdOne, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmdOne, &bi));
        fn(cmdOne);
        VK_CHECK(vkEndCommandBuffer(cmdOne));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmdOne;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));
    }

    VkPipeline pipe(const std::string& spvName) {
        auto it = pipes.find(spvName);
        if (it != pipes.end()) return it->second;
        std::ifstream f(shaderDir + "/" + spvName + ".spv", std::ios::binary);
        if (!f) throw std::runtime_error("missing shader " + spvName);
        std::vector<char> code((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smi.codeSize = code.size();
        smi.pCode = reinterpret_cast<const uint32_t*>(code.data());
        VkShaderModule mod = VK_NULL_HANDLE;
        VK_CHECK(vkCreateShaderModule(dev, &smi, nullptr, &mod));
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = mod;
        ci.stage.pName = "main";
        ci.layout = pipeLayout;
        VkPipeline p = VK_NULL_HANDLE;
        VkResult r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &p);
        vkDestroyShaderModule(dev, mod, nullptr);
        VK_CHECK(r);
        pipes[spvName] = p;
        return p;
    }

    VkDescriptorSet makeSet(const std::vector<Bind>& binds) const {
        VkDescriptorSetLayout dl = descLayout;
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = descPool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &dl;
        VkDescriptorSet set = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateDescriptorSets(dev, &ai, &set));
        if (binds.size() > size_t(kBindings)) throw std::runtime_error("too many bindings");
        VkDescriptorBufferInfo infos[kBindings]{};
        VkWriteDescriptorSet writes[kBindings]{};
        for (size_t i = 0; i < binds.size(); ++i) {
            const auto& b = binds[i];
            infos[i].buffer = b.b->buf;
            infos[i].offset = b.off;
            infos[i].range = b.range ? b.range : (b.b->size - b.off);
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = set;
            writes[i].dstBinding = uint32_t(i);
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        if (!binds.empty()) vkUpdateDescriptorSets(dev, uint32_t(binds.size()), writes, 0, nullptr);
        return set;
    }

    void resetDescPool() const { VK_CHECK(vkResetDescriptorPool(dev, descPool, 0)); }

    // ---- command buffer recording (main encode command buffer) ----
    void beginRecord() {
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        vkCmdResetQueryPool(cmd, qpool, 0, 4096);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 4094);
        qidx = 0;
        profNames.clear();
    }
    void endRecord() {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 4095);
        VK_CHECK(vkEndCommandBuffer(cmd));
    }
    std::vector<double> readTs(uint32_t count) const {
        std::vector<uint64_t> t(count);
        VK_CHECK(vkGetQueryPoolResults(dev, qpool, 0, count, count * 8, t.data(), 8,
                                       VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        std::vector<double> out(count);
        for (uint32_t i = 0; i < count; ++i) out[i] = double(t[i]) * double(tsPeriod) / 1e6;
        return out;
    }
    void submit(/*timed*/) const {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK_CHECK(vkResetFences(dev, 1, &fence));
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
        VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
    }
    double lastGpuMs() const {
        std::vector<uint64_t> t(4096);
        VK_CHECK(vkGetQueryPoolResults(dev, qpool, 4094, 2, 16, t.data(), 8,
                                       VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        return double(t[1] - t[0]) * double(tsPeriod) / 1e6;
    }
    void barrier() const {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                             &mb, 0, nullptr, 0, nullptr);
    }
    void barrierAll() const {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb,
                             0, nullptr, 0, nullptr);
    }
    // sync=false skips the trailing compute barrier so independent dispatches (same inputs, disjoint
    // outputs) can overlap; caller must barrier() after the last one in the group.
    void dispatch(const char* spv, const std::vector<Bind>& binds, const void* pc, uint32_t pcSize, uint32_t gx,
                  uint32_t gy, uint32_t gz, bool sync = true) const {
        auto* self = const_cast<VkCtx*>(this);
        if (profile) {
            if (qidx + 2 > 4000) throw std::runtime_error("profile query overflow");
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, qidx);
        }
        VkDescriptorSet set = makeSet(binds);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, self->pipe(spv));
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(cmd, pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pcSize, pc);
        vkCmdDispatch(cmd, gx, gy, gz);
        if (sync) barrier();
        if (profile) {
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, qidx + 1);
            self->profNames.push_back(spv);
            self->qidx += 2;
        }
    }
    // --pipe-info helper: dumps VK_KHR_pipeline_executable_properties for one shader pipeline (AMD
    // exposes whatever stats/ISA it wants here; empty list means timings-only tuning on this driver).
    void dumpPipelineInfo(const std::string& spvName) {
        if (!pipeInfoExt) {
            std::printf("[pipe-info] %s: VK_KHR_pipeline_executable_properties not available\n", spvName.c_str());
            return;
        }
        VkPipeline p = pipe(spvName);
        VkPipelineInfoKHR pi{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
        pi.pipeline = p;
        uint32_t n = 0;
        pfnExecProps(dev, &pi, &n, nullptr);
        std::vector<VkPipelineExecutablePropertiesKHR> props(n);
        for (auto& pr : props) pr.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
        uint32_t got = n;
        if (n) pfnExecProps(dev, &pi, &got, props.data());
        std::printf("[pipe-info] %s: %u executable(s)\n", spvName.c_str(), got);
        for (uint32_t i = 0; i < got; ++i) {
            std::printf("  [%u] %s (%s) stages=0x%x subgroup=%u\n", i, props[i].name, props[i].description,
                        unsigned(props[i].stages), props[i].subgroupSize);
            VkPipelineExecutableInfoKHR ei{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
            ei.pipeline = p;
            ei.executableIndex = i;
            uint32_t sn = 0;
            pfnExecStats(dev, &ei, &sn, nullptr);
            std::vector<VkPipelineExecutableStatisticKHR> stats(sn);
            for (auto& st : stats) st.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
            uint32_t sgot = sn;
            if (sn && pfnExecStats(dev, &ei, &sgot, stats.data()) == VK_SUCCESS) {
                for (uint32_t k = 0; k < sgot; ++k) {
                    const auto& st = stats[k];
                    const char* val = "?";
                    char buf[64];
                    if (st.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR) {
                        std::snprintf(buf, sizeof(buf), "%s", st.value.b32 ? "true" : "false");
                        val = buf;
                    } else if (st.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR) {
                        std::snprintf(buf, sizeof(buf), "%lld", (long long)st.value.i64);
                        val = buf;
                    } else if (st.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR) {
                        std::snprintf(buf, sizeof(buf), "%llu", (unsigned long long)st.value.u64);
                        val = buf;
                    } else if (st.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR) {
                        std::snprintf(buf, sizeof(buf), "%.6g", st.value.f64);
                        val = buf;
                    }
                    std::printf("      stat %-28s = %-12s (%s)\n", st.name, val, st.description);
                }
            }
            uint32_t rn = 0;
            pfnExecReps(dev, &ei, &rn, nullptr);
            if (rn) {
                std::vector<VkPipelineExecutableInternalRepresentationKHR> reps(rn);
                for (auto& rp : reps) {
                    rp.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR;
                    rp.pData = nullptr;
                }
                uint32_t rgot = rn;
                if (pfnExecReps(dev, &ei, &rgot, reps.data()) == VK_SUCCESS) {
                    std::vector<std::vector<char>> bufs;
                    for (auto& rp : reps) {
                        if (rp.isText && rp.dataSize > 0) {
                            bufs.emplace_back(rp.dataSize + 1, 0);
                            rp.pData = bufs.back().data();
                        }
                    }
                    if (!bufs.empty() && pfnExecReps(dev, &ei, &rgot, reps.data()) != VK_SUCCESS) bufs.clear();
                    size_t bi = 0;
                    for (auto& rp : reps) {
                        std::printf("      rep  %-28s text=%u size=%zu (%s)\n", rp.name, unsigned(rp.isText),
                                    rp.dataSize, rp.description);
                        if (rp.isText && rp.dataSize > 0 && bi < bufs.size()) {
                            const std::string txt(bufs[bi].data(), std::min<size_t>(rp.dataSize, 600));
                            size_t lines = 0;
                            for (size_t p0 = 0; p0 < txt.size();) {
                                size_t p1 = txt.find('\n', p0);
                                if (p1 == std::string::npos) p1 = txt.size();
                                std::printf("        %.180s\n", txt.substr(p0, p1 - p0).c_str());
                                if (++lines >= 10) break;
                                p0 = p1 + 1;
                            }
                        }
                        if (rp.isText && rp.dataSize > 0) ++bi;
                    }
                }
            }
        }
    }
    void copyBuf(const Buf& src, uint64_t srcOff, const Buf& dst, uint64_t dstOff, uint64_t bytes) const {
        VkBufferCopy cp{srcOff, dstOff, bytes};
        vkCmdCopyBuffer(cmd, src.buf, dst.buf, 1, &cp);
        barrierAll();
    }
};
