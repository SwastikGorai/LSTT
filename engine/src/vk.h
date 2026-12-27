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
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool qpool = VK_NULL_HANDLE;
    VkDescriptorSetLayout descLayout = VK_NULL_HANDLE;
    VkPipelineLayout pipeLayout = VK_NULL_HANDLE;
    VkDescriptorPool descPool = VK_NULL_HANDLE;
    float tsPeriod = 1.0f;
    VkPhysicalDeviceMemoryProperties memProps{};
    std::string shaderDir;
    std::string devName;
    std::unordered_map<std::string, VkPipeline> pipes;
    bool profile = false;
    uint32_t qidx = 0;
    std::vector<std::string> profNames;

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
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        f2.features.shaderInt16 = f2.features.shaderInt16 ? VK_TRUE : VK_FALSE;
        f16i8.shaderFloat16 = f16i8.shaderFloat16 ? VK_TRUE : VK_FALSE;
        f16i8.shaderInt8 = f16i8.shaderInt8 ? VK_TRUE : VK_FALSE;
        b16.storageBuffer16BitAccess = b16.storageBuffer16BitAccess ? VK_TRUE : VK_FALSE;
        b8.storageBuffer8BitAccess = b8.storageBuffer8BitAccess ? VK_TRUE : VK_FALSE;
        dotf.shaderIntegerDotProduct = dotf.shaderIntegerDotProduct ? VK_TRUE : VK_FALSE;

        const float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = qfamily;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.pNext = &f2;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &dev));
        vkGetDeviceQueue(dev, qfamily, 0, &queue);

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = qfamily;
        VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &cmdPool));
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = cmdPool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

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

    Buf makeBuf(size_t bytes) const {
        Buf b{};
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
        return b;
    }

    // Host-visible coherent buffer that stays mapped (for small dynamic params / readbacks).
    Buf makeMappedBuf(size_t bytes, void** mapped) const {
        Buf b{};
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
        VK_CHECK(vkMapMemory(dev, b.mem, 0, bytes, 0, mapped));
        return b;
    }

    void destroyBuf(Buf& b) const {
        if (b.buf) vkDestroyBuffer(dev, b.buf, nullptr);
        if (b.mem) vkFreeMemory(dev, b.mem, nullptr);
        b = Buf{};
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

    template <typename Fn>
    void oneShot(Fn&& fn) const {
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        fn(cmd);
        VK_CHECK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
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
    void dispatch(const char* spv, const std::vector<Bind>& binds, const void* pc, uint32_t pcSize, uint32_t gx,
                  uint32_t gy, uint32_t gz) const {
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
        barrier();
        if (profile) {
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, qidx + 1);
            self->profNames.push_back(spv);
            self->qidx += 2;
        }
    }
    void copyBuf(const Buf& src, uint64_t srcOff, const Buf& dst, uint64_t dstOff, uint64_t bytes) const {
        VkBufferCopy cp{srcOff, dstOff, bytes};
        vkCmdCopyBuffer(cmd, src.buf, dst.buf, 1, &cp);
        barrierAll();
    }
};
