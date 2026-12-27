// SPDX-License-Identifier: GPL-3.0-or-later
// Copied from OpenFG gpu/src/vk.cpp (ours, commit 907f283), derived from OpenNR-Denoiser (OpenRR, ours) gpu/src/vk.cpp, commit 3d36ea5 (device pick, feature chain,
// buffers by device address, one pipeline layout with 256 bytes of push constants).
#include "vk.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unordered_map>

namespace osr {

static void check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) throw std::runtime_error(std::string(what) + " failed (" + std::to_string(int(r)) + ")");
}

static constexpr uint32_t kQueries = 1024;

Vk::~Vk() {
    if (!dev_) return;
    vkDeviceWaitIdle(dev_);
    for (auto& k : kernels_) {
        vkDestroyPipeline(dev_, k.pipe, nullptr);
        vkDestroyShaderModule(dev_, k.module, nullptr);
    }
    vkDestroyQueryPool(dev_, qpool_, nullptr);
    vkDestroyPipelineLayout(dev_, layout_, nullptr);
    vkDestroyFence(dev_, fence_, nullptr);
    vkDestroyCommandPool(dev_, pool_, nullptr);
    vkDestroyDevice(dev_, nullptr);
    vkDestroyInstance(inst_, nullptr);
}

void Vk::init() {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "opensr";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    check(vkCreateInstance(&ici, nullptr, &inst_), "vkCreateInstance");
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst_, &n, nullptr);
    std::vector<VkPhysicalDevice> devs(n);
    vkEnumeratePhysicalDevices(inst_, &n, devs.data());
    for (auto d : devs) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(d, &p);
        if (p.vendorID == 0x1002 && p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { phys_ = d; break; }
    }
    if (!phys_ && n) phys_ = devs[0];
    if (!phys_) throw std::runtime_error("no Vulkan device");
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(phys_, &props);
    name = props.deviceName;
    ts_ns_ = props.limits.timestampPeriod;
    vkGetPhysicalDeviceMemoryProperties(phys_, &memp_);

    uint32_t ne = 0;
    vkEnumerateDeviceExtensionProperties(phys_, nullptr, &ne, nullptr);
    std::vector<VkExtensionProperties> exts(ne);
    vkEnumerateDeviceExtensionProperties(phys_, nullptr, &ne, exts.data());
    auto has = [&](const char* e) { return std::any_of(exts.begin(), exts.end(), [&](auto& x) { return !strcmp(x.extensionName, e); }); };
    std::vector<const char*> want;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &v13};
    VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &v12};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v11};
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pe{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
    if (has(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) {
        want.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        v13.pNext = &cm;
    }
    // OSR_ISA=<dir>: the driver's statistics and internal representations (ISA) of every pipeline (as OpenRR's ONR_ISA)
    isa_ = getenv("OSR_ISA") && has(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
    if (isa_) {
        want.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
        pe.pNext = v13.pNext, v13.pNext = &pe;
    }
    VkPhysicalDeviceShaderFloat8FeaturesEXT f8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT};
    if (has(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME)) {
        want.push_back(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME);
        f8.pNext = v13.pNext, v13.pNext = &f8;
    }
    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wx{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR};
    if (has(VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME)) {
        want.push_back(VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME);
        wx.pNext = v13.pNext, v13.pNext = &wx;
    }
    vkGetPhysicalDeviceFeatures2(phys_, &f2);
    coopmat = cm.cooperativeMatrix;
    if (!v12.bufferDeviceAddress || !v12.shaderFloat16 || !v11.storageBuffer16BitAccess || !f2.features.shaderInt64)
        throw std::runtime_error("device lacks bufferDeviceAddress / float16 / 16-bit storage / int64");

    uint32_t nqf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys_, &nqf, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nqf);
    vkGetPhysicalDeviceQueueFamilyProperties(phys_, &nqf, qf.data());
    qfam_ = UINT32_MAX;
    for (uint32_t i = 0; i < nqf; ++i)
        if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && (qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) { qfam_ = i; break; }
    if (qfam_ == UINT32_MAX) throw std::runtime_error("no graphics+compute queue");
    float prio = 1.f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qfam_;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = uint32_t(want.size());
    dci.ppEnabledExtensionNames = want.data();
    check(vkCreateDevice(phys_, &dci, nullptr, &dev_), "vkCreateDevice");
    vkGetDeviceQueue(dev_, qfam_, 0, &queue_);

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = qfam_;
    check(vkCreateCommandPool(dev_, &pci, nullptr, &pool_), "vkCreateCommandPool");
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool_;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    check(vkAllocateCommandBuffers(dev_, &cai, &cmd_), "vkAllocateCommandBuffers");
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    check(vkCreateFence(dev_, &fci, nullptr, &fence_), "vkCreateFence");
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 256};
    VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    lci.pushConstantRangeCount = 1;
    lci.pPushConstantRanges = &pcr;
    check(vkCreatePipelineLayout(dev_, &lci, nullptr, &layout_), "vkCreatePipelineLayout");
    VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpi.queryCount = kQueries;
    check(vkCreateQueryPool(dev_, &qpi, nullptr, &qpool_), "vkCreateQueryPool");
}

Buffer Vk::create(VkDeviceSize size) {
    Buffer b;
    b.size = size;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = std::max<VkDeviceSize>(size, 256);
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    check(vkCreateBuffer(dev_, &bci, nullptr, &b.buf), "vkCreateBuffer");
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev_, b.buf, &req);
    const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t type = UINT32_MAX;
    for (VkMemoryPropertyFlags want : {host | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, host}) {
        for (uint32_t i = 0; i < memp_.memoryTypeCount && type == UINT32_MAX; ++i)
            if ((req.memoryTypeBits & (1u << i)) && (memp_.memoryTypes[i].propertyFlags & want) == want) type = i;
        if (type != UINT32_MAX) {
            device_local_mapped = want & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
            break;
        }
    }
    if (type == UINT32_MAX) throw std::runtime_error("no host-visible memory type");
    VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &afi};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = type;
    check(vkAllocateMemory(dev_, &mai, nullptr, &b.mem), "vkAllocateMemory");
    vkBindBufferMemory(dev_, b.buf, b.mem, 0);
    check(vkMapMemory(dev_, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map), "vkMapMemory");
    VkBufferDeviceAddressInfo dai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    dai.buffer = b.buf;
    b.addr = vkGetBufferDeviceAddress(dev_, &dai);
    return b;
}

void Vk::destroy(Buffer& b) {
    if (b.buf) vkDestroyBuffer(dev_, b.buf, nullptr);
    if (b.mem) vkFreeMemory(dev_, b.mem, nullptr);
    b = Buffer{};
}

static uint32_t spv_local_size_x(const std::vector<char>& code) {
    if (code.size() < 20 || (code.size() % 4) != 0) return 0;
    const size_t nwords = code.size() / 4;
    const auto* w = reinterpret_cast<const uint32_t*>(code.data());
    if (w[0] != 0x07230203u) return 0;
    std::unordered_map<uint32_t, uint32_t> constants;
    uint32_t lit_x = 0, id_x = 0;
    for (size_t p = 5; p < nwords;) {
        const uint32_t wc = w[p] >> 16;
        const uint32_t op = w[p] & 0xFFFFu;
        if (wc == 0 || p + wc > nwords) return 0;
        if (op == 16 && wc >= 6 && w[p + 2] == 17) {        // OpExecutionMode LocalSize
            lit_x = w[p + 3];
        } else if (op == 331 && wc >= 6 && w[p + 2] == 38) { // OpExecutionModeId LocalSizeId
            id_x = w[p + 3];
        } else if (op == 43 && wc >= 4) {                    // OpConstant
            constants[w[p + 2]] = w[p + 3];
        }
        p += wc;
    }
    return id_x ? constants[id_x] : lit_x;
}

Kernel Vk::load(const std::string& path, uint32_t subgroup) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<char> code((std::istreambuf_iterator<char>(f)), {});
    Kernel k;
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = code.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(code.data());
    check(vkCreateShaderModule(dev_, &smi, nullptr, &k.module), "vkCreateShaderModule");
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    rss.requiredSubgroupSize = subgroup;
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, subgroup ? &rss : nullptr};
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = k.module;
    cpi.stage.pName = "main";
    if (subgroup) {
        const uint32_t wx = spv_local_size_x(code);
        // Vulkan VUID-02757: REQUIRE_FULL_SUBGROUPS_BIT requires LocalSize.x to be a multiple of requiredSubgroupSize.
        if (wx && (wx % subgroup) == 0)
            cpi.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    }
    cpi.layout = layout_;
    if (isa_) cpi.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR | VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
    check(vkCreateComputePipelines(dev_, VK_NULL_HANDLE, 1, &cpi, nullptr, &k.pipe), ("pipeline " + path).c_str());
    if (isa_) {   // dump as OpenNR-Denoiser gpu/src/vk.cpp (OpenRR, ours, commit 3d36ea5)
        VkPipelineExecutableInfoKHR ei{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
        ei.pipeline = k.pipe;
        std::string stem = std::string(getenv("OSR_ISA")) + "/" + std::filesystem::path(path).stem().string();
        auto st = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(vkGetDeviceProcAddr(dev_, "vkGetPipelineExecutableStatisticsKHR"));
        uint32_t n = 0;
        if (st && st(dev_, &ei, &n, nullptr) == VK_SUCCESS && n) {
            std::vector<VkPipelineExecutableStatisticKHR> v(n, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
            st(dev_, &ei, &n, v.data());
            std::ofstream o(stem + ".stats.txt");
            for (auto& x : v)
                if (x.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR) o << x.name << " " << x.value.u64 << '\n';
        }
        auto ir = reinterpret_cast<PFN_vkGetPipelineExecutableInternalRepresentationsKHR>(vkGetDeviceProcAddr(dev_, "vkGetPipelineExecutableInternalRepresentationsKHR"));
        n = 0;
        if (ir && ir(dev_, &ei, &n, nullptr) == VK_SUCCESS && n) {
            std::vector<VkPipelineExecutableInternalRepresentationKHR> rs(n, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR});
            ir(dev_, &ei, &n, rs.data());
            std::vector<std::vector<char>> data(n);
            for (uint32_t i = 0; i < n; ++i) data[i].resize(rs[i].dataSize), rs[i].pData = data[i].data();
            ir(dev_, &ei, &n, rs.data());
            for (uint32_t i = 0; i < n; ++i) {
                std::ofstream o(stem + "." + std::to_string(i) + ".txt", std::ios::binary);
                o << rs[i].name << '\n' << rs[i].description << '\n';
                o.write(data[i].data(), std::streamsize(data[i].size()));
            }
        }
    }
    kernels_.push_back(k);
    return k;
}

void Vk::begin() {
    vkResetCommandBuffer(cmd_, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd_, &bi);
    vkCmdResetQueryPool(cmd_, qpool_, 0, kQueries);
    nq_ = 0;
}

void Vk::dispatch(const Kernel& k, const void* push, uint32_t size, uint32_t gx, uint32_t gy, uint32_t gz) {
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, k.pipe);
    vkCmdPushConstants(cmd_, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, size, push);
    vkCmdDispatch(cmd_, gx, gy, gz);
}

void Vk::barrier() {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
}

void Vk::fill(const Buffer& b, uint32_t value) {
    vkCmdFillBuffer(cmd_, b.buf, 0, VK_WHOLE_SIZE, value);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

void Vk::copy(const Buffer& dst, const Buffer& src, VkDeviceSize size) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    VkBufferCopy r{0, 0, size};
    vkCmdCopyBuffer(cmd_, src.buf, dst.buf, 1, &r);
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

void Vk::stamp() {
    if (nq_ < kQueries) vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool_, nq_++);
}

std::vector<double> Vk::submit() {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    vkEndCommandBuffer(cmd_);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd_;
    check(vkQueueSubmit(queue_, 1, &si, fence_), "vkQueueSubmit");
    check(vkWaitForFences(dev_, 1, &fence_, VK_TRUE, 20ull * 1000 * 1000 * 1000), "vkWaitForFences");
    vkResetFences(dev_, 1, &fence_);
    std::vector<double> ms;
    if (nq_) {
        std::vector<uint64_t> t(nq_);
        check(vkGetQueryPoolResults(dev_, qpool_, 0, nq_, nq_ * 8, t.data(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
              "vkGetQueryPoolResults");
        for (auto v : t) ms.push_back(double(v - t[0]) * ts_ns_ * 1e-6);
    }
    return ms;
}

}  // namespace osr
