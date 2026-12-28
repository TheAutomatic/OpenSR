// SPDX-License-Identifier: GPL-3.0-or-later
#include "vk_twin.hpp"

#include "elf_trim.hpp"
#include "gpu.hpp"
#include "vk_instance.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace osr {

namespace {

void check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) throw std::runtime_error(std::string(what) + " failed (" + std::to_string(int(r)) + ")");
}

struct Api {
    PFN_vkCreatePipelineBinariesKHR create = nullptr;
    PFN_vkDestroyPipelineBinaryKHR destroy = nullptr;
    PFN_vkGetPipelineBinaryDataKHR data = nullptr;
    PFN_vkGetPipelineKeyKHR key = nullptr;
    void load(VkDevice d) {
        create = reinterpret_cast<PFN_vkCreatePipelineBinariesKHR>(vkGetDeviceProcAddr(d, "vkCreatePipelineBinariesKHR"));
        destroy = reinterpret_cast<PFN_vkDestroyPipelineBinaryKHR>(vkGetDeviceProcAddr(d, "vkDestroyPipelineBinaryKHR"));
        data = reinterpret_cast<PFN_vkGetPipelineBinaryDataKHR>(vkGetDeviceProcAddr(d, "vkGetPipelineBinaryDataKHR"));
        key = reinterpret_cast<PFN_vkGetPipelineKeyKHR>(vkGetDeviceProcAddr(d, "vkGetPipelineKeyKHR"));
        if (!create || !destroy || !data || !key) throw std::runtime_error("no VK_KHR_pipeline_binary functions");
    }
    // the driver's key of a device: binaries go between devices of the same one
    std::vector<uint8_t> global(VkDevice d) const {
        VkPipelineBinaryKeyKHR k{VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
        check(key(d, nullptr, &k), "vkGetPipelineKeyKHR");
        return {k.key, k.key + std::min<uint32_t>(k.keySize, sizeof k.key)};
    }
};

// a pipeline's binaries in the cache: the device key, then each binary's key and data, every part after its size
void put(std::vector<uint8_t>& o, const void* p, size_t n) {
    const uint32_t s = uint32_t(n);
    o.insert(o.end(), reinterpret_cast<const uint8_t*>(&s), reinterpret_cast<const uint8_t*>(&s) + 4);
    o.insert(o.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n);
}

bool take(const std::vector<uint8_t>& b, size_t& at, const uint8_t*& p, uint32_t& n) {
    if (b.size() - at < 4) return false;
    memcpy(&n, b.data() + at, 4);
    if (b.size() - at - 4 < n) return false;
    p = b.data() + at + 4, at += 4 + size_t(n);
    return true;
}

}  // namespace

bool make_views_layout(VkDevice dev, VkSampler& lin, VkDescriptorSetLayout& set, VkPipelineLayout& layout) {
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
    sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vkCreateSampler(dev, &sci, nullptr, &lin) != VK_SUCCESS) return false;
    const VkDescriptorSetLayoutBinding b[3] = {{0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kViewSrvs, VK_SHADER_STAGE_COMPUTE_BIT},
                                               {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kViews - kViewSrvs, VK_SHADER_STAGE_COMPUTE_BIT},
                                               {2, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, &lin}};
    const VkDescriptorBindingFlags fl[3] = {VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT, VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT, 0};
    VkDescriptorSetLayoutBindingFlagsCreateInfo fi{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
    fi.bindingCount = 3, fi.pBindingFlags = fl;
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, &fi};
    li.bindingCount = 3, li.pBindings = b;
    if (vkCreateDescriptorSetLayout(dev, &li, nullptr, &set) != VK_SUCCESS) return false;
    const VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 256};
    VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl.setLayoutCount = 1, pl.pSetLayouts = &set, pl.pushConstantRangeCount = 1, pl.pPushConstantRanges = &pcr;
    return vkCreatePipelineLayout(dev, &pl, nullptr, &layout) == VK_SUCCESS;
}

struct VkTwin::Impl {
    VkPhysicalDevice gphys = VK_NULL_HANDLE;
    VkDevice game = VK_NULL_HANDLE;
    std::wstring cache;
    Api g, t;
    std::vector<uint8_t> gkey;
    // the twin, made at the first kernel the cache lacks
    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkDescriptorSetLayout uset = VK_NULL_HANDLE, vset = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE, ulayout = VK_NULL_HANDLE, vlayout = VK_NULL_HANDLE;
    VkSampler lin = VK_NULL_HANDLE;

    ~Impl() {
        if (dev) {
            if (layout) vkDestroyPipelineLayout(dev, layout, nullptr);
            if (ulayout) vkDestroyPipelineLayout(dev, ulayout, nullptr);
            if (uset) vkDestroyDescriptorSetLayout(dev, uset, nullptr);
            if (vlayout) vkDestroyPipelineLayout(dev, vlayout, nullptr);
            if (vset) vkDestroyDescriptorSetLayout(dev, vset, nullptr);
            if (lin) vkDestroySampler(dev, lin, nullptr);
            vkDestroyDevice(dev, nullptr);
        }
        if (inst) vkDestroyInstance(inst, nullptr);
    }

    void open() {
        if (vlayout) return;
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "opensr";
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        if (!inst) check(create_instance(ici, &inst), "vkCreateInstance");
        VkPhysicalDeviceIDProperties want{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES}, id = want;
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &want};
        vkGetPhysicalDeviceProperties2(gphys, &p2);
        uint32_t n = 0;
        vkEnumeratePhysicalDevices(inst, &n, nullptr);
        std::vector<VkPhysicalDevice> devs(n);
        vkEnumeratePhysicalDevices(inst, &n, devs.data());
        VkPhysicalDevice phys = VK_NULL_HANDLE;
        for (auto d : devs) {
            p2.pNext = &id;
            vkGetPhysicalDeviceProperties2(d, &p2);
            if (!memcmp(id.deviceUUID, want.deviceUUID, VK_UUID_SIZE) && !memcmp(id.driverUUID, want.driverUUID, VK_UUID_SIZE)) phys = d;
        }
        if (!phys) throw std::runtime_error("the game's GPU is not on our instance");

        vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> exts(n);
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, exts.data());
        std::vector<const char*> on;
        auto ext = [&](const char* e) {
            const bool h = std::any_of(exts.begin(), exts.end(), [&](auto& x) { return !strcmp(x.extensionName, e); });
            if (h) on.push_back(e);
            return h;
        };
        VkPhysicalDevicePipelineBinaryFeaturesKHR pb{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR};
        VkPhysicalDeviceMaintenance5Features m5{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES, &pb};
        VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &m5};
        VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &v13};
        VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &v12};
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v11};
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        VkPhysicalDeviceShaderFloat8FeaturesEXT f8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT};
        VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wl{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR};
        if (!ext(VK_KHR_PIPELINE_BINARY_EXTENSION_NAME) || !ext(VK_KHR_MAINTENANCE_5_EXTENSION_NAME)) throw std::runtime_error("no VK_KHR_pipeline_binary");
        if (ext(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) cm.pNext = v13.pNext, v13.pNext = &cm;
        if (ext(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME)) f8.pNext = v13.pNext, v13.pNext = &f8;
        if (ext(VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME)) wl.pNext = v13.pNext, v13.pNext = &wl;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        f2.features.robustBufferAccess = VK_FALSE;

        vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, nullptr);
        std::vector<VkQueueFamilyProperties> qf(n);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, qf.data());
        const float prio = 1.f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        while (qci.queueFamilyIndex + 1 < n && !(qf[qci.queueFamilyIndex].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++qci.queueFamilyIndex;
        qci.queueCount = 1, qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2};
        dci.queueCreateInfoCount = 1, dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = uint32_t(on.size()), dci.ppEnabledExtensionNames = on.data();
        if (!dev) check(vkCreateDevice(phys, &dci, nullptr, &dev), "vkCreateDevice");
        t.load(dev);
        if (t.global(dev) != gkey) throw std::runtime_error("the driver's pipeline binaries are not for the game's device");

        // the layouts of VkExec::init_common
        const VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 256};
        VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        lci.pushConstantRangeCount = 1, lci.pPushConstantRanges = &pcr;
        if (!layout) check(vkCreatePipelineLayout(dev, &lci, nullptr, &layout), "vkCreatePipelineLayout");
        const VkDescriptorSetLayoutBinding ub{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT};
        VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dli.bindingCount = 1, dli.pBindings = &ub;
        if (!uset) check(vkCreateDescriptorSetLayout(dev, &dli, nullptr, &uset), "vkCreateDescriptorSetLayout");
        lci.setLayoutCount = 1, lci.pSetLayouts = &uset;
        if (!ulayout) check(vkCreatePipelineLayout(dev, &lci, nullptr, &ulayout), "vkCreatePipelineLayout");
        if (!make_views_layout(dev, lin, vset, vlayout)) throw std::runtime_error("the views' layout failed");
    }

    std::vector<uint8_t> compile(const VkShaderModuleCreateInfo& code, VkComputePipelineCreateInfo cpi, bool uniform, bool views) {
        open();
        VkShaderModule mod = VK_NULL_HANDLE;
        check(vkCreateShaderModule(dev, &code, nullptr, &mod), "vkCreateShaderModule");
        VkPipelineCreateFlags2CreateInfoKHR fl{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR};
        fl.flags = VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR;
        cpi.pNext = &fl, cpi.stage.module = mod, cpi.layout = views ? vlayout : uniform ? ulayout : layout;
        VkPipeline pipe = VK_NULL_HANDLE;
        const VkResult r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe);
        vkDestroyShaderModule(dev, mod, nullptr);
        check(r, "vkCreateComputePipelines (twin)");
        VkPipelineBinaryCreateInfoKHR bi{VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR};
        bi.pipeline = pipe;
        VkPipelineBinaryHandlesInfoKHR h{VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR};
        std::vector<VkPipelineBinaryKHR> bins;
        VkResult br = t.create(dev, &bi, nullptr, &h);
        if (br == VK_SUCCESS && h.pipelineBinaryCount) {
            bins.resize(h.pipelineBinaryCount);
            h.pPipelineBinaries = bins.data();
            br = t.create(dev, &bi, nullptr, &h);
        }
        std::vector<uint8_t> blob;
        put(blob, gkey.data(), gkey.size());
        for (auto b : bins) {
            VkPipelineBinaryDataInfoKHR di{VK_STRUCTURE_TYPE_PIPELINE_BINARY_DATA_INFO_KHR};
            di.pipelineBinary = b;
            VkPipelineBinaryKeyKHR k{VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
            size_t n = 0;
            if (br == VK_SUCCESS) br = t.data(dev, &di, &k, &n, nullptr);
            std::vector<uint8_t> d(n);
            if (br == VK_SUCCESS) br = t.data(dev, &di, &k, &n, d.data());
            put(blob, k.key, k.keySize), put(blob, d.data(), n);
            if (b) t.destroy(dev, b, nullptr);
        }
        vkDestroyPipeline(dev, pipe, nullptr);
        check(br, "vkCreatePipelineBinariesKHR (twin)");
        if (bins.empty()) throw std::runtime_error("the driver gave no pipeline binary");
        return blob;
    }

    // VK_NULL_HANDLE: not a blob of this driver, or refused
    VkPipeline bring(const std::vector<uint8_t>& blob, VkComputePipelineCreateInfo cpi) {
        size_t at = 0;
        const uint8_t* p = nullptr;
        uint32_t n = 0;
        if (!take(blob, at, p, n) || std::vector<uint8_t>(p, p + n) != gkey) return VK_NULL_HANDLE;
        std::vector<VkPipelineBinaryKeyKHR> keys;
        std::vector<VkPipelineBinaryDataKHR> data;
        std::vector<std::vector<uint8_t>> elfs;   // the driver's code trimmed as the D3D12 path's (D3dGpu::load)
        static const char* const trim = getenv("OSR_ELF_TRIM");
        while (at < blob.size()) {
            VkPipelineBinaryKeyKHR k{VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
            if (!take(blob, at, p, n) || n > sizeof k.key) return VK_NULL_HANDLE;
            k.keySize = n, memcpy(k.key, p, n);
            if (!take(blob, at, p, n)) return VK_NULL_HANDLE;
            elfs.emplace_back(p, p + n);
            if (const uint32_t m = elf_mach(elfs.back()); (m == 0x48 || m == 0x4e) && !(trim && *trim == '0')) elf_trim(elfs.back());
            keys.push_back(k), data.push_back({n, elfs.back().data()});
        }
        if (keys.empty()) return VK_NULL_HANDLE;
        const VkPipelineBinaryKeysAndDataKHR kd{uint32_t(keys.size()), keys.data(), data.data()};
        VkPipelineBinaryCreateInfoKHR bi{VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR};
        bi.pKeysAndDataInfo = &kd;
        std::vector<VkPipelineBinaryKHR> bins(keys.size());
        VkPipelineBinaryHandlesInfoKHR h{VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR};
        h.pipelineBinaryCount = uint32_t(bins.size()), h.pPipelineBinaries = bins.data();
        VkPipeline pipe = VK_NULL_HANDLE;
        if (g.create(game, &bi, nullptr, &h) == VK_SUCCESS) {
            VkPipelineBinaryInfoKHR pi{VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR};
            pi.binaryCount = uint32_t(bins.size()), pi.pPipelineBinaries = bins.data();
            cpi.pNext = &pi, cpi.stage.module = VK_NULL_HANDLE;
            if (vkCreateComputePipelines(game, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe) != VK_SUCCESS) pipe = VK_NULL_HANDLE;
        }
        for (auto b : bins)
            if (b) g.destroy(game, b, nullptr);
        return pipe;
    }
};

VkTwin::VkTwin(VkPhysicalDevice phys, VkDevice game, std::wstring cache) : p_(std::make_unique<Impl>()) {
    p_->gphys = phys, p_->game = game, p_->cache = std::move(cache);
    p_->g.load(game);
    p_->gkey = p_->g.global(game);
}

VkTwin::~VkTwin() = default;

VkPipeline VkTwin::make(const std::string& spv, uint32_t subgroup, const VkShaderModuleCreateInfo& code, VkComputePipelineCreateInfo cpi,
                        bool uniform, bool views, bool& hit) {
    Impl& x = *p_;
    hit = true;
    if (VkPipeline p = x.bring(cached_elf(x.cache, spv, subgroup), cpi)) return p;
    hit = false;
    const std::vector<uint8_t> blob = x.compile(code, cpi, uniform, views);
    VkPipeline p = x.bring(blob, cpi);
    if (!p) throw std::runtime_error("the game's device refused the pipeline binary");
    store_elf(x.cache, spv, subgroup, blob);
    return p;
}

}  // namespace osr
