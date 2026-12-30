// SPDX-License-Identifier: GPL-3.0-or-later
// Copied from OpenFG runtime/src/vkc.cpp (ours, commit d6d22ad). VkCompiler: device pick by LUID and the feature chain from gpu_fg/src/vk.cpp; pipeline_elf as OpenRR
// (OpenNR-Denoiser gpu/src/vk.cpp Device::pipeline_elf, ours, commit 3d36ea5).
#include "gpu.hpp"
#include "path_u8.hpp"
#include "vk_instance.hpp"

#ifdef OPENSR_VK_LAZY
extern "C" void osr_vk_load(void);
#endif

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unordered_map>

namespace osr {

struct VkCompiler::Impl {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout vset = VK_NULL_HANDLE, tset = VK_NULL_HANDLE;   // set 0 of the *_v / *_tv kernels
    VkPipelineLayout vlayout = VK_NULL_HANDLE, tlayout = VK_NULL_HANDLE;
    VkSampler lin = VK_NULL_HANDLE;   // the *_tv kernels' immutable linear clamp sampler (in their code, no descriptor)
    PFN_vkGetPipelineExecutableInternalRepresentationsKHR ir = nullptr;
};

static void check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) throw std::runtime_error(std::string(what) + " failed (" + std::to_string(int(r)) + ")");
}

// VK_AMD_shader_core_properties2 gives the active units (harvested parts as they are sold), else
// VK_AMD_shader_core_properties: engines x arrays per engine x units per array; 0 without either
static uint32_t active_cus(VkPhysicalDevice d) {
    uint32_t ne = 0;
    vkEnumerateDeviceExtensionProperties(d, nullptr, &ne, nullptr);
    std::vector<VkExtensionProperties> exts(ne);
    vkEnumerateDeviceExtensionProperties(d, nullptr, &ne, exts.data());
    auto has = [&](const char* e) { return std::any_of(exts.begin(), exts.end(), [&](auto& x) { return !strcmp(x.extensionName, e); }); };
    const bool h1 = has(VK_AMD_SHADER_CORE_PROPERTIES_EXTENSION_NAME), h2 = has(VK_AMD_SHADER_CORE_PROPERTIES_2_EXTENSION_NAME);
    VkPhysicalDeviceShaderCorePropertiesAMD c1{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_AMD};
    VkPhysicalDeviceShaderCoreProperties2AMD c2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_2_AMD};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    if (h1) c1.pNext = p2.pNext, p2.pNext = &c1;
    if (h2) c2.pNext = p2.pNext, p2.pNext = &c2;
    vkGetPhysicalDeviceProperties2(d, &p2);
    if (h2 && c2.activeComputeUnitCount) return c2.activeComputeUnitCount;
    return h1 ? c1.shaderEngineCount * c1.shaderArraysPerEngineCount * c1.computeUnitsPerShaderArray : 0;
}

bool vk_compute_units(const uint8_t luid[8], uint32_t& n) {
#ifdef OPENSR_VK_LAZY
    osr_vk_load();
#endif
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "opensr";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    if (create_instance(ici, &inst) != VK_SUCCESS) return false;
    uint32_t nd = 0;
    vkEnumeratePhysicalDevices(inst, &nd, nullptr);
    std::vector<VkPhysicalDevice> devs(nd);
    vkEnumeratePhysicalDevices(inst, &nd, devs.data());
    bool found = false;
    for (auto d : devs) {
        VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
        vkGetPhysicalDeviceProperties2(d, &p2);
        if (!found && id.deviceLUIDValid && !memcmp(id.deviceLUID, luid, VK_LUID_SIZE)) n = active_cus(d), found = true;
    }
    vkDestroyInstance(inst, nullptr);
    return found;
}

VkCompiler::VkCompiler() : p_(std::make_unique<Impl>()) {}

VkCompiler::~VkCompiler() {
    if (p_->dev) {
        vkDestroyPipelineLayout(p_->dev, p_->layout, nullptr);
        if (p_->vlayout) vkDestroyPipelineLayout(p_->dev, p_->vlayout, nullptr);
        if (p_->vset) vkDestroyDescriptorSetLayout(p_->dev, p_->vset, nullptr);
        if (p_->tlayout) vkDestroyPipelineLayout(p_->dev, p_->tlayout, nullptr);
        if (p_->tset) vkDestroyDescriptorSetLayout(p_->dev, p_->tset, nullptr);
        if (p_->lin) vkDestroySampler(p_->dev, p_->lin, nullptr);
        vkDestroyDevice(p_->dev, nullptr);
    }
    if (p_->inst) vkDestroyInstance(p_->inst, nullptr);
}

bool VkCompiler::init(const uint8_t luid[8], std::string& err) {
    try {
#ifdef OPENSR_VK_LAZY
        osr_vk_load();
#endif
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "opensr";
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        check(create_instance(ici, &p_->inst), "vkCreateInstance");
        uint32_t n = 0;
        vkEnumeratePhysicalDevices(p_->inst, &n, nullptr);
        std::vector<VkPhysicalDevice> devs(n);
        vkEnumeratePhysicalDevices(p_->inst, &n, devs.data());
        // Wine / Proton: RADV may come without a Win32 LUID; then the one AMD device without one is the adapter
        VkPhysicalDevice lone = VK_NULL_HANDLE;
        int no_luid = 0;
        const auto take = [&](VkPhysicalDevice d) {
            VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
            VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &drv};
            vkGetPhysicalDeviceProperties2(d, &p2);
            p_->phys = d;
            name = p2.properties.deviceName;
            vendor = p2.properties.vendorID;
            driver_version = p2.properties.driverVersion;
            driver_info = drv.driverInfo;
        };
        for (auto d : devs) {
            VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
            VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
            vkGetPhysicalDeviceProperties2(d, &p2);
            bool match = luid ? (id.deviceLUIDValid && !memcmp(id.deviceLUID, luid, VK_LUID_SIZE))
                              : (p2.properties.vendorID == 0x1002 && p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);
            if (match && !p_->phys) take(d);
            if (p2.properties.vendorID == 0x1002 && !id.deviceLUIDValid) lone = d, ++no_luid;
        }
        if (!p_->phys && luid && no_luid == 1) take(lone);
        if (!p_->phys) throw std::runtime_error(luid ? "no Vulkan device with the adapter's LUID" : "no AMD Vulkan device");
        if (vendor != 0x1002) throw std::invalid_argument("GPU " + name + " is not an AMD Radeon");
        cus = active_cus(p_->phys);

        uint32_t ne = 0;
        vkEnumerateDeviceExtensionProperties(p_->phys, nullptr, &ne, nullptr);
        std::vector<VkExtensionProperties> exts(ne);
        vkEnumerateDeviceExtensionProperties(p_->phys, nullptr, &ne, exts.data());
        auto has = [&](const char* e) { return std::any_of(exts.begin(), exts.end(), [&](auto& x) { return !strcmp(x.extensionName, e); }); };
        if (!has(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME)) throw std::runtime_error("no VK_KHR_pipeline_executable_properties");
        std::vector<const char*> want{VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME};
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pe{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
        VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &pe};
        VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &v13};
        VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &v12};
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v11};
        if (has(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) {
            want.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
            pe.pNext = &cm;
        }
        VkPhysicalDeviceShaderFloat8FeaturesEXT f8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT};
        if (has(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME) && !env_flag_on("OSR_NO_FP8")) {   // RDNA4: E4M3 WMMA for the RRLite blocks
            want.push_back(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME);
            f8.pNext = v13.pNext, v13.pNext = &f8;
        }
        // the FP8 blocks alias their per-window LDS (GL_EXT_shared_memory_block: x / RMSNorm output / O / V / P in one region)
        VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wx{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR};
        if (has(VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME) && !env_flag_on("OSR_NO_FP8")) {
            want.push_back(VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME);
            wx.pNext = v13.pNext, v13.pNext = &wx;
        }
        vkGetPhysicalDeviceFeatures2(p_->phys, &f2);
        coopmat = cm.cooperativeMatrix;
        fp8 = f8.shaderFloat8 && f8.shaderFloat8CooperativeMatrix && v12.shaderInt8 && wx.workgroupMemoryExplicitLayout &&
              wx.workgroupMemoryExplicitLayout8BitAccess && wx.workgroupMemoryExplicitLayout16BitAccess;
        if (!coopmat) throw std::runtime_error("no cooperative matrices (the network kernels need them)");
        if (!v12.shaderBufferInt64Atomics || !f2.features.shaderFloat64 || !v12.bufferDeviceAddress || !v12.shaderFloat16 ||
            !v11.storageBuffer16BitAccess || !f2.features.shaderInt64 || !pe.pipelineExecutableInfo)
            throw std::runtime_error("the Vulkan device lacks int64 atomics / float64 / float16 / 16-bit storage / int64 / executable info");
        float prio = 1.f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        uint32_t nqf = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(p_->phys, &nqf, nullptr);
        std::vector<VkQueueFamilyProperties> qf(nqf);
        vkGetPhysicalDeviceQueueFamilyProperties(p_->phys, &nqf, qf.data());
        for (uint32_t i = 0; i < nqf; ++i)
            if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qci.queueFamilyIndex = i; break; }
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2};
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = uint32_t(want.size());
        dci.ppEnabledExtensionNames = want.data();
        check(vkCreateDevice(p_->phys, &dci, nullptr, &p_->dev), "vkCreateDevice");
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 256};
        VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        lci.pushConstantRangeCount = 1;
        lci.pPushConstantRanges = &pcr;
        check(vkCreatePipelineLayout(p_->dev, &lci, nullptr, &p_->layout), "vkCreatePipelineLayout");
        // the *_v kernels: kViewSrvs sampled images then 2 storage images (OpenRR's d3d_layout_); the *_tv kernels:
        // kViews - kViewSrvs storage images and the immutable sampler (layout from TheAutomatic's OpenSR fork, c64c436)
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
        sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        check(vkCreateSampler(p_->dev, &sci, nullptr, &p_->lin), "vkCreateSampler");
        auto set = [&](uint32_t nuav, bool smp, VkDescriptorSetLayout& s, VkPipelineLayout& l) {
            VkDescriptorSetLayoutBinding db[3] = {{0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kViewSrvs, VK_SHADER_STAGE_COMPUTE_BIT},
                                                  {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, nuav, VK_SHADER_STAGE_COMPUTE_BIT},
                                                  {2, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, &p_->lin}};
            VkDescriptorBindingFlags dflags[3] = {VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT, VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT, 0};
            VkDescriptorSetLayoutBindingFlagsCreateInfo dfi{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
            dfi.bindingCount = smp ? 3 : 2;
            dfi.pBindingFlags = dflags;
            VkDescriptorSetLayoutCreateInfo ddi{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, &dfi};
            ddi.bindingCount = smp ? 3 : 2;
            ddi.pBindings = db;
            check(vkCreateDescriptorSetLayout(p_->dev, &ddi, nullptr, &s), "vkCreateDescriptorSetLayout");
            lci.setLayoutCount = 1;
            lci.pSetLayouts = &s;
            check(vkCreatePipelineLayout(p_->dev, &lci, nullptr, &l), "vkCreatePipelineLayout");
        };
        set(2, false, p_->vset, p_->vlayout);
        set(kViews - kViewSrvs, true, p_->tset, p_->tlayout);
        p_->ir = reinterpret_cast<PFN_vkGetPipelineExecutableInternalRepresentationsKHR>(
            vkGetDeviceProcAddr(p_->dev, "vkGetPipelineExecutableInternalRepresentationsKHR"));
        if (!p_->ir) throw std::runtime_error("no vkGetPipelineExecutableInternalRepresentationsKHR");
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

uint32_t elf_mach(const std::vector<uint8_t>& elf) {
    if (elf.size() < 64 || memcmp(elf.data(), "" "ELF", 4) || elf[4] != 2) return 0;
    uint16_t machine = 0;
    uint32_t flags = 0;
    memcpy(&machine, elf.data() + 18, 2);
    memcpy(&flags, elf.data() + 48, 4);
    return machine == 224 ? (flags & 0xff) : 0;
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

std::vector<uint8_t> VkCompiler::pipeline_elf(const std::string& path, uint32_t subgroup) {
    const std::filesystem::path sp = osr::u8::path(path);
    std::ifstream f(sp, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<char> code((std::istreambuf_iterator<char>(f)), {});
    if (code.empty() || (code.size() % 4) != 0) throw std::runtime_error("invalid SPIR-V size: " + path);
    VkShaderModule mod = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo sci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    sci.codeSize = code.size();
    sci.pCode = reinterpret_cast<const uint32_t*>(code.data());
    check(vkCreateShaderModule(p_->dev, &sci, nullptr, &mod), "vkCreateShaderModule");
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = mod;
    cpi.stage.pName = "main";
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    rss.requiredSubgroupSize = subgroup;
    if (subgroup) {
        cpi.stage.pNext = &rss;
        const uint32_t wx = spv_local_size_x(code);
        // Vulkan VUID-02757: REQUIRE_FULL_SUBGROUPS_BIT requires LocalSize.x to be a multiple of requiredSubgroupSize.
        if (wx && (wx % subgroup) == 0)
            cpi.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    }
    const std::string stem = osr::u8::text(sp.stem());
    cpi.layout = tex_kernel(stem) ? p_->tlayout : views_kernel(stem) ? p_->vlayout : p_->layout;
    cpi.flags = VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult r = vkCreateComputePipelines(p_->dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe);
    std::vector<uint8_t> elf;
    if (r == VK_SUCCESS) {
        VkPipelineExecutableInfoKHR ei{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
        ei.pipeline = pipe;
        uint32_t n = 0;
        if (p_->ir(p_->dev, &ei, &n, nullptr) == VK_SUCCESS && n) {
            std::vector<VkPipelineExecutableInternalRepresentationKHR> rs(n, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR});
            p_->ir(p_->dev, &ei, &n, rs.data());
            std::vector<std::vector<uint8_t>> data(n);
            for (uint32_t i = 0; i < n; ++i) data[i].resize(rs[i].dataSize), rs[i].pData = data[i].data();
            p_->ir(p_->dev, &ei, &n, rs.data());
            const uint8_t magic[] = {0x7f, 'E', 'L', 'F'};
            for (uint32_t i = 0; i < n && elf.empty(); ++i) {
                auto at = std::search(data[i].begin(), data[i].end(), magic, magic + 4);
                if (!strncmp(rs[i].name, "ELF", 3) && at != data[i].end()) elf.assign(at, data[i].end());
            }
        }
        vkDestroyPipeline(p_->dev, pipe, nullptr);
    }
    vkDestroyShaderModule(p_->dev, mod, nullptr);
    check(r, ("vkCreateComputePipelines " + path).c_str());
    return elf;
}

}  // namespace osr
