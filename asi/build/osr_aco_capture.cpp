// SPDX-License-Identifier: GPL-3.0-or-later
// OpenSR offline Mesa 26.3.3 ACO capture tool (CPU-only under drm-shim).
// Matches OpenSR runtime's exact 3 Vulkan pipeline layouts (runtime/src/vkc.cpp):
//   - pure BDA (default: osr_pack, osr_ingest, osr_fmtx, rrl_tlay_probe, blk_*, rrl_blk*, rrl_fc*, rrl_head*, k_expo, rrl_expo, ...)
//   - views (*_v: osr_vcheck_v, osr_ingest_v, k_expo_v, rrl_expo_v, hl_*_v, rrl_*_v) -> 16 SRVs + 2 UAVs
//   - tex (*_tv / *_tbv: hl_*_tv, hl_*_tbv, rrl_*_tv, rrl_*_tbv) -> 16 SRVs + 8 UAVs + immutable linear clamp sampler
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

static constexpr uint32_t kViewSrvs = 16;
static constexpr uint32_t kViews = kViewSrvs + 8;

static bool ends_with(const std::string& s, const char* suf) {
    const size_t n = std::strlen(suf);
    return s.size() > n && s.compare(s.size() - n, n, suf) == 0;
}
static bool is_tex_kernel(const std::string& stem) { return ends_with(stem, "_tv") || ends_with(stem, "_tbv"); }
static bool is_views_kernel(const std::string& stem) { return ends_with(stem, "_v") || is_tex_kernel(stem); }

static uint32_t parse_wave_size(const char* raw, const char* src) {
    if (!raw || !*raw) return 32u;
    if (std::strcmp(raw, "32") == 0) return 32u;
    if (std::strcmp(raw, "64") == 0) return 64u;
    throw std::runtime_error(std::string("unsupported wave size in ") + src + ": " + raw + " (expected 32 or 64)");
}

static uint32_t spv_local_size_x(const std::vector<char>& code) {
    if (code.size() < 20 || (code.size() % 4) != 0) throw std::runtime_error("invalid SPIR-V size");
    const size_t nwords = code.size() / 4;
    const auto* w = reinterpret_cast<const uint32_t*>(code.data());
    if (w[0] != 0x07230203u) throw std::runtime_error("invalid SPIR-V magic");
    std::unordered_map<uint32_t, uint32_t> constants;
    uint32_t lit_x = 0, id_x = 0;
    for (size_t p = 5; p < nwords;) {
        const uint32_t wc = w[p] >> 16;
        const uint32_t op = w[p] & 0xFFFFu;
        if (wc == 0 || p + wc > nwords) throw std::runtime_error("invalid SPIR-V instruction");
        if (op == 16 && wc >= 6 && w[p + 2] == 17) {        // OpExecutionMode LocalSize
            lit_x = w[p + 3];
        } else if (op == 331 && wc >= 6 && w[p + 2] == 38) { // OpExecutionModeId LocalSizeId
            id_x = w[p + 3];
        } else if (op == 43 && wc >= 4) {                    // OpConstant
            constants[w[p + 2]] = w[p + 3];
        }
        p += wc;
    }
    const uint32_t wg_x = id_x ? constants[id_x] : lit_x;
    if (wg_x == 0) throw std::runtime_error("missing literal LocalSize.x in SPIR-V");
    return wg_x;
}

static void check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) throw std::runtime_error(std::string(what) + " failed: " + std::to_string(int(r)));
}

int main(int argc, char** argv) {
    try {
        uint32_t wave = parse_wave_size(std::getenv("ONR_ACO_WAVE_SIZE"), "ONR_ACO_WAVE_SIZE");
        std::string spv_path;
        std::string layout_override;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--wave-size") == 0) {
                if (i + 1 >= argc) throw std::runtime_error("--wave-size requires 32 or 64");
                wave = parse_wave_size(argv[++i], "--wave-size");
            } else if (std::strcmp(argv[i], "--layout") == 0) {
                if (i + 1 >= argc) throw std::runtime_error("--layout requires bda, views, or tex");
                layout_override = argv[++i];
            } else if (spv_path.empty()) {
                spv_path = argv[i];
            } else {
                throw std::runtime_error("usage: osr_aco_capture [--wave-size 32|64] [--layout bda|views|tex] shader.spv");
            }
        }
        if (spv_path.empty())
            throw std::runtime_error("usage: osr_aco_capture [--wave-size 32|64] [--layout bda|views|tex] shader.spv");

        const std::string stem = fs::path(spv_path).stem().string();
        std::string layout_kind = layout_override;
        if (layout_kind.empty()) {
            layout_kind = is_tex_kernel(stem) ? "tex" : is_views_kernel(stem) ? "views" : "bda";
        }
        if (layout_kind != "bda" && layout_kind != "views" && layout_kind != "tex") {
            throw std::runtime_error("invalid layout: " + layout_kind);
        }

        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "osr_aco_capture";
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        VkInstance inst = VK_NULL_HANDLE;
        check(vkCreateInstance(&ici, nullptr, &inst), "vkCreateInstance");

        uint32_t nd = 0;
        vkEnumeratePhysicalDevices(inst, &nd, nullptr);
        std::vector<VkPhysicalDevice> devs(nd);
        vkEnumeratePhysicalDevices(inst, &nd, devs.data());
        VkPhysicalDevice phys = VK_NULL_HANDLE;
        VkPhysicalDeviceProperties props{};
        for (auto d : devs) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(d, &p);
            if (p.vendorID == 0x1002) {
                phys = d;
                props = p;
                break;
            }
        }
        if (!phys) throw std::runtime_error("no AMD Vulkan physical device");

        uint32_t ne = 0;
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &ne, nullptr);
        std::vector<VkExtensionProperties> exts(ne);
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &ne, exts.data());
        auto has = [&](const char* e) {
            return std::any_of(exts.begin(), exts.end(), [&](auto& x) { return std::strcmp(x.extensionName, e) == 0; });
        };

        std::vector<const char*> want;
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        VkPhysicalDeviceShaderFloat8FeaturesEXT f8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT};
        VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wx{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR};
        VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &v13};
        VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &v12};
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v11};

        if (has(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) {
            want.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
            cm.pNext = v13.pNext;
            v13.pNext = &cm;
        }
        if (has(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME)) {
            want.push_back(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME);
            f8.pNext = v13.pNext;
            v13.pNext = &f8;
        }
        if (has(VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME)) {
            want.push_back(VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME);
            wx.pNext = v13.pNext;
            v13.pNext = &wx;
        }
        vkGetPhysicalDeviceFeatures2(phys, &f2);

        uint32_t nqf = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, nullptr);
        std::vector<VkQueueFamilyProperties> qf(nqf);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, qf.data());
        uint32_t qfi = 0;
        for (uint32_t i = 0; i < nqf; ++i)
            if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                qfi = i;
                break;
            }
        float prio = 1.f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = qfi;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2};
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = uint32_t(want.size());
        dci.ppEnabledExtensionNames = want.data();
        VkDevice dev = VK_NULL_HANDLE;
        check(vkCreateDevice(phys, &dci, nullptr, &dev), "vkCreateDevice");

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 256};
        VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        lci.pushConstantRangeCount = 1;
        lci.pPushConstantRanges = &pcr;

        VkSampler lin = VK_NULL_HANDLE;
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VkPipelineLayout lay = VK_NULL_HANDLE;
        if (layout_kind != "bda") {
            const bool smp = (layout_kind == "tex");
            if (smp) {
                VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
                sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
                sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                check(vkCreateSampler(dev, &sci, nullptr, &lin), "vkCreateSampler");
            }
            const uint32_t nuav = smp ? (kViews - kViewSrvs) : 2u;
            VkDescriptorSetLayoutBinding db[3] = {
                {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kViewSrvs, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, nuav, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                {2, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, &lin},
            };
            VkDescriptorBindingFlags dflags[3] = {
                VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
                VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
                0,
            };
            VkDescriptorSetLayoutBindingFlagsCreateInfo dfi{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
            dfi.bindingCount = smp ? 3 : 2;
            dfi.pBindingFlags = dflags;
            VkDescriptorSetLayoutCreateInfo ddi{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, &dfi};
            ddi.bindingCount = smp ? 3 : 2;
            ddi.pBindings = db;
            check(vkCreateDescriptorSetLayout(dev, &ddi, nullptr, &dsl), "vkCreateDescriptorSetLayout");
            lci.setLayoutCount = 1;
            lci.pSetLayouts = &dsl;
        }
        check(vkCreatePipelineLayout(dev, &lci, nullptr, &lay), "vkCreatePipelineLayout");

        std::ifstream ifs(spv_path, std::ios::binary);
        if (!ifs) throw std::runtime_error("cannot open " + spv_path);
        std::vector<char> code((std::istreambuf_iterator<char>(ifs)), {});
        if (code.empty() || code.size() % 4 != 0) throw std::runtime_error("bad SPIR-V");

        VkShaderModule mod = VK_NULL_HANDLE;
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = code.size();
        smci.pCode = reinterpret_cast<const uint32_t*>(code.data());
        check(vkCreateShaderModule(dev, &smci, nullptr, &mod), "vkCreateShaderModule");

        const uint32_t wg_x = spv_local_size_x(code);
        // Vulkan VUID-02757: REQUIRE_FULL_SUBGROUPS_BIT requires LocalSize.x to be a multiple of requiredSubgroupSize.
        const bool full_subgroups = (wg_x % wave) == 0;
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
        rss.requiredSubgroupSize = wave;
        VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpi.stage.pNext = &rss;
        cpi.stage.flags = full_subgroups ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0u;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = mod;
        cpi.stage.pName = "main";
        cpi.layout = lay;

        std::printf("capture device: %s (wave=%u, wg_x=%u, full_subgroups=%u, layout=%s)\n",
                    props.deviceName, wave, wg_x, full_subgroups ? 1u : 0u, layout_kind.c_str());

        VkPipeline pipe = VK_NULL_HANDLE;
        check(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe), "vkCreateComputePipelines");

        vkDestroyPipeline(dev, pipe, nullptr);
        vkDestroyShaderModule(dev, mod, nullptr);
        vkDestroyPipelineLayout(dev, lay, nullptr);
        if (dsl) vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
        if (lin) vkDestroySampler(dev, lin, nullptr);
        vkDestroyDevice(dev, nullptr);
        vkDestroyInstance(inst, nullptr);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "osr_aco_capture error: %s\n", e.what());
        return 1;
    }
}
