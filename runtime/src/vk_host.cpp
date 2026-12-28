// SPDX-License-Identifier: GPL-3.0-or-later
// The Vulkan host backend's device setup (docs/FASE9-VULKAN.md), after OpenRR runtime/src/vk_host.cpp (ours): the
// extensions and features of the kernels' SPIR-V and one queue of our own, added to a Vulkan game's VkDeviceCreateInfo
// at its vkCreateDevice. A feature the game's chain already has a structure for is switched on there and put back by
// finish; the others come in structures of our own ahead of the chain. Another runtime may have prepared the create
// info before us (OptiScaler: OpenFG, OpenRR): its structures and queues are taken as the game's.
#define NOMINMAX
#include "vk_host.hpp"

#ifdef OPENSR_VK_LAZY
extern "C" void osr_vk_load(void);
#endif

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

namespace osr::vk_host {

namespace {

std::mutex g_m;
std::map<VkDevice, DeviceInfo> g_devices;

template <class T> T* chain_find(const void* p, VkStructureType s) {
    for (auto* b = static_cast<const VkBaseInStructure*>(p); b; b = b->pNext)
        if (b->sType == s) return reinterpret_cast<T*>(const_cast<VkBaseInStructure*>(b));
    return nullptr;
}

struct Setup {
    VkDeviceCreateInfo out{};
    std::vector<const char*> exts;
    std::vector<VkDeviceQueueCreateInfo> queues;
    std::vector<std::vector<float>> prios;
    std::vector<std::pair<VkBool32*, VkBool32>> undo;   // fields of the game's structures switched on, with their value
    VkPhysicalDeviceFeatures core{};
    VkPhysicalDevice16BitStorageFeatures s16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
    VkPhysicalDeviceShaderFloat16Int8Features f16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
    VkPhysicalDeviceBufferDeviceAddressFeatures bda{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
    VkPhysicalDeviceVulkanMemoryModelFeatures vmm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES};
    VkPhysicalDeviceHostQueryResetFeatures hqr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES};
    VkPhysicalDeviceScalarBlockLayoutFeatures sbl{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES};
    VkPhysicalDeviceSubgroupSizeControlFeatures ssc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES};
    VkPhysicalDeviceShaderIntegerDotProductFeatures dot{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES};
    VkPhysicalDeviceDescriptorIndexingFeatures di{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceShaderFloat8FeaturesEXT f8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT};
    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wl{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR};
    VkPhysicalDeviceMaintenance5Features m5{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES};
    VkPhysicalDevicePipelineBinaryFeaturesKHR pb{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR};
    DeviceInfo info;

    void on(VkBool32& v) {
        if (!v) undo.push_back({&v, v}), v = VK_TRUE;
    }
    // a structure of ours ahead of the chain, unless the chain has one of its kind
    template <class T> T& own(T& s) {
        if (T* g = chain_find<T>(out.pNext, s.sType)) return *g;
        s.pNext = const_cast<void*>(out.pNext);
        out.pNext = &s;
        return s;
    }
    // a promoted feature: in the game's Vulkan1x structure when it passes one, else in the extension's
    template <class V, class T> void promoted(VkStructureType vs, VkBool32 V::*vm, T& mine, VkBool32 T::*tm) {
        if (V* v = chain_find<V>(out.pNext, vs)) on(v->*vm);
        else on(own(mine).*tm);
    }
};

bool has_ext(const std::vector<VkExtensionProperties>& e, const char* n) {
    return std::any_of(e.begin(), e.end(), [&](const VkExtensionProperties& x) { return !strcmp(x.extensionName, n); });
}

}  // namespace

bool prepare(VkPhysicalDevice phys, const VkDeviceCreateInfo* in, VkDeviceCreateInfo* out, void** token, std::string& why) {
#ifdef OPENSR_VK_LAZY
    osr_vk_load();
#endif
    *out = *in;
    *token = nullptr;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(phys, &props);
    if (props.vendorID != 0x1002) return why = std::string(props.deviceName) + " is not an AMD Radeon", false;
    if (props.apiVersion < VK_API_VERSION_1_3) return why = "the GPU's Vulkan is older than 1.3", false;
    for (uint32_t i = 0; i < in->enabledExtensionCount; ++i)   // it excludes the core buffer addresses of the kernels
        if (!strcmp(in->ppEnabledExtensionNames[i], VK_EXT_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME))
            return why = "the game enables VK_EXT_buffer_device_address", false;
    if (in->pEnabledFeatures && chain_find<VkPhysicalDeviceFeatures2>(in->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2))
        return why = "the game's create info has pEnabledFeatures and VkPhysicalDeviceFeatures2", false;

    uint32_t ne = 0;
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &ne, nullptr);
    std::vector<VkExtensionProperties> exts(ne);
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &ne, exts.data());
    const bool has_cm = has_ext(exts, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME), has_f8 = has_ext(exts, VK_EXT_SHADER_FLOAT8_EXTENSION_NAME),
               has_wl = has_ext(exts, VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME);

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceShaderFloat8FeaturesEXT f8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT};
    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wl{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR};
    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &v13};
    VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &v12};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v11};
    if (has_cm) cm.pNext = v13.pNext, v13.pNext = &cm;
    if (has_f8) f8.pNext = v13.pNext, v13.pNext = &f8;
    if (has_wl) wl.pNext = v13.pNext, v13.pNext = &wl;
    // AMD's own driver only: Mesa has no profile by the game's name in its compiler, and reads other kernels
    VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &drv};
    vkGetPhysicalDeviceProperties2(phys, &p2);
    VkPhysicalDeviceMaintenance5Features m5{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES};
    VkPhysicalDevicePipelineBinaryFeaturesKHR pb{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR, &m5};
    const char* tw = getenv("OSR_VK_TWIN");   // 0: the kernels compiled on the game's device (A/B)
    const bool has_pb = drv.driverID != VK_DRIVER_ID_MESA_RADV && !(tw && *tw == '0') && has_ext(exts, VK_KHR_PIPELINE_BINARY_EXTENSION_NAME) &&
                        has_ext(exts, VK_KHR_MAINTENANCE_5_EXTENSION_NAME);
    if (has_pb) m5.pNext = v13.pNext, v13.pNext = &pb;
    vkGetPhysicalDeviceFeatures2(phys, &f2);
    if (!f2.features.shaderInt64 || !f2.features.shaderInt16 || !v11.storageBuffer16BitAccess || !v12.shaderFloat16 || !v12.bufferDeviceAddress ||
        !v12.hostQueryReset || !v13.subgroupSizeControl || !v13.computeFullSubgroups)
        return why = "the GPU lacks int64 / int16 / 16-bit storage / float16 / buffer addresses / query reset / subgroup size control", false;

    auto st = std::make_unique<Setup>();
    Setup& s = *st;
    s.out = *in;
    s.info.coopmat = has_cm && cm.cooperativeMatrix;
    s.info.fp8 = s.info.coopmat && has_f8 && f8.shaderFloat8 && f8.shaderFloat8CooperativeMatrix && !getenv("OSR_NO_FP8");

    // our queue: a compute family with one left, one without graphics first
    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qf.data());
    s.queues.assign(in->pQueueCreateInfos, in->pQueueCreateInfos + in->queueCreateInfoCount);
    int pick = -1;
    for (int pass = 0; pass < 2 && pick < 0; ++pass)
        for (uint32_t f = 0; f < nq && pick < 0; ++f) {
            if (!(qf[f].queueFlags & VK_QUEUE_COMPUTE_BIT) || !qf[f].timestampValidBits || (!pass && (qf[f].queueFlags & VK_QUEUE_GRAPHICS_BIT))) continue;
            uint32_t n = 0;
            bool flagged = false;
            for (auto& q : s.queues)
                if (q.queueFamilyIndex == f) n += q.queueCount, flagged |= q.flags != 0;
            if (!flagged && n < qf[f].queueCount) pick = int(f), s.info.index = n;
        }
    if (pick < 0) return why = "no queue family has a queue left for the runtime", false;
    s.info.family = uint32_t(pick);
    s.prios.resize(s.queues.size() + 1);
    bool bumped = false;
    for (size_t i = 0; i < s.queues.size(); ++i) {
        auto& q = s.queues[i];
        s.prios[i].assign(q.pQueuePriorities, q.pQueuePriorities + q.queueCount);
        if (q.queueFamilyIndex == s.info.family && !bumped) {
            s.prios[i].push_back(*std::min_element(s.prios[i].begin(), s.prios[i].end()));
            ++q.queueCount, bumped = true;
        }
        q.pQueuePriorities = s.prios[i].data();
    }
    if (!bumped) {
        s.prios.back() = {0.5f};
        VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        q.queueFamilyIndex = s.info.family, q.queueCount = 1, q.pQueuePriorities = s.prios.back().data();
        s.queues.push_back(q);
    }
    s.out.queueCreateInfoCount = uint32_t(s.queues.size());
    s.out.pQueueCreateInfos = s.queues.data();

    s.exts.assign(in->ppEnabledExtensionNames, in->ppEnabledExtensionNames + in->enabledExtensionCount);
    auto ext = [&](const char* n) {
        if (std::none_of(s.exts.begin(), s.exts.end(), [&](const char* e) { return !strcmp(e, n); })) s.exts.push_back(n);
    };
    if (s.info.coopmat) ext(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    if (s.info.fp8) ext(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME);
    if (has_wl && wl.workgroupMemoryExplicitLayout) ext(VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME);
    s.info.binaries = has_pb && pb.pipelineBinaries && m5.maintenance5;
    if (s.info.binaries) ext(VK_KHR_MAINTENANCE_5_EXTENSION_NAME), ext(VK_KHR_PIPELINE_BINARY_EXTENSION_NAME);
    s.out.enabledExtensionCount = uint32_t(s.exts.size());
    s.out.ppEnabledExtensionNames = s.exts.data();

    VkPhysicalDeviceFeatures* core = nullptr;
    if (auto* g2 = chain_find<VkPhysicalDeviceFeatures2>(s.out.pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2)) core = &g2->features;
    else {
        if (in->pEnabledFeatures) s.core = *in->pEnabledFeatures;
        s.out.pEnabledFeatures = core = &s.core;
    }
    s.on(core->shaderInt64), s.on(core->shaderInt16);
    if (f2.features.shaderStorageImageWriteWithoutFormat) s.on(core->shaderStorageImageWriteWithoutFormat);

    using V11 = VkPhysicalDeviceVulkan11Features;
    using V12 = VkPhysicalDeviceVulkan12Features;
    using V13 = VkPhysicalDeviceVulkan13Features;
    constexpr auto S11 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, S12 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                   S13 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    s.promoted(S11, &V11::storageBuffer16BitAccess, s.s16, &VkPhysicalDevice16BitStorageFeatures::storageBuffer16BitAccess);
    s.promoted(S12, &V12::shaderFloat16, s.f16, &VkPhysicalDeviceShaderFloat16Int8Features::shaderFloat16);
    if (v12.shaderInt8) s.promoted(S12, &V12::shaderInt8, s.f16, &VkPhysicalDeviceShaderFloat16Int8Features::shaderInt8);
    s.promoted(S12, &V12::bufferDeviceAddress, s.bda, &VkPhysicalDeviceBufferDeviceAddressFeatures::bufferDeviceAddress);
    s.promoted(S12, &V12::hostQueryReset, s.hqr, &VkPhysicalDeviceHostQueryResetFeatures::hostQueryReset);
    if (v12.vulkanMemoryModel) s.promoted(S12, &V12::vulkanMemoryModel, s.vmm, &VkPhysicalDeviceVulkanMemoryModelFeatures::vulkanMemoryModel);
    if (v12.vulkanMemoryModelDeviceScope)
        s.promoted(S12, &V12::vulkanMemoryModelDeviceScope, s.vmm, &VkPhysicalDeviceVulkanMemoryModelFeatures::vulkanMemoryModelDeviceScope);
    s.info.views = v12.descriptorBindingPartiallyBound && f2.features.shaderStorageImageWriteWithoutFormat;
    if (s.info.views) s.promoted(S12, &V12::descriptorBindingPartiallyBound, s.di, &VkPhysicalDeviceDescriptorIndexingFeatures::descriptorBindingPartiallyBound);
    if (v12.scalarBlockLayout) s.promoted(S12, &V12::scalarBlockLayout, s.sbl, &VkPhysicalDeviceScalarBlockLayoutFeatures::scalarBlockLayout);
    s.promoted(S13, &V13::subgroupSizeControl, s.ssc, &VkPhysicalDeviceSubgroupSizeControlFeatures::subgroupSizeControl);
    s.promoted(S13, &V13::computeFullSubgroups, s.ssc, &VkPhysicalDeviceSubgroupSizeControlFeatures::computeFullSubgroups);
    if (v13.shaderIntegerDotProduct)
        s.promoted(S13, &V13::shaderIntegerDotProduct, s.dot, &VkPhysicalDeviceShaderIntegerDotProductFeatures::shaderIntegerDotProduct);
    if (s.info.coopmat) s.on(s.own(s.cm).cooperativeMatrix);
    if (s.info.fp8) {
        auto& n = s.own(s.f8);
        s.on(n.shaderFloat8), s.on(n.shaderFloat8CooperativeMatrix);
    }
    if (has_wl && wl.workgroupMemoryExplicitLayout) {
        auto& n = s.own(s.wl);
        s.on(n.workgroupMemoryExplicitLayout);
        if (wl.workgroupMemoryExplicitLayout16BitAccess) s.on(n.workgroupMemoryExplicitLayout16BitAccess);
        if (wl.workgroupMemoryExplicitLayout8BitAccess) s.on(n.workgroupMemoryExplicitLayout8BitAccess);
        if (wl.workgroupMemoryExplicitLayoutScalarBlockLayout) s.on(n.workgroupMemoryExplicitLayoutScalarBlockLayout);
    }
    if (s.info.binaries) {
        s.promoted(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES, &VkPhysicalDeviceVulkan14Features::maintenance5, s.m5,
                   &VkPhysicalDeviceMaintenance5Features::maintenance5);
        s.on(s.own(s.pb).pipelineBinaries);
    }

    *out = s.out;
    *token = st.release();
    return true;
}

bool finish(void* token, VkDevice device) {
    std::unique_ptr<Setup> st(static_cast<Setup*>(token));
    if (!st) return false;
    for (auto it = st->undo.rbegin(); it != st->undo.rend(); ++it) *it->first = it->second;
    if (!device) return false;
    std::lock_guard<std::mutex> l(g_m);
    g_devices[device] = st->info;
    return true;
}

bool find(VkDevice device, DeviceInfo& info) {
    std::lock_guard<std::mutex> l(g_m);
    auto it = g_devices.find(device);
    if (it == g_devices.end()) return false;
    info = it->second;
    return true;
}

}  // namespace osr::vk_host
