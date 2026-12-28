// SPDX-License-Identifier: GPL-3.0-or-later
// The driver compiles a Vulkan game's pipelines under that game's profile, chosen by the names in its VkApplicationInfo,
// and ours on the game's device with them. Red Dead Redemption 2's turns the compiler's loop unrolling off on the RX 9000
// (xgl settings.cpp, disableLoopUnrolls): K 0.77 -> 2.75 ms, M 1.3 -> 14.7, L 1.8 -> 21.6 at 1080p Quality.
// Here the kernels are compiled on a device of an instance of ours and go to the game's as pipeline binaries
// (VK_KHR_pipeline_binary), the same machine code as the D3D12 path's.
#pragma once
#include <vulkan/vulkan.h>

#include <memory>
#include <string>

namespace osr {

// set 0 of the views kernels (gpu.hpp views_kernel): kViewSrvs sampled images, the storage images and the *_tv kernels'
// immutable linear clamp sampler; false: the device refused one of them (what was made stays for the caller to destroy)
bool make_views_layout(VkDevice dev, VkSampler& lin, VkDescriptorSetLayout& set, VkPipelineLayout& layout);

class VkTwin {
public:
    // game: made through vk_host::prepare with DeviceInfo::binaries. cache: the folder of the binaries (empty: none)
    VkTwin(VkPhysicalDevice phys, VkDevice game, std::wstring cache);
    ~VkTwin();
    // cpi's pipeline on the game's device from the binary of the kernel file spv (its code: the module info), compiled by the
    // twin when the cache has none (hit false). uniform: the layout with the weights' uniform buffer; views: the one above. Throws
    VkPipeline make(const std::string& spv, uint32_t subgroup, const VkShaderModuleCreateInfo& code, VkComputePipelineCreateInfo cpi,
                    bool uniform, bool views, bool& hit);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace osr
