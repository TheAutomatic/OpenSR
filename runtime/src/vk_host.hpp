// SPDX-License-Identifier: GPL-3.0-or-later
// The Vulkan host backend's device setup (docs/FASE9-VULKAN.md): what the kernels need from a Vulkan game's device.
#pragma once
#include <vulkan/vulkan.h>

#include <string>

namespace osr::vk_host {

struct DeviceInfo {
    uint32_t family = 0, index = 0;   // the runtime's own queue
    bool coopmat = false, fp8 = false;
    // OSR_VK_VIEWS=1: partially bound descriptors and storage images without a format, for the *_v kernels. Off by
    // default: a game's images in OpenRR's descriptors hung the GPU in Indiana Jones (its docs/FASE23-VULKAN.md 11.3)
    bool views = false;
    bool binaries = false;   // VK_KHR_pipeline_binary: the kernels compiled apart from the game's driver profile (vk_twin.hpp)
};

// out = in plus our extensions, features and one queue; features already in the game's chain are switched on in place
// until finish. False with why: the device stays as the game asked.
bool prepare(VkPhysicalDevice phys, const VkDeviceCreateInfo* in, VkDeviceCreateInfo* out, void** token, std::string& why);
// Puts the game's structures back and, with a device, keeps what it was made with for Create. False without a device.
bool finish(void* token, VkDevice device);
bool find(VkDevice device, DeviceInfo& info);

}  // namespace osr::vk_host
