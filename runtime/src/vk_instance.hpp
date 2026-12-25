// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <vulkan/vulkan.h>

#include <mutex>

namespace osr {

// vkCreateInstance without ReShade's Vulkan layer: installed for every program, it loads into any game with a ReShade.ini
// beside its exe at the first instance, and from then on hooks that game's D3D12 and DXGI in the middle of a frame; its
// add-ons also see our device's pipelines. The variable is the off switch in the layer's manifest, read by the loader
// inside vkCreateInstance; a game of its own Vulkan has made its instance, with the layer, long before ours.
inline VkResult create_instance(const VkInstanceCreateInfo& ci, VkInstance* inst) {
    static std::mutex m;
    std::lock_guard<std::mutex> l(m);
    constexpr wchar_t off[] = L"DISABLE_VK_LAYER_reshade_1";
    wchar_t old[8] = {};
    const DWORD n = GetEnvironmentVariableW(off, old, 8);
    SetEnvironmentVariableW(off, L"1");
    const VkResult r = vkCreateInstance(&ci, nullptr, inst);
    SetEnvironmentVariableW(off, n && n < 8 ? old : nullptr);
    return r;
}

}  // namespace osr
