// SPDX-License-Identifier: GPL-3.0-or-later
// Texture formats without a code of their own in Fmt (context.hpp): each is described by where its channels are in the
// texel, and one kernel (shaders/osr_fmtx.comp) reads and writes them all. An input goes through it instead of
// osr_ingest; for an output the model writes its f16 buffer as for an RGBA16F texture and the kernel converts that.
#pragma once
#include "context.hpp"

#include <vulkan/vulkan.h>

namespace osr {

enum FmtKind : uint8_t { X_UNORM, X_SNORM, X_FLOAT, X_XR };   // X_XR: 10-bit colour (k - 384) / 510, alpha UNORM
struct FmtX {
    DXGI_FORMAT dxgi[2];   // the second: the TYPELESS one read the same way
    VkFormat vk[2];
    uint8_t bytes;         // a texel
    FmtKind kind;
    uint8_t ch[4][2];      // red, green, blue, alpha: first bit, number of bits (0: absent, read as 0, alpha as 1)
};
inline constexpr DXGI_FORMAT D0 = DXGI_FORMAT_UNKNOWN;
inline constexpr VkFormat V0 = VK_FORMAT_UNDEFINED;
// Vulkan's RGB32F and 10-bit SNORM: no images of them on AMD
inline constexpr FmtX kFmtX[] = {
    {{DXGI_FORMAT_R16G16B16A16_UNORM, D0}, {VK_FORMAT_R16G16B16A16_UNORM, V0}, 8, X_UNORM, {{0, 16}, {16, 16}, {32, 16}, {48, 16}}},
    {{DXGI_FORMAT_R16G16B16A16_SNORM, D0}, {VK_FORMAT_R16G16B16A16_SNORM, V0}, 8, X_SNORM, {{0, 16}, {16, 16}, {32, 16}, {48, 16}}},
    {{DXGI_FORMAT_R16G16_UNORM, D0}, {VK_FORMAT_R16G16_UNORM, V0}, 4, X_UNORM, {{0, 16}, {16, 16}}},
    {{DXGI_FORMAT_R16G16_SNORM, D0}, {VK_FORMAT_R16G16_SNORM, V0}, 4, X_SNORM, {{0, 16}, {16, 16}}},
    {{DXGI_FORMAT_R16_SNORM, D0}, {VK_FORMAT_R16_SNORM, V0}, 2, X_SNORM, {{0, 16}}},
    {{DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_R32G32B32_TYPELESS}, {V0, V0}, 12, X_FLOAT, {{0, 32}, {32, 32}, {64, 32}}},
    {{DXGI_FORMAT_R8G8B8A8_SNORM, D0}, {VK_FORMAT_R8G8B8A8_SNORM, VK_FORMAT_A8B8G8R8_SNORM_PACK32}, 4, X_SNORM, {{0, 8}, {8, 8}, {16, 8}, {24, 8}}},
    {{D0, D0}, {VK_FORMAT_B8G8R8A8_SNORM, V0}, 4, X_SNORM, {{16, 8}, {8, 8}, {0, 8}, {24, 8}}},
    {{DXGI_FORMAT_R8G8_UNORM, DXGI_FORMAT_R8G8_TYPELESS}, {VK_FORMAT_R8G8_UNORM, V0}, 2, X_UNORM, {{0, 8}, {8, 8}}},
    {{DXGI_FORMAT_R8G8_SNORM, D0}, {VK_FORMAT_R8G8_SNORM, V0}, 2, X_SNORM, {{0, 8}, {8, 8}}},
    {{DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8_TYPELESS}, {VK_FORMAT_R8_UNORM, V0}, 1, X_UNORM, {{0, 8}}},
    {{DXGI_FORMAT_R8_SNORM, D0}, {VK_FORMAT_R8_SNORM, V0}, 1, X_SNORM, {{0, 8}}},
    {{DXGI_FORMAT_R10G10B10_XR_BIAS_A2_UNORM, D0}, {V0, V0}, 4, X_XR, {{0, 10}, {10, 10}, {20, 10}, {30, 2}}},
    {{D0, D0}, {VK_FORMAT_A2R10G10B10_UNORM_PACK32, V0}, 4, X_UNORM, {{20, 10}, {10, 10}, {0, 10}, {30, 2}}},
    {{DXGI_FORMAT_B5G6R5_UNORM, D0}, {VK_FORMAT_R5G6B5_UNORM_PACK16, V0}, 2, X_UNORM, {{11, 5}, {5, 6}, {0, 5}}},
    {{D0, D0}, {VK_FORMAT_B5G6R5_UNORM_PACK16, V0}, 2, X_UNORM, {{0, 5}, {5, 6}, {11, 5}}},
    {{DXGI_FORMAT_B5G5R5A1_UNORM, D0}, {VK_FORMAT_A1R5G5B5_UNORM_PACK16, V0}, 2, X_UNORM, {{10, 5}, {5, 5}, {0, 5}, {15, 1}}},
    {{D0, D0}, {VK_FORMAT_R5G5B5A1_UNORM_PACK16, V0}, 2, X_UNORM, {{11, 5}, {6, 5}, {1, 5}, {0, 1}}},
    {{D0, D0}, {VK_FORMAT_B5G5R5A1_UNORM_PACK16, V0}, 2, X_UNORM, {{1, 5}, {6, 5}, {11, 5}, {0, 1}}},
    {{DXGI_FORMAT_B4G4R4A4_UNORM, D0}, {VK_FORMAT_A4R4G4B4_UNORM_PACK16, V0}, 2, X_UNORM, {{8, 4}, {4, 4}, {0, 4}, {12, 4}}},
    {{static_cast<DXGI_FORMAT>(191), D0}, {VK_FORMAT_R4G4B4A4_UNORM_PACK16, V0}, 2, X_UNORM, {{12, 4}, {8, 4}, {4, 4}, {0, 4}}},   // DXGI_FORMAT_A4B4G4R4_UNORM (absent from MinGW dxgiformat.h)
    {{D0, D0}, {VK_FORMAT_B4G4R4A4_UNORM_PACK16, V0}, 2, X_UNORM, {{4, 4}, {8, 4}, {12, 4}, {0, 4}}},
    {{D0, D0}, {VK_FORMAT_A4B4G4R4_UNORM_PACK16, V0}, 2, X_UNORM, {{0, 4}, {4, 4}, {8, 4}, {12, 4}}},
};

inline Fmt fmt_x(DXGI_FORMAT f) {
    for (size_t i = 0; f != D0 && i < std::size(kFmtX); ++i)
        if (kFmtX[i].dxgi[0] == f || kFmtX[i].dxgi[1] == f) return Fmt(F_X + i);
    return F_NONE;
}
inline Fmt fmt_x_vk(VkFormat f) {
    for (size_t i = 0; f != V0 && i < std::size(kFmtX); ++i)
        if (kFmtX[i].vk[0] == f || kFmtX[i].vk[1] == f) return Fmt(F_X + i);
    return F_NONE;
}
inline const FmtX* fmt_x(Fmt f) { return f >= F_X ? &kFmtX[f - F_X] : nullptr; }

}  // namespace osr
