// SPDX-License-Identifier: GPL-3.0-or-later
// Shared declarations of the OpenSR network kernels (preset K, PaddedWindow).
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#ifdef OSR_RDNA2   // RX 6000: f32 -> f16 to nearest even, as RDNA3 / RDNA4 do (gfx103x narrows toward zero by default)
#extension GL_EXT_spirv_intrinsics : require
spirv_execution_mode(extensions = ["SPV_KHR_float_controls"], capabilities = [4467], 4462, 16);
#define OSR_PC0 layout(offset = 16)   // push dwords 0..2 unread: D3D12 cannot place them on RX 6000 (d3d12.cpp patch_elf)
#else
#define OSR_PC0
#endif

layout(buffer_reference, std430, buffer_reference_align = 4) buffer Fa { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer Ha { float16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer U4a { uvec4 v[]; };

#include "osr_aco.glsl"

// 8 floats as 8 f16 (float16_t() rounding) in one uvec4
#define PK8(a0, a1, a2, a3, a4, a5, a6, a7) uvec4(packFloat2x16(f16vec2(a0, a1)), packFloat2x16(f16vec2(a2, a3)), packFloat2x16(f16vec2(a4, a5)), packFloat2x16(f16vec2(a6, a7)))

// 8 f16 (one uvec4) into a float16_t shared array at element o (o a multiple of 8)
#define ST8(arr, o, d) { f16vec2 t0_ = unpackFloat2x16((d).x), t1_ = unpackFloat2x16((d).y), t2_ = unpackFloat2x16((d).z), t3_ = unpackFloat2x16((d).w); \
    arr[(o) + 0] = t0_.x; arr[(o) + 1] = t0_.y; arr[(o) + 2] = t1_.x; arr[(o) + 3] = t1_.y; \
    arr[(o) + 4] = t2_.x; arr[(o) + 5] = t2_.y; arr[(o) + 6] = t3_.x; arr[(o) + 7] = t3_.y; }

int reflect_i(int i, int n) {
    i = abs(i);
    return min(i, 2 * n - 2 - i);
}

float gelu_poly(float x) {     // constants of the PTX (0x3ED306EB, 0x3DA60DD6), docs/FASE2-K.md section 3
#if defined(OSR_ACO) && !defined(OSR_GFX11)
    return x * clamp(fma(x, max(fma(-uintBitsToFloat(0x3DA60DD6u), abs(x), uintBitsToFloat(0x3ED306EBu)), 0.25), 0.5), 0.0, 1.0);
#else
    float t = clamp(x, -2.0, 2.0);
    return x * (0.5 + t * (uintBitsToFloat(0x3ED306EBu) - uintBitsToFloat(0x3DA60DD6u) * abs(t)));
#endif
}

// activations between layers: f16 (default) or f32 (ACT32, precision experiments)
#ifdef ACT32
#define ActA Fa
#define TOACT(x) (x)
#else
#define ActA Ha
#define TOACT(x) float16_t(x)
#endif
