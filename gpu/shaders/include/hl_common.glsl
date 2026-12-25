// SPDX-License-Identifier: GPL-3.0-or-later
// Shared helpers of the hand-written hiluma kernels of preset K (docs/FASE4-K-RUNTIME.md).
// All resources are plain buffers reached by device address (no descriptors), so the same SPIR-V runs in the Vulkan
// harness and, as a driver ELF, on the game's D3D12 device. Filtered reads are done here with the rules the RTX 50
// matched (clamp addressing, bilinear with 8-bit fractional weights), not with the AMD sampler.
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

layout(buffer_reference, std430, buffer_reference_align = 4) buffer HlF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer HlF16 { float16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer HlF16x2 { f16vec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer HlF16x4 { f16vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer HlU32 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer HlF32x2 { vec2 v[]; };

// rcp.approx / div.approx as the PTX interpreter: the hardware estimate refined by one FMA Newton step
float hl_rcp(float x) {
    precise float r = 1.0 / x;
    if (isinf(r) || r == 0.0 || isnan(r)) return r;
    precise float e = fma(-x, r, 1.0);
    return fma(r, e, r);
}
float hl_div(float a, float b) { precise float r = a * hl_rcp(b); return r; }
float hl_sat(float x) { return isnan(x) ? 0.0 : clamp(x, 0.0, 1.0); }

// round half away from zero as the kernels do it (add +-0.5 rounding toward zero, then truncate), exact
int hl_round(float x) {
    float a = abs(x), f = floor(a);
    int i = int(f) + ((a - f) >= 0.5 ? 1 : 0);
    return x < 0.0 ? -i : i;
}

// the game's colour: negatives and NaN to 0, +inf to the f16 maximum (an infinite texel made the whole tap window count
// as bad, which blends black into the history); every finite f16 as it is
vec3 hl_fincol(vec3 c) { return min(max(c, vec3(0.0)), vec3(65504.0)); }

// texel index along one axis: base + r + d clamped to [base, max] the way the kernels do it
// ((r + d > 0) ? min(base + r + d, mx) : base, the same for base <= mx, which every rect has), without a branch: the
// conditional form made the compiler guard the load of mx with an exec-mask branch at every call
int hl_clampi(int base, int r, int d, int mx) { return min(base + max(r + d, 0), mx); }

// element i of a buffer at address a, as a 32-bit byte offset from the (uniform) base: the compiler then uses the
// scalar-base + 32-bit vector-offset form of the global loads instead of 64-bit address arithmetic per load
uint64_t hl_el(uint64_t a, int i, uint sz) { return a + uint64_t(uint(i) * sz); }
// a * b for 0 <= a, b < 65536 (texel rows, pitches): the masks let the compiler use the full-rate 24-bit multiply
// instead of the quarter-rate 32-bit one
int hl_mul16(int a, int b) { return int((uint(a) & 0xFFFFu) * (uint(b) & 0xFFFFu)); }

// VIEWS (runtime kernels *_v, D3D12 only): colour, depth and motion read from the game's textures (set 0, binding 0:
// sampled images, binding 1: storage images, the layout of runtime/src/gpu.hpp kViews), the output stored into the
// game's texture. Only formats whose texel fetch gives the f32 value the copy path builds are viewed (f16 / f11 / f10
// / f32 channels: exact), so the kernels see the same values; the runtime keeps the copy path for the rest.
// TEX_HIST (*_tv, and *_tbv with the inputs from the copies; RX 9000): the chroma history and the 2x luma history
// are textures, views 3 / 4, read through the immutable linear clamp sampler (and textureGather on luma); their new
// values go out through UAVs 1 / 2 (the layout of the L / M *_tv kernels, runtime/src/gpu.hpp).
#if defined(TEX_HIST) && TEX_HIST != 0
#extension GL_EXT_samplerless_texture_functions : require
layout(set = 0, binding = 0) uniform texture2D hl_views[16];
layout(set = 0, binding = 1) uniform writeonly image2D hl_outs[8];
layout(set = 0, binding = 2) uniform sampler hl_lin_clamp;
const int HL_V_COLOR = 0, HL_V_DEPTH = 1, HL_V_MV = 2, HL_V_CHROMA = 3, HL_V_LUMA = 4;
const int HL_O_CHROMA = 1, HL_O_LUMA = 2;
vec4 hl_bilin4_hw(int view, float u, float v) { return textureLod(sampler2D(hl_views[view], hl_lin_clamp), vec2(u, v), 0.0); }
#define hl_outs_p hl_outs   // *_p_tv: these UAVs already take f32 data (osr_pack_value)
#elif defined(VIEWS)
#extension GL_EXT_samplerless_texture_functions : require
layout(set = 0, binding = 0) uniform texture2D hl_views[16];
layout(set = 0, binding = 1, rgba16f) uniform writeonly image2D hl_outs[2];
#ifdef OPACK
layout(set = 0, binding = 1) uniform writeonly image2D hl_outs_p[2];   // the same UAVs, f32 data (osr_pack_value)
#endif
const int HL_V_COLOR = 0, HL_V_DEPTH = 1, HL_V_MV = 2;
#endif

// exposure factor read from a 1x1 texture: 0 means 1
float hl_expo(float e) { return e == 0.0 ? 1.0 : e; }

// 4-channel f16 image (w x h), clamp addressing
vec4 hl_ld4(uint64_t a, int w, int h, int x, int y) {
    x = clamp(x, 0, w - 1);
    y = clamp(y, 0, h - 1);
    return vec4(HlF16x4(hl_el(a, hl_mul16(y, w) + x, 8u)).v[0]);
}
float hl_ld1(uint64_t a, int w, int h, int x, int y) {
    x = clamp(x, 0, w - 1);
    y = clamp(y, 0, h - 1);
    return float(HlF16(hl_el(a, hl_mul16(y, w) + x, 2u)).v[0]);
}

// bilinear, normalized coordinates, 8-bit weights (the sampler model the RTX 50 frames matched)
vec4 hl_bilin4(uint64_t a, int w, int h, float u, float v) {
    u *= float(w);
    v *= float(h);
    float x = u - 0.5, y = v - 0.5;
    float x0 = floor(x), y0 = floor(y);
    float fx = roundEven((x - x0) * 256.0) / 256.0, fy = roundEven((y - y0) * 256.0) / 256.0;
    int ix = int(x0), iy = int(y0);
    vec4 p = hl_ld4(a, w, h, ix, iy), q = hl_ld4(a, w, h, ix + 1, iy);
    vec4 r = hl_ld4(a, w, h, ix, iy + 1), s = hl_ld4(a, w, h, ix + 1, iy + 1);
    precise vec4 o = (p * (1.0 - fx) + q * fx) * (1.0 - fy) + (r * (1.0 - fx) + s * fx) * fy;
    return o;
}

// sRGB encode of a saturated value (the curve of the input kernel)
float hl_srgb(float x) {
    float t = hl_sat(x);
    if (!(t <= uintBitsToFloat(0x3B4D2E1Cu))) {
        precise float l = log2(t) * uintBitsToFloat(0x3ED55555u);
        return fma(exp2(l), uintBitsToFloat(0x3F870A3Du), uintBitsToFloat(0xBD6147AEu));
    }
    precise float r = t * uintBitsToFloat(0x414EB852u);
    return r;
}

// depth dilation: d0 centre, d1 (-1,-1), d2 (+1,-1), d3 (-1,+1), d4 (+1,+1). When the centre is clearly behind the
// diagonal averages, the offset of the nearest of the five (first wins ties); else (0, 0). inv is uniform (the
// context's depth convention): one branch per convention, so the compares of the other one are not computed and
// selected per lane
ivec2 hl_dilate(float d0, float d1, float d2, float d3, float d4, bool inv) {
    precise float a = (d1 + d4) * 0.5;
    precise float b = (d2 + d3) * 0.5;
    float m = d0;
    ivec2 o = ivec2(0);
    if (inv) {   // reversed Z: nearer = larger
        precise float t = d0 * uintBitsToFloat(0x3A83126Fu);
        precise float at = a - t;
        precise float bt = b - t;
        if (!(d0 < at || d0 < bt)) return ivec2(0);
        if (d1 > m) { m = d1; o = ivec2(-1, -1); }
        if (d2 > m) { m = d2; o = ivec2(1, -1); }
        if (d3 > m) { m = d3; o = ivec2(-1, 1); }
        if (d4 > m) { o = ivec2(1, 1); }
    } else {
        precise float at = fma(d0, uintBitsToFloat(0x3A83126Fu), a);
        precise float bt = fma(d0, uintBitsToFloat(0x3A83126Fu), b);
        if (!(d0 > at || d0 > bt)) return ivec2(0);
        if (d1 < m) { m = d1; o = ivec2(-1, -1); }
        if (d2 < m) { m = d2; o = ivec2(1, -1); }
        if (d3 < m) { m = d3; o = ivec2(-1, 1); }
        if (d4 < m) { o = ivec2(1, 1); }
    }
    return o;
}
