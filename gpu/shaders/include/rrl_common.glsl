// SPDX-License-Identifier: GPL-3.0-or-later
// Shared declarations of the RRLite kernels (presets L and M), docs/FASE8-KLM-RUNTIME.md.
// Activation tensors use the RTX arena layout so the RTX dumps can be fed and compared byte for byte:
// E4M3 bytes, [C/32][H][W][32], inside each 32-channel plane stored position p holds logical channel
// (p / 4) * 2 + p % 2 + 16 * ((p / 2) % 2)  (0, 1, 16, 17, 2, 3, 18, 19, ...).
// f16 arithmetic is native float16_t (one IEEE rounding per op; `precise` where the PTX keeps mul and add apart).
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_scalar_block_layout : require
#ifdef OSR_RDNA2   // RX 6000: f32 -> f16 to nearest even (gfx103x narrows toward zero by default)
#extension GL_EXT_spirv_intrinsics : require
spirv_execution_mode(extensions = ["SPV_KHR_float_controls"], capabilities = [4467], 4462, 16);
#define OSR_PC0 layout(offset = 16)   // push dwords 0..2 unread (osr_common.glsl)
#else
#define OSR_PC0
#endif

layout(buffer_reference, std430, buffer_reference_align = 4) buffer RU32 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer RF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer RF16 { float16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer RF16x4 { f16vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer RF16x2 { f16vec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer RU32x4 { uvec4 v[]; };
#ifdef OSR_ACO
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer RU32_RO { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer RF32_RO { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) readonly buffer RF16_RO { float16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer RF16x4_RO { f16vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer RF16x2_RO { f16vec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer RU32x4_RO { uvec4 v[]; };
#define OSR_RO readonly
#else
#define RU32_RO RU32
#define RF32_RO RF32
#define RF16_RO RF16
#define RF16x4_RO RF16x4
#define RF16x2_RO RF16x2
#define RU32x4_RO RU32x4
#define OSR_RO
#endif

// reflection without repeating the edge (block windows, network padding)
int rrl_reflect(int i, int n) {
    i = abs(i);
    return min(min(i, 2 * n - 2 - i), n - 1);
}

// logical channel l (0..31) -> stored position inside its plane
int rrl_pos(int l) {
    int j = l & 15;
    return (j >> 1) * 4 + (j & 1) + 2 * (l >> 4);
}
// stored position p -> logical channel
int rrl_logical(int p) {
    return (p >> 2) * 2 + (p & 1) + 16 * ((p >> 1) & 1);
}
// byte offset of (x, y, logical channel c) in an arena tensor of W x H
uint rrl_aoff(int x, int y, int c, int W, int H) {
    return uint(c >> 5) * uint(W * H * 32) + uint(y * W + x) * 32u + uint(rrl_pos(c & 31));
}

#ifdef RRL_FP8
// native E4M3 conversions (VK_EXT_shader_float8, RDNA4 v_cvt_pk_fp8_f32 / v_cvt_f32_fp8): clamp to +-448, then the
// round-to-nearest-even conversion = cvt.rn.satfinite of the RTX; NaN mapped by hand to what the integer versions give
// (0x7F -> +0, 0xFF -> -0). Equal to the integer versions on all 65536 f16 inputs and 256 bytes (exhaustive GPU tests,
// opt-loop/opensr-l-2026-11-15/ideas 10 and 30). The kernel and the host must enable shaderFloat8.
#extension GL_EXT_float_e4m3 : require
float16_t e4m3_to_h(uint b) {
    float16_t r = float16_t(uintBitsToFloate4m3EXT(uint8_t(b)));
    return (b & 0x7Fu) == 0x7Fu ? ((b & 128u) != 0u ? float16_t(-0.0) : float16_t(0.0)) : r;
}
uint h_to_e4m3(float16_t x) {
    uint r = uint(floate4m3BitsToUintEXT(floate4m3_t(clamp(x, float16_t(-448.0), float16_t(448.0)))));
    return isnan(x) ? 0x7Fu : r;
}
float16_t q8h(float16_t x) {
    float16_t r = float16_t(floate4m3_t(clamp(x, float16_t(-448.0), float16_t(448.0))));
    return isnan(x) ? float16_t(0.0) : r;
}
#else
// E4M3 byte -> f16 (exact): normal codes are the f16 bits shifted (exponent bias 7 -> 15), subnormals m 2^-9
float16_t e4m3_to_h(uint b) {
    uint m = b & 0x7Fu;
    uint r = m < 8u ? uint(float16BitsToUint16(float16_t(m) * float16_t(1.0 / 512.0))) : (m << 7) + 0x2000u;
    if (m == 0x7Fu) r = 0u;                     // NaN code: never produced by the kernels
    return uint16BitsToFloat16(uint16_t(r | ((b & 128u) << 8)));
}

// |x| rounded to the E4M3 grid as f16 bits (round to nearest even, saturate to 448; a = |x| bits, not NaN):
// |x| < 2^-6: step 2^-9 (3 + |x| in f16 has that ulp, one RN rounding); else 3 mantissa bits by integer RN-even
uint q8_bits(float16_t x, uint a) {
    if (a < 0x2400u) {
        precise float16_t t = abs(x) + float16_t(3.0);
        precise float16_t u = t - float16_t(3.0);
        return uint(float16BitsToUint16(u));
    }
    return min((a + 0x3Fu + ((a >> 7) & 1u)) & 0xFF80u, 0x5F00u);
}
// f16 -> E4M3 byte (cvt.rn.satfinite.e4m3x2.f16x2: round to nearest even, saturate to +-448, NaN -> 0x7f);
// all 65536 inputs checked against the former per-field version
uint h_to_e4m3(float16_t x) {
    uint hb = uint(float16BitsToUint16(x));
    uint a = hb & 0x7FFFu;
    if (a > 0x7C00u) return 0x7Fu;
    uint r = q8_bits(x, a);
    return ((hb >> 8) & 128u) | (r < 0x2400u ? uint(float(uint16BitsToFloat16(uint16_t(r))) * 512.0) : (r >> 7) - 64u);
}
// e4m3_to_h(h_to_e4m3(x)) without the byte
float16_t q8h(float16_t x) {
    uint hb = uint(float16BitsToUint16(x));
    uint a = hb & 0x7FFFu;
    if (a > 0x7C00u) return float16_t(0.0);
    return uint16BitsToFloat16(uint16_t(q8_bits(x, a) | (hb & 0x8000u)));
}
#endif
float16_t q8relu(float16_t x) { return x > float16_t(0.0) ? q8h(x) : float16_t(0.0); }

// f32 -> f16 toward zero (formatted surface stores of the RTX: sust.p to f16)
float16_t h_rz(float x) {
    float16_t h = float16_t(x);
    if (abs(float(h)) > abs(x) && !isinf(x)) h = uint16BitsToFloat16(uint16_t(float16BitsToUint16(h) - uint16_t(1)));
    return h;
}
// UNORM8 / SNORM8 formatted stores of the RTX 50 (docs/FASE7-NUMERICA.md section 2)
uint unorm8_rtx(float v) {
    v = clamp(v, 0.0, 1.0);
    float a = floor(v * 4096.0);
    return uint(floor((a * 255.0 + 2047.0) / 4096.0));   // the only exact tie of the rule goes down on the RTX (ideas/71)
}
int snorm8_rtx(float v) {
    v = clamp(v, -1.0, 1.0);
    float a = floor(abs(v) * 2048.0);
    int m = int(floor((a * 127.0 + 1023.0) / 2048.0));
    return v < 0.0 ? -m : m;
}
