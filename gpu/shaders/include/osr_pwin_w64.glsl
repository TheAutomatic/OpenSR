// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Wave64 16x16 cooperative-matrix helpers for Preset K (PaddedWindow) on RDNA 4 (gfx1200/gfx1201).
// Verified against Mesa 26.3.3 RADV/ACO (wave_size=64) via rrl_tlay_probe_w64:
//   lane l in 0..63, col = l & 15, cb = ((l & 16) >> 1) | ((l & 32) >> 3)  (0, 8, 4, 12)
//   - Acc (f32 / f16 / e4m3, len=4): (row = cb + i, col = col)
//   - B   (f16 / e4m3 CM,    len=4): (k   = cb + i, col = col)  [identical to Acc]
//   - A   (f16 / e4m3 RM,    len=4): (row = col,    k   = cb + i) [exact transpose of B/Acc]
#ifndef OSR_PWIN_W64_GLSL
#define OSR_PWIN_W64_GLSL

#extension GL_EXT_shader_explicit_arithmetic_types : require
#ifndef W64_NO_FP8
#extension GL_EXT_float_e4m3 : require
#endif
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_control_flow_attributes : require

#define W64_MC  coopmat<float,       gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define W64_MH  coopmat<float16_t,   gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define W64_MHA coopmat<float16_t,   gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define W64_MHB coopmat<float16_t,   gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#ifndef W64_NO_FP8
#define W64_MAA coopmat<floate4m3_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define W64_MBB coopmat<floate4m3_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#endif

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer W64U4R { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  readonly buffer W64U2R { uvec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  readonly buffer W64F1R { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)           buffer W64U2W { uvec2 v[]; };

uint w64_col() { return gl_SubgroupInvocationID & 15u; }
uint w64_cb()  { return ((gl_SubgroupInvocationID & 16u) >> 1u) | ((gl_SubgroupInvocationID & 32u) >> 3u); }

// Zero-cost register reinterpretation between transposed A and B/Acc fragments.
#ifndef W64_NO_FP8
W64_MAA w64_as_a(W64_MBB b) {
    W64_MAA a;
    [[unroll]] for (int i = 0; i < 4; ++i) a[i] = b[i];
    return a;
}
#endif
W64_MHA w64_as_a16_from_b16(W64_MHB b) {
    W64_MHA a;
    [[unroll]] for (int i = 0; i < 4; ++i) a[i] = b[i];
    return a;
}
W64_MHA w64_as_a16(W64_MH h) {
    W64_MHA a;
    [[unroll]] for (int i = 0; i < 4; ++i) a[i] = h[i];
    return a;
}
W64_MHB w64_as_b16(W64_MH h) {
    W64_MHB b;
    [[unroll]] for (int i = 0; i < 4; ++i) b[i] = h[i];
    return b;
}

// Column reduction across the 4 quarters of a 16-row tile (lanes sharing col = l & 15).
float w64_col_sum(float v) {
    v += subgroupShuffleXor(v, 32u);
    v += subgroupShuffleXor(v, 16u);
    return v;
}

#ifndef W64_NO_FP8
// FP32 -> packed 4x E4M3 uint using hardware saturated conversion under OSR_ACO (0 mixed FP8).
#ifdef OSR_ACO
fe4m3vec2 w64_qe4_pair(vec2 x) {
    fe4m3vec2 r;
    saturatedConvertEXT(r, x);
    return r;
}
uint w64_pack4_e4m3(vec4 v) {
    return pack32(floate4m3BitsToUintEXT(fe4m3vec4(w64_qe4_pair(v.xy), w64_qe4_pair(v.zw))));
}
#define W64_E8(w, k) uintBitsToFloate4m3EXT(unpack8(w)[k])
#else
uint w64_pack4_e4m3(vec4 v) {
    v = clamp(v, vec4(-448.0), vec4(448.0));
    fe4m3vec4 q = fe4m3vec4(fe4m3vec2(v.xy), fe4m3vec2(v.zw));
    return pack32(u16vec2(pack16(floate4m3BitsToUintEXT(q.xy)), pack16(floate4m3BitsToUintEXT(q.zw))));
}
#define W64_E8(w, k) uintBitsToFloate4m3EXT(uint8_t((w) >> (8 * (k))))
#endif

W64_MBB w64_u1_to_b(uint w) {
    W64_MBB b;
    [[unroll]] for (int i = 0; i < 4; ++i) b[i] = W64_E8(w, i);
    return b;
}

void w64_v4_to_b(vec4 v, out W64_MBB b) {
    const uint w = w64_pack4_e4m3(v);
    [[unroll]] for (int i = 0; i < 4; ++i) b[i] = W64_E8(w, i);
}

// 2-tile (16 rows x 32 k = 512 bytes) coalesced Wave64 weight load (8B/lane = 4 cache lines, 0 wasted bytes).
// Lane l loads (row = r0 + (l & 15), k = k0 + cb..cb+3) into q.x and (k0 + 16 + cb..cb+3) into q.y.
// Note: as W64_MAA this is W[r0..r0+15, k0..k0+31]; as W64_MBB it is exact W^T[k0..k0+31, r0..r0+15]!
uvec2 w64_ld2(uint64_t base, int mat, int K, int row0, int k0) {
    const uint blk = uint(((row0 >> 4) * (K >> 5) + (k0 >> 5)) * 512);
    return W64U2R(base + uint64_t(uint(mat) + blk + 8u * gl_SubgroupInvocationID)).v[0];
}

void w64_u2_to_a2(uvec2 q, out W64_MAA a0, out W64_MAA a1) {
    [[unroll]] for (int i = 0; i < 4; ++i) {
        a0[i] = W64_E8(q.x, i);
        a1[i] = W64_E8(q.y, i);
    }
}

void w64_u2_to_b2(uvec2 q, out W64_MBB b0, out W64_MBB b1) {
    [[unroll]] for (int i = 0; i < 4; ++i) {
        b0[i] = W64_E8(q.x, i);
        b1[i] = W64_E8(q.y, i);
    }
}
#endif

// Tile-major 16x16 FP16 load from p.wbt (512B per tile, row-major [16][16]):
// Lane l loads (row=col, k=cb..cb+3) = 8B -> valid as both W64_MHA (W RM) and W64_MHB (W^T CM)!
uvec2 w64_ld_t16(uint64_t base, int mat_bytes, int K, int r0, int k0) {
    const uint tile = uint(((r0 >> 4) * (K >> 4) + (k0 >> 4)) * 256);
    const uint elem = tile + w64_col() * 16u + w64_cb();
    return W64U2R(base + uint64_t(uint(mat_bytes) + elem * 2u)).v[0];
}

W64_MHA w64_u2_to_a16(uvec2 d) {
    const f16vec2 a = unpackFloat2x16(d.x), b = unpackFloat2x16(d.y);
    W64_MHA m;
    m[0] = a.x; m[1] = a.y; m[2] = b.x; m[3] = b.y;
    return m;
}

W64_MHB w64_u2_to_b16(uvec2 d) {
    const f16vec2 a = unpackFloat2x16(d.x), b = unpackFloat2x16(d.y);
    W64_MHB m;
    m[0] = a.x; m[1] = a.y; m[2] = b.x; m[3] = b.y;
    return m;
}

void w64_v4_to_b16(vec4 v, out W64_MHB b) {
    const f16vec2 a = f16vec2(v.xy), c = f16vec2(v.zw);
    b[0] = a.x; b[1] = a.y; b[2] = c.x; b[3] = c.y;
}

// Broadcast-load 4 consecutive floats at (off + cb .. cb + 3) as vec4 (16B aligned).
vec4 w64_ld_row_f32(uint64_t base, int off) {
    const uvec4 d = W64U4R(base + uint64_t(uint(off) + w64_cb()) * 4u).v[0];
    return vec4(uintBitsToFloat(d.x), uintBitsToFloat(d.y), uintBitsToFloat(d.z), uintBitsToFloat(d.w));
}

// Load 4 consecutive float16_t values from a uvec2 (8B) into vec4.
vec4 w64_u2_to_vec4(uvec2 d) {
    return vec4(unpackFloat2x16(d.x), unpackFloat2x16(d.y));
}

// Pack 4 floats into uvec2 (4x float16_t).
uvec2 w64_vec4_to_u2(vec4 v) {
    return uvec2(packFloat2x16(f16vec2(v.xy)), packFloat2x16(f16vec2(v.zw)));
}

// VOPD-friendly Preset K polynomial GELU in FP32 (mathematically equivalent to gelu_poly on all finite x).
float w64_gelu_k(float x) {
    const float A = 0.4121621549129486, B = 0.0810810774564743;
    const float k = max(fma(-abs(x), B, A), 0.25);
    return x * clamp(fma(x, k, 0.5), 0.0, 1.0);
}

#endif // OSR_PWIN_W64_GLSL
