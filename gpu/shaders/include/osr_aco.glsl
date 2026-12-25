// SPDX-License-Identifier: GPL-3.0-or-later
// GLD(m, ref, off, st, lay): coopMatLoad of a tile from the buffer reference ref (f16, f32, or E4M3 with ACO_E4M3).
// OSR_ACO (the set for Mesa's RADV): RADV makes a coopMatLoad element by element with a 64-bit address per lane; here the
// same elements come as 16-byte loads from a uniform base + a 32-bit lane offset (the saddr form). RDNA4 fragments: lane l,
// h = l / 16: A = row l % 16, columns 8 h .. + 7; B and the accumulators = column l % 16, rows 8 h .. + 7
#if defined(OSR_ACO) && !defined(OSR_RDNA2)
#define ACO_T(T, U) coopmat<T, gl_ScopeSubgroup, 16, 16, U>
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer AcoU { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer AcoF { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) readonly buffer AcoH { float16_t v[]; };
#ifdef OSR_GFX11   // RDNA3 fragments (osr_frag.glsl): A and B hold 16 consecutive elements of row / column l % 16 in both halves,
// accumulator element j = row 2 j + h of column l % 16. The strides go in the uniform half of the address
#define ACO_L (gl_SubgroupInvocationID & 15u)
#define ACO_AT(T, b, i, S) T((b) + uint64_t(uint(i) << S) + uint64_t(aco_l << S)).v[0]
#define ACO_LD16(U, ALONG) \
void aco_ld(out ACO_T(float16_t, U) m, uint64_t base, uint off, int st, int lay) { \
    const uint64_t b = base + uint64_t(off << 1u); \
    if (lay == ALONG) { \
        const uint64_t l = uint64_t((ACO_L * uint(st)) << 1u); \
        [[unroll]] for (int q = 0; q < 2; ++q) { \
            const uvec4 d = AcoU(b + uint64_t(16 * q) + l).v[0]; \
            [[unroll]] for (int i = 0; i < 4; ++i) { const f16vec2 v = unpackFloat2x16(d[i]); m[8 * q + 2 * i] = v.x; m[8 * q + 2 * i + 1] = v.y; } \
        } \
    } else { \
        const uint aco_l = ACO_L; \
        [[unroll]] for (int i = 0; i < 16; ++i) m[i] = ACO_AT(AcoH, b, i * st, 1u); \
    } \
}
ACO_LD16(gl_MatrixUseA, gl_CooperativeMatrixLayoutRowMajor)
ACO_LD16(gl_MatrixUseB, gl_CooperativeMatrixLayoutColumnMajor)
#define ACO_LDC(T, R, S) \
void aco_ld(out ACO_T(T, gl_MatrixUseAccumulator) m, uint64_t base, uint off, int st, int lay) { \
    const uint64_t b = base + uint64_t(off << S); \
    const uint h = gl_SubgroupInvocationID >> 4u; \
    const uint aco_l = lay == gl_CooperativeMatrixLayoutColumnMajor ? ACO_L * uint(st) + h : h * uint(st) + ACO_L; \
    const int s = lay == gl_CooperativeMatrixLayoutColumnMajor ? 2 : 2 * st; \
    [[unroll]] for (int j = 0; j < 8; ++j) m[j] = ACO_AT(R, b, j * s, S); \
}
ACO_LDC(float16_t, AcoH, 1u)
ACO_LDC(float, AcoF, 2u)
#else
// first element of the lane when its 8 elements are consecutive in memory (A row-major, B and accumulators
// column-major), and element i when they are st apart
uint aco_along(int st) { return (gl_SubgroupInvocationID & 15u) * uint(st) + 8u * (gl_SubgroupInvocationID >> 4u); }
uint aco_across(int st, int i) { return (8u * (gl_SubgroupInvocationID >> 4u) + uint(i)) * uint(st) + (gl_SubgroupInvocationID & 15u); }
#define ACO_LD16(U, ALONG) \
void aco_ld(out ACO_T(float16_t, U) m, uint64_t base, uint off, int st, int lay) { \
    const uint64_t b = base + uint64_t(off << 1u); \
    if (lay == ALONG) { \
        const uvec4 d = AcoU(b + uint64_t(aco_along(st) << 1u)).v[0]; \
        [[unroll]] for (int i = 0; i < 8; i += 2) { const f16vec2 v = unpackFloat2x16(d[i >> 1]); m[i] = v.x; m[i + 1] = v.y; } \
    } else { \
        [[unroll]] for (int i = 0; i < 8; ++i) m[i] = AcoH(b + uint64_t(aco_across(st, i) << 1u)).v[0]; \
    } \
}
ACO_LD16(gl_MatrixUseA, gl_CooperativeMatrixLayoutRowMajor)
ACO_LD16(gl_MatrixUseB, gl_CooperativeMatrixLayoutColumnMajor)
ACO_LD16(gl_MatrixUseAccumulator, gl_CooperativeMatrixLayoutColumnMajor)
void aco_ld(out ACO_T(float, gl_MatrixUseAccumulator) m, uint64_t base, uint off, int st, int lay) {
    const uint64_t b = base + uint64_t(off << 2u);
    if (lay == gl_CooperativeMatrixLayoutColumnMajor) {
        const uint l = aco_along(st) << 2u;
        const uvec4 d = AcoU(b + uint64_t(l)).v[0], e = AcoU(b + uint64_t(l + 16u)).v[0];
        [[unroll]] for (int i = 0; i < 4; ++i) { m[i] = uintBitsToFloat(d[i]); m[4 + i] = uintBitsToFloat(e[i]); }
    } else {
        [[unroll]] for (int i = 0; i < 8; ++i) m[i] = AcoF(b + uint64_t(aco_across(st, i) << 2u)).v[0];
    }
}
#ifdef ACO_E4M3   // weights only: A row-major, B column-major
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer AcoU2 { uvec2 v[]; };
#define ACO_LD8(U) \
void aco_ld(out ACO_T(floate4m3_t, U) m, uint64_t base, uint off, int st, int lay) { \
    const uvec2 d = AcoU2(base + uint64_t(off) + uint64_t(aco_along(st))).v[0]; \
    [[unroll]] for (int i = 0; i < 8; ++i) m[i] = uintBitsToFloate4m3EXT(unpack8(d[i >> 2])[i & 3]); \
}
ACO_LD8(gl_MatrixUseA)
ACO_LD8(gl_MatrixUseB)
#endif
#endif
#define GLD(m, ref, off, st, lay) aco_ld(m, uint64_t(ref), off, st, lay)
#else
#define GLD(m, ref, off, st, lay) coopMatLoad(m, ref.v, off, st, lay)
#endif
#if defined(OSR_ACO) && defined(OSR_RDNA2)
// v_dot2_f32_f16: ACO never makes it of two fmas (two v_fma_mix instead); SPV_VALVE_mixed_float_dot_product (Mesa 26.1) is
// that instruction, the one the AMD driver makes of osr_dot8 and d2
#ifdef OSR_NO_DOT2   // tests on a driver without it
float dot2_acc(f16vec2 a, f16vec2 b, float acc) { return fma(float(a.x), float(b.x), fma(float(a.y), float(b.y), acc)); }
#else
#extension GL_EXT_spirv_intrinsics : require
spirv_instruction(extensions = ["SPV_VALVE_mixed_float_dot_product"], capabilities = [6912], id = 6916)
float dot2_acc(f16vec2 a, f16vec2 b, float acc);
#endif
#endif
