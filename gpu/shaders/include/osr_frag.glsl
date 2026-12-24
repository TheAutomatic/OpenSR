// SPDX-License-Identifier: GPL-3.0-or-later
// Single elements of 16x16 wave32 fragments on other layouts than RDNA4's (lane l, h = l / 16). Adapted from OpenRR's
// onr_frag.glsl (OpenNR-Denoiser, same author). The kernels name elements in "row order": 8 values per lane, rows
// 8 h .. 8 h + 7 of column l % 16. On RDNA4 an accumulator and a B operand hold exactly that and an A operand its
// transpose, so the kernels copy element by element; with OSR_GFX11 or OSR_LDS_COPY they call these instead (#if OSR_FRAG),
// and without either nothing here is used (the RX 9000 SPIR-V stays what it was).
// RDNA3 / RDNA 3.5 (OSR_GFX11; OpenRR's rr_probe layout on two RX 7900 XTX): accumulator (f16 and f32) element j = row
// 2 j + h, column l % 16; A and B hold 16 elements per lane, the same in both lane halves: A element i = row l % 16,
// column i; B element i = row i, column l % 16. Whatever a lane lacks is in lane l ^ 16.
//   CPB(b, h)     f16 accumulator -> B operand of the same matrix
//   CPA(a, h)     f16 accumulator -> A operand of its transpose (on RDNA3 the same moves as CPB)
//   ROWS8(t, m)   f16 accumulator -> float16_t t[8] in row order
//   ROWS8F(t, m)  f32 accumulator -> float t[8] in row order
//   PUTB(b, t)    float16_t t[8] in row order -> B operand
//   PUTCF(m, t)   float t[8] in row order -> f32 accumulator
//   BTOA(a, b)    B operand -> A operand of its transpose (on RDNA3 the same registers)
//   FRAG_IDX(ix)  f32 accumulator ix with element (r, c) = 16 r + c, from the shared tile osr_ix (FRAG_IX: declared;
//                 FRAG_IX_FILL(tid, n) before a barrier): the row of element i is int(ix[i]) >> 4 on any layout
// OSR_LDS_COPY: all of it through a 16x16 tile per subgroup in shared memory of its own (FRAG_NSUB subgroups; none with
// FRAG_NO_SCRATCH), on any layout: the correctness reference of OSR_GFX11, runs on RDNA4 too. Every macro exchanges values
// across lanes: call it where the whole subgroup runs. MA / MB / MC / MH / RM / CM are the kernel's.
// OSR_RDNA2 (RX 6000, no matrix instructions): no cooperative matrices at all. A fragment is a per-lane array in RDNA4's
// layout (accumulator and B: element i = row 8 h + i, column l % 16; A: element i = row l % 16, column 8 h + i, held as
// 4 f16 pairs along k), so every copy below is the identity. coopMatLoad / coopMatStore / coopMatMulAdd become the
// macros and functions here; the products are f16 pairs summed in f32 (v_dot2_f32_f16), the A rows a lane needs come
// from the lanes holding them by shuffles. Kernels build matrices with CF(x) / HF(x) (MC(x) / MH(x) elsewhere) and add
// them with MADD / MSUB / MADDTO.
#if (defined(OSR_GFX11) || defined(OSR_LDS_COPY)) && defined(OSR_RDNA2)
#error "OSR_RDNA2 goes alone"
#endif
#if defined(OSR_GFX11) && defined(OSR_LDS_COPY)
#error "OSR_GFX11 or OSR_LDS_COPY, not both"
#endif
#if defined(OSR_GFX11) || defined(OSR_LDS_COPY) || defined(OSR_RDNA2)
#define OSR_FRAG 1
#else
#define OSR_FRAG 0
#endif

#ifdef OSR_RDNA2
#undef MA
#undef MB
#undef MC
#undef MH
#undef RM
#undef CM
#define MA f16vec2[4]
#define MB float16_t[8]
#define MC float[8]
#define MH float16_t[8]
#define RM 0
#define CM 1
#define FL_ (gl_SubgroupInvocationID & 15u)
#define FH_ (gl_SubgroupInvocationID >> 4)
float[8] CF(float x) { return float[8](x, x, x, x, x, x, x, x); }
float[8] CF(float16_t m[8]) { float r[8]; [[unroll]] for (int i = 0; i < 8; ++i) r[i] = float(m[i]); return r; }
float[8] CF(float m[8]) { return m; }
float16_t[8] HF(float m[8]) { float16_t r[8]; [[unroll]] for (int i = 0; i < 8; ++i) r[i] = float16_t(m[i]); return r; }
float16_t[8] HF(float16_t m[8]) { return m; }
float[8] MADD(float a[8], float b[8]) { [[unroll]] for (int i = 0; i < 8; ++i) a[i] += b[i]; return a; }
float[8] MSUB(float a[8], float b[8]) { [[unroll]] for (int i = 0; i < 8; ++i) a[i] -= b[i]; return a; }
// element i of a fragment: its (row, column), a value of its type, read and write
ivec2 osr_rc(f16vec2 m[4], int i) { return ivec2(FL_, 8u * FH_ + uint(i)); }
ivec2 osr_rc(float16_t m[8], int i) { return ivec2(8u * FH_ + uint(i), FL_); }
ivec2 osr_rc(float m[8], int i) { return ivec2(8u * FH_ + uint(i), FL_); }
float16_t osr_e(f16vec2 m[4], int i) { return m[i >> 1][i & 1]; }
float16_t osr_e(float16_t m[8], int i) { return m[i]; }
float osr_e(float m[8], int i) { return m[i]; }
void osr_set(inout f16vec2 m[4], int i, float16_t v) { m[i >> 1][i & 1] = v; }
void osr_set(inout float16_t m[8], int i, float16_t v) { m[i] = v; }
void osr_set(inout float m[8], int i, float v) { m[i] = v; }
// fragment elements per element of the array (an f16 fragment in a float array: 2, read as halves of each word)
uint osr_ratio(float16_t t, float16_t w) { return 1u; }
uint osr_ratio(float16_t t, float w) { return 2u; }
uint osr_ratio(float t, float w) { return 1u; }
uint osr_ratio(float16_t t, uint w) { return 2u; }   // f16 pairs in a uint array (rrl_fc.comp RRL_H8)
float16_t osr_get(float16_t t, float16_t w, uint p) { return w; }
float16_t osr_get(float16_t t, float w, uint p) { return unpackFloat2x16(floatBitsToUint(w))[p]; }
float osr_get(float t, float w, uint p) { return w; }
float16_t osr_get(float16_t t, uint w, uint p) { return unpackFloat2x16(w)[p]; }
float osr_w32(float w, uint bits) { return uintBitsToFloat(bits); }
float16_t osr_w32(float16_t w, uint bits) { return float16_t(0.0); }   // never stored (ratio 1)
uint osr_w32(uint w, uint bits) { return bits; }
// pairs of an f16 fragment's elements adjacent in memory: along its own elements (in the lane) or across lanes l, l ^ 1
bool osr_inlane(f16vec2 m[4], int lay) { return lay == RM; }
bool osr_inlane(float16_t m[8], int lay) { return lay == CM; }
bool osr_inlane(float m[8], int lay) { return lay == CM; }
#define OSR_EIX(m, i, off, st, lay, R) ((lay) == RM ? (uint(off) + uint(osr_rc(m, i).x) * uint(st)) * (R) + uint(osr_rc(m, i).y) \
                                                    : (uint(off) + uint(osr_rc(m, i).y) * uint(st)) * (R) + uint(osr_rc(m, i).x))
#define coopMatLoad(m, buf, off, st, lay) do { subgroupMemoryBarrier(); const uint R_ = osr_ratio(osr_e(m, 0), buf[0]); \
        [[unroll]] for (int i_ = 0; i_ < 8; ++i_) { const uint e_ = OSR_EIX(m, i_, off, st, lay, R_); \
            osr_set(m, i_, osr_get(osr_e(m, 0), buf[e_ / R_], e_ % R_)); } } while (false)
// ratio 2: a lane writes whole words, two elements each (its own pairs, or 4 pairs made with its neighbour's values)
#define coopMatStore(m, buf, off, st, lay) do { const uint R_ = osr_ratio(osr_e(m, 0), buf[0]); \
        if (R_ == 1u) { [[unroll]] for (int i_ = 0; i_ < 8; ++i_) buf[OSR_EIX(m, i_, off, st, lay, 1u)] = osr_e(m, i_); } \
        else if (osr_inlane(m, lay)) { [[unroll]] for (int i_ = 0; i_ < 8; i_ += 2) \
            buf[OSR_EIX(m, i_, off, st, lay, 2u) / 2u] = osr_w32(buf[0], packFloat2x16(f16vec2(osr_e(m, i_), osr_e(m, i_ + 1)))); } \
        else { const bool od_ = (gl_SubgroupInvocationID & 1u) != 0u; [[unroll]] for (int i_ = 0; i_ < 4; ++i_) { \
            float16_t o_ = float16_t(subgroupShuffleXor(float(od_ ? osr_e(m, i_) : osr_e(m, i_ + 4)), 1u)); \
            float16_t s_ = float16_t(od_ ? osr_e(m, i_ + 4) : osr_e(m, i_)); \
            const uint w_ = (od_ ? OSR_EIX(m, i_ + 4, off, st, lay, 2u) : OSR_EIX(m, i_, off, st, lay, 2u)) / 2u; \
            buf[w_] = osr_w32(buf[0], packFloat2x16(od_ ? f16vec2(o_, s_) : f16vec2(s_, o_))); } } \
        subgroupMemoryBarrier(); } while (false)
// D = A B + C: lane l makes rows 8 h .. 8 h + 7 of column l % 16 from its B column (its own 8 k, the other 8 from lane
// l ^ 16) and the A rows, row r from lanes r (k 0..7) and r + 16 (k 8..15); FRAG_R2LDS (with FRAG_NSUB): through LDS
#if defined(FRAG_R2LDS) && !defined(OSR_R2_SHUF)
shared uvec4 osr_as[32 * FRAG_NSUB];
#endif
float osr_dot8(uint a0[4], f16vec2 b[4], float acc) {
    [[unroll]] for (int q = 0; q < 4; ++q) {
        f16vec2 x = unpackFloat2x16(a0[q]);
#ifdef OSR_ACO
        acc = dot2_acc(x, b[q], acc);
#else
        acc = fma(float(x.x), float(b[q].x), fma(float(x.y), float(b[q].y), acc));
#endif
    }
    return acc;
}
float[8] osr_mma(f16vec2 a[4], float16_t b[8], float c[8]) {
    uint ap[4], bo[4], bx[4];
    [[unroll]] for (int q = 0; q < 4; ++q) {
        ap[q] = packFloat2x16(a[q]);
        bo[q] = packFloat2x16(f16vec2(b[2 * q], b[2 * q + 1]));
        bx[q] = subgroupShuffleXor(bo[q], 16u);
    }
    const bool hi = FH_ != 0u;
    f16vec2 k0[4], k1[4];
    [[unroll]] for (int q = 0; q < 4; ++q) k0[q] = unpackFloat2x16(hi ? bx[q] : bo[q]), k1[q] = unpackFloat2x16(hi ? bo[q] : bx[q]);
#if defined(FRAG_R2LDS) && !defined(OSR_R2_SHUF)
    // layer B: the A rows through 512 bytes of LDS per subgroup (one 16-byte store, 16 16-byte reads the 16 lanes of a
    // half share) instead of 64 shuffles; the same products in the same order
    const uint sb = 32u * gl_SubgroupID;
    subgroupMemoryBarrierShared();
    osr_as[sb + gl_SubgroupInvocationID] = uvec4(ap[0], ap[1], ap[2], ap[3]);
    subgroupMemoryBarrierShared();
    [[unroll]] for (int j = 0; j < 8; ++j) {
        const uint r = 8u * FH_ + uint(j);
        const uvec4 l4 = osr_as[sb + r], u4 = osr_as[sb + r + 16u];
        c[j] = osr_dot8(uint[4](u4.x, u4.y, u4.z, u4.w), k1, osr_dot8(uint[4](l4.x, l4.y, l4.z, l4.w), k0, c[j]));
    }
#else
    [[unroll]] for (int j = 0; j < 8; ++j) {
        const uint r = 8u * FH_ + uint(j);
        uint lo[4], up[4];
        [[unroll]] for (int q = 0; q < 4; ++q) lo[q] = subgroupShuffle(ap[q], r), up[q] = subgroupShuffle(ap[q], r + 16u);
        c[j] = osr_dot8(up, k1, osr_dot8(lo, k0, c[j]));
    }
#endif
    return c;
}
#if defined(FRAG_R2LDS) && !defined(OSR_R2_SHUF)
// two products with the same A (c0 += A b0, c1 += A b1): each A row read from LDS once for both; the same sums per
// element as two osr_mma calls
#define OSR_MMA2 1
void osr_kk(float16_t b[8], out f16vec2 k0[4], out f16vec2 k1[4]) {
    uint bo[4], bx[4];
    [[unroll]] for (int q = 0; q < 4; ++q) bo[q] = packFloat2x16(f16vec2(b[2 * q], b[2 * q + 1])), bx[q] = subgroupShuffleXor(bo[q], 16u);
    const bool hi = FH_ != 0u;
    [[unroll]] for (int q = 0; q < 4; ++q) k0[q] = unpackFloat2x16(hi ? bx[q] : bo[q]), k1[q] = unpackFloat2x16(hi ? bo[q] : bx[q]);
}
void osr_mma2(f16vec2 a[4], float16_t b0[8], float16_t b1[8], inout float c0[8], inout float c1[8]) {
    f16vec2 k0[4], k1[4], m0[4], m1[4];
    osr_kk(b0, k0, k1);
    osr_kk(b1, m0, m1);
    const uint sb = 32u * gl_SubgroupID;
    subgroupMemoryBarrierShared();
    osr_as[sb + gl_SubgroupInvocationID] = uvec4(packFloat2x16(a[0]), packFloat2x16(a[1]), packFloat2x16(a[2]), packFloat2x16(a[3]));
    subgroupMemoryBarrierShared();
    [[unroll]] for (int j = 0; j < 8; ++j) {
        const uint r = 8u * FH_ + uint(j);
        const uvec4 l4 = osr_as[sb + r], u4 = osr_as[sb + r + 16u];
        const uint lo[4] = uint[4](l4.x, l4.y, l4.z, l4.w), up[4] = uint[4](u4.x, u4.y, u4.z, u4.w);
        c0[j] = osr_dot8(up, k1, osr_dot8(lo, k0, c0[j]));
        c1[j] = osr_dot8(up, m1, osr_dot8(lo, m0, c1[j]));
    }
}
#define MMA2(a, b0, b1, c0, c1) osr_mma2(a, b0, b1, c0, c1);
#endif
#if defined(OSR_I8) && defined(FRAG_R2LDS) && !defined(OSR_R2_SHUF)
// OSR_I8 (RX 6000, int8 set): products of an int8 weight matrix W (A operand, scale per row) and an int8 activation
// tile X^T (B operand, scale per column = per token): 4 v_dot4_i32_i8 per output element and k tile, the i32 sum carried
// over the whole k chain, one f32 multiply by (row scale x column scale) at its end. An int8 fragment is 8 values a lane
// in two dwords, the f16 fragment's elements: A row l % 16, columns 8 h .. + 7; B column l % 16, rows 8 h .. + 7. The A
// rows go through LDS as the f16 ones (8 bytes a lane, one 16-byte read per row). Weights: the host's int8 copy of the
// blob (model_k.cpp int8_copy): an [rows][K] matrix at its f16 byte offset, int8 row-major, then one f32 scale a row.
#extension GL_EXT_integer_dot_product : require
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer U2a { uvec2 v[]; };
shared uvec2 osr_a8[32 * FRAG_NSUB];
// A fragment of rows r0 .. r0 + 15, columns k0 .. k0 + 15 of the int8 [rows][K] matrix at byte offset off
uvec2 osr_wa(uint64_t wq, int off, int K, int r0, int k0) {
    return U2a(wq + uint64_t(off)).v[((r0 + int(FL_)) * K + k0 + 8 * int(FH_)) >> 3];
}
// scales of the rows r0 + 8 h + j of the lane's accumulator elements j
float[8] osr_ws(uint64_t wq, int off, int rows, int K, int r0) {
    U4a s = U4a(wq + uint64_t(off + rows * K));
    const int i = (r0 + 8 * int(FH_)) >> 2;
    const uvec4 a = s.v[i], b = s.v[i + 1];
    return float[8](uintBitsToFloat(a.x), uintBitsToFloat(a.y), uintBitsToFloat(a.z), uintBitsToFloat(a.w),
                    uintBitsToFloat(b.x), uintBitsToFloat(b.y), uintBitsToFloat(b.z), uintBitsToFloat(b.w));
}
int[8] CI() { return int[8](0, 0, 0, 0, 0, 0, 0, 0); }
// B column: k 0..7 (k0) and 8..15 (k1), half from lane l ^ 16
void osr_kk8(uvec2 b, out uvec2 k0, out uvec2 k1) {
    const uvec2 x = uvec2(subgroupShuffleXor(b.x, 16u), subgroupShuffleXor(b.y, 16u));
    const bool hi = FH_ != 0u;
    k0 = hi ? x : b, k1 = hi ? b : x;
}
void osr_put8(uvec2 a) {
    subgroupMemoryBarrierShared();
    osr_a8[32u * gl_SubgroupID + 2u * FL_ + FH_] = a;
    subgroupMemoryBarrierShared();
}
// the clamped accumulating form (v_dot4_i32_i8 ... clamp on gfx1030): one instruction per 4 products. The plain sum of
// dotPacked4x8EXT left an add after each dot4 and more VGPRs (gfx1030 llc, blk_enc0_i8); |sum| < 2^21 here, no clamping
int osr_dot16(uvec4 r, uvec2 k0, uvec2 k1, int s) {
    s = dotPacked4x8AccSatEXT(int(r.x), int(k0.x), s);
    s = dotPacked4x8AccSatEXT(int(r.y), int(k0.y), s);
    s = dotPacked4x8AccSatEXT(int(r.z), int(k1.x), s);
    return dotPacked4x8AccSatEXT(int(r.w), int(k1.y), s);
}
uvec4 osr_row8(int j) {
    const uint i = 32u * gl_SubgroupID + 2u * (8u * FH_ + uint(j));
    return uvec4(osr_a8[i], osr_a8[i + 1u]);
}
int[8] osr_mmai(uvec2 a, uvec2 b, int c[8]) {
    uvec2 k0, k1;
    osr_kk8(b, k0, k1);
    osr_put8(a);
    [[unroll]] for (int j = 0; j < 8; ++j) c[j] = osr_dot16(osr_row8(j), k0, k1, c[j]);
    return c;
}
// the same A with two B tiles (each A row read once)
void osr_mmai2(uvec2 a, uvec2 b0, uvec2 b1, inout int c0[8], inout int c1[8]) {
    uvec2 k0, k1, m0, m1;
    osr_kk8(b0, k0, k1);
    osr_kk8(b1, m0, m1);
    osr_put8(a);
    [[unroll]] for (int j = 0; j < 8; ++j) {
        const uvec4 r = osr_row8(j);
        c0[j] = osr_dot16(r, k0, k1, c0[j]);
        c1[j] = osr_dot16(r, m0, m1, c1[j]);
    }
}
// activations: int8 of v / s to nearest even, clamped to +-127 (the low byte of the f32 sum); inv = 127 / amax of the
// token's values (its column: the lane's and lane l ^ 16's), s = amax / 127
uint osr_q8(float v, float inv) { return floatBitsToUint(clamp(fma(v, inv, 12582912.0), 12582785.0, 12583039.0)); }
uint osr_pk4(float a, float b, float c, float d, float inv) {
    return (osr_q8(a, inv) & 0xFFu) | ((osr_q8(b, inv) & 0xFFu) << 8) | ((osr_q8(c, inv) & 0xFFu) << 16) | (osr_q8(d, inv) << 24);
}
uvec2 osr_qf(float m[8], float inv) { return uvec2(osr_pk4(m[0], m[1], m[2], m[3], inv), osr_pk4(m[4], m[5], m[6], m[7], inv)); }
float osr_amax(float m[8], float x) { [[unroll]] for (int i = 0; i < 8; ++i) x = max(x, abs(m[i])); return x; }
float osr_cmax(float x) { return max(x, subgroupShuffleXor(x, 16u)); }
float osr_inv(float amax) { return amax > 0.0 ? 127.0 / amax : 0.0; }
#endif
float16_t[8] osr_mma(f16vec2 a[4], float16_t b[8], float16_t c[8]) { return HF(osr_mma(a, b, CF(c))); }
#define coopMatMulAdd(a, b, c) osr_mma(a, b, c)
#define MADDTO(a, b) a = MADD(a, b)
#define CPB(b, h) { b = h; }
#define CPA(a, h) { MH h_ = h; [[unroll]] for (int q_ = 0; q_ < 4; ++q_) a[q_] = f16vec2(h_[2 * q_], h_[2 * q_ + 1]); }
#define BTOA(a, b) CPA(a, b)
#define ROWS8(t, m) float16_t t[8] = m;
#define ROWS8F(t, m) float t[8] = m;
#define PUTB(b, t) { b = t; }
#define PUTCF(m, t) { m = t; }
#define FRAG_IX_FILL(tid, n)
#define FRAG_IDX(ix) float ix[8]; [[unroll]] for (int i_ = 0; i_ < 8; ++i_) ix[i_] = float(16u * (8u * FH_ + uint(i_)) + FL_);
#else
#define CF(x) MC(x)
#define HF(x) MH(x)
#define MADD(a, b) a + b
#define MSUB(a, b) a - b
#define MADDTO(a, b) a += b
#endif

#if OSR_FRAG && defined(FRAG_IX) && !defined(OSR_RDNA2)
shared float osr_ix[256];
#define FRAG_IX_FILL(tid, n) for (uint i_ = (tid); i_ < 256u; i_ += (n)) osr_ix[i_] = float(i_);
#define FRAG_IDX(ix) MC ix; coopMatLoad(ix, osr_ix, 0u, 16u, RM);
#endif

#if defined(OSR_LDS_COPY) && !defined(FRAG_NO_SCRATCH)
#ifndef FRAG_NSUB
#error "FRAG_NSUB: subgroups per workgroup"
#endif
shared float16_t osr_fh[256 * FRAG_NSUB];
shared float osr_ff[256 * FRAG_NSUB];
#define FRB (256u * gl_SubgroupID)
#define FSYNC() { subgroupMemoryBarrierShared(); subgroupBarrier(); }
#define FRE(i) (FRB + (8u * (gl_SubgroupInvocationID >> 4) + uint(i)) * 16u + (gl_SubgroupInvocationID & 15u))
#define LDS_T(m) { FSYNC(); coopMatStore(m, osr_fh, FRB, 16u, RM); FSYNC(); }
#define CPA(a, h) { MH h_ = h; LDS_T(h_) coopMatLoad(a, osr_fh, FRB, 16u, CM); FSYNC(); }
#define CPB(b, h) { MH h_ = h; LDS_T(h_) coopMatLoad(b, osr_fh, FRB, 16u, RM); FSYNC(); }
#define ROWS8(t, m) float16_t t[8]; { MH m_ = m; LDS_T(m_) for (int i_ = 0; i_ < 8; ++i_) t[i_] = osr_fh[FRE(i_)]; FSYNC(); }
#define ROWS8F(t, m) float t[8]; { MC m_ = m; FSYNC(); coopMatStore(m_, osr_ff, FRB, 16u, RM); FSYNC(); \
        for (int i_ = 0; i_ < 8; ++i_) t[i_] = osr_ff[FRE(i_)]; FSYNC(); }
#define PUTB(b, t) { FSYNC(); for (int i_ = 0; i_ < 8; ++i_) osr_fh[FRE(i_)] = t[i_]; FSYNC(); coopMatLoad(b, osr_fh, FRB, 16u, RM); FSYNC(); }
#define PUTCF(m, t) { FSYNC(); for (int i_ = 0; i_ < 8; ++i_) osr_ff[FRE(i_)] = t[i_]; FSYNC(); coopMatLoad(m, osr_ff, FRB, 16u, RM); FSYNC(); }
#define BTOA(a, b) { FSYNC(); coopMatStore(b, osr_fh, FRB, 16u, RM); FSYNC(); coopMatLoad(a, osr_fh, FRB, 16u, CM); FSYNC(); }
#elif defined(OSR_GFX11)
#define FRAG_HI ((gl_SubgroupInvocationID & 16u) != 0u)
#define X16(v) unpackFloat2x16(subgroupShuffleXor(packFloat2x16(v), 16u))
#define X16F(v) vec2(subgroupShuffleXor((v).x, 16u), subgroupShuffleXor((v).y, 16u))
// elements 2 k, 2 k + 1 are rows 4 k + h, 4 k + 2 + h; the other parity is lane l ^ 16's
#ifdef RRL_H8   // L / M h8 kernels: a 16-bit select per element (4 v_cndmask_b16 per pair instead of 2 v_cndmask_b32 + 3 v_mov_b16)
#define CPB(b, h) { [[unroll]] for (int k_ = 0; k_ < 4; ++k_) { \
        f16vec2 m_ = f16vec2(h[2 * k_], h[2 * k_ + 1]), o_ = X16(m_); \
        b[4 * k_] = FRAG_HI ? o_.x : m_.x; b[4 * k_ + 1] = FRAG_HI ? m_.x : o_.x; \
        b[4 * k_ + 2] = FRAG_HI ? o_.y : m_.y; b[4 * k_ + 3] = FRAG_HI ? m_.y : o_.y; } }
#else
#define CPB(b, h) { [[unroll]] for (int k_ = 0; k_ < 4; ++k_) { \
        f16vec2 m_ = f16vec2(h[2 * k_], h[2 * k_ + 1]), o_ = X16(m_); \
        f16vec2 ev_ = FRAG_HI ? o_ : m_, od_ = FRAG_HI ? m_ : o_; \
        b[4 * k_] = ev_.x, b[4 * k_ + 1] = od_.x, b[4 * k_ + 2] = ev_.y, b[4 * k_ + 3] = od_.y; } }
#endif
#define CPA(a, h) CPB(a, h)
#define BTOA(a, b) { [[unroll]] for (int i_ = 0; i_ < 16; ++i_) a[i_] = b[i_]; }
// half 0 keeps its rows 0, 2 .. 6 (elements 0..3) and takes rows 1 .. 7 from half 1's elements 0..3; half 1 keeps rows
// 9 .. 15 (elements 4..7) and takes rows 8 .. 14 from half 0's elements 4..7
#define ROWS8_(T2, XS, t, m_) [[unroll]] for (int q_ = 0; q_ < 2; ++q_) { \
        T2 lo_ = T2(m_[2 * q_], m_[2 * q_ + 1]), up_ = T2(m_[4 + 2 * q_], m_[5 + 2 * q_]); \
        T2 r_ = XS(FRAG_HI ? lo_ : up_), kp_ = FRAG_HI ? up_ : lo_; \
        T2 ev_ = FRAG_HI ? r_ : kp_, od_ = FRAG_HI ? kp_ : r_; \
        t[4 * q_] = ev_.x, t[4 * q_ + 1] = od_.x, t[4 * q_ + 2] = ev_.y, t[4 * q_ + 3] = od_.y; }
#define ROWS8(t, m) float16_t t[8]; { MH m_ = m; ROWS8_(f16vec2, X16, t, m_) }
#define ROWS8F(t, m) float t[8]; { MC m_ = m; ROWS8_(vec2, X16F, t, m_) }
// rows 0..7 from half 0, 8..15 from half 1
#define PUTB(b, t) { [[unroll]] for (int q_ = 0; q_ < 4; ++q_) { \
        f16vec2 m_ = f16vec2(t[2 * q_], t[2 * q_ + 1]), o_ = X16(m_); \
        f16vec2 lo_ = FRAG_HI ? o_ : m_, up_ = FRAG_HI ? m_ : o_; \
        b[2 * q_] = lo_.x, b[2 * q_ + 1] = lo_.y, b[8 + 2 * q_] = up_.x, b[9 + 2 * q_] = up_.y; } }
// element k (row 2 k + h): half 0 keeps rows 0 .. 6 (its t[2 k]) and takes rows 8 .. 14 from half 1's t[2 k]; half 1 takes
// rows 1 .. 7 from half 0's t[2 k + 1] and keeps rows 9 .. 15 (its t[2 k + 1])
#define PUTCF(m, t) { [[unroll]] for (int k_ = 0; k_ < 4; ++k_) { \
        float s_ = FRAG_HI ? t[2 * k_] : t[2 * k_ + 1], r_ = subgroupShuffleXor(s_, 16u); \
        m[k_] = FRAG_HI ? r_ : t[2 * k_]; m[4 + k_] = FRAG_HI ? t[2 * k_ + 1] : r_; } }
#endif
