// SPDX-License-Identifier: GPL-3.0-or-later
// The linears of the RX 6000 kernels with one token per lane (pwin_lane.comp, pwin_reg_r2.comp): the weights as scalars and
// v_dot2 on f16 pairs. Included after the push block p and the LDS array S.
// The weights blob as a uniform buffer (set 0, binding 0: vkexec.cpp weights()), 16-byte values. A uniform index
// gives scalar loads (s_buffer_load); through a buffer reference the RX 6800 driver made a vector load of each one, all 32
// lanes fetching the same 16 bytes (kit 9 ISA). As many values as kWeightsUbo (gpu.hpp) bytes hold.
layout(set = 0, binding = 0, std140) uniform WeightsUbo { uvec4 v[262144]; } wubo;

#ifdef OSR_ACO   // Mesa's RADV (osr_aco.glsl)
float d2(uint w, uint x, float a) { return dot2_acc(unpackFloat2x16(w), unpackFloat2x16(x), a); }
// the _la kernels (PART 1): ACO moves their scalar loads up and spills them to VGPR lanes, so the vector load and readlane
#if !defined(WVM) && defined(PART)
#if PART == 1
#define WVM 1
#endif
#endif
#else
float d2(uint w, uint x, float a) {
    const f16vec2 u = unpackFloat2x16(w), v = unpackFloat2x16(x);
    return fma(float(u.x), float(v.x), fma(float(u.y), float(v.y), a));
}
#endif
// f16 pairs made in registers go through PKO, an add of 0 (the window shift is 0..7), and through one more inside every
// loop that uses them: without it the compiler forwards the two halves and makes v_fma_mix (one product) of each in place
// of one v_dot2, which it matches within a block only. Unlike an xor the add cannot be split into the halves
#if defined(OSR_ACO) && !defined(OSR_NO_DOT2)
#define ZERO 0u
#else
#define ZERO (uint(p.sx) >> 3)
#endif
#define PKO(a, b) (packFloat2x16(f16vec2(a, b)) + ZERO)
// one step of a linear: a[b + i] += 8 weights (the 16-byte value r + (b + i) st, scalar) . 4 pairs y_, i < NB. All the rows'
// weights are loaded together, then each pair goes over all the rows: 48-80 SGPRs of weights in flight and no dependent
// v_dot2 in a row (row by row the compiler had two or three loads in flight and waited for each: the layers with few
// windows took twice the time). Constant loops only: with any other the weights reach LLVM as one <8 x half> and no v_dot2
// is made
#define STEP(a_, b_, NB_, r_, st_) { uvec4 v_[NB_]; \
        WROWS(v_, NB_, (r_) + (b_) * (st_), st_) \
        [[unroll]] for (int k_ = 0; k_ < 4; ++k_) [[unroll]] for (int i_ = 0; i_ < (NB_); ++i_) a_[(b_) + i_] = d2(v_[i_][k_], y_[k_], a_[(b_) + i_]); }
#ifdef WVM   // the other way to the same SGPRs: a vector load with a row per lane, then readlane (CMakeLists.txt says which and why)
#define WROWS(v_, NB_, r_, st_) const uvec4 w_ = U4a(p.wb).v[(r_) + int(gl_SubgroupInvocationID) % (NB_) * (st_)]; \
        [[unroll]] for (int i_ = 0; i_ < (NB_); ++i_) v_[i_] = uvec4(subgroupBroadcast(w_.x, uint(i_)), subgroupBroadcast(w_.y, uint(i_)), subgroupBroadcast(w_.z, uint(i_)), subgroupBroadcast(w_.w, uint(i_)));
#else
#define WROWS(v_, NB_, r_, st_) [[unroll]] for (int i_ = 0; i_ < (NB_); ++i_) v_[i_] = wubo.v[(r_) + i_ * (st_)];
#endif
#define RB(NR_) ((NR_) % 16 == 0 ? 16 : (NR_) % 20 == 0 ? 20 : (NR_) % 12 == 0 ? 12 : 8)
// NR rows (first at r, st apart) . N pairs in registers
#define ROWS(a_, NR_, r_, st_, p_, N_) [[unroll]] for (int j_ = 0; j_ < (N_) / 4; ++j_) { \
        const uint y_[4] = uint[4](p_[4 * j_], p_[4 * j_ + 1], p_[4 * j_ + 2], p_[4 * j_ + 3]); \
        [[unroll]] for (int b_ = 0; b_ < (NR_); b_ += RB(NR_)) STEP(a_, b_, RB(NR_), (r_) + j_, st_) }
// the same with the pairs in S, so_ apart from o on, 4 read a step, in a loop (small enough for the instruction cache)
#define ROWS_S(a_, NR_, r_, st_, o_, N_) ROWS_SS(a_, NR_, r_, st_, o_, 1, N_)
#define ROWS_SS(a_, NR_, r_, st_, o_, so_, N_) [[dont_unroll]] for (int j_ = 0; j_ < (N_) / 4; ++j_) { \
        const int s_ = (o_) + 4 * (so_) * j_; \
        const uint y_[4] = uint[4](S[s_] + ZERO, S[s_ + (so_)] + ZERO, S[s_ + 2 * (so_)] + ZERO, S[s_ + 3 * (so_)] + ZERO); \
        [[unroll]] for (int b_ = 0; b_ < (NR_); b_ += RB(NR_)) STEP(a_, b_, RB(NR_), (r_) + j_, st_) }
float wf32(int o, int i) { return uintBitsToFloat(wubo.v[o / 16 + (i >> 2)][i & 3]); }   // f32 value i at byte offset o
