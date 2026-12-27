// SPDX-License-Identifier: GPL-3.0-or-later
// The M head of the fast profile (OSR_RRL_FAST=1) for one render pixel from the 17 up channels in f32: Ajab = sig(0, 1, 10),
// Mvec = softmax(11, 12, 13), Aniso from 14, 15, 16, Hidden = GRU (z = sig(c[6 + k]), h = mix(prev, tanh(c[2 + k]), z),
// prev = hidp). f32 throughout: sigmoids without the f16 rounding, tanh = 1 - 2 / (e^2a + 1), stores rounded to nearest
// (packUnorm4x8 / packSnorm4x8, f16 RN). Used by rrl_head.comp (FOLDED 1 FAST) and by the M dec1 block (rrl_block.comp HEADM).
#ifndef RRL_HEAD_M_GLSL
#define RRL_HEAD_M_GLSL
#ifndef NLOG2E   // as rrl_head_l.glsl (not included here: its locals clash with rrl_block.comp macros)
#define NLOG2E uintBitsToFloat(0xBFB8AA3Bu)
#define LOG2E uintBitsToFloat(0x3FB8AA3Bu)
#define TLOG2E uintBitsToFloat(0x4038AA3Bu)
#endif

layout(buffer_reference, std430, buffer_reference_align = 8) buffer RHU2 { uvec2 v[]; };
float sigx(float x) { return 1.0 / (1.0 + exp2(x * NLOG2E)); }
#ifdef HEAD_V2   // the sign by its bit (r >= 0): one and_or instead of a compare and a select
float tanhx(float t) { const float r = fma(-2.0, 1.0 / (exp2(abs(t) * TLOG2E) + 1.0), 1.0); return uintBitsToFloat(floatBitsToUint(r) | (floatBitsToUint(t) & 0x80000000u)); }
// the unorm code round(255 v) as packUnorm4x8 gives it (255 v rounded to f32, then to the nearest even integer), the integer made by the
// add into 2^23 (the code is the low byte of the float): no clamp, the inputs are sigmoids and softmax outputs in [0, 1]
uint un8(float v) { precise float t = v * 255.0; precise float r = t + 8388608.0; return floatBitsToUint(r) & 0xFFu; }
#else
float tanhx(float t) { const float r = fma(-2.0, 1.0 / (exp2(abs(t) * TLOG2E) + 1.0), 1.0); return t < 0.0 ? -r : r; }
#endif

// the four surfaces of one pixel: Aniso (f16x4 as two words), Ajab, Mvec, Hidden; prev = last frame's hidden (hidp)
uvec4 head_m_v(float cf[17], vec4 prev, float ks, float kt, out uint an1) {
    const int CA0 = 0, CA1 = 1, CA2 = 10, CM0 = 11, CAN = 14;
    const float A = ks * sigx(clamp(cf[CAN], -20.0, 20.0)), B = ks * sigx(clamp(cf[CAN + 1], -20.0, 20.0));
    const float z = A * B * tanhx(cf[CAN + 2] * kt);
    an1 = packFloat2x16(f16vec2(z, 0.0));
#ifdef HEAD_V2
    const uint aj = un8(sigx(cf[CA0])) | (un8(sigx(cf[CA1])) << 8) | (un8(sigx(cf[CA2])) << 16);
    const float m = max(max(cf[CM0], cf[CM0 + 1]), cf[CM0 + 2]);
    const vec3 ex = exp2((vec3(cf[CM0], cf[CM0 + 1], cf[CM0 + 2]) - m) * LOG2E);
    const vec3 sm = ex * (1.0 / (ex.x + ex.y + ex.z));
    const uint mv = un8(sm.x) | (un8(sm.y) << 8) | (un8(sm.z) << 16);
#else
    const uint aj = packUnorm4x8(vec4(sigx(cf[CA0]), sigx(cf[CA1]), sigx(cf[CA2]), 0.0));
    const float m = max(max(cf[CM0], cf[CM0 + 1]), cf[CM0 + 2]);
    const vec3 ex = exp2((vec3(cf[CM0], cf[CM0 + 1], cf[CM0 + 2]) - m) * LOG2E);
    const uint mv = packUnorm4x8(vec4(ex * (1.0 / (ex.x + ex.y + ex.z)), 0.0));
#endif
    vec4 hn;
    [[unroll]] for (int k = 0; k < 4; ++k) hn[k] = mix(prev[k], tanhx(cf[2 + k]), sigx(cf[6 + k]));
    return uvec4(packFloat2x16(f16vec2(A * A, B * B)), aj, mv, packSnorm4x8(hn));
}
void head_m_px(float cf[17], uint pix, RrlFrame F) {
    const vec4 prev = F.reset != 0 ? vec4(0.0) : vec4(RF16x4(F.hidp).v[pix]);
    uint an1;
    const uvec4 r = head_m_v(cf, prev, F.k_scale, F.k_tanh, an1);
    RHU2(F.aniso).v[pix] = uvec2(r.x, an1);
    RU32(F.ajab).v[pix] = r.y;
    RU32(F.mvec).v[pix] = r.z;
    RU32(F.hid_cur).v[pix] = r.w;
}

#ifdef HEAD12   // Aniso, Mvec and Ajab as one 12-byte record at F.aniso: a^2 | b^2, z | mvec x y, mvec z | ajab x y z
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer RHU3 { uvec3 v[]; };
uvec3 rec12(uvec4 r, uint an1) { return uvec3(r.x, an1 | (r.z << 16), (r.z >> 16) | (r.y << 8)); }
#endif
#ifdef HEADM
#ifndef HMX_K
#define HMX_K 0
#endif
// The M dec1 block's epilogue (rrl_block.comp HEADM, C = 64, NW = 2): the dec0 up of the window's 16 d1 pixels straight
// from x^T (no d1 tensor, no head kernel) and the head of their 64 render pixels. Up rows packed for the head (host
// "hu", model_rrl.cpp): the 17 channels the head reads of the 4 sub-pixels in 5 row tiles, lane half h holding sub-pixels
// 2 h and 2 h + 1 (slot s = 8 tile + element: sub-pixel 2 h + s / 17, channel s % 17), so each lane runs the head of its
// two render pixels (2 X + {0, 1}, 2 Y + h) with no lane exchange. hu = [A natural K][A stored K][bias f32], A in the
// wb8p chunk order (ld2a). HMX: K in the arena's stored order and the up output rounded to E4M3 (the bits of
// rrl_head1ux); else K = the accumulator channel order (no lane exchange) and the up output used in f32
const int HU_A = HMX_K * 5120, HU_B = 10240;
#ifdef RRL_H8   // the up tiles in row order (ROWS8F): the slot of element i of lane half h stays 8 tile + i
#define HM_U float u[40]
#define HM_E(s) u[s]
#else
#define HM_U MC u[5]
#define HM_E(s) u[s >> 3][s & 7]
#endif
// B fragments of the up: x^T rounded to E4M3 as the d1 store does (q4)
void hm_b(MC xf[4], out MBB b[4]) {
#if HMX_K
    const uint h = gl_SubgroupInvocationID >> 4u;
    [[unroll]] for (int pl = 0; pl < 2; ++pl) {
        uvec4 w;
        [[unroll]] for (int m = 0; m < 4; ++m)
            w[m] = pack32(floate4m3BitsToUintEXT(q4(vec4(xf[2 * pl][2 * m], xf[2 * pl][2 * m + 1], xf[2 * pl + 1][2 * m], xf[2 * pl + 1][2 * m + 1]))));
        uvec2 ev, od;   // stored k tiles 2 pl (words 2 h + d of lane half 0) and 2 pl + 1 (words 4 + 2 h + d, lane half 1)
        [[unroll]] for (int d = 0; d < 2; ++d) {
            const uint r = subgroupShuffleXor(h == 0u ? w[2 + d] : w[d], 16u);
            ev[d] = h == 0u ? w[d] : r;
            od[d] = h == 0u ? r : w[2 + d];
        }
        [[unroll]] for (int i = 0; i < 8; ++i) {
            b[2 * pl][i] = uintBitsToFloate4m3EXT(uint8_t(ev[i >> 2] >> (8 * (i & 3))));
            b[2 * pl + 1][i] = uintBitsToFloate4m3EXT(uint8_t(od[i >> 2] >> (8 * (i & 3))));
        }
    }
#elif defined(RRL_H8)
    [[unroll]] for (int j = 0; j < 4; ++j) {
        MH h;
        [[unroll]] for (int i = 0; i < 8; i += 4) {
            const f16vec4 q = qh4c(vec4(xf[j][i], xf[j][i + 1], xf[j][i + 2], xf[j][i + 3]));
            h[i] = q.x; h[i + 1] = q.y; h[i + 2] = q.z; h[i + 3] = q.w;
        }
        CPB(b[j], h)
    }
#else
    // the four codes as one word (w4) and the fragment filled from its bytes: no per-element move of the vec4 conversion
    [[unroll]] for (int j = 0; j < 4; ++j)
        [[unroll]] for (int i = 0; i < 8; i += 4) {
            const uint w = w4(q4(vec4(xf[j][i], xf[j][i + 1], xf[j][i + 2], xf[j][i + 3])));
            PUT4(b[j], i, w)
        }
#endif
}
void hm_cf(HM_U, int q, out float cf[17]) {
    [[unroll]] for (int k = 0; k < 17; ++k) {
        const int s = 17 * q + k;
#if HMX_K
#ifdef OSR_ACO
        cf[k] = float(osr_qe4_pair(vec2(u[s >> 3][s & 7], 0.0)).x);
#else
        cf[k] = float(floate4m3_t(clamp(u[s >> 3][s & 7], -448.0, 448.0)));
#endif
#else
        cf[k] = HM_E(s);
#endif
    }
}
void hm_px(int wx, int wy, HM_U) {
    const uint lane = gl_SubgroupInvocationID;
    const int t = int(lane & 15u), h = int(lane >> 4u);
    const int Xi = 4 * wx + (t & 3) - p.sx, Yi = 4 * wy + (t >> 2) - p.sy;
    RrlFrame F = RrlFrame(p.out_);
    const int y = 2 * Yi + h, rw = F.render.x;
    if (Xi < 0 || Yi < 0 || Xi >= p.w || Yi >= p.h || y >= F.render.y || 2 * Xi >= rw) return;
    const uint pix = uint(y * rw + 2 * Xi);
    float c0[17], c1[17];
    hm_cf(u, 0, c0);
    hm_cf(u, 1, c1);
    const bool even = (rw & 1) == 0;
    const bool has1 = even || (2 * Xi + 1 < rw);
    vec4 prev0 = vec4(0.0), prev1 = vec4(0.0);
    if (F.reset == 0) {
        if (even) {
            const uvec4 pq = RU32x4(F.hidp).v[pix >> 1];
            prev0 = vec4(unpackFloat2x16(pq.x), unpackFloat2x16(pq.y));
            prev1 = vec4(unpackFloat2x16(pq.z), unpackFloat2x16(pq.w));
        } else {
            prev0 = vec4(RF16x4(F.hidp).v[pix]);
            if (has1) prev1 = vec4(RF16x4(F.hidp).v[pix + 1u]);
        }
    }
    uint a0, a1;
    const uvec4 r0 = head_m_v(c0, prev0, F.k_scale, F.k_tanh, a0);
    const uvec4 r1 = head_m_v(c1, prev1, F.k_scale, F.k_tanh, a1);
#ifdef HEAD12
    const uvec3 q0 = rec12(r0, a0), q1 = rec12(r1, a1);
    if (even) {
        const uint o = 3u * (pix >> 1);
        RHU2 A = RHU2(F.aniso);
        A.v[o] = q0.xy, A.v[o + 1u] = uvec2(q0.z, q1.x), A.v[o + 2u] = q1.yz;
        RHU2(F.hid_cur).v[pix >> 1] = uvec2(r0.w, r1.w);
    } else {
        RHU3(F.aniso).v[pix] = q0;
        RU32(F.hid_cur).v[pix] = r0.w;
        if (has1) {
            RHU3(F.aniso).v[pix + 1u] = q1;
            RU32(F.hid_cur).v[pix + 1u] = r1.w;
        }
    }
#else
    if (even) {   // even width: both pixels inside, one 16-byte / 8-byte access per surface
        RU32x4(F.aniso).v[pix >> 1] = uvec4(r0.x, a0, r1.x, a1);
        RHU2(F.ajab).v[pix >> 1] = uvec2(r0.y, r1.y);
        RHU2(F.mvec).v[pix >> 1] = uvec2(r0.z, r1.z);
        RHU2(F.hid_cur).v[pix >> 1] = uvec2(r0.w, r1.w);
    } else {
        RHU2(F.aniso).v[pix] = uvec2(r0.x, a0);
        RU32(F.ajab).v[pix] = r0.y;
        RU32(F.mvec).v[pix] = r0.z;
        RU32(F.hid_cur).v[pix] = r0.w;
        if (has1) {
            RHU2(F.aniso).v[pix + 1u] = uvec2(r1.x, a1);
            RU32(F.ajab).v[pix + 1u] = r1.y;
            RU32(F.mvec).v[pix + 1u] = r1.z;
            RU32(F.hid_cur).v[pix + 1u] = r1.w;
        }
    }
#endif
}
#ifdef RRL_H8   // RDNA3 (NW = 1): one window, the up tiles read in row order
void head_xf1(int wx, int wy, MC x0[4]) {
    MB b0[4];
    hm_b(x0, b0);
    float f0[40];
    MC ub[5];   // the bias tiles at once (each is 8 separate 4-byte loads on RDNA3)
    [[unroll]] for (int tt = 0; tt < 5; ++tt) GLD(ub[tt], RF32(p.wb8 + uint64_t(HU_B)), 16 * tt, 0, CM);
    subgroupMemoryBarrierBuffer();
    [[unroll]] for (int tt = 0; tt < 5; ++tt) {
        MC u = ub[tt];
        [[unroll]] for (int c = 0; c < 2; ++c) {
            MA a0, a1;
            ld2a(p.wb8 + uint64_t(HU_A), (16 * tt) * 64 + 32 * c, 64, a0, a1);
            u = coopMatMulAdd(a0, b0[2 * c], u);
            u = coopMatMulAdd(a1, b0[2 * c + 1], u);
        }
        ROWS8F(t0, u)
        [[unroll]] for (int i = 0; i < 8; ++i) f0[8 * tt + i] = t0[i];
    }
    hm_px(wx, wy, f0);
}
#else
void head_xf(int wx, int wy, MC x0[4], MC x1[4]) {
    MBB b0[4], b1[4];
    hm_b(x0, b0);
    hm_b(x1, b1);
    MC u0[5], u1[5];
    [[unroll]] for (int tt = 0; tt < 5; ++tt) {
        GLD(u0[tt], RF32(p.wb8 + uint64_t(HU_B)), 16 * tt, 0, CM);
        u1[tt] = u0[tt];
        [[unroll]] for (int c = 0; c < 2; ++c) {
            MAA a0, a1;
            ld2a(p.wb8 + uint64_t(HU_A), (16 * tt) * 64 + 32 * c, 64, a0, a1);
            u0[tt] = coopMatMulAdd(a0, b0[2 * c], u0[tt]);
            u0[tt] = coopMatMulAdd(a1, b0[2 * c + 1], u0[tt]);
            u1[tt] = coopMatMulAdd(a0, b1[2 * c], u1[tt]);
            u1[tt] = coopMatMulAdd(a1, b1[2 * c + 1], u1[tt]);
        }
    }
    hm_px(wx, wy, u0);
    hm_px(wx + 1, wy, u1);
}
#endif
#endif
#endif
