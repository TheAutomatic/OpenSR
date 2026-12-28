// SPDX-License-Identifier: GPL-3.0-or-later
// Per-frame parameter block of the RRLite frame kernels (rrl_expo, rrl_feat, rrl_head, rrl_post, rrl_down), written
// by the host into the upload ring (runtime/src/model_rrl.cpp) or by gpu/tools/rrl_gpu.py frame_block(). Every
// kernel takes one push constant: the address of this block. Ping-pong state is resolved by the host: *_cur is
// written this frame, *_prev holds last frame's. Scalar layout; offsets in the comments are bytes.
// Sizes: render (w, h); network (Wn, Hn) = render rounded up to 32; internal (Wi, Hi) = ((3 ow + 1) / 2, (3 oh + 1) / 2);
// down (Wd, Hd) = ((Wi + 1) / 2, (Hi + 1) / 2); output (ow, oh).
// Buffer formats (row-major, no padding unless said):
//   color f16x4 [h][w] (ingested, linear HDR)          depth f32 [h][w]          mv f32x2 [h][w] (x mv_scale = render px)
//   noise u16 [8][256] (the DLL's blue-noise LUT)      expo_* f32 (exposure, f16 value truncated, as the R16F surface)
//   lum f32 scratch (rrl_expo)                         mvd_* f16x2 [h][w] dilated MV (internal px), ping-pong
//   mve, mvn f16x2 [h][w] eroded / non-dilated MV      dsh u32 [Hd][Wd] DownsampledHistory 10:10:10:2 (log / 2.45)
//   hid_* u32 [h][w] HiddenHistory SNORM8x4, ping-pong feat f16 [Hn + 2][Wn + 2][20] dithered enc0 features (row
//   stride Wn + 2: shifted windows reach one pixel past the network size; negative coordinates read |X|)
//   hidp f16x4 [h][w] last frame's hidden sampled at the dilated reprojection (0 outside / reset), for the M GRU
//   dec0: L f16 [Hn][Wn][32] logical (dec0 block output), M E4M3 arena [1][Hn][Wn][32] (up output)
//   aniso f16x4 [h][w] (a^2, b^2, a b tanh, 0)         ajab, mvec u32 [h][w] UNORM8x4
//   ih_* f16x4 [Hi][Wi] InternalHistory (log), ping-pong  ohr u32 [Hi][Wi] OutputHistRes 11:11:10 (log / 2.45)
//   out f16x4 [oh][opitch] (alpha 1), or with ofmt != 0 the game's output format, rows opitch_b bytes apart (osr_pack)
layout(buffer_reference, scalar, buffer_reference_align = 8) OSR_RO buffer RrlFrame {
    ivec2 render;        // 0
    ivec2 net;           // 8
    ivec2 internal;      // 16
    ivec2 down;          // 24
    ivec2 outsz;         // 32
    vec2 jitter;         // 40 current jitter, render px (as NGX takes it)
    vec2 prev_jitter;    // 48
    vec2 mv_scale;       // 56
    int reset;           // 64 1: no history (first frame, camera cut)
    int frame_index;     // 68 noise LUT row = frame_index % 8
    int depth_inverted;  // 72
    int preset;          // 76 1 = L, 2 = M
    vec2 motion_gain;    // 80 (g268, g272): L (5.137703895568848, 0.08225890249013901), M (9.045065879821777, 0.22356849908828735)
    float gate;          // 88 exp(s0f80)
    float k_scale;       // 92 min(exp(s0f60), 8)
    float k_tanh;        // 96 exp(s0f70)
    int opitch;          // 100 output row pitch in pixels
    uint64_t color;      // 104
    uint64_t depth;      // 112
    uint64_t mv;         // 120
    uint64_t noise;      // 128
    uint64_t expo_cur;   // 136
    uint64_t expo_prev;  // 144
    uint64_t lum;        // 152
    uint64_t mvd_cur;    // 160
    uint64_t mvd_prev;   // 168
    uint64_t mve;        // 176
    uint64_t mvn;        // 184
    uint64_t dsh;        // 192
    uint64_t hid_cur;    // 200
    uint64_t hid_prev;   // 208
    uint64_t feat;       // 216
    uint64_t hidp;       // 224
    uint64_t dec0;       // 232
    uint64_t aniso;      // 240
    uint64_t ajab;       // 248
    uint64_t mvec;       // 256
    uint64_t ih_cur;     // 264
    uint64_t ih_prev;    // 272
    uint64_t ohr;        // 280
    uint64_t out_;       // 288
    ivec2 prev_render;   // 296 last frame's render size (= render on reset): size of hid_prev / mvd_prev
    int mv_hi;           // 304 1: mv is f32x2 [oh][ow] in output px (mvhi variants: point sample, no dilation)
    int ofmt;            // 308 0: out is f16x4; else the Fmt of runtime/src/context.hpp (1 RGBA8, 2 BGRA8, 3 RGB10A2, 10 R11G11B10F, 11 RGBA32F, 13 RGB9E5)
    uint opitch_b;       // 312 output row pitch in bytes (ofmt != 0)
    ivec2 obase;         // 316 rrl_down*_v: texel of the game's output texture at output pixel (0, 0) (its subrect)
    ivec2 corg;          // 324 VIEWS: texel of the game's colour / depth / motion textures at pixel (0, 0) (subrects)
    ivec2 dorg;          // 332
    ivec2 morg;          // 340
};                       // 348 bytes
#ifdef VIEWS   // the *_v variants (D3D12): set 0 = views 0..2 colour / depth / motion, binding 1 = the output UAV
#extension GL_EXT_samplerless_texture_functions : require
layout(set = 0, binding = 0) uniform texture2D rrl_views[16];
#if defined(TEX_HIST) && TEX_HIST != 0   // *_tv / *_tbv: views 3..7 the history textures, UAVs 1..4 (formats of their own), sampler
layout(set = 0, binding = 1) uniform writeonly image2D rrl_outs[8];
layout(set = 0, binding = 2) uniform sampler rrl_lin_clamp;
#else
layout(set = 0, binding = 1, rgba16f) uniform writeonly image2D rrl_outs[2];
#ifdef OPACK
layout(set = 0, binding = 1) uniform writeonly image2D rrl_outs_p[2];   // the same UAVs, f32 data (osr_pack_value)
#endif
#endif
#if defined(OHR_TEX) && OHR_TEX != 0
layout(set = 0, binding = 0) uniform utexture2D rrl_ohr_s[16];
layout(set = 0, binding = 1, r32ui) uniform writeonly uimage2D rrl_ohr_u[8];
#endif
#endif

#ifndef RRL_FRAME_NO_PUSH        // kernels with push constants of their own read the block through an address they get
#ifndef RRL_PUSH_X
#define RRL_PUSH_X
#endif
layout(push_constant, scalar) uniform RrlPush { OSR_PC0 uint64_t frame; RRL_PUSH_X } rrl_push;
#define RRL_F RrlFrame(rrl_push.frame)
#if defined(TEX_HIST) && TEX_HIST != 0
// after rrl_down's (352) and rrl_post's (360, 368) values in the 512-byte frame slot
layout(buffer_reference, scalar, buffer_reference_align = 8) OSR_RO buffer RrlTexX {
    vec2 inv_max_render;   // 376: 1 / maximum render size (UV of the render-size history textures)
    vec2 inv_internal;     // 384: 1 / internal size (5-tap hardware Catmull-Rom)
};
#define RTX RrlTexX(rrl_push.frame + 376ul)
#endif
#ifndef RRL_FEAT_HOIST
#define RRL_FEAT_HOIST 1
#endif
#if RRL_FEAT_HOIST
layout(buffer_reference, scalar, buffer_reference_align = 8) OSR_RO buffer RrlFeatX {
    vec2 s192;    // 392: internal / render
    vec2 s184;    // 400: render / internal
    vec2 inv_r;   // 408: 1 / render
    vec2 dn;      // 416: 0.5 / down
    vec2 inv_i;   // 424: 1 / internal
    vec2 hs;      // 432: (internal / output) * mv_scale
};
#define RFX RrlFeatX(rrl_push.frame + 392ul)
#endif
#endif
