// SPDX-License-Identifier: GPL-3.0-or-later
// Presets L and M (RRLite, "rrlite" / "rrlite_folded" in the DLL): auto-exposure, enc0 front (features, MV
// dilation), the 4x4-window U-Net (enc0 block for L / folded merge for M, enc1, enc2, 6 tube blocks, dec2, dec1,
// dec0 up + block for L / up for M), the head (+ GRU for M), the post (splat 4x4 L / 3x3 M + history blend) and the
// 3:2 downsample. Kernels: gpu/shaders/rrl_*.comp, parameter block gpu/shaders/include/rrl_frame.glsl. Temporal
// state (InternalHistory, DownsampledHistory, HiddenHistory, PrevMvec, exposure) lives here, ping-pong where a
// kernel reads last frame's while writing this frame's. docs/FASE8-KLM-RUNTIME.md.
#include "context.hpp"
#include "weights_rrl.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <map>
#include <stdexcept>

namespace osr {
namespace {

uint32_t al32(uint32_t v) { return (v + 31) / 32 * 32; }
float h2f(uint16_t h) {   // exact
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 31 ? (m ? NAN : INFINITY) : e ? std::ldexp(float(m | 1024), e - 25) : std::ldexp(float(m), -24);
    return (h & 0x8000) ? -v : v;
}

// f16 bits -> E4M3 code (cvt.rn.satfinite: round to nearest even, saturate to +-448), as h_to_e4m3 in
// gpu/shaders/include/rrl_common.glsl; exact for the weight matrices (already E4M3 values)
uint8_t e4m3_code(uint16_t hb) {
    const uint32_t a = hb & 0x7FFF, s = (hb >> 8) & 0x80;
    if (a > 0x7C00) return 0x7F;
    uint32_t r;
    if (a < 0x2400) {   // step 2^-9: |x| 512 rounded to nearest even (|x| < 2^-6, so < 8)
        const double v = std::ldexp(double(a & 1023) + (a >> 10 ? 1024 : 0), int(a >> 10 ? (a >> 10) : 1) - 25) * 512.0;
        r = uint32_t(std::nearbyint(v));
        return uint8_t(s | r);
    }
    r = std::min((a + 0x3F + ((a >> 7) & 1)) & 0xFF80, 0x5F00u);
    return uint8_t(s | ((r >> 7) - 64));
}

struct ModelRrl : Model {
    uint32_t P;               // 1 = L, 2 = M
    RrlBlob blob;
    uint32_t Wi = 0, Hi = 0, Wd = 0, Hd = 0;
    uint32_t last_rw = 0, last_rh = 0;
    bool fp8 = false;         // E4M3 WMMA block variants (rrl_blk*f8) with the E4M3 copy of the blob ("wb8")
    void check_flags(uint32_t) const override {}   // LDR (_ldr variants) and MV at output size (mv_hi) both supported
    // *_v variants: rrl_expo / rrl_feat / rrl_post / rrl_down read colour / depth / motion through views
    // (OsrContext::direct_in), rrl_down stores an rgba16f (or OPACK) output into the game's texture (direct_out), each on its own
    bool views(uint32_t) const override { return true; }
    bool views_out_alone() const override { return true; }
    bool needs_exposure(const OsrContext&, const OsrFrame&) const override { return false; }   // L and M always make their own (rrl_expo)
    bool tlay = false;        // their transposed-tile versions (rrl_blk*f8t, RRL_TLAY): only after tlay_probe passes
    // their FAST versions (registers only, no exact P V recount): "x" (the RTX roundings kept: frame 0 still ~66 dB against the
    // RTX) for the tube and the decoders, whose small differences are not amplified much by the rest of the network; "xf" (f32
    // sums, native rsqrt / rcp; OSR_RRL_FAST=1) for every block; OSR_RRL_EXACT=1: the exact ones everywhere
    std::string fx;
    bool nocl = false;        // "xf" block kernels without the +-448 clamp (NOCL); else their "xfc" twins
    // Worst cases of the activations those kernels convert unclamped, from the blob (rrl_block.comp NOCL): |x_i r| <= sqrt(C)
    // after the RMSNorm, so a row of W gives at most sqrt(C) ||W diag(g)||_2 (+ |b1|); x 1.0625 for the E4M3 rounding of a
    // and a 5 % margin. Stages of the NOCL kernels: all but tube0 (its merge kernel, rrl_blk128_0mf8txf, keeps the clamp)
    bool bounded() const { return bounded_st({"enc1", "enc2", "tube1", "tube2", "tube3", "tube4", "tube5", "dec2", "dec1"}); }
    bool hm = false;          // M fast profile: the dec0 up and the head in the dec1 epilogue (rrl_blk64_2f8txf[c]h, "hu"; OSR_RRL_NO_HM=1: off)
    bool nocl32 = false;      // the L's C = 32 fast blocks (rrl_blk32_*_f8txf) without the clamp: the same bounds on enc0 / dec0
    // RDNA3 kernel set (no E4M3 type): the fast profile on the "h8" twins of the f8t xf kernels (E4M3 values held as f16,
    // weights from wb, the biases from wb32 / bu32); the standard profile and OSR_RRL_EXACT=1 run the exact kernels
    bool h8 = false;
    static std::string h8n(std::string n) { return n.replace(n.find("f8t"), 3, "h8t"); }
    bool bounded_st(std::initializer_list<const char*> st) const {
        auto h = [&](uint32_t byte) { return double(h2f(uint16_t(blob.bytes[byte] | (blob.bytes[byte + 1] << 8)))); };
        auto al = [](uint32_t n) { return (n + 63u) & ~63u; };
        for (const char* s : st) {
            const uint32_t C = s[0] == 't' ? 128 : s[3] == '2' ? 96 : s[3] == '0' ? 32 : 64, X = C <= 64 ? 64 : 128, HID = 4 * C;
            const uint32_t b = blob.at(std::string(s) + ".g1");
            const uint32_t wqv = al(C), wo = wqv + al(2 * X * C), bo = wo + al(C * X), pb = bo + al(C), g2 = pb + al(X / 32 * 256),
                           w1 = g2 + al(C), b1 = w1 + al(HID * C);
            double worst = 0;
            auto rows = [&](uint32_t w, uint32_t g, uint32_t bias, uint32_t n) {
                for (uint32_t r = 0; r < n; ++r) {
                    double s2 = 0;
                    for (uint32_t i = 0; i < C; ++i) {
                        const double v = h(b + 2 * (w + r * C + i)) * h(b + 2 * (g + i));
                        s2 += v * v;
                    }
                    worst = std::max(worst, std::sqrt(double(C) * s2) + (bias ? std::abs(h(b + 2 * (bias + r))) : 0.0));
                }
            };
            rows(wqv, 0, 0, 2 * X);   // Q and V (O stays within max |V|)
            rows(w1, g2, b1, HID);
            for (uint32_t i = 0; i < C; ++i) worst = std::max({worst, std::sqrt(double(C)) * std::abs(h(b + 2 * i)), std::sqrt(double(C)) * std::abs(h(b + 2 * (g2 + i)))});
            if (worst * 1.0625 * 1.05 >= 448.0) return false;
        }
        return true;
    }
    std::string ldr;          // "_ldr": LDR colour (no OSR_CREATE_HDR), rrl_feat / rrl_post / rrl_down without exposure and log
    std::map<std::string, int> bu_off;   // byte offsets of the f32 up biases in "bu32"
    std::string featx;        // "x": rrl_feat / rrl_post / rrl_down of the fast profile (fx "xf")
    bool feat8 = false;       // rrl_feat_f8*: the features as E4M3 codes for the first block (rrl_blk64_0mf8txf*e8)
    std::string blf;          // "_b0": rrl_feat / rrl_post with the earlier bilinear guess (OSR_RRL_FILTER=0, cheaper), else the measured
                              // RTX filter; before "_v" (a views kernel is told by its name ending)
    float pjx = 0, pjy = 0;
    // OSR_OPTION_HISTORY_TEX (from TheAutomatic's OpenSR fork, c64c436): InternalHistory (ih0 / ih1), DownsampledHistory
    // (dsh) and the dilated / nearest MV (mvd0 / mvd1, mvn) as textures, views 3..7 / UAVs 1..4 of the *_tv / *_tbv kernels
    bool tex = false;
    bool ohr_tex = false;
    uint32_t ohr_st = 0;   // D3D12_RESOURCE_STATE_COMMON
    std::map<std::string, uint32_t> tst;   // their states
    bool h12 = false;   // with them: the head writes Aniso, Mvec and Ajab as one 12-byte record in "aniso" (HEAD12; OSR_RRL_NO_HEAD12=1: off)
    std::string vs(OsrContext& c) const { return tex ? (c.direct_in ? "_tv" : "_tbv") : c.direct_in ? "_v" : ""; }
    void tex_move(OsrContext& c, bool post) {   // rrl_feat writes mvd / mvn and reads dsh; rrl_post the other way, and ih
        const uint32_t R = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, U = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        const int cur = int(c.frames & 1);
        const char* mc = cur ? "mvd1" : "mvd0";
        for (auto [n, s] : {std::pair{mc, post ? R : U}, {cur ? "mvd0" : "mvd1", R}, {"mvn", post ? R : U}, {"dsh", post ? U : R},
                            {cur ? "ih1" : "ih0", U}, {cur ? "ih0" : "ih1", R}})
            c.gpu->move(c.B(n), tst[n], s);
    }
    std::string skip_env, only_env, fastonly_env, c32_sfx, hm_sfx;
    bool no_k80 = false, dev_t1 = false, dev_ks = false, drs_reset = false, wave32 = false, wave64_all = false, no_c32x = false, k_stats = false;
    int strips_env = 0;

    enum StageId { S_ENC0, S_ENC1, S_ENC2, S_TUBE0, S_TUBE1, S_TUBE2, S_TUBE3, S_TUBE4, S_TUBE5, S_DEC2, S_DEC1, S_DEC0, S_COUNT };
    enum FcId { FC_ENC0, FC_ENC1, FC_ENC2, FC_DEC2, FC_DEC1, FC_DEC0, FC_COUNT };
    struct CachedBlock {
        const Kernel* k = nullptr;
        uint64_t addr_src = 0, addr_skip = 0, addr_dst = 0, addr_wb = 0, addr_aux = 0, addr_bf = 0, addr_wb32 = 0, addr_wbp = 0;
        ID3D12Resource *r_src = nullptr, *r_skip = nullptr, *r_dst = nullptr;
        int o_st = 0, o_emb = 0, fstride = 0;
        uint32_t wpg = 1, nw = 1;
        int extra = 0;
        bool ks2 = false, is_enc = false;
    } bs_[S_COUNT];
    struct CachedFc {
        const Kernel* k = nullptr;
        uint64_t addr_src = 0, addr_dst = 0, addr_bias = 0, addr_w = 0;
        ID3D12Resource *r_src = nullptr, *r_dst = nullptr;
        int o_w = 0, o_b = 0;
        bool b32 = false;
    } fs_[FC_COUNT];
    const Kernel* k_expo_[2]{};
    const Kernel* k_feat_[2]{};
    const Kernel* k_post_[2]{};
    const Kernel* k_down_[6]{};   // 0: "", 1: "_v", 2: "_i_v", 3: "_io_v", 4: "_op_v", 5: "_iop_v"
    const Kernel* k_head_ = nullptr;
    bool head_hx_ = false;
    uint64_t head_d1_ = 0, head_bias_buf_ = 0, head_wb8_ = 0;
    int head_wu_ = 0, head_bu_ = 0;

    uint64_t a_color_ = 0, a_depth_ = 0, a_mv_ = 0, a_noise_ = 0, a_expo2_ = 0, a_lum_ = 0;
    uint64_t a_mvd_[2]{}, a_mve_ = 0, a_mvn_ = 0, a_dsh_ = 0, a_hid_[2]{}, a_feat_ = 0, a_hidp_ = 0, a_u0_ = 0;
    uint64_t a_aniso_ = 0, a_ajab_ = 0, a_mvec_ = 0, a_ih_[2]{}, a_ohr_ = 0, a_out_ = 0;
    ID3D12Resource *r_color_ = nullptr, *r_depth_ = nullptr, *r_mv_ = nullptr, *r_expo2_ = nullptr, *r_lum_ = nullptr;
    ID3D12Resource *r_mvd_[2]{}, *r_mve_ = nullptr, *r_mvn_ = nullptr, *r_dsh_ = nullptr, *r_hid_[2]{}, *r_feat_ = nullptr, *r_hidp_ = nullptr;
    ID3D12Resource *r_u0_ = nullptr, *r_d1_ = nullptr, *r_aniso_ = nullptr, *r_ajab_ = nullptr, *r_mvec_ = nullptr, *r_ih_[2]{}, *r_ohr_ = nullptr, *r_out_ = nullptr;
    static ID3D12Resource* res_of(OsrContext& c, const char* n) {
        if (!n) return nullptr;
        auto it = c.b.find(n);
        if (it == c.b.end()) return nullptr;
        if (it->second.res) return static_cast<ID3D12Resource*>(it->second.res);
        if (!it->second.addr) return nullptr;   // unallocated placeholder (lazy staging), not an aliased sub-buffer
        auto fr = c.b.find("frame");
        return fr != c.b.end() ? static_cast<ID3D12Resource*>(fr->second.res) : nullptr;
    }

    explicit ModelRrl(uint32_t p) : P(p) {}
    uint32_t preset() const override { return P == 1 ? OSR_PRESET_L : OSR_PRESET_M; }

    void create(OsrContext& c, const std::wstring& dlss) override {
        if (const char* e = getenv("OSR_RRL_SKIP")) skip_env = e;
        if (const char* e = getenv("OSR_RRL_ONLY")) only_env = e;
        if (const char* e = getenv("OSR_RRL_FASTONLY")) fastonly_env = e;
        if (const char* e = getenv("OSR_RRL_C32_SFX")) c32_sfx = e;
        if (const char* e = getenv("OSR_RRL_HM_SFX")) hm_sfx = e;
        no_k80 = getenv("OSR_RRL_NO_K80") != nullptr;
        dev_t1 = getenv("OSR_RRL_T1") != nullptr;
        dev_ks = getenv("OSR_RRL_KS") != nullptr;
        drs_reset = getenv("OSR_RRL_DRS_RESET") != nullptr;
        wave32 = getenv("OSR_RRL_WAVE32") != nullptr;
        wave64_all = getenv("OSR_RRL_WAVE64_ALL") != nullptr;
        no_c32x = getenv("OSR_RRL_NO_C32X") != nullptr;
        k_stats = getenv("OSR_K_STATS") != nullptr;
        if (const char* e = getenv("OSR_RRL_STRIPS")) strips_env = atoi(e);

        std::string wl;
        load_rrl_blob(dlss, P, blob, wl, c.cache_root);
        c.log("%s", wl.c_str());
        c.weights_by_content = blob.by_content;
        if (const char* dd = getenv("OSR_DEBUG_DUMP")) {   // development only: blob for tools/rrl_rt.py
            FILE* f = _wfopen((std::filesystem::path(dd) / (P == 1 ? L"blob_L.bin" : L"blob_M.bin")).c_str(), L"wb");
            if (f) fwrite(blob.bytes.data(), 1, blob.bytes.size(), f), fclose(f);
        }
        const uint32_t Wn = al32(c.mw), Hn = al32(c.mh);
        c.nw = Wn, c.nh = Hn;
        Wi = (3 * c.ow + 1) / 2, Hi = (3 * c.oh + 1) / 2, Wd = (Wi + 1) / 2, Hd = (Hi + 1) / 2;
        const uint64_t R = uint64_t(c.mw) * c.mh, N = uint64_t(Wn) * Hn, I = uint64_t(Wi) * Hi;
        c.mk("wb", blob.bytes.size());
        c.gpu->upload(c.B("wb"), blob.bytes.data(), blob.bytes.size());
        // the Vulkan device exists only when an ELF was missing from the cache: with a warm cache the E4M3 support
        // follows from an FP8 kernel ELF being there (the cache is per adapter and driver), else the device is made
        // (Vulkan host: what the game's device was made with)
        const bool aco_all = c.gpu->pure_aco_all() && !std::filesystem::exists(c.spv / "lds.txt");
        fp8 = !c.rdna3 && !c.rdna2 && !getenv("OSR_NO_FP8") &&
              (c.gpu->host() ? c.gpu->vk_family() == 4
               : aco_all     ? true
               : c.vkc       ? c.vkc->fp8
                             : c.gpu->elf_cached(osr::u8::text(c.spv / "rrl_tlay_probe.spv"), 32) ||
                                   c.gpu->elf_cached(osr::u8::text(c.spv / "rrl_blk64_0f8.spv"), 32) || c.gpu->compiler().fp8);
        if (fp8) {   // byte i = E4M3 code of blob half i (the block kernels read the matrices from here)
            std::vector<uint8_t> w8((blob.bytes.size() / 2 + 255) & ~size_t(255), 0);
            for (size_t i = 0; i < blob.bytes.size() / 2; ++i) w8[i] = e4m3_code(uint16_t(blob.bytes[2 * i] | (blob.bytes[2 * i + 1] << 8)));
            c.mk("wb8", w8.size());
            c.gpu->upload(c.B("wb8"), w8.data(), w8.size());
            up_wb32(c);
            {   // wb8 with each aligned 32-byte chunk as k 0-7, 16-23, 8-15, 24-31 (rrl_block.comp ld2a: two tiles per 16-byte load)
                std::vector<uint8_t> wp(w8.size());
                for (size_t c0 = 0; c0 + 32 <= w8.size(); c0 += 32)
                    for (size_t i = 0; i < 32; ++i) wp[c0 + i] = w8[c0 + ((i >> 3) == 1 ? i + 8 : (i >> 3) == 2 ? i - 8 : i)];
                if (P == 1) {   // non-c32x fallback reads wb8p; c32x and C >= 64 blocks read wb8t below
                    c.mk("wb8p", wp.size());
                    c.gpu->upload(c.B("wb8p"), wp.data(), wp.size());
                }
                {   // wb8t: the matrices of the blocks and fast ups tile-major (rrl_block.comp / rrl_block_c32x.comp ldt): each 16-row x 32-k
                    // tile pair is 512 contiguous bytes (lane l at 16 l), so a 16-byte-per-lane load touches 4 whole cache lines
                    std::vector<uint8_t> wt = wp;
                    auto tile_at = [&](size_t m, uint32_t rows, uint32_t K) {
                        for (uint32_t r = 0; r < rows; ++r)
                            for (uint32_t k = 0; k < K; ++k)
                                wt[m + (size_t(r / 16) * (K / 32) + k / 32) * 512 + ((r % 16) + 16 * ((k % 32) / 16)) * 16 + k % 16] = wp[m + size_t(r) * K + k];
                    };
                    auto tile = [&](const std::string& name, uint32_t rows, uint32_t K) { tile_at(blob.at(name) / 2, rows, K); };
                    if (P == 1) {
                        for (const char* s : {"enc0", "dec0"}) {
                            const std::string n = s;
                            tile(n + ".wqv", 128, 32), tile(n + ".wo", 32, 64), tile(n + ".w1", 128, 32), tile(n + ".w2", 32, 128);
                        }
                        tile_at(blob.at("enc0.we1") / 2, 32, 32);
                        tile_at(blob.at("enc0.we1") / 2 + 1088, 32, 32);
                    }
                    for (const char* s : {"enc1", "enc2", "tube0", "tube1", "tube2", "tube3", "tube4", "tube5", "dec2", "dec1"}) {
                        const uint32_t C = s[0] == 't' ? 128 : s[3] == '2' ? 96 : 64, X = C <= 64 ? 64 : 128, HID = 4 * C;
                        const std::string n = s;
                        tile(n + ".wqv", 2 * X, C), tile(n + ".wo", C, X), tile(n + ".w1", HID, C), tile(n + ".w2", C, HID);
                    }
                    tile("enc0.wm", 64, 128), tile("enc1.wm", 96, 256), tile("enc2.wm", 128, 384);   // the merges in the next block's staging
                    if (P == 2) tile("enc0.wm80", 64, 96);   // the M enc1 merge as 5 k tiles
                    tile("dec2.wu", 4 * 96, 128), tile("dec1.wu", 4 * 64, 96);
                    if (blob.off.count("dec0.wu")) tile("dec0.wu", 4 * 32, 64);
                    c.mk("wb8t", wt.size());
                    c.gpu->upload(c.B("wb8t"), wt.data(), wt.size());
                }
            }
            if (P == 1) {   // the L's C = 32 biases in f32 (rrl_blk32_*_f8t): 1024 floats per stage, enc0 then dec0
                std::vector<float> bf(2048, 0.0f);
                auto put = [&](size_t at, uint32_t byte_off, uint32_t n) {
                    for (uint32_t i = 0; i < n; ++i) bf[at + i] = h2f(uint16_t(blob.bytes[byte_off + 2 * i] | (blob.bytes[byte_off + 2 * i + 1] << 8)));
                };
                for (size_t s = 0; s < 2; ++s) {
                    const std::string st = s ? "dec0" : "enc0";
                    put(1024 * s, blob.at(st + ".pb"), 512), put(1024 * s + 512, blob.at(st + ".b1"), 128);
                }
                put(640, blob.at("enc0.we1") + 2 * 1024, 32), put(672, blob.at("enc0.we1") + 2 * (1024 + 64 + 1024), 32);
                c.mk("bf32", 4 * bf.size());
                c.gpu->upload(c.B("bf32"), bf.data(), 4 * bf.size());
            }
            up_bu32(c);
            const bool off = getenv("OSR_RRL_NO_TLAY") != nullptr;
            tlay = !off && tlay_probe(c);
            char fv[8] = {};   // OSR_RRL_FAST from the process environment as it is now (the host sets it before each Create)
            const bool fast = (c.options & OSR_OPTION_GIVEN) ? (c.options & OSR_OPTION_FAST) != 0
                                                             : GetEnvironmentVariableA("OSR_RRL_FAST", fv, sizeof fv) && fv[0] && fv[0] != '0';
            fx = !tlay || getenv("OSR_RRL_EXACT") ? "" : fast ? "xf" : "x";
            nocl = fx == "xf" && bounded() && !getenv("OSR_RRL_CLAMP");
            nocl32 = P == 1 && fx == "xf" && bounded_st({"enc0", "dec0"}) && !getenv("OSR_RRL_CLAMP");
            if (P == 1 && fx == "xf") {   // rrl_block_c32x.comp: the 32-byte chunks start at the weight rows
                for (const char* k : {"enc0.g1", "dec0.g1", "enc0.we1", "dec0.wu"})
                    if (blob.at(k) / 2 % 32) throw std::runtime_error(std::string("RRLite: ") + k + " not 32-element aligned");
                c.log("RRLite L C=32 fast blocks: %s", nocl32 ? "E4M3 conversions without the clamp" : "clamped E4M3 conversions");
            }
            hm = P == 2 && fx == "xf" && fxs("rrl_head1u") == "xf" && fxs("rrl_blk64_2f8t").rfind("xf", 0) == 0 && !getenv("OSR_RRL_NO_HM");
            if (hm) {   // "hu" (rrl_head_m.glsl HEADM): the dec0 up rows the head reads, 5 tiles of 16; row 16 T + 8 h + r = slot
                        // s = 8 T + r of lane half h = channel s % 17 of sub-pixel 2 h + s / 17 (zero past 34). A with K = the
                        // accumulator channel order, then with K = the arena's stored order (byte b of a d1 pixel), both in the
                        // wb8p chunk order; then the f32 biases
                std::vector<uint8_t> hu(10240 + 4 * 80, 0);
                const uint32_t wu = blob.at("dec0.wu") / 2, bu = blob.at("dec0.bu");
                std::vector<float> hb(80, 0.0f);
                for (uint32_t T = 0; T < 5; ++T)
                    for (uint32_t h = 0; h < 2; ++h)
                        for (uint32_t r = 0; r < 8; ++r) {
                            const uint32_t sl = 8 * T + r, row = 16 * T + 8 * h + r;
                            if (sl >= 34) continue;
                            const uint32_t o = 32 * (2 * h + sl / 17) + sl % 17;
                            hb[row] = h2f(uint16_t(blob.bytes[bu + 2 * o] | (blob.bytes[bu + 2 * o + 1] << 8)));
                            for (uint32_t b = 0; b < 64; ++b) {
                                const uint32_t pl = b / 32, q = b % 32 / 4, e = b % 4;
                                const uint32_t ch = 32 * pl + 16 * (e >> 1) + 8 * (q >> 2) + 2 * (q & 3) + (e & 1);   // logical channel of byte b
                                auto at = [](uint32_t k) { const uint32_t i = k % 32; return k - i + ((i >> 3) == 1 ? i + 8 : (i >> 3) == 2 ? i - 8 : i); };
                                // ld2a order: position k of a 32-chunk holds element at(k); invert by scanning
                                for (uint32_t k = 0; k < 64; ++k) {
                                    if (at(k) == ch) hu[row * 64 + k] = w8[wu + o * 64 + b];
                                    if (at(k) == b) hu[5120 + row * 64 + k] = w8[wu + o * 64 + b];
                                }
                            }
                        }
                memcpy(hu.data() + 10240, hb.data(), 4 * 80);
                c.mk("hu", hu.size());
                c.gpu->upload(c.B("hu"), hu.data(), hu.size());
            }
            if (fx == "xf") c.log("RRLite fast blocks: %s", nocl ? "E4M3 conversions without the clamp (blob bounds < 448)" : "clamped E4M3 conversions");
            if (tlay) c.log("RRLite blocks: %s", fx == "xf" ? "fast profile" : fx == "x" ? "standard" : "exact");
            c.log("RRLite FP8 blocks: %s", tlay ? "transposed tiles (rrl_blk*f8t, element order checked)"
                                          : off ? "row tiles (OSR_RRL_NO_TLAY)" : "row tiles (cooperative matrix element order not the expected one)");
        }
        char fv[8] = {};
        const bool fast3 = (c.options & OSR_OPTION_GIVEN) ? (c.options & OSR_OPTION_FAST) != 0
                                                          : GetEnvironmentVariableA("OSR_RRL_FAST", fv, sizeof fv) && fv[0] && fv[0] != '0';
        h8 = (c.rdna3 && fast3 && !getenv("OSR_RRL_EXACT")) || c.rdna2;   // RX 6000: the fast profile only (no exact kernels in its set)
        if (c.rdna2 && (!fast3 || getenv("OSR_RRL_EXACT"))) c.log("RX 6000: L / M run the fast profile only");
        if (h8) {
            if (c.rdna2)   // RX 6000: the f16 weight loads are merged into dword loads (gfx103x reads those from the dword below
                           // when not 4-byte aligned): every matrix the kernels read starts on 16 bytes
                for (const char* k : {"enc0.g1", "dec0.g1", "enc0.we1", "dec0.wu", "dec1.wu", "dec2.wu"})
                    if (blob.off.count(k) && blob.at(k) % 16) throw std::runtime_error(std::string("RRLite: ") + k + " not 16-byte aligned");
            up_wb32(c);
            up_bu32(c);
            {   // wb16t: the f16 blob with the matrices of the C >= 64 blocks tile-major (rrl_block.comp RRL_H8 lta / ltb): each
                // 16 x 16 tile is 512 contiguous bytes, row-major, so a fragment load reads 4 whole cache lines, not 32 bytes of 16 rows
                std::vector<uint8_t> wt = blob.bytes;
                auto tile = [&](const std::string& name, uint32_t rows, uint32_t K) {
                    const size_t m = blob.at(name);
                    if (m % 16) throw std::runtime_error("RRLite: " + name + " not 16-byte aligned");
                    for (uint32_t r = 0; r < rows; ++r)
                        for (uint32_t k = 0; k < K; ++k) {
                            const size_t d = m + 2 * ((size_t(r / 16) * (K / 16) + k / 16) * 256 + (r % 16) * 16 + k % 16), s = m + 2 * (size_t(r) * K + k);
                            wt[d] = blob.bytes[s], wt[d + 1] = blob.bytes[s + 1];
                        }
                };
                for (const char* s : {"enc1", "enc2", "tube0", "tube1", "tube2", "tube3", "tube4", "tube5", "dec2", "dec1"}) {
                    const uint32_t C = s[0] == 't' ? 128 : s[3] == '2' ? 96 : 64, X = C <= 64 ? 64 : 128, HID = 4 * C;
                    const std::string n = s;
                    tile(n + ".wqv", 2 * X, C), tile(n + ".wo", C, X), tile(n + ".w1", HID, C), tile(n + ".w2", C, HID);
                }
                tile("enc0.wm", 64, 128), tile("enc1.wm", 96, 256), tile("enc2.wm", 128, 384);
                if (P == 2) tile("enc0.wm80", 64, 96);   // the M enc1 merge as 5 k tiles
                c.mk("wb16t", wt.size());
                c.gpu->upload(c.B("wb16t"), wt.data(), wt.size());
            }
            fx = "xf";
            nocl = bounded() && !getenv("OSR_RRL_CLAMP");
            nocl32 = P == 1 && bounded_st({"enc0", "dec0"}) && !getenv("OSR_RRL_CLAMP");
            hm = P == 2 && fxs("rrl_head1u") == "xf" && fxs("rrl_blk64_2f8t").rfind("xf", 0) == 0 && !getenv("OSR_RRL_NO_HM");
            if (hm) {   // "hu" of the h8 head: the rows of the E4M3 one above in f16, K = the logical channel; then the f32 biases
                std::vector<uint16_t> hu(5120 + 2 * 80, 0);
                const uint32_t wu = blob.at("dec0.wu"), bu = blob.at("dec0.bu");
                std::vector<float> hb(80, 0.0f);
                auto half = [&](uint32_t byte) { return uint16_t(blob.bytes[byte] | (blob.bytes[byte + 1] << 8)); };
                for (uint32_t T = 0; T < 5; ++T)
                    for (uint32_t h = 0; h < 2; ++h)
                        for (uint32_t r = 0; r < 8; ++r) {
                            const uint32_t sl = 8 * T + r, row = 16 * T + 8 * h + r;
                            if (sl >= 34) continue;
                            const uint32_t o = 32 * (2 * h + sl / 17) + sl % 17;
                            hb[row] = h2f(half(bu + 2 * o));
                            for (uint32_t b = 0; b < 64; ++b) {
                                const uint32_t pl = b / 32, q = b % 32 / 4, e = b % 4;
                                hu[row * 64 + 32 * pl + 16 * (e >> 1) + 8 * (q >> 2) + 2 * (q & 3) + (e & 1)] = half(wu + 2 * (o * 64 + b));
                            }
                        }
                memcpy(hu.data() + 5120, hb.data(), 4 * 80);
                c.mk("hu", 2 * hu.size());
                c.gpu->upload(c.B("hu"), hu.data(), 2 * hu.size());
            }
            c.log("RRLite RDNA3 fast blocks (E4M3 values as f16): %s", nocl ? "conversions without the clamp (blob bounds < 448)" : "clamped conversions");
        }
        c.mk("noise", 4096);
        c.gpu->upload(c.B("noise"), blob.noise.data(), 4096);
        // Resolve history filter (blf) and texture history (tex) before ohr_tex and arena aliasing:
        // rrl_post*_b0*_ot* are compiled with TEX_HIST=1, so ohr_tex is only valid when tex || blf.empty().
        {   // read from the process environment as it is now (the host may set it before each Create)
            char v[8] = {};
            const bool earlier = (c.options & OSR_OPTION_GIVEN) ? (c.options & OSR_OPTION_FILTER_FAST) != 0
                                                                : GetEnvironmentVariableA("OSR_RRL_FILTER", v, sizeof v) && v[0] == '0';
            blf = earlier ? "_b0" : "";
            // history textures: on by default where they run (RX 9000, fast filter, views); OSR_RRL_TEX=0 turns
            // them off whatever the host gave (diagnosis)
            const bool env0 = GetEnvironmentVariableA("OSR_RRL_TEX", v, sizeof v) && v[0] == '0';
            const bool t = !env0 && ((c.options & OSR_OPTION_GIVEN) ? (c.options & OSR_OPTION_HISTORY_TEX) != 0 : true);
            tex = t && !blf.empty() && c.sets_ok && !c.rdna3 && !c.rdna2 && (!c.gpu->vk() || c.gpu->host());
            const char* why = blf.empty() ? "the RTX history filter" : !c.sets_ok ? "no views" : c.rdna3 ? "RX 7000" : c.rdna2 ? "RX 6000" : c.gpu->vk() && !c.gpu->host() ? "Vulkan" : "";
            c.log("history filter: %s%s%s%s", blf.empty() ? "RTX (measured)" : "fast (earlier guess)",
                  tex ? ", history in textures (hardware sampler)" : t ? ", history in buffers (textures need the fast filter, views and an RX 9000: " : env0 ? ", history in buffers (OSR_RRL_TEX=0)" : ", history in buffers (turned off by the host)",
                  !tex && t ? why : "", !tex && t ? ")" : "");
        }
        // activations (E4M3 frame tensors); the ones with a short life share "frame" below, once h12 and feat8 are known
        ohr_tex = c.views_ok && !c.rdna3 && !c.rdna2 && !c.gpu->vk() && (tex || blf.empty()) && !env_flag_on("OSR_RRL_NO_OHR_TEX");
        if (P == 1) c.mk("e0", N * 32);
        if (!tlay && !h8) c.mk("p0", N / 4 * 64), c.mk("p1", N / 16 * 96), c.mk("p2", N / 64 * 128);   // tlay: merges in the blocks (MFUSE)
        c.mk("e1", N / 4 * 64), c.mk("e2", N / 16 * 96);
        if (P == 2 && !fp8) c.mk("u0", N * 32);   // L: the dec0 up runs inside the dec0 block (rrl_blk32_2h UPFUSE), M FP8 in the head (rrl_head1u)
        // frame state
        c.mk("expo2", 256), c.mk("lum", 4 * (gdiv(960 * 540, 512) + 16));
        h12 = tex && fx == "xf" && (c.flags & OSR_CREATE_HDR) && (P == 2 ? hm && nocl : nocl32) && !getenv("OSR_RRL_NO_HEAD12") && !getenv("OSR_RRL_HM_SFX");
        if (h12) c.log("head surfaces as 12-byte records");
        for (const char* n : {"mve", "hid0", "hid1"}) c.mk(n, R * 4);
        for (const char* n : {"ajab", "mvec"}) c.mk(n, h12 ? 256 : R * 4);   // h12: unused
        if (P == 2) c.mk("hidp", R * 8);   // the head of L does not read it: rrl_feat gets address 0 and leaves it out
        if (ohr_tex) {
            c.b["ohr"] = c.gpu->create_tex(Wi, Hi, DXGI_FORMAT_R32_UINT);
            c.log("ohr: 2D R32_UINT Texture2D");
        }
        if (tex) {   // no address: the kernels reach them through views (frame block 0)
            c.b["ih0"] = c.gpu->create_tex(Wi, Hi, DXGI_FORMAT_R16G16B16A16_FLOAT), c.b["ih1"] = c.gpu->create_tex(Wi, Hi, DXGI_FORMAT_R16G16B16A16_FLOAT);
            c.b["dsh"] = c.gpu->create_tex(Wd, Hd, DXGI_FORMAT_R10G10B10A2_UNORM);
            for (const char* n : {"mvd0", "mvd1", "mvn"}) c.b[n] = c.gpu->create_tex(c.mw, c.mh, DXGI_FORMAT_R16G16_FLOAT);
        } else {
            for (const char* n : {"mvd0", "mvd1", "mvn"}) c.mk(n, R * 4);
            c.mk("dsh", uint64_t(Wd) * Hd * 4), c.mk("ih0", I * 8), c.mk("ih1", I * 8);
        }
        ldr = (c.flags & OSR_CREATE_HDR) ? "" : "_ldr";
        const char* ks[] = {"rrl_blk64_0", "rrl_blk96_0", "rrl_blk128_0", "rrl_blk96_2", "rrl_blk64_2", "rrl_fc1_64_96", "rrl_fc1_96_128",
                            "rrl_fc3_128_96", "rrl_fc3_96_64", "rrl_fc3_64_32"};
        l8 = fp8 && !getenv("OSR_RRL_NOFP8") ? "_f8" : "";
        if (P == 1) c.log("L C=32 kernels: %s E4M3 conversions", l8.empty() ? "integer" : "native");
        for (const char* n : ks) {
            // FC_DEC0 (rrl_fc3_64_32*) is only prepared/dispatched when P == 2 && !fp8 && !hm:
            // Preset L always fuses dec0 up into rrl_blk32_2h* (UPFUSE/UPH + HEADFUSE), M FP8 fuses it into rrl_head1u*,
            // and hm fuses dec0 up + head into the dec1 epilogue.
            if (!strcmp(n, "rrl_fc3_64_32") && (P == 1 || fp8 || hm)) continue;
            // transposed tiles: the merges run in the block after them, the last up in the dec0 block / the head, the M head in dec1 (hm)
            if (tlay && (strstr(n, "blk64_0") || strstr(n, "blk96_0") || strstr(n, "fc1_") || (hm && strstr(n, "blk64_2")))) continue;
            if (!h8 || (strcmp(n, "rrl_blk64_0") && strcmp(n, "rrl_blk96_0") && !(c.rdna2 && !strncmp(n, "rrl_fc1", 7)))) c.K(kname(n));   // h8: enc1 / enc2 only with the merge (MFUSE)
        }
        if (ldr.empty()) c.K("rrl_expo");
        featx = fx == "xf" ? "x" : "";
        // M with the FP8 transposed-tile fast blocks: rrl_feat writes the features as E4M3 codes (24 bytes per point) and the
        // first block (rrl_blk64_0mf8txf*e8) reads them: 40 % fewer bytes; the same codes the block made of the f16 features
        // (L: the enc0 C = 32 fast block, rrl_blk32_1_f8txf*e8)
        feat8 = fp8 && tlay && !h8 && fx == "xf" && ldr.empty() && !getenv("OSR_RRL_NO_FEAT8") &&
                (P == 2 ? fxs("rrl_blk64_0mf8t").rfind("xf", 0) == 0 : kname("rrl_blk32_1").find("txf") != std::string::npos);
        if (feat8) c.log("features as E4M3 codes (24 bytes per point)");
        {   // Tensors that live only inside a frame, in one buffer: each starts on memory whose last reader has run (the chain is a strict
            // sequence). The features go first; then tA, u2, u1 take turns on the first half and tB, d2, d1 on the second. L: Aniso over
            // u1, OutputHistRes behind it. M: dec1 writes Aniso while it reads u1, so it comes after both, OutputHistRes over u1.
            // OSR_RRL_NO_ALIAS=1 (or OSR_K_STATS=1): a buffer each. When ohr_tex is enabled, "ohr" is a 2D Texture2D and excluded here.
            const bool apart = env_flag_on("OSR_RRL_NO_ALIAS") || k_stats;
            const uint64_t H = N / 4 * 64, an = (R * (h12 ? 12 : 8) + 255) & ~255ull;
            const uint64_t oh = ohr_tex ? 0ull : ((I * 4 + 255) & ~255ull), ap = hm ? std::max(H, oh) : 0;
            struct T { const char* n; uint64_t at, size; };
            std::vector<T> ts = {{"feat", 0, uint64_t(Wn + 2) * (Hn + 2) * (feat8 ? 24 : 40)},   // one pixel more on each far side (shifted windows)
                                 {"tA", 0, N / 64 * 128}, {"tB", H, N / 64 * 128}, {"u2", 0, N / 16 * 96}, {"d2", H, N / 16 * 96}, {"u1", 0, H},
                                 {"aniso", ap, an}};
            if (!ohr_tex) ts.push_back({"ohr", hm ? 0 : an, oh});
            if (!hm) ts.push_back({"d1", H, H});   // M with the head in dec1 (hm): no d1 tensor
            uint64_t all = 0, sum = 0;
            for (const T& t : ts) all = std::max(all, t.at + t.size), sum += t.size;
            const uint64_t base = apart ? 0 : c.mk("frame", all).addr;
            for (const T& t : ts) {
                if (apart) c.mk(t.n, t.size);
                else c.b[t.n] = Buffer{nullptr, base + t.at, t.size};
            }
            if (!apart) c.log("frame tensors: %llu MB shared for %llu MB", (unsigned long long)(all >> 20), (unsigned long long)(sum >> 20));
        }
        k64(c, "rrl_down" + ldr + featx + (ohr_tex ? "_ot_tv" : ""));
        const std::string fe = "rrl_feat" + ldr + (feat8 ? "_f8" : "") + blf + featx;   // as evaluate() names it
        k64(c, fe + (tex ? "_tbv" : ""));
        k64(c, (P == 1 ? "rrl_post4" : "rrl_post3") + ldr + blf + featx + (h12 ? "p" : "") + (ohr_tex ? "_ot_tbv" : (tex ? "_tbv" : "")));
        if (c.views_ok) {
            k64(c, fe + (tex ? "_tv" : "_v"));
            k64(c, (P == 1 ? "rrl_post4" : "rrl_post3") + ldr + blf + featx + (h12 ? "p" : "") + (ohr_tex ? "_ot_tv" : (tex ? "_tv" : "_v")));
            static constexpr const char* const kDownOt[3] = {"_ot_v_tv", "_ot_i_tv", "_ot_io_tv"};
            static constexpr const char* const kDownBuf[3] = {"_v", "_i_v", "_io_v"};
            for (const char* s : (ohr_tex ? kDownOt : kDownBuf))
                k64(c, "rrl_down" + ldr + featx + s);
            if (c.packs()) {
                static constexpr const char* const kPackOt[2] = {"_ot_op_tv", "_ot_iop_tv"};
                static constexpr const char* const kPackBuf[2] = {"_op_v", "_iop_v"};
                for (const char* s : (ohr_tex ? kPackOt : kPackBuf))
                    k64(c, "rrl_down" + ldr + featx + s);
            }
            if (ldr.empty()) c.K("rrl_expo_v");
        }
        if (hm) c.K(hmk());
        if (P == 1)
            for (const char* n : {"rrl_blk32_1", "rrl_blk32_2h", "rrl_fc1_32_64"}) {
                if ((tlay || c.rdna2) && !strcmp(n, "rrl_fc1_32_64")) continue;   // unused with the merges in the blocks; not in the RX 6000 set
                c.K(kname(n) + (feat8 && !strcmp(n, "rrl_blk32_1") ? "e8" : h12 && !strcmp(n, "rrl_blk32_2h") ? "p" : ""));
            }
        else if (tlay) {
            if (!hm) c.K(fxs("rrl_head1u") == "xf" ? "rrl_head1ux" : "rrl_head1u");
        } else if (!(c.rdna2 && hm))   // the M head in the dec1 block: no fc2 / head kernels in the RX 6000 set
            for (const char* n : {"rrl_fc2_0_64", fp8 ? "rrl_head1u" : "rrl_head1"}) c.K(kname(n));
        if (tlay || h8)   // the merges in the staging of the next block (MFUSE)
            for (const char* n : {P == 1 ? "rrl_blk64_0m32f8t" : "rrl_blk64_0mf8t", "rrl_blk96_0mf8t", "rrl_blk128_0mf8t"})
                c.K((h8 ? h8n(n) : n) + fxs(n) + (feat8 && P == 2 && strstr(n, "blk64") ? "e8" : ""));

        // Cache kernel pointers, block/fc descriptors, and fixed buffer addresses once so evaluate() does zero getenv/map/string work
        a_color_ = c.B("color").addr, a_depth_ = c.B("depth").addr, a_mv_ = c.B("mv").addr;
        a_noise_ = c.B("noise").addr, a_expo2_ = c.B("expo2").addr, a_lum_ = c.B("lum").addr;
        a_mvd_[0] = c.B("mvd0").addr, a_mvd_[1] = c.B("mvd1").addr;
        a_mve_ = c.B("mve").addr, a_mvn_ = c.B("mvn").addr, a_dsh_ = c.B("dsh").addr;
        a_hid_[0] = c.B("hid0").addr, a_hid_[1] = c.B("hid1").addr;
        a_feat_ = c.B("feat").addr, a_hidp_ = P == 2 ? c.B("hidp").addr : 0;
        a_u0_ = (P == 1 || fp8) ? 0 : c.B("u0").addr;
        a_aniso_ = c.B("aniso").addr, a_ajab_ = c.B("ajab").addr, a_mvec_ = c.B("mvec").addr;
        a_ih_[0] = c.B("ih0").addr, a_ih_[1] = c.B("ih1").addr;
        a_ohr_ = c.B("ohr").addr, a_out_ = c.B("out").addr;
        r_color_ = res_of(c, "color"), r_depth_ = res_of(c, "depth"), r_mv_ = res_of(c, "mv");
        r_expo2_ = res_of(c, "expo2"), r_lum_ = res_of(c, "lum");
        r_mvd_[0] = res_of(c, "mvd0"), r_mvd_[1] = res_of(c, "mvd1");
        r_mve_ = res_of(c, "mve"), r_mvn_ = res_of(c, "mvn"), r_dsh_ = res_of(c, "dsh");
        r_hid_[0] = res_of(c, "hid0"), r_hid_[1] = res_of(c, "hid1");
        r_feat_ = res_of(c, "feat"), r_hidp_ = res_of(c, "hidp");
        r_u0_ = (P == 1 || fp8) ? nullptr : res_of(c, "u0");
        r_d1_ = (P == 1 || !hm) ? res_of(c, "d1") : nullptr;
        r_aniso_ = res_of(c, "aniso"), r_ajab_ = res_of(c, "ajab"), r_mvec_ = res_of(c, "mvec");
        r_ih_[0] = res_of(c, "ih0"), r_ih_[1] = res_of(c, "ih1");
        r_ohr_ = res_of(c, "ohr"), r_out_ = res_of(c, "out");

        if (ldr.empty()) {
            k_expo_[0] = &c.K("rrl_expo");
            if (c.views_ok) k_expo_[1] = &c.K("rrl_expo_v");
        }
        if (!skip("rrl_feat")) {
            const std::string fn = "rrl_feat" + ldr + (feat8 ? "_f8" : "") + blf + featx;
            k_feat_[0] = &k64(c, fn + (tex ? "_tbv" : ""));
            if (c.views_ok) k_feat_[1] = &k64(c, fn + (tex ? "_tv" : "_v"));
        }
        if (!skip("rrl_post")) {
            const std::string pn = (P == 1 ? "rrl_post4" : "rrl_post3") + ldr + blf + featx + (h12 ? "p" : "");
            k_post_[0] = &k64(c, pn + (ohr_tex ? "_ot_tbv" : (tex ? "_tbv" : "")));
            if (c.views_ok) k_post_[1] = &k64(c, pn + (ohr_tex ? "_ot_tv" : (tex ? "_tv" : "_v")));
        }
        if (!skip("rrl_down")) {
            const std::string dn = "rrl_down" + ldr + featx;
            k_down_[0] = &k64(c, ohr_tex ? (dn + "_ot_tv") : dn);
            if (c.views_ok) {
                k_down_[1] = &k64(c, dn + (ohr_tex ? "_ot_v_tv" : "_v"));
                k_down_[2] = &k64(c, dn + (ohr_tex ? "_ot_i_tv" : "_i_v"));
                k_down_[3] = &k64(c, dn + (ohr_tex ? "_ot_io_tv" : "_io_v"));
                if (c.packs()) {
                    k_down_[4] = &k64(c, dn + (ohr_tex ? "_ot_op_tv" : "_op_v"));
                    k_down_[5] = &k64(c, dn + (ohr_tex ? "_ot_iop_tv" : "_iop_v"));
                }
            }
        }
        if (P == 1) prep_block(c, S_ENC0, "rrl_blk32_1", "feat", nullptr, "e0", true, "enc0");
        if (tlay || h8) {
            prep_block(c, S_ENC1, "rrl_blk64_0", P == 1 ? "e0" : "feat", nullptr, "e1", true, "enc1", "enc0");
            prep_block(c, S_ENC2, "rrl_blk96_0", "e1", nullptr, "e2", true, "enc2", "enc1");
            prep_block(c, S_TUBE0, "rrl_blk128_0", "e2", nullptr, "tA", true, "tube0", "enc2");
        } else {
            if (P == 1) prep_fc(c, FC_ENC0, "rrl_fc1_32_64", "e0", "p0", "enc0.wm", "enc0.bm");
            else prep_fc(c, FC_ENC0, "rrl_fc2_0_64", "feat", "p0", "enc0.wm", "enc0.bm");
            prep_block(c, S_ENC1, "rrl_blk64_0", "p0", nullptr, "e1", true, "enc1");
            prep_fc(c, FC_ENC1, "rrl_fc1_64_96", "e1", "p1", "enc1.wm", "enc1.bm");
            prep_block(c, S_ENC2, "rrl_blk96_0", "p1", nullptr, "e2", true, "enc2");
            prep_fc(c, FC_ENC2, "rrl_fc1_96_128", "e2", "p2", "enc2.wm", "enc2.bm");
            prep_block(c, S_TUBE0, "rrl_blk128_0", "p2", nullptr, "tA", true, "tube0");
        }
        const char* tsrc[6] = {"p2", "tA", "tB", "tA", "tB", "tA"};
        const char* tdst[6] = {"tA", "tB", "tA", "tB", "tA", "tB"};
        for (int k = 1; k < 6; ++k)
            prep_block(c, StageId(S_TUBE0 + k), "rrl_blk128_0", tsrc[k], nullptr, tdst[k], k % 2 == 0, "tube" + std::to_string(k));
        prep_fc(c, FC_DEC2, "rrl_fc3_128_96", "tB", "u2", "dec2.wu", "dec2.bu");
        prep_block(c, S_DEC2, "rrl_blk96_2", "u2", "e2", "d2", false, "dec2");
        prep_fc(c, FC_DEC1, "rrl_fc3_96_64", "d2", "u1", "dec1.wu", "dec1.bu");
        prep_block(c, S_DEC1, "rrl_blk64_2", "u1", "e1", hm ? nullptr : "d1", false, "dec1");
        if (P == 1) prep_block(c, S_DEC0, "rrl_blk32_2h", "d1", "e0", nullptr, false, "dec0");
        else if (!hm && fp8) {
            head_hx_ = tlay && fxs("rrl_head1u") == "xf";
            if (!skip("rrl_head1u")) k_head_ = &c.K(head_hx_ ? "rrl_head1ux" : "rrl_head1u");
            head_d1_ = c.B("d1").addr;
            head_bias_buf_ = c.B(head_hx_ ? "bu32" : "wb").addr;
            head_wb8_ = c.B("wb8").addr;
            head_wu_ = int(blob.at("dec0.wu"));
            head_bu_ = head_hx_ ? bu_off.at("dec0.bu") : int(blob.at("dec0.bu"));
        } else if (!hm) {
            prep_fc(c, FC_DEC0, "rrl_fc3_64_32", "d1", "u0", "dec0.wu", "dec0.bu");
            if (!skip("rrl_head1")) k_head_ = &c.K("rrl_head1");
        }
    }

    // window shifts (x86 0xad600 / 0xadb60, toggled every frame; RTX dumps): even frames encoders / even tube blocks
    // (2, 2), decoders / odd tube blocks (0, 0); odd frames (0, 2) and (2, 0)
    std::string l8;           // "_f8": the L's C = 32 kernels with the native E4M3 conversions
    void up_wb32(OsrContext& c) {   // the blob in f32 (element i = half i): biases, gains and position bias as f32 accumulator tiles in the fast blocks
        std::vector<float> w32(blob.bytes.size() / 2);
        for (size_t i = 0; i < w32.size(); ++i) w32[i] = h2f(uint16_t(blob.bytes[2 * i] | (blob.bytes[2 * i + 1] << 8)));
        c.mk("wb32", 4 * w32.size());
        c.gpu->upload(c.B("wb32"), w32.data(), 4 * w32.size());
    }
    void up_bu32(OsrContext& c) {   // the up biases in f32 (rrl_fc3_*f8x / rrl_head1ux load them as the f32 accumulators)
        std::vector<float> bu;
        for (const char* st : {"dec2", "dec1", "dec0"}) {
            const uint32_t o = blob.at(std::string(st) + ".bu"), n = 4 * (st[3] == '2' ? 96 : st[3] == '1' ? 64 : 32);
            bu_off[std::string(st) + ".bu"] = int(4 * bu.size());
            for (uint32_t i = 0; i < n; ++i) bu.push_back(h2f(uint16_t(blob.bytes[o + 2 * i] | (blob.bytes[o + 2 * i + 1] << 8))));
        }
        c.mk("bu32", 4 * bu.size());
        c.gpu->upload(c.B("bu32"), bu.data(), 4 * bu.size());
    }
    // The RRL_TLAY variants copy cooperative matrix elements between uses (accumulator -> A / B), which the spec leaves
    // to the driver: rrl_tlay_probe writes the coordinate of each element per type and lane; all must be the RDNA4 order
    bool tlay_probe(OsrContext& c) {
        try {
            c.K("rrl_tlay_probe");
        } catch (const std::exception& x) {
            c.log("rrl_tlay_probe: %s", x.what());
            return false;
        }
        std::vector<uint32_t> o(2064, 0xFFFFFFFFu);
        Buffer& b = c.mk("tlay", 4 * o.size());
        c.gpu->upload(b, o.data(), 4 * o.size());
        PC pc;
        pc.a(b);
        c.gpu->begin_own();
        c.run("rrl_tlay_probe", 1, 1, pc);
        c.gpu->submit_own();
        c.gpu->download(b, o.data(), 4 * o.size());
        c.gpu->destroy(b);
        c.b.erase("tlay");
        for (uint32_t t = 0; t < 7; ++t) {   // accumulators f16 / f32 / E4M3, A E4M3 / f16 (row major), B E4M3 / f16 (column major)
            if (o[2048 + t] != 8) return false;
            for (uint32_t l = 0; l < 32; ++l)
                for (uint32_t i = 0; i < 8; ++i) {
                    const uint32_t r = 8 * (l / 16) + i, col = l % 16;
                    if (o[256 * t + 8 * l + i] != (t < 3 ? 16 * r + col : 16 * col + r)) return false;
                }
        }
        return true;
    }
    // OSR_K_STATS=1 (test kits): the network's tensors and the frame state frames 0 and 1 left (model_k.cpp stats): E4M3
    // tensors decoded per byte, the rest as f16
    void stats(OsrContext& c) override {
        if (!k_stats || (c.frames != 1 && c.frames != 2)) return;
        auto one = [&](const char* n, bool e8) {
            if (!c.b.count(n)) return;
            const Buffer& b = c.B(n);
            if (!b.res) return;
            std::vector<uint8_t> h(size_t(b.size));
            c.gpu->download(b, h.data(), h.size());
            double s = 0, a = 0, m = 0;
            uint64_t cnt = 0, bad = 0, fnv = 14695981039346656037ull;
            for (size_t i = 0; i + (e8 ? 1 : 2) <= h.size(); i += e8 ? 1 : 2) {
                const uint32_t v = e8 ? h[i] : uint32_t(h[i] | (h[i + 1] << 8));
                fnv = (fnv ^ v) * 1099511628211ull, ++cnt;
                double x;
                if (e8) {
                    if ((v & 0x7Fu) == 0x7Fu) { ++bad; continue; }
                    const int e = int(v >> 3 & 15), f = int(v & 7);
                    x = std::ldexp(double(e ? f | 8 : f), std::max(e, 1) - 10);
                } else {
                    if ((v & 0x7C00u) == 0x7C00u) { ++bad; continue; }
                    x = std::ldexp(double((v >> 10 & 31) ? (v & 1023) | 1024 : (v & 1023)), std::max(int(v >> 10 & 31), 1) - 25);
                }
                if (v & (e8 ? 0x80u : 0x8000u)) x = -x;
                s += x, a += std::abs(x), m = std::max(m, std::abs(x));
            }
            c.log("stats frame %llu %s: %llu values, mean %.6g, mean |x| %.6g, max |x| %.6g, nonfinite %llu, fnv %016llx", (unsigned long long)(c.frames - 1), n,
                  (unsigned long long)cnt, s / double(cnt), a / double(cnt), m, (unsigned long long)bad, (unsigned long long)fnv);
        };
        one("feat", false);
        for (const char* n : {"e0", "e1", "e2", "tA", "tB", "u2", "d2", "u1", "d1"}) one(n, true);
        for (const char* n : {"hid0", "hid1", "aniso", "ajab", "mvec", "out"}) one(n, false);
    }
    bool skip(const char* k) const { return !skip_env.empty() && (strstr(skip_env.c_str(), k) || strstr(k, skip_env.c_str())); }   // development: timing ablation
    std::string fxs(const std::string& n) const {   // development: OSR_RRL_FASTONLY=a,b,... limits the FAST kernels to names holding one of them
        // the tube0 merge kernel always clamps; the others take the "xfc" twins when the bounds do not hold
        const std::string f = fx == "xf" && !nocl && n.find("rrl_blk128_0mf8t") == std::string::npos ? "xfc" : fx;
        if (fastonly_env.empty()) return fx == "x" && n.find("rrl_blk128") == std::string::npos && n.find("_2f8t") == std::string::npos ? "" : f;
        const std::string& l = fastonly_env;
        for (size_t a = 0, b; a <= l.size(); a = b + 1) {
            b = l.find(',', a);
            if (b == std::string::npos) b = l.size();
            if (b > a && n.find(l.substr(a, b - a)) != std::string::npos) return f;
        }
        return "";
    }
    std::string kname(const char* n) const {   // FP8 twin of a C >= 64 block kernel
        const std::string s = n;
        if (h8) {   // RDNA3 / RX 6000: the h8 twins of the fast blocks and ups, the rest exact
            if (s.rfind("rrl_blk32", 0) == 0) return fxs(s + "_f8t") != "" && !no_c32x ? s + (nocl32 ? "_h8txf" : "_h8txfc") : s;
            if (s.rfind("rrl_blk", 0) == 0 && s.rfind("rrl_blk32", 0) != 0) {
                const std::string f = fxs(s + "f8t");
                return f.empty() ? s : s + "h8t" + f;
            }
            return s.rfind("rrl_fc3", 0) == 0 && fxs(s) == "xf" ? s + "h8x" : s;
        }
        if (s == "rrl_fc1_32_64") return s + l8 + (tlay && !l8.empty() ? "t" : "");   // _f8t: rrl_fc1_c32.comp
        if (s.rfind("rrl_blk32", 0) == 0) {   // _f8t: RRL_TLAY; _f8txf / _f8txfc: the fast profile (rrl_block_c32x.comp)
            const std::string k = s + l8 + (tlay && !l8.empty() ? "t" : "");
            return tlay && !l8.empty() && fx == "xf" && !no_c32x && fxs(k) != "" ? k + (nocl32 ? "xf" : "xfc") : k;
        }
        const bool twin = (s.rfind("rrl_blk", 0) == 0 && s.rfind("rrl_blk32", 0) != 0) || (s.rfind("rrl_fc", 0) == 0 && s != "rrl_fc1_32_64");
        if (fp8 && tlay && s.rfind("rrl_fc3", 0) == 0) return s + (fxs(s) == "xf" ? "f8x" : "f8");   // f8x: FAST up (RDNA4 element order)
        return fp8 && twin ? s + (tlay && s.rfind("rrl_blk", 0) == 0 ? "f8t" + fxs(s + "f8t") : "f8") : s;
    }
    std::string hmk() const {   // the M dec1 block with the head (OSR_RRL_HM_SFX: development A/B suffix, "_x" = rrl_head1ux bits)
        return kname("rrl_blk64_2") + (h12 ? "hp" : "h") + hm_sfx;
    }
    uint32_t rw_ = 0, rh_ = 0;   // this frame's render size
    uint32_t need(uint32_t n, bool x) const {   // pixels of a level n wide / high (n = the 32-aligned size >> k) that cover the render
        const uint32_t r = x ? rw_ : rh_, s = al32(r) / n;
        return (r + s - 1) / s;
    }
    void prep_block(OsrContext& c, StageId id, const char* kern, const char* src, const char* skip_buf, const char* dst, bool enc,
                    const std::string& st, const char* mst = nullptr) {
        CachedBlock& b = bs_[id];
        if (!skip_env.empty() && strstr(kern, skip_env.c_str())) return;
        if (!only_env.empty() && st != only_env) return;
        const bool up = P == 1 && st == "dec0";
        const bool hd = hm && st == "dec1";
        std::string kn = hd ? hmk() : mst ? std::string(kern) + (P == 1 && strstr(kern, "blk64") ? "m32" : "m") + (h8 ? "h8t" : "f8t") + fxs(std::string(kern) + "mf8t") + (feat8 && !strcmp(mst, "enc0") && P == 2 ? "e8" : "") : kname(kern);
        const bool k80 = mst && P == 2 && !strcmp(mst, "enc0") && kn.find("txf") != std::string::npos && !no_k80;
        if (feat8 && P == 1 && st == "enc0") kn += "e8";
        if (h12 && P == 1 && st == "dec0") kn += "p";
        if (!c32_sfx.empty() && kn.find("rrl_blk32") == 0 && kn.find("txf") != std::string::npos) kn += c32_sfx;
        const bool x32 = strstr(kern, "blk32") && kn.find("txf") != std::string::npos;
        b.k = &c.K(kn);
        b.addr_src = c.B(src).addr;
        b.addr_skip = skip_buf ? c.B(skip_buf).addr : 0;
        b.addr_dst = dst ? c.B(dst).addr : 0;
        b.r_src = res_of(c, src);
        b.r_skip = res_of(c, skip_buf);
        b.r_dst = res_of(c, dst);
        b.addr_wb = c.B("wb").addr;
        b.o_st = int(blob.at(st + ".g1"));
        b.o_emb = st == "enc0" ? int(blob.at("enc0.we1")) : up ? int(blob.at("dec0.wu")) : mst ? int(blob.at(std::string(mst) + (k80 ? ".wm80" : ".wm"))) : 0;
        b.fstride = up ? int(blob.at("dec0.bu")) : mst ? int(blob.at(std::string(mst) + ".bm")) : 20;
        b.addr_aux = hd ? c.B("hu").addr : fp8 ? c.B("wb8").addr : 0;
        if (P == 1 && fp8 && (st == "enc0" || st == "dec0")) {
            b.extra = 1;
            b.addr_bf = c.B("bf32").addr + (st == "dec0" ? 4096 : 0);
            if (x32) b.extra = 2, b.addr_wb32 = c.B("wb32").addr, b.addr_wbp = c.B("wb8t").addr;
        } else if (P == 1 && h8 && (st == "enc0" || st == "dec0")) {
            if (x32) b.extra = 2, b.addr_bf = 0, b.addr_wb32 = c.B("wb32").addr, b.addr_wbp = 0;
        } else if (fp8) {
            b.extra = 3, b.addr_wb32 = c.B("wb32").addr, b.addr_wbp = c.B(strstr(kern, "blk32") ? "wb8p" : "wb8t").addr;
        } else if (h8) {
            b.extra = 3, b.addr_wb32 = c.B("wb32").addr, b.addr_wbp = c.B("wb16t").addr;
        }
        uint32_t wpg = strstr(kern, "blk64") || strstr(kern, "blk96") || (x32 && st == "enc0") ? 1 : strstr(kern, "blk128") ? (fp8 || kn.find("h8t") != std::string::npos ? 4 : 2) : 4;
        if (dev_t1 && strstr(kern, "blk128") && !mst) wpg = 1;
        const uint32_t nw = (wpg == 1 || x32) && kn.find("txf") != std::string::npos && (x32 || kn.find("h8t") == std::string::npos) ? 2 : 1;
        b.wpg = wpg, b.nw = nw, b.is_enc = enc;
        b.ks2 = (wpg == 4 && dev_ks && strstr(kern, "blk128") && kn.find("txf") != std::string::npos);
    }
    void prep_fc(OsrContext& c, FcId id, const char* kern, const char* src, const char* dst, const std::string& wk, const std::string& bk) {
        CachedFc& f = fs_[id];
        if (!skip_env.empty() && strstr(kern, skip_env.c_str())) return;
        if (!only_env.empty() && ("up" + wk.substr(3, 1)) != only_env) return;
        const std::string kn = kname(kern);
        f.b32 = kn.size() > 3 && kn.compare(kn.size() - 2, 2, "8x") == 0;
        f.k = &c.K(kn);
        f.addr_src = c.B(src).addr;
        f.addr_dst = c.B(dst).addr;
        f.r_src = res_of(c, src);
        f.r_dst = res_of(c, dst);
        f.addr_bias = c.B(f.b32 ? "bu32" : "wb").addr;
        f.o_w = int(blob.at(wk));
        f.o_b = f.b32 ? bu_off.at(bk) : int(blob.at(bk));
        f.addr_w = fp8 ? (f.b32 ? c.B("wb8t").addr : c.B("wb8").addr) : h8 ? c.B("wb").addr : 0;
    }
    void run_block(OsrContext& c, StageId id, uint32_t w, uint32_t h, uint64_t frame, uint64_t dst_addr = 0, uint32_t r0 = 0, uint32_t r1 = ~0u) const {
        const CachedBlock& b = bs_[id];
        if (!b.k) return;
        const bool odd = frame & 1;
        const int sx = b.is_enc ? (odd ? 0 : 2) : (odd ? 2 : 0);
        int sy = b.is_enc ? 2 : 0;
        uint32_t nwx = (w + sx + 3) / 4, nwy = (h + sy + 3) / 4;
        if ((fp8 || h8) && !b.is_enc) {
            nwx = std::min(nwx, (need(w, true) + 3 * sx + 3) / 4);   // shifted: the next block's last window reaches 2 sx past the render, onto last frame's tokens if this one skips them
            nwy = std::min(nwy, need(h, false) / 4 + (need(h, false) % 4 != 0));
        }
        const uint32_t end_y = std::min(nwy, r1);
        if (r0 >= end_y) return;
        nwy = end_y - r0, sy -= 4 * int(r0);
        PC pc;
        pc.a(b.addr_src).a(b.addr_skip).a(dst_addr ? dst_addr : b.addr_dst).a(b.addr_wb);
        pc.i(int(w)).i(int(h)).i(sx).i(sy).i(b.o_st).i(b.o_emb).i(b.fstride).a(b.addr_aux);
        if (b.extra == 1) pc.a(b.addr_bf);
        else if (b.extra == 2) pc.a(b.addr_bf).a(b.addr_wb32).a(b.addr_wbp);
        else if (b.extra == 3) pc.a(b.addr_wb32).a(b.addr_wbp);
        const uint32_t gx = b.ks2 ? gdiv(nwx, 2) : (b.wpg == 4 ? gdiv(nwx, 2 * b.nw) : gdiv(nwx, b.wpg * b.nw));
        const uint32_t gy = b.ks2 ? nwy : (b.wpg == 4 ? gdiv(nwy, 2) : nwy);
        if (dst_addr) {
            // Fused head epilogue (L dec0 or M dec1 with HEADM)
            c.gpu->dispatch_sync(*b.k, pc.b, pc.n, gx, gy, 1, {b.r_src, b.r_skip, r_hidp_}, {b.r_dst, r_aniso_, r_ajab_, r_mvec_, r_hid_[c.frames & 1]});
        } else {
            c.gpu->dispatch_sync(*b.k, pc.b, pc.n, gx, gy, 1, {b.r_src, b.r_skip}, {b.r_dst});
        }
    }
    void run_fc(OsrContext& c, FcId id, int kind, uint32_t iw, uint32_t ih, uint32_t ow_, uint32_t oh_) const {
        const CachedFc& f = fs_[id];
        if (!f.k) return;
        const uint32_t nx = kind == 3 ? iw : ow_, ny = kind == 3 ? (fp8 || h8 ? need(ih, false) : ih) : oh_;
        PC pc;
        pc.a(f.addr_src).a(f.addr_dst).a(f.addr_bias).i(int(iw)).i(int(ih)).i(int(ow_)).i(int(oh_)).i(f.o_w).i(f.o_b).i(20).a(f.addr_w);
        c.gpu->dispatch_sync(*f.k, pc.b, pc.n, gdiv(nx, f.b32 ? 32 : 16), gdiv(ny, 2), 1, {f.r_src}, {f.r_dst});
    }

    // rrl_feat and the first block. At 4K the E4M3 features exceed the Infinity Cache: run n row strips last-to-first so each
    // strip is consumed by the first block before the next is written. Enabled only when FEAT_STRIPS is compiled in (feat8 && tex).
    void front(OsrContext& c, const PC& fb, uint32_t Wn, uint32_t Hn, uint64_t f, int prv) const {
        const Kernel* kf = k_feat_[c.direct_in ? 1 : 0];
        const bool strip = feat8 && tex;
        const uint32_t G = gdiv(Hn + 2, 16);
        const uint32_t n = !strip ? 1u
                                  : strips_env > 0 ? uint32_t(std::clamp(strips_env, 1, 4))
                                                   : (uint64_t(Wn) * Hn > 6000000 ? 4u : uint64_t(Wn) * Hn > 3000000 ? 2u : 1u);
        const uint32_t u = P == 1 ? 4u : 8u;   // window row r reads feature rows u*r - u/2 .. + u - 1
        const uint32_t bh = P == 1 ? Hn : Hn / 2;
        const uint32_t bnwy = (bh + 5) / 4;    // enc block sy = 2 -> (bh + sy + 3) / 4
        for (uint32_t k = n; k-- > 0;) {
            const uint32_t y0 = 16 * (G * k / n), y1 = 16 * (G * (k + 1) / n);
            const uint32_t r0 = k ? std::min(y0 / u + 1, bnwy) : 0u;
            const uint32_t r1 = (k + 1 < n) ? std::min(y1 / u + 1, bnwy) : ~0u;
            PC pc = fb;
            if (strip) pc.i(int(y0));
            if (kf && y1 > y0) {
                if (tex) {
                    c.gpu->dispatch_sync(*kf, pc.b, pc.n, gdiv(Wn + 2, 16), (y1 - y0) / 16, 1,
                                         {r_expo2_, r_hid_[prv]}, {r_feat_, r_hidp_, r_mve_});
                } else {
                    c.gpu->dispatch_sync(*kf, pc.b, pc.n, gdiv(Wn + 2, 16), (y1 - y0) / 16, 1,
                                         {r_expo2_, r_dsh_, r_hid_[prv], r_mvd_[prv]},
                                         {r_feat_, r_hidp_, r_mve_, r_mvd_[prv ^ 1], r_mvn_});
                }
            }
            if (k + 1 == n) c.gpu->stamp();
            if (P == 1) run_block(c, S_ENC0, Wn, Hn, f, 0, r0, r1);
            else if (tlay || h8) run_block(c, S_ENC1, Wn / 2, Hn / 2, f, 0, r0, r1);
        }
    }

    void evaluate(OsrContext& c, const OsrFrame& fr, bool reset, uint32_t slot) override {
        if (!c.direct_in && (!a_color_ || !r_color_)) {
            a_color_ = c.B("color").addr, r_color_ = res_of(c, "color");
            a_depth_ = c.B("depth").addr, r_depth_ = res_of(c, "depth");
            a_mv_ = c.B("mv").addr, r_mv_ = res_of(c, "mv");
        }
        if (!c.direct_out && c.ofmt == F_RGBA16F && (!a_out_ || !r_out_)) {
            a_out_ = c.B("out").addr, r_out_ = res_of(c, "out");
        }
        const uint32_t rw = fr.render_width, rh = fr.render_height;
        // dynamic resolution: the render-size history (HiddenHistory, PrevMvec) is read with last frame's size
        // (rrl_feat: prev_render), last frame's jitter is moved into this frame's render pixels
        if (last_rw == 0 || (drs_reset && (rw != last_rw || rh != last_rh))) reset = true;
        const uint32_t prw = reset ? rw : last_rw, prh = reset ? rh : last_rh;
        last_rw = rw, last_rh = rh;
        const uint32_t Wn = al32(rw), Hn = al32(rh);
        rw_ = rw, rh_ = rh;
        const uint64_t f = c.frames;
        const int cur = int(f & 1), prv = cur ^ 1;
        const char* mvd[2] = {"mvd0", "mvd1"};
        const char* ih[2] = {"ih0", "ih1"};
        // a NaN or infinite jitter from the game would index rrl_post's splat tile out of range: taken as 0 (as the K)
        const float jx = std::isfinite(fr.jitter_x) ? fr.jitter_x : 0.0f, jy = std::isfinite(fr.jitter_y) ? fr.jitter_y : 0.0f;
        if (reset) pjx = jx, pjy = jy;

        const double mvx = fr.mv_scale_x != 0 ? double(fr.mv_scale_x) : 1.0, mvy = fr.mv_scale_y != 0 ? double(fr.mv_scale_y) : 1.0;
        uint8_t* pb = c.slot_ptr(slot);
        memset(pb, 0, 512);
        {
            Blk p{pb};
            p.i(0, {int(rw), int(rh), int(Wn), int(Hn), int(Wi), int(Hi), int(Wd), int(Hd), int(c.ow), int(c.oh)});
            p.f2(40, jx, jy);
            p.f2(48, pjx * (float(rw) / float(prw)), pjy * (float(rh) / float(prh)));
            p.f2(56, mvx, mvy);
            p.f2(352, float(rw) / float(c.ow), float(rh) / float(c.oh));   // after the frame block: rrl_down's alpha scale (render / output)
            p.f2(360, float(rw) / float(Wi), float(rh) / float(Hi));       // rrl_post: render / internal size
            p.f2(368, 1.0f / float(rw), 1.0f / float(rh));                 // rrl_post: 1 / render size
            if (tex) p.f2(376, 1.0 / c.mw, 1.0 / c.mh), p.f2(384, 1.0 / Wi, 1.0 / Hi);   // rrl_frame.glsl RrlTexX
            p.f2(392, double(Wi) / double(rw), double(Hi) / double(rh));   // rrl_frame.glsl RrlFeatX
            p.f2(400, double(rw) / double(Wi), double(rh) / double(Hi));
            p.f2(408, 1.0 / double(rw), 1.0 / double(rh));
            p.f2(416, 0.5 / double(Wd), 0.5 / double(Hd));
            p.f2(424, 1.0 / double(Wi), 1.0 / double(Hi));
            p.f2(432, double(float(double(Wi) / double(c.ow))) * mvx, double(float(double(Hi) / double(c.oh))) * mvy);
            p.i(64, {reset ? 1 : 0, int(f & 0x7fffffff), (c.flags & OSR_CREATE_DEPTH_INVERTED) ? 1 : 0, int(P)});
            if (P == 1) p.f2(80, 5.137703895568848, 0.08225890249013901);
            else p.f2(80, 9.045065879821777, 0.22356849908828735);
            p.f1(88, blob.gate), p.f1(92, blob.k_scale), p.f1(96, blob.k_tanh);
            p.i(100, {int(c.opitch)});
            p.i(296, {int(prw), int(prh), (c.flags & OSR_CREATE_MV_LOW_RES) ? 0 : 1});
            // other output formats: rrl_down stores the game's format into raw_out (or directly via OPACK)
            const bool pk = c.ofmt != F_RGBA16F;
            if (pk) p.i(308, {int(c.ofmt), int(pitch_of(c.ow, c.ofmt))});
            if (c.direct_out) p.i(316, {int(fr.output.x), int(fr.output.y)});   // rrl_down*_v: stored at the subrect
            if (c.direct_in) p.i(324, {int(fr.color.x), int(fr.color.y), int(fr.depth.x), int(fr.depth.y), int(fr.motion.x), int(fr.motion.y)});
            const uint64_t e = a_expo2_;
            const uint64_t a[] = {a_color_, a_depth_, a_mv_, a_noise_, e + 4 * cur, e + 4 * prv,
                                  a_lum_, a_mvd_[cur], a_mvd_[prv], a_mve_, a_mvn_,
                                  a_dsh_, a_hid_[cur], a_hid_[prv], a_feat_, a_hidp_,
                                  a_u0_, a_aniso_, a_ajab_, a_mvec_,
                                  a_ih_[cur], a_ih_[prv], a_ohr_, (pk && !c.direct_out) ? c.B("raw_out").addr : a_out_};
            for (size_t i = 0; i < std::size(a); ++i) p.a(uint32_t(104 + 8 * i), a[i]);
        }
        const PC fb = PC().a(c.slot_addr(slot));

        // input stage: exposure, enc0 front
        if (const Kernel* ke = k_expo_[c.direct_in ? 1 : 0]) {
            const uint32_t G = gdiv(960 * 540, 512);
            c.gpu->dispatch_sync(*ke, fb.b, fb.n, G, 1, 1, {c.direct_in ? nullptr : r_color_}, {r_lum_});
            c.gpu->dispatch_sync(*ke, fb.b, fb.n, 1, 2, 1, {r_lum_}, {r_lum_, r_expo2_});
        }
        if (tex) {
            const uint32_t S = DXGI_FORMAT_R16G16B16A16_FLOAT, D = DXGI_FORMAT_R10G10B10A2_UNORM, V = DXGI_FORMAT_R16G16_FLOAT;
            auto r = [&](const char* n) -> const Buffer& { return c.B(n); };
            c.gpu->srv(r(ih[prv]), 3, S), c.gpu->srv(r("dsh"), 4, D), c.gpu->srv(r(mvd[prv]), 5, V), c.gpu->srv(r(mvd[cur]), 6, V), c.gpu->srv(r("mvn"), 7, V);
            c.gpu->uav(r(ih[cur]), kViewSrvs + 1, S), c.gpu->uav(r("dsh"), kViewSrvs + 2, D), c.gpu->uav(r(mvd[cur]), kViewSrvs + 3, V), c.gpu->uav(r("mvn"), kViewSrvs + 4, V);
            tex_move(c, false);
        }
        front(c, fb, Wn, Hn, f, prv);

        // network
        if (tlay || h8) {   // transposed tiles: each merge runs in the staging of the block after it (rrl_block.comp MFUSE)
            if (P == 1) run_block(c, S_ENC1, Wn / 2, Hn / 2, f);
            run_block(c, S_ENC2, Wn / 4, Hn / 4, f);
            run_block(c, S_TUBE0, Wn / 8, Hn / 8, f);
        } else {
            run_fc(c, FC_ENC0, P == 1 ? 1 : 2, P == 1 ? Wn : Wn + 2, P == 1 ? Hn : Hn + 2, Wn / 2, Hn / 2);
            run_block(c, S_ENC1, Wn / 2, Hn / 2, f);
            run_fc(c, FC_ENC1, 1, Wn / 2, Hn / 2, Wn / 4, Hn / 4);
            run_block(c, S_ENC2, Wn / 4, Hn / 4, f);
            run_fc(c, FC_ENC2, 1, Wn / 4, Hn / 4, Wn / 8, Hn / 8);
            run_block(c, S_TUBE0, Wn / 8, Hn / 8, f);
        }
        for (int k = 1; k < 6; ++k) run_block(c, StageId(S_TUBE0 + k), Wn / 8, Hn / 8, f);
        run_fc(c, FC_DEC2, 3, Wn / 8, Hn / 8, Wn / 4, Hn / 4);
        run_block(c, S_DEC2, Wn / 4, Hn / 4, f);
        run_fc(c, FC_DEC1, 3, Wn / 4, Hn / 4, Wn / 2, Hn / 2);
        run_block(c, S_DEC1, Wn / 2, Hn / 2, f, hm ? c.slot_addr(slot) : 0);
        // L: the up runs in the dec0 block's staging from d1 (UPFUSE) and the head in its epilogue (HEADFUSE, out_ = the
        // frame block)
        if (P == 1) run_block(c, S_DEC0, Wn, Hn, f, c.slot_addr(slot));
        else if (hm) {   // M fast profile: the up and the head ran in the dec1 epilogue
        } else if (fp8) {   // M FP8: the up runs in the head (rrl_head.comp UPFUSE) from d1
            if (k_head_) {
                PC pc;
                pc.a(c.slot_addr(slot)).a(head_d1_).a(head_bias_buf_).a(head_wb8_).i(head_wu_).i(head_bu_);
                c.gpu->dispatch_sync(*k_head_, pc.b, pc.n, gdiv(rw, 16), gdiv(rh, 16), 1,
                                     {r_d1_, r_hidp_}, {r_aniso_, r_ajab_, r_mvec_, r_hid_[cur]});
            }
        } else {
            run_fc(c, FC_DEC0, 3, Wn / 2, Hn / 2, Wn, Hn);
            if (k_head_)
                c.gpu->dispatch_sync(*k_head_, fb.b, fb.n, gdiv(rw, 16), gdiv(rh, 16), 1,
                                     {r_u0_, r_hidp_}, {r_aniso_, r_ajab_, r_mvec_, r_hid_[cur]});
        }
        c.gpu->stamp();

        // post + downsample into "out" (or directly into the game's output texture via _v / _io_v / _op_v / _iop_v)
        if (tex) tex_move(c, true);
        if (ohr_tex) {
            c.gpu->uav(static_cast<ID3D12Resource*>(c.B("ohr").res), kViewSrvs + 5, DXGI_FORMAT_R32_UINT);
            c.gpu->move(c.B("ohr"), ohr_st, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        }
        if (const Kernel* kp = k_post_[c.direct_in ? 1 : 0]) {
            if (tex) {
                c.gpu->dispatch_sync(*kp, fb.b, fb.n, gdiv(Wi, 16), gdiv(Hi, 32), 1,
                                     {r_expo2_, r_aniso_, r_ajab_, r_mvec_, r_mve_}, {r_ohr_});
            } else {
                c.gpu->dispatch_sync(*kp, fb.b, fb.n, gdiv(Wi, 16), gdiv(Hi, 32), 1,
                                     {r_expo2_, r_aniso_, r_ajab_, r_mvec_, r_mvd_[cur], r_mve_, r_mvn_, r_ih_[prv]},
                                     {r_ohr_, r_ih_[cur], r_dsh_});
            }
        }
        if (ohr_tex) {
            c.gpu->srv(static_cast<ID3D12Resource*>(c.B("ohr").res), 8, DXGI_FORMAT_R32_UINT);
            c.gpu->move(c.B("ohr"), ohr_st, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        }
        const bool pk_out = c.direct_out && c.ofmt != F_RGBA16F && k_down_[4] != nullptr;
        const int di = pk_out ? (c.direct_in ? 5 : 4) : ((c.direct_in ? 2 : 0) | (c.direct_out ? 1 : 0));
        if (const Kernel* kd = k_down_[di]) {
            ID3D12Resource* r_dst = c.direct_out ? static_cast<ID3D12Resource*>(fr.output.resource)
                                                 : ((c.ofmt != F_RGBA16F) ? static_cast<ID3D12Resource*>(c.B("raw_out").res) : r_out_);
            c.gpu->dispatch_sync(*kd, fb.b, fb.n, gdiv(c.ow, 16), gdiv(c.oh, 16), 1, {r_ohr_, r_expo2_}, {r_dst});
        }
        pjx = jx, pjy = jy;
    }

    // The front / back kernels (rrl_feat, rrl_post, rrl_down: no cooperative matrices, no subgroup-size-dependent code) as wave64:
    // half the instruction stream per pixel, the same results (measured M 1080p Q: -0,009 feat, -0,018 post, -0,009 down).
    // rrl_post / rrl_down too on RX 9000 (RX 7000: OSR_RRL_WAVE64_ALL=1). OSR_RRL_WAVE32=1 keeps wave32.
    // (create loads them here too: a kernel loaded once through c.K stays wave32)
    const Kernel& k64(OsrContext& c, const std::string& n) {
        if (auto it = c.k.find(n); it != c.k.end()) return it->second;
        if (!wave32 && (n.rfind("rrl_feat", 0) == 0 || !c.rdna3 || wave64_all)) {
            Kernel& x = c.k[n] = c.gpu->load(osr::u8::text(c.spv / (n + ".spv")), 64);
            if (!x.compiler.empty()) c.log("kernel %s: %s", n.c_str(), x.compiler.c_str());
            return x;
        }
        return c.K(n);
    }
};

}  // namespace

std::unique_ptr<Model> make_model_rrl(uint32_t preset) { return std::make_unique<ModelRrl>(preset == OSR_PRESET_L ? 1u : 2u); }

void check_rrl_weights(const std::wstring& dlss, uint32_t preset) {
    RrlBlob b;
    std::string l;
    load_rrl_blob(dlss, preset == OSR_PRESET_L ? 1u : 2u, b, l);
}

}  // namespace osr
