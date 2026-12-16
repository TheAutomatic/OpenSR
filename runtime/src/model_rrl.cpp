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
#include <atomic>
#include <cmath>
#include <initializer_list>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace osr {

// Read-only diagnostic counter for unit/fixture verification of LUID-indexed tlay_probe caching & invalidation.
static std::atomic<uint32_t> g_tlay_probe_runs{0};
uint32_t rrl_tlay_probe_runs() { return g_tlay_probe_runs.load(std::memory_order_relaxed); }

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

// Immutable GPU weight buffers shared per (owning device + instance token, preset, layout variant flags, content SHA-256).
struct RrlSharedWeights {
    Buffer wb, wb8, wb8p, wb8t, wb32, wb16t, bf32, bu32, hu, noise;
    int refs = 0;
};
std::mutex g_rrl_sw_m;
std::map<SharedWeightKey, RrlSharedWeights> g_rrl_sw;

// LUID-indexed tlay_probe cache; invalidated on device recreation (dev_token) or driver/compiler identity change.
struct TlayCacheEntry {
    uint64_t dev_token = 0;
    std::wstring driver_cache_key;
    std::string compiler_id;
    std::string vk_driver_id;
    bool result = false;
};
std::mutex g_tlay_m;
std::map<uint64_t, TlayCacheEntry> g_tlay_cache;

std::string env_str(const char* name) {
    const char* v = getenv(name);
    return v ? std::string(v) : std::string();
}

std::string spv_file_stamp(const std::string& path) {
    WIN32_FILE_ATTRIBUTE_DATA st{};
    if (!osr::u8::attributes_ex(path, &st)) return "missing";
    char b[96];
    snprintf(b, sizeof b, "%lu:%lu:%lu:%lu", (unsigned long)st.nFileSizeHigh, (unsigned long)st.nFileSizeLow,
             (unsigned long)st.ftLastWriteTime.dwHighDateTime, (unsigned long)st.ftLastWriteTime.dwLowDateTime);
    return std::string(b);
}

struct ModelRrl : Model {
    uint32_t P;               // 1 = L, 2 = M
    RrlBlob blob;
    uint32_t Wi = 0, Hi = 0, Wd = 0, Hd = 0;
    uint32_t last_rw = 0, last_rh = 0;
    bool fp8 = false;         // E4M3 WMMA block variants (rrl_blk*f8) with the E4M3 copy of the blob ("wb8")
    void check_flags(uint32_t) const override {}   // LDR (_ldr variants) and MV at output size (mv_hi) both supported
    // *_v variants: rrl_expo / rrl_feat / rrl_post / rrl_down read colour / depth / motion through views
    // (OsrContext::direct_in), rrl_down stores an rgba16f / rgb9e5 output into the game's texture (direct_out), each on its own
    bool views(uint32_t) const override { return true; }
    bool views_out_alone() const override { return true; }
    bool tlay = false;        // their transposed-tile versions (rrl_blk*f8t, RRL_TLAY): only after tlay_probe passes
    std::string fx;
    bool nocl = false;        // "xf" block kernels without the +-448 clamp (NOCL); else their "xfc" twins
    bool hm = false;          // M fast profile: the dec0 up and the head in the dec1 epilogue (rrl_blk64_2f8txf[c]h, "hu")
    bool nocl32 = false;      // the L's C = 32 fast blocks (rrl_blk32_*_f8txf) without the clamp
    bool h8 = false;          // RDNA3 fast profile on "h8" twins
    std::string ldr;          // "_ldr" for LDR colour
    std::map<std::string, int> bu_off;   // byte offsets of the f32 up biases in "bu32"
    std::string featx;        // "x": rrl_feat / rrl_post / rrl_down of the fast profile (fx "xf")
    bool feat8 = false;       // rrl_feat_f8*: the features as E4M3 codes for the first block
    std::string blf;          // "_b0": earlier bilinear guess, else measured RTX filter
    std::string l8;           // "_f8": L's C = 32 kernels with native E4M3 conversions
    float pjx = 0, pjy = 0;

    // Shared or owned immutable GPU weight buffers (never registered in OsrContext::b)
    RrlSharedWeights wbufs{};
    bool weights_shared = false;
    SharedWeightKey sw_key{};

    // Cached environment options resolved ONCE in create() — zero getenv() in evaluate().
    bool opt_drs_reset = false;
    bool opt_no_k80 = false;
    bool opt_t1 = false;
    bool opt_ks = false;
    bool opt_wave32 = false;
    bool opt_wave64_all = false;
    bool opt_no_c32x = false;
    bool opt_no_texhist = false;
    bool use_tex_hist = false;
    std::string opt_skip;
    std::string opt_fastonly;
    std::string opt_hm_sfx;
    std::string opt_c32_sfx;

    // T2-b: swizzled Texture2D history surfaces (mutually exclusive with linear buffers ih0/ih1/dsh/mvd0/mvd1/mvn)
    Tex2D tex_ih[2]{};
    Tex2D tex_dsh{};
    Tex2D tex_mvd[2]{};
    Tex2D tex_mvn{};

    // Pre-resolved GPU buffer addresses (zero std::map lookups in evaluate())
    struct BufAddrs {
        uint64_t color = 0, depth = 0, mv = 0, noise = 0, expo2 = 0, lum = 0;
        uint64_t mvd[2] = {}, mve = 0, mvn = 0, dsh = 0, hid[2] = {}, feat = 0, hidp = 0;
        uint64_t u0 = 0, aniso = 0, ajab = 0, mvec = 0, ih[2] = {}, ohr = 0, out = 0;
        uint64_t e0 = 0, e1 = 0, e2 = 0, p0 = 0, p1 = 0, p2 = 0;
        uint64_t tA = 0, tB = 0, u2 = 0, d2 = 0, u1 = 0, d1 = 0;
        uint64_t wb = 0, wb8 = 0, wb8p = 0, wb8t = 0, wb32 = 0, wb16t = 0, bf32 = 0, bu32 = 0, hu = 0;
    } ba;
    // Pre-resolved mutable ID3D12Resource* handles for per-resource AccessTracker (zero map lookups in evaluate())
    struct BufRes {
        ID3D12Resource* color = nullptr, *depth = nullptr, *mv = nullptr, *expo2 = nullptr, *lum = nullptr;
        ID3D12Resource* mvd[2] = {}, *mve = nullptr, *mvn = nullptr, *dsh = nullptr, *hid[2] = {}, *feat = nullptr, *hidp = nullptr;
        ID3D12Resource* u0 = nullptr, *aniso = nullptr, *ajab = nullptr, *mvec = nullptr, *ih[2] = {}, *ohr = nullptr, *out = nullptr;
        ID3D12Resource* e0 = nullptr, *e1 = nullptr, *e2 = nullptr, *p0 = nullptr, *p1 = nullptr, *p2 = nullptr;
        ID3D12Resource* tA = nullptr, *tB = nullptr, *u2 = nullptr, *d2 = nullptr, *u1 = nullptr, *d1 = nullptr;
    } br;

    ID3D12Resource* res_for_addr(uint64_t a) const {
        if (!a) return nullptr;
        if (a == ba.feat) return br.feat;
        if (a == ba.e0) return br.e0;
        if (a == ba.p0) return br.p0;
        if (a == ba.p1) return br.p1;
        if (a == ba.p2) return br.p2;
        if (a == ba.e1) return br.e1;
        if (a == ba.e2) return br.e2;
        if (a == ba.tA) return br.tA;
        if (a == ba.tB) return br.tB;
        if (a == ba.u2) return br.u2;
        if (a == ba.d2) return br.d2;
        if (a == ba.u1) return br.u1;
        if (a == ba.d1) return br.d1;
        if (a == ba.u0) return br.u0;
        throw std::runtime_error("RRLite: unknown activation buffer address in dependency tracker");
    }

    // Pre-resolved front/back kernels (zero std::string or std::map lookups in evaluate())
    const Kernel* k_expo[2] = {};   // [0] = buffer, [1] = _v
    const Kernel* k_feat[2] = {};   // [0] = buffer, [1] = _v
    const Kernel* k_post[2] = {};   // [0] = buffer, [1] = _v
    const Kernel* k_down[4] = {};   // bit0 = direct_in, bit1 = direct_out
    bool is_ldr = false;
    bool skip_feat = false, skip_post = false, skip_down = false;

    // Pre-resolved U-Net graph nodes & cached per-parity dispatch plans (rebuilt only on DRS resolution change).
    struct NetNode {
        enum Kind : uint8_t { Block, Fc, Head1u, Head1 } kind = Block;
        const Kernel* k = nullptr;
        uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        ID3D12Resource* r_src = nullptr, *r_skip = nullptr, *r_dst = nullptr;
        uint64_t aux[4] = {};
        uint8_t aux_n = 0;
        int32_t i0 = 0, i1 = 0, i2 = 0;   // Block: g1, o_emb, fstride; Fc: w_off, b_off, kind; Head1u: wu, bu, 0
        uint8_t sh_in = 0, sh_out = 0;    // power-of-2 shift from (Wn, Hn)
        bool in_plus2 = false;            // Fc kind 2: (Wn + 2, Hn + 2)
        bool enc = false;                 // Block: encoder/even-tube vs decoder/odd-tube
        bool slot_dst = false;            // Block: dst_addr = slot_addr(slot) at pc byte offset 16
        bool b32 = false;                 // Fc: 32 pixels per subgroup vs 16
        bool ks_mode = false;             // Block: KS=2 grid
        uint8_t wpg = 1, nw = 1;
    };
    struct RrlStep {
        const Kernel* k = nullptr;
        PC pc;
        uint32_t gx = 0, gy = 0;
        int8_t slot_pc_off = -1;
        ID3D12Resource* reads[4] = {};
        ID3D12Resource* writes[4] = {};
        uint8_t nreads = 0, nwrites = 0;
    };
    std::vector<NetNode> net_nodes;
    std::vector<RrlStep> net_plan[2];
    uint32_t plan_rw = 0, plan_rh = 0;

    static std::string h8n(std::string n) { return n.replace(n.find("f8t"), 3, "h8t"); }
    bool bounded() const { return bounded_st({"enc1", "enc2", "tube1", "tube2", "tube3", "tube4", "tube5", "dec2", "dec1"}); }
    bool bounded_st(std::initializer_list<const char*> st) const {
        auto h = [&](uint32_t byte) { return double(h2f(uint16_t(blob.bytes[byte] | (blob.bytes[byte + 1] << 8)))); };
        auto al = [](uint32_t n) { return (n + 63u) & ~63u; };
        for (const char* s : st) {
            const uint32_t C = s[0] == 't' ? 128 : s[3] == '2' ? 96 : s[3] == '0' ? 32 : 64, X = C <= 64 ? 64 : 128, HID = 4 * C;
            const uint32_t b = blob.at(std::string(s) + ".g1");
            const uint32_t wqv = al(C), wo = wqv + al(2 * X * C), bo = wo + al(C * X), pb = bo + al(C), g2 = pb + al(X / 32 * 256),
                           w1 = g2 + al(C), b1 = w1 + al(HID * C);
            double worst = 0;
            bool ok_finite = true;
            auto rows = [&](uint32_t w, uint32_t g, uint32_t bias, uint32_t n) {
                for (uint32_t r = 0; r < n && ok_finite; ++r) {
                    double s2 = 0;
                    for (uint32_t i = 0; i < C; ++i) {
                        const double v = h(b + 2 * (w + r * C + i)) * h(b + 2 * (g + i));
                        s2 += v * v;
                    }
                    const double bnd = std::sqrt(double(C) * s2) + (bias ? std::abs(h(b + 2 * (bias + r))) : 0.0);
                    if (!std::isfinite(bnd)) { ok_finite = false; return; }
                    if (bnd > worst) worst = bnd;
                }
            };
            rows(wqv, 0, 0, 2 * X);   // Q and V (O stays within max |V|)
            rows(w1, g2, b1, HID);
            if (!ok_finite) return false;
            for (uint32_t i = 0; i < C; ++i) {
                const double b1_ = std::sqrt(double(C)) * std::abs(h(b + 2 * i));
                const double b2_ = std::sqrt(double(C)) * std::abs(h(b + 2 * (g2 + i)));
                if (!std::isfinite(b1_) || !std::isfinite(b2_)) return false;
                if (b1_ > worst) worst = b1_;
                if (b2_ > worst) worst = b2_;
            }
            if (!std::isfinite(worst) || worst * 1.0625 * 1.05 >= 448.0) return false;
        }
        return true;
    }

    explicit ModelRrl(uint32_t p) : P(p) {}
    uint32_t preset() const override { return P == 1 ? OSR_PRESET_L : OSR_PRESET_M; }
    bool needs_host_exposure() const override { return false; }

    static void destroy_weight_set(D3dGpu& gpu, RrlSharedWeights& s) {
        for (Buffer* x : {&s.wb, &s.wb8, &s.wb8p, &s.wb8t, &s.wb32, &s.wb16t, &s.bf32, &s.bu32, &s.hu, &s.noise})
            if (x->res) gpu.destroy(*x);
    }

    void destroy(OsrContext& c) override {
        for (Tex2D* t : {&tex_ih[0], &tex_ih[1], &tex_dsh, &tex_mvd[0], &tex_mvd[1], &tex_mvn})
            if (t->res) c.gpu->destroy(*t);
        if (weights_shared) {
            std::lock_guard<std::mutex> l(g_rrl_sw_m);
            auto it = g_rrl_sw.find(sw_key);
            if (it != g_rrl_sw.end() && --it->second.refs == 0) {
                destroy_weight_set(*c.gpu, it->second);
                g_rrl_sw.erase(it);
            }
            weights_shared = false;
            wbufs = RrlSharedWeights{};
        } else {
            destroy_weight_set(*c.gpu, wbufs);
        }
    }

    bool skip_name(const char* k) const {
        return !opt_skip.empty() && (strstr(opt_skip.c_str(), k) || strstr(k, opt_skip.c_str()));
    }
    bool skip_sub(const char* kern) const {
        return !opt_skip.empty() && strstr(kern, opt_skip.c_str()) != nullptr;
    }

    std::string fxs(const std::string& n) const {
        const std::string f = fx == "xf" && !nocl && n.find("rrl_blk128_0mf8t") == std::string::npos ? "xfc" : fx;
        if (opt_fastonly.empty()) return fx == "x" && n.find("rrl_blk128") == std::string::npos && n.find("_2f8t") == std::string::npos ? "" : f;
        const std::string& l = opt_fastonly;
        for (size_t a = 0, b; a <= l.size(); a = b + 1) {
            b = l.find(',', a);
            if (b == std::string::npos) b = l.size();
            if (b > a && n.find(l.substr(a, b - a)) != std::string::npos) return f;
        }
        return "";
    }

    std::string kname(const char* n) const {
        const std::string s = n;
        if (h8) {
            if (s.rfind("rrl_blk32", 0) == 0) return fxs(s + "_f8t") != "" && !opt_no_c32x ? s + (nocl32 ? "_h8txf" : "_h8txfc") : s;
            if (s.rfind("rrl_blk", 0) == 0 && s.rfind("rrl_blk32", 0) != 0) {
                const std::string f = fxs(s + "f8t");
                return f.empty() ? s : s + "h8t" + f;
            }
            return s.rfind("rrl_fc3", 0) == 0 && fxs(s) == "xf" ? s + "h8x" : s;
        }
        if (s == "rrl_fc1_32_64") return s + l8 + (tlay && !l8.empty() ? "t" : "");
        if (s.rfind("rrl_blk32", 0) == 0) {
            const std::string k = s + l8 + (tlay && !l8.empty() ? "t" : "");
            return tlay && !l8.empty() && fx == "xf" && !opt_no_c32x && fxs(k) != "" ? k + (nocl32 ? "xf" : "xfc") : k;
        }
        const bool twin = (s.rfind("rrl_blk", 0) == 0 && s.rfind("rrl_blk32", 0) != 0) || (s.rfind("rrl_fc", 0) == 0 && s != "rrl_fc1_32_64");
        if (fp8 && tlay && s.rfind("rrl_fc3", 0) == 0) return s + (fxs(s) == "xf" ? "f8x" : "f8");
        return fp8 && twin ? s + (tlay && s.rfind("rrl_blk", 0) == 0 ? "f8t" + fxs(s + "f8t") : "f8") : s;
    }

    std::string hmk() const {
        return kname("rrl_blk64_2") + "h" + opt_hm_sfx;
    }

    // Load a kernel into c.k with the requested subgroup size (32 or 64) and return a stable pointer to it.
    const Kernel* load_k(OsrContext& c, const std::string& n, uint32_t subgroup) {
        auto it = c.k.find(n);
        if (it != c.k.end()) return &it->second;
        Kernel& x = c.k[n] = c.gpu->load(osr::u8::text(c.spv / osr::u8::path(n + ".spv")), subgroup);
        if (!x.compiler.empty()) c.log("kernel %s: %s", n.c_str(), x.compiler.c_str());
        return &x;
    }

    // Indexed strictly by adapter LUID; invalidated & re-probed on device recreation or driver/compiler identity change.
    bool tlay_probe(OsrContext& c) {
        const uint64_t luid_key = luid_to_u64(c.gpu->d3d()->GetAdapterLuid());
        const uint64_t dev_tok = c.gpu->vk() ? 0 : device_identity_token(c.gpu->d3d());
        const std::wstring drv_key = c.gpu->cache_dir();
        const std::string probe_path = osr::u8::text(c.spv / L"rrl_tlay_probe.spv");
        const std::string vk_id = c.vkc ? (std::to_string(c.vkc->driver_version) + "|" + c.vkc->driver_info) : std::string();
        const std::string comp_id = osr::u8::text(c.spv) + "|" + spv_file_stamp(probe_path) + "|" + env_str("OSR_ACO");

        if (dev_tok != 0) {
            std::lock_guard<std::mutex> lk(g_tlay_m);
            auto it = g_tlay_cache.find(luid_key);
            const bool vk_ok = it != g_tlay_cache.end() &&
                               (vk_id.empty() || it->second.vk_driver_id.empty() || it->second.vk_driver_id == vk_id);
            if (it != g_tlay_cache.end() && it->second.dev_token == dev_tok &&
                it->second.driver_cache_key == drv_key && it->second.compiler_id == comp_id && vk_ok) {
                c.log("tlay_probe: cached -> %d (luid=0x%016llx)", int(it->second.result), (unsigned long long)luid_key);
                return it->second.result;
            }
        }

        const Kernel* kp = nullptr;
        try {
            kp = &c.K("rrl_tlay_probe");
        } catch (const std::exception& x) {
            c.log("rrl_tlay_probe: %s", x.what());
            return false;
        }
        const std::string post_vk_id = c.vkc ? (std::to_string(c.vkc->driver_version) + "|" + c.vkc->driver_info) : vk_id;

        std::vector<uint32_t> o(2064, 0xFFFFFFFFu);
        Buffer b = c.gpu->create(4 * o.size());
        bool ok = true;
        try {
            c.gpu->upload(b, o.data(), 4 * o.size());
            PC pc;
            pc.a(b);
            c.gpu->begin_own();
            c.gpu->dispatch(*kp, pc.b, pc.n, 1, 1, 1);
            c.gpu->submit_own();
            c.gpu->download(b, o.data(), 4 * o.size());
        } catch (...) {
            c.gpu->destroy(b);
            throw;
        }
        c.gpu->destroy(b);
        g_tlay_probe_runs.fetch_add(1, std::memory_order_relaxed);

        for (uint32_t t = 0; t < 7 && ok; ++t) {
            if (o[2048 + t] != 8) {
                ok = false;
                break;
            }
            for (uint32_t l = 0; l < 32 && ok; ++l)
                for (uint32_t i = 0; i < 8; ++i) {
                    const uint32_t r = 8 * (l / 16) + i, col = l % 16;
                    if (o[256 * t + 8 * l + i] != (t < 3 ? 16 * r + col : 16 * col + r)) {
                        ok = false;
                        break;
                    }
                }
        }
        if (dev_tok != 0) {
            std::lock_guard<std::mutex> lk(g_tlay_m);
            g_tlay_cache[luid_key] = TlayCacheEntry{dev_tok, drv_key, comp_id, post_vk_id, ok};
        }
        c.log("tlay_probe: executed -> %d (luid=0x%016llx)", int(ok), (unsigned long long)luid_key);
        return ok;
    }

    void prepare_and_upload_weights(OsrContext& c, RrlSharedWeights& dst) {
        std::vector<D3dGpu::UploadItem> batch;
        // Keep CPU staging vectors alive until upload_batch() completes.
        std::vector<uint8_t> w8, wp, wt, hu8, wt16;
        std::vector<float> w32, bf, bu;
        std::vector<uint16_t> hu16;

        auto stage = [&](Buffer& out_b, const void* src, uint64_t bytes) {
            out_b = c.gpu->create(bytes);
            batch.push_back({out_b, src, bytes, 0});
        };

        stage(dst.wb, blob.bytes.data(), blob.bytes.size());

        auto build_wb32 = [&]() {
            w32.resize(blob.bytes.size() / 2);
            for (size_t i = 0; i < w32.size(); ++i)
                w32[i] = h2f(uint16_t(blob.bytes[2 * i] | (blob.bytes[2 * i + 1] << 8)));
            stage(dst.wb32, w32.data(), 4 * w32.size());
        };
        auto build_bu32 = [&]() {
            bu.clear();
            for (const char* st : {"dec2", "dec1", "dec0"}) {
                const uint32_t o = blob.at(std::string(st) + ".bu"), n = 4 * (st[3] == '2' ? 96 : st[3] == '1' ? 64 : 32);
                for (uint32_t i = 0; i < n; ++i)
                    bu.push_back(h2f(uint16_t(blob.bytes[o + 2 * i] | (blob.bytes[o + 2 * i + 1] << 8))));
            }
            stage(dst.bu32, bu.data(), 4 * bu.size());
        };

        if (fp8) {
            w8.assign((blob.bytes.size() / 2 + 255) & ~size_t(255), 0);
            for (size_t i = 0; i < blob.bytes.size() / 2; ++i)
                w8[i] = e4m3_code(uint16_t(blob.bytes[2 * i] | (blob.bytes[2 * i + 1] << 8)));
            stage(dst.wb8, w8.data(), w8.size());
            build_wb32();

            wp.resize(w8.size());
            for (size_t c0 = 0; c0 + 32 <= w8.size(); c0 += 32)
                for (size_t i = 0; i < 32; ++i)
                    wp[c0 + i] = w8[c0 + ((i >> 3) == 1 ? i + 8 : (i >> 3) == 2 ? i - 8 : i)];
            if (P == 1) stage(dst.wb8p, wp.data(), wp.size());

            wt = wp;
            auto tile = [&](const std::string& name, uint32_t rows, uint32_t K) {
                const size_t m = blob.at(name) / 2;
                for (uint32_t r = 0; r < rows; ++r)
                    for (uint32_t k = 0; k < K; ++k)
                        wt[m + (size_t(r / 16) * (K / 32) + k / 32) * 512 + ((r % 16) + 16 * ((k % 32) / 16)) * 16 + k % 16] =
                            wp[m + size_t(r) * K + k];
            };
            for (const char* s : {"enc1", "enc2", "tube0", "tube1", "tube2", "tube3", "tube4", "tube5", "dec2", "dec1"}) {
                const uint32_t C = s[0] == 't' ? 128 : s[3] == '2' ? 96 : 64, X = C <= 64 ? 64 : 128, HID = 4 * C;
                const std::string n = s;
                tile(n + ".wqv", 2 * X, C), tile(n + ".wo", C, X), tile(n + ".w1", HID, C), tile(n + ".w2", C, HID);
            }
            tile("enc0.wm", 64, 128), tile("enc1.wm", 96, 256), tile("enc2.wm", 128, 384);
            if (P == 2) tile("enc0.wm80", 64, 96);
            stage(dst.wb8t, wt.data(), wt.size());

            if (P == 1) {
                bf.assign(2048, 0.0f);
                auto put = [&](size_t at, uint32_t byte_off, uint32_t n) {
                    for (uint32_t i = 0; i < n; ++i)
                        bf[at + i] = h2f(uint16_t(blob.bytes[byte_off + 2 * i] | (blob.bytes[byte_off + 2 * i + 1] << 8)));
                };
                for (size_t s = 0; s < 2; ++s) {
                    const std::string st = s ? "dec0" : "enc0";
                    put(1024 * s, blob.at(st + ".pb"), 512), put(1024 * s + 512, blob.at(st + ".b1"), 128);
                }
                put(640, blob.at("enc0.we1") + 2 * 1024, 32), put(672, blob.at("enc0.we1") + 2 * (1024 + 64 + 1024), 32);
                stage(dst.bf32, bf.data(), 4 * bf.size());
            }
            build_bu32();

            if (hm) {
                hu8.assign(10240 + 4 * 80, 0);
                const uint32_t wu = blob.at("dec0.wu") / 2, buo = blob.at("dec0.bu");
                std::vector<float> hb(80, 0.0f);
                for (uint32_t T = 0; T < 5; ++T)
                    for (uint32_t h = 0; h < 2; ++h)
                        for (uint32_t r = 0; r < 8; ++r) {
                            const uint32_t sl = 8 * T + r, row = 16 * T + 8 * h + r;
                            if (sl >= 34) continue;
                            const uint32_t o = 32 * (2 * h + sl / 17) + sl % 17;
                            hb[row] = h2f(uint16_t(blob.bytes[buo + 2 * o] | (blob.bytes[buo + 2 * o + 1] << 8)));
                            for (uint32_t b = 0; b < 64; ++b) {
                                const uint32_t pl = b / 32, q = b % 32 / 4, e = b % 4;
                                const uint32_t ch = 32 * pl + 16 * (e >> 1) + 8 * (q >> 2) + 2 * (q & 3) + (e & 1);
                                auto at = [](uint32_t k) { const uint32_t i = k % 32; return k - i + ((i >> 3) == 1 ? i + 8 : (i >> 3) == 2 ? i - 8 : i); };
                                for (uint32_t k = 0; k < 64; ++k) {
                                    if (at(k) == ch) hu8[row * 64 + k] = w8[wu + o * 64 + b];
                                    if (at(k) == b) hu8[5120 + row * 64 + k] = w8[wu + o * 64 + b];
                                }
                            }
                        }
                memcpy(hu8.data() + 10240, hb.data(), 4 * 80);
                stage(dst.hu, hu8.data(), hu8.size());
            }
        } else if (h8) {
            build_wb32();
            build_bu32();
            wt16 = blob.bytes;
            auto tile = [&](const std::string& name, uint32_t rows, uint32_t K) {
                const size_t m = blob.at(name);
                if (m % 16) throw std::runtime_error("RRLite: " + name + " not 16-byte aligned");
                for (uint32_t r = 0; r < rows; ++r)
                    for (uint32_t k = 0; k < K; ++k) {
                        const size_t d = m + 2 * ((size_t(r / 16) * (K / 16) + k / 16) * 256 + (r % 16) * 16 + k % 16), s = m + 2 * (size_t(r) * K + k);
                        wt16[d] = blob.bytes[s], wt16[d + 1] = blob.bytes[s + 1];
                    }
            };
            for (const char* s : {"enc1", "enc2", "tube0", "tube1", "tube2", "tube3", "tube4", "tube5", "dec2", "dec1"}) {
                const uint32_t C = s[0] == 't' ? 128 : s[3] == '2' ? 96 : 64, X = C <= 64 ? 64 : 128, HID = 4 * C;
                const std::string n = s;
                tile(n + ".wqv", 2 * X, C), tile(n + ".wo", C, X), tile(n + ".w1", HID, C), tile(n + ".w2", C, HID);
            }
            tile("enc0.wm", 64, 128), tile("enc1.wm", 96, 256), tile("enc2.wm", 128, 384);
            if (P == 2) tile("enc0.wm80", 64, 96);
            stage(dst.wb16t, wt16.data(), wt16.size());

            if (hm) {
                hu16.assign(5120 + 2 * 80, 0);
                const uint32_t wu = blob.at("dec0.wu"), buo = blob.at("dec0.bu");
                std::vector<float> hb(80, 0.0f);
                auto half = [&](uint32_t byte) { return uint16_t(blob.bytes[byte] | (blob.bytes[byte + 1] << 8)); };
                for (uint32_t T = 0; T < 5; ++T)
                    for (uint32_t h = 0; h < 2; ++h)
                        for (uint32_t r = 0; r < 8; ++r) {
                            const uint32_t sl = 8 * T + r, row = 16 * T + 8 * h + r;
                            if (sl >= 34) continue;
                            const uint32_t o = 32 * (2 * h + sl / 17) + sl % 17;
                            hb[row] = h2f(half(buo + 2 * o));
                            for (uint32_t b = 0; b < 64; ++b) {
                                const uint32_t pl = b / 32, q = b % 32 / 4, e = b % 4;
                                hu16[row * 64 + 32 * pl + 16 * (e >> 1) + 8 * (q >> 2) + 2 * (q & 3) + (e & 1)] = half(wu + 2 * (o * 64 + b));
                            }
                        }
                memcpy(hu16.data() + 5120, hb.data(), 4 * 80);
                stage(dst.hu, hu16.data(), 2 * hu16.size());
            }
        }

        stage(dst.noise, blob.noise.data(), 4096);
        // Single coalesced staging allocation + CopyBufferRegion batch + single submit_own()!
        c.gpu->upload_batch(batch);
        c.log("RRLite weights uploaded in 1 coalesced batch (%zu buffers)", batch.size());
    }

    void add_block_node(OsrContext& c, const char* kern, uint64_t src_addr, uint64_t skip_addr, uint64_t dst_addr,
                        uint8_t sh, bool enc, const std::string& st, bool slot_dst, const char* mst = nullptr) {
        if (skip_sub(kern)) return;
        const bool up = P == 1 && st == "dec0";
        const bool hd = hm && st == "dec1";
        std::string kn = hd ? hmk()
                            : mst ? std::string(kern) + (P == 1 && strstr(kern, "blk64") ? "m32" : "m") + (h8 ? "h8t" : "f8t") +
                                        fxs(std::string(kern) + "mf8t") + (feat8 && !strcmp(mst, "enc0") && P == 2 ? "e8" : "")
                                  : kname(kern);
        const bool k80 = mst && P == 2 && std::string(mst) == "enc0" && kn.find("txf") != std::string::npos && !opt_no_k80;
        if (feat8 && P == 1 && st == "enc0") kn += "e8";
        if (!opt_c32_sfx.empty() && kn.find("rrl_blk32") == 0 && kn.find("txf") != std::string::npos) kn += opt_c32_sfx;
        const bool x32 = strstr(kern, "blk32") && kn.find("txf") != std::string::npos;

        NetNode nd{};
        nd.kind = NetNode::Block;
        nd.k = load_k(c, kn, 32);
        nd.a0 = src_addr;
        nd.a1 = skip_addr;
        nd.a2 = dst_addr;
        nd.a3 = ba.wb;
        nd.r_src = res_for_addr(src_addr);
        nd.r_skip = res_for_addr(skip_addr);
        nd.r_dst = slot_dst ? nullptr : res_for_addr(dst_addr);
        nd.i0 = int32_t(blob.at(st + ".g1"));
        nd.i1 = st == "enc0" ? int32_t(blob.at("enc0.we1"))
                             : up ? int32_t(blob.at("dec0.wu"))
                                  : mst ? int32_t(blob.at(std::string(mst) + (k80 ? ".wm80" : ".wm"))) : 0;
        nd.i2 = up ? int32_t(blob.at("dec0.bu")) : mst ? int32_t(blob.at(std::string(mst) + ".bm")) : 20;
        nd.aux[nd.aux_n++] = hd ? ba.hu : fp8 ? ba.wb8 : 0;
        if (P == 1 && fp8 && (st == "enc0" || st == "dec0")) {
            nd.aux[nd.aux_n++] = ba.bf32 + (st == "dec0" ? 4096 : 0);
            if (x32) {
                nd.aux[nd.aux_n++] = ba.wb32;
                nd.aux[nd.aux_n++] = ba.wb8p;
            }
        } else if (P == 1 && h8 && (st == "enc0" || st == "dec0")) {
            if (x32) {
                nd.aux[nd.aux_n++] = 0;
                nd.aux[nd.aux_n++] = ba.wb32;
                nd.aux[nd.aux_n++] = 0;
            }
        } else if (fp8) {
            nd.aux[nd.aux_n++] = ba.wb32;
            nd.aux[nd.aux_n++] = strstr(kern, "blk32") ? ba.wb8p : ba.wb8t;
        } else if (h8) {
            nd.aux[nd.aux_n++] = ba.wb32;
            nd.aux[nd.aux_n++] = ba.wb16t;
        }
        nd.sh_in = sh;
        nd.enc = enc;
        nd.slot_dst = slot_dst;
        uint32_t wpg = strstr(kern, "blk64") || strstr(kern, "blk96") || (x32 && st == "enc0")
                           ? 1u
                           : strstr(kern, "blk128") ? (fp8 || kn.find("h8t") != std::string::npos ? 4u : 2u) : 4u;
        if (opt_t1 && strstr(kern, "blk128") && !mst) wpg = 1u;
        const uint32_t nw = (wpg == 1 || x32) && kn.find("txf") != std::string::npos && (x32 || kn.find("h8t") == std::string::npos) ? 2u : 1u;
        nd.wpg = uint8_t(wpg);
        nd.nw = uint8_t(nw);
        nd.ks_mode = wpg == 4 && opt_ks && strstr(kern, "blk128") && kn.find("txf") != std::string::npos;
        net_nodes.push_back(nd);
    }

    void add_fc_node(OsrContext& c, const char* kern, int kind, uint64_t src_addr, uint64_t dst_addr,
                     uint8_t sh_in, uint8_t sh_out, bool in_plus2, const std::string& wk, const std::string& bk) {
        if (skip_sub(kern)) return;
        const std::string kn = kname(kern);
        const bool b32 = kn.size() > 3 && kn.compare(kn.size() - 2, 2, "8x") == 0;
        NetNode nd{};
        nd.kind = NetNode::Fc;
        nd.k = load_k(c, kn, 32);
        nd.a0 = src_addr;
        nd.a1 = dst_addr;
        nd.a2 = b32 ? ba.bu32 : ba.wb;
        nd.r_src = res_for_addr(src_addr);
        nd.r_dst = res_for_addr(dst_addr);
        nd.aux[0] = fp8 ? ba.wb8 : h8 ? ba.wb : 0;
        nd.aux_n = 1;
        nd.i0 = int32_t(blob.at(wk));
        nd.i1 = b32 ? bu_off.at(bk) : int32_t(blob.at(bk));
        nd.i2 = int32_t(kind);
        nd.sh_in = sh_in;
        nd.sh_out = sh_out;
        nd.in_plus2 = in_plus2;
        nd.b32 = b32;
        net_nodes.push_back(nd);
    }

    static uint32_t need_axis(uint32_t r, uint32_t n) {
        const uint32_t s = al32(r) / n;
        return (r + s - 1) / s;
    }

    // Pure integer rebuild of per-parity U-Net dispatch plans (zero getenv, zero std::string, zero std::map).
    void rebuild_plan(uint32_t rw, uint32_t rh) {
        const uint32_t Wn = al32(rw), Hn = al32(rh);
        for (int parity = 0; parity < 2; ++parity) {
            auto& plan = net_plan[parity];
            plan.clear();
            plan.reserve(net_nodes.size());
            const bool odd = parity != 0;
            for (const NetNode& nd : net_nodes) {
                RrlStep st{};
                st.k = nd.k;
                if (nd.kind == NetNode::Block) {
                    const uint32_t w = Wn >> nd.sh_in, h = Hn >> nd.sh_in;
                    const int sx = nd.enc ? (odd ? 0 : 2) : (odd ? 2 : 0), sy = nd.enc ? 2 : 0;
                    uint32_t nwx = (w + sx + 3) / 4, nwy = (h + sy + 3) / 4;
                    if ((fp8 || h8) && !nd.enc) {
                        const uint32_t nx_need = need_axis(rw, w), ny_need = need_axis(rh, h);
                        nwx = std::min(nwx, (nx_need + sx + 3) / 4);
                        nwy = std::min(nwy, ny_need / 4 + (ny_need % 4 != 0));
                    }
                    st.pc.a(nd.a0).a(nd.a1).a(nd.a2).a(nd.a3);
                    st.pc.i(int32_t(w)).i(int32_t(h)).i(sx).i(sy).i(nd.i0).i(nd.i1).i(nd.i2);
                    for (uint8_t j = 0; j < nd.aux_n; ++j) st.pc.a(nd.aux[j]);
                    if (nd.ks_mode) st.gx = gdiv(nwx, 2), st.gy = nwy;
                    else if (nd.wpg == 4) st.gx = gdiv(nwx, 2u * nd.nw), st.gy = gdiv(nwy, 2);
                    else st.gx = gdiv(nwx, uint32_t(nd.wpg) * nd.nw), st.gy = nwy;
                    st.slot_pc_off = nd.slot_dst ? int8_t(16) : int8_t(-1);
                    if (nd.r_src) st.reads[st.nreads++] = nd.r_src;
                    if (nd.r_skip) st.reads[st.nreads++] = nd.r_skip;
                    if (nd.slot_dst) {
                        if (P == 2) st.reads[st.nreads++] = br.hidp;
                        st.writes[st.nwrites++] = br.aniso;
                        st.writes[st.nwrites++] = br.ajab;
                        st.writes[st.nwrites++] = br.mvec;
                        st.writes[st.nwrites++] = br.hid[parity];
                    } else if (nd.r_dst) {
                        st.writes[st.nwrites++] = nd.r_dst;
                    }
                } else if (nd.kind == NetNode::Fc) {
                    const uint32_t iw = (Wn >> nd.sh_in) + (nd.in_plus2 ? 2u : 0u);
                    const uint32_t ih = (Hn >> nd.sh_in) + (nd.in_plus2 ? 2u : 0u);
                    const uint32_t ow_ = Wn >> nd.sh_out, oh_ = Hn >> nd.sh_out;
                    const uint32_t nx = nd.i2 == 3 ? iw : ow_;
                    const uint32_t ny = nd.i2 == 3 ? (fp8 || h8 ? need_axis(rh, ih) : ih) : oh_;
                    st.pc.a(nd.a0).a(nd.a1).a(nd.a2).i(int32_t(iw)).i(int32_t(ih)).i(int32_t(ow_)).i(int32_t(oh_)).i(nd.i0).i(nd.i1).i(20);
                    st.pc.a(nd.aux[0]);
                    st.gx = gdiv(nx, nd.b32 ? 32u : 16u);
                    st.gy = gdiv(ny, 2u);
                    if (nd.r_src) st.reads[st.nreads++] = nd.r_src;
                    if (nd.r_dst) st.writes[st.nwrites++] = nd.r_dst;
                } else if (nd.kind == NetNode::Head1u) {
                    st.pc.a(0).a(nd.a0).a(nd.a1).a(nd.a2).i(nd.i0).i(nd.i1);
                    st.gx = gdiv(rw, 16u);
                    st.gy = gdiv(rh, 16u);
                    st.slot_pc_off = 0;
                    if (br.d1) st.reads[st.nreads++] = br.d1;
                    if (P == 2) st.reads[st.nreads++] = br.hidp;
                    st.writes[st.nwrites++] = br.aniso;
                    st.writes[st.nwrites++] = br.ajab;
                    st.writes[st.nwrites++] = br.mvec;
                    st.writes[st.nwrites++] = br.hid[parity];
                } else {   // Head1
                    st.pc.a(0);
                    st.gx = gdiv(rw, 16u);
                    st.gy = gdiv(rh, 16u);
                    st.slot_pc_off = 0;
                    if (br.u0) st.reads[st.nreads++] = br.u0;
                    if (P == 2) st.reads[st.nreads++] = br.hidp;
                    st.writes[st.nwrites++] = br.aniso;
                    st.writes[st.nwrites++] = br.ajab;
                    st.writes[st.nwrites++] = br.mvec;
                    st.writes[st.nwrites++] = br.hid[parity];
                }
                plan.push_back(st);
            }
        }
        plan_rw = rw;
        plan_rh = rh;
    }

    void create(OsrContext& c, const std::wstring& dlss) override {
        // Resolve all process env flags ONCE here (zero getenv() in evaluate()).
        opt_drs_reset = env_flag_on("OSR_RRL_DRS_RESET");
        opt_no_k80 = env_flag_on("OSR_RRL_NO_K80");
        opt_t1 = env_flag_on("OSR_RRL_T1");
        opt_ks = env_flag_on("OSR_RRL_KS");
        opt_wave32 = env_flag_on("OSR_RRL_WAVE32");
        opt_wave64_all = env_flag_on("OSR_RRL_WAVE64_ALL");
        opt_no_c32x = env_flag_on("OSR_RRL_NO_C32X");
        opt_no_texhist = env_flag_on("OSR_RRL_NO_TEXHIST");
        opt_skip = env_str("OSR_RRL_SKIP");
        opt_fastonly = env_str("OSR_RRL_FASTONLY");
        opt_hm_sfx = env_str("OSR_RRL_HM_SFX");
        opt_c32_sfx = env_str("OSR_RRL_C32_SFX");

        std::string wl;
        load_rrl_blob(dlss, P, blob, wl, c.cache_root);
        c.log("%s", wl.c_str());
        c.weights_by_content = blob.by_content;
        if (const char* dd = getenv("OSR_DEBUG_DUMP")) {
            FILE* f = _wfopen((std::filesystem::path(dd) / (P == 1 ? L"blob_L.bin" : L"blob_M.bin")).c_str(), L"wb");
            if (f) fwrite(blob.bytes.data(), 1, blob.bytes.size(), f), fclose(f);
        }
        const uint32_t Wn = al32(c.mw), Hn = al32(c.mh);
        c.nw = Wn, c.nh = Hn;
        Wi = (3 * c.ow + 1) / 2, Hi = (3 * c.oh + 1) / 2, Wd = (Wi + 1) / 2, Hd = (Hi + 1) / 2;
        const uint64_t R = uint64_t(c.mw) * c.mh, N = uint64_t(Wn) * Hn, I = uint64_t(Wi) * Hi;

        // Step 1 (Rev 5 §5.3): Resolve HDR/LDR, capability probes (fp8 -> tlay_probe -> fx/h8/hm/l8/featx/feat8),
        // and upload immutable weights before allocating history resources.
        is_ldr = !(c.flags & OSR_CREATE_HDR);
        ldr = is_ldr ? "_ldr" : "";
        fp8 = !c.rdna3 && !c.rdna2 && !env_flag_on("OSR_NO_FP8") &&
              (c.gpu->vk() ? c.gpu->vk_fp8() : c.vkc ? c.vkc->fp8
                     : c.gpu->elf_cached(osr::u8::text(c.spv / L"rrl_tlay_probe.spv"), 32) ||
                           c.gpu->elf_cached(osr::u8::text(c.spv / L"rrl_blk64_0f8.spv"), 32) ||
                           c.gpu->elf_cached(osr::u8::text(c.spv / L"rrl_blk64_0mf8t.spv"), 32) ||
                           c.gpu->elf_cached(osr::u8::text(c.spv / L"rrl_blk64_0mf8txf.spv"), 32) ||
                           c.gpu->elf_cached(osr::u8::text(c.spv / L"rrl_blk64_0m32f8txf.spv"), 32) ||
                           c.gpu->compiler().fp8);

        const bool fast_opt = (c.options & OSR_OPTION_GIVEN) ? (c.options & OSR_OPTION_FAST) != 0
                                                             : env_flag_on("OSR_RRL_FAST");
        const bool exact_opt = env_flag_on("OSR_RRL_EXACT");
        const bool clamp_opt = env_flag_on("OSR_RRL_CLAMP");
        const bool no_hm_opt = env_flag_on("OSR_RRL_NO_HM");

        if (fp8) {
            const bool off = env_flag_on("OSR_RRL_NO_TLAY");
            tlay = !off && tlay_probe(c);
            fx = !tlay || exact_opt ? "" : fast_opt ? "xf" : "x";
            nocl = fx == "xf" && bounded() && !clamp_opt;
            nocl32 = P == 1 && fx == "xf" && bounded_st({"enc0", "dec0"}) && !clamp_opt;
            if (P == 1 && fx == "xf") {
                for (const char* k : {"enc0.g1", "dec0.g1", "enc0.we1", "dec0.wu"})
                    if (blob.at(k) / 2 % 32) throw std::runtime_error(std::string("RRLite: ") + k + " not 32-element aligned");
                c.log("RRLite L C=32 fast blocks: %s", nocl32 ? "E4M3 conversions without the clamp" : "clamped E4M3 conversions");
            }
            hm = P == 2 && fx == "xf" && fxs("rrl_head1u") == "xf" && fxs("rrl_blk64_2f8t").rfind("xf", 0) == 0 && !no_hm_opt;
            if (fx == "xf") c.log("RRLite fast blocks: %s", nocl ? "E4M3 conversions without the clamp (blob bounds < 448)" : "clamped E4M3 conversions");
            if (tlay) c.log("RRLite blocks: %s", fx == "xf" ? "fast profile" : fx == "x" ? "standard" : "exact");
            c.log("RRLite FP8 blocks: %s", tlay ? "transposed tiles (rrl_blk*f8t, element order checked)"
                                                : off ? "row tiles (OSR_RRL_NO_TLAY)" : "row tiles (cooperative matrix element order not the expected one)");
        }
        h8 = (c.rdna3 && fast_opt && !exact_opt) || c.rdna2;
        if (h8) {
            if (c.rdna2) {
                if (!fast_opt || exact_opt) c.log("RX 6000: L / M run the fast profile only");
                for (const char* k : {"enc0.g1", "dec0.g1", "enc0.we1", "dec0.wu", "dec1.wu", "dec2.wu"})
                    if (blob.off.count(k) && blob.at(k) % 16) throw std::runtime_error(std::string("RRLite: ") + k + " not 16-byte aligned");
            }
            fx = "xf";
            nocl = bounded() && !clamp_opt;
            nocl32 = P == 1 && bounded_st({"enc0", "dec0"}) && !clamp_opt;
            hm = P == 2 && fxs("rrl_head1u") == "xf" && fxs("rrl_blk64_2f8t").rfind("xf", 0) == 0 && !no_hm_opt;
            c.log("RRLite RDNA3 fast blocks (E4M3 values as f16): %s", nocl ? "conversions without the clamp (blob bounds < 448)" : "clamped conversions");
        }
        if (fp8 || h8) {
            // Deterministic byte offsets inside bu32 (computed regardless of SharedWeights cache hit).
            int off = 0;
            for (const char* st : {"dec2", "dec1", "dec0"}) {
                const int n = 4 * (st[3] == '2' ? 96 : st[3] == '1' ? 64 : 32);
                bu_off[std::string(st) + ".bu"] = off;
                off += 4 * n;
            }
        }

        // Acquire or upload immutable GPU weights, isolated by (device + instance token, preset, layout flags, content SHA-256).
        const uint64_t dev_tok = c.gpu->vk() ? 0 : device_identity_token(c.gpu->d3d());
        if (dev_tok != 0) {
            uint8_t combined[64];
            const auto d1 = sha256_bytes(blob.bytes.data(), blob.bytes.size());
            const auto d2 = sha256_bytes(blob.noise.data(), blob.noise.size() * sizeof(uint16_t));
            memcpy(combined, d1.data(), 32);
            memcpy(combined + 32, d2.data(), 32);
            const uint32_t vflags = (c.rdna3 ? 1u : 0u) | (fp8 ? 2u : 0u) | (h8 ? 4u : 0u) | (hm ? 8u : 0u);
            sw_key = SharedWeightKey{c.gpu->d3d(), dev_tok, preset(), vflags,
                                     uint64_t(blob.bytes.size()) + uint64_t(blob.noise.size() * sizeof(uint16_t)),
                                     sha256_bytes(combined, sizeof combined)};
            std::lock_guard<std::mutex> l(g_rrl_sw_m);
            RrlSharedWeights& s = g_rrl_sw[sw_key];
            if (!s.refs) {
                try {
                    prepare_and_upload_weights(c, s);
                } catch (...) {
                    destroy_weight_set(*c.gpu, s);
                    g_rrl_sw.erase(sw_key);
                    throw;
                }
            } else {
                c.log("RRLite weights: shared cache hit (0 uploads)");
            }
            ++s.refs;
            weights_shared = true;
            wbufs = s;
        } else {
            try {
                prepare_and_upload_weights(c, wbufs);
            } catch (...) {
                destroy_weight_set(*c.gpu, wbufs);
                throw;
            }
        }

        // Step 2 (Rev 5 §5.3): Resolve history filter & Texture2D + HW sampler policy BEFORE allocating the 6 history resources.
        char hist_env[8] = {};
        const bool hist = (c.options & OSR_OPTION_GIVEN) ? (c.options & OSR_OPTION_HISTORY_TEX) != 0
                                                        : GetEnvironmentVariableA("OSR_RRL_TEX", hist_env, sizeof hist_env) && hist_env[0] == '1';
        {
            char v[8] = {};
            const bool earlier = (c.options & OSR_OPTION_GIVEN) ? (c.options & OSR_OPTION_FILTER_FAST) != 0
                                                                : GetEnvironmentVariableA("OSR_RRL_FILTER", v, sizeof v) && v[0] == '0';
            blf = earlier ? "_b0" : "";
            use_tex_hist = hist && !c.rdna3 && !c.rdna2 && c.tex_hist_ok && !opt_no_texhist && earlier;
            c.log("history filter: %s%s", blf.empty() ? "RTX (measured)" : "fast (earlier guess)",
                  use_tex_hist ? ", history in textures (hardware sampler)" : "");
        }
        l8 = fp8 && !env_flag_on("OSR_RRL_NOFP8") ? "_f8" : "";
        if (P == 1) c.log("L C=32 kernels: %s E4M3 conversions", l8.empty() ? "integer" : "native");
        featx = fx == "xf" ? "x" : "";
        feat8 = fp8 && tlay && !h8 && fx == "xf" && !is_ldr && !env_flag_on("OSR_RRL_NO_FEAT8") &&
                (P == 2 ? fxs("rrl_blk64_0mf8t").rfind("xf", 0) == 0 : kname("rrl_blk32_1").find("txf") != std::string::npos);
        if (feat8) c.log("features as E4M3 codes (24 bytes per point)");
        // Gate Texture2D + HW linear sampler strictly to fast history filter (_b0);
        // HistoryFilter=1 (blf.empty()) preserves the exact RTX measured software filter.

        // Step 3 (Rev 5 §5.3): Activations + mutually exclusive allocation of the 6 migrated history resources
        // (ih0/ih1, dsh, mvd0/mvd1, mvn): either swizzled Texture2D OR linear buffers — never both!
        if (P == 1) c.mk("e0", N * 32);
        if (!tlay && !h8) c.mk("p0", N / 4 * 64), c.mk("p1", N / 16 * 96), c.mk("p2", N / 64 * 128);
        c.mk("e1", N / 4 * 64), c.mk("e2", N / 16 * 96);
        c.mk("tA", N / 64 * 128), c.mk("tB", N / 64 * 128), c.mk("u2", N / 16 * 96), c.mk("d2", N / 16 * 96), c.mk("u1", N / 4 * 64);
        if (!hm) c.mk("d1", N / 4 * 64);
        if (P == 2 && !fp8) c.mk("u0", N * 32);
        c.mk("feat", uint64_t(Wn + 2) * (Hn + 2) * 20 * 2);
        // Frame state (always linear buffers)
        c.mk("expo2", 256), c.mk("lum", 4 * (gdiv(960 * 540, 512) + 16));
        for (const char* n : {"mve", "hid0", "hid1", "ajab", "mvec"}) c.mk(n, R * 4);
        for (const char* n : {"hidp", "aniso"}) c.mk(n, R * 8);
        c.mk("ohr", I * 4);
        if (use_tex_hist) {
            tex_ih[0] = c.gpu->create_tex2d(Wi, Hi, DXGI_FORMAT_R16G16B16A16_FLOAT);
            tex_ih[1] = c.gpu->create_tex2d(Wi, Hi, DXGI_FORMAT_R16G16B16A16_FLOAT);
            tex_dsh = c.gpu->create_tex2d(Wd, Hd, DXGI_FORMAT_R10G10B10A2_UNORM);
            tex_mvd[0] = c.gpu->create_tex2d(c.mw, c.mh, DXGI_FORMAT_R16G16_FLOAT);
            tex_mvd[1] = c.gpu->create_tex2d(c.mw, c.mh, DXGI_FORMAT_R16G16_FLOAT);
            tex_mvn = c.gpu->create_tex2d(c.mw, c.mh, DXGI_FORMAT_R16G16_FLOAT);
        } else {
            for (const char* n : {"mvd0", "mvd1", "mvn"}) c.mk(n, R * 4);
            c.mk("dsh", uint64_t(Wd) * Hd * 4), c.mk("ih0", I * 8), c.mk("ih1", I * 8);
        }

        // Step 4 (Rev 5 §5.3): Cache all GPU virtual addresses & ID3D12Resource* handles up front
        // (zero std::map lookups in evaluate(), using addr_opt/res_opt for all 6 mutually exclusive history resources).
        auto addr_opt = [&](const char* n) -> uint64_t {
            auto it = c.b.find(n);
            return it != c.b.end() ? it->second.addr : 0;
        };
        auto res_req = [&](const char* n) -> ID3D12Resource* {
            return static_cast<ID3D12Resource*>(c.B(n).res);
        };
        auto res_opt = [&](const char* n) -> ID3D12Resource* {
            auto it = c.b.find(n);
            return it != c.b.end() ? static_cast<ID3D12Resource*>(it->second.res) : nullptr;
        };
        ba.color = c.B("color").addr;   br.color = res_req("color");
        ba.depth = c.B("depth").addr;   br.depth = res_req("depth");
        ba.mv = c.B("mv").addr;         br.mv = res_req("mv");
        ba.noise = wbufs.noise.addr;
        ba.expo2 = c.B("expo2").addr;   br.expo2 = res_req("expo2");
        ba.lum = c.B("lum").addr;       br.lum = res_req("lum");
        ba.mvd[0] = addr_opt("mvd0");   br.mvd[0] = use_tex_hist ? static_cast<ID3D12Resource*>(tex_mvd[0].res) : res_opt("mvd0");
        ba.mvd[1] = addr_opt("mvd1");   br.mvd[1] = use_tex_hist ? static_cast<ID3D12Resource*>(tex_mvd[1].res) : res_opt("mvd1");
        ba.mve = c.B("mve").addr;       br.mve = res_req("mve");
        ba.mvn = addr_opt("mvn");       br.mvn = use_tex_hist ? static_cast<ID3D12Resource*>(tex_mvn.res) : res_opt("mvn");
        ba.dsh = addr_opt("dsh");       br.dsh = use_tex_hist ? static_cast<ID3D12Resource*>(tex_dsh.res) : res_opt("dsh");
        ba.hid[0] = c.B("hid0").addr;   br.hid[0] = res_req("hid0");
        ba.hid[1] = c.B("hid1").addr;   br.hid[1] = res_req("hid1");
        ba.feat = c.B("feat").addr;     br.feat = res_req("feat");
        ba.hidp = c.B("hidp").addr;     br.hidp = res_req("hidp");
        ba.u0 = addr_opt("u0");         br.u0 = res_opt("u0");
        ba.aniso = c.B("aniso").addr;   br.aniso = res_req("aniso");
        ba.ajab = c.B("ajab").addr;     br.ajab = res_req("ajab");
        ba.mvec = c.B("mvec").addr;     br.mvec = res_req("mvec");
        ba.ih[0] = addr_opt("ih0");     br.ih[0] = use_tex_hist ? static_cast<ID3D12Resource*>(tex_ih[0].res) : res_opt("ih0");
        ba.ih[1] = addr_opt("ih1");     br.ih[1] = use_tex_hist ? static_cast<ID3D12Resource*>(tex_ih[1].res) : res_opt("ih1");
        ba.ohr = c.B("ohr").addr;       br.ohr = res_req("ohr");
        ba.out = c.B("out").addr;       br.out = res_req("out");
        ba.e0 = addr_opt("e0");         br.e0 = res_opt("e0");
        ba.e1 = c.B("e1").addr;         br.e1 = res_req("e1");
        ba.e2 = c.B("e2").addr;         br.e2 = res_req("e2");
        ba.p0 = addr_opt("p0");         br.p0 = res_opt("p0");
        ba.p1 = addr_opt("p1");         br.p1 = res_opt("p1");
        ba.p2 = addr_opt("p2");         br.p2 = res_opt("p2");
        ba.tA = c.B("tA").addr;         br.tA = res_req("tA");
        ba.tB = c.B("tB").addr;         br.tB = res_req("tB");
        ba.u2 = c.B("u2").addr;         br.u2 = res_req("u2");
        ba.d2 = c.B("d2").addr;         br.d2 = res_req("d2");
        ba.u1 = c.B("u1").addr;         br.u1 = res_req("u1");
        ba.d1 = addr_opt("d1");         br.d1 = res_opt("d1");
        ba.wb = wbufs.wb.addr;
        ba.wb8 = wbufs.wb8.addr;
        ba.wb8p = wbufs.wb8p.addr;
        ba.wb8t = wbufs.wb8t.addr;
        ba.wb32 = wbufs.wb32.addr;
        ba.wb16t = wbufs.wb16t.addr;
        ba.bf32 = wbufs.bf32.addr;
        ba.bu32 = wbufs.bu32.addr;
        ba.hu = wbufs.hu.addr;

        // Step 5 (Rev 5 §5.3): Consistent kernel loading & explicit history-path logging.
        const uint32_t feat_sg = !opt_wave32 ? 64u : 32u;
        const uint32_t post_down_sg = (!opt_wave32 && (!c.rdna3 || opt_wave64_all)) ? 64u : 32u;
        const std::string feat_base = "rrl_feat" + ldr + (feat8 ? "_f8" : "") + blf + featx;
        const std::string post_base = std::string(P == 1 ? "rrl_post4" : "rrl_post3") + ldr + blf + featx;
        const std::string down_base = "rrl_down" + ldr + featx;
        if (use_tex_hist) {
            c.log("RRLite history: Texture2D + HW sampler (ih=RGBA16F %ux%u, dsh=R10G10B10A2 %ux%u, mv=RG16F %ux%u)",
                  Wi, Hi, Wd, Hd, c.mw, c.mh);
        } else {
            const char* why_fb = !hist           ? "disabled (opt-in)"
                                 : opt_no_texhist ? "OSR_RRL_NO_TEXHIST=1"
                                 : blf.empty()    ? "HistoryFilter=1 (RTX measured)"
                                 : !c.views_ok    ? "views disabled"
                                                  : "hw_sampler unavailable";
            c.log("RRLite history: buffer fallback (%s)", why_fb);
        }
        c.log("RRLite front/back: feat=%s%s(wave%u) post=%s%s(wave%u) down=%s(wave%u)",
              feat_base.c_str(), use_tex_hist ? "_tv/_tbv" : "", feat_sg,
              post_base.c_str(), use_tex_hist ? "_tv/_tbv" : "", post_down_sg,
              down_base.c_str(), post_down_sg);

        if (!is_ldr) k_expo[0] = load_k(c, "rrl_expo", 32);
        k_down[0] = load_k(c, down_base, post_down_sg);
        if (use_tex_hist) {
            k_feat[0] = load_k(c, feat_base + "_tbv", feat_sg);
            k_feat[1] = load_k(c, feat_base + "_tv", feat_sg);
            k_post[0] = load_k(c, post_base + "_tbv", post_down_sg);
            k_post[1] = load_k(c, post_base + "_tv", post_down_sg);
        } else {
            k_feat[0] = load_k(c, feat_base, feat_sg);
            k_post[0] = load_k(c, post_base, post_down_sg);
            if (c.views_ok) {
                k_feat[1] = load_k(c, feat_base + "_v", feat_sg);
                k_post[1] = load_k(c, post_base + "_v", post_down_sg);
            }
        }
        if (c.views_ok) {
            if (!is_ldr) k_expo[1] = load_k(c, "rrl_expo_v", 32);
            k_down[1] = load_k(c, down_base + "_i_v", post_down_sg);
            k_down[2] = load_k(c, down_base + "_v", post_down_sg);
            k_down[3] = load_k(c, down_base + "_io_v", post_down_sg);
        }
        skip_feat = skip_name("rrl_feat");
        skip_post = skip_name("rrl_post");
        skip_down = skip_name("rrl_down");

        // Build pre-resolved U-Net graph & compile all required network kernels ONCE here.
        net_nodes.clear();
        if (P == 1) add_block_node(c, "rrl_blk32_1", ba.feat, 0, ba.e0, 0, true, "enc0", false);
        if (tlay || h8) {
            add_block_node(c, "rrl_blk64_0", P == 1 ? ba.e0 : ba.feat, 0, ba.e1, 1, true, "enc1", false, "enc0");
            add_block_node(c, "rrl_blk96_0", ba.e1, 0, ba.e2, 2, true, "enc2", false, "enc1");
            add_block_node(c, "rrl_blk128_0", ba.e2, 0, ba.tA, 3, true, "tube0", false, "enc2");
        } else {
            if (P == 1) add_fc_node(c, "rrl_fc1_32_64", 1, ba.e0, ba.p0, 0, 1, false, "enc0.wm", "enc0.bm");
            else add_fc_node(c, "rrl_fc2_0_64", 2, ba.feat, ba.p0, 0, 1, true, "enc0.wm", "enc0.bm");
            add_block_node(c, "rrl_blk64_0", ba.p0, 0, ba.e1, 1, true, "enc1", false);
            add_fc_node(c, "rrl_fc1_64_96", 1, ba.e1, ba.p1, 1, 2, false, "enc1.wm", "enc1.bm");
            add_block_node(c, "rrl_blk96_0", ba.p1, 0, ba.e2, 2, true, "enc2", false);
            add_fc_node(c, "rrl_fc1_96_128", 1, ba.e2, ba.p2, 2, 3, false, "enc2.wm", "enc2.bm");
            add_block_node(c, "rrl_blk128_0", ba.p2, 0, ba.tA, 3, true, "tube0", false);
        }
        const uint64_t tsrc[6] = {ba.p2, ba.tA, ba.tB, ba.tA, ba.tB, ba.tA};
        const uint64_t tdst[6] = {ba.tA, ba.tB, ba.tA, ba.tB, ba.tA, ba.tB};
        for (int k = 1; k < 6; ++k)
            add_block_node(c, "rrl_blk128_0", tsrc[k], 0, tdst[k], 3, (k % 2) == 0, "tube" + std::to_string(k), false);
        add_fc_node(c, "rrl_fc3_128_96", 3, ba.tB, ba.u2, 3, 2, false, "dec2.wu", "dec2.bu");
        add_block_node(c, "rrl_blk96_2", ba.u2, ba.e2, ba.d2, 2, false, "dec2", false);
        add_fc_node(c, "rrl_fc3_96_64", 3, ba.d2, ba.u1, 2, 1, false, "dec1.wu", "dec1.bu");
        add_block_node(c, "rrl_blk64_2", ba.u1, ba.e1, hm ? 0 : ba.d1, 1, false, "dec1", hm);
        if (P == 1) {
            add_block_node(c, "rrl_blk32_2h", ba.d1, ba.e0, 0, 0, false, "dec0", true);
        } else if (hm) {
            // Head fused into dec1 epilogue.
        } else if (fp8) {
            if (!skip_name("rrl_head1u")) {
                const bool hx = tlay && fxs("rrl_head1u") == "xf";
                NetNode nd{};
                nd.kind = NetNode::Head1u;
                nd.k = load_k(c, hx ? "rrl_head1ux" : "rrl_head1u", 32);
                nd.a0 = ba.d1;
                nd.a1 = hx ? ba.bu32 : ba.wb;
                nd.a2 = ba.wb8;
                nd.i0 = int32_t(blob.at("dec0.wu"));
                nd.i1 = hx ? bu_off.at("dec0.bu") : int32_t(blob.at("dec0.bu"));
                net_nodes.push_back(nd);
            }
        } else {
            add_fc_node(c, "rrl_fc3_64_32", 3, ba.d1, ba.u0, 1, 0, false, "dec0.wu", "dec0.bu");
            NetNode nd{};
            nd.kind = NetNode::Head1;
            nd.k = load_k(c, "rrl_head1", 32);
            net_nodes.push_back(nd);
        }

        // Pre-build dispatch plan for max render size (zero per-frame overhead on steady resolution).
        rebuild_plan(c.mw, c.mh);
    }

    // Hot path: ZERO getenv(), ZERO std::string, ZERO std::map lookups!
    void evaluate(OsrContext& c, const OsrFrame& fr, bool reset, uint32_t slot) override {
        const uint32_t rw = fr.render_width, rh = fr.render_height;
        if (last_rw == 0 || (opt_drs_reset && (rw != last_rw || rh != last_rh))) reset = true;
        const uint32_t prw = reset ? rw : last_rw, prh = reset ? rh : last_rh;
        last_rw = rw, last_rh = rh;
        const uint32_t Wn = al32(rw), Hn = al32(rh);
        if (rw != plan_rw || rh != plan_rh) rebuild_plan(rw, rh);
        const uint64_t f = c.frames;
        const int cur = int(f & 1), prv = cur ^ 1;
        const float jx = std::isfinite(fr.jitter_x) ? fr.jitter_x : 0.0f, jy = std::isfinite(fr.jitter_y) ? fr.jitter_y : 0.0f;
        if (reset) pjx = jx, pjy = jy;

        uint8_t* pb = c.slot_ptr(slot);
        memset(pb, 0, 512);
        {
            Blk p{pb};
            p.i(0, {int(rw), int(rh), int(Wn), int(Hn), int(Wi), int(Hi), int(Wd), int(Hd), int(c.ow), int(c.oh)});
            p.f2(40, jx, jy);
            p.f2(48, pjx * (float(rw) / float(prw)), pjy * (float(rh) / float(prh)));
            p.f2(56, fr.mv_scale_x != 0 ? fr.mv_scale_x : 1.0, fr.mv_scale_y != 0 ? fr.mv_scale_y : 1.0);
            p.f2(352, float(rw) / float(c.ow), float(rh) / float(c.oh));
            p.f2(360, float(rw) / float(Wi), float(rh) / float(Hi));
            p.f2(368, 1.0f / float(rw), 1.0f / float(rh));
            constexpr uint32_t kOffTexInvMaxR = 376, kOffTexInvInt = 384;
            static_assert(kOffTexInvInt + 8 <= 512, "RrlTexX must fit inside 512B frame block");
            p.f2(kOffTexInvMaxR, 1.0 / double(c.mw), 1.0 / double(c.mh));
            p.f2(kOffTexInvInt, 1.0 / double(Wi), 1.0 / double(Hi));
            p.i(64, {reset ? 1 : 0, int(f & 0x7fffffff), (c.flags & OSR_CREATE_DEPTH_INVERTED) ? 1 : 0, int(P)});
            if (P == 1) p.f2(80, 5.137703895568848, 0.08225890249013901);
            else p.f2(80, 9.045065879821777, 0.22356849908828735);
            p.f1(88, blob.gate), p.f1(92, blob.k_scale), p.f1(96, blob.k_tanh);
            p.i(100, {int(c.opitch)});
            p.i(296, {int(prw), int(prh), (c.flags & OSR_CREATE_MV_LOW_RES) ? 0 : 1});
            // Non-RGBA16F output when NOT direct_out: rrl_down packs into raw_out directly (skips osr_pack).
            c.out_packed = !c.direct_out && c.ofmt != F_RGBA16F;
            if (c.out_packed) p.i(308, {int(c.ofmt), int(pitch_of(c.ow, c.ofmt))});
            if (c.direct_out) p.i(316, {int(fr.output.x), int(fr.output.y)});
            if (c.direct_in) p.i(324, {int(fr.color.x), int(fr.color.y), int(fr.depth.x), int(fr.depth.y), int(fr.motion.x), int(fr.motion.y)});
            const uint64_t e = ba.expo2;
            const uint64_t a[] = {ba.color, ba.depth, ba.mv, ba.noise, e + 4 * cur, e + 4 * prv,
                                  ba.lum, ba.mvd[cur], ba.mvd[prv], ba.mve, ba.mvn,
                                  ba.dsh, ba.hid[cur], ba.hid[prv], ba.feat, ba.hidp,
                                  P == 1 || fp8 ? 0 : ba.u0, ba.aniso, ba.ajab, ba.mvec,
                                  ba.ih[cur], ba.ih[prv], ba.ohr, c.out_packed ? c.raw_out_addr : ba.out};
            for (size_t i = 0; i < std::size(a); ++i) p.a(uint32_t(104 + 8 * i), a[i]);
        }
        const uint64_t saddr = c.slot_addr(slot);
        const PC fb = PC().a(saddr);
        const int din = c.direct_in ? 1 : 0;
        const int dout = c.direct_out ? 2 : 0;

        // Bind static non-conflicting Texture2D history descriptors for this frame's ring slot (SRV [3..7], UAV [17..20]).
        if (use_tex_hist) {
            c.gpu->srv(static_cast<ID3D12Resource*>(tex_ih[prv].res), 3, DXGI_FORMAT_R16G16B16A16_FLOAT);
            c.gpu->srv(static_cast<ID3D12Resource*>(tex_dsh.res), 4, DXGI_FORMAT_R10G10B10A2_UNORM);
            c.gpu->srv(static_cast<ID3D12Resource*>(tex_mvd[prv].res), 5, DXGI_FORMAT_R16G16_FLOAT);
            c.gpu->srv(static_cast<ID3D12Resource*>(tex_mvd[cur].res), 6, DXGI_FORMAT_R16G16_FLOAT);
            c.gpu->srv(static_cast<ID3D12Resource*>(tex_mvn.res), 7, DXGI_FORMAT_R16G16_FLOAT);
            c.gpu->uav(static_cast<ID3D12Resource*>(tex_ih[cur].res), kViewSrvs + 1, DXGI_FORMAT_R16G16B16A16_FLOAT);
            c.gpu->uav(static_cast<ID3D12Resource*>(tex_dsh.res), kViewSrvs + 2, DXGI_FORMAT_R10G10B10A2_UNORM);
            c.gpu->uav(static_cast<ID3D12Resource*>(tex_mvd[cur].res), kViewSrvs + 3, DXGI_FORMAT_R16G16_FLOAT);
            c.gpu->uav(static_cast<ID3D12Resource*>(tex_mvn.res), kViewSrvs + 4, DXGI_FORMAT_R16G16_FLOAT);
        }

        // Input stage: exposure, enc0 front (per-resource tracked UAV barriers + batched Texture2D transitions)
        if (!is_ldr) {
            const uint32_t G = gdiv(960 * 540, 512);
            const Kernel& ke = *k_expo[din];
            ID3D12Resource* r1[1];
            uint32_t nr1 = 0;
            if (!c.direct_in) r1[nr1++] = br.color;
            ID3D12Resource* w1[1] = {br.lum};
            c.gpu->dispatch_tracked(ke, fb.b, fb.n, G, 1, 1, r1, nr1, w1, 1);

            ID3D12Resource* r2[1] = {br.lum};
            ID3D12Resource* w2[2] = {br.lum, br.expo2};
            c.gpu->dispatch_tracked(ke, fb.b, fb.n, 1, 2, 1, r2, 1, w2, 2);
        }
        if (!skip_feat) {
            if (use_tex_hist) {
                Tex2D* ft[4] = {&tex_dsh, &tex_mvd[prv], &tex_mvd[cur], &tex_mvn};
                const uint32_t fs[4] = {D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
                c.gpu->transition_batch(ft, fs, 4);
            }
            ID3D12Resource* rf[8];
            uint32_t nrf = 0;
            if (!c.direct_in) {
                rf[nrf++] = br.color;
                rf[nrf++] = br.depth;
                rf[nrf++] = br.mv;
            }
            if (!is_ldr) rf[nrf++] = br.expo2;
            rf[nrf++] = br.mvd[prv];
            rf[nrf++] = br.dsh;
            rf[nrf++] = br.hid[prv];
            ID3D12Resource* wf[5] = {br.mvd[cur], br.mve, br.mvn, br.hidp, br.feat};
            c.gpu->dispatch_tracked(*k_feat[din], fb.b, fb.n, gdiv(Wn + 2, 16), gdiv(Hn + 2, 16), 1, rf, nrf, wf, 5);
        }
        c.gpu->stamp();

        // Network stage: execute cached per-parity dispatch plan with per-resource tracked barriers
        for (const RrlStep& s : net_plan[f & 1]) {
            if (s.slot_pc_off >= 0) {
                PC pc = s.pc;
                memcpy(pc.b + s.slot_pc_off, &saddr, 8);
                c.gpu->dispatch_tracked(*s.k, pc.b, pc.n, s.gx, s.gy, 1, s.reads, s.nreads, s.writes, s.nwrites);
            } else {
                c.gpu->dispatch_tracked(*s.k, s.pc.b, s.pc.n, s.gx, s.gy, 1, s.reads, s.nreads, s.writes, s.nwrites);
            }
        }
        c.gpu->stamp();

        // Post + downsample into output texture (UAV) or buffer ("out" / "raw_out")
        if (!skip_post) {
            if (use_tex_hist) {
                Tex2D* pt[5] = {&tex_mvd[cur], &tex_mvn, &tex_ih[prv], &tex_ih[cur], &tex_dsh};
                const uint32_t ps[5] = {D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
                c.gpu->transition_batch(pt, ps, 5);
            }
            ID3D12Resource* rp[11];
            uint32_t nrp = 0;
            if (!c.direct_in) {
                rp[nrp++] = br.color;
                rp[nrp++] = br.mv;
            }
            if (!is_ldr) rp[nrp++] = br.expo2;
            rp[nrp++] = br.aniso;
            rp[nrp++] = br.ajab;
            rp[nrp++] = br.mvec;
            rp[nrp++] = br.mvd[cur];
            rp[nrp++] = br.mve;
            rp[nrp++] = br.mvn;
            rp[nrp++] = br.ih[prv];
            ID3D12Resource* wp[3] = {br.ih[cur], br.ohr, br.dsh};
            c.gpu->dispatch_tracked(*k_post[din], fb.b, fb.n, gdiv(Wi, 16), gdiv(Hi, 32), 1, rp, nrp, wp, 3);
        }
        if (!skip_down) {
            ID3D12Resource* rd[3];
            uint32_t nrd = 0;
            if (!c.direct_in) rd[nrd++] = br.color;
            if (!is_ldr) rd[nrd++] = br.expo2;
            rd[nrd++] = br.ohr;
            ID3D12Resource* wd[1] = {c.direct_out ? static_cast<ID3D12Resource*>(fr.output.resource)
                                                  : c.out_packed ? c.raw_out_res : br.out};
            c.gpu->dispatch_tracked(*k_down[din | dout], fb.b, fb.n, gdiv(c.ow, 16), gdiv(c.oh, 16), 1, rd, nrd, wd, 1);
        }
        pjx = jx, pjy = jy;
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
