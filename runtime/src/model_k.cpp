// SPDX-License-Identifier: GPL-3.0-or-later
// Preset K (DLSS SR "K", PaddedWindow transformer): hiluma input (hand-written), the 11-layer network
// (gpu/tools/net_fast.py record()), hiluma output (hand-written). Temporal state (chroma / luma history in ping-pong,
// hidden state) lives here. docs/FASE4-K-RUNTIME.md.
#include "context.hpp"
#include "osrf8_diff.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace osr {
namespace {

struct LayerDef {
    const char* name;
    int Cin, Cout;
    char kind;
};
const LayerDef kLayers[] = {{"enc0", 32, 64, 'e'},  {"enc1", 64, 64, 'e'},  {"enc2", 64, 96, 'e'},  {"enc3", 96, 128, 'e'},
                            {"enc4", 128, 160, 'e'}, {"dec5", 160, 160, 'm'}, {"dec4", 160, 128, 'd'}, {"dec3", 128, 96, 'd'},
                            {"dec2", 96, 64, 'd'},  {"dec1", 64, 64, 'd'},  {"dec0", 64, 32, 'd'}};
const int kShiftT[8][2] = {{0, 2}, {5, 6}, {4, 0}, {1, 4}, {7, 5}, {2, 1}, {3, 7}, {6, 3}};

// The weights blob and the filter table never change: one copy on the GPU per device, shared by the contexts on it
// (the game recreates the feature on a resolution or mode change and OptiScaler keeps the old context two seconds,
// so the new one finds them uploaded). Freed with the last context; that context holds the device.
struct Fp8Bundle {
    Buffer wblob_f8;   // optional copy of wblob with patched FP8-layer biases; empty for stock PTQ
    Buffer wbf8, wbf8_w64, wsf8;
    std::map<std::string, std::pair<uint32_t, uint32_t>> f8_off;
};

struct SharedWeights {
    Buffer wblob, lut, wbt, wq;
    std::map<std::string, Fp8Bundle> fp8_sets;   // keyed by "ptq" or target payload SHA-256 hex
    uint32_t bp16_off = 0, wp16_off = 0;
    int refs = 0;
};
std::mutex g_sw_m;
std::map<const void*, SharedWeights> g_sw;   // by D3dGpu::key(): the device the buffers are of

uint8_t k_e4m3_q(float x) {
    static const struct E4Tab {
        float vals[127];
        E4Tab() {
            vals[0] = 0.0f;
            for (int c = 1; c < 127; ++c) {
                int e = c >> 3, m = c & 7;
                vals[c] = e == 0 ? std::ldexp(float(m), -9) : std::ldexp(1.0f + float(m) * 0.125f, e - 7);
            }
        }
    } tab;
    const uint8_t sgn = x < 0.0f ? 0x80u : 0u;
    const float a = std::min(std::fabs(x), 448.0f);
    const auto* it = std::lower_bound(tab.vals, tab.vals + 127, a);
    int idx = int(it - tab.vals);
    if (idx >= 127) idx = 126;
    else if (idx > 0) {
        const float hi = tab.vals[idx] - a, lo = a - tab.vals[idx - 1];
        if (lo < hi || (lo == hi && ((idx - 1) & 1) == 0)) --idx;
    }
    return uint8_t(sgn | uint8_t(idx));
}

struct ModelK : Model {
    Blob blob;
    Buffer wblob, wblob_f8, lut, wbt, wq, wbf8, wbf8_w64, wsf8;   // g_sw's, while shared
    std::map<std::string, std::pair<uint32_t, uint32_t>> f8_off;
    uint32_t bp16_off = 0, wp16_off = 0;
    bool exp = false;
    bool pdl16 = false;
    bool k_flow = false;   // OSR_K_FLOW=1: 2D 3x3 window-level Flow sync across Wave64 chains (enc0->enc1->enc2, dec2->dec1->dec0)
    Buffer flow_buf{};
    uint64_t flow_off[4]{};   // byte offsets in flow_buf for enc0, enc1, dec2, dec1
    struct FlowSlotCfg {
        int wait_id = -1, sig_id = -1;
        int unx = 0, uny = 0, ux_off = 0, uy_off = 0;
        int nx_mode = 0;
    };
    std::vector<FlowSlotCfg> flow_cfg[8];
    bool fp8 = false;
    std::string fp8_skip;
    std::string k_w64_req;        // OSR_K_W64: "", "1" (LOO best 8 layers), "all" (all 10), or comma-separated groups/layers (c32,c64,c96,c128,enc1,...)
    bool w64_layer_on(const std::string& n) const {
        if (k_w64_req.empty() || n == "dec5") return false;
        if (k_w64_req == "all") return true;
        if (k_w64_req == "1")   return n != "enc3" && n != "dec3";
        for (size_t pos = 0; pos < k_w64_req.size(); ) {
            size_t comma = k_w64_req.find(',', pos);
            std::string tok = k_w64_req.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
            if (tok == n) return true;
            if (tok == "all") return true;
            if (tok == "1"    && n != "enc3" && n != "dec3") return true;
            if (tok == "c32"  && (n == "enc0" || n == "dec0")) return true;
            if (tok == "c64"  && (n == "enc1" || n == "enc2" || n == "dec2" || n == "dec1")) return true;
            if (tok == "c96"  && (n == "enc3" || n == "dec3")) return true;
            if (tok == "c128" && (n == "enc4" || n == "dec4")) return true;
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
        return false;
    }
    bool i8 = false;              // RX 6000 int8 kernels (default c64, OSR_RDNA2_INT8): blk_<layer>_i8 where built, wq their weights
    bool i8c64 = false;           // c64 (the RX 6000 default): only the C = 64 blocks (enc2, dec2, dec1); enc0 / dec0 stay f16
    const void* wdev = nullptr;
    uint32_t ow16 = 0, oh16 = 0;
    uint32_t tok_max = 64;   // workgroups in one round of the GPU: pwin_tok.comp up to there (build_network)
    std::map<std::string, std::pair<uint32_t, uint32_t>> sz;   // block size of every layer
    Buffer chroma[2], luma[2];
    uint32_t tst_c[2] = {}, tst_l[2] = {};
    int cur = 0;
    bool tex = false;
    bool wave32 = false;
    struct Disp {
        const Kernel* k;
        PC pc;
        uint32_t gx, gy, gz;
        ID3D12Resource* r_in[4]{};
        ID3D12Resource* r_out[2]{};
        int flow_slot = -1;
        bool flow_wait = false;
        uint32_t flow_pc_off = 0;
    };
    std::vector<Disp> net[8];   // the block dispatches of each window-shift phase (frame & 7), recorded once in create

    const Kernel* k_expo_ = nullptr;
    const Kernel* k_expo_v_ = nullptr;
    const Kernel* k_in_[2]{};
    const Kernel* k_out_[2]{};
    const Kernel* k_out_p_ = nullptr;

    uint64_t a_col_ = 0, a_dep_ = 0, a_mv_ = 0, a_ex_ = 0, a_ae_ = 0, a_x16_ = 0, a_pdl_ = 0, a_hid_ = 0, a_out_ = 0;
    ID3D12Resource *r_col_ = nullptr, *r_dep_ = nullptr, *r_mv_ = nullptr, *r_ex_ = nullptr, *r_ae_ = nullptr;
    ID3D12Resource *r_x16_ = nullptr, *r_pdl_ = nullptr, *r_hid_ = nullptr, *r_out_ = nullptr;

    bool mvhi = false;   // motion vectors at output resolution (MVLowRes off): hl_*_mvhi kernels
    bool ldr = false;    // colour already tone mapped (IsHDR off): hl_*_ldr kernels
    bool ae = false;     // auto exposure (HDR only, as the DLL)
    uint64_t ae_calls = 0;
    bool no_expo = false;   // the last frame had no exposure (its slots all 0)
    uint32_t aw = 0, ah = 0;   // auto exposure luma grid

    uint32_t preset() const override { return OSR_PRESET_K; }
    const char* mode_tag() const override { return pdl16 ? " (exp)" : ""; }
    void check_flags(uint32_t flags) const override {
        (void)flags;   // HDR and LDR colour, motion vectors at render or output resolution, both depth conventions
    }
    bool needs_depth(uint32_t flags) const override { return (flags & OSR_CREATE_MV_LOW_RES) != 0; }
    bool views(uint32_t) const override { return true; }
    bool views_expo(uint32_t) const override { return !ldr && !ae; }
    bool needs_exposure(const OsrContext& c, const OsrFrame& fr) const override { return !ldr && !ae && fr.exposure.resource && !c.direct_expo; }
    void destroy(OsrContext& c) override {
        for (Buffer* x : {&chroma[0], &chroma[1], &luma[0], &luma[1]})
            if (x->res) c.gpu->destroy(*x);
        if (wdev) {
            std::lock_guard<std::mutex> l(g_sw_m);
            SharedWeights& s = g_sw[wdev];
            if (--s.refs == 0) {
                c.gpu->destroy(s.wblob), c.gpu->destroy(s.lut);
                for (Buffer* x : {&s.wbt, &s.wq})
                    if (x->res) c.gpu->destroy(*x);
                for (auto& [_, fb] : s.fp8_sets) {
                    for (Buffer* x : {&fb.wblob_f8, &fb.wbf8, &fb.wbf8_w64, &fb.wsf8})
                        if (x->res) c.gpu->destroy(*x);
                }
                g_sw.erase(wdev);
            }
            wdev = nullptr;
        }
    }

    // The tensors that live only inside a frame: the first and last pass that touch them (0 hl_input, 1.. the layers in
    // order, 12 hl_output). In one buffer, over the same bytes when no pass needs both (every pass waits for the one
    // before); apart on the Vulkan executor and for stats()
    struct Net {
        std::string name;
        uint64_t size;
        int first, last;
        uint64_t at = 0;
    };
    static ID3D12Resource* res_of(OsrContext& c, const Buffer& b) {
        if (b.res) return static_cast<ID3D12Resource*>(b.res);
        if (!b.addr) return nullptr;   // unallocated placeholder (lazy staging), not an aliased sub-buffer
        auto it = c.b.find("net");
        return it != c.b.end() ? static_cast<ID3D12Resource*>(it->second.res) : nullptr;
    }
    static ID3D12Resource* res_of(OsrContext& c, const char* n) {
        if (!n) return nullptr;
        auto it = c.b.find(n);
        return it != c.b.end() ? res_of(c, it->second) : nullptr;
    }
    static void place(OsrContext& c, std::vector<Net> t) {
        if (c.gpu->vk() || getenv("OSR_K_STATS")) {
            for (const Net& x : t) c.mk(x.name, x.size);
            return;
        }
        for (Net& x : t) x.size = (x.size + 0xFFFF) & ~0xFFFFull;
        std::stable_sort(t.begin(), t.end(), [](const Net& x, const Net& y) { return x.size > y.size; });
        uint64_t end = 0;
        for (size_t i = 0; i < t.size(); ++i) {
            for (size_t j = 0; j < i;) {
                const bool hit = t[i].first <= t[j].last && t[j].first <= t[i].last && t[i].at < t[j].at + t[j].size && t[j].at < t[i].at + t[i].size;
                if (hit) t[i].at = t[j].at + t[j].size, j = 0;
                else ++j;
            }
            end = std::max(end, t[i].at + t[i].size);
        }
        const uint64_t base = c.mk("net", end).addr;
        for (const Net& x : t) c.b[x.name] = Buffer{nullptr, base + x.at, x.size, nullptr};
    }

    void create(OsrContext& c, const std::wstring& dlss) override {
        auto al = [](double v) { return std::max<uint32_t>(uint32_t(std::ceil(v / 64.0)) * 64, 512); };
        c.nw = al(0.5 * c.ow) / 2, c.nh = al(0.5 * c.oh) / 2;
        ow16 = (c.ow + 15) / 16 * 16, oh16 = (c.oh + 15) / 16 * 16;
        std::string wl;
        load_k_blob(dlss, blob, wl, c.cache_root);
        c.log("%s", wl.c_str());
        c.weights_by_content = blob.by_content;
        if (c.rdna2) {   // RX 6000: int8 on the C = 64 blocks by default; OSR_RDNA2_INT8=0 / f16 all f16, =1 / int8 all int8
            const char* e = getenv("OSR_RDNA2_INT8");
            const std::string v = e ? e : "c64";
            i8 = v != "0" && v != "f16", i8c64 = v != "1" && v != "int8";
            std::string l;
            for (const auto& L : kLayers)
                if (i8 && kname(c, L.name) == std::string("blk_") + L.name + "_i8") l += std::string(l.empty() ? "" : ", ") + L.name;
            if (i8 && l.empty()) c.log("OSR_RDNA2_INT8=%s: no int8 kernels in this set, f16", v.c_str());
            else c.log("OSR_RDNA2_INT8=%s: int8 kernels for %s", v.c_str(), i8 ? l.c_str() : "none (f16)");
            i8 = !l.empty();
        }
        const char* env_exp = getenv("OSR_K_EXP");
        const bool exp_req = env_exp ? (env_exp[0] != '0')
                           : ((c.options & OSR_OPTION_GIVEN) ? (c.options & OSR_OPTION_K_EXP) != 0 : false);
        exp = exp_req && !c.rdna3 && !c.rdna2;
        pdl16 = exp;
        const uint64_t N = uint64_t(c.nw) * c.nh;
        std::vector<Net> t = {{"x16", N * 32, 0, 1}, {"pdl", N * (pdl16 ? 32 : 80), 11, 12}};
        c.mk("hidden", N * 8);
        {
            char v[8] = {};
            const bool tex_off = getenv("OSR_K_NO_TEX") != nullptr || (GetEnvironmentVariableA("OSR_K_TEX", v, sizeof v) && v[0] == '0');
            tex = c.views_ok && !c.rdna3 && !c.rdna2 && !c.gpu->vk() && !tex_off;
        }
        wave32 = c.rdna3 || c.rdna2 || (c.gpu->vk() && (!c.gpu->host() || c.gpu->vk_mesa())) || getenv("OSR_K_WAVE32") != nullptr;
        if (tex) {
            for (int i = 0; i < 2; ++i) {
                chroma[i] = c.gpu->create_tex(ow16, oh16, DXGI_FORMAT_R16G16B16A16_FLOAT);
                luma[i] = c.gpu->create_tex(2 * ow16, 2 * oh16, DXGI_FORMAT_R16_FLOAT);
                tst_c[i] = tst_l[i] = D3D12_RESOURCE_STATE_COMMON;
            }
            c.log("preset K history in textures (hardware sampler + gather)");
        } else {
            for (int i = 0; i < 2; ++i) chroma[i] = c.gpu->create(uint64_t(ow16) * oh16 * 8), luma[i] = c.gpu->create(uint64_t(ow16) * oh16 * 8);
        }
        static const std::vector<uint16_t> table = filter_table();   // the same for every context
        const char* env_fp8 = getenv("OSR_K_FP8");
        const bool fp8_want = !c.rdna3 && !c.rdna2 && (env_fp8 ? (env_fp8[0] != '0') : exp) &&
                              !getenv("OSR_NO_FP8") && !getenv("OSR_K_NO_FP8");
        const std::string fp8_skip_req = []() -> std::string {
            if (const char* sk = getenv("OSR_K_FP8_SKIP")) return sk;
            return "enc1,enc2,dec2,dec1";   // default K Exp to deep 4L FP8 (65.68 dB w/ deep4_r3_c2)
        }();
        {
            std::lock_guard<std::mutex> l(g_sw_m);
            SharedWeights& s = g_sw[c.gpu->key()];
            const bool created_base = (s.refs == 0);
            try {
                // Optional external post-trained FP8 weights (.osrf8diff preferred, or .osrf8) for the 8 inner layers.
                // Priority: OSR_K_FP8_WEIGHTS env override; otherwise auto-discover local mode-matched file:
                //   deep4 (default skip=enc1,enc2,dec2,dec1) -> quality.osrf8diff / .osrf8
                //   all8  (OSR_K_FP8_SKIP="" or "none")      -> performance.osrf8diff / .osrf8
                auto build_base_f8 = [&](std::vector<uint8_t>& b_wb8, std::vector<float>& b_ws8, std::vector<float>& b_bias,
                                         std::map<std::string, std::pair<uint32_t, uint32_t>>& b_off) {
                    b_wb8.clear();
                    b_ws8.clear();
                    b_bias.clear();
                    b_off.clear();
                    auto pack_mat = [&](const std::string& key, int rows, int K, float s_act) {
                        const uint32_t byte_off = blob.at(key);
                        std::vector<float> rowf(static_cast<size_t>(K));
                        std::vector<uint8_t> qm(static_cast<size_t>(rows) * static_cast<size_t>(K));
                        for (int r = 0; r < rows; ++r) {
                            float mx = 0.0f;
                            for (int k = 0; k < K; ++k) {
                                const size_t o = byte_off + size_t(r * K + k) * 2u;
                                const uint16_t h = uint16_t(blob.bytes[o] | (blob.bytes[o + 1] << 8));
                                const float v = half_to_float(h);
                                rowf[k] = v;
                                mx = std::max(mx, std::fabs(v));
                            }
                            const float s_raw = std::max(mx / 448.0f, 1e-8f);
                            b_ws8.push_back(s_raw / s_act);
                            const float inv = 1.0f / s_raw;
                            for (int k = 0; k < K; ++k) qm[size_t(r) * size_t(K) + size_t(k)] = k_e4m3_q(rowf[k] * inv);
                        }
                        const size_t base = b_wb8.size();
                        b_wb8.resize(base + size_t(rows) * static_cast<size_t>(K));
                        size_t out_i = base;
                        for (int r0 = 0; r0 < rows; r0 += 16) {
                            for (int k0 = 0; k0 < K; k0 += 32) {
                                for (int ll = 0; ll < 32; ++ll) {
                                    const int r = r0 + (ll & 15), kb0 = k0 + ((ll >> 4) * 8), kb1 = kb0 + 16;
                                    for (int i = 0; i < 8; ++i) b_wb8[out_i++] = qm[size_t(r) * size_t(K) + size_t(kb0 + i)];
                                    for (int i = 0; i < 8; ++i) b_wb8[out_i++] = qm[size_t(r) * size_t(K) + size_t(kb1 + i)];
                                }
                            }
                        }
                    };
                    auto grab_b = [&](const std::string& key, int n) {
                        const size_t off = blob.at(key);
                        const size_t cur = b_bias.size();
                        b_bias.resize(cur + size_t(n));
                        memcpy(&b_bias[cur], &blob.bytes[off], size_t(n) * 4u);
                    };
                    for (int idx = 1; idx <= 9; ++idx) {
                        if (idx == 5) continue;
                        const LayerDef& L = kLayers[idx];
                        const std::string n = L.name;
                        const int C = L.kind != 'd' ? L.Cin : L.Cout;
                        const int H = C == 64 ? 2 : 4, X = 32 * H;
                        while ((b_ws8.size() * 4u) & 255u) b_ws8.push_back(0.0f);
                        b_off[n] = {uint32_t(b_wb8.size()), uint32_t(b_ws8.size() * 4u)};
                        for (float sv : {8.0f, 32.0f, 8.0f, 8.0f, 8.0f, 8.0f, 0.0f, 0.0f}) b_ws8.push_back(sv);
                        if (L.kind == 'd') { pack_mat(n + ".wu", 4 * C, L.Cin, 8.0f); grab_b(n + ".bu", 4 * C); }
                        pack_mat(n + ".qkv", 3 * X, C, 32.0f);
                        pack_mat(n + ".wo", C, X, 8.0f);
                        pack_mat(n + ".w1", 4 * C, C, 8.0f);
                        pack_mat(n + ".w2", C, 4 * C, 8.0f);
                        grab_b(n + ".bo", C);
                        grab_b(n + ".b1", 4 * C);
                        grab_b(n + ".b2", C);
                        if (L.kind == 'e') { pack_mat(n + ".wm", L.Cout, 4 * C, 8.0f); grab_b(n + ".bm", L.Cout); }
                    }
                };
                if (const wchar_t* dump_p = _wgetenv(L"OSR_K_DUMP_BASE_OSRF8"); dump_p && dump_p[0]) {
                    std::vector<uint8_t> d_wb8;
                    std::vector<float> d_ws8, d_bias;
                    std::map<std::string, std::pair<uint32_t, uint32_t>> d_off;
                    build_base_f8(d_wb8, d_ws8, d_bias, d_off);
                    FILE* df = _wfopen(dump_p, L"wb");
                    if (df) {
                        const char magic[8] = {'O', 'S', 'R', 'F', '8', 'K', '0', '1'};
                        const uint32_t hdr[5] = {1u, 8u, uint32_t(d_wb8.size()), uint32_t(d_ws8.size()), uint32_t(d_bias.size())};
                        const char resv[36] = {};
                        fwrite(magic, 1, 8, df);
                        fwrite(hdr, 4, 5, df);
                        fwrite(resv, 1, 36, df);
                        fwrite(d_wb8.data(), 1, d_wb8.size(), df);
                        fwrite(d_ws8.data(), 4, d_ws8.size(), df);
                        fwrite(d_bias.data(), 4, d_bias.size(), df);
                        fclose(df);
                        c.log("dumped canonical base FP8 weights: %s", osr::u8::text(std::filesystem::path(dump_p)).c_str());
                    }
                }
                auto make_wblob_bytes = [&](const std::vector<float>* opt_bias) {
                    std::vector<uint8_t> wb_up = blob.bytes;
                    if (opt_bias && !opt_bias->empty()) {
                        size_t bi = 0;
                        auto patch_b = [&](const std::string& key, int n) {
                            const size_t off = blob.at(key);
                            if (bi + size_t(n) > opt_bias->size()) throw std::runtime_error("OSR_K_FP8_WEIGHTS: bias underflow");
                            memcpy(&wb_up[off], &(*opt_bias)[bi], size_t(n) * 4u);
                            bi += size_t(n);
                        };
                        for (int idx = 1; idx <= 9; ++idx) {
                            if (idx == 5) continue;
                            const LayerDef& L = kLayers[idx];
                            const std::string n = L.name;
                            const int C = L.kind != 'd' ? L.Cin : L.Cout;
                            if (L.kind == 'd') patch_b(n + ".bu", 4 * C);
                            patch_b(n + ".bo", C);
                            patch_b(n + ".b1", 4 * C);
                            patch_b(n + ".b2", C);
                            if (L.kind == 'e') patch_b(n + ".bm", L.Cout);
                        }
                    }
                    if (!c.rdna3 && !c.rdna2) {
                        // Append folded dec0.bp (48 -> 16 floats: 4*(v0,v1,v9) + 4*mean(v3..7)) at 256B alignment
                        // so original dec0.bp stays untouched when contexts toggle exp ON/OFF on the same device.
                        while (wb_up.size() & 255u) wb_up.push_back(0);
                        const uint32_t bp16 = uint32_t(wb_up.size());
                        if (!opt_bias) s.bp16_off = bp16;
                        const size_t bp_off = blob.at("dec0.bp");
                        float bp16_v[16];
                        auto rbf = [&](int r) { float v; memcpy(&v, &blob.bytes[bp_off + size_t(r) * 4], 4); return v; };
                        for (int s_ = 0; s_ < 4; ++s_) {
                            bp16_v[3 * s_ + 0] = rbf(10 * s_ + 0);
                            bp16_v[3 * s_ + 1] = rbf(10 * s_ + 1);
                            bp16_v[3 * s_ + 2] = rbf(10 * s_ + 9);
                            double sum = 0.0;
                            for (int k = 3; k <= 7; ++k) sum += double(rbf(10 * s_ + k));
                            bp16_v[12 + s_] = float(sum * 0.2);
                        }
                        wb_up.resize(bp16 + sizeof(bp16_v));
                        memcpy(&wb_up[bp16], bp16_v, sizeof(bp16_v));
                    }
                    return wb_up;
                };
                if (created_base) {
                    // Stock wblob always remains pristine (unpatched) so lossless mode (fp8 == false) stays 0-ULP bit-exact;
                    // patched FP8 runs bind per-patch wblob_f8 (which may also carry post-trained bias adjustments).
                    std::vector<uint8_t> wb_up = make_wblob_bytes(nullptr);
                    s.wblob = c.gpu->create(c.rdna2 && c.gpu->vk() ? std::max<uint64_t>(wb_up.size(), kWeightsUbo) : wb_up.size());
                    c.gpu->upload(s.wblob, wb_up.data(), wb_up.size());
                    if (c.rdna2 && c.gpu->vk()) c.gpu->weights(s.wblob);   // the _l kernels' uniform buffer
                    s.lut = c.gpu->create(table.size() * 2);
                    c.gpu->upload(s.lut, table.data(), table.size() * 2);
                    if (!c.rdna3 && !c.rdna2) {   // the RX 9000 kernels (pwin_reg.comp TM) read the matrices from a tile-major copy
                        std::vector<uint8_t> t = tile_major();
                        // Append folded tile-major dec0.wp (48x32 -> 16x32) at 256B alignment; original dec0.wp stays intact.
                        while (t.size() & 255u) t.push_back(0);
                        s.wp16_off = uint32_t(t.size());
                        {
                            const size_t m = blob.at("dec0.wp");
                            auto rh = [&](int r, int k) {
                                uint16_t h;
                                memcpy(&h, &blob.bytes[m + 2 * (size_t(r) * 32 + k)], 2);
                                return half_to_float(h);
                            };
                            auto f2h = [](float f) -> uint16_t {
                                uint32_t u;
                                memcpy(&u, &f, 4);
                                uint32_t sg = (u >> 16) & 0x8000u, ex = (u >> 23) & 0xffu, mn = u & 0x7fffffu;
                                if (ex == 255) return uint16_t(sg | 0x7c00u | (mn ? 1u : 0u));
                                int ne = int(ex) - 127 + 15;
                                if (ne >= 31) return uint16_t(sg | 0x7c00u);
                                if (ne <= 0) {
                                    if (ne < -10) return uint16_t(sg);
                                    mn |= 0x800000u;
                                    uint32_t sh = uint32_t(14 - ne);
                                    uint32_t r = mn + ((1u << (sh - 1)) - 1u) + ((mn >> sh) & 1u);
                                    return uint16_t(sg | (r >> sh));
                                }
                                uint32_t r = mn + 0xfffu + ((mn >> 13) & 1u);
                                if (r & 0x800000u) { r = 0; ++ne; if (ne >= 31) return uint16_t(sg | 0x7c00u); }
                                return uint16_t(sg | (uint32_t(ne) << 10) | (r >> 13));
                            };
                            uint16_t wp16[16 * 32];
                            for (int s_ = 0; s_ < 4; ++s_) {
                                for (int k = 0; k < 32; ++k) {
                                    memcpy(&wp16[(3 * s_ + 0) * 32 + k], &blob.bytes[m + 2 * (size_t(10 * s_ + 0) * 32 + k)], 2);
                                    memcpy(&wp16[(3 * s_ + 1) * 32 + k], &blob.bytes[m + 2 * (size_t(10 * s_ + 1) * 32 + k)], 2);
                                    memcpy(&wp16[(3 * s_ + 2) * 32 + k], &blob.bytes[m + 2 * (size_t(10 * s_ + 9) * 32 + k)], 2);
                                    double sum = 0.0;
                                    for (int ch = 3; ch <= 7; ++ch) sum += double(rh(10 * s_ + ch, k));
                                    wp16[(12 + s_) * 32 + k] = f2h(float(sum * 0.2));
                                }
                            }
                            t.resize(s.wp16_off + sizeof(wp16));
                            for (int r = 0; r < 16; ++r)
                                for (int k = 0; k < 32; ++k)
                                    memcpy(&t[s.wp16_off + 2 * (size_t(k / 16) * 256 + size_t(r) * 16 + (k % 16))],
                                           &wp16[r * 32 + k], 2);
                        }
                        s.wbt = c.gpu->create(t.size());
                        c.gpu->upload(s.wbt, t.data(), t.size());
                    }
                    if (i8) {   // the same environment for every context of the process
                        const std::vector<uint8_t> t = int8_copy();
                        s.wq = c.gpu->create(t.size());
                        c.gpu->upload(s.wq, t.data(), t.size());
                    }
                }
                // Check FP8 availability only when requested; skip Vulkan compiler probing only when every RDNA4
                // kernel is guaranteed to run from offline Pure-ACO records (LLPC paths still probe driver extensions).
                const bool aco_all = c.gpu->pure_aco_all() && !std::filesystem::exists(c.spv / "lds.txt");
                const bool fp8_avail = fp8_want &&
                    (c.gpu->vk() ? c.gpu->vk_family() == 4
                     : aco_all   ? true
                     : c.vkc     ? c.vkc->fp8
                                 : c.gpu->elf_cached(osr::u8::text(c.spv / "blk_enc2_f8.spv"), 32) || c.gpu->compiler().fp8);
                std::string active_fp8_key;
                if (fp8_avail) {
                    // Expected Preset K FP8 payload dimensions for strict validation of raw .osrf8 files.
                    size_t exp_wb8 = 0, exp_ws8 = 0, exp_bias = 0;
                    std::map<std::string, std::pair<uint32_t, uint32_t>> expected_f8_off;
                    for (int idx = 1; idx <= 9; ++idx) {
                        if (idx == 5) continue;
                        const LayerDef& L = kLayers[idx];
                        const std::string n = L.name;
                        const int C = L.kind != 'd' ? L.Cin : L.Cout;
                        const int H = C == 64 ? 2 : 4, X = 32 * H;
                        while ((exp_ws8 * 4u) & 255u) ++exp_ws8;
                        expected_f8_off[n] = {uint32_t(exp_wb8), uint32_t(exp_ws8 * 4u)};
                        exp_ws8 += 8; // 8-float per-layer activation scale header
                        if (L.kind == 'd') { exp_wb8 += size_t(4 * C) * L.Cin; exp_ws8 += size_t(4 * C); exp_bias += size_t(4 * C); }
                        exp_wb8 += size_t(3 * X) * C; exp_ws8 += size_t(3 * X);
                        exp_wb8 += size_t(C) * X;     exp_ws8 += size_t(C);     exp_bias += size_t(C);
                        exp_wb8 += size_t(4 * C) * C; exp_ws8 += size_t(4 * C); exp_bias += size_t(4 * C);
                        exp_wb8 += size_t(C) * 4 * C; exp_ws8 += size_t(C);     exp_bias += size_t(C);
                        if (L.kind == 'e') { exp_wb8 += size_t(L.Cout) * 4 * C; exp_ws8 += size_t(L.Cout); exp_bias += size_t(L.Cout); }
                    }
                    auto hex_sha = [](const std::array<uint8_t, 32>& d) {
                        static constexpr char kHex[] = "0123456789abcdef";
                        std::string out(64, '0');
                        for (size_t i = 0; i < 32; ++i) { out[2 * i] = kHex[d[i] >> 4]; out[2 * i + 1] = kHex[d[i] & 0xf]; }
                        return out;
                    };

                    std::vector<uint8_t> ext_wb8;
                    std::vector<float> ext_ws8, ext_bias;
                    bool has_ext_f8 = false;
                    std::string ext_key;

                    const wchar_t* env_f8p = _wgetenv(L"OSR_K_FP8_WEIGHTS");
                    std::vector<std::filesystem::path> cands;
                    const bool f8_explicit = (env_f8p && env_f8p[0]);
                    if (f8_explicit) {
                        cands.push_back(std::filesystem::path(env_f8p));
                    } else {
                        const char* auto_stem = nullptr;
                        if (fp8_skip_req.empty() || fp8_skip_req == "none") auto_stem = "performance";
                        else if (fp8_skip_req == "enc1,enc2,dec2,dec1") auto_stem = "quality";
                        if (auto_stem) {
                            const std::string diff_name = std::string(auto_stem) + ".osrf8diff";
                            const std::string full_name = std::string(auto_stem) + ".osrf8";
                            std::vector<std::filesystem::path> roots;
                            auto add_unique_root = [&](const std::filesystem::path& r) {
                                if (r.empty()) return;
                                for (const auto& ex : roots) if (ex == r) return;
                                roots.push_back(r);
                            };
                            add_unique_root(c.module_root);
                            if (!c.spv.empty()) {
                                add_unique_root(c.spv.parent_path());
                                add_unique_root(c.spv);
                            }
                            if (!c.cache_root.empty()) add_unique_root(std::filesystem::path(c.cache_root));
                            std::error_code ec;
                            const auto cwd = std::filesystem::current_path(ec);
                            if (!ec) add_unique_root(cwd);
                            for (const auto& r : roots) {
                                cands.push_back(r / "patches" / diff_name);
                                cands.push_back(r / diff_name);
                                cands.push_back(r / "weights" / full_name);
                                cands.push_back(r / "exports" / full_name);
                                cands.push_back(r / full_name);
                            }
                        }
                    }

                    // Lazy canonical base cache if one or more .osrf8diff candidates are tried.
                    bool base_built = false;
                    std::vector<uint8_t> b_wb8;
                    std::vector<float> b_ws8, b_bias;
                    std::map<std::string, std::pair<uint32_t, uint32_t>> b_off;

                    for (const auto& f8_path : cands) {
                        if (!f8_explicit) {
                            std::error_code ec2;
                            if (!std::filesystem::is_regular_file(f8_path, ec2) || ec2) continue;
                        }
                        FILE* ff = _wfopen(f8_path.c_str(), L"rb");
                        if (!ff) {
                            if (f8_explicit)
                                throw std::runtime_error(std::string("OSR_K_FP8_WEIGHTS: cannot open ") + osr::u8::text(f8_path));
                            c.log("local FP8 weights not readable, trying next candidate: %s", osr::u8::text(f8_path).c_str());
                            continue;
                        }
                        static constexpr long long kMaxPatchBytes = 16ll * 1024ll * 1024ll;
                        _fseeki64(ff, 0, SEEK_END);
                        const long long fsz = _ftelli64(ff);
                        _fseeki64(ff, 0, SEEK_SET);
                        const bool size_ok = fsz > 0 && fsz <= kMaxPatchBytes;
                        std::vector<uint8_t> raw(size_ok ? size_t(fsz) : 0);
                        const bool read_ok = size_ok && fread(raw.data(), 1, raw.size(), ff) == raw.size();
                        fclose(ff);

                        bool ok = false;
                        std::string load_err;
                        std::string patch_tag;
                        bool is_diff = false;
                        if (fsz > kMaxPatchBytes) {
                            load_err = "file exceeds 16 MiB limit";
                        } else if (read_ok && osr::f8diff::is_diff_magic(raw.data(), raw.size())) {
                            is_diff = true;
                            if (!base_built) {
                                build_base_f8(b_wb8, b_ws8, b_bias, b_off);
                                base_built = true;
                            }
                            ok = osr::f8diff::apply_patch(raw, b_wb8, b_ws8, b_bias, ext_wb8, ext_ws8, ext_bias, patch_tag, load_err);
                            if (ok) {
                                std::array<uint8_t, 32> tsha{};
                                memcpy(tsha.data(), raw.data() + 64, 32);
                                ext_key = "ext:" + hex_sha(tsha);
                            }
                        } else if (read_ok && raw.size() >= 64 && memcmp(raw.data(), "OSRF8K01", 8) == 0) {
                            uint32_t hdr[5] = {};
                            memcpy(hdr, raw.data() + 8, sizeof(hdr));
                            const uint64_t expect = 64ull + uint64_t(hdr[2]) + uint64_t(hdr[3]) * 4ull + uint64_t(hdr[4]) * 4ull;
                            if (hdr[0] == 1 && hdr[1] == 8 && hdr[2] == exp_wb8 && hdr[3] == exp_ws8 && hdr[4] == exp_bias &&
                                raw.size() == expect) {
                                ext_wb8.resize(hdr[2]);
                                ext_ws8.resize(hdr[3]);
                                ext_bias.resize(hdr[4]);
                                const uint8_t* p = raw.data() + 64;
                                memcpy(ext_wb8.data(), p, ext_wb8.size()); p += ext_wb8.size();
                                memcpy(ext_ws8.data(), p, ext_ws8.size() * 4u); p += ext_ws8.size() * 4u;
                                memcpy(ext_bias.data(), p, ext_bias.size() * 4u);
                                ext_key = "ext:" + hex_sha(osr::f8diff::Sha256::digest(raw.data() + 64, raw.size() - 64));
                                ok = true;
                            } else {
                                load_err = "invalid OSRF8K01 header, dimension, or size";
                            }
                        } else {
                            load_err = read_ok ? "unrecognized magic" : "file read failed";
                        }
                        if (!ok) {
                            if (f8_explicit)
                                throw std::runtime_error(std::string("OSR_K_FP8_WEIGHTS: ") + load_err + " (" + osr::u8::text(f8_path) + ")");
                            ext_wb8.clear();
                            ext_ws8.clear();
                            ext_bias.clear();
                            c.log("local FP8 %s invalid (%s), trying next candidate: %s",
                                  is_diff ? "diff patch" : "weights", load_err.c_str(), osr::u8::text(f8_path).c_str());
                            continue;
                        }
                        has_ext_f8 = true;
                        c.log("loaded %s FP8 %s: %s%s (wb8=%zu B, ws8=%zu f32, bias=%zu f32)",
                              f8_explicit ? "external" : "auto local",
                              is_diff ? "XOR patch" : "weights",
                              osr::u8::text(f8_path).c_str(),
                              is_diff ? (" [tag=" + patch_tag + "]").c_str() : "",
                              ext_wb8.size(), ext_ws8.size(), ext_bias.size());
                        break;
                    }

                    active_fp8_key = has_ext_f8 ? ext_key : "ptq";
                    auto it_fb = s.fp8_sets.find(active_fp8_key);
                    if (it_fb == s.fp8_sets.end()) {
                        std::vector<uint8_t> wb8;
                        std::vector<float> ws8;
                        std::map<std::string, std::pair<uint32_t, uint32_t>> f8_off_local;
                        if (has_ext_f8) {
                            wb8 = std::move(ext_wb8);
                            ws8 = std::move(ext_ws8);
                            f8_off_local = std::move(expected_f8_off);
                        } else if (base_built) {
                            wb8 = std::move(b_wb8);
                            ws8 = std::move(b_ws8);
                            f8_off_local = std::move(b_off);
                        } else {
                            std::vector<float> unused_bias;
                            build_base_f8(wb8, ws8, unused_bias, f8_off_local);
                        }
                        Fp8Bundle fb;
                        try {
                            fb.wbf8 = c.gpu->create(wb8.size());
                            c.gpu->upload(fb.wbf8, wb8.data(), wb8.size());
                            // Re-swizzle every 512B (16x32) Wave32 tile-pair into Wave64 2-tile layout (same size).
                            std::vector<uint8_t> wb8_w64(wb8.size());
                            for (size_t blk = 0; blk + 512 <= wb8.size(); blk += 512) {
                                const uint8_t* src = wb8.data() + blk;
                                uint8_t* dst = wb8_w64.data() + blk;
                                for (uint32_t l = 0; l < 64; ++l) {
                                    const uint32_t ll = l & 31u;
                                    const uint32_t q  = l >> 5;
                                    memcpy(dst + l * 8u + 0u, src + ll * 16u + q * 4u, 4);
                                    memcpy(dst + l * 8u + 4u, src + ll * 16u + 8u + q * 4u, 4);
                                }
                            }
                            fb.wbf8_w64 = c.gpu->create(wb8_w64.size());
                            c.gpu->upload(fb.wbf8_w64, wb8_w64.data(), wb8_w64.size());
                            fb.wsf8 = c.gpu->create(ws8.size() * sizeof(float));
                            c.gpu->upload(fb.wsf8, ws8.data(), ws8.size() * sizeof(float));
                            if (has_ext_f8 && !ext_bias.empty()) {
                                std::vector<uint8_t> wb_f8 = make_wblob_bytes(&ext_bias);
                                fb.wblob_f8 = c.gpu->create(wb_f8.size());
                                c.gpu->upload(fb.wblob_f8, wb_f8.data(), wb_f8.size());
                            }
                            fb.f8_off = std::move(f8_off_local);
                            s.fp8_sets[active_fp8_key] = std::move(fb);
                        } catch (...) {
                            for (Buffer* x : {&fb.wblob_f8, &fb.wbf8, &fb.wbf8_w64, &fb.wsf8})
                                if (x->res) c.gpu->destroy(*x);
                            throw;
                        }
                    }
                }
                fp8 = fp8_avail && !active_fp8_key.empty() && s.fp8_sets.count(active_fp8_key) && s.fp8_sets.at(active_fp8_key).wbf8.res;
                if (fp8) {
                    const Fp8Bundle& fb = s.fp8_sets.at(active_fp8_key);
                    wblob_f8 = fb.wblob_f8;
                    wbf8 = fb.wbf8;
                    wbf8_w64 = fb.wbf8_w64;
                    wsf8 = fb.wsf8;
                    f8_off = fb.f8_off;
                }
            } catch (...) {
                if (created_base) {
                    for (Buffer* x : {&s.wblob, &s.lut, &s.wbt, &s.wq})
                        if (x->res) c.gpu->destroy(*x);
                    for (auto& [_, fb] : s.fp8_sets) {
                        for (Buffer* x : {&fb.wblob_f8, &fb.wbf8, &fb.wbf8_w64, &fb.wsf8})
                            if (x->res) c.gpu->destroy(*x);
                    }
                    g_sw.erase(c.gpu->key());
                }
                throw;
            }
            ++s.refs, wdev = c.gpu->key(), wblob = s.wblob, lut = s.lut, wbt = s.wbt, wq = s.wq;
            bp16_off = s.bp16_off, wp16_off = s.wp16_off;
            fp8_skip = fp8_skip_req;
            if (!c.rdna3 && !c.rdna2 && !wave32 && !c.gpu->vk()) {
                if (const char* w64e = getenv("OSR_K_W64"); w64e && w64e[0] && strcmp(w64e, "0") != 0)
                    k_w64_req = w64e;
                k_flow = !k_w64_req.empty() && env_flag_on("OSR_K_FLOW");
            }
            c.log("preset K mode: %s | inner blocks: %s%s%s%s", pdl16 ? "experimental (PDL16+rlin)" : "lossless",
                  fp8 ? "FP8 WMMA (RDNA4)" : "FP16", fp8 && !fp8_skip.empty() ? (" skip=" + fp8_skip).c_str() : "",
                  !k_w64_req.empty() ? (" | W64=" + k_w64_req).c_str() : "", k_flow ? " | FLOW=1" : "");
        }
        if (const char* dd = getenv("OSR_DEBUG_DUMP")) {   // development only: blob and table for tools/sr_rt_check.py
            FILE* f = _wfopen((std::filesystem::path(dd) / "blob.bin").c_str(), L"wb");
            if (f) fwrite(blob.bytes.data(), 1, blob.bytes.size(), f), fclose(f);
            f = _wfopen((std::filesystem::path(dd) / "lut.bin").c_str(), L"wb");
            if (f) fwrite(table.data(), 2, table.size(), f), fclose(f);
        }
        {
            uint32_t w = c.nw, h = c.nh;
            const char* enc[] = {"enc0", "enc1", "enc2", "enc3", "enc4"};
            for (auto n : enc) sz[n] = {w, h}, w /= 2, h /= 2;
            sz["dec5"] = {w, h};
            const char* pairs[][2] = {{"dec4", "enc4"}, {"dec3", "enc3"}, {"dec2", "enc2"}, {"dec1", "enc1"}, {"dec0", "enc0"}};
            for (auto& p : pairs) sz[p[0]] = sz[p[1]];
            if (k_flow) t[0].last = 3;   // prevent WAR aliasing between x16 (read by enc0) and pool_enc1/pool_enc2
            for (const auto& L : kLayers) {
                auto [lw, lh] = sz[L.name];
                const int C = L.kind != 'd' ? L.Cin : L.Cout, pass = int(&L - kLayers) + 1;   // enc i is the skip of dec i, pass 11 - i
                // the up projections and the last decoder's output (pdl head fused in) stay inside the blocks
                if (strcmp(L.name, "dec0")) {
                    int last_p = L.kind == 'e' ? 12 - pass : pass + 1;
                    if (k_flow && last_p >= 9 && last_p < 11) last_p = 11;   // prevent WAR aliasing inside dec2->dec1->dec0 Flow chain
                    t.push_back({std::string("y_") + L.name, uint64_t(lw) * lh * C * 2, pass, last_p});
                }
                if (L.kind == 'e') {
                    int last_p = pass + 1;
                    if (k_flow && pass <= 2 && last_p < 3) last_p = 3;      // prevent WAR aliasing inside enc0->enc1->enc2 Flow chain
                    t.push_back({std::string("pool_") + L.name, uint64_t(lw / 2) * (lh / 2) * L.Cout * 2, pass, last_p});
                }
            }
        }
        auto use_f8 = [&](const std::string& n) {
            return fp8 && n != "enc0" && n != "dec5" && n != "dec0" && fp8_skip.find(n) == std::string::npos;
        };
        auto use_f8_w64 = [&](const std::string& n) {
            return use_f8(n) && wbf8_w64.res && w64_layer_on(n);
        };
        auto use_f16_w64 = [&](const std::string& n) {
            return !use_f8(n) && wbt.res && w64_layer_on(n) && (n == "enc1" || n == "enc2" || n == "dec2" || n == "dec1");
        };
        for (const auto& L : kLayers) {
            if (strcmp(L.name, "enc0") == 0 && w64_layer_on("enc0") && wbt.res) {
                k64(c, "blk_enc0_w64");
            } else if (strcmp(L.name, "dec0") == 0 && w64_layer_on("dec0") && wbt.res) {
                k64(c, pdl16 ? "blk_dec0_pdl16_w64" : "blk_dec0_w64");
            } else if (use_f16_w64(L.name)) {
                k64(c, std::string("blk_") + L.name + "_w64");
            } else if (!lanes(c, L.name, "_la")) {
                c.K(strcmp(L.name, "dec0") == 0 && pdl16 ? "blk_dec0_pdl16" : kname(c, L.name));
            }
            if (use_f8_w64(L.name)) k64(c, std::string("blk_") + L.name + "_f8_w64");
            else if (use_f8(L.name)) c.K(std::string("blk_") + L.name + "_f8");
        }
        if (!c.rdna2)   // never run there (build_network)
            for (const char* n : {"enc3", "enc4", "dec4", "dec3"}) c.K(std::string("blk_") + n + "_t");
        {   // layers split by head (build_network): O of every head ([window][head][token block][16][32] f16) and
            // dec4's tokens after the up projection (pwin_head.comp -> pwin_tok.comp OBUF)
            uint64_t ob = 0;
            for (const char* n : {"enc4", "dec5", "dec4"}) {
                auto [w, h] = sz[n];
                ob = std::max<uint64_t>(ob, uint64_t(gdiv(w + 7, 8)) * gdiv(h + 7, 8) * (n[3] == '5' ? 8 : 4) * 4 * 512 * 2);
                const char* v = lanes(c, n, "_la") ? "_l" : "_";
                c.K(std::string("blk_") + n + v + "a"), c.K(std::string("blk_") + n + v + "b");
            }
            auto [w4, h4] = sz["dec4"];
            t.push_back({"hobuf", ob, 5, 7}), t.push_back({"hxbuf", uint64_t(gdiv(w4 + 7, 8)) * gdiv(h4 + 7, 8) * 64 * 128 * 2, 7, 7});
        }
        place(c, std::move(t));
        // pwin_tok.comp takes 45-62 KB of LDS: one workgroup per CU (2 per WGP of 128 KB), so one round of the GPU
        // is as many workgroups as CUs. Unknown units: 64 (RX 9070 XT, where the rule was measured)
        const uint32_t cus = c.gpu->compute_units();
        tok_max = cus ? cus : 64;
        if (const char* e = getenv("OSR_K_TOKMAX")) tok_max = uint32_t(atoi(e));   // tests: the pwin_tok / pwin_head choice of another GPU size
        c.log("compute units: %u%s", cus, cus ? "" : " (unknown, 64 assumed)");
        if (k_flow) {
            const char* fn[4] = {"enc0", "enc1", "dec2", "dec1"};
            uint64_t off = 0;
            for (int i = 0; i < 4; ++i) {
                auto [w, h] = sz[fn[i]];
                const uint64_t bytes = ((uint64_t(gdiv(w + 11, 8)) * gdiv(h + 11, 8) * 4u) + 255ull) & ~255ull;
                flow_off[i] = off;
                off += bytes;
            }
            flow_buf = c.mk("flow_buf", std::max<uint64_t>(off, 256));
            std::vector<uint8_t> zeros(size_t(flow_buf.size), 0);
            c.gpu->upload(flow_buf, zeros.data(), zeros.size());
        }
        for (int f = 0; f < 8; ++f) build_network(c, f, net[f]);
        mvhi = !(c.flags & OSR_CREATE_MV_LOW_RES);
        ldr = !(c.flags & OSR_CREATE_HDR);
        ae = !ldr && (c.flags & OSR_CREATE_AUTO_EXPOSURE);
        // auto exposure grid: max(render / 2, 256) per axis (DLL 0x6c0b0)
        aw = std::max<uint32_t>(c.mw / 2, 256), ah = std::max<uint32_t>(c.mh / 2, 256);
        if (ae) c.mk("ae_part", uint64_t(gdiv(aw, 16)) * gdiv(ah, 16) * 4);
        k_in_[0] = &k64(c, hl_in(false));
        k_out_[0] = &k64(c, hl_out(false));
        k_expo_ = &c.K("k_expo");
        if (c.views_ok) {
            k_in_[1] = &k64(c, hl_in(true));
            k_out_[1] = &k64(c, hl_out(true));
            k_expo_v_ = &c.K("k_expo_v");
        }
        if (c.views_ok && c.packs()) k_out_p_ = &k64(c, hl_out_p());   // opensr-gfx103 has no *_p_v
        auto cache_buf = [&](const char* nm, uint64_t& a, ID3D12Resource*& r) {
            const Buffer& b = c.B(nm);
            a = b.addr;
            r = res_of(c, b);
        };
        cache_buf("color", a_col_, r_col_);
        cache_buf("depth", a_dep_, r_dep_);
        cache_buf("mv", a_mv_, r_mv_);
        cache_buf("expo", a_ex_, r_ex_);
        if (ae) cache_buf("ae_part", a_ae_, r_ae_);
        cache_buf("x16", a_x16_, r_x16_);
        cache_buf("pdl", a_pdl_, r_pdl_);
        cache_buf("hidden", a_hid_, r_hid_);
        cache_buf("out", a_out_, r_out_);
    }

    // The input / output kernels as wave64 on RX 9000 under D3D12 (their subgroup shuffles stay inside 32 lanes).
    // OSR_K_WAVE32=1 / OSR_K_IN64=1 apply under LLPC (OSR_ACO=0 or non-ACO builds); Pure-ACO uses each kernel's
    // pinned offline optimal wave size. RX 7000, RX 6000 and Vulkan were not measured and keep wave32.
    const Kernel& k64(OsrContext& c, const std::string& n) {
        if (auto it = c.k.find(n); it != c.k.end()) return it->second;
        if (wave32 || (n == "hl_input_v" && !getenv("OSR_K_IN64"))) return c.K(n);
        Kernel& x = c.k[n] = c.gpu->load(osr::u8::text(c.spv / (n + ".spv")), 64);
        if (!x.compiler.empty()) c.log("kernel %s: %s", n.c_str(), x.compiler.c_str());
        return x;
    }

    // the blob with the f16 weight matrices of the pwin_reg.comp layers tile-major: tile (r0, k0) of a [rows][K] matrix is
    // its 16 x 16 block, row by row, 512 contiguous bytes (pwin_reg.comp TT); everything else as in the blob
    std::vector<uint8_t> tile_major() const {
        std::vector<uint8_t> t = blob.bytes;
        auto tile = [&](const std::string& name, uint32_t rows, uint32_t K) {
            const size_t m = blob.at(name);
            for (uint32_t r = 0; r < rows; ++r)
                for (uint32_t k = 0; k < K; ++k)
                    memcpy(&t[m + 2 * ((size_t(r / 16) * (K / 16) + k / 16) * 256 + (r % 16) * 16 + k % 16)], &blob.bytes[m + 2 * (size_t(r) * K + k)], 2);
        };
        for (const char* n : {"enc0", "dec0"}) {
            const std::string s = n;
            tile(s + ".wov", 64, 32), tile(s + ".tab", 128, 64), tile(s + ".w1", 128, 32), tile(s + ".w2", 32, 128);
        }
        tile("enc0.wm", 64, 128), tile("dec0.wu", 128, 64), tile("dec0.wp", 48, 32);
        // C=64 Wave64 FP16 blocks (pwin_w64_x.comp FP16=1): reuse existing wbt with zero extra VRAM.
        for (const char* n : {"enc1", "enc2", "dec2", "dec1"}) {
            const std::string s = n;
            tile(s + ".qkv", 192, 64), tile(s + ".wo", 64, 64), tile(s + ".w1", 256, 64), tile(s + ".w2", 64, 256);
        }
        tile("enc1.wm", 64, 256), tile("enc2.wm", 96, 256), tile("dec2.wu", 256, 96), tile("dec1.wu", 256, 64);
        return t;
    }

    // RX 6000 int8 kernels (osr_frag.glsl OSR_I8): the blob with each weight matrix of the int8 products in place of its
    // f16 values: int8 [rows][K] row-major at the matrix's byte offset (half its f16 bytes), then one f32 scale a row
    // (largest |w| / 127, w = round(w / scale) to nearest even). Everything else as in the blob
    std::vector<uint8_t> int8_copy() const {
        std::vector<uint8_t> t = blob.bytes;
        auto q = [&](const std::string& name, uint32_t rows, uint32_t K) {
            if (!blob.off.count(name)) return;
            const size_t m = blob.at(name);
            std::vector<float> w(K);
            for (uint32_t r = 0; r < rows; ++r) {
                float amax = 0;
                for (uint32_t k = 0; k < K; ++k) {
                    uint16_t h;
                    memcpy(&h, &blob.bytes[m + 2 * (size_t(r) * K + k)], 2);
                    w[k] = half_to_float(h), amax = std::max(amax, std::abs(w[k]));
                }
                const float sc = amax > 0 ? amax / 127.0f : 1.0f;
                for (uint32_t k = 0; k < K; ++k) t[m + size_t(r) * K + k] = uint8_t(int8_t(std::clamp(std::nearbyint(w[k] / sc), -127.0f, 127.0f)));
                memcpy(&t[m + size_t(rows) * K + 4 * r], &sc, 4);
            }
        };
        for (const auto& L : kLayers) {
            const std::string n = L.name;
            const uint32_t C = L.kind != 'd' ? L.Cin : L.Cout, H = C <= 64 ? 2 : C == 160 ? 8 : 4;
            q(n + ".qkv", 96 * H, C), q(n + ".wov", H * C, C), q(n + ".w1", 4 * C, C), q(n + ".w2", C, 4 * C);
        }
        return t;
    }

    // RX 6000 on the Vulkan executor: the one token per lane kernels (pwin_lane.comp, and enc0 / dec0 of pwin_reg_r2.comp
    // with the weights as a uniform buffer) where the set has them: blk_<layer>_l, or _la and _lb for the split layers
    static bool lanes(OsrContext& c, const std::string& n, const char* v) {
        return c.rdna2 && c.gpu->vk() && std::filesystem::exists(c.spv / ("blk_" + n + v + ".spv"));
    }
    std::string kname(OsrContext& c, const std::string& n) const {
        if (lanes(c, n, "_l")) return "blk_" + n + "_l";
        const bool on = i8 && (!i8c64 || n == "enc2" || n == "dec2" || n == "dec1");
        return on && std::filesystem::exists(c.spv / ("blk_" + n + "_i8.spv")) ? "blk_" + n + "_i8" : "blk_" + n;
    }

    // v: the variant reading the game's textures through views (OsrContext::direct_in)
    std::string hl_sfx(bool v) const { return std::string(mvhi ? "_mvhi" : "") + (ldr ? "_ldr" : "") + (tex ? (v ? "_tv" : "_tbv") : v ? "_v" : ""); }
    std::string hl_in(bool v) const { return "hl_input" + hl_sfx(v); }
    std::string hl_out(bool v) const { return (pdl16 ? "hl_output_exp" : "hl_output") + hl_sfx(v); }
    // the output stored into a game texture of another format than rgba16f (OsrContext::plan_views; the K stores in
    // place only with its inputs through views)
    std::string hl_out_p() const { return std::string(pdl16 ? "hl_output_exp" : "hl_output") + (mvhi ? "_mvhi" : "") + (ldr ? "_ldr" : "") + (tex ? "_p_tv" : "_p_v"); }

    // exposure slots as the DLL's host wires them (gpu/shaders/k_expo.comp): HDR: the game texture or the auto
    // exposure (every 2nd call, as ProcessAutoExposure); LDR: none. Returns their address; none in this frame nor in the
    // last: `zeros`, no dispatch
    uint64_t exposure(OsrContext& c, const OsrFrame& fr, bool reset, uint64_t zeros) {
        const float pre = fr.pre_exposure != 0 ? fr.pre_exposure : 1.0f;
        auto pc = [&](int mode, int src, int rs, const OsrTexture& t) {
            PC p;
            p.a(a_col_).a(ae ? a_ae_ : 0).a(a_ex_);
            p.i(int(fr.render_width)).i(int(fr.render_width)).i(int(fr.render_height)).i(int(aw)).i(int(ah));
            p.i(int(gdiv(aw, 16) * gdiv(ah, 16))).i(mode).i(src).i(rs).i(0);
            p.f(1.0f / pre).f(0.18f / (1.0f - 0.18f)).f(1.0f / float(aw * ah)).f(0).i(int(t.x)).i(int(t.y));
            return p;
        };
        if (ae) {
            if (ae_calls++ % 2) return a_ex_ + 32;   // the slots of the frame in between
            const Kernel* k0 = c.direct_in && k_expo_v_ ? k_expo_v_ : k_expo_;
            const PC p0 = pc(0, 2, 0, fr.color), p1 = pc(1, 2, reset ? 1 : 0, fr.color);
            auto* r_col = c.direct_in ? nullptr : r_col_;
            c.gpu->dispatch_sync(*k0, p0.b, p0.n, gdiv(aw, 16), gdiv(ah, 16), 1, {r_col}, {r_ae_});
            c.gpu->dispatch_sync(*k_expo_, p1.b, p1.n, 1, 1, 1, {r_ae_}, {r_ex_});
            return a_ex_;
        }
        const int src = !ldr && fr.exposure.resource ? 1 : 0;
        const bool prev0 = std::exchange(no_expo, !src);
        if (!src && (prev0 || reset)) return zeros;
        const Kernel* k2 = c.direct_expo && k_expo_v_ ? k_expo_v_ : k_expo_;
        const PC p2 = pc(2, src, reset ? 1 : prev0 ? 2 : 0, fr.exposure);
        c.gpu->dispatch_sync(*k2, p2.b, p2.n, 1, 1, 1, {r_ex_}, {r_ex_});
        return a_ex_;
    }

    // the per-frame push constants of the network only change with frame & 7 (window shifts): built once in create,
    // so a frame does no name lookups (they cost ~15 us of the game's render thread)
    void build_network(OsrContext& c, uint64_t frame, std::vector<Disp>& out) {
        const int a = kShiftT[frame & 7][0], bb = kShiftT[frame & 7][1];
        const int s3x = (-4 - 4 * a) & 7, s3y = (-4 - 4 * bb) & 7, s4x = (2 * a - 4) & 7, s4y = (2 * bb - 4) & 7;
        std::map<std::string, std::pair<int, int>> sh = {{"enc0", {4, 4}}, {"enc1", {4, 4}}, {"enc2", {4, 4}}, {"enc3", {s3x, s3y}},
                                                         {"enc4", {s4x, s4y}}, {"dec5", {a, bb}},  {"dec4", {s4x, s4y}}, {"dec3", {s3x, s3y}},
                                                         {"dec2", {4, 4}}, {"dec1", {4, 4}}, {"dec0", {4, 4}}};
        const Buffer& W = (fp8 && wblob_f8.res) ? wblob_f8 : wblob;
        // the linears run inside the blocks: merge (encoders, -> pool_), up (decoders, from the previous low resolution
        // output), pdl head (dec0, -> pdl)
        auto block = [&](const LayerDef& L, const Buffer& src, const Buffer* skip, const Buffer* out2, const char* wf, const char* bf) {
            const std::string n = L.name;
            auto [w, h] = sz[n];
            auto [sx, sy] = sh[n];
            const bool last = n == "dec0";
            static const char* only = getenv("OSR_K_ONLY");   // development: time one layer (output is garbage)
            if (only && n != only) return;
            auto* r_src = res_of(c, src);
            auto* r_skp = skip ? res_of(c, *skip) : nullptr;
            auto* r_out = last ? nullptr : res_of(c, c.B("y_" + n));
            auto* r_o2  = out2 ? res_of(c, *out2) : nullptr;
            const uint32_t gx = gdiv(w + sx, 8), gy = gdiv(h + sy, 8);
            // RX 6000: not the *_t kernels (a real RX 6900 XT gets enc3_t / dec3_t wrong, kit 3 OSR_K_TOKMAX=100000)
            const bool tok = n == "dec5" || (!c.rdna2 && (n == "enc3" || n == "enc4" || n == "dec4" || n == "dec3") && 4 * gx * gy <= tok_max);
            const bool la = lanes(c, n, "_la");   // windows x heads, then windows x halves, whatever their number
            const bool head_split = la || ((n == "enc4" || n == "dec5" || n == "dec4") && 2 * gx * gy <= tok_max);
            const bool run_f8 = !head_split && !tok && fp8 && n != "enc0" && n != "dec5" && n != "dec0" && fp8_skip.find(n) == std::string::npos;
            PC pc;
            pc.a(src).a(skip ? skip->addr : 0).a(last ? 0 : c.B("y_" + n).addr).a(W);
            pc.i(int(w)).i(int(h)).i(sx).i(sy);
            // enc0 / dec0 (pwin_reg.comp): M_h = Wo_h Wv_h in place of Wo, and enc0's f16 embedding as g1
            for (const char* p : {".qkv", ".wo", ".w1", ".w2", ".tab", ".bo", ".b1", ".b2"})
                pc.i(int(blob.at(n + (!strcmp(p, ".wo") && blob.off.count(n + ".wov") ? ".wov" : p))));
            pc.i(int(blob.at("enc0.we"))).i(int(blob.at("enc0.be")));
            pc.i(int(blob.at(n == "enc0" ? "enc0.weh" : n + ".g1"))).i(int(blob.at(n + ".g2")));
            pc.a(out2 ? out2->addr : 0).i(wf ? int(blob.at(n + wf)) : 0).i(bf ? int(blob.at(n + bf)) : 0);
            pc.i(last ? int(pdl16 ? wp16_off : blob.at("dec0.wp")) : 0).i(last ? int(pdl16 ? bp16_off : blob.at("dec0.bp")) : 0);
            // enc4, dec5 and dec4 with up to half a round of windows (measured on 64 CUs: up to 24 at 1440p, not
            // enc3 / dec3 with 40-77): two dispatches, the attention by window and head (pwin_head.comp), then Wo, the
            // MLP and the output by window and token block (pwin_tok.comp OBUF). Same bits
            if (head_split) {
                auto* r_ho = res_of(c, "hobuf");
                auto* r_hx = res_of(c, "hxbuf");
                pc.a(c.B("hobuf").addr).a(c.B("hxbuf").addr);
                pc.a(wbt.res ? wbt.addr : 0);
                out.push_back({&c.K("blk_" + n + (la ? "_la" : "_a")), pc, gx, gy, n == "dec5" ? 8u : 4u, {r_src, r_skp, nullptr, nullptr}, {r_ho, r_hx}});
                out.push_back({&c.K("blk_" + n + (la ? "_lb" : "_b")), pc, gx, gy, la ? 2u : 4u, {r_src, r_skp, r_ho, r_hx}, {r_out, r_o2}});
                return;
            }
            if (run_f8) {
                auto [wo8, so8] = f8_off.at(n);
                if (wbf8_w64.res && w64_layer_on(n)) {
                    pc.a(wbf8_w64.addr + wo8).a(wsf8.addr + so8).a(0);
                    out.push_back({&k64(c, "blk_" + n + "_f8_w64"), pc, gx, gy, 1u, {r_src, r_skp, nullptr, nullptr}, {r_out, r_o2}, -1, false, 136u});
                    return;
                }
                pc.a(wbf8.addr + wo8).a(wsf8.addr + so8).a(wbt.res ? wbt.addr : 0);
                out.push_back({&c.K("blk_" + n + "_f8"), pc, gx, gy, 1u, {r_src, r_skp, nullptr, nullptr}, {r_out, r_o2}});
                return;
            }
            if ((n == "enc0" || n == "dec0") && wbt.res && w64_layer_on(n)) {
                pc.a(0).a(0).a(wbt.addr);
                const std::string kn = (n == "enc0") ? "blk_enc0_w64" : (pdl16 ? "blk_dec0_pdl16_w64" : "blk_dec0_w64");
                out.push_back({&k64(c, kn), pc, gx, gy, 1u, {r_src, r_skp, nullptr, nullptr}, {r_out, r_o2}, -1, false, 120u});
                return;
            }
            if (!head_split && !tok && wbt.res && w64_layer_on(n) &&
                (n == "enc1" || n == "enc2" || n == "dec2" || n == "dec1")) {
                pc.a(0).a(0).a(wbt.addr);
                out.push_back({&k64(c, "blk_" + n + "_w64"), pc, gx, gy, 1u, {r_src, r_skp, nullptr, nullptr}, {r_out, r_o2}, -1, false, 120u});
                return;
            }
            pc.a(0).a(0).a(wbt.res ? wbt.addr : wq.res ? wq.addr : 0);   // the tile-major (or int8) copy after the head buffers' place
            out.push_back({&c.K(last && pdl16 ? "blk_dec0_pdl16" : (tok && n != "dec5" ? "blk_" + n + "_t" : kname(c, n))), pc, gx, gy, tok ? 4u : 1u, {r_src, r_skp, nullptr, nullptr}, {r_out, r_o2}});
        };
        const Buffer* src = &c.B("x16");
        for (int i = 0; i < 5; ++i) {
            const std::string n = kLayers[i].name;
            block(kLayers[i], *src, nullptr, &c.B("pool_" + n), ".wm", ".bm");
            src = &c.B("pool_" + n);
        }
        block(kLayers[5], *src, nullptr, nullptr, nullptr, nullptr);
        src = &c.B("y_dec5");
        for (int i = 6; i < 11; ++i) {
            const LayerDef& L = kLayers[i];
            const std::string n = L.name, e = std::string("enc") + n.substr(3);
            block(L, *src, &c.B("y_" + e), i == 10 ? &c.B("pdl") : nullptr, ".wu", ".bu");
            if (i < 10) src = &c.B("y_" + n);
        }
        flow_cfg[frame & 7].clear();
        if (k_flow && flow_buf.res && out.size() >= 6 && w64_layer_on("enc0") && w64_layer_on("enc1") && w64_layer_on("enc2") &&
            w64_layer_on("dec2") && w64_layer_on("dec1") && w64_layer_on("dec0")) {
            // Wire 2D 3x3 Flow on enc0(0)->enc1(1)->enc2(2) and dec2(n-3)->dec1(n-2)->dec0(n-1)
            const int n_disp = int(out.size());
            const int idx_e[3] = {0, 1, 2};
            const int idx_d[3] = {n_disp - 3, n_disp - 2, n_disp - 1};
            auto sh = [&](int idx) -> std::pair<int, int> {
                int sx = 0, sy = 0;
                memcpy(&sx, out[idx].pc.b + 40, 4);
                memcpy(&sy, out[idx].pc.b + 44, 4);
                return {sx, sy};
            };
            auto add_slot = [&](int di, int wait_id, int sig_id, int up_di, int mode) {
                FlowSlotCfg cfg;
                cfg.wait_id = wait_id;
                cfg.sig_id = sig_id;
                cfg.nx_mode = (int(out[di].gx) << 2) | mode;
                if (wait_id >= 0) {
                    auto [usx, usy] = sh(up_di);
                    auto [sx, sy] = sh(di);
                    cfg.unx = int(out[up_di].gx);
                    cfg.uny = int(out[up_di].gy);
                    cfg.ux_off = (mode == 1) ? (-sx + (usx >> 1)) : (-(sx >> 1) + usx);
                    cfg.uy_off = (mode == 1) ? (-sy + (usy >> 1)) : (-(sy >> 1) + usy);
                }
                const int sl = int(flow_cfg[frame & 7].size());
                flow_cfg[frame & 7].push_back(cfg);
                out[di].flow_slot = sl;
                out[di].flow_wait = (wait_id >= 0);
            };
            if (out[idx_e[0]].flow_pc_off > 0 && out[idx_e[1]].flow_pc_off > 0 && out[idx_e[2]].flow_pc_off > 0) {
                add_slot(idx_e[0], -1, 0, -1, 1);
                add_slot(idx_e[1],  0, 1, idx_e[0], 1);
                add_slot(idx_e[2],  1, -1, idx_e[1], 1);
            }
            if (out[idx_d[0]].flow_pc_off > 0 && out[idx_d[1]].flow_pc_off > 0 && out[idx_d[2]].flow_pc_off > 0) {
                add_slot(idx_d[0], -1, 2, -1, 2);
                add_slot(idx_d[1],  2, 3, idx_d[0], 2);
                add_slot(idx_d[2],  3, -1, idx_d[1], 2);
            }
        }
    }

    // OSR_K_STATS=1 (test kits): each stage's buffer as frames 0 and 1 left it, logged at the start of the next frame
    // (the host has waited for it by then: osr_rt_validate does). f16 values: mean, mean |x|, max |x|, non-finite, FNV-1a
    void stats(OsrContext& c) override {
        static const bool on = getenv("OSR_K_STATS") != nullptr;
        if (!on || (c.frames != 1 && c.frames != 2)) return;
        auto one = [&](const std::string& n, const Buffer& b) {
            if (!b.res) return;
            std::vector<uint16_t> h(size_t(b.size / 2));
            c.gpu->download(b, h.data(), h.size() * 2);
            double s = 0, a = 0, m = 0;
            uint64_t bad = 0, fnv = 14695981039346656037ull;
            for (uint16_t v : h) {
                fnv = (fnv ^ v) * 1099511628211ull;
                if ((v & 0x7C00u) == 0x7C00u) {
                    ++bad;
                    continue;
                }
                const double x = std::ldexp(double((v >> 10 & 31) ? (v & 1023) | 1024 : (v & 1023)), std::max(int(v >> 10 & 31), 1) - 25) * (v & 0x8000u ? -1 : 1);
                s += x, a += std::abs(x), m = std::max(m, std::abs(x));
            }
            c.log("stats frame %llu %s: %zu values, mean %.6g, mean |x| %.6g, max |x| %.6g, nonfinite %llu, fnv %016llx", (unsigned long long)(c.frames - 1),
                  n.c_str(), h.size(), s / double(h.size()), a / double(h.size()), m, (unsigned long long)bad, (unsigned long long)fnv);
        };
        one("x16", c.B("x16"));
        for (const auto& L : kLayers)
            if (strcmp(L.name, "dec0")) one(std::string("y_") + L.name, c.B(std::string("y_") + L.name));
        one("pdl", c.B("pdl")), one("hidden", c.B("hidden"));
        if (!tex) one("chroma", chroma[cur]), one("luma", luma[cur]);
        one("out", c.B("out"));
    }

    void evaluate(OsrContext& c, const OsrFrame& fr, bool reset, uint32_t slot) override {
        if (!c.direct_in && (!a_col_ || !r_col_)) {
            const Buffer& bc = c.B("color"), &bd = c.B("depth"), &bm = c.B("mv");
            a_col_ = bc.addr, r_col_ = res_of(c, bc);
            a_dep_ = bd.addr, r_dep_ = res_of(c, bd);
            a_mv_  = bm.addr, r_mv_  = res_of(c, bm);
        }
        if (!c.direct_out && c.ofmt == F_RGBA16F && (!a_out_ || !r_out_)) {
            const Buffer& bo = c.B("out");
            a_out_ = bo.addr, r_out_ = res_of(c, bo);
        }
        const uint32_t rw = fr.render_width, rh = fr.render_height, ow = c.ow, oh = c.oh, nw = c.nw, nh = c.nh;
        // parameters (values as gpu/tools/hl_hand.py from the host structs of ref-impl/pwin/hiluma.py)
        const double sx = double(rw) / ow, sy = double(rh) / oh;
        const double mvx = fr.mv_scale_x != 0 ? fr.mv_scale_x : 1.0, mvy = fr.mv_scale_y != 0 ? fr.mv_scale_y : 1.0;
        const int dinv = (c.flags & OSR_CREATE_DEPTH_INVERTED) ? 1 : 0;
        // exposure factors (DLL: f1 = f2 = exposure scale with HDR, 1 with LDR; the LDR kernels read neither)
        const float pre = ldr || fr.pre_exposure == 0 ? 1.0f : fr.pre_exposure;
        const float es = ldr || fr.exposure_scale == 0 ? 1.0f : fr.exposure_scale;
        const int lrow = filter_row(int(rw), int(rh), int(ow), int(oh));
        // a NaN or infinite jitter from the game would index the output kernel's LDS tile out of range: taken as 0
        const float jx = std::isfinite(fr.jitter_x) ? fr.jitter_x : 0.0f, jy = std::isfinite(fr.jitter_y) ? fr.jitter_y : 0.0f;
        uint8_t* pin = c.slot_ptr(slot);
        memset(pin, 0, 1024);
        const uint64_t expo = exposure(c, fr, reset, c.slot_addr(slot) + 960);
        {
            Blk p{pin};
            const double x6 = 0.5 / (ow * 0.5), x7 = 0.5 / (oh * 0.5);
            p.f2(0, rw * x6, rh * x7);
            p.f2(8, jx, jy);
            if (mvhi) p.f2(16, mvx, mvy);   // vectors already in output pixels (host: InMVScale x output / output)
            else p.f2(16, double(float(1.0 / sx)) * mvx, double(float(1.0 / sy)) * mvy);
            p.f2(24, 0, 0);
            p.f2(32, double(ow) / ow * x6, double(oh) / oh16 * x7);
            p.f2(40, x6, x7);
            p.f2(48, 0.25 / nw, 0.25 / nh);
            p.f2(56, es, es), p.f2(64, pre, double(1.0f / pre));   // (f1, f2), (pre, 1 / pre)
            p.f1(72, 9.999999747378752e-05);
            p.f1(156, 0.2);   // LDR floor of 1 - Y
            p.i(76, {reset ? 1 : 0});
            const int rx = int(rw) - 1, ry = int(rh) - 1;
            p.i(80, {0, 0, rx, ry, 0, 0, rx, ry, 0, 0, rx, ry});
            p.i(128, {int(nw), int(rw), int(ow16), int(oh16), int(nh), dinv, int(ow)});
            if (mvhi) p.i(112, {0, 0, int(ow) - 1, int(oh) - 1});   // motion rect and pitch at output size
            p.a(160, a_col_), p.a(168, a_dep_), p.a(176, a_mv_), p.a(184, expo);
            p.a(192, chroma[cur].addr), p.a(200, a_hid_), p.a(208, a_x16_);
            if (c.direct_in)   // views: the rects index the game's textures from their subrect origin
                p.i(216, {int(fr.color.x), int(fr.color.y), int(fr.depth.x), int(fr.depth.y), int(fr.motion.x), int(fr.motion.y)});
        }
        const bool pk = c.ofmt != F_RGBA16F;
        const Buffer* b_raw_out = (pk && !c.direct_out) ? &c.B("raw_out") : nullptr;
        {
            Blk p{pin + 512};
            if (mvhi) {   // InMVScale / (output x (1 / output)) in f32, as the host
                const float ux = float(ow) * (1.0f / float(ow)), uy = float(oh) * (1.0f / float(oh));
                p.f2(0, double(float(mvx / ux)), double(float(mvy / uy)));
            } else p.f2(0, double(float(1.0 / sx)) * mvx, double(float(1.0 / sy)) * mvy);
            p.f2(8, 0, 0);
            p.f2(16, jx - 0.5, jy - 0.5);
            p.f2(24, sx, sy);
            p.f2(32, sx * 0.5, sy * 0.5);
            p.f2(40, ow * 0.5 / ow, oh * 0.5 / oh);
            p.f2(48, 1.0 / ow16, 1.0 / oh16);
            p.f2(56, 1.0 / ow, 1.0 / oh);
            p.f2(64, es, pre);
            p.f1(72, double(1.0f / pre)), p.f1(76, 1.37), p.f1(80, 0.02), p.f1(84, half_val(0.02));
            p.i(88, {reset ? 1 : 0, dinv});
            const int rx = int(rw) - 1, ry = int(rh) - 1;
            p.i(96, {0, 0, rx, ry, 0, 0, rx, ry, 0, 0, rx, ry});
            p.i(144, {0, 0, int(ow), int(oh)});
            // other output formats: hl_output stores the game's format into raw_out (rows of pitch_of bytes)
            p.i(160, {int(nw), int(nh), int(rw), int(pk ? pitch_of(ow, c.ofmt) : c.opitch), int(ow16), int(oh16), int(ow), pk ? int(c.ofmt) : 0});
            if (mvhi) p.i(112, {0, 0, int(ow) - 1, int(oh) - 1});
            float hc[8] = {half_val(0.04), half_val(1.0 / (1.0 - 0.04)), half_val(8.000800132751465), half_val(-8.0 / (sx * 0.5)),
                           half_val(-8.0 / (sy * 0.5)), 0, 0, 0};
            memcpy(pin + 512 + 192, hc, sizeof hc);
            p.a(224, a_col_), p.a(232, a_dep_), p.a(240, a_mv_), p.a(248, expo);
            p.a(256, chroma[cur].addr), p.a(264, luma[cur].addr), p.a(272, a_pdl_);
            p.a(280, lut.addr + uint64_t(lrow) * 2048 * 16);
            p.a(288, chroma[1 - cur].addr), p.a(296, luma[1 - cur].addr), p.a(304, a_hid_), p.a(312, b_raw_out ? b_raw_out->addr : a_out_);
            if (c.direct_in) p.i(320, {int(fr.color.x), int(fr.color.y), int(fr.depth.x), int(fr.depth.y), int(fr.motion.x), int(fr.motion.y)});
            if (c.direct_out) p.i(144, {int(fr.output.x), int(fr.output.y), int(ow), int(oh)}), p.i(344, {1});   // stored at the subrect
        }
        if (tex) {
            const auto R = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, U = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            c.gpu->srv(static_cast<ID3D12Resource*>(chroma[cur].res), 3, DXGI_FORMAT_R16G16B16A16_FLOAT);
            c.gpu->srv(static_cast<ID3D12Resource*>(luma[cur].res), 4, DXGI_FORMAT_R16_FLOAT);
            c.gpu->uav(static_cast<ID3D12Resource*>(chroma[1 - cur].res), kViewSrvs + 1, DXGI_FORMAT_R16G16B16A16_FLOAT);
            c.gpu->uav(static_cast<ID3D12Resource*>(luma[1 - cur].res), kViewSrvs + 2, DXGI_FORMAT_R16_FLOAT);
            c.gpu->move(chroma[cur], tst_c[cur], R);
            c.gpu->move(luma[cur], tst_l[cur], R);
            c.gpu->move(chroma[1 - cur], tst_c[1 - cur], U);
            c.gpu->move(luma[1 - cur], tst_l[1 - cur], U);
        }
        const PC pc_in = PC().a(c.slot_addr(slot));
        auto* r_col = c.direct_in ? nullptr : r_col_;
        auto* r_dep = c.direct_in ? nullptr : r_dep_;
        auto* r_mv  = c.direct_in ? nullptr : r_mv_;
        auto* r_ch0 = tex ? nullptr : static_cast<ID3D12Resource*>(chroma[cur].res);
        auto* r_ch1 = tex ? nullptr : static_cast<ID3D12Resource*>(chroma[1 - cur].res);
        auto* r_lu0 = tex ? nullptr : static_cast<ID3D12Resource*>(luma[cur].res);
        auto* r_lu1 = tex ? nullptr : static_cast<ID3D12Resource*>(luma[1 - cur].res);
        c.gpu->dispatch_sync(*k_in_[c.direct_in ? 1 : 0], pc_in.b, pc_in.n, gdiv(4 * nw, 16), gdiv(2 * nh, 32), 1,
                             {r_col, r_dep, r_mv, r_ex_, r_ch0, r_hid_}, {r_x16_});
        c.gpu->stamp();
        const int fidx = int(c.frames & 7);
        const uint32_t epoch = uint32_t(c.frames) + 1u;
        const bool use_flow = k_flow && flow_buf.res && !flow_cfg[fidx].empty();
        if (use_flow) {
            for (size_t s = 0; s < flow_cfg[fidx].size(); ++s) {
                const FlowSlotCfg& cfg = flow_cfg[fidx][s];
                Blk fp{pin + 256 + 40 * s};
                fp.a(0, cfg.wait_id >= 0 ? flow_buf.addr + flow_off[cfg.wait_id] : 0ull);
                fp.a(8, cfg.sig_id >= 0 ? flow_buf.addr + flow_off[cfg.sig_id] : 0ull);
                fp.i(16, {cfg.unx, cfg.uny, cfg.ux_off, cfg.uy_off, cfg.nx_mode, int(epoch)});
            }
        }
        for (const Disp& d : net[fidx]) {
            if (use_flow && d.flow_slot >= 0) {
                PC pc = d.pc;
                const uint64_t faddr = c.slot_addr(slot) + 256ull + 40ull * uint64_t(d.flow_slot);
                memcpy(pc.b + d.flow_pc_off, &faddr, 8);
                if (d.flow_wait) {
                    c.gpu->clear_tracked();
                    c.gpu->dispatch(*d.k, pc.b, pc.n, d.gx, d.gy, d.gz);
                } else {
                    c.gpu->dispatch_sync(*d.k, pc.b, pc.n, d.gx, d.gy, d.gz,
                                         {d.r_in[0], d.r_in[1], d.r_in[2], d.r_in[3]}, {d.r_out[0], d.r_out[1]});
                }
            } else {
                c.gpu->dispatch_sync(*d.k, d.pc.b, d.pc.n, d.gx, d.gy, d.gz,
                                     {d.r_in[0], d.r_in[1], d.r_in[2], d.r_in[3]}, {d.r_out[0], d.r_out[1]});
            }
        }
        c.gpu->stamp();
        const PC pc_out = PC().a(c.slot_addr(slot) + 512);
        const Kernel* ko = (c.direct_out && c.ofmt != F_RGBA16F && k_out_p_) ? k_out_p_ : k_out_[c.direct_in ? 1 : 0];
        auto* r_dst = c.direct_out ? static_cast<ID3D12Resource*>(fr.output.resource)
                                   : (b_raw_out ? static_cast<ID3D12Resource*>(b_raw_out->res) : r_out_);
        c.gpu->dispatch_sync(*ko, pc_out.b, pc_out.n, ow16 / 16, oh16 / 16, 1,
                             {r_col, r_dep, r_mv, r_ex_, r_pdl_, r_ch0, r_lu0}, {r_dst, r_ch1, r_lu1, r_hid_});
        cur ^= 1;
    }
};

}  // namespace

std::unique_ptr<Model> make_model_k() { return std::make_unique<ModelK>(); }

void check_k_weights(const std::wstring& dlss) {
    Blob b;
    std::string l;
    load_k_blob(dlss, b, l);
}

}  // namespace osr
