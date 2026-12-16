// SPDX-License-Identifier: GPL-3.0-or-later
// Preset K (DLSS SR "K", PaddedWindow transformer): hiluma input (hand-written), the 11-layer network
// (gpu/tools/net_fast.py record()), hiluma output (hand-written). Temporal state (chroma / luma history in ping-pong,
// hidden state) lives here. docs/FASE4-K-RUNTIME.md. Moved out of runtime.cpp unchanged (bit exact with the Vulkan
// harness, tools/sr_rt.py).
#include "context.hpp"

#include <cmath>
#include <mutex>
#include <stdexcept>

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

// The weights blob and the filter table never change: one copy on the GPU per
// (owning device + instance token, preset, architecture variant, model content SHA-256), shared by contexts that match.
// Freed with the last context; that context holds the device.
struct SharedWeights {
    Buffer wblob, lut, wbt;
    int refs = 0;
};
std::mutex g_sw_m;
std::map<SharedWeightKey, SharedWeights> g_sw;

struct ModelK : Model {
    Blob blob;
    Buffer wblob, lut, wbt;   // g_sw's while shared, else owned directly
    bool weights_shared = false;
    SharedWeightKey sw_key{};
    uint32_t ow16 = 0, oh16 = 0;
    uint32_t tok_max = 64;   // workgroups in one round of the GPU: pwin_tok.comp up to there (build_network)
    std::map<std::string, std::pair<uint32_t, uint32_t>> sz;   // block size of every layer
    Buffer chroma[2], luma[2];
    int cur = 0;
    struct Disp {
        const Kernel* k;
        PC pc;
        uint32_t gx, gy, gz;
    };
    std::vector<Disp> net[8];   // the block dispatches of each window-shift phase (frame & 7), recorded once in create

    bool mvhi = false;   // motion vectors at output resolution (MVLowRes off): hl_*_mvhi kernels
    bool ldr = false;    // colour already tone mapped (IsHDR off): hl_*_ldr kernels
    bool ae = false;     // auto exposure (HDR only, as the DLL)
    uint64_t ae_calls = 0;
    uint32_t aw = 0, ah = 0;   // auto exposure luma grid

    uint32_t preset() const override { return OSR_PRESET_K; }
    void check_flags(uint32_t flags) const override {
        (void)flags;   // HDR and LDR colour, motion vectors at render or output resolution, both depth conventions
    }
    bool needs_depth(uint32_t flags) const override { return (flags & OSR_CREATE_MV_LOW_RES) != 0; }
    // the auto exposure reads the ingested colour: copies then
    bool views(uint32_t flags) const override { return !((flags & OSR_CREATE_HDR) && (flags & OSR_CREATE_AUTO_EXPOSURE)); }
    void destroy(OsrContext& c) override {
        for (Buffer* x : {&chroma[0], &chroma[1], &luma[0], &luma[1]})
            if (x->res) c.gpu->destroy(*x);
        if (weights_shared) {
            std::lock_guard<std::mutex> l(g_sw_m);
            auto it = g_sw.find(sw_key);
            if (it != g_sw.end() && --it->second.refs == 0) {
                c.gpu->destroy(it->second.wblob), c.gpu->destroy(it->second.lut);
                if (it->second.wbt.res) c.gpu->destroy(it->second.wbt);
                g_sw.erase(it);
            }
            weights_shared = false;
            wblob = lut = wbt = Buffer{};
        } else {
            for (Buffer* x : {&wblob, &lut, &wbt})
                if (x->res) c.gpu->destroy(*x);
        }
    }

    void create(OsrContext& c, const std::wstring& dlss) override {
        auto al = [](double v) { return std::max<uint32_t>(uint32_t(std::ceil(v / 64.0)) * 64, 512); };
        c.nw = al(0.5 * c.ow) / 2, c.nh = al(0.5 * c.oh) / 2;
        ow16 = (c.ow + 15) / 16 * 16, oh16 = (c.oh + 15) / 16 * 16;
        std::string wl;
        load_k_blob(dlss, blob, wl, c.cache_root);
        c.log("%s", wl.c_str());
        c.weights_by_content = blob.by_content;
        const uint64_t N = uint64_t(c.nw) * c.nh;
        c.mk("x16", N * 32), c.mk("pdl", N * 80), c.mk("hidden", N * 8);
        for (int i = 0; i < 2; ++i) chroma[i] = c.gpu->create(uint64_t(ow16) * oh16 * 8), luma[i] = c.gpu->create(uint64_t(ow16) * oh16 * 8);
        static const std::vector<uint16_t> table = filter_table();   // the same for every context
        auto upload_k_weights = [&](Buffer& wb_out, Buffer& lut_out, Buffer& wbt_out) {
            std::vector<uint8_t> t;
            std::vector<D3dGpu::UploadItem> batch;
            wb_out = c.gpu->create(blob.bytes.size());
            batch.push_back({wb_out, blob.bytes.data(), blob.bytes.size(), 0});
            lut_out = c.gpu->create(table.size() * 2);
            batch.push_back({lut_out, table.data(), table.size() * 2, 0});
            if (!c.rdna3 && !c.rdna2) {   // the RX 9000 kernels (pwin_reg.comp TM) read the matrices from a tile-major copy
                t = tile_major();
                wbt_out = c.gpu->create(t.size());
                batch.push_back({wbt_out, t.data(), t.size(), 0});
            }
            c.gpu->upload_batch(batch);
        };
        const uint64_t dev_tok = c.gpu->vk() ? 0 : device_identity_token(c.gpu->d3d());
        if (dev_tok != 0) {
            const uint32_t vflags = (c.rdna3 ? 1u : 0u) | (c.rdna2 ? 2u : 0u);
            sw_key = SharedWeightKey{c.gpu->d3d(), dev_tok, OSR_PRESET_K, vflags,
                                     uint64_t(blob.bytes.size()), sha256_bytes(blob.bytes.data(), blob.bytes.size())};
            std::lock_guard<std::mutex> l(g_sw_m);
            SharedWeights& s = g_sw[sw_key];
            if (!s.refs) {
                try {
                    upload_k_weights(s.wblob, s.lut, s.wbt);
                } catch (...) {
                    for (Buffer* x : {&s.wblob, &s.lut, &s.wbt})
                        if (x->res) c.gpu->destroy(*x);
                    g_sw.erase(sw_key);
                    throw;
                }
            }
            ++s.refs;
            weights_shared = true;
            wblob = s.wblob, lut = s.lut, wbt = s.wbt;
        } else {
            try {
                upload_k_weights(wblob, lut, wbt);
            } catch (...) {
                for (Buffer* x : {&wblob, &lut, &wbt})
                    if (x->res) c.gpu->destroy(*x);
                throw;
            }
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
            for (const auto& L : kLayers) {
                auto [lw, lh] = sz[L.name];
                const int C = L.kind != 'd' ? L.Cin : L.Cout;
                // the up projections and the last decoder's output (pdl head fused in) stay inside the blocks
                if (strcmp(L.name, "dec0")) c.mk(std::string("y_") + L.name, uint64_t(lw) * lh * C * 2);
                if (L.kind == 'e') c.mk(std::string("pool_") + L.name, uint64_t(lw / 2) * (lh / 2) * L.Cout * 2);
            }
        }
        for (const auto& L : kLayers) c.K(std::string("blk_") + L.name);
        for (const char* n : {"enc3", "enc4", "dec4", "dec3"}) c.K(std::string("blk_") + n + "_t");
        {   // layers split by head (build_network): O of every head ([window][head][token block][16][32] f16) and
            // dec4's tokens after the up projection (pwin_head.comp -> pwin_tok.comp OBUF)
            uint64_t ob = 0;
            for (const char* n : {"enc4", "dec5", "dec4"}) {
                auto [w, h] = sz[n];
                ob = std::max<uint64_t>(ob, uint64_t(gdiv(w + 7, 8)) * gdiv(h + 7, 8) * (n[3] == '5' ? 8 : 4) * 4 * 512 * 2);
                c.K(std::string("blk_") + n + "_a"), c.K(std::string("blk_") + n + "_b");
            }
            auto [w4, h4] = sz["dec4"];
            c.mk("hobuf", ob), c.mk("hxbuf", uint64_t(gdiv(w4 + 7, 8)) * gdiv(h4 + 7, 8) * 64 * 128 * 2);
        }
        // pwin_tok.comp takes 45-62 KB of LDS: one workgroup per CU (2 per WGP of 128 KB), so one round of the GPU
        // is as many workgroups as CUs. Unknown units: 64 (RX 9070 XT, where the rule was measured)
        const uint32_t cus = c.gpu->compute_units();
        tok_max = cus ? cus : 64;
        if (const char* e = getenv("OSR_K_TOKMAX")) tok_max = uint32_t(atoi(e));   // tests: the pwin_tok / pwin_head choice of another GPU size
        c.log("compute units: %u%s", cus, cus ? "" : " (unknown, 64 assumed)");
        for (int f = 0; f < 8; ++f) build_network(c, f, net[f]);
        mvhi = !(c.flags & OSR_CREATE_MV_LOW_RES);
        ldr = !(c.flags & OSR_CREATE_HDR);
        ae = !ldr && (c.flags & OSR_CREATE_AUTO_EXPOSURE);
        // auto exposure grid: max(render / 2, 256) per axis (DLL 0x6c0b0)
        aw = std::max<uint32_t>(c.mw / 2, 256), ah = std::max<uint32_t>(c.mh / 2, 256);
        if (ae) c.mk("ae_part", uint64_t(gdiv(aw, 16)) * gdiv(ah, 16) * 4);
        c.K(hl_in(false)), c.K(hl_out(false)), c.K("k_expo");
        if (c.views_ok) c.K(hl_in(true)), c.K(hl_out(true));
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
        return t;
    }

    // v: the variant reading the game's textures through views (OsrContext::direct_in)
    std::string hl_in(bool v) const { return std::string("hl_input") + (mvhi ? "_mvhi" : "") + (ldr ? "_ldr" : "") + (v ? "_v" : ""); }
    std::string hl_out(bool v) const { return std::string("hl_output") + (mvhi ? "_mvhi" : "") + (ldr ? "_ldr" : "") + (v ? "_v" : ""); }

    // exposure slots as the DLL's host wires them (gpu/shaders/k_expo.comp): HDR: the game texture or the auto
    // exposure (every 2nd call, as ProcessAutoExposure); LDR: none
    void exposure(OsrContext& c, const OsrFrame& fr, bool reset) {
        const float pre = fr.pre_exposure != 0 ? fr.pre_exposure : 1.0f;
        auto pc = [&](int mode, int src) {
            PC p;
            p.a(c.B("color")).a(ae ? c.B("ae_part").addr : 0).a(c.B("expo"));
            p.i(int(fr.render_width)).i(int(fr.render_width)).i(int(fr.render_height)).i(int(aw)).i(int(ah));
            p.i(int(gdiv(aw, 16) * gdiv(ah, 16))).i(mode).i(src).i(reset ? 1 : 0).i(0);
            p.f(1.0f / pre).f(0.18f / (1.0f - 0.18f)).f(1.0f / float(aw * ah)).f(0);
            return p;
        };
        int src = 0;
        if (ae) {
            src = 2;
            if (ae_calls++ % 2 == 0) {
                c.run("k_expo", gdiv(aw, 16), gdiv(ah, 16), pc(0, 2));
                c.run("k_expo", 1, 1, pc(1, 2));
            }
        } else if (!ldr && fr.exposure.resource) src = 1;
        c.run("k_expo", 1, 1, pc(2, src));
    }

    // the per-frame push constants of the network only change with frame & 7 (window shifts): built once in create,
    // so a frame does no name lookups (they cost ~15 us of the game's render thread)
    void build_network(OsrContext& c, uint64_t frame, std::vector<Disp>& out) {
        const int a = kShiftT[frame & 7][0], bb = kShiftT[frame & 7][1];
        const int s3x = (-4 - 4 * a) & 7, s3y = (-4 - 4 * bb) & 7, s4x = (2 * a - 4) & 7, s4y = (2 * bb - 4) & 7;
        std::map<std::string, std::pair<int, int>> sh = {{"enc0", {4, 4}}, {"enc1", {4, 4}}, {"enc2", {4, 4}}, {"enc3", {s3x, s3y}},
                                                         {"enc4", {s4x, s4y}}, {"dec5", {a, bb}},  {"dec4", {s4x, s4y}}, {"dec3", {s3x, s3y}},
                                                         {"dec2", {4, 4}}, {"dec1", {4, 4}}, {"dec0", {4, 4}}};
        const Buffer& W = wblob;
        // the linears run inside the blocks: merge (encoders, -> pool_), up (decoders, from the previous low resolution
        // output), pdl head (dec0, -> pdl)
        auto block = [&](const LayerDef& L, const Buffer& src, const Buffer* skip, uint64_t out2, const char* wf, const char* bf) {
            const std::string n = L.name;
            auto [w, h] = sz[n];
            auto [sx, sy] = sh[n];
            const bool last = n == "dec0";
            static const char* only = getenv("OSR_K_ONLY");   // development: time one layer (output is garbage)
            if (only && n != only) return;
            PC pc;
            pc.a(src).a(skip ? skip->addr : 0).a(last ? 0 : c.B("y_" + n).addr).a(W);
            pc.i(int(w)).i(int(h)).i(sx).i(sy);
            // enc0 / dec0 (pwin_reg.comp): M_h = Wo_h Wv_h in place of Wo, and enc0's f16 embedding as g1
            for (const char* p : {".qkv", ".wo", ".w1", ".w2", ".tab", ".bo", ".b1", ".b2"})
                pc.i(int(blob.at(n + (!strcmp(p, ".wo") && blob.off.count(n + ".wov") ? ".wov" : p))));
            pc.i(int(blob.at("enc0.we"))).i(int(blob.at("enc0.be")));
            pc.i(int(blob.at(n == "enc0" ? "enc0.weh" : n + ".g1"))).i(int(blob.at(n + ".g2")));
            pc.a(out2).i(wf ? int(blob.at(n + wf)) : 0).i(bf ? int(blob.at(n + bf)) : 0);
            pc.i(last ? int(blob.at("dec0.wp")) : 0).i(last ? int(blob.at("dec0.bp")) : 0);
            // dec5 always, and the other low resolution layers while 4 workgroups per window fit in one round of the
            // GPU, one per CU (measured on 64 CUs: enc4/dec4 gain with 48-60 workgroups at 1080p and lose with 72-96 at
            // 1440p, enc3/dec3 lose with 160+): pwin_tok.comp, one workgroup per window and block of 16 tokens. Same
            // bits either way.
            const uint32_t gx = gdiv(w + sx, 8), gy = gdiv(h + sy, 8);
            // RX 6000: not the *_t kernels (a real RX 6900 XT gets enc3_t / dec3_t wrong, kit 3 OSR_K_TOKMAX=100000)
            const bool tok = n == "dec5" || (!c.rdna2 && (n == "enc3" || n == "enc4" || n == "dec4" || n == "dec3") && 4 * gx * gy <= tok_max);
            // enc4, dec5 and dec4 with up to half a round of windows (measured on 64 CUs: up to 24 at 1440p, not
            // enc3 / dec3 with 40-77): two dispatches, the attention by window and head (pwin_head.comp), then Wo, the
            // MLP and the output by window and token block (pwin_tok.comp OBUF). Same bits
            if ((n == "enc4" || n == "dec5" || n == "dec4") && 2 * gx * gy <= tok_max) {
                pc.a(c.B("hobuf").addr).a(c.B("hxbuf").addr);
                pc.a(wbt.res ? wbt.addr : 0);
                out.push_back({&c.K("blk_" + n + "_a"), pc, gx, gy, n == "dec5" ? 8u : 4u});
                out.push_back({&c.K("blk_" + n + "_b"), pc, gx, gy, 4u});
                return;
            }
            pc.a(0).a(0).a(wbt.res ? wbt.addr : 0);   // the tile-major copy after the head buffers' place
            out.push_back({&c.K("blk_" + n + (tok && n != "dec5" ? "_t" : "")), pc, gx, gy, tok ? 4u : 1u});
        };
        const Buffer* src = &c.B("x16");
        for (int i = 0; i < 5; ++i) {
            const std::string n = kLayers[i].name;
            block(kLayers[i], *src, nullptr, c.B("pool_" + n).addr, ".wm", ".bm");
            src = &c.B("pool_" + n);
        }
        block(kLayers[5], *src, nullptr, 0, nullptr, nullptr);
        src = &c.B("y_dec5");
        for (int i = 6; i < 11; ++i) {
            const LayerDef& L = kLayers[i];
            const std::string n = L.name, e = std::string("enc") + n.substr(3);
            block(L, *src, &c.B("y_" + e), i == 10 ? c.B("pdl").addr : 0, ".wu", ".bu");
            if (i < 10) src = &c.B("y_" + n);
        }
    }

    // OSR_K_STATS=1 (test kits): each stage's buffer as frames 0 and 1 left it, logged at the start of the next frame
    // (the host has waited for it by then: osr_rt_validate does). f16 values: mean, mean |x|, max |x|, non-finite, FNV-1a
    void stats(OsrContext& c) override {
        static const bool on = getenv("OSR_K_STATS") != nullptr;
        if (!on || (c.frames != 1 && c.frames != 2)) return;
        auto one = [&](const std::string& n, const Buffer& b) {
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
        one("pdl", c.B("pdl")), one("hidden", c.B("hidden")), one("chroma", chroma[cur]), one("luma", luma[cur]), one("out", c.B("out"));
    }

    void evaluate(OsrContext& c, const OsrFrame& fr, bool reset, uint32_t slot) override {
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
            p.a(160, c.B("color").addr), p.a(168, c.B("depth").addr), p.a(176, c.B("mv").addr), p.a(184, c.B("expo").addr);
            p.a(192, chroma[cur].addr), p.a(200, c.B("hidden").addr), p.a(208, c.B("x16").addr);
            if (c.direct_in)   // views: the rects index the game's textures from their subrect origin
                p.i(216, {int(fr.color.x), int(fr.color.y), int(fr.depth.x), int(fr.depth.y), int(fr.motion.x), int(fr.motion.y)});
        }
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
            p.i(160, {int(nw), int(nh), int(rw), int(c.opitch), int(ow16), int(oh16), int(ow), 0});
            if (mvhi) p.i(112, {0, 0, int(ow) - 1, int(oh) - 1});
            float hc[8] = {half_val(0.04), half_val(1.0 / (1.0 - 0.04)), half_val(8.000800132751465), half_val(-8.0 / (sx * 0.5)),
                           half_val(-8.0 / (sy * 0.5)), 0, 0, 0};
            memcpy(pin + 512 + 192, hc, sizeof hc);
            p.a(224, c.B("color").addr), p.a(232, c.B("depth").addr), p.a(240, c.B("mv").addr), p.a(248, c.B("expo").addr);
            p.a(256, chroma[cur].addr), p.a(264, luma[cur].addr), p.a(272, c.B("pdl").addr);
            p.a(280, lut.addr + uint64_t(lrow) * 2048 * 16);
            p.a(288, chroma[1 - cur].addr), p.a(296, luma[1 - cur].addr), p.a(304, c.B("hidden").addr), p.a(312, c.B("out").addr);
            if (c.direct_in) p.i(320, {int(fr.color.x), int(fr.color.y), int(fr.depth.x), int(fr.depth.y), int(fr.motion.x), int(fr.motion.y)});
            if (c.direct_out) p.i(144, {int(fr.output.x), int(fr.output.y), int(ow), int(oh)}), p.i(344, {1});   // stored at the subrect
        }
        exposure(c, fr, reset);
        c.run(hl_in(c.direct_in), gdiv(4 * nw, 16), gdiv(2 * nh, 32), PC().a(c.slot_addr(slot)));
        c.gpu->stamp();
        for (const Disp& d : net[c.frames & 7]) c.gpu->dispatch(*d.k, d.pc.b, d.pc.n, d.gx, d.gy, d.gz);
        c.gpu->stamp();
        c.run(hl_out(c.direct_in), ow16 / 16, oh16 / 16, PC().a(c.slot_addr(slot) + 512));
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
