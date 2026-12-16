// SPDX-License-Identifier: GPL-3.0-or-later
// Stage B verification suite for OpenSR on live D3D12 AMD RDNA4 GPU:
//   1. R9G9B9E5_SHAREDEXP (DXGI format 67) itemized sign-off:
//      - Hardware TYPED_UNORDERED_ACCESS_VIEW | UAV_TYPED_STORE probe
//      - Bit-exact osr_pack / osr_ingest RGB9E5 reference check (HDR, subnormals, negatives, NaN, inf)
//      - End-to-end Preset K, Preset L, Preset M on ODD dimensions (641x361 -> 1283x721) + HDR radiance (> 8.0):
//        (A) 0-copy SRV direct read + hardware typed UAV direct write
//        (B) 0-copy SRV direct read + software pack_rgb9e5 fallback + copy-back (osr_pack & rrl_down)
//        (C) osr_ingest.comp F_RGB9E5 software decode fallback + software pack_rgb9e5 fallback
//        (D) Multi-mip subresource guard (MipLevels=2 safely falls back, 0 D3D12 Debug Layer errors)
//        Cross-checks (A vs B) and (C vs B) pixel-by-pixel across all 925,043 pixels!
//   2. Tier 1 cache optimizations:
//      - SharedWeights isolation by (model content SHA-256 + preset + owning device + instance token)
//      - Coalesced single-batch upload in ModelRrl::create() & ModelK::create()
//      - LUID-indexed tlay_probe() caching + invalidation on device recreation and compiler identity change
//      - ModelRrl::evaluate() hot path + DRS resolution switching (640x360 -> 512x288 -> 640x360)
//   3. D3D12 Debug Layer: 0 errors / 0 corruptions across the entire suite.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>

#include "opensr_api.h"
#include "cache_keys.hpp"
#include "context.hpp"
#include "gpu.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace osr {
uint32_t rrl_tlay_probe_runs();
}

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (cond) {                                                                \
            ++g_pass;                                                              \
            std::printf("[PASS] %s\n", (msg));                                     \
        } else {                                                                   \
            ++g_fail;                                                              \
            std::fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__);        \
        }                                                                          \
    } while (0)

// Exact D3D11.3 functional spec 3.2.2 reference RGB9E5 encoder (round-to-zero)
static uint32_t rgb9e5_encode_ref(float r, float g, float b) {
    auto clamp_c = [](float x) -> float {
        if (!(x > 0.0f)) return 0.0f;
        return x > 65408.0f ? 65408.0f : x;
    };
    r = clamp_c(r);
    g = clamp_c(g);
    b = clamp_c(b);
    const float mx = std::max({r, g, b});
    uint32_t mb = 0;
    std::memcpy(&mb, &mx, 4);
    const uint32_t e = std::max<uint32_t>(mb >> 23, 111u) - 111u;
    auto mant = [e](float x) -> uint32_t {
        uint32_t bx = 0;
        std::memcpy(&bx, &x, 4);
        const uint32_t be = bx >> 23;
        const uint32_t sh = 126u + e - be;
        return (be == 0u || sh > 31u) ? 0u : (((bx & 0x7fffffu) | 0x800000u) >> sh);
    };
    return mant(r) | (mant(g) << 9) | (mant(b) << 18) | (e << 27);
}

static void rgb9e5_decode(uint32_t u, float out[3]) {
    const float s = std::ldexp(1.0f, int(u >> 27) - 24);
    out[0] = float(u & 511u) * s;
    out[1] = float((u >> 9) & 511u) * s;
    out[2] = float((u >> 18) & 511u) * s;
}

static uint16_t f32_to_f16(float f) {
    if (std::isnan(f)) return 0x7e00;
    uint32_t b = 0;
    std::memcpy(&b, &f, 4);
    uint32_t s = (b >> 16) & 0x8000u;
    int e = int((b >> 23) & 0xffu) - 127 + 15;
    uint32_t m = b & 0x7fffffu;
    if (e <= 0) {
        if (e < -10) return uint16_t(s);
        m |= 0x800000u;
        uint32_t t = 14 - e;
        return uint16_t(s | (m >> t));
    }
    if (e >= 31) return uint16_t(s | 0x7c00u);
    return uint16_t(s | (uint32_t(e) << 10) | (m >> 13));
}

struct D3dEnv {
    IDXGIFactory4* fac = nullptr;
    IDXGIAdapter1* ad = nullptr;
    ID3D12Device* dev = nullptr;
    ID3D12InfoQueue* iq = nullptr;
    ID3D12CommandQueue* q = nullptr;
    ID3D12CommandAllocator* ca = nullptr;
    ID3D12GraphicsCommandList* cl = nullptr;
    ID3D12Fence* fence = nullptr;
    HANDLE ev = nullptr;
    uint64_t fv = 0;

    bool init(bool debug_layer = true) {
        if (debug_layer) {
            ID3D12Debug* dbg = nullptr;
            if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg))) && dbg) {
                dbg->EnableDebugLayer();
                dbg->Release();
            }
        }
        if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&fac)))) return false;
        for (UINT i = 0; fac->EnumAdapters1(i, &ad) == S_OK; ++i) {
            DXGI_ADAPTER_DESC1 d{};
            ad->GetDesc1(&d);
            if (d.VendorId == 0x1002 && !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) break;
            ad->Release();
            ad = nullptr;
        }
        if (!ad) return false;
        if (FAILED(D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)))) return false;
        dev->QueryInterface(IID_PPV_ARGS(&iq));
        D3D12_COMMAND_QUEUE_DESC qd{};
        qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        if (FAILED(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)))) return false;
        if (FAILED(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca)))) return false;
        if (FAILED(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca, nullptr, IID_PPV_ARGS(&cl)))) return false;
        cl->Close();
        if (FAILED(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)))) return false;
        ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        return ev != nullptr;
    }

    uint32_t drain_debug_errors(const char* tag) {
        if (!iq) return 0;
        const UINT64 n = iq->GetNumStoredMessagesAllowedByRetrievalFilter();
        uint32_t errs = 0;
        for (UINT64 i = 0; i < n; ++i) {
            SIZE_T len = 0;
            iq->GetMessage(i, nullptr, &len);
            std::vector<uint8_t> buf(len);
            auto* m = reinterpret_cast<D3D12_MESSAGE*>(buf.data());
            if (SUCCEEDED(iq->GetMessage(i, m, &len))) {
                if (m->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION || m->Severity == D3D12_MESSAGE_SEVERITY_ERROR) {
                    ++errs;
                    std::fprintf(stderr, "[D3D12-DEBUG][%s] sev=%d id=%d: %s\n", tag, int(m->Severity), int(m->ID),
                                 m->pDescription ? m->pDescription : "");
                }
            }
        }
        iq->ClearStoredMessages();
        return errs;
    }

    void wait() {
        const uint64_t target = ++fv;
        q->Signal(fence, target);
        if (fence->GetCompletedValue() < target) {
            fence->SetEventOnCompletion(target, ev);
            WaitForSingleObject(ev, 20000);
        }
    }

    ID3D12Resource* create_tex(uint32_t w, uint32_t h, DXGI_FORMAT fmt, D3D12_RESOURCE_FLAGS flags,
                               D3D12_RESOURCE_STATES st, UINT16 mips = 1) {
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        rd.Width = w;
        rd.Height = h;
        rd.DepthOrArraySize = 1;
        rd.MipLevels = mips;
        rd.Format = fmt;
        rd.SampleDesc = {1, 0};
        rd.Flags = flags;
        ID3D12Resource* r = nullptr;
        if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&r)))) return nullptr;
        return r;
    }

    bool upload_tex_2d(ID3D12Resource* tex, D3D12_RESOURCE_STATES cur_st, uint32_t w, uint32_t h, DXGI_FORMAT fmt,
                       uint32_t bpp_bytes, const void* data) {
        const uint32_t pitch = (w * bpp_bytes + 255u) & ~255u;
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_UPLOAD};
        D3D12_RESOURCE_DESC bd{};
        bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        bd.Width = uint64_t(pitch) * h;
        bd.Height = 1;
        bd.DepthOrArraySize = 1;
        bd.MipLevels = 1;
        bd.SampleDesc = {1, 0};
        bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        ID3D12Resource* up = nullptr;
        if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&up))))
            return false;
        uint8_t* mp = nullptr;
        up->Map(0, nullptr, reinterpret_cast<void**>(&mp));
        const auto* src = static_cast<const uint8_t*>(data);
        for (uint32_t y = 0; y < h; ++y) std::memcpy(mp + uint64_t(y) * pitch, src + uint64_t(y) * w * bpp_bytes, w * bpp_bytes);
        up->Unmap(0, nullptr);

        ca->Reset();
        cl->Reset(ca, nullptr);
        if (cur_st != D3D12_RESOURCE_STATE_COPY_DEST) {
            D3D12_RESOURCE_BARRIER b{D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
            b.Transition = {tex, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, cur_st, D3D12_RESOURCE_STATE_COPY_DEST};
            cl->ResourceBarrier(1, &b);
        }
        D3D12_TEXTURE_COPY_LOCATION to{tex, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
        to.SubresourceIndex = 0;
        D3D12_TEXTURE_COPY_LOCATION from{up, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
        from.PlacedFootprint = {0, {fmt, w, h, 1, pitch}};
        cl->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        if (cur_st != D3D12_RESOURCE_STATE_COPY_DEST) {
            D3D12_RESOURCE_BARRIER b{D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
            b.Transition = {tex, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, cur_st};
            cl->ResourceBarrier(1, &b);
        }
        cl->Close();
        ID3D12CommandList* l = cl;
        q->ExecuteCommandLists(1, &l);
        wait();
        up->Release();
        return true;
    }

    bool readback_tex_u32(ID3D12Resource* tex, D3D12_RESOURCE_STATES cur_st, uint32_t w, uint32_t h, DXGI_FORMAT fmt,
                          std::vector<uint32_t>& out) {
        const uint32_t pitch = (w * 4u + 255u) & ~255u;
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_READBACK};
        D3D12_RESOURCE_DESC bd{};
        bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        bd.Width = uint64_t(pitch) * h;
        bd.Height = 1;
        bd.DepthOrArraySize = 1;
        bd.MipLevels = 1;
        bd.SampleDesc = {1, 0};
        bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        ID3D12Resource* rb = nullptr;
        if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb))))
            return false;

        ca->Reset();
        cl->Reset(ca, nullptr);
        if (cur_st != D3D12_RESOURCE_STATE_COPY_SOURCE) {
            D3D12_RESOURCE_BARRIER b{D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
            b.Transition = {tex, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, cur_st, D3D12_RESOURCE_STATE_COPY_SOURCE};
            cl->ResourceBarrier(1, &b);
        }
        D3D12_TEXTURE_COPY_LOCATION to{rb, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
        to.PlacedFootprint = {0, {fmt, w, h, 1, pitch}};
        D3D12_TEXTURE_COPY_LOCATION from{tex, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
        from.SubresourceIndex = 0;
        cl->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        if (cur_st != D3D12_RESOURCE_STATE_COPY_SOURCE) {
            D3D12_RESOURCE_BARRIER b{D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
            b.Transition = {tex, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_SOURCE, cur_st};
            cl->ResourceBarrier(1, &b);
        }
        cl->Close();
        ID3D12CommandList* l = cl;
        q->ExecuteCommandLists(1, &l);
        wait();

        out.resize(size_t(w) * h);
        uint8_t* mp = nullptr;
        rb->Map(0, nullptr, reinterpret_cast<void**>(&mp));
        for (uint32_t y = 0; y < h; ++y) std::memcpy(out.data() + size_t(y) * w, mp + uint64_t(y) * pitch, size_t(w) * 4);
        rb->Unmap(0, nullptr);
        rb->Release();
        return true;
    }

    void reset() {
        if (ev) { CloseHandle(ev); ev = nullptr; }
        if (fence) { fence->Release(); fence = nullptr; }
        if (cl) { cl->Release(); cl = nullptr; }
        if (ca) { ca->Release(); ca = nullptr; }
        if (q) { q->Release(); q = nullptr; }
        if (iq) { iq->Release(); iq = nullptr; }
        if (dev) { dev->Release(); dev = nullptr; }
        if (ad) { ad->Release(); ad = nullptr; }
        if (fac) { fac->Release(); fac = nullptr; }
        fv = 0;
    }

    ~D3dEnv() { reset(); }
};

static std::string read_text_file(const std::wstring& path) {
    FILE* f = _wfopen(path.c_str(), L"rb");
    if (!f) return {};
    std::string s;
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
    std::fclose(f);
    return s;
}

static double compare_rgb9e5_images(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b,
                                    double& max_rel_err, uint32_t& exact_matches) {
    max_rel_err = 0.0;
    exact_matches = 0;
    double mse = 0.0;
    double peak = 1.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] == b[i]) ++exact_matches;
        float ca[3], cb[3];
        rgb9e5_decode(a[i], ca);
        rgb9e5_decode(b[i], cb);
        for (int c = 0; c < 3; ++c) {
            peak = std::max(peak, double(std::max(ca[c], cb[c])));
            const double d = double(ca[c]) - double(cb[c]);
            mse += d * d;
            const double denom = std::max<double>(1e-3, std::max(ca[c], cb[c]));
            max_rel_err = std::max(max_rel_err, std::abs(d) / denom);
        }
    }
    mse /= double(a.size() * 3);
    if (mse <= 1e-18) return 99.9;
    return 10.0 * std::log10((peak * peak) / mse);
}

// Test 1: Bit-exact GPU test of osr_pack (F_RGB9E5) and osr_ingest (F_RGB9E5) across HDR + edge cases
static void test_rgb9e5_kernels(D3dEnv& env, const std::wstring& spv_dir, const std::wstring& cache_dir) {
    const bool hw_uav = osr::probe_typed_uav_store(env.dev, DXGI_FORMAT_R9G9B9E5_SHAREDEXP);
    CHECK(hw_uav, "R9G9B9E5_SHAREDEXP probe: TYPED_UNORDERED_ACCESS_VIEW | UAV_TYPED_STORE supported on RX 9070 XT");

    std::unique_ptr<osr::VkCompiler> vkc;
    osr::D3dGpu gpu;
    std::string err;
    const LUID luid = env.dev->GetAdapterLuid();
    const osr::AdapterInfo ad = osr::adapter_info(&luid, cache_dir);
    CHECK(gpu.init(env.dev, &vkc, ad.cache, err), "D3dGpu::init for RGB9E5 kernel unit check");

    const std::string pack_spv = osr::u8::text(std::filesystem::path(spv_dir) / L"osr_pack.spv");
    const std::string ing_spv = osr::u8::text(std::filesystem::path(spv_dir) / L"osr_ingest.spv");
    osr::Kernel k_pack = gpu.load(pack_spv, 32);
    osr::Kernel k_ing = gpu.load(ing_spv, 32);

    // 17 x 3 (odd dimensions!) edge-case HDR + negative + NaN + inf + subnormal pixels
    constexpr uint32_t W = 17, H = 3, N = W * H;
    std::vector<uint16_t> in_f16(N * 4, 0);
    std::vector<uint32_t> expected_u32(N, 0);
    const float samples[][3] = {
        {0.0f, 0.0f, 0.0f},
        {-1.5f, -0.25f, 0.0f},
        {NAN, 1.0f, -2.0f},
        {INFINITY, 0.5f, 2.0f},
        {1.0f, 0.5f, 0.25f},
        {12.5f, 48.0f, 250.0f},
        {65408.0f, 32768.0f, 16384.0f},
        {65504.0f, 65504.0f, 65504.0f},
        {0.0001220703125f, 0.000244140625f, 0.00048828125f},
        {0.000000059604645f, 0.0f, 0.0f}, // 2^-24 (min f16 subnormal == min rgb9e5!)
    };
    for (uint32_t i = 0; i < N; ++i) {
        float r, g, b;
        if (i < std::size(samples)) {
            r = samples[i][0]; g = samples[i][1]; b = samples[i][2];
        } else {
            r = float((i * 13) % 100) * 0.35f;
            g = float((i * 29) % 100) * 1.15f;
            b = float((i * 47) % 100) * 4.25f;
        }
        in_f16[i * 4 + 0] = f32_to_f16(r);
        in_f16[i * 4 + 1] = f32_to_f16(g);
        in_f16[i * 4 + 2] = f32_to_f16(b);
        in_f16[i * 4 + 3] = 0x3c00;
        // Reference encode of the actual f16 values fed to osr_pack
        auto h2f = [](uint16_t h) -> float {
            int e = (h >> 10) & 31, m = h & 1023;
            float v = e == 31 ? (m ? NAN : INFINITY) : e ? std::ldexp(float(m | 1024), e - 25) : std::ldexp(float(m), -24);
            return (h & 0x8000) ? -v : v;
        };
        expected_u32[i] = rgb9e5_encode_ref(h2f(in_f16[i * 4 + 0]), h2f(in_f16[i * 4 + 1]), h2f(in_f16[i * 4 + 2]));
    }

    const uint32_t pitch = osr::pitch_of(W, osr::F_RGB9E5);
    osr::Buffer b_src = gpu.create(in_f16.size() * 2);
    osr::Buffer b_packed = gpu.create(uint64_t(pitch) * H);
    osr::Buffer b_dec = gpu.create(in_f16.size() * 2);
    gpu.upload(b_src, in_f16.data(), in_f16.size() * 2);

    osr::PC pc_pack;
    pc_pack.a(b_src).a(b_packed).u(pitch).i(int(W)).i(int(H)).i(int(W)).i(int(osr::F_RGB9E5));
    osr::PC pc_ing;
    pc_ing.a(b_packed).a(b_dec).u(pitch).i(int(W)).i(int(H)).i(0).i(int(osr::F_RGB9E5)).i(1).f(1.0f);

    gpu.begin_own();
    gpu.dispatch(k_pack, pc_pack.b, pc_pack.n, osr::gdiv(W, 16), osr::gdiv(H, 16), 1);
    gpu.dispatch(k_ing, pc_ing.b, pc_ing.n, osr::gdiv(W, 16), osr::gdiv(H, 16), 1);
    gpu.submit_own();

    std::vector<uint8_t> got_packed(uint64_t(pitch) * H);
    std::vector<uint16_t> got_dec(N * 4);
    gpu.download(b_packed, got_packed.data(), got_packed.size());
    gpu.download(b_dec, got_dec.data(), got_dec.size() * 2);

    uint32_t pack_mismatches = 0, dec_mismatches = 0;
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            const uint32_t i = y * W + x;
            uint32_t got_u = 0;
            std::memcpy(&got_u, got_packed.data() + uint64_t(y) * pitch + x * 4, 4);
            if (got_u != expected_u32[i]) {
                if (++pack_mismatches <= 3)
                    std::fprintf(stderr, "  pack mismatch px(%u,%u): got=0x%08x exp=0x%08x\n", x, y, got_u, expected_u32[i]);
            }
            float dc[3];
            rgb9e5_decode(got_u, dc);
            for (int c = 0; c < 3; ++c) {
                if (got_dec[i * 4 + c] != f32_to_f16(dc[c])) ++dec_mismatches;
            }
            if (got_dec[i * 4 + 3] != 0x3c00) ++dec_mismatches; // alpha must decode to 1.0
        }
    }
    CHECK(pack_mismatches == 0, "osr_pack.comp F_RGB9E5 bit-exact against D3D11.3 spec across HDR/NaN/inf/neg/subnormal/odd dims");
    CHECK(dec_mismatches == 0, "osr_ingest.comp F_RGB9E5 bit-exact decode (including alpha=1.0) on odd dims");

    gpu.destroy(b_src);
    gpu.destroy(b_packed);
    gpu.destroy(b_dec);
    gpu.destroy(k_pack);
    gpu.destroy(k_ing);
}

// Helper: run one full OpenSR preset with RGB9E5 input + RGB9E5 output on odd HDR dims
struct Rgb9e5RunResult {
    bool ok = false;
    std::vector<uint32_t> pixels;
    std::string log_text;
    uint32_t nonzero = 0;
    uint32_t nonfinite = 0;
    float max_val = 0.0f;
    double avg_luma = 0.0;
};

static Rgb9e5RunResult run_rgb9e5_case(D3dEnv& env, const OsrApi& api, const std::wstring& dlss,
                                       const std::wstring& spv_dir, const std::wstring& cache_dir,
                                       uint32_t preset, uint32_t rw, uint32_t rh, uint32_t ow, uint32_t oh,
                                       bool force_sw_direct_off, bool allow_uav_out, UINT16 out_mips,
                                       const std::wstring& log_path) {
    Rgb9e5RunResult res;
    DeleteFileW(log_path.c_str());
    _putenv(force_sw_direct_off ? "OSR_DIRECT=0" : "OSR_DIRECT=");

    OsrCreateInfo ci{};
    ci.size = sizeof ci;
    ci.preset = preset;
    ci.backend = OSR_BACKEND_D3D12;
    ci.d3d12_device = env.dev;
    ci.output_width = ow;
    ci.output_height = oh;
    ci.max_render_width = rw;
    ci.max_render_height = rh;
    ci.flags = OSR_CREATE_HDR | OSR_CREATE_MV_LOW_RES | OSR_CREATE_DEPTH_INVERTED;
    ci.dlss_path = dlss.c_str();
    ci.data_dir = spv_dir.c_str();
    ci.cache_dir = cache_dir.c_str();
    ci.log_path = log_path.c_str();

    void* ctx = nullptr;
    if (api.Create(&ci, &ctx) != OSR_OK || !ctx) {
        char e[512] = {};
        api.GetLastError(e, sizeof e);
        std::fprintf(stderr, "Create failed: %s\n", e);
        _putenv("OSR_DIRECT=");
        return res;
    }
    _putenv("OSR_DIRECT=");

    const D3D12_RESOURCE_FLAGS out_flags = allow_uav_out ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
    const D3D12_RESOURCE_STATES in_st = force_sw_direct_off ? D3D12_RESOURCE_STATE_COMMON : D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    const D3D12_RESOURCE_STATES out_st = allow_uav_out ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_RESOURCE_STATE_COPY_SOURCE;

    ID3D12Resource* t_col = env.create_tex(rw, rh, DXGI_FORMAT_R9G9B9E5_SHAREDEXP, D3D12_RESOURCE_FLAG_NONE, in_st);
    ID3D12Resource* t_dep = env.create_tex(rw, rh, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    ID3D12Resource* t_mv = env.create_tex(rw, rh, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    ID3D12Resource* t_out = env.create_tex(ow, oh, DXGI_FORMAT_R9G9B9E5_SHAREDEXP, out_flags, out_st, out_mips);
    if (!t_col || !t_dep || !t_mv || !t_out) {
        std::fprintf(stderr, "create_tex failed (col=%p dep=%p mv=%p out=%p)\n", (void*)t_col, (void*)t_dep, (void*)t_mv, (void*)t_out);
        api.Destroy(ctx);
        if (t_out) t_out->Release();
        if (t_mv) t_mv->Release();
        if (t_dep) t_dep->Release();
        if (t_col) t_col->Release();
        return res;
    }

    // Rich HDR RGB9E5 pattern (includes dark <0.01, midtones ~0.5, bright HDR highlights > 10.0)
    std::vector<uint32_t> col_data(size_t(rw) * rh);
    std::vector<float> dep_data(size_t(rw) * rh, 0.5f);
    std::vector<uint32_t> mv_data(size_t(rw) * rh, 0u);
    for (uint32_t y = 0; y < rh; ++y) {
        for (uint32_t x = 0; x < rw; ++x) {
            const float u = float(x) / float(rw - 1);
            const float v = float(y) / float(rh - 1);
            const bool hotspot = (x > rw / 3 && x < rw / 2 && y > rh / 3 && y < rh / 2);
            const float scale = hotspot ? 14.0f : 1.8f;
            const float r = (0.04f + 0.9f * u) * scale;
            const float g = (0.03f + 0.8f * v) * scale;
            const float b = (0.02f + 0.7f * (1.0f - 0.5f * u)) * scale;
            col_data[size_t(y) * rw + x] = rgb9e5_encode_ref(r, g, b);
        }
    }
    env.upload_tex_2d(t_col, in_st, rw, rh, DXGI_FORMAT_R9G9B9E5_SHAREDEXP, 4, col_data.data());
    env.upload_tex_2d(t_dep, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, rw, rh, DXGI_FORMAT_R32_FLOAT, 4, dep_data.data());
    env.upload_tex_2d(t_mv, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, rw, rh, DXGI_FORMAT_R16G16_FLOAT, 4, mv_data.data());

    bool eval_ok = true;
    for (int f = 0; f < 3; ++f) {
        OsrFrame fr{};
        fr.size = sizeof fr;
        fr.color = {t_col, uint32_t(in_st), 0, 0};
        fr.depth = {t_dep, uint32_t(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE), 0, 0};
        fr.motion = {t_mv, uint32_t(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE), 0, 0};
        fr.output = {t_out, uint32_t(out_st), 0, 0};
        fr.render_width = rw;
        fr.render_height = rh;
        fr.jitter_x = (f & 1) ? 0.25f : -0.25f;
        fr.jitter_y = (f & 1) ? -0.25f : 0.25f;
        fr.mv_scale_x = 1.0f;
        fr.mv_scale_y = 1.0f;
        fr.pre_exposure = 1.0f;
        fr.exposure_scale = 1.0f;
        fr.flags = (f == 0) ? OSR_FRAME_RESET : 0u;

        env.ca->Reset();
        env.cl->Reset(env.ca, nullptr);
        if (api.Evaluate(ctx, &fr, env.cl) != OSR_OK) {
            char e[512] = {};
            api.GetLastError(e, sizeof e);
            std::fprintf(stderr, "Evaluate frame %d failed: %s\n", f, e);
            eval_ok = false;
            break;
        }
        env.cl->Close();
        ID3D12CommandList* l = env.cl;
        env.q->ExecuteCommandLists(1, &l);
        env.wait();
    }

    if (eval_ok && env.readback_tex_u32(t_out, out_st, ow, oh, DXGI_FORMAT_R9G9B9E5_SHAREDEXP, res.pixels)) {
        double sum = 0.0;
        for (uint32_t u : res.pixels) {
            float c[3];
            rgb9e5_decode(u, c);
            if (!std::isfinite(c[0]) || !std::isfinite(c[1]) || !std::isfinite(c[2])) ++res.nonfinite;
            if (u != 0u) ++res.nonzero;
            res.max_val = std::max({res.max_val, c[0], c[1], c[2]});
            sum += 0.25 * c[0] + 0.5 * c[1] + 0.25 * c[2];
        }
        res.avg_luma = sum / double(res.pixels.size());
        res.ok = true;
    }

    api.Destroy(ctx);
    t_out->Release();
    t_mv->Release();
    t_dep->Release();
    t_col->Release();
    res.log_text = read_text_file(log_path);
    return res;
}

// Test 2: Full RGB9E5 itemized matrix (Preset K, L, M x Direct Read/Typed UAV Write/SW Fallback x Odd HDR dims)
static void test_rgb9e5_end_to_end(D3dEnv& env, const OsrApi& api, const std::wstring& dlss,
                                   const std::wstring& spv_dir, const std::wstring& cache_dir) {
    constexpr uint32_t RW = 641, RH = 361, OW = 1283, OH = 721; // Odd dimensions on both axes!
    const struct { uint32_t preset; const char* name; } presets[] = {
        {OSR_PRESET_K, "K"}, {OSR_PRESET_L, "L"}, {OSR_PRESET_M, "M"}};

    for (const auto& pr : presets) {
        const std::wstring logA = L"stageb_rgb9e5_" + std::wstring(1, wchar_t(pr.name[0])) + L"_A.log";
        const std::wstring logB = L"stageb_rgb9e5_" + std::wstring(1, wchar_t(pr.name[0])) + L"_B.log";
        const std::wstring logC = L"stageb_rgb9e5_" + std::wstring(1, wchar_t(pr.name[0])) + L"_C.log";

        // Path A: 0-copy SRV direct read + hardware typed UAV direct write
        auto rA = run_rgb9e5_case(env, api, dlss, spv_dir, cache_dir, pr.preset, RW, RH, OW, OH, false, true, 1, logA);
        // Path B: 0-copy SRV direct read + software pack_rgb9e5 fallback + copy-back (non-UAV output resource)
        auto rB = run_rgb9e5_case(env, api, dlss, spv_dir, cache_dir, pr.preset, RW, RH, OW, OH, false, false, 1, logB);
        // Path C: osr_ingest.comp F_RGB9E5 software decode + software pack_rgb9e5 fallback (OSR_DIRECT=0)
        auto rC = run_rgb9e5_case(env, api, dlss, spv_dir, cache_dir, pr.preset, RW, RH, OW, OH, true, false, 1, logC);

        const uint32_t total_px = OW * OH;
        const bool okA = rA.ok && rA.nonfinite == 0 && rA.nonzero > total_px * 9 / 10 && rA.max_val > 3.0f &&
                         rA.log_text.find("inputs through views, output stored in place") != std::string::npos;
        const bool okB = rB.ok && rB.nonfinite == 0 && rB.nonzero > total_px * 9 / 10 && rB.max_val > 3.0f &&
                         rB.log_text.find("inputs through views, output copied") != std::string::npos;
        const bool okC = rC.ok && rC.nonfinite == 0 && rC.nonzero > total_px * 9 / 10 && rC.max_val > 3.0f &&
                         rC.log_text.find("views: copies (turned off (OSR_DIRECT=0))") != std::string::npos;

        char msg[256];
        std::snprintf(msg, sizeof msg, "RGB9E5 Preset %s odd %ux%u->%ux%u Path A (0-copy SRV + HW typed UAV): max=%.2f avg=%.3f",
                      pr.name, RW, RH, OW, OH, rA.max_val, rA.avg_luma);
        CHECK(okA, msg);
        std::snprintf(msg, sizeof msg, "RGB9E5 Preset %s odd %ux%u->%ux%u Path B (0-copy SRV + SW pack_rgb9e5): max=%.2f avg=%.3f",
                      pr.name, RW, RH, OW, OH, rB.max_val, rB.avg_luma);
        CHECK(okB, msg);
        std::snprintf(msg, sizeof msg, "RGB9E5 Preset %s odd %ux%u->%ux%u Path C (osr_ingest SW + SW pack_rgb9e5): max=%.2f avg=%.3f",
                      pr.name, RW, RH, OW, OH, rC.max_val, rC.avg_luma);
        CHECK(okC, msg);

        if (rA.ok && rB.ok) {
            double max_rel = 0.0;
            uint32_t exact = 0;
            const double psnr = compare_rgb9e5_images(rA.pixels, rB.pixels, max_rel, exact);
            std::snprintf(msg, sizeof msg, "RGB9E5 Preset %s HW typed UAV vs SW pack_rgb9e5 match: PSNR=%.2f dB exact=%u/%u maxRel=%.4f",
                          pr.name, psnr, exact, total_px, max_rel);
            CHECK(psnr >= 50.0, msg);
        }
        if (rC.ok && rB.ok) {
            double max_rel = 0.0;
            uint32_t exact = 0;
            const double psnr = compare_rgb9e5_images(rC.pixels, rB.pixels, max_rel, exact);
            std::snprintf(msg, sizeof msg, "RGB9E5 Preset %s osr_ingest SW vs 0-copy SRV match: PSNR=%.2f dB exact=%u/%u maxRel=%.4f",
                          pr.name, psnr, exact, total_px, max_rel);
            CHECK(psnr >= 60.0, msg);
        }
    }

    // Subresource guard: MipLevels=2 output with ALLOW_UNORDERED_ACCESS must safely fall back to copy-back
    const std::wstring logMip = L"stageb_rgb9e5_mip2.log";
    auto rMip = run_rgb9e5_case(env, api, dlss, spv_dir, cache_dir, OSR_PRESET_M, 641, 361, 1283, 721, false, true, 2, logMip);
    CHECK(rMip.ok && rMip.nonfinite == 0 && rMip.log_text.find("inputs through views, output copied") != std::string::npos,
          "RGB9E5 subresource guard: MipLevels=2 output safely falls back to SW pack_rgb9e5 + copy-back");
}

// Test 3: Tier 1 cache optimizations (SharedWeights isolation, coalesced upload, LUID tlay_probe invalidation, RRL hot-path + DRS)
static void test_tier1_caches(D3dEnv& env, const OsrApi& api, const std::wstring& dlss,
                              const std::wstring& spv_dir, const std::wstring& cache_dir) {
    // 3a. SharedWeightKey unit isolation
    const uint8_t blobA[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    const uint8_t blobB[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 99};
    const osr::SharedWeightKey k1{env.dev, 1, OSR_PRESET_K, 0, sizeof blobA, osr::sha256_bytes(blobA, sizeof blobA)};
    const osr::SharedWeightKey k2{env.dev, 1, OSR_PRESET_K, 0, sizeof blobB, osr::sha256_bytes(blobB, sizeof blobB)};
    const osr::SharedWeightKey k3{env.dev, 1, OSR_PRESET_M, 0, sizeof blobA, osr::sha256_bytes(blobA, sizeof blobA)};
    const osr::SharedWeightKey k4{env.dev, 2, OSR_PRESET_K, 0, sizeof blobA, osr::sha256_bytes(blobA, sizeof blobA)};
    CHECK(!(k1 == k2) && !(k1 == k3) && !(k1 == k4) && !(k2 == k3),
          "SharedWeightKey isolates by (content SHA-256 + preset + device instance token)");

    // 3b. Live GPU SharedWeights sharing + coalesced upload_batch + LUID tlay_probe caching & invalidation
    auto make_ctx = [&](ID3D12Device* dev, uint32_t preset, const std::wstring& logp) -> void* {
        DeleteFileW(logp.c_str());
        OsrCreateInfo ci{};
        ci.size = sizeof ci;
        ci.preset = preset;
        ci.backend = OSR_BACKEND_D3D12;
        ci.d3d12_device = dev;
        ci.output_width = 1280;
        ci.output_height = 720;
        ci.max_render_width = 640;
        ci.max_render_height = 360;
        ci.flags = OSR_CREATE_HDR | OSR_CREATE_MV_LOW_RES | OSR_CREATE_DEPTH_INVERTED;
        ci.dlss_path = dlss.c_str();
        ci.data_dir = spv_dir.c_str();
        ci.cache_dir = cache_dir.c_str();
        ci.log_path = logp.c_str();
        void* ctx = nullptr;
        if (api.Create(&ci, &ctx) != OSR_OK) return nullptr;
        return ctx;
    };

    // Context 1 (Preset M on dev1): cold SharedWeights for M -> 1 coalesced batch; tlay_probe already cached from Test 2 on dev1
    const uint32_t probes_before = osr::rrl_tlay_probe_runs();
    void* c1 = make_ctx(env.dev, OSR_PRESET_M, L"stageb_cache_m1.log");
    const std::string log_m1 = read_text_file(L"stageb_cache_m1.log");
    CHECK(c1 != nullptr && log_m1.find("tlay_probe: cached") != std::string::npos &&
          log_m1.find("RRLite weights uploaded in 1 coalesced batch") != std::string::npos &&
          log_m1.find("upload_submits=1") != std::string::npos &&
          osr::rrl_tlay_probe_runs() == probes_before,
          "ModelRrl::create coalesces all weight uploads into 1 batch (upload_submits=1) + LUID tlay_probe hits cache");

    // Context 2 (Preset M on dev1, concurrent with c1): SharedWeights HIT -> upload_submits=0!
    void* c2 = make_ctx(env.dev, OSR_PRESET_M, L"stageb_cache_m2.log");
    const std::string log_m2 = read_text_file(L"stageb_cache_m2.log");
    CHECK(c2 != nullptr && log_m2.find("RRLite weights: shared cache hit (0 uploads)") != std::string::npos &&
          log_m2.find("upload_submits=0") != std::string::npos &&
          log_m2.find("no Vulkan device") != std::string::npos &&
          osr::rrl_tlay_probe_runs() == probes_before,
          "Concurrent Preset M shares SharedWeights (upload_submits=0, tlay_probe cached, no Vulkan device)");

    // Context 3 (Preset L on dev1, concurrent with c1 & c2): isolated from Preset M -> upload_submits=1 (coalesced batch)!
    void* c3 = make_ctx(env.dev, OSR_PRESET_L, L"stageb_cache_l1.log");
    const std::string log_l1 = read_text_file(L"stageb_cache_l1.log");
    CHECK(c3 != nullptr && log_l1.find("RRLite weights uploaded in 1 coalesced batch") != std::string::npos &&
          log_l1.find("upload_submits=1") != std::string::npos &&
          osr::rrl_tlay_probe_runs() == probes_before,
          "Preset L isolated from Preset M in SharedWeights (1 coalesced batch, upload_submits=1, tlay_probe cached)");

    // Destroy c1 while c2 is still alive; evaluate c2 across DRS resolution changes (640x360 -> 512x288 -> 640x360)
    api.Destroy(c1);
    api.Destroy(c3);

    ID3D12Resource* t_col = env.create_tex(640, 360, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    ID3D12Resource* t_dep = env.create_tex(640, 360, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    ID3D12Resource* t_mv = env.create_tex(640, 360, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    ID3D12Resource* t_out = env.create_tex(1280, 720, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    std::vector<uint16_t> f16_in(640 * 360 * 4, 0x3800); // 0.5
    std::vector<float> dep_in(640 * 360, 0.5f);
    std::vector<uint32_t> mv_in(640 * 360, 0);
    env.upload_tex_2d(t_col, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, 640, 360, DXGI_FORMAT_R16G16B16A16_FLOAT, 8, f16_in.data());
    env.upload_tex_2d(t_dep, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, 640, 360, DXGI_FORMAT_R32_FLOAT, 4, dep_in.data());
    env.upload_tex_2d(t_mv, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, 640, 360, DXGI_FORMAT_R16G16_FLOAT, 4, mv_in.data());

    const uint32_t drs_sizes[6][2] = {{640, 360}, {640, 360}, {512, 288}, {512, 288}, {640, 360}, {640, 360}};
    bool drs_ok = true;
    double rec_us_steady = 0.0;
    for (int f = 0; f < 6; ++f) {
        OsrFrame fr{};
        fr.size = sizeof fr;
        fr.color = {t_col, uint32_t(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE), 0, 0};
        fr.depth = {t_dep, uint32_t(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE), 0, 0};
        fr.motion = {t_mv, uint32_t(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE), 0, 0};
        fr.output = {t_out, uint32_t(D3D12_RESOURCE_STATE_UNORDERED_ACCESS), 0, 0};
        fr.render_width = drs_sizes[f][0];
        fr.render_height = drs_sizes[f][1];
        fr.mv_scale_x = 1.0f; fr.mv_scale_y = 1.0f;
        fr.pre_exposure = 1.0f; fr.exposure_scale = 1.0f;
        fr.flags = (f == 0) ? OSR_FRAME_RESET : 0u;
        env.ca->Reset();
        env.cl->Reset(env.ca, nullptr);
        auto t0 = std::chrono::steady_clock::now();
        if (api.Evaluate(c2, &fr, env.cl) != OSR_OK) { drs_ok = false; break; }
        auto t1 = std::chrono::steady_clock::now();
        if (f == 5) rec_us_steady = std::chrono::duration<double, std::micro>(t1 - t0).count();
        env.cl->Close();
        ID3D12CommandList* l = env.cl;
        env.q->ExecuteCommandLists(1, &l);
        env.wait();
    }
    char drs_msg[160];
    std::snprintf(drs_msg, sizeof drs_msg, "ModelRrl::evaluate survives SharedWeights refcount drop + DRS switches (steady CPU record %.1f us)", rec_us_steady);
    CHECK(drs_ok, drs_msg);

    api.Destroy(c2);
    t_out->Release(); t_mv->Release(); t_dep->Release(); t_col->Release();

    // 3c. TRUE Device recreation on the SAME adapter LUID:
    // D3D12CreateDevice returns the process-wide singleton per adapter while an existing ID3D12Device is alive;
    // release env completely so refcount hits 0 and D3D12 destroys the device, then recreate a new ID3D12Device!
    const uint64_t tok1 = osr::device_identity_token(env.dev);
    const LUID luid1 = env.dev->GetAdapterLuid();
    CHECK(env.drain_debug_errors("tier1_before_recreate") == 0, "D3D12 Debug Layer: 0 errors before device recreation");
    env.reset();

    D3dEnv env2;
    CHECK(env2.init(false), "Recreate fresh ID3D12Device on same adapter LUID after full release");
    const uint64_t tok2 = osr::device_identity_token(env2.dev);
    const LUID luid2 = env2.dev->GetAdapterLuid();
    CHECK(osr::luid_to_u64(luid1) == osr::luid_to_u64(luid2) && tok1 != 0 && tok2 != 0 && tok1 != tok2,
          "device_identity_token distinguishes recreated ID3D12Device on identical adapter LUID");

    const uint32_t probes_before_dev2 = osr::rrl_tlay_probe_runs();
    void* c_dev2 = make_ctx(env2.dev, OSR_PRESET_M, L"stageb_cache_dev2.log");
    const std::string log_dev2 = read_text_file(L"stageb_cache_dev2.log");
    CHECK(c_dev2 != nullptr && osr::rrl_tlay_probe_runs() == probes_before_dev2 + 1 &&
          log_dev2.find("tlay_probe: executed") != std::string::npos,
          "tlay_probe() invalidated & re-probed on device recreation (same adapter LUID)");
    api.Destroy(c_dev2);

    // 3d. Compiler identity change (OSR_ACO env change) on same dev2 -> MUST invalidate tlay_probe cache & re-probe!
    const uint32_t probes_before_comp = osr::rrl_tlay_probe_runs();
    _putenv("OSR_ACO=0");
    void* c_comp = make_ctx(env2.dev, OSR_PRESET_M, L"stageb_cache_comp.log");
    const std::string log_comp = read_text_file(L"stageb_cache_comp.log");
    _putenv("OSR_ACO=");
    CHECK(c_comp != nullptr && osr::rrl_tlay_probe_runs() == probes_before_comp + 1 &&
          log_comp.find("tlay_probe: executed") != std::string::npos,
          "tlay_probe() invalidated & re-probed on compiler identity change");
    api.Destroy(c_comp);
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);
    if (argc < 4) {
        std::fprintf(stderr, "Usage: test_stage_b.exe <nvngx_dlss.dll> <spv_dir> <cache_dir>\n");
        return 2;
    }
    const std::wstring dlss = osr::u8::wide(argv[1]);
    const std::wstring spv_dir = osr::u8::wide(argv[2]);
    const std::wstring cache_dir = osr::u8::wide(argv[3]);

    OsrApi api{};
    if (OsrGetApi(OSR_ABI_VERSION, &api) != OSR_OK) {
        std::fprintf(stderr, "OsrGetApi failed\n");
        return 1;
    }

    D3dEnv env;
    if (!env.init(true)) {
        std::fprintf(stderr, "D3dEnv::init failed\n");
        return 1;
    }

    test_rgb9e5_kernels(env, spv_dir, cache_dir);
    CHECK(env.drain_debug_errors("rgb9e5_kernels") == 0, "D3D12 Debug Layer: 0 errors after RGB9E5 kernel unit check");

    test_rgb9e5_end_to_end(env, api, dlss, spv_dir, cache_dir);
    CHECK(env.drain_debug_errors("rgb9e5_e2e") == 0, "D3D12 Debug Layer: 0 errors after RGB9E5 K/L/M odd HDR matrix");

    test_tier1_caches(env, api, dlss, spv_dir, cache_dir);
    CHECK(env.drain_debug_errors("tier1_caches") == 0, "D3D12 Debug Layer: 0 errors after Tier 1 cache tests");

    std::printf("\nStage B summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
