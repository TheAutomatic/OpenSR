// SPDX-License-Identifier: GPL-3.0-or-later
// osr_rt_validate: drives OpenSrRuntime.dll on a D3D12 device of its own with the kit's raw inputs, as a host would
// (colour RGBA16F, depth R32F, motion RG16F, exposure R32F 1x1, output RGBA16F; one list per frame), and writes the
// output frames. tools/sr_rt.py prepares the jitter list and compares (docs/FASE4-K-RUNTIME.md).
//   osr_rt_validate <kit dir> <rw> <rh> <ow> <oh> <frames> <jitter file> <nvngx_dlss.dll> <out dir> [--loop N] [--depthreg] [--preset K|L|M]
//   host variations (same output expected): --pad N (every texture N texels larger, the frame in a subrect at (N, N)),
//   --states (inputs in PIXEL_SHADER_RESOURCE / DEPTH_READ, output in COMMON), --maxr W H (context maximum above the
//   render size), --c11 (colour R11G11B10F: other bits), --c9e5 (colour R9G9B9E5_SHAREDEXP), --c9e5ref (the same values
//   in an RGBA16F texture, alpha 1: the two must give the same output), --d32 (depth D32_FLOAT), --dfmt N (a depth-stencil
//   texture of DXGI format N); --srgb: LDR colour c / (1 + c)
//   sRGB-encoded into an R8G8B8A8_UNORM_SRGB texture, --srgbref: the same bytes decoded (f16 of the exact curve) in an
//   RGBA16F texture (the two must give the same output)
//   dynamic resolution: --down W H (every frame rendered at W x H: the kit frame sampled at the nearest texel, motion
//   scaled; the context maximum stays <rw> x <rh> unless --maxr), --drs W H (odd frames at W x H, even frames at the
//   kit size, one context); --recreate: the frames run twice, the second time on a new context made before the first
//   is destroyed (a game recreating the feature through OptiScaler), the second run's output written; --preset2 P: that
//   second context with preset P (a preset switch in the same process); --span A B: with --down, only frames A..B-1 at
//   W x H (a dynamic-resolution round trip); --warm N W H: N frames at W x H (not written) on the same context before
//   the run, whose frame 0 then resets (N a multiple of 8 keeps the noise row and the window shifts: same output expected)
//   --mv16: with --mvhi, the output-size vectors in an R16G16_FLOAT texture (the copies convert them); --mv64: the vectors
//   (the same halves as without it, or as --mv16 with --mvhi) in an R16G16B16A16_FLOAT texture, NaN / inf / denormals in
//   blue and alpha (what a game leaves there; same output expected); --badout: the
//   output box one texel past the texture (Evaluate must refuse it); --ofmt F: output texture 1 RGBA8, 2 BGRA8,
//   3 RGB10A2, 10 R11G11B10F, 11 RGBA32F, 13 R9G9B9E5, 14 RGBA8_SRGB, 15 BGRA8_SRGB (13-15 no UAV; frames written as f%04d.raw, rows of the format's texels)
//   --efmt N: the exposure in a texture of DXGI format N (54 R16F, 34 RG16F, 10 RGBA16F, 16 RG32F, 2 RGBA32F, 56 R16_UNORM,
//   which is copied), its texel at (1, 0) of 2 x 1; --expodrop: no exposure texture on frames 2, 3 of every 5
//   --inplace: the output is the colour texture itself (render size = output size, no --ofmt; same output expected)
//   --cfmt F: colour texture in DXGI format F with 8-byte texels (11 = R16G16B16A16_UNORM: Evaluate must refuse it);
//   --failok: a refused frame is reported and its list still submitted (with OSR_VAL_D3D12_DEBUG: the list left balanced)
//   --cycle N: the kit has N frames, read back and forth (0..N-1, N-2..1, ...) for runs longer than the kit (drift)
//   --cycles N: after the run, N times a new context made, the old one destroyed and 2 frames on the new one; the
//   process's private bytes, handles and local video memory printed after each (leaks)
//   --dropcheck N: the process's first N dispatches are not recorded (nothing more runs on the GPU for it), so the runtime's
//   first N pipeline checks read a wrong output: 1 = the PSOs without our root signature take over (same output expected),
//   2 = those fail too and Create must refuse, as it would with a layer or a driver that breaks them
//   --discard F: frame F's list is recorded and reset without being executed, which D3D12 allows (the frames after it are
//   written as usual; given again, one more frame), --late K: that Reset comes after K more frames were recorded;
//   --reset F: frame F asks for a reset (as frame 0 does; may be given again)
//   --skip F: frame F is evaluated inside an open query, where the list cannot be cut (OSR_VK_EXEC=1: its output is not
//   written; may be given again)
//   --unhooked F: frame F's list goes to the queue behind the runtime's hook (OSR_VK_EXEC=1: its second half never runs, the next Evaluate must refuse), --unhookedlate F: the same, reset before the GPU gets to it
//   --tight DIR: the game's textures with USE_TIGHT_ALIGNMENT (Agility SDK 1.618, Pragmata's motion vectors), DIR the folder
//   of its D3D12Core.dll from the exe's; --tightref DIR: that SDK without the flag (same output expected)
//   --fc F / --fd F / --fe F / --fm F: colour / depth / exposure / motion in a texture of DXGI format F, the kit's values
//   rounded to it (formats.hpp); --fref: those rounded values in the usual texture instead, motion in RG32F (same output expected);
//   --mvn S: the vectors divided by S (UNORM / SNORM motion), S in the MV scale; --fo F: the output in DXGI format F
//   osr_rt_validate --fmtout <dir of --fo F> <dir without it> <ow> <oh> <frames> <F>: its frames against the encoding of the others
//   osr_rt_validate --fmthw: every format of formats.hpp read by an SRV of the GPU against the CPU's reading
//   osr_rt_validate --gen <dir> <rw> <rh> <frames>: writes a synthetic kit sequence (gen_kit below)
//   osr_rt_validate --score <out dir> <ref dir> <ow> <oh> <frames> [mk]: compares written frames with references (score below)
//   osr_rt_validate --check <nvngx_dlss.dll>: whether the runtime takes that DLL's weights (check_dll below)
// Host side after OpenFG runtime/validate/main.cpp (ours, commit d6d22ad).
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <psapi.h>

#include "formats.hpp"
#include "opensr_api.h"

#pragma comment(lib, "d3dcompiler.lib")
#pragma comment(lib, "dxguid.lib")   // CLSID_D3D12SDKConfiguration

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

static void check(HRESULT hr, const char* w) {
    if (FAILED(hr)) {
        char b[128];
        snprintf(b, sizeof b, "%s failed 0x%08lx", w, (unsigned long)hr);
        throw std::runtime_error(b);
    }
}

struct Host {
    ID3D12Device* dev = nullptr;
    ID3D12CommandQueue* q = nullptr;
    ID3D12CommandAllocator* ca = nullptr;
    ID3D12GraphicsCommandList* cl = nullptr;
    ID3D12Fence* fence = nullptr;
    uint64_t fv = 0;
    const char* sdk = nullptr;   // --tight / --tightref
    D3D12_RESOURCE_FLAGS tight = D3D12_RESOURCE_FLAG_NONE;
    HRESULT create_device(IDXGIAdapter1* ad) {
        if (!sdk) return D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev));
        ID3D12SDKConfiguration1* cfg = nullptr;
        ID3D12DeviceFactory* fac = nullptr;
        check(D3D12GetInterface(CLSID_D3D12SDKConfiguration, IID_PPV_ARGS(&cfg)), "ID3D12SDKConfiguration1");
        check(cfg->CreateDeviceFactory(618, sdk, IID_PPV_ARGS(&fac)), "CreateDeviceFactory(618)");
        return fac->CreateDevice(ad, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev));
    }
    void init() {
        IDXGIFactory6* f = nullptr;
        check(CreateDXGIFactory2(0, IID_PPV_ARGS(&f)), "CreateDXGIFactory2");
        IDXGIAdapter1* ad = nullptr;
        for (UINT i = 0; f->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad)) == S_OK; ++i) {
            DXGI_ADAPTER_DESC1 d;
            ad->GetDesc1(&d);
            if (d.VendorId == 0x1002) break;
            ad->Release(), ad = nullptr;
        }
        if (!ad) throw std::runtime_error("no AMD adapter");
        debug_layer();
        check(create_device(ad), "D3D12CreateDevice");
        debug_messages();
        ad->Release(), f->Release();
        D3D12_COMMAND_QUEUE_DESC qd{D3D12_COMMAND_LIST_TYPE_DIRECT};
        check(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)), "queue");
        raw_execute = (*reinterpret_cast<decltype(raw_execute)**>(q))[10];
        check(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca)), "alloc");
        check(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca, nullptr, IID_PPV_ARGS(&cl)), "list");
        cl->Close();
        check(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "fence");
    }
    // OSR_VAL_D3D12_DEBUG=1: D3D12 debug layer, 2: also GPU-based validation (ELF kernels write nothing under it). Every
    // message is counted by text (stdout at exit, `d3d12 debug:` lines); OSR_VAL_D3D12_DENY=id,id,... drops those ids.
    int dbg = 0;
    DWORD dbg_cookie = 0;
    ID3D12InfoQueue1* iq = nullptr;
    std::map<std::string, int> dbg_msgs;
    std::mutex dbg_m;
    void debug_layer() {
        if (const char* e = getenv("OSR_VAL_D3D12_DEBUG")) dbg = atoi(e);
        if (!dbg) return;
        ID3D12Debug1* d = nullptr;
        check(D3D12GetDebugInterface(IID_PPV_ARGS(&d)), "D3D12GetDebugInterface");
        d->EnableDebugLayer();
        if (dbg >= 2) d->SetEnableGPUBasedValidation(TRUE);
        d->Release();
    }
    void debug_messages() {
        if (!dbg) return;
        check(dev->QueryInterface(IID_PPV_ARGS(&iq)), "ID3D12InfoQueue1");
        std::vector<D3D12_MESSAGE_ID> deny;
        for (const char* p = getenv("OSR_VAL_D3D12_DENY"); p && *p; p = strchr(p, ',') ? strchr(p, ',') + 1 : nullptr)
            deny.push_back(D3D12_MESSAGE_ID(atoi(p)));
        if (!deny.empty()) {
            D3D12_INFO_QUEUE_FILTER flt{};
            flt.DenyList.NumIDs = UINT(deny.size());
            flt.DenyList.pIDList = deny.data();
            check(iq->PushStorageFilter(&flt), "PushStorageFilter");
        }
        auto cb = [](D3D12_MESSAGE_CATEGORY, D3D12_MESSAGE_SEVERITY sev, D3D12_MESSAGE_ID id, LPCSTR text, void* ctx) {
            auto* h = static_cast<Host*>(ctx);
            std::lock_guard<std::mutex> l(h->dbg_m);
            ++h->dbg_msgs["sev " + std::to_string(int(sev)) + " id " + std::to_string(int(id)) + ": " + text];
        };
        check(iq->RegisterMessageCallback(cb, D3D12_MESSAGE_CALLBACK_FLAG_NONE, this, &dbg_cookie), "RegisterMessageCallback");
    }
    void debug_report() {
        if (!iq) return;
        std::lock_guard<std::mutex> l(dbg_m);
        int n = 0;
        for (auto& [t, c] : dbg_msgs) printf("d3d12 debug: %dx %s\n", c, t.c_str()), n += c;
        printf("d3d12 debug: %d messages\n", n);
        iq->UnregisterMessageCallback(dbg_cookie);   // messages at process exit would reach a Host already gone
    }
    // --discard with --late: closed lists that never run, reset only `late` frames on
    struct Aside { ID3D12CommandAllocator* ca; ID3D12GraphicsCommandList* cl; int left; };
    std::vector<Aside> aside;
    int late = 0;
    void begin() {
        for (Aside& a : aside)
            if (a.left-- == 0) check(a.cl->Reset(a.ca, nullptr), "late list reset"), check(a.cl->Close(), "close");
        check(ca->Reset(), "alloc reset");
        check(cl->Reset(ca, nullptr), "list reset");
    }
    // ExecuteCommandLists as it is before the runtime hooks the queue's class (init)
    void(STDMETHODCALLTYPE* raw_execute)(ID3D12CommandQueue*, UINT, ID3D12CommandList* const*) = nullptr;
    enum How { Run, Discard, Unhooked, UnhookedLate };
    void submit(How how = Run) {
        check(cl->Close(), "close");
        if (how == Discard && late) {
            aside.push_back({ca, cl, late});
            check(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca)), "alloc");
            check(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca, nullptr, IID_PPV_ARGS(&cl)), "list");
            check(cl->Close(), "close");
        }
        if (how == Discard) return;
        ID3D12CommandList* l = cl;
        ID3D12Fence* gate = nullptr;
        if (how == UnhookedLate) {
            check(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate)), "gate");
            check(q->Wait(gate, 1), "gate wait");
        }
        if (how == Run) q->ExecuteCommandLists(1, &l);
        else raw_execute(q, 1, &l);
        if (gate) {
            ID3D12CommandAllocator* other = nullptr;
            check(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&other)), "alloc");
            check(cl->Reset(other, nullptr), "list reset");
            check(cl->Close(), "close");
            check(gate->Signal(1), "gate signal");
        }
        check(q->Signal(fence, ++fv), "signal");
        HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        fence->SetEventOnCompletion(fv, ev);
        WaitForSingleObject(ev, 30000);
        CloseHandle(ev);
        check(dev->GetDeviceRemovedReason(), "device removed");
    }
    // --sustain: two lists in turn, submitted without waiting (the GPU kept busy, as in a game)
    ID3D12CommandAllocator* cas[2] = {};
    ID3D12GraphicsCommandList* cls[2] = {};
    uint64_t done[2] = {};
    int cur = 0;
    void wait_for(uint64_t v) {
        if (fence->GetCompletedValue() >= v) return;
        HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        fence->SetEventOnCompletion(v, ev);
        WaitForSingleObject(ev, 30000);
        CloseHandle(ev);
        check(dev->GetDeviceRemovedReason(), "device removed");
    }
    void begin_async() {
        if (!cas[0])
            for (int i = 0; i < 2; ++i) {
                check(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&cas[i])), "alloc");
                check(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, cas[i], nullptr, IID_PPV_ARGS(&cls[i])), "list");
                cls[i]->Close();
            }
        cur ^= 1;
        wait_for(done[cur]);
        check(cas[cur]->Reset(), "alloc reset");
        check(cls[cur]->Reset(cas[cur], nullptr), "list reset");
    }
    void submit_async() {
        check(cls[cur]->Close(), "close");
        ID3D12CommandList* l = cls[cur];
        q->ExecuteCommandLists(1, &l);
        check(q->Signal(fence, ++fv), "signal");
        done[cur] = fv;
    }
    ID3D12Resource* tex(uint32_t w, uint32_t h, DXGI_FORMAT f, D3D12_RESOURCE_STATES st,
                        D3D12_RESOURCE_FLAGS fl = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) {
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
        D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, w, h, 1, 1, f, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, fl | tight};
        ID3D12Resource* r = nullptr;
        check(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&r)), "texture");
        return r;
    }
    ID3D12Resource* buf(uint64_t size, D3D12_HEAP_TYPE t, D3D12_RESOURCE_STATES st) {
        D3D12_HEAP_PROPERTIES hp{t};
        D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_BUFFER, 0, size, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                               D3D12_RESOURCE_FLAG_NONE};
        ID3D12Resource* r = nullptr;
        check(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&r)), "buffer");
        return r;
    }
};

static D3D12_RESOURCE_BARRIER tr(ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
    D3D12_RESOURCE_BARRIER x{};
    x.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    x.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, a, b};
    return x;
}

static std::vector<uint8_t> read_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + p);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), {});
}

// copy tightly packed rows (bpp bytes per texel) into a texture through an upload buffer (texture: state -> COPY_DEST -> state)
static void upload_tex(Host& h, ID3D12Resource* up, uint64_t up_off, ID3D12Resource* t, const std::vector<uint8_t>& data, uint32_t w,
                       uint32_t hh, uint32_t bpp, D3D12_RESOURCE_STATES st) {
    const uint32_t pitch = (w * bpp + 255) & ~255u;
    uint8_t* m = nullptr;
    check(up->Map(0, nullptr, reinterpret_cast<void**>(&m)), "map");
    for (uint32_t y = 0; y < hh; ++y) memcpy(m + up_off + uint64_t(y) * pitch, data.data() + uint64_t(y) * w * bpp, size_t(w) * bpp);
    up->Unmap(0, nullptr);
    D3D12_RESOURCE_BARRIER b = tr(t, st, D3D12_RESOURCE_STATE_COPY_DEST);
    h.cl->ResourceBarrier(1, &b);
    D3D12_RESOURCE_DESC rd = t->GetDesc();
    rd.Alignment = 0;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
    h.dev->GetCopyableFootprints(&rd, 0, 1, up_off, &fp, nullptr, nullptr, nullptr);
    fp.Footprint.RowPitch = pitch;
    D3D12_TEXTURE_COPY_LOCATION from{up, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
    from.PlacedFootprint = fp;
    D3D12_TEXTURE_COPY_LOCATION to{t, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
    h.cl->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
    std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
    h.cl->ResourceBarrier(1, &b);
}

// rows of w x h texels (bpp bytes) placed at (pad, pad) of a zeroed (w + pad) x (h + pad) image
static std::vector<uint8_t> padded(const std::vector<uint8_t>& d, uint32_t w, uint32_t h, uint32_t bpp, uint32_t pad) {
    if (!pad) return d;
    std::vector<uint8_t> o(size_t(w + pad) * (h + pad) * bpp);
    for (uint32_t y = 0; y < h; ++y) memcpy(o.data() + (size_t(y + pad) * (w + pad) + pad) * bpp, d.data() + size_t(y) * w * bpp, size_t(w) * bpp);
    return o;
}

// f32 -> R9G9B9E5_SHAREDEXP, round toward zero (osr_pack.comp pack_rgb9e5)
static uint32_t pack_rgb9e5(const float* v) {
    float c[3];
    for (int i = 0; i < 3; ++i) c[i] = v[i] > 0.0f ? std::min(v[i], 65408.0f) : 0.0f;
    const float mx = std::max(c[0], std::max(c[1], c[2]));
    uint32_t mb;
    memcpy(&mb, &mx, 4);
    const uint32_t e = std::max(mb >> 23, 111u) - 111u;
    uint32_t w = e << 27;
    for (int i = 0; i < 3; ++i) {
        uint32_t b;
        memcpy(&b, &c[i], 4);
        const uint32_t be = b >> 23, sh = 126u + e - be;
        w |= (be == 0 || sh > 31u ? 0u : ((b & 0x7FFFFFu) | 0x800000u) >> sh) << (9 * i);
    }
    return w;
}

// f32 -> unsigned small float with mb mantissa bits, round to nearest even (osr_pack.comp small_float)
static uint32_t small_float(float f, uint32_t mb) {
    if (!(f > 0.0f)) return 0u;
    uint32_t b;
    memcpy(&b, &f, 4);
    const int e = int((b >> 23) & 255u) - 127;
    const uint32_t maxv = (30u << mb) | ((1u << mb) - 1u);
    if (e > 15) return std::isinf(f) ? (31u << mb) : maxv;
    const uint32_t m = b & 0x7FFFFFu, sh = 23u - mb;
    if (e < -14) {
        const uint32_t full = m | 0x800000u, s = sh + uint32_t(-14 - e);
        if (s > 24u) return 0u;
        uint32_t q = full >> s;
        const uint32_t rem = full & ((1u << s) - 1u), half = 1u << (s - 1u);
        if (rem > half || (rem == half && (q & 1u))) ++q;
        return q;
    }
    uint32_t q = (uint32_t(e + 15) << mb) | (m >> sh);
    const uint32_t rem = m & ((1u << sh) - 1u), half = 1u << (sh - 1u);
    if (rem > half || (rem == half && (q & 1u))) ++q;
    return q < maxv ? q : maxv;
}

// double -> f16 bits, round to nearest even (non-negative, finite, below 65520)
static uint16_t d2h(double l) {
    if (l < std::ldexp(1.0, -14)) return uint16_t(std::nearbyint(std::ldexp(l, 24)));
    int ex = 0;
    const double f = std::frexp(l, &ex);   // l = f 2^ex, f in [0.5, 1)
    uint32_t e = uint32_t(ex - 1 + 15), m = uint32_t(std::nearbyint((2.0 * f - 1.0) * 1024.0));
    if (m == 1024) m = 0, ++e;
    return uint16_t(e << 10 | m);
}

static float DirectX_h2f(uint16_t x) {
    uint32_t s = (x & 0x8000u) << 16, e = (x >> 10) & 31, m = x & 1023;
    float v;
    if (e == 31) { uint32_t u = s | 0x7f800000u | (m << 13); memcpy(&v, &u, 4); return v; }
    v = e ? std::ldexp(float(m | 1024), int(e) - 25) : std::ldexp(float(m), -24);
    return s ? -v : v;
}
static uint16_t DirectX_f2h(float f) {   // round to nearest even, finite inputs
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000u, a = u & 0x7fffffffu;
    if (a >= 0x477ff000u) return uint16_t(s | 0x7c00u);
    if (a < 0x38800000u) {   // subnormal
        float t = std::fabs(f) * 16777216.0f;
        return uint16_t(s | uint32_t(std::nearbyint(t)));
    }
    uint32_t r = a - 0x38000000u, lo = r & 0x1fffu;
    r >>= 13;
    if (lo > 0x1000u || (lo == 0x1000u && (r & 1))) ++r;
    return uint16_t(s | r);
}

// --gen <dir> <rw> <rh> <frames>: a synthetic kit sequence of our own (no NVIDIA data), the same bytes on any x64 PC (integer
// hashing and plain float arithmetic, no libm): HDR checker cells, thin bright lines and a ring disc over a pan, the disc
// moving on its own; reversed depth, motion in render pixels (current -> previous), exposure 1, Halton jitter in
// <dir>/jitter.txt. The RX 7000 kit renders it on the tester's PC instead of shipping inputs.
static uint32_t hash2(int x, int y) {
    uint32_t h = uint32_t(x) * 0x8da6b343u ^ uint32_t(y) * 0xd8163841u;
    h ^= h >> 13, h *= 0x5bd1e995u, h ^= h >> 15;
    return h;
}

static int gen_kit(const std::string& dir, uint32_t rw, uint32_t rh, int nf) {
    for (const char* sub : {"", "/color", "/depth", "/motion_vectors", "/exposure"}) CreateDirectoryA((dir + sub).c_str(), nullptr);
    auto halton = [](int i, int b) { float f = 1, r = 0; for (; i > 0; i /= b) f /= float(b), r += f * float(i % b); return r; };
    FILE* jf = fopen((dir + "/jitter.txt").c_str(), "w");
    if (!jf) throw std::runtime_error("cannot write " + dir);
    std::vector<float> jx(nf), jy(nf);
    for (int f = 0; f < nf; ++f) jx[f] = halton(f % 8 + 1, 2) - 0.5f, jy[f] = halton(f % 8 + 1, 3) - 0.5f, fprintf(jf, "%.9g %.9g\n", jx[f], jy[f]);
    fclose(jf);
    const float s = float(rw) / 1280.0f;   // scene units per render pixel: the same picture at every render size
    auto cam = [&](int f) { return std::pair<float, float>(2.75f * float(f), -3.25f * float(f)); };
    auto disc = [&](int f) { return std::pair<float, float>(0.5f * float(rw) + 6.0f * s * float(f), 0.55f * float(rh) + 2.0f * s * float(f)); };
    std::vector<uint8_t> col(size_t(rw) * rh * 8), dep(size_t(rw) * rh * 4), mv(size_t(rw) * rh * 4);
    for (int f = 0; f < nf; ++f) {
        const auto [cx, cy] = cam(f);
        const auto [px, py] = cam(f > 0 ? f - 1 : 0);
        const auto [dx, dy] = disc(f);
        const auto [qx, qy] = disc(f > 0 ? f - 1 : 0);
        const float R = 0.18f * float(rh);
        for (uint32_t y = 0; y < rh; ++y)
            for (uint32_t x = 0; x < rw; ++x) {
                const float sx = float(x) + 0.5f + jx[f], sy = float(y) + 0.5f + jy[f];
                float c[3], d, m[2];
                const float ox = sx - dx, oy = sy - dy, rr = ox * ox + oy * oy;
                if (rr < R * R) {   // the disc: rings, its own motion
                    const int ring = int(rr / (R * R) * 9.0f);
                    const uint32_t hh = hash2(ring, 7);
                    const float v = (ring & 1) ? 2.5f : 0.08f;
                    c[0] = v * (0.6f + float(hh & 255) / 640.0f), c[1] = v * 0.7f, c[2] = v * (0.5f + float((hh >> 8) & 255) / 512.0f);
                    d = 0.03f, m[0] = qx - dx, m[1] = qy - dy;
                } else {   // the pan: checker cells with hashed colours, thin bright lines
                    const float u = (sx + cx) / s, w = (sy + cy) / s;
                    const int ix = int(std::floor(u / 24.0f)), iy = int(std::floor(w / 24.0f));
                    const uint32_t hh = hash2(ix, iy);
                    for (int k = 0; k < 3; ++k) c[k] = 0.05f + float((hh >> (8 * k)) & 255) / 180.0f;
                    const float lu = u - 37.0f * std::floor(u / 37.0f), lw = w - 53.0f * std::floor(w / 53.0f);
                    if (lu < 1.2f || lw < 0.8f) c[0] = c[1] = c[2] = 3.0f;
                    c[2] += 0.3f * float(y) / float(rh);
                    d = 0.005f + 0.02f * float(y) / float(rh), m[0] = cx - px, m[1] = cy - py;
                }
                if (f == 0) m[0] = m[1] = 0;
                const size_t i = size_t(y) * rw + x;
                const uint16_t h4[4] = {DirectX_f2h(c[0]), DirectX_f2h(c[1]), DirectX_f2h(c[2]), DirectX_f2h(1.0f)};
                memcpy(col.data() + 8 * i, h4, 8);
                memcpy(dep.data() + 4 * i, &d, 4);
                const uint16_t h2[2] = {DirectX_f2h(m[0]), DirectX_f2h(m[1])};
                memcpy(mv.data() + 4 * i, h2, 4);
            }
        char n[32];
        snprintf(n, sizeof n, "/%04d.raw", f);
        const float one = 1.0f;
        for (auto [sub, v] : {std::pair<const char*, const std::vector<uint8_t>*>{"/color", &col}, {"/depth", &dep}, {"/motion_vectors", &mv}}) {
            std::ofstream o(dir + sub + n, std::ios::binary);
            o.write(reinterpret_cast<const char*>(v->data()), std::streamsize(v->size()));
        }
        std::ofstream(dir + "/exposure" + n, std::ios::binary).write(reinterpret_cast<const char*>(&one), 4);
    }
    printf("generated %d frames %ux%u in %s\n", nf, rw, rh, dir.c_str());
    return 0;
}

// --score <out dir> <ref dir> <ow> <oh> <frames> [mk]: the RX 7000 kit's check of the frames f%04d.rgba16f. mk writes per
// frame a reference f%04d.ref (FNV-1a of the whole frame, mean of every 32x32 block after the display transform, the
// centre 128x128 as f16); otherwise one line per frame: identical, or PSNR of the centre and of the block means (display
// transform x / (1 + x) + sRGB, peak 1), and the non-finite values.
static double disp(float v) {
    const double x = std::max(0.0, double(v)), y = x / (1.0 + x);
    return y <= 0.0031308 ? 12.92 * y : 1.055 * std::pow(y, 1.0 / 2.4) - 0.055;
}

static int score(const std::string& od, const std::string& rd, uint32_t ow, uint32_t oh, int nf, bool mk) {
    const uint32_t bw = ow / 32, bh = oh / 32, C = 128, x0 = (ow - C) / 2, y0 = (oh - C) / 2;
    if (mk) CreateDirectoryA(rd.c_str(), nullptr);
    int bad = 0;
    for (int f = 0; f < nf; ++f) {
        char n[32];
        snprintf(n, sizeof n, "/f%04d", f);
        std::ifstream in(od + n + ".rgba16f", std::ios::binary);
        std::vector<uint16_t> px(size_t(ow) * oh * 4);
        if (!in.read(reinterpret_cast<char*>(px.data()), std::streamsize(px.size() * 2))) {
            printf("frame %d: MISSING\n", f);
            if (mk) return 3;
            ++bad;
            continue;
        }
        uint64_t h = 1469598103934665603ull, nonfin = 0, black = 0;
        for (uint16_t v : px) {
            h = (h ^ (v & 255)) * 1099511628211ull, h = (h ^ (v >> 8)) * 1099511628211ull;
            nonfin += (v & 0x7C00) == 0x7C00;
        }
        for (size_t i = 0; i < px.size(); i += 4) black += !((px[i] | px[i + 1] | px[i + 2]) & 0x7FFF);
        std::vector<float> blk(size_t(bw) * bh * 3, 0.0f);
        for (uint32_t y = 0; y < bh * 32; ++y)
            for (uint32_t x = 0; x < bw * 32; ++x)
                for (int k = 0; k < 3; ++k) blk[(size_t(y / 32) * bw + x / 32) * 3 + k] += float(disp(DirectX_h2f(px[(size_t(y) * ow + x) * 4 + k])) / 1024.0);
        std::vector<uint16_t> crop(size_t(C) * C * 4);
        for (uint32_t y = 0; y < C; ++y) memcpy(crop.data() + size_t(y) * C * 4, px.data() + (size_t(y0 + y) * ow + x0) * 4, C * 8);
        const std::string rp = rd + n + ".ref";
        if (mk) {
            std::ofstream o(rp, std::ios::binary);
            o.write(reinterpret_cast<const char*>(&h), 8);
            o.write(reinterpret_cast<const char*>(blk.data()), std::streamsize(blk.size() * 4));
            o.write(reinterpret_cast<const char*>(crop.data()), std::streamsize(crop.size() * 2));
            continue;
        }
        std::ifstream r(rp, std::ios::binary);
        uint64_t rh_ = 0;
        std::vector<float> rb(blk.size());
        std::vector<uint16_t> rc(crop.size());
        if (!r.read(reinterpret_cast<char*>(&rh_), 8) || !r.read(reinterpret_cast<char*>(rb.data()), std::streamsize(rb.size() * 4)) ||
            !r.read(reinterpret_cast<char*>(rc.data()), std::streamsize(rc.size() * 2))) {
            printf("frame %d: no reference, nonfinite %llu, black %llu\n", f, (unsigned long long)nonfin, (unsigned long long)black);
            bad += nonfin != 0;
            continue;
        }
        double ec = 0, eb = 0;
        for (size_t i = 0; i < rc.size(); ++i)
            if (i % 4 != 3) { const double d = disp(DirectX_h2f(crop[i])) - disp(DirectX_h2f(rc[i])); ec += d * d; }
        for (size_t i = 0; i < rb.size(); ++i) eb += (double(blk[i]) - rb[i]) * (double(blk[i]) - rb[i]);
        auto db = [](double e, size_t n) { return e == 0 ? 999.0 : 10.0 * std::log10(double(n) / e); };
        const double pc = db(ec, size_t(C) * C * 3), pb = db(eb, rb.size());
        if (h == rh_) printf("frame %d: identical, nonfinite %llu, black %llu, hash %016llx\n", f, (unsigned long long)nonfin, (unsigned long long)black, (unsigned long long)h);
        else printf("frame %d: centre %.2f dB, blocks %.2f dB, nonfinite %llu, black %llu, hash %016llx (reference %016llx)\n", f, pc, pb,
                    (unsigned long long)nonfin, (unsigned long long)black, (unsigned long long)h, (unsigned long long)rh_);
        bad += nonfin != 0;
    }
    if (mk) printf("references written to %s\n", rd.c_str());
    return bad ? 3 : 0;
}

// --fmthw: 256 x 256 texels of every bit pattern (random ones past 16 bits) through a typed SRV into a buffer
static int hw_check() {
    static const char* src = "Texture2D<float4> t : register(t0); RWByteAddressBuffer o : register(u0);"
                             "[numthreads(8, 8, 1)] void main(uint3 i : SV_DispatchThreadID) { o.Store4((i.y * 256 + i.x) * 16, asuint(t.Load(int3(i.xy, 0)))); }";
    constexpr uint32_t W = 256, N = W * W;
    Host h;
    h.init();
    ID3DBlob *cs = nullptr, *rs = nullptr, *err = nullptr;
    check(D3DCompile(src, strlen(src), nullptr, nullptr, nullptr, "main", "cs_5_0", 0, 0, &cs, &err), "D3DCompile");
    D3D12_DESCRIPTOR_RANGE range{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, 0};
    D3D12_ROOT_PARAMETER rp[2]{};
    rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, rp[0].DescriptorTable = {1, &range};
    rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    D3D12_ROOT_SIGNATURE_DESC rd{2, rp};
    check(D3D12SerializeRootSignature(&rd, D3D_ROOT_SIGNATURE_VERSION_1, &rs, &err), "root signature");
    ID3D12RootSignature* sig = nullptr;
    check(h.dev->CreateRootSignature(0, rs->GetBufferPointer(), rs->GetBufferSize(), IID_PPV_ARGS(&sig)), "root signature");
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = sig, pd.CS = {cs->GetBufferPointer(), cs->GetBufferSize()};
    ID3D12PipelineState* pso = nullptr;
    check(h.dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso)), "pipeline");
    D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
    ID3D12DescriptorHeap* heap = nullptr;
    check(h.dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)), "heap");
    ID3D12Resource *up = h.buf(N * 16, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ), *rb = h.buf(N * 16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC bd{D3D12_RESOURCE_DIMENSION_BUFFER, 0, N * 16, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS};
    ID3D12Resource* got = nullptr;
    check(h.dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&got)), "buffer");
    int bad = 0;
    for (const auto& x : fmtv::kFormats) {
        if (!x.dxgi) continue;
        const DXGI_FORMAT f = DXGI_FORMAT(x.dxgi);
        D3D12_FEATURE_DATA_FORMAT_SUPPORT fs{f};
        const bool known = SUCCEEDED(h.dev->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &fs, sizeof fs));
        printf("DXGI %3d %-16s texture %d load %d render target %d UAV store %d: ", x.dxgi, x.layout, known && (fs.Support1 & D3D12_FORMAT_SUPPORT1_TEXTURE2D),
               known && (fs.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_LOAD), known && (fs.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET),
               known && (fs.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE));
        if (!known || !(fs.Support1 & D3D12_FORMAT_SUPPORT1_TEXTURE2D) || !(fs.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_LOAD)) {
            printf("not read\n");
            continue;
        }
        const fmtv::Codec c(x.layout);
        std::vector<uint8_t> d(size_t(N) * c.bytes);
        for (uint32_t i = 0, s = 1; i < d.size(); ++i) s = s * 1664525u + 1013904223u, d[i] = c.bytes > 2 ? uint8_t(s >> 24) : uint8_t(i / c.bytes >> (8 * (i % c.bytes)));
        ID3D12Resource* t = h.tex(W, W, f, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_NONE);
        h.begin();
        upload_tex(h, up, 0, t, d, W, W, uint32_t(c.bytes), D3D12_RESOURCE_STATE_COMMON);
        h.dev->CreateShaderResourceView(t, nullptr, heap->GetCPUDescriptorHandleForHeapStart());
        h.cl->SetDescriptorHeaps(1, &heap), h.cl->SetComputeRootSignature(sig), h.cl->SetPipelineState(pso);
        h.cl->SetComputeRootDescriptorTable(0, heap->GetGPUDescriptorHandleForHeapStart());
        h.cl->SetComputeRootUnorderedAccessView(1, got->GetGPUVirtualAddress());
        D3D12_RESOURCE_BARRIER b[2] = {tr(t, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE), tr(got, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)};
        h.cl->ResourceBarrier(2, b);
        h.cl->Dispatch(W / 8, W / 8, 1);
        b[0] = tr(got, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        h.cl->ResourceBarrier(1, b);
        h.cl->CopyBufferRegion(rb, 0, got, 0, N * 16);
        b[0] = tr(got, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
        h.cl->ResourceBarrier(1, b);
        h.submit();
        const float* m = nullptr;
        check(rb->Map(0, nullptr, reinterpret_cast<void**>(const_cast<float**>(&m))), "map");
        bad += fmtv::read_check(c, d, m);
        rb->Unmap(0, nullptr);
        t->Release();
    }
    h.debug_report();
    return bad ? 3 : 0;
}

// --srgbout <dir> <f16 dir> <ow> <oh> <frames> <14|15>: the frames of an sRGB output texture (--ofmt 14 / 15) against the
// sRGB encoding of the rgba16f frames of the same run: the largest difference in 8-bit steps, exit 3 above 1
static int srgb_check(const std::string& od, const std::string& fd, uint32_t ow, uint32_t oh, int nf, int fmt) {
    int bad = 0;
    for (int f = 0; f < nf; ++f) {
        char n[32];
        snprintf(n, sizeof n, "/f%04d", f);
        std::vector<uint8_t> a(size_t(ow) * oh * 4);
        std::vector<uint16_t> b(a.size());
        std::ifstream ia(od + n + ".raw", std::ios::binary), ib(fd + n + ".rgba16f", std::ios::binary);
        if (!ia.read(reinterpret_cast<char*>(a.data()), std::streamsize(a.size())) || !ib.read(reinterpret_cast<char*>(b.data()), std::streamsize(b.size() * 2))) {
            printf("frame %d: MISSING\n", f), ++bad;
            continue;
        }
        double mx = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            const size_t k = i % 4;
            const double c = std::clamp(double(DirectX_h2f(b[i])), 0.0, 1.0);
            const double e = k == 3 ? c : c <= 0.0031308 ? 12.92 * c : 1.055 * std::pow(c, 1.0 / 2.4) - 0.055;
            mx = std::max(mx, std::abs(e * 255.0 - a[fmt == 15 && k != 3 ? i - k + 2 - k : i]));
        }
        printf("frame %d: largest difference %.2f steps\n", f, mx);
        bad += !(mx <= 1.0);
    }
    return bad ? 3 : 0;
}

// an argument or environment value (ANSI) as the runtime's paths
static std::wstring wide(const char* s) {
    std::wstring w(strlen(s), L'\0');
    w.resize(size_t(MultiByteToWideChar(CP_ACP, 0, s, int(strlen(s)), w.data(), int(w.size()))));
    return w;
}

// --check <nvngx_dlss.dll>: a context of each preset (K, L, M) created and destroyed on the AMD adapter, as the kit's
// runs make them (OSR_CACHE / OSR_DATA, 1280x720 -> 1920x1080): the runtime's own verdict on the weights, one line per
// preset; exit 0 when all three are taken
static int check_dll(const char* path) {
    try {
        Host h;
        h.init();
        OsrApi api{};
        if (OsrGetApi(OSR_ABI_VERSION, &api) != OSR_OK) throw std::runtime_error("OsrGetApi");
        const std::wstring dll = wide(path);
        std::wstring cache_env, data_env;
        int bad = 0;
        for (const char* p : {"K", "L", "M"}) {
            OsrCreateInfo ci{};
            ci.size = sizeof ci;
            ci.preset = p[0] == 'L' ? OSR_PRESET_L : p[0] == 'M' ? OSR_PRESET_M : OSR_PRESET_K;
            ci.flags = OSR_CREATE_HDR | OSR_CREATE_MV_LOW_RES | OSR_CREATE_DEPTH_INVERTED;
            ci.backend = OSR_BACKEND_D3D12;
            ci.d3d12_device = h.dev;
            ci.max_render_width = 1280, ci.max_render_height = 720, ci.output_width = 1920, ci.output_height = 1080;
            ci.dlss_path = dll.c_str();
            if (const char* ce = getenv("OSR_CACHE")) cache_env = wide(ce), ci.cache_dir = cache_env.c_str();
            if (const char* de = getenv("OSR_DATA")) data_env = wide(de), ci.data_dir = data_env.c_str();
            void* ctx = nullptr;
            if (api.Create(&ci, &ctx) == OSR_OK) {
                OsrInfo inf{};
                inf.size = sizeof inf;
                const bool other = api.GetInfo(ctx, &inf) == OSR_OK && strstr(inf.message, "found by content");
                api.Destroy(ctx);
                printf("preset %s: weights taken%s\n", p, other ? " (found by content, other build of 310.9.16)" : "");
            } else {
                char e[512];
                api.GetLastError(e, sizeof e);
                printf("preset %s: refused: %s\n", p, e);
                bad += !strstr(e, "preset K only");   // the RX 6000 set runs K alone: L / M refused by design
            }
        }
        h.debug_report();
        return bad ? 4 : 0;
    } catch (const std::exception& e) {
        printf("error: %s\n", e.what());
        return 1;
    }
}

// --dropcheck: Dispatch in the command lists' vtable (slot 14) returns without recording for the first n calls
static int g_drop = 0;
static void(STDMETHODCALLTYPE* g_dispatch)(ID3D12GraphicsCommandList*, UINT, UINT, UINT) = nullptr;
static void STDMETHODCALLTYPE drop_dispatch(ID3D12GraphicsCommandList* l, UINT x, UINT y, UINT z) {
    if (g_drop > 0) return void((--g_drop, printf("dispatch %u x %u x %u dropped\n", x, y, z)));
    g_dispatch(l, x, y, z);
}
static void drop_dispatches(ID3D12GraphicsCommandList* l, int n) {
    auto** slot = &(*reinterpret_cast<decltype(g_dispatch)**>(l))[14];
    DWORD old = 0;
    if (!VirtualProtect(slot, sizeof *slot, PAGE_READWRITE, &old)) throw std::runtime_error("--dropcheck: VirtualProtect");
    g_drop = n, g_dispatch = *slot, *slot = drop_dispatch;
    VirtualProtect(slot, sizeof *slot, old, &old);
}

int main(int argc, char** argv) {
    if (argc >= 3 && !strcmp(argv[1], "--check")) return check_dll(argv[2]);
    if (argc >= 8 && !strcmp(argv[1], "--fmtout")) return fmtv::out_check(argv[2], argv[3], atoi(argv[4]), atoi(argv[5]), atoi(argv[6]), fmtv::by_dxgi(atoi(argv[7])));
    if (argc >= 2 && !strcmp(argv[1], "--fmthw")) {
        try {
            return hw_check();
        } catch (const std::exception& e) {
            fprintf(stderr, "error: %s\n", e.what());
            return 1;
        }
    }
    if (argc >= 7 && !strcmp(argv[1], "--score"))
        return score(argv[2], argv[3], atoi(argv[4]), atoi(argv[5]), atoi(argv[6]), argc > 7 && !strcmp(argv[7], "mk"));
    if (argc >= 8 && !strcmp(argv[1], "--srgbout")) return srgb_check(argv[2], argv[3], atoi(argv[4]), atoi(argv[5]), atoi(argv[6]), atoi(argv[7]));
    if (argc >= 6 && !strcmp(argv[1], "--gen")) {
        try {
            return gen_kit(argv[2], atoi(argv[3]), atoi(argv[4]), atoi(argv[5]));
        } catch (const std::exception& e) {
            fprintf(stderr, "error: %s\n", e.what());
            return 1;
        }
    }
    if (argc < 10) {
        fprintf(stderr, "usage: osr_rt_validate <kit dir> <rw> <rh> <ow> <oh> <frames> <jitter file> <nvngx_dlss.dll> <out dir> [--loop N] [--depthreg]\n");
        return 2;
    }
    try {
        const std::string kit = argv[1], outdir = argv[9];
        const uint32_t rw = atoi(argv[2]), rh = atoi(argv[3]), ow = atoi(argv[4]), oh = atoi(argv[5]);
        const int nf = atoi(argv[6]);
        int loop = 0;
        bool depthreg = false, mvhi = false, nodepth = false, ldr = false, ae = false, states = false, c11 = false, d32 = false, c9e5 = false, c9e5ref = false;
        bool srgb = false, srgbref = false, recreate = false, mv16 = false, mv64 = false, badout = false, failok = false, ouav = false, otypeless = false, inplace = false;
        int fc = 0, fd = 0, fm = 0, fe = 0, fo = 0;
        bool fref = false;
        float mvn = 0;
        int ofmt = 0, cfmt = 0, dfmt = DXGI_FORMAT_D32_FLOAT, failed = 0;
        uint32_t pad = 0, mxw = 0, mxh = 0, dw = 0, dh = 0;
        bool drs = false;
        int span_a = -1, span_b = -1, warm = 0, poison = -1, cycle = 0;
        uint16_t spark = 0;
        int cycles = 0;
        int drop = 0;   // --dropcheck
        std::set<int> odd, resets{0}, skips;   // --discard / --unhooked / --unhookedlate; --reset
        Host::How odd_how = Host::Run;
        int late = 0;
        const char* sdk = nullptr;
        bool tight = false;
        int sus_w = 0, sus_n = 0;   // --sustain W N: W warm-up frames, then N timed ones, the GPU never idle (3 frames per list, 2 lists in flight)
        bool nobs = false;          // frame() records into the list the caller set up (no begin / submit)
        uint32_t ww = 0, wh = 0, ovw = 0, ovh = 0, preset2 = 0;
        int efmt = 0;
        bool expodrop = false;
        float ramp = 0;   // --exporamp R: exposure texture 1 + R * frame (same colour: an eye adaptation)
        uint32_t preset = OSR_PRESET_K;
        for (int i = 10; i < argc; ++i) {
            if (!strcmp(argv[i], "--loop") && i + 1 < argc) loop = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--sustain") && i + 2 < argc) sus_w = atoi(argv[i + 1]), sus_n = atoi(argv[i + 2]), i += 2;
            else if (!strcmp(argv[i], "--preset") && i + 1 < argc) ++i, preset = argv[i][0] == 'L' ? OSR_PRESET_L : argv[i][0] == 'M' ? OSR_PRESET_M : OSR_PRESET_K;
            else if (!strcmp(argv[i], "--depthreg")) depthreg = true;
            else if (!strcmp(argv[i], "--mvhi")) mvhi = true;     // MV at output size: the kit's, nearest render pixel, in output pixels (RG32F)
            else if (!strcmp(argv[i], "--nodepth")) nodepth = true;
            else if (!strcmp(argv[i], "--ldr")) ldr = true;       // colour c / (1 + c) per channel (f16), flag IsHDR off
            else if (!strcmp(argv[i], "--ae")) ae = true;         // AutoExposure, no exposure texture
            else if (!strcmp(argv[i], "--exporamp") && i + 1 < argc) ramp = float(atof(argv[++i]));
            else if (!strcmp(argv[i], "--efmt") && i + 1 < argc) efmt = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--expodrop")) expodrop = true;
            else if (!strcmp(argv[i], "--pad") && i + 1 < argc) pad = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--maxr") && i + 2 < argc) mxw = atoi(argv[i + 1]), mxh = atoi(argv[i + 2]), i += 2;
            else if (!strcmp(argv[i], "--states")) states = true;
            else if (!strcmp(argv[i], "--recreate")) recreate = true;
            else if (!strcmp(argv[i], "--preset2") && i + 1 < argc) ++i, recreate = true, preset2 = argv[i][0] == 'L' ? OSR_PRESET_L : argv[i][0] == 'M' ? OSR_PRESET_M : OSR_PRESET_K;
            else if (!strcmp(argv[i], "--poison") && i + 1 < argc) poison = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--spark") && i + 1 < argc) spark = uint16_t(strtoul(argv[++i], nullptr, 16));
            else if (!strcmp(argv[i], "--cycle") && i + 1 < argc) cycle = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--cycles") && i + 1 < argc) cycles = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--span") && i + 2 < argc) span_a = atoi(argv[i + 1]), span_b = atoi(argv[i + 2]), i += 2;
            else if (!strcmp(argv[i], "--warm") && i + 3 < argc) warm = atoi(argv[i + 1]), ww = atoi(argv[i + 2]), wh = atoi(argv[i + 3]), i += 3;
            else if ((!strcmp(argv[i], "--down") || !strcmp(argv[i], "--drs")) && i + 2 < argc)
                drs = argv[i][4] == 's', dw = atoi(argv[i + 1]), dh = atoi(argv[i + 2]), i += 2;
            else if (!strcmp(argv[i], "--c11")) c11 = true;
            else if (!strcmp(argv[i], "--c9e5")) c9e5 = true;
            else if (!strcmp(argv[i], "--c9e5ref")) c9e5ref = true;
            else if (!strcmp(argv[i], "--d32")) d32 = true;
            else if (!strcmp(argv[i], "--srgb")) srgb = ldr = true;
            else if (!strcmp(argv[i], "--srgbref")) srgbref = ldr = true;
            else if (!strcmp(argv[i], "--mv16")) mv16 = true;
            else if (!strcmp(argv[i], "--mv64")) mv64 = mv16 = true;
            else if (!strcmp(argv[i], "--badout")) badout = true;
            else if (!strcmp(argv[i], "--ofmt") && i + 1 < argc) ofmt = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--ouav")) ouav = true;           // the --ofmt 13 texture takes a UAV (RE Engine)
            else if (!strcmp(argv[i], "--otypeless")) otypeless = true;
            else if (!strcmp(argv[i], "--inplace")) inplace = true;
            else if (!strcmp(argv[i], "--cfmt") && i + 1 < argc) cfmt = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--dfmt") && i + 1 < argc) dfmt = atoi(argv[++i]), d32 = true;
            else if (!strcmp(argv[i], "--failok")) failok = true;
            else if (!strcmp(argv[i], "--fc") && i + 1 < argc) fc = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--fd") && i + 1 < argc) fd = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--fm") && i + 1 < argc) fm = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--fe") && i + 1 < argc) fe = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--fo") && i + 1 < argc) fo = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--fref")) fref = true;
            else if (!strcmp(argv[i], "--mvn") && i + 1 < argc) mvn = float(atof(argv[++i]));
            else if (!strcmp(argv[i], "--dropcheck") && i + 1 < argc) drop = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--discard") && i + 1 < argc) odd_how = Host::Discard, odd.insert(atoi(argv[++i]));
            else if (!strcmp(argv[i], "--unhooked") && i + 1 < argc) odd_how = Host::Unhooked, odd.insert(atoi(argv[++i]));
            else if (!strcmp(argv[i], "--unhookedlate") && i + 1 < argc) odd_how = Host::UnhookedLate, odd.insert(atoi(argv[++i]));
            else if (!strcmp(argv[i], "--late") && i + 1 < argc) late = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--skip") && i + 1 < argc) skips.insert(atoi(argv[++i]));
            else if (!strcmp(argv[i], "--reset") && i + 1 < argc) resets.insert(atoi(argv[++i]));
            else if ((!strcmp(argv[i], "--tight") || !strcmp(argv[i], "--tightref")) && i + 1 < argc) tight = !argv[i][7], sdk = argv[++i];
        }
        std::vector<float> jit;
        {
            std::ifstream jf(argv[7]);
            float a, b;
            while (jf >> a >> b) jit.push_back(a), jit.push_back(b);
        }
        if (int(jit.size()) < 2 * nf) throw std::runtime_error("jitter file has fewer frames");
        std::wstring dll = wide(argv[8]);

        Host h;
        h.sdk = sdk;
        h.late = late;
        if (tight) h.tight = D3D12_RESOURCE_FLAGS(0x400);   // D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT
        h.init();
        if (drop) drop_dispatches(h.cl, drop);
        OsrApi api{};
        if (OsrGetApi(OSR_ABI_VERSION, &api) != OSR_OK) throw std::runtime_error("OsrGetApi");
        OsrCreateInfo ci{};
        ci.size = sizeof ci;
        ci.preset = preset;
        ci.flags = (ldr ? 0 : OSR_CREATE_HDR) | (ae ? OSR_CREATE_AUTO_EXPOSURE : 0) | (mvhi ? 0 : OSR_CREATE_MV_LOW_RES) | (depthreg ? 0 : OSR_CREATE_DEPTH_INVERTED);
        ci.backend = OSR_BACKEND_D3D12;
        ci.d3d12_device = h.dev;
        ci.max_render_width = mxw ? mxw : rw, ci.max_render_height = mxh ? mxh : rh, ci.output_width = ow, ci.output_height = oh;
        ci.dlss_path = dll.c_str();
        std::wstring cache_env, data_env;
        if (const char* ce = getenv("OSR_CACHE")) cache_env = wide(ce), ci.cache_dir = cache_env.c_str();   // tests: an ELF cache of their own
        if (const char* de = getenv("OSR_DATA")) data_env = wide(de), ci.data_dir = data_env.c_str();   // tests: another kernel set
        void* ctx = nullptr;
        auto create = [&] {
            auto t0 = GetTickCount64();
            if (api.Create(&ci, &ctx) != OSR_OK) {
                char e[512];
                api.GetLastError(e, sizeof e);
                throw std::runtime_error(std::string("Create: ") + e);
            }
            printf("create %llu ms\n", (unsigned long long)(GetTickCount64() - t0));
        };
        create();

        const auto SRV = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        const auto IST = states ? D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE : SRV;
        const auto DIST = states && d32 ? D3D12_RESOURCE_STATE_DEPTH_READ : IST;
        // --fc / --fd / --fm / --fe / --fo: bytes a texel, and the kit's texels (`base`) stored in the format
        auto fbytes = [&](int f, uint32_t b) { return f && !fref ? uint32_t(fmtv::by_dxgi(f).bytes) : b; };
        auto stored = [&](std::vector<uint8_t> d, const char* base, int f) { return f ? fmtv::convert(d, fmtv::Codec(base), fmtv::by_dxgi(f), fref) : d; };
        bool fo_uav = false;
        if (fo) {
            D3D12_FEATURE_DATA_FORMAT_SUPPORT fs{DXGI_FORMAT(fo)};
            check(h.dev->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &fs, sizeof fs), "output format");
            fo_uav = fs.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE, ofmt = fo_uav ? 12 : 13;
            printf("output format %d: UAV %d\n", fo, fo_uav);
        }
        const auto OST = inplace ? IST : states || (ofmt >= 13 && !ouav) ? D3D12_RESOURCE_STATE_COMMON : D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        const uint32_t pw = rw + pad, ph = rh + pad, cb = fbytes(fc, c11 || c9e5 || srgb ? 4 : 8), db = fbytes(fd, 4), eb = fbytes(fe, 4);
        ID3D12Resource* color = h.tex(pw, ph, fc && !fref ? DXGI_FORMAT(fc) : cfmt ? DXGI_FORMAT(cfmt) : c11 ? DXGI_FORMAT_R11G11B10_FLOAT : c9e5 ? DXGI_FORMAT_R9G9B9E5_SHAREDEXP : srgb ? DXGI_FORMAT_R8G8B8A8_UNORM_SRGB : DXGI_FORMAT_R16G16B16A16_FLOAT, IST,
                                      srgb || (fc && !fref) ? D3D12_RESOURCE_FLAG_NONE : D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        const bool fds = fd == 40 || fd == 45 || fd == 55;
        ID3D12Resource* depth = fd && !fref ? h.tex(pw, ph, DXGI_FORMAT(fd), DIST, fds ? D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL : D3D12_RESOURCE_FLAG_NONE) : d32 ? h.tex(pw, ph, DXGI_FORMAT(dfmt), DIST, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) : h.tex(pw, ph, DXGI_FORMAT_R32_FLOAT, IST);
        const DXGI_FORMAT mvf = fm ? (fref ? DXGI_FORMAT_R32G32_FLOAT : DXGI_FORMAT(fm)) : mv64 ? DXGI_FORMAT_R16G16B16A16_FLOAT : mvhi && !mv16 ? DXGI_FORMAT_R32G32_FLOAT : DXGI_FORMAT_R16G16_FLOAT;
        const uint32_t mvb = fm ? fbytes(fm, 8) : mvf == DXGI_FORMAT_R16G16_FLOAT ? 4 : 8;
        ID3D12Resource* mv = mvhi ? h.tex(ow + pad, oh + pad, mvf, IST) : h.tex(pw, ph, mvf, IST, fm && !fref ? D3D12_RESOURCE_FLAG_NONE : D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        ID3D12Resource* expo = h.tex(efmt ? 2 : 1, 1, efmt ? DXGI_FORMAT(efmt) : fe && !fref ? DXGI_FORMAT(fe) : DXGI_FORMAT_R32_FLOAT, SRV, fe && !fref ? D3D12_RESOURCE_FLAG_NONE : D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        const DXGI_FORMAT ofm = fo ? DXGI_FORMAT(fo) : ofmt == 1 ? DXGI_FORMAT_R8G8B8A8_UNORM : ofmt == 2 ? DXGI_FORMAT_B8G8R8A8_UNORM : ofmt == 3 ? DXGI_FORMAT_R10G10B10A2_UNORM
                              : ofmt == 10 ? DXGI_FORMAT_R11G11B10_FLOAT : ofmt == 11 ? DXGI_FORMAT_R32G32B32A32_FLOAT
                              : ofmt == 13 ? DXGI_FORMAT_R9G9B9E5_SHAREDEXP : ofmt == 14 ? DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
                              : ofmt == 15 ? DXGI_FORMAT_B8G8R8A8_UNORM_SRGB : DXGI_FORMAT_R16G16B16A16_FLOAT;
        const uint32_t obpp = fo ? uint32_t(fmtv::by_dxgi(fo).bytes) : ofmt == 11 ? 16 : ofmt ? 4 : 8;
        const DXGI_FORMAT otf = !otypeless ? ofm : ofmt == 1 ? DXGI_FORMAT_R8G8B8A8_TYPELESS : ofmt == 2 ? DXGI_FORMAT_B8G8R8A8_TYPELESS
                              : ofmt == 3 ? DXGI_FORMAT_R10G10B10A2_TYPELESS : ofmt == 11 ? DXGI_FORMAT_R32G32B32A32_TYPELESS
                              : ofmt == 0 ? DXGI_FORMAT_R16G16B16A16_TYPELESS : ofm;
        ID3D12Resource* out = h.tex(ow + pad, oh + pad, otf, OST, ofmt >= 13 && !ouav ? D3D12_RESOURCE_FLAG_NONE : D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        if (inplace) out = color;
        const uint64_t cp = (uint64_t(pw) * cb + 255) & ~255ull, dp = (uint64_t(pw) * db + 255) & ~255ull;
        const uint64_t o_c = 0, o_d = o_c + cp * ph, o_m = (o_d + dp * ph + 511) & ~511ull,
                       o_e = (o_m + (mvhi ? ((uint64_t(ow + pad) * 8 + 255) & ~255ull) * (oh + pad) : ((uint64_t(pw) * mvb + 255) & ~255ull) * ph) + 511) & ~511ull;
        ID3D12Resource* up = h.buf(o_e + 512, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        const uint32_t opitch = (ow * obpp + 255) & ~255u;
        ID3D12Resource* rb = h.buf(uint64_t(opitch) * oh, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);

        if (warm && (!ww || !wh || ww > rw || wh > rh)) throw std::runtime_error("--warm: W x H must be 1..render size");
        if (dw && (dw > rw || dh > rh || !dh)) throw std::runtime_error("--down / --drs: W x H must be 1..render size");
        // the kit frame (w x h texels of b bytes) sampled at the nearest texel into a W x H image at the top left of a
        // zeroed w x h one; motion (RG16F): the vectors scaled to the smaller render
        auto shrink = [&](const std::vector<uint8_t>& d, uint32_t b, bool motion, uint32_t W, uint32_t H) {
            std::vector<uint8_t> o(d.size());
            for (uint32_t y = 0; y < H; ++y)
                for (uint32_t x = 0; x < W; ++x) {
                    const uint32_t sx = std::min(uint32_t((x + 0.5) * rw / W), rw - 1), sy = std::min(uint32_t((y + 0.5) * rh / H), rh - 1);
                    uint8_t* q = o.data() + (size_t(y) * rw + x) * b;
                    memcpy(q, d.data() + (size_t(sy) * rw + sx) * b, b);
                    if (motion) {
                        uint16_t v[2];
                        memcpy(v, q, 4);
                        v[0] = DirectX_f2h(DirectX_h2f(v[0]) * float(W) / float(rw)), v[1] = DirectX_f2h(DirectX_h2f(v[1]) * float(H) / float(rh));
                        memcpy(q, v, 4);
                    }
                }
            return o;
        };
        // --mv64: RG16F texels -> RGBA16F, the same halves in red / green, junk in blue / alpha
        auto wide = [&](const std::vector<uint8_t>& d) {
            if (!mv64) return d;
            static const uint16_t junk[6] = {0x7e00, 0x7c00, 0xfc00, 0x0001, 0x8000, 0x7bff};
            std::vector<uint8_t> o(d.size() * 2);
            for (size_t i = 0; i < d.size() / 4; ++i) {
                memcpy(o.data() + 8 * i, d.data() + 4 * i, 4);
                memcpy(o.data() + 8 * i + 4, &junk[i % 6], 2), memcpy(o.data() + 8 * i + 6, &junk[(i * 7 + 2) % 6], 2);
            }
            return o;
        };
        auto frame = [&](int f, bool load, bool dump) {
            if (!nobs) h.begin();
            const bool down = ovw ? (ovw != rw || ovh != rh) : dw && (span_a >= 0 ? f >= span_a && f < span_b : !drs || (f & 1));
            const uint32_t fw = ovw ? ovw : down ? dw : rw, fh = ovh ? ovh : down ? dh : rh;
            auto sh = [&](std::vector<uint8_t> d, uint32_t b, bool motion = false) { return down ? shrink(d, b, motion, fw, fh) : d; };
            if (load) {
                char n[32];
                const int cph = cycle > 1 ? f % (2 * cycle - 2) : f;
                const bool back = cycle > 1 && cph >= cycle;
                const int kf = back ? 2 * cycle - 2 - cph : cph;
                snprintf(n, sizeof n, "%04d.raw", kf);
                std::vector<uint8_t> col = read_file(kit + "/color/" + n);
                if (srgb || srgbref) {   // c / (1 + c), sRGB-encoded bytes; srgbref: those bytes decoded, f16
                    uint16_t* px = reinterpret_cast<uint16_t*>(col.data());
                    std::vector<uint8_t> o(srgb ? col.size() / 2 : col.size());
                    for (size_t i = 0; i < col.size() / 2; ++i) {
                        const double v = std::max(0.0, double(DirectX_h2f(px[i]))), t = v / (1.0 + v);
                        const double e = t <= 0.0031308 ? 12.92 * t : 1.055 * std::pow(t, 1.0 / 2.4) - 0.055;
                        const uint8_t b = i % 4 == 3 ? 255 : uint8_t(std::nearbyint(std::min(1.0, e) * 255.0));
                        const double c = b / 255.0, l = c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
                        if (srgb) o[i] = b;
                        else {
                            const uint16_t hb = d2h(l);
                            memcpy(o.data() + 2 * i, &hb, 2);
                        }
                    }
                    col.swap(o);
                } else if (ldr) {   // f16 rgba: tone map per channel (LDR)
                    uint16_t* px = reinterpret_cast<uint16_t*>(col.data());
                    for (size_t i = 0; i < col.size() / 2; ++i) {
                        if (i % 4 == 3) continue;
                        float v = DirectX_h2f(px[i]);
                        px[i] = DirectX_f2h(v > 0 ? v / (1.0f + v) : 0.0f);
                    }
                }
                // --poison F: on frame F, 16 x 16 blocks of the kit colour NaN / +inf / -inf / 65504, of the depth NaN, of the
                // motion NaN (what a game's bad pixel feeds)
                auto blk = [&](std::vector<uint8_t>& d, uint32_t bpp, uint32_t x0, uint32_t y0, const void* v, uint32_t vb) {
                    for (uint32_t y = y0; y < std::min(y0 + 16, rh); ++y)
                        for (uint32_t x = x0; x < std::min(x0 + 16, rw); ++x)
                            for (uint32_t k = 0; k + vb <= bpp; k += vb) if (vb != 2 || bpp != 8 || k < 6) memcpy(d.data() + (size_t(y) * rw + x) * bpp + k, v, vb);
                };
                // --spark HHHH: 300 single texels a frame, elsewhere each frame, set to that f16 value (7C00 inf, 7E00 NaN)
                if (spark && !srgb && !srgbref) {
                    uint32_t s = 2654435769u * uint32_t(f + 1);
                    for (int k = 0; k < 300; ++k) {
                        s = s * 1664525u + 1013904223u;
                        const size_t at = (size_t(8 + (s >> 8) % (rh - 16)) * rw + 8 + (s >> 4) % (rw - 16)) * 8;
                        for (int c = 0; c < 3; ++c) memcpy(col.data() + at + 2 * c, &spark, 2);
                    }
                }
                if (f == poison && !srgb && !srgbref) {
                    const uint16_t hv[4] = {0x7E00, 0x7C00, 0xFC00, 0x7BFF};
                    for (int k = 0; k < 4; ++k) blk(col, 8, 200 * (k + 1) % rw, 100 * (k + 1) % rh, &hv[k], 2);
                }
                if (c11) {   // f16 rgba -> r11g11b10f
                    const uint16_t* px = reinterpret_cast<const uint16_t*>(col.data());
                    std::vector<uint8_t> o(col.size() / 2);
                    for (size_t i = 0; i < o.size() / 4; ++i) {
                        const uint32_t v = small_float(DirectX_h2f(px[4 * i]), 6) | small_float(DirectX_h2f(px[4 * i + 1]), 6) << 11 |
                                           small_float(DirectX_h2f(px[4 * i + 2]), 5) << 22;
                        memcpy(o.data() + 4 * i, &v, 4);
                    }
                    col.swap(o);
                }
                if (c9e5 || c9e5ref) {   // f16 rgba -> r9g9b9e5 (c9e5ref: its decoded values as f16, alpha 1)
                    uint16_t* px = reinterpret_cast<uint16_t*>(col.data());
                    std::vector<uint8_t> o(c9e5 ? col.size() / 2 : col.size());
                    for (size_t i = 0; i < col.size() / 8; ++i) {
                        const float v[3] = {DirectX_h2f(px[4 * i]), DirectX_h2f(px[4 * i + 1]), DirectX_h2f(px[4 * i + 2])};
                        const uint32_t w = pack_rgb9e5(v);
                        if (c9e5) {
                            memcpy(o.data() + 4 * i, &w, 4);
                            continue;
                        }
                        const float s = std::ldexp(1.0f, int(w >> 27) - 24);
                        const uint16_t q[4] = {DirectX_f2h(float(w & 511u) * s), DirectX_f2h(float((w >> 9) & 511u) * s),
                                               DirectX_f2h(float((w >> 18) & 511u) * s), DirectX_f2h(1.0f)};
                        memcpy(o.data() + 8 * i, q, 8);
                    }
                    col.swap(o);
                }
                upload_tex(h, up, o_c, color, padded(sh(stored(col, "r16g16b16a16f", fc), cb), rw, rh, cb, pad), pw, ph, cb, IST);
                std::vector<uint8_t> dep = read_file(kit + "/depth/" + n);
                if (f == poison) { const uint32_t nan = 0x7FC00000u; blk(dep, 4, 300 % rw, 500 % rh, &nan, 4); }
                upload_tex(h, up, o_d, depth, padded(sh(stored(dep, "r32f", fd), db), rw, rh, db, pad), pw, ph, db, DIST);
                if (mvhi) {
                    const uint32_t mb = mv16 ? 4 : 8;
                    std::vector<uint8_t> m = read_file(kit + "/motion_vectors/" + n), o(size_t(ow) * oh * mb);
                    auto h2f = [](uint16_t x) { uint32_t s = (x & 0x8000u) << 16, e = (x >> 10) & 31, mt = x & 1023; float v;
                        if (e == 31) { uint32_t u = s | 0x7f800000u | (mt << 13); memcpy(&v, &u, 4); return v; }
                        v = e ? std::ldexp(float(mt | 1024), int(e) - 25) : std::ldexp(float(mt), -24); return s ? -v : v; };
                    for (uint32_t y = 0; y < oh; ++y)
                        for (uint32_t x = 0; x < ow; ++x) {
                            uint32_t sx = uint32_t((x + 0.5) * rw / ow), sy = uint32_t((y + 0.5) * rh / oh);
                            sx = sx < rw ? sx : rw - 1, sy = sy < rh ? sy : rh - 1;
                            const uint16_t* src = reinterpret_cast<const uint16_t*>(m.data()) + (size_t(sy) * rw + sx) * 2;
                            float v[2] = {h2f(src[0]) * float(ow) / float(rw), h2f(src[1]) * float(oh) / float(rh)};
                            if (mv16) {
                                const uint16_t hv[2] = {DirectX_f2h(v[0]), DirectX_f2h(v[1])};
                                memcpy(o.data() + (size_t(y) * ow + x) * 4, hv, 4);
                            } else memcpy(o.data() + (size_t(y) * ow + x) * 8, v, 8);
                        }
                    upload_tex(h, up, o_m, mv, padded(wide(o), ow, oh, mvb, pad), ow + pad, oh + pad, mvb, IST);
                } else {
                    std::vector<uint8_t> mvd = read_file(kit + "/motion_vectors/" + n);
                    if (back)   // played backwards: the vectors turned around (approximately)
                        for (size_t i = 1; i < mvd.size(); i += 2) mvd[i] ^= 0x80;
                    if (f == poison) { const uint16_t nan = 0x7E00; blk(mvd, 4, 700 % rw, 600 % rh, &nan, 2); }
                    if (mvn != 0)
                        for (size_t i = 0; i < mvd.size(); i += 2) {
                            uint16_t v;
                            memcpy(&v, &mvd[i], 2), v = fmtv::to_half(fmtv::from_half(v) / mvn), memcpy(&mvd[i], &v, 2);
                        }
                    upload_tex(h, up, o_m, mv, padded(wide(fm ? stored(fmtv::convert(sh(mvd, 4, true), fmtv::Codec("r16g16f"), fmtv::Codec("r32g32f"), false), "r32g32f", fm) : sh(mvd, 4, true)), rw, rh, mvb, pad), pw, ph, mvb, IST);
                }
                std::vector<uint8_t> ex = read_file(kit + "/exposure/" + n);
                if (ramp != 0) { float v; memcpy(&v, ex.data(), 4); v *= 1.0f + ramp * float(f); memcpy(ex.data(), &v, 4); }
                if (efmt) {   // (junk, value): the value in red, junk in the other channels
                    float v;
                    memcpy(&v, ex.data(), 4);
                    const uint32_t eb2 = efmt == 2 ? 16 : efmt == 10 || efmt == 16 ? 8 : efmt == 34 ? 4 : 2, cb1 = efmt == 2 || efmt == 16 ? 4 : 2;
                    ex.assign(2 * eb2, 0x3A);
                    const uint16_t hv = efmt == 56 ? uint16_t(std::nearbyint(std::min(v, 1.0f) * 65535.0f)) : DirectX_f2h(v);
                    memcpy(ex.data() + eb2, cb1 == 4 ? static_cast<const void*>(&v) : &hv, cb1);
                    upload_tex(h, up, o_e, expo, ex, 2, 1, eb2, SRV);
                } else upload_tex(h, up, o_e, expo, stored(ex, "r32f", fe), 1, 1, eb, SRV);
            }
            OsrFrame fr{};
            fr.size = sizeof fr;
            fr.flags = resets.count(f) && load ? OSR_FRAME_RESET : 0;
            fr.render_width = fw, fr.render_height = fh;
            fr.jitter_x = jit[2 * f], fr.jitter_y = jit[2 * f + 1];
            fr.mv_scale_x = fr.mv_scale_y = mvn;
            fr.color = {color, uint32_t(IST), pad, pad}, fr.depth = {nodepth ? nullptr : depth, uint32_t(DIST), pad, pad};
            fr.motion = {mv, uint32_t(IST), pad, pad};
            fr.exposure = {ae || (expodrop && f % 5 / 2 == 1) ? nullptr : expo, uint32_t(SRV), efmt ? 1u : 0u, 0};
            fr.output = {out, uint32_t(OST), pad + (badout ? 1u : 0u), pad};
            ID3D12QueryHeap* open = nullptr;
            if (skips.count(f)) {
                D3D12_QUERY_HEAP_DESC qd{D3D12_QUERY_HEAP_TYPE_OCCLUSION, 1};
                check(h.dev->CreateQueryHeap(&qd, IID_PPV_ARGS(&open)), "query heap");
                h.cl->BeginQuery(open, D3D12_QUERY_TYPE_OCCLUSION, 0);
                printf("frame %d inside an open query\n", f), dump = false;
            }
            if (api.Evaluate(ctx, &fr, h.cl) != OSR_OK) {
                char e[512];
                api.GetLastError(e, sizeof e);
                if (!failok) throw std::runtime_error(std::string("Evaluate: ") + e);
                printf("frame %d refused: %s\n", f, e);
                ++failed, dump = false;
            }
            if (open) h.cl->EndQuery(open, D3D12_QUERY_TYPE_OCCLUSION, 0);
            const Host::How how = odd.count(f) ? odd_how : Host::Run;
            if (how != Host::Run) printf("frame %d %s\n", f, how == Host::Discard ? "reset without being executed" : "executed behind the hook"), dump = false;
            if (dump) {
                D3D12_RESOURCE_BARRIER b = tr(out, OST, D3D12_RESOURCE_STATE_COPY_SOURCE);
                h.cl->ResourceBarrier(1, &b);
                D3D12_TEXTURE_COPY_LOCATION to{rb, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
                to.PlacedFootprint = {0, {otf, ow, oh, 1, opitch}};
                D3D12_TEXTURE_COPY_LOCATION from{out, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
                D3D12_BOX box{pad, pad, 0, pad + ow, pad + oh, 1};
                h.cl->CopyTextureRegion(&to, 0, 0, 0, &from, &box);
                std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
                h.cl->ResourceBarrier(1, &b);
            }
            if (!nobs) h.submit(how);
            if (open) open->Release();   // the submit waited
            if (dump) {
                uint8_t* m = nullptr;
                check(rb->Map(0, nullptr, reinterpret_cast<void**>(&m)), "map rb");
                char n[64];
                snprintf(n, sizeof n, ofmt ? "/f%04d.raw" : "/f%04d.rgba16f", f);
                std::ofstream o(outdir + n, std::ios::binary);
                for (uint32_t y = 0; y < oh; ++y) o.write(reinterpret_cast<const char*>(m + uint64_t(y) * opitch), std::streamsize(ow) * obpp);
                if (sus_n && !ofmt) {   // image check of the timed run: channel means and non-finite count of the last frame
                    double sm[3] = {};
                    uint64_t bad = 0;
                    for (uint32_t y = 0; y < oh; ++y)
                        for (uint32_t x = 0; x < ow; ++x)
                            for (int k = 0; k < 3; ++k) {
                                uint16_t v;
                                memcpy(&v, m + uint64_t(y) * opitch + 8ull * x + 2 * k, 2);
                                if ((v & 0x7C00u) == 0x7C00u) ++bad;
                                else sm[k] += DirectX_h2f(v);
                            }
                    const double np = double(ow) * oh;
                    printf("image mean %.6f %.6f %.6f nonfinite %llu\n", sm[0] / np, sm[1] / np, sm[2] / np, (unsigned long long)bad);
                }
                rb->Unmap(0, nullptr);
            }
        };
        if (warm) {
            ovw = ww, ovh = wh;
            for (int f = 0; f < warm; ++f) frame(f % nf, true, false);
            ovw = ovh = 0;
        }
        for (int f = 0; f < nf; ++f) frame(f, true, true);
        if (recreate) {
            if (preset2) ci.preset = preset2;   // the new context before the old one goes (as OptiScaler, which keeps it 2 s); the queue is idle
            void* old = ctx;
            create();
            api.Destroy(old);
            for (int f = 0; f < nf; ++f) frame(f, true, true);
        }
        for (int c = 0; c < cycles; ++c) {
            void* old = ctx;
            create();
            api.Destroy(old);
            for (int f = 0; f < 2; ++f) frame(f, true, false);
            PROCESS_MEMORY_COUNTERS_EX pm{};
            pm.cb = sizeof pm;
            GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pm), sizeof pm);
            DWORD handles = 0;
            GetProcessHandleCount(GetCurrentProcess(), &handles);
            DXGI_QUERY_VIDEO_MEMORY_INFO vm{};
            IDXGIFactory4* fac = nullptr;
            IDXGIAdapter3* ad = nullptr;
            if (SUCCEEDED(CreateDXGIFactory2(0, IID_PPV_ARGS(&fac))) && SUCCEEDED(fac->EnumAdapterByLuid(h.dev->GetAdapterLuid(), IID_PPV_ARGS(&ad))))
                ad->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &vm);
            if (ad) ad->Release();
            if (fac) fac->Release();
            printf("cycle %d: private %.1f MB, handles %lu, video %.1f MB\n", c + 1, pm.PrivateUsage / 1048576.0, handles, vm.CurrentUsage / 1048576.0);
        }
        if (loop > 0) {
            for (int i = 0; i < loop; ++i) frame(nf - 1, false, false);
            OsrInfo inf{};
            inf.size = sizeof inf;
            api.GetInfo(ctx, &inf);
            printf("gpu %.3f ms per frame (average of %u): copies + conversion %.3f, input %.3f, network %.3f, output + copy %.3f\n",
                   inf.gpu_ms_average, loop, inf.gpu_ms_parts[0], inf.gpu_ms_parts[1], inf.gpu_ms_parts[2], inf.gpu_ms_parts[3]);
        }
        if (sus_n > 0) {
            OsrInfo inf{};
            inf.size = sizeof inf;
            double s[3] = {}, pt[3][4] = {};
            uint32_t n[3] = {};
            LARGE_INTEGER qf, wt[3];
            QueryPerformanceFrequency(&qf);
            int ran = 0, rn[3] = {};
            auto mark = [&](int k) {   // the runtime sums the frames from 7 recordings ago on: settle, then read the running sums
                h.wait_for(h.fv);
                QueryPerformanceCounter(&wt[k]), rn[k] = ran;
                api.GetInfo(ctx, &inf);
                n[k] = inf.frames > 7 ? inf.frames - 7 : 0;
                s[k] = double(inf.gpu_ms_average) * n[k];
                for (int i = 0; i < 4; ++i) pt[k][i] = double(inf.gpu_ms_parts[i]) * n[k];
            };
            ID3D12GraphicsCommandList* cl0 = h.cl;
            auto run = [&](int count) {
                nobs = true;
                for (int i = 0; i < count; i += 3) {
                    h.begin_async();
                    h.cl = h.cls[h.cur];
                    for (int j = 0; j < 3; ++j) frame(nf - 1, false, false);
                    h.submit_async();
                    ran += 3;
                }
                h.cl = cl0;
                nobs = false;
            };
            run(sus_w);
            mark(0);
            run(sus_n / 2);
            mark(1);
            run(sus_n - sus_n / 2);
            mark(2);
            auto avg = [&](int a, int b) { return (s[b] - s[a]) / std::max(1u, n[b] - n[a]); };
            auto part = [&](int i) { return (pt[2][i] - pt[0][i]) / std::max(1u, n[2] - n[0]); };
            printf("sustain %.4f ms per frame (%u frames after %d warm-up; halves %.4f / %.4f): copies %.4f, input %.4f, network %.4f, output %.4f\n",
                   avg(0, 2), n[2] - n[0], sus_w, avg(0, 1), avg(1, 2), part(0), part(1), part(2), part(3));
            // the wall clock of the timed frames, the GPU never idle: what a game's frame pays, hand-overs included
            printf("wall %.4f ms per frame (%d frames)\n", double(wt[2].QuadPart - wt[0].QuadPart) * 1000.0 / double(qf.QuadPart) / std::max(1, rn[2] - rn[0]),
                   rn[2] - rn[0]);
            frame(nf - 1, false, true);
        }
        api.Destroy(ctx);
        h.wait_for(h.fv);
        h.debug_report();
        printf("ok, %d frames%s\n", nf, failed ? (", " + std::to_string(failed) + " refused").c_str() : "");
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
