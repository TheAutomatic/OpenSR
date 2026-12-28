// SPDX-License-Identifier: GPL-3.0-or-later
// Stage A end-to-end integration harness:
// Mode 1 ("optiscaler"): Loads real official OptiScaler.dll (dxgi.dll in CWD) with explicit
//   [Plugins] LoadAsiPlugins=true and [Upscalers] Dx12Upscaler=OpenSR (NO auto!), runs
//   NVSDK_NGX_D3D12_Init_ProjectID -> AllocateParameters -> CreateFeature(SuperSampling) ->
//   EvaluateFeature (N frames, HDR RGBA16F) -> readback check -> ReleaseFeature -> Shutdown1.
// Mode 2 ("direct-asi"): Loads opensr-amd.asi directly, invokes OptiPluginInit with a mock
//   OptiPluginApi v3 host, verifies RegisterProvider("OpenSR", OptiProvider_Dlss) returns true,
//   drives GetProc -> Init_Ext -> CreateFeature -> EvaluateFeature (with real GPU queue submit!) ->
//   ReleaseFeature (proving GPU fence retirement!) -> Shutdown1 (2-arg) -> FreeLibrary clean unload.
// Mode 3 ("retire"): as direct-asi, then contexts released while their list was thrown away, destroyed, wrapped by another
//   layer or still queued: what is freed and when, by the adapter's video memory.
// Mode 4 ("drs"): as direct-asi, then frames larger than the size the feature was made with.
// Mode 5 ("memory"): as direct-asi, after a CreateFeature that found no memory.
// Mode 6 ("views"): two features in one frame, each on its own list, as a split screen. The copy of this program named as an
//   Unreal game (<project>-Win64-Shipping.exe) says whose rules the plugin follows; "readable" gives the colour and the motion
//   vectors as The Medium does, in textures that cannot be a render target / UAV ("readable-any": that can), "written" as the
//   other Unreal games do. A list the debug layer objects to or whose Close fails is never run.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>

#include "optiscaler_plugin.h"
#include "osr_ngx_abi.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check_hr(HRESULT hr, const char* what) {
    if (FAILED(hr)) {
        char b[160];
        std::snprintf(b, sizeof b, "%s failed (0x%08lx)", what, (unsigned long)hr);
        throw std::runtime_error(b);
    }
}

uint16_t f2h(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u, a = u & 0x7fffffffu;
    if (a >= 0x477ff000u) return uint16_t(s | 0x7c00u);
    if (a < 0x38800000u) return uint16_t(s | uint32_t(std::nearbyint(std::fabs(f) * 16777216.0f)));
    uint32_t r = a - 0x38000000u;
    const uint32_t lo = r & 0x1fffu;
    r >>= 13;
    if (lo > 0x1000u || (lo == 0x1000u && (r & 1))) ++r;
    return uint16_t(s | r);
}

float h2f(uint16_t x) {
    const uint32_t s = (x & 0x8000u) << 16, e = (x >> 10) & 31, m = x & 1023;
    if (e == 31) {
        const uint32_t u = s | 0x7f800000u | (m << 13);
        float v; std::memcpy(&v, &u, 4); return v;
    }
    const float v = e ? std::ldexp(float(m | 1024), int(e) - 25) : std::ldexp(float(m), -24);
    return s ? -v : v;
}

struct Gpu {
    ID3D12Device* dev = nullptr;
    IDXGIAdapter3* mem = nullptr;
    ID3D12CommandQueue* q = nullptr;
    ID3D12CommandAllocator* ca = nullptr;
    ID3D12GraphicsCommandList* cl = nullptr;
    ID3D12Fence* fence = nullptr;
    uint64_t fv = 0;

    void init(HMODULE dxgi_mod) {
        using PfnCreateFac = HRESULT(WINAPI*)(UINT, REFIID, void**);
        auto fn_fac = reinterpret_cast<PfnCreateFac>(GetProcAddress(dxgi_mod, "CreateDXGIFactory2"));
        if (!fn_fac) throw std::runtime_error("missing CreateDXGIFactory2");
        IDXGIFactory6* f = nullptr;
        check_hr(fn_fac(0, IID_PPV_ARGS(&f)), "CreateDXGIFactory2");
        IDXGIAdapter1* ad = nullptr;
        for (UINT i = 0; f->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad)) == S_OK; ++i) {
            DXGI_ADAPTER_DESC1 d{};
            ad->GetDesc1(&d);
            if (!(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
                std::printf("Adapter via DXGI: vendor=0x%04X device=0x%04X\n", d.VendorId, d.DeviceId);
                break;
            }
            ad->Release(); ad = nullptr;
        }
        f->Release();
        if (!ad) throw std::runtime_error("no hardware adapter");
        check_hr(D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)), "D3D12CreateDevice");
        check_hr(ad->QueryInterface(IID_PPV_ARGS(&mem)), "IDXGIAdapter3");
        ad->Release();
        D3D12_COMMAND_QUEUE_DESC qd{};
        qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        check_hr(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)), "CreateCommandQueue");
        check_hr(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca)), "CreateCommandAllocator");
        check_hr(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca, nullptr, IID_PPV_ARGS(&cl)), "CreateCommandList");
        check_hr(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "CreateFence");
    }

    void submit_and_wait() {
        check_hr(cl->Close(), "cl->Close");
        ID3D12CommandList* l = cl;
        q->ExecuteCommandLists(1, &l);
        check_hr(q->Signal(fence, ++fv), "q->Signal");
        HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        fence->SetEventOnCompletion(fv, ev);
        WaitForSingleObject(ev, 60000);
        CloseHandle(ev);
        check_hr(dev->GetDeviceRemovedReason(), "DeviceRemoved");
        check_hr(ca->Reset(), "ca->Reset");
        check_hr(cl->Reset(ca, nullptr), "cl->Reset");
    }

    ID3D12Resource* tex(uint32_t w, uint32_t h, DXGI_FORMAT fmt, D3D12_RESOURCE_STATES st) {
        D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, w, h, 1, 1, fmt, {1, 0},
                               D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS};
        ID3D12Resource* r = nullptr;
        check_hr(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&r)), "tex");
        return r;
    }

    ID3D12Resource* buf(uint64_t sz, D3D12_HEAP_TYPE t, D3D12_RESOURCE_STATES st) {
        D3D12_HEAP_PROPERTIES hp{}; hp.Type = t;
        D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_BUFFER, 0, sz, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0},
                               D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE};
        ID3D12Resource* r = nullptr;
        check_hr(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&r)), "buf");
        return r;
    }

    void barrier(ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
        D3D12_RESOURCE_BARRIER x{};
        x.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        x.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, a, b};
        cl->ResourceBarrier(1, &x);
    }

    void upload(ID3D12Resource* t, D3D12_RESOURCE_STATES st, const std::vector<uint8_t>& data,
                uint32_t w, uint32_t h, uint32_t bpp, std::vector<ID3D12Resource*>& keep) {
        const uint32_t pitch = (w * bpp + 255) & ~255u;
        ID3D12Resource* up = buf(uint64_t(pitch) * h, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        keep.push_back(up);
        uint8_t* m = nullptr;
        check_hr(up->Map(0, nullptr, reinterpret_cast<void**>(&m)), "map upload");
        for (uint32_t y = 0; y < h; ++y)
            std::memcpy(m + uint64_t(y) * pitch, data.data() + uint64_t(y) * w * bpp, size_t(w) * bpp);
        up->Unmap(0, nullptr);
        D3D12_RESOURCE_DESC rd = t->GetDesc();
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
        dev->GetCopyableFootprints(&rd, 0, 1, 0, &fp, nullptr, nullptr, nullptr);
        fp.Footprint.RowPitch = pitch;
        D3D12_TEXTURE_COPY_LOCATION from{up, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
        from.PlacedFootprint = fp;
        D3D12_TEXTURE_COPY_LOCATION to{t, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
        barrier(t, st, D3D12_RESOURCE_STATE_COPY_DEST);
        cl->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        barrier(t, D3D12_RESOURCE_STATE_COPY_DEST, st);
    }

    ~Gpu() {
        if (cl) cl->Release();
        if (ca) ca->Release();
        if (fence) fence->Release();
        if (q) q->Release();
        if (mem) mem->Release();
        if (dev) dev->Release();
    }
};

// Mock OptiScaler Plugin API v3 host + MSVC-layout NGX parameter block for direct-asi mode
struct MockOptiHost {
    bool tab_registered = false;
    bool provider_registered = false;
    std::string provider_name;
    OptiProviderKind provider_kind{};
    OptiGetProcFn get_proc = nullptr;
    void* get_proc_ud = nullptr;
    std::map<std::string, std::string> strings;
    std::map<std::string, bool> bools;
};
static MockOptiHost g_mock_host;

static OptiDrawTabFn g_draw = nullptr;
static bool g_click_fast = false;   // the next draw toggles the fast profile: every context is remade

static bool host_reg_tab(OptiPlugin*, const char* name, const char*, OptiDrawTabFn draw, void*) {
    g_draw = draw;
    g_mock_host.tab_registered = true;
    std::printf("[mock-host] RegisterTab(\"%s\") -> true\n", name ? name : "");
    return true;
}
static void host_nop_s(const char*) {}
static void host_nop(void) {}
static void host_nop_b(bool) {}
static bool host_ret_false(void) { return false; }
static void host_nop_col(float, float, float, float, const char*) {}
static bool host_btn(const char*) { return false; }
static bool host_chk(const char* label, bool* v) {
    if (!g_click_fast || !std::strstr(label, "##osr_fast")) return false;
    g_click_fast = false;
    *v = !*v;
    return true;
}
static bool host_combo(const char*, int32_t*, const char* const*, int32_t, const bool*) { return false; }
static bool host_get_b(OptiPlugin*, const char* k, bool def) {
    auto it = g_mock_host.bools.find(k ? k : "");
    return it != g_mock_host.bools.end() ? it->second : def;
}
static bool host_get_s(OptiPlugin*, const char* k, char* buf, size_t n, const char* def) {
    auto it = g_mock_host.strings.find(k ? k : "");
    const std::string& v = (it != g_mock_host.strings.end()) ? it->second : std::string(def ? def : "");
    if (buf && n) std::snprintf(buf, n, "%s", v.c_str());
    return it != g_mock_host.strings.end();
}
static void host_set_b(OptiPlugin*, const char* k, bool v) { g_mock_host.bools[k ? k : ""] = v; }
static void host_set_s(OptiPlugin*, const char* k, const char* v) { g_mock_host.strings[k ? k : ""] = v ? v : ""; }
static void host_reset_v(OptiPlugin*, const char* k) { g_mock_host.strings.erase(k ? k : ""); g_mock_host.bools.erase(k ? k : ""); }
static bool host_save(OptiPlugin*) { return true; }
static void host_log(OptiPlugin*, OptiLogLevel lv, const char* msg) { std::printf("[mock-host-log lv=%d] %s\n", int(lv), msg ? msg : ""); }
static bool host_reinit(OptiPlugin*) { return true; }
static bool host_reg_prov(OptiPlugin*, const char* name, OptiProviderKind kind, OptiGetProcFn gp, void* ud) {
    g_mock_host.provider_registered = true;
    g_mock_host.provider_name = name ? name : "";
    g_mock_host.provider_kind = kind;
    g_mock_host.get_proc = gp;
    g_mock_host.get_proc_ud = ud;
    std::printf("[mock-host] RegisterProvider(\"%s\", kind=%d) -> true\n", g_mock_host.provider_name.c_str(), int(kind));
    return true;
}

struct MockParam {
    const NVSDK_NGX_ParameterVtbl* vtbl;
    std::map<std::string, uint64_t> u64s;
    std::map<std::string, float> flts;
    std::map<std::string, void*> ptrs;
};
static void OSR_NGX_MSABI mp_set_vp(NVSDK_NGX_Parameter* p, const char* k, void* v) { reinterpret_cast<MockParam*>(p)->ptrs[k] = v; }
static void OSR_NGX_MSABI mp_set_d12(NVSDK_NGX_Parameter* p, const char* k, ID3D12Resource* v) { reinterpret_cast<MockParam*>(p)->ptrs[k] = v; }
static void OSR_NGX_MSABI mp_set_d11(NVSDK_NGX_Parameter* p, const char* k, ID3D11Resource* v) { reinterpret_cast<MockParam*>(p)->ptrs[k] = v; }
static void OSR_NGX_MSABI mp_set_i(NVSDK_NGX_Parameter* p, const char* k, int v) { reinterpret_cast<MockParam*>(p)->u64s[k] = uint64_t(int64_t(v)); }
static void OSR_NGX_MSABI mp_set_u(NVSDK_NGX_Parameter* p, const char* k, unsigned int v) { reinterpret_cast<MockParam*>(p)->u64s[k] = v; }
static void OSR_NGX_MSABI mp_set_d(NVSDK_NGX_Parameter* p, const char* k, double v) { reinterpret_cast<MockParam*>(p)->flts[k] = float(v); }
static void OSR_NGX_MSABI mp_set_f(NVSDK_NGX_Parameter* p, const char* k, float v) { reinterpret_cast<MockParam*>(p)->flts[k] = v; }
static void OSR_NGX_MSABI mp_set_ull(NVSDK_NGX_Parameter* p, const char* k, unsigned long long v) { reinterpret_cast<MockParam*>(p)->u64s[k] = v; }
static NVSDK_NGX_Result OSR_NGX_MSABI mp_get_vp(const NVSDK_NGX_Parameter* p, const char* k, void** v) {
    auto it = reinterpret_cast<const MockParam*>(p)->ptrs.find(k);
    if (it == reinterpret_cast<const MockParam*>(p)->ptrs.end()) return NVSDK_NGX_Result_Fail;
    *v = it->second; return NVSDK_NGX_Result_Success;
}
static NVSDK_NGX_Result OSR_NGX_MSABI mp_get_d12(const NVSDK_NGX_Parameter* p, const char* k, ID3D12Resource** v) {
    void* vp = nullptr;
    if (mp_get_vp(p, k, &vp) != NVSDK_NGX_Result_Success) return NVSDK_NGX_Result_Fail;
    *v = static_cast<ID3D12Resource*>(vp); return NVSDK_NGX_Result_Success;
}
static NVSDK_NGX_Result OSR_NGX_MSABI mp_get_d11(const NVSDK_NGX_Parameter* p, const char* k, ID3D11Resource** v) {
    void* vp = nullptr;
    if (mp_get_vp(p, k, &vp) != NVSDK_NGX_Result_Success) return NVSDK_NGX_Result_Fail;
    *v = static_cast<ID3D11Resource*>(vp); return NVSDK_NGX_Result_Success;
}
static NVSDK_NGX_Result OSR_NGX_MSABI mp_get_i(const NVSDK_NGX_Parameter* p, const char* k, int* v) {
    auto it = reinterpret_cast<const MockParam*>(p)->u64s.find(k);
    if (it == reinterpret_cast<const MockParam*>(p)->u64s.end()) return NVSDK_NGX_Result_Fail;
    *v = int(it->second); return NVSDK_NGX_Result_Success;
}
static NVSDK_NGX_Result OSR_NGX_MSABI mp_get_u(const NVSDK_NGX_Parameter* p, const char* k, unsigned int* v) {
    auto it = reinterpret_cast<const MockParam*>(p)->u64s.find(k);
    if (it == reinterpret_cast<const MockParam*>(p)->u64s.end()) return NVSDK_NGX_Result_Fail;
    *v = static_cast<unsigned int>(it->second); return NVSDK_NGX_Result_Success;
}
static NVSDK_NGX_Result OSR_NGX_MSABI mp_get_d(const NVSDK_NGX_Parameter* p, const char* k, double* v) {
    auto it = reinterpret_cast<const MockParam*>(p)->flts.find(k);
    if (it == reinterpret_cast<const MockParam*>(p)->flts.end()) return NVSDK_NGX_Result_Fail;
    *v = it->second; return NVSDK_NGX_Result_Success;
}
static NVSDK_NGX_Result OSR_NGX_MSABI mp_get_f(const NVSDK_NGX_Parameter* p, const char* k, float* v) {
    auto it = reinterpret_cast<const MockParam*>(p)->flts.find(k);
    if (it == reinterpret_cast<const MockParam*>(p)->flts.end()) return NVSDK_NGX_Result_Fail;
    *v = it->second; return NVSDK_NGX_Result_Success;
}
static NVSDK_NGX_Result OSR_NGX_MSABI mp_get_ull(const NVSDK_NGX_Parameter* p, const char* k, unsigned long long* v) {
    auto it = reinterpret_cast<const MockParam*>(p)->u64s.find(k);
    if (it == reinterpret_cast<const MockParam*>(p)->u64s.end()) return NVSDK_NGX_Result_Fail;
    *v = it->second; return NVSDK_NGX_Result_Success;
}
static void OSR_NGX_MSABI mp_reset(NVSDK_NGX_Parameter*) {}

// The device out of memory while g_no_memory is on: every default-heap resource refused
bool g_no_memory = false;
using PfnCommitted = HRESULT(STDMETHODCALLTYPE*)(ID3D12Device*, const D3D12_HEAP_PROPERTIES*, D3D12_HEAP_FLAGS, const D3D12_RESOURCE_DESC*,
                                                 D3D12_RESOURCE_STATES, const D3D12_CLEAR_VALUE*, REFIID, void**);
PfnCommitted g_committed = nullptr;
HRESULT STDMETHODCALLTYPE committed(ID3D12Device* d, const D3D12_HEAP_PROPERTIES* hp, D3D12_HEAP_FLAGS f, const D3D12_RESOURCE_DESC* rd,
                                    D3D12_RESOURCE_STATES s, const D3D12_CLEAR_VALUE* c, REFIID id, void** out) {
    return g_no_memory && hp && hp->Type == D3D12_HEAP_TYPE_DEFAULT ? E_OUTOFMEMORY : g_committed(d, hp, f, rd, s, c, id, out);
}
void patch_committed(ID3D12Device* d) {
    void** slot = *reinterpret_cast<void***>(d) + 27;
    DWORD old = 0;
    g_committed = reinterpret_cast<PfnCommitted>(*slot);
    VirtualProtect(slot, sizeof *slot, PAGE_EXECUTE_READWRITE, &old);
    *slot = reinterpret_cast<void*>(&committed);
    VirtualProtect(slot, sizeof *slot, old, &old);
}

struct FrameSummary {
    size_t nonzero = 0;
    size_t nonfinite = 0;
    double sum_luma = 0.0;
    double right_blue = 0.0;   // mean blue of the right 1/16 of the image: 0.68 with the whole input shown, less when it is cut
};

FrameSummary evaluate_and_verify(Gpu& g, uint32_t rw, uint32_t rh, uint32_t ow, uint32_t oh, int frames,
                                 NVSDK_NGX_Parameter* p, NVSDK_NGX_Handle* handle,
                                 NVSDK_NGX_Result (OSR_NGX_MSABI* fn_eval)(ID3D12GraphicsCommandList*, const NVSDK_NGX_Handle*, const NVSDK_NGX_Parameter*, void*)) {
    const auto SRV = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    const auto UAV = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    ID3D12Resource* color = g.tex(rw, rh, DXGI_FORMAT_R16G16B16A16_FLOAT, SRV);
    ID3D12Resource* depth = g.tex(rw, rh, DXGI_FORMAT_R32_FLOAT, SRV);
    ID3D12Resource* mv = g.tex(rw, rh, DXGI_FORMAT_R16G16_FLOAT, SRV);
    ID3D12Resource* expo = g.tex(1, 1, DXGI_FORMAT_R32_FLOAT, SRV);
    ID3D12Resource* out = g.tex(ow, oh, DXGI_FORMAT_R16G16B16A16_FLOAT, UAV);
    const uint32_t opitch = (ow * 8 + 255) & ~255u;
    ID3D12Resource* rb = g.buf(uint64_t(opitch) * oh, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);

    std::vector<uint8_t> col_bytes(size_t(rw) * rh * 8);
    std::vector<uint8_t> dep_bytes(size_t(rw) * rh * 4);
    std::vector<uint8_t> mv_bytes(size_t(rw) * rh * 4, 0);
    std::vector<uint8_t> exp_bytes(4);
    float one = 1.0f;
    std::memcpy(exp_bytes.data(), &one, 4);

    FrameSummary last{};
    std::vector<ID3D12Resource*> keep;
    for (int fi = 0; fi < frames; ++fi) {
        for (uint32_t y = 0; y < rh; ++y) {
            for (uint32_t x = 0; x < rw; ++x) {
                const bool chk = (((x + fi * 3) / 16) ^ ((y + fi * 2) / 16)) & 1;
                const uint16_t h4[4] = {
                    f2h(chk ? 1.2f : 0.15f),
                    f2h(chk ? 0.8f : 0.25f),
                    f2h(0.1f + 0.6f * float(x) / float(rw)),
                    f2h(1.0f),
                };
                std::memcpy(col_bytes.data() + (size_t(y) * rw + x) * 8, h4, 8);
                const float d = 0.05f + 0.01f * float(y) / float(rh);
                std::memcpy(dep_bytes.data() + (size_t(y) * rw + x) * 4, &d, 4);
            }
        }
        g.upload(color, SRV, col_bytes, rw, rh, 8, keep);
        g.upload(depth, SRV, dep_bytes, rw, rh, 4, keep);
        g.upload(mv, SRV, mv_bytes, rw, rh, 4, keep);
        g.upload(expo, SRV, exp_bytes, 1, 1, 4, keep);

        p->Set("Color", color);
        p->Set("Depth", depth);
        p->Set("MotionVectors", mv);
        p->Set("ExposureTexture", expo);
        p->Set("Output", out);
        p->Set("Jitter.Offset.X", (fi & 1) ? 0.25f : -0.25f);
        p->Set("Jitter.Offset.Y", (fi & 2) ? 0.125f : -0.125f);
        p->Set("MV.Scale.X", 1.0f);
        p->Set("MV.Scale.Y", 1.0f);
        p->Set("Reset", fi == 0 ? 1 : 0);
        p->Set("DLSS.Render.Subrect.Dimensions.Width", rw);
        p->Set("DLSS.Render.Subrect.Dimensions.Height", rh);
        p->Set("DLSS.Pre.Exposure", 1.0f);
        p->Set("DLSS.Exposure.Scale", 1.0f);
        p->Set("Sharpness", 0.0f);

        const NVSDK_NGX_Result er = fn_eval(g.cl, handle, p, nullptr);
        std::printf("EvaluateFeature frame %d -> 0x%08X\n", fi, unsigned(er));
        if (NVSDK_NGX_FAILED(er)) throw std::runtime_error("EvaluateFeature failed");

        g.barrier(out, UAV, D3D12_RESOURCE_STATE_COPY_SOURCE);
        D3D12_RESOURCE_DESC rd = out->GetDesc();
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
        g.dev->GetCopyableFootprints(&rd, 0, 1, 0, &fp, nullptr, nullptr, nullptr);
        D3D12_TEXTURE_COPY_LOCATION to{rb, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
        to.PlacedFootprint = fp;
        D3D12_TEXTURE_COPY_LOCATION from{out, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
        g.cl->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        g.barrier(out, D3D12_RESOURCE_STATE_COPY_SOURCE, UAV);
        g.submit_and_wait();
        for (auto* u : keep) u->Release();
        keep.clear();

        uint8_t* m = nullptr;
        check_hr(rb->Map(0, nullptr, reinterpret_cast<void**>(&m)), "map rb");
        last = {};
        for (uint32_t y = 0; y < oh; ++y) {
            const auto* row = reinterpret_cast<const uint16_t*>(m + uint64_t(y) * opitch);
            for (uint32_t x = 0; x < ow; ++x) {
                for (int c = 0; c < 3; ++c) {
                    const uint16_t hv = row[x * 4 + c];
                    if ((hv & 0x7c00u) == 0x7c00u) ++last.nonfinite;
                    else {
                        const float fv = h2f(hv);
                        if (fv > 0.001f) ++last.nonzero;
                        last.sum_luma += double(fv);
                        if (c == 2 && x >= ow - ow / 16) last.right_blue += double(fv) / (double(ow / 16) * oh);
                    }
                }
            }
        }
        rb->Unmap(0, nullptr);
    }

    rb->Release();
    out->Release();
    expo->Release();
    mv->Release();
    depth->Release();
    color->Release();
    return last;
}

// The debug layer's word on resource states, printed and counted
int state_messages(ID3D12Device* dev) {
    ID3D12InfoQueue* iq = nullptr;
    if (FAILED(dev->QueryInterface(IID_PPV_ARGS(&iq)))) return 0;
    int bad = 0;
    for (UINT64 i = 0; i < iq->GetNumStoredMessages(); ++i) {
        SIZE_T n = 0;
        iq->GetMessage(i, nullptr, &n);
        if (n == 0) continue;
        std::vector<char> m(n);
        auto* d = reinterpret_cast<D3D12_MESSAGE*>(m.data());
        iq->GetMessage(i, d, &n);
        if (d->Severity > D3D12_MESSAGE_SEVERITY_ERROR || !std::strstr(d->pDescription, "RESOURCE_STATE")) continue;
        ++bad;
        std::printf("  [%d] %.300s\n", int(d->ID), d->pDescription);
    }
    iq->ClearStoredMessages();
    iq->Release();
    return bad;
}

using PfnCreateFeature = NVSDK_NGX_Result(OSR_NGX_MSABI*)(ID3D12GraphicsCommandList*, NVSDK_NGX_Feature, NVSDK_NGX_Parameter*, NVSDK_NGX_Handle**);
using PfnEvaluateFeature = NVSDK_NGX_Result(OSR_NGX_MSABI*)(ID3D12GraphicsCommandList*, const NVSDK_NGX_Handle*, const NVSDK_NGX_Parameter*, void*);

void view_cases(Gpu& g, NVSDK_NGX_Parameter* p, PfnCreateFeature create, PfnEvaluateFeature eval, const char* kind) {
    const bool written = std::strcmp(kind, "written") == 0;
    const auto rt = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ua = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    const auto any = std::strcmp(kind, "readable-any") == 0 ? rt | ua : D3D12_RESOURCE_FLAG_NONE;
    const uint32_t rw = 640, rh = 720, ow = 960, oh = 1080;
    const auto SRV = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, UAV = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    const auto tex = [&](uint32_t w, uint32_t h, DXGI_FORMAT f, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES st) {
        D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, w, h, 1, 1, f, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, fl};
        ID3D12Resource* r = nullptr;
        check_hr(g.dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&r)), "tex");
        return r;
    };
    p->Set("Width", rw), p->Set("Height", rh), p->Set("OutWidth", ow), p->Set("OutHeight", oh);
    NVSDK_NGX_Handle* view[2] = {};
    ID3D12Resource *color[2], *mv[2], *depth[2], *out[2], *expo = tex(1, 1, DXGI_FORMAT_R32G32B32A32_FLOAT, D3D12_RESOURCE_FLAG_NONE, SRV);
    for (int i = 0; i < 2; ++i) {
        color[i] = written ? tex(rw, rh, DXGI_FORMAT_R16G16B16A16_FLOAT, rt, D3D12_RESOURCE_STATE_RENDER_TARGET)
                           : tex(rw, rh, DXGI_FORMAT_R16G16B16A16_FLOAT, ua | any, SRV);
        mv[i] = written ? tex(rw, rh, DXGI_FORMAT_R16G16_FLOAT, ua, UAV)
                        : tex(rw, rh, DXGI_FORMAT_R16G16_FLOAT, rt | any, SRV);
        depth[i] = tex(rw, rh, DXGI_FORMAT_R32_FLOAT, ua, SRV);
        out[i] = tex(ow, oh, DXGI_FORMAT_R16G16B16A16_FLOAT, ua, UAV);
    }
    int bad = 0;
    for (int f = 0; f < 4; ++f)
        for (int i = 0; i < 2; ++i) {
            if (f < i) continue;   // the second feature is made a frame after the first
            if (!view[i] && NVSDK_NGX_FAILED(create(g.cl, NVSDK_NGX_Feature_SuperSampling, p, &view[i]))) throw std::runtime_error("CreateFeature failed");
            p->Set("Color", color[i]), p->Set("Depth", depth[i]), p->Set("MotionVectors", mv[i]), p->Set("ExposureTexture", expo), p->Set("Output", out[i]);
            p->Set("DLSS.Render.Subrect.Dimensions.Width", rw), p->Set("DLSS.Render.Subrect.Dimensions.Height", rh);
            p->Set("Reset", 0);
            for (ID3D12Resource* r : {color[i], mv[i]}) {   // the state is known to the debug layer from here on
                const auto st = !written ? SRV : r == mv[i] ? UAV : D3D12_RESOURCE_STATE_RENDER_TARGET;
                g.barrier(r, st, D3D12_RESOURCE_STATE_COPY_DEST);
                g.barrier(r, D3D12_RESOURCE_STATE_COPY_DEST, st);
            }
            const NVSDK_NGX_Result er = eval(g.cl, view[i], p, nullptr);
            const HRESULT ch = g.cl->Close();
            const int said = state_messages(g.dev);
            std::printf("frame %d view %d: Evaluate 0x%08X, Close 0x%08X, %d state messages\n", f, i, unsigned(er), unsigned(ch), said);
            if (NVSDK_NGX_FAILED(er) || FAILED(ch) || said) throw std::runtime_error("the game's list cannot run");
            ID3D12CommandList* l = g.cl;
            g.q->ExecuteCommandLists(1, &l);
            check_hr(g.q->Signal(g.fence, ++g.fv), "q->Signal");
            for (int t = 0; g.fence->GetCompletedValue() < g.fv; ++t)
                if (t == 10000) throw std::runtime_error("the list did not finish");
                else Sleep(1);
            check_hr(g.dev->GetDeviceRemovedReason(), "DeviceRemoved");
            bad += state_messages(g.dev);
            check_hr(g.ca->Reset(), "ca->Reset");
            check_hr(g.cl->Reset(g.ca, nullptr), "cl->Reset");
        }
    if (bad) throw std::runtime_error("states wrong at ExecuteCommandLists");
    std::printf("[PASS] views\n");
}

// A layer's command list: every method goes on to the real one. With `closed` it takes no private data.
struct WrappedList {
    void** vtbl;
    ID3D12GraphicsCommandList* real;
    WrappedList(ID3D12GraphicsCommandList* l, bool closed) : real(l) {
        constexpr int kSlots = 86;
        auto* code = static_cast<uint8_t*>(VirtualAlloc(nullptr, 4096 + kSlots * 16, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
        vtbl = reinterpret_cast<void**>(code);
        for (int i = 0; i < kSlots; ++i) {
            uint8_t* c = code + 4096 + i * 16;
            vtbl[i] = c;
            const uint32_t off = i * 8;
            const uint8_t go[] = {0x48, 0x8b, 0x49, 0x08, 0x48, 0x8b, 0x01, 0xff, 0xa0};   // rcx = real; jmp [vtable + off]
            const uint8_t no[] = {0xb8, 0x05, 0x40, 0x00, 0x80, 0xc3};                     // return E_FAIL
            if (closed && i >= 3 && i <= 5) std::memcpy(c, no, sizeof no);
            else std::memcpy(c, go, sizeof go), std::memcpy(c + sizeof go, &off, 4);
        }
    }
    ID3D12GraphicsCommandList* get() { return reinterpret_cast<ID3D12GraphicsCommandList*>(this); }
};

void retire_cases(Gpu& g, NVSDK_NGX_Parameter* p,
                  NVSDK_NGX_Result (OSR_NGX_MSABI* create)(ID3D12GraphicsCommandList*, NVSDK_NGX_Feature, NVSDK_NGX_Parameter*, NVSDK_NGX_Handle**),
                  NVSDK_NGX_Result (OSR_NGX_MSABI* eval)(ID3D12GraphicsCommandList*, const NVSDK_NGX_Handle*, const NVSDK_NGX_Parameter*, void*),
                  NVSDK_NGX_Result (OSR_NGX_MSABI* release)(NVSDK_NGX_Handle*)) {
    const auto SRV = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    const uint32_t rw = 640, rh = 360, ow = 1280, oh = 720;
    p->Set("Color", g.tex(rw, rh, DXGI_FORMAT_R16G16B16A16_FLOAT, SRV));
    p->Set("Depth", g.tex(rw, rh, DXGI_FORMAT_R32_FLOAT, SRV));
    p->Set("MotionVectors", g.tex(rw, rh, DXGI_FORMAT_R16G16_FLOAT, SRV));
    p->Set("ExposureTexture", g.tex(1, 1, DXGI_FORMAT_R32_FLOAT, SRV));
    p->Set("Output", g.tex(ow, oh, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));

    const auto mb = [&] {
        DXGI_QUERY_VIDEO_MEMORY_INFO i{};
        check_hr(g.mem->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &i), "QueryVideoMemoryInfo");
        return double(i.CurrentUsage) / 1048576.0;
    };
    const auto idle = [&] { for (int i = 0; i < 4; ++i) g.submit_and_wait(); };   // the frames that go on
    const auto feature = [&] {
        NVSDK_NGX_Handle* h = nullptr;
        if (NVSDK_NGX_FAILED(create(g.cl, NVSDK_NGX_Feature_SuperSampling, p, &h))) throw std::runtime_error("CreateFeature failed");
        return h;
    };
    const auto record = [&](ID3D12GraphicsCommandList* l, NVSDK_NGX_Handle* h) {
        if (NVSDK_NGX_FAILED(eval(l, h, p, nullptr))) throw std::runtime_error("EvaluateFeature failed");
    };
    const auto live = [&] {   // a context that has run
        NVSDK_NGX_Handle* h = feature();
        record(g.cl, h);
        g.submit_and_wait();
        return h;
    };
    struct List {
        ID3D12CommandAllocator* ca = nullptr;
        ID3D12GraphicsCommandList* cl = nullptr;
        void gone() { cl->Release(), ca->Release(); }
    };
    const auto list = [&] {
        List l;
        check_hr(g.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&l.ca)), "allocator");
        check_hr(g.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, l.ca, nullptr, IID_PPV_ARGS(&l.cl)), "list");
        return l;
    };
    const auto run = [&](ID3D12GraphicsCommandList* l) {
        ID3D12CommandList* x = l;
        g.q->ExecuteCommandLists(1, &x);
    };

    for (auto t : {D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COMPUTE}) {
        D3D12_COMMAND_QUEUE_DESC qd{t};
        ID3D12CommandQueue* q = nullptr;
        check_hr(g.dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)), "queue");
        std::printf("queue type %d: ExecuteCommandLists at %p\n", int(t), (*reinterpret_cast<void***>(q))[10]);
        q->Release();
    }
    release(live());   // what stays for good (weights, pipelines) is there from now on
    idle();
    const double base = mb();
    NVSDK_NGX_Handle* h = live();
    const double one = mb() - base;
    release(h);
    idle();
    std::printf("one context: %.1f MB; released after running: %+.1f MB left\n", one, mb() - base);
    int bad = 0;
    // contexts still in video memory beyond `others`
    const auto expect = [&](const char* what, int want, int others = 0) {
        const double left = mb() - base;
        const int n = int(std::lround(left / one)) - others;
        std::printf("%-78s %7.1f MB left, %d held, expected %d  %s\n", what, left, n, want, n == want ? "ok" : "WRONG");
        bad += n != want;
    };

    h = live();
    List l = list();
    record(l.cl, h);
    l.cl->Close();
    check_hr(l.cl->Reset(l.ca, nullptr), "Reset");
    release(h);
    idle();
    expect("A1 list reset unexecuted and kept, context released", 1);
    l.cl->Close();
    run(l.cl);
    idle();
    expect("A2 the same list used again and executed", 0);
    l.gone();

    h = live();
    l = list();
    record(l.cl, h);
    l.cl->Close();
    check_hr(l.cl->Reset(l.ca, nullptr), "Reset");
    l.cl->Close();
    l.gone();
    release(h);
    idle();
    expect("B  list reset unexecuted and destroyed, context released", 0);
    int held = int(std::lround((mb() - base) / one));

    h = live();
    l = list();
    WrappedList w(l.cl, false);
    record(w.get(), h);
    l.cl->Close();
    run(l.cl);
    idle();
    release(h);
    idle();
    expect("C  list wrapped by another layer, executed, context released", 0, held);
    held = int(std::lround((mb() - base) / one));

    h = live();
    List d = list();
    WrappedList wc(d.cl, true);
    record(wc.get(), h);
    d.cl->Close();
    run(d.cl);
    idle();
    release(h);
    idle();
    expect("D  the same, the layer takes no private data: nothing proves it ran", 1, held);
    d.gone();
    idle();
    expect("D2 and that list destroyed", 1, held);
    held = int(std::lround((mb() - base) / one));

    h = live();
    ID3D12Fence* gate = nullptr;
    check_hr(g.dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate)), "gate");
    List e = list(), empty = list();
    record(e.cl, h);
    e.cl->Close(), empty.cl->Close();
    check_hr(g.q->Wait(gate, 1), "Wait");
    run(e.cl);
    e.cl->Release();   // the allocator stays until the GPU is done
    release(h);
    D3D12_COMMAND_QUEUE_DESC qd{};
    ID3D12CommandQueue* other = nullptr;
    check_hr(g.dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&other)), "queue");
    ID3D12CommandList* el = empty.cl;
    for (int i = 0; i < 4; ++i) other->ExecuteCommandLists(1, &el), Sleep(20);
    expect("E1 list queued behind a fence and destroyed, context released", 1, held);
    check_hr(gate->Signal(1), "Signal");
    idle();
    expect("E2 the GPU got through it", 0, held);
    e.ca->Release();
    empty.gone();
    other->Release();
    gate->Release();

    h = live();
    l = list();
    record(l.cl, h);
    l.cl->Close();
    l.gone();
    g_click_fast = true;
    g_draw(nullptr);
    record(g.cl, h);
    g.submit_and_wait();
    idle();
    expect("F  list destroyed unexecuted, settings changed (the new context counts)", 1, held);
    release(h);
    idle();
    if (bad) throw std::runtime_error(std::to_string(bad) + " cases wrong");
    std::printf("[PASS] retire\n");
}

int run_direct_asi(const char* asi_path, const char* preset_str, int frames, bool retire = false, bool drs = false, bool memory = false, const char* views = nullptr) {
    std::printf("=== Mode: direct-asi (%s, preset=%s, frames=%d) ===\n", asi_path, preset_str, frames);
    g_mock_host = {};
    g_mock_host.strings["Preset"] = preset_str;
    g_mock_host.bools["Enabled"] = true;
    g_mock_host.bools["Fast"] = true;
    g_mock_host.bools["HistoryFilter"] = false;

    HMODULE mod = LoadLibraryA(asi_path);
    if (!mod) throw std::runtime_error(std::string("LoadLibrary failed: ") + asi_path);

    auto fn_init_asi = reinterpret_cast<void(*)()>(GetProcAddress(mod, "InitializeASI"));
    auto fn_opti_init = reinterpret_cast<PFN_OptiPluginInit>(GetProcAddress(mod, "OptiPluginInit"));
    if (!fn_init_asi || !fn_opti_init) throw std::runtime_error("missing InitializeASI or OptiPluginInit export");

    fn_init_asi();

    OptiPluginApi api{};
    api.size = sizeof(api);
    api.version = OPTI_PLUGIN_API_VERSION;
    api.RegisterTab = host_reg_tab;
    api.Section = host_nop_s;
    api.Separator = host_nop;
    api.SameLine = host_nop;
    api.Spacing = host_nop;
    api.Disabled = host_nop_b;
    api.ItemTooltip = host_nop_s;
    api.ItemDeactivatedAfterEdit = host_ret_false;
    api.Text = host_nop_s;
    api.TextDisabled = host_nop_s;
    api.TextColored = host_nop_col;
    api.Button = host_btn;
    api.Checkbox = host_chk;
    api.Combo = host_combo;
    api.GetBool = host_get_b;
    api.GetString = host_get_s;
    api.SetBool = host_set_b;
    api.SetString = host_set_s;
    api.ResetValue = host_reset_v;
    api.SaveSettings = host_save;
    api.Log = host_log;
    api.ReInitUpscalers = host_reinit;
    api.RegisterProvider = host_reg_prov;

    int dummy_plugin = 1;
    const bool ok = fn_opti_init(&api, reinterpret_cast<OptiPlugin*>(&dummy_plugin));
    std::printf("OptiPluginInit -> %s\n", ok ? "true" : "false");
    if (!ok || !g_mock_host.provider_registered || g_mock_host.provider_kind != OptiProvider_Dlss ||
        g_mock_host.provider_name != "OpenSR" || !g_mock_host.get_proc)
        throw std::runtime_error("RegisterProvider(\"OpenSR\", OptiProvider_Dlss) did not succeed");

    auto gp = [&](const char* name) -> void* {
        void* p = g_mock_host.get_proc(g_mock_host.get_proc_ud, name);
        std::printf("GetProc(\"%s\") -> %p\n", name, p);
        if (!p) throw std::runtime_error(std::string("missing provider proc: ") + name);
        return p;
    };

    using PfnInitExt = NVSDK_NGX_Result(OSR_NGX_MSABI*)(unsigned long long, const wchar_t*, ID3D12Device*, NVSDK_NGX_Version, const NVSDK_NGX_FeatureCommonInfo*);
    using PfnCreate = NVSDK_NGX_Result(OSR_NGX_MSABI*)(ID3D12GraphicsCommandList*, NVSDK_NGX_Feature, NVSDK_NGX_Parameter*, NVSDK_NGX_Handle**);
    using PfnEval = NVSDK_NGX_Result(OSR_NGX_MSABI*)(ID3D12GraphicsCommandList*, const NVSDK_NGX_Handle*, const NVSDK_NGX_Parameter*, void*);
    using PfnRel = NVSDK_NGX_Result(OSR_NGX_MSABI*)(NVSDK_NGX_Handle*);
    using PfnShut1 = NVSDK_NGX_Result(OSR_NGX_MSABI*)(ID3D12Device*, unsigned int*);

    auto p_init = reinterpret_cast<PfnInitExt>(gp("NVSDK_NGX_D3D12_Init_Ext"));
    auto p_create = reinterpret_cast<PfnCreate>(gp("NVSDK_NGX_D3D12_CreateFeature"));
    auto p_eval = reinterpret_cast<PfnEval>(gp("NVSDK_NGX_D3D12_EvaluateFeature"));
    auto p_rel = reinterpret_cast<PfnRel>(gp("NVSDK_NGX_D3D12_ReleaseFeature"));
    auto p_shut1 = reinterpret_cast<PfnShut1>(gp("NVSDK_NGX_D3D12_Shutdown1"));

    HMODULE sys_dxgi = LoadLibraryW(L"dxgi.dll");
    ID3D12Debug* dbg = nullptr;
    if (views && SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg)))) {
        dbg->EnableDebugLayer();
        dbg->Release();
    }
    Gpu g;
    g.init(sys_dxgi);

    wchar_t cwd[MAX_PATH] = {};
    GetCurrentDirectoryW(MAX_PATH, cwd);
    const NVSDK_NGX_Result ir = p_init(0x5e5e, cwd, g.dev, NVSDK_NGX_Version_API, nullptr);
    std::printf("Init_Ext -> 0x%08X\n", unsigned(ir));
    if (NVSDK_NGX_FAILED(ir)) throw std::runtime_error("Init_Ext failed");

    static const NVSDK_NGX_ParameterVtbl kVtbl = {
        mp_set_vp, mp_set_d12, mp_set_d11, mp_set_i, mp_set_u, mp_set_d, mp_set_f, mp_set_ull,
        mp_get_vp, mp_get_d12, mp_get_d11, mp_get_i, mp_get_u, mp_get_d, mp_get_f, mp_get_ull,
        mp_reset
    };
    MockParam mp{};
    mp.vtbl = &kVtbl;
    auto* p = reinterpret_cast<NVSDK_NGX_Parameter*>(&mp);

    const uint32_t rw = 640, rh = 360, ow = 1280, oh = 720;
    p->Set("Width", rw);
    p->Set("Height", rh);
    p->Set("OutWidth", ow);
    p->Set("OutHeight", oh);
    p->Set("PerfQualityValue", int(NVSDK_NGX_PerfQuality_Value_MaxQuality));
    p->Set("DLSS.Feature.Create.Flags", int(NVSDK_NGX_DLSS_Feature_Flags_IsHDR | NVSDK_NGX_DLSS_Feature_Flags_MVLowRes | NVSDK_NGX_DLSS_Feature_Flags_DepthInverted));

    if (retire) {
        retire_cases(g, p, p_create, p_eval, p_rel);
        unsigned int left = 999;
        p_shut1(g.dev, &left);
        return 0;
    }

    if (views) {
        view_cases(g, p, p_create, p_eval, views);
        return 0;
    }

    NVSDK_NGX_Handle* handle = nullptr;
    if (memory) {   // no memory for the first feature: the next one works
        patch_committed(g.dev);
        g_no_memory = true;
        const NVSDK_NGX_Result none = p_create(g.cl, NVSDK_NGX_Feature_SuperSampling, p, &handle);
        g_no_memory = false;
        std::printf("CreateFeature without memory -> 0x%08X\n", unsigned(none));
        if (!NVSDK_NGX_FAILED(none)) throw std::runtime_error("CreateFeature went on without memory");
        handle = nullptr;
    }
    const NVSDK_NGX_Result cr = p_create(g.cl, NVSDK_NGX_Feature_SuperSampling, p, &handle);
    std::printf("CreateFeature -> 0x%08X (handle=0x%08X)\n", unsigned(cr), handle ? handle->Id : 0u);
    if (NVSDK_NGX_FAILED(cr) || !handle) throw std::runtime_error("CreateFeature failed");

    const FrameSummary fs = evaluate_and_verify(g, rw, rh, ow, oh, frames, p, handle, p_eval);
    std::printf("Readback last frame: nonzero=%zu nonfinite=%zu avg=%.4f\n",
                fs.nonzero, fs.nonfinite, fs.sum_luma / double(size_t(ow) * oh * 3));
    if (fs.nonzero == 0 || fs.nonfinite != 0) throw std::runtime_error("bad output pixels");
    if (drs) {   // dynamic resolution goes past the size the feature was made with
        const FrameSummary up = evaluate_and_verify(g, 960, 540, ow, oh, frames, p, handle, p_eval);
        std::printf("blue at the right edge: %.4f at 640x360, %.4f at 960x540\n", fs.right_blue, up.right_blue);
        if (std::fabs(up.right_blue - fs.right_blue) > 0.02) throw std::runtime_error("the larger frame was cut");
    }

    const NVSDK_NGX_Result rr = p_rel(handle);
    std::printf("ReleaseFeature -> 0x%08X\n", unsigned(rr));
    if (NVSDK_NGX_FAILED(rr)) throw std::runtime_error("ReleaseFeature failed");

    unsigned int remaining = 999;
    const NVSDK_NGX_Result sr = p_shut1(g.dev, &remaining);
    std::printf("Shutdown1 -> 0x%08X (remaining=%u)\n", unsigned(sr), remaining);
    if (NVSDK_NGX_FAILED(sr) || remaining != 0) throw std::runtime_error("Shutdown1 failed");

    if (!FreeLibrary(mod)) throw std::runtime_error("FreeLibrary failed");
    std::printf("[PASS] direct-asi full call chain + GPU fence retirement + FreeLibrary clean unload\n");
    return 0;
}

int run_optiscaler_host(int frames) {
    std::printf("=== Mode: optiscaler (real OptiScaler.dll as dxgi.dll, frames=%d) ===\n", frames);
    // Load local dxgi.dll (which is official OptiScaler 5685a918 renamed to dxgi.dll in CWD)
    wchar_t cwd[MAX_PATH] = {};
    GetCurrentDirectoryW(MAX_PATH, cwd);
    const std::wstring dxgi_path = std::wstring(cwd) + L"\\dxgi.dll";
    HMODULE host = LoadLibraryW(dxgi_path.c_str());
    if (!host) throw std::runtime_error("failed to load local dxgi.dll (OptiScaler)");

    using PfnInitProj = NVSDK_NGX_Result(OSR_NGX_MSABI*)(const char*, NVSDK_NGX_EngineType, const char*, const wchar_t*, ID3D12Device*, const NVSDK_NGX_FeatureCommonInfo*, NVSDK_NGX_Version);
    using PfnInit = NVSDK_NGX_Result(OSR_NGX_MSABI*)(unsigned long long, const wchar_t*, ID3D12Device*, const NVSDK_NGX_FeatureCommonInfo*, NVSDK_NGX_Version);
    using PfnAlloc = NVSDK_NGX_Result(OSR_NGX_MSABI*)(NVSDK_NGX_Parameter**);
    using PfnCreate = NVSDK_NGX_Result(OSR_NGX_MSABI*)(ID3D12GraphicsCommandList*, NVSDK_NGX_Feature, NVSDK_NGX_Parameter*, NVSDK_NGX_Handle**);
    using PfnEval = NVSDK_NGX_Result(OSR_NGX_MSABI*)(ID3D12GraphicsCommandList*, const NVSDK_NGX_Handle*, const NVSDK_NGX_Parameter*, void*);
    using PfnRel = NVSDK_NGX_Result(OSR_NGX_MSABI*)(NVSDK_NGX_Handle*);
    using PfnShut1 = NVSDK_NGX_Result(OSR_NGX_MSABI*)(ID3D12Device*);

    auto p_init = reinterpret_cast<PfnInit>(GetProcAddress(host, "NVSDK_NGX_D3D12_Init"));
    auto p_alloc = reinterpret_cast<PfnAlloc>(GetProcAddress(host, "NVSDK_NGX_D3D12_AllocateParameters"));
    auto p_create = reinterpret_cast<PfnCreate>(GetProcAddress(host, "NVSDK_NGX_D3D12_CreateFeature"));
    auto p_eval = reinterpret_cast<PfnEval>(GetProcAddress(host, "NVSDK_NGX_D3D12_EvaluateFeature"));
    auto p_rel = reinterpret_cast<PfnRel>(GetProcAddress(host, "NVSDK_NGX_D3D12_ReleaseFeature"));
    auto p_shut1 = reinterpret_cast<PfnShut1>(GetProcAddress(host, "NVSDK_NGX_D3D12_Shutdown1"));
    (void)sizeof(PfnInitProj);
    if (!p_init || !p_alloc || !p_create || !p_eval || !p_rel)
        throw std::runtime_error("local dxgi.dll does not export NVSDK_NGX_D3D12_*");

    Gpu g;
    g.init(host);

    const NVSDK_NGX_Result ir = p_init(0x5e5e, cwd, g.dev, nullptr, NVSDK_NGX_Version_API);
    std::printf("OptiScaler NVSDK_NGX_D3D12_Init -> 0x%08X\n", unsigned(ir));
    if (NVSDK_NGX_FAILED(ir)) throw std::runtime_error("OptiScaler NGX Init failed");

    NVSDK_NGX_Parameter* p = nullptr;
    if (NVSDK_NGX_FAILED(p_alloc(&p)) || !p) throw std::runtime_error("AllocateParameters failed");

    const uint32_t rw = 640, rh = 360, ow = 1280, oh = 720;
    p->Set("Width", rw);
    p->Set("Height", rh);
    p->Set("OutWidth", ow);
    p->Set("OutHeight", oh);
    p->Set("PerfQualityValue", int(NVSDK_NGX_PerfQuality_Value_MaxQuality));
    p->Set("DLSS.Feature.Create.Flags", int(NVSDK_NGX_DLSS_Feature_Flags_IsHDR | NVSDK_NGX_DLSS_Feature_Flags_MVLowRes | NVSDK_NGX_DLSS_Feature_Flags_DepthInverted));

    NVSDK_NGX_Handle* handle = nullptr;
    const NVSDK_NGX_Result cr = p_create(g.cl, NVSDK_NGX_Feature_SuperSampling, p, &handle);
    std::printf("OptiScaler CreateFeature -> 0x%08X (handle=0x%08X)\n", unsigned(cr), handle ? handle->Id : 0u);
    if (NVSDK_NGX_FAILED(cr) || !handle) throw std::runtime_error("OptiScaler CreateFeature failed");

    const FrameSummary fs = evaluate_and_verify(g, rw, rh, ow, oh, frames, p, handle, p_eval);
    std::printf("OptiScaler Readback last frame: nonzero=%zu nonfinite=%zu avg=%.4f\n",
                fs.nonzero, fs.nonfinite, fs.sum_luma / double(size_t(ow) * oh * 3));
    if (fs.nonzero == 0 || fs.nonfinite != 0) throw std::runtime_error("bad output pixels through OptiScaler");

    const NVSDK_NGX_Result rr = p_rel(handle);
    std::printf("OptiScaler ReleaseFeature -> 0x%08X\n", unsigned(rr));
    if (NVSDK_NGX_FAILED(rr)) throw std::runtime_error("OptiScaler ReleaseFeature failed");
    if (p_shut1) {
        const NVSDK_NGX_Result sr = p_shut1(g.dev);
        std::printf("OptiScaler Shutdown1 -> 0x%08X\n", unsigned(sr));
    }
    std::printf("[PASS] real OptiScaler 5685a918 + Dx12Upscaler=OpenSR end-to-end passed\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 2 && std::strcmp(argv[1], "direct-asi") == 0) {
            const char* asi = argc >= 3 ? argv[2] : "plugins\\opensr-amd.asi";
            const char* preset = argc >= 4 ? argv[3] : "K";
            const int frames = argc >= 5 ? std::atoi(argv[4]) : 4;
            return run_direct_asi(asi, preset, frames);
        }
        if (argc >= 3 && std::strcmp(argv[1], "retire") == 0) return run_direct_asi(argv[2], argc >= 4 ? argv[3] : "K", 0, true);
        if (argc >= 3 && std::strcmp(argv[1], "drs") == 0) return run_direct_asi(argv[2], argc >= 4 ? argv[3] : "K", 8, false, true);
        if (argc >= 3 && std::strcmp(argv[1], "memory") == 0) return run_direct_asi(argv[2], argc >= 4 ? argv[3] : "K", 4, false, false, true);
        if (argc >= 4 && std::strcmp(argv[1], "views") == 0) return run_direct_asi(argv[2], "K", 0, false, false, false, argv[3]);
        if (argc >= 2 && std::strcmp(argv[1], "optiscaler") == 0) {
            const int frames = argc >= 3 ? std::atoi(argv[2]) : 4;
            return run_optiscaler_host(frames);
        }
        std::fprintf(stderr, "usage: test_optiscaler_harness direct-asi <asi_path> [K|L|M] [frames] | retire <asi_path> [K|L|M] | drs <asi_path> [K|L|M] | memory <asi_path> [K|L|M] | views <asi_path> readable|readable-any|written | optiscaler [frames]\n");
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
