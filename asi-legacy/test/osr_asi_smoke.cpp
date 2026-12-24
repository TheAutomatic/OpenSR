// SPDX-License-Identifier: GPL-3.0-or-later
// Drives OpenSR the way a game asks for DLSS Super Resolution, out of game, on the OpenSR kit's raw frames, and writes
// every output frame (rgba16f rows) to <out dir>/fNNNN.rgba16f, for a byte compare between paths:
//
//   osr_asi_smoke ngx    <kit> <rw> <rh> <ow> <oh> <frames> <jitter file> <out dir> [options]
//     NGX exports of the host: the module named dxgi.dll already in the process (OptiScaler loaded as the exe's
//     dxgi.dll, its plugins with it), or --host <dll> [--asi <plugin>] (a stand-in exporting FakeLoadAsi).
//   osr_asi_smoke direct <kit> <rw> <rh> <ow> <oh> <frames> <jitter file> <out dir> --runtime <OpenSrRuntime.dll>
//                 --dlss <nvngx_dlss.dll> [--data <kernel folder>] [options]
//     the runtime's C API alone, with the frame the plugin builds from the same parameters.
//
// Options: --preset K|L|M (ngx: the game's preset hint for Quality, the plugin's Preset=auto follows it; direct: the
// create preset), --fast / --filter0 (direct only; the plugin reads them from OpenSR.ini), --noopts (direct: no host
// options, the environment decides as in the runtime's default path), --ldr / --mvhi / --nodepth
// (the same inputs as osr_rt_validate with those switches), --feature N (ngx: create feature N instead of
// SuperSampling), --expect osr|host (ngx: whose handle the feature must get), --fail-at N (ngx: frame N without colour,
// the plugin must hand the feature to the host and the run go on).
// On-screen box (ngx only): --present bgra8|rgba8|rgb10a2|rgba16f presents every frame on a hidden window through the
// process's dxgi.dll (OptiScaler's when it is the host), --hdr10 sets the HDR10 colour space, --keys "F:key,F:key"
// sends key presses to the plugin (its OnrAsiKey export) before frame F, --shot <file.bmp> saves the last presented
// frame and prints how many pixels of it differ from the clear colour. --cycles N: after the frames, opens and closes the
// sidebar N times (Insert to each of our plugins) and prints the handles, private bytes and video memory in use.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <psapi.h>

#include "onr_asi/ngx.h"
#include "opensr_api.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace onr_asi;

namespace {

void hr(HRESULT r, const char* what) {
    if (FAILED(r)) {
        char b[160];
        snprintf(b, sizeof b, "%s: 0x%08lx", what, (unsigned long) r);
        throw std::runtime_error(b);
    }
}

std::vector<uint8_t> load(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + p);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), {});
}

float half_to_float(uint16_t h) {
    const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 31, m = h & 1023;
    if (e == 31) {
        const uint32_t u = s | 0x7f800000u | (m << 13);
        float v;
        memcpy(&v, &u, 4);
        return v;
    }
    const float v = e ? std::ldexp(float(m | 1024), int(e) - 25) : std::ldexp(float(m), -24);
    return s ? -v : v;
}

uint16_t float_to_half(float f) {   // round to nearest even, finite values
    uint32_t u;
    memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u, a = u & 0x7fffffffu;
    if (a >= 0x477ff000u) return uint16_t(s | 0x7c00u);
    if (a < 0x38800000u) return uint16_t(s | uint32_t(std::nearbyint(std::fabs(f) * 16777216.0f)));
    uint32_t r = a - 0x38000000u;
    const uint32_t lo = r & 0x1fffu;
    r >>= 13;
    if (lo > 0x1000u || (lo == 0x1000u && (r & 1))) ++r;
    return uint16_t(s | r);
}

struct Gpu {
    ID3D12Device* dev = nullptr;
    ID3D12CommandQueue* q = nullptr;
    ID3D12CommandAllocator* ca = nullptr;
    ID3D12GraphicsCommandList* cl = nullptr;
    ID3D12Fence* fence = nullptr;
    uint64_t fv = 0;

    void init() {
        IDXGIFactory6* f = nullptr;
        hr(CreateDXGIFactory2(0, IID_PPV_ARGS(&f)), "CreateDXGIFactory2");
        IDXGIAdapter1* ad = nullptr;
        // the first hardware adapter by performance: under OptiScaler DXGI may name the AMD card as NVIDIA
        for (UINT i = 0; f->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad)) == S_OK; ++i) {
            DXGI_ADAPTER_DESC1 d;
            ad->GetDesc1(&d);
            if (!(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
                printf("adapter as DXGI names it: vendor 0x%04X\n", d.VendorId);
                break;
            }
            ad->Release(), ad = nullptr;
        }
        if (!ad) throw std::runtime_error("no hardware adapter");
        hr(D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)), "D3D12CreateDevice");
        D3D12_COMMAND_QUEUE_DESC qd{D3D12_COMMAND_LIST_TYPE_DIRECT};
        hr(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)), "queue");
        hr(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca)), "allocator");
        hr(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca, nullptr, IID_PPV_ARGS(&cl)), "list");
        hr(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "fence");
    }
    void submit() {
        hr(cl->Close(), "close");
        ID3D12CommandList* l = cl;
        q->ExecuteCommandLists(1, &l);
        hr(q->Signal(fence, ++fv), "signal");
        HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        fence->SetEventOnCompletion(fv, ev);
        WaitForSingleObject(ev, 60000);
        CloseHandle(ev);
        hr(dev->GetDeviceRemovedReason(), "device removed");
        hr(ca->Reset(), "allocator reset");
        hr(cl->Reset(ca, nullptr), "list reset");
    }
    ID3D12Resource* texture(uint32_t w, uint32_t h, DXGI_FORMAT fmt, D3D12_RESOURCE_STATES st) {
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
        D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, w, h, 1, 1, fmt, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN,
                               D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS};
        ID3D12Resource* r = nullptr;
        hr(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&r)), "texture");
        return r;
    }
    ID3D12Resource* buffer(uint64_t size, D3D12_HEAP_TYPE t, D3D12_RESOURCE_STATES st) {
        D3D12_HEAP_PROPERTIES hp{t};
        D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_BUFFER, 0, size, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                               D3D12_RESOURCE_FLAG_NONE};
        ID3D12Resource* r = nullptr;
        hr(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&r)), "buffer");
        return r;
    }
    void barrier(ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
        D3D12_RESOURCE_BARRIER x{};
        x.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        x.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, a, b};
        cl->ResourceBarrier(1, &x);
    }
    // rows of w * bpp bytes from data into texture t (kept in state st), through a fresh upload buffer
    void upload(ID3D12Resource* t, D3D12_RESOURCE_STATES st, const std::vector<uint8_t>& data, uint32_t w, uint32_t h, uint32_t bpp,
                std::vector<ID3D12Resource*>& keep) {
        const uint32_t pitch = (w * bpp + 255) & ~255u;
        ID3D12Resource* up = buffer(uint64_t(pitch) * h, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        keep.push_back(up);
        uint8_t* m = nullptr;
        hr(up->Map(0, nullptr, reinterpret_cast<void**>(&m)), "map");
        for (uint32_t y = 0; y < h; ++y) memcpy(m + uint64_t(y) * pitch, data.data() + uint64_t(y) * w * bpp, size_t(w) * bpp);
        up->Unmap(0, nullptr);
        D3D12_RESOURCE_DESC rd = t->GetDesc();
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
        dev->GetCopyableFootprints(&rd, 0, 1, 0, &fp, nullptr, nullptr, nullptr);
        fp.Footprint.RowPitch = pitch;
        D3D12_TEXTURE_COPY_LOCATION from{up, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}}, to{t, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
        from.PlacedFootprint = fp;
        barrier(t, st, D3D12_RESOURCE_STATE_COPY_DEST);
        cl->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        barrier(t, D3D12_RESOURCE_STATE_COPY_DEST, st);
    }
};

template <class T>
T proc(HMODULE m, const char* name) {
    auto p = reinterpret_cast<T>(GetProcAddress(m, name));
    if (!p) throw std::runtime_error(std::string("missing export ") + name);
    return p;
}

// A swapchain on a hidden window; every frame is cleared to grey and presented.
struct Screen {
    IDXGISwapChain3* sc = nullptr;
    ID3D12DescriptorHeap* rtv = nullptr;
    UINT inc = 0, last = 0;
    DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
    HWND w = nullptr;
    bool hdr10 = false, hdr10_again = false;

    void init(Gpu& g, const std::string& kind, bool hdr10, uint32_t ow, uint32_t oh) {
        fmt = kind == "rgba8" ? DXGI_FORMAT_R8G8B8A8_UNORM : kind == "rgb10a2" ? DXGI_FORMAT_R10G10B10A2_UNORM
              : kind == "rgba16f" ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_B8G8R8A8_UNORM;
        w = CreateWindowExW(WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE, L"STATIC", L"osr_asi_smoke", WS_POPUP, 0, 0, int(ow), int(oh), nullptr, nullptr, nullptr, nullptr);
        IDXGIFactory2* f = nullptr;
        hr(CreateDXGIFactory2(0, IID_PPV_ARGS(&f)), "factory");
        DXGI_SWAP_CHAIN_DESC1 d{};
        d.Width = ow, d.Height = oh, d.Format = fmt, d.SampleDesc = {1, 0}, d.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        d.BufferCount = 3, d.SwapEffect = DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL;
        IDXGISwapChain1* s1 = nullptr;
        hr(f->CreateSwapChainForHwnd(g.q, w, &d, nullptr, nullptr, &s1), "swapchain");
        hr(s1->QueryInterface(IID_PPV_ARGS(&sc)), "swapchain3");
        s1->Release(), f->Release();
        this->hdr10 = hdr10;
        if (hdr10) hr(sc->SetColorSpace1(DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020), "SetColorSpace1");
        D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1};
        hr(g.dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&rtv)), "rtv heap");
    }
    void show(Gpu& g) {
        last = sc->GetCurrentBackBufferIndex();
        ID3D12Resource* bb = nullptr;
        hr(sc->GetBuffer(last, IID_PPV_ARGS(&bb)), "GetBuffer");
        const auto h = rtv->GetCPUDescriptorHandleForHeapStart();
        g.dev->CreateRenderTargetView(bb, nullptr, h);
        g.barrier(bb, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET);
        const float grey[4] = {0.2f, 0.2f, 0.2f, 1.0f};
        g.cl->ClearRenderTargetView(h, grey, 0, nullptr);
        g.barrier(bb, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT);
        g.submit();
        bb->Release();
        hr(sc->Present(0, 0), "Present");
        // as a game sets it again on a mode change: the plugin's hooks came after the first SetColorSpace1
        if (hdr10 && !hdr10_again) hdr10_again = true, hr(sc->SetColorSpace1(DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020), "SetColorSpace1");
    }
    // the last presented buffer to a 24-bit BMP; returns the pixels that are not the clear colour
    size_t shot(Gpu& g, const std::string& path) {
        hr(g.q->Signal(g.fence, ++g.fv), "signal");   // the plugin's copy ran on this queue before Present
        HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        g.fence->SetEventOnCompletion(g.fv, ev);
        WaitForSingleObject(ev, 10000);
        CloseHandle(ev);
        ID3D12Resource* bb = nullptr;
        hr(sc->GetBuffer(last, IID_PPV_ARGS(&bb)), "GetBuffer");
        const D3D12_RESOURCE_DESC rd = bb->GetDesc();
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
        UINT64 total = 0;
        g.dev->GetCopyableFootprints(&rd, 0, 1, 0, &fp, nullptr, nullptr, &total);
        ID3D12Resource* rb = g.buffer(total, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        g.barrier(bb, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_SOURCE);
        D3D12_TEXTURE_COPY_LOCATION to{rb, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}}, from{bb, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
        to.PlacedFootprint = fp;
        g.cl->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        g.barrier(bb, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_PRESENT);
        g.submit();
        const uint32_t W = uint32_t(rd.Width), H = rd.Height, row = (W * 3 + 3) & ~3u;
        std::vector<uint8_t> bmp(54 + size_t(row) * H, 0);
        const uint32_t sz = uint32_t(bmp.size());
        memcpy(bmp.data(), "BM", 2), memcpy(&bmp[2], &sz, 4);
        const uint32_t hdr[] = {54, 40, W, H, 0x00180001u, 0, uint32_t(size_t(row) * H), 2835, 2835, 0, 0};
        memcpy(&bmp[10], hdr, sizeof hdr);
        uint8_t* m = nullptr;
        hr(rb->Map(0, nullptr, reinterpret_cast<void**>(&m)), "map");
        size_t marked = 0;
        uint32_t clear = 0;
        for (uint32_t y = 0; y < H; ++y)
            for (uint32_t x = 0; x < W; ++x) {
                const uint8_t* p = m + fp.Offset + size_t(y) * fp.Footprint.RowPitch;
                float c[3];
                uint32_t raw = 0;
                if (fmt == DXGI_FORMAT_R16G16B16A16_FLOAT) {
                    const auto* h = reinterpret_cast<const uint16_t*>(p) + 4 * x;
                    for (int i = 0; i < 3; ++i) c[i] = std::pow(std::min(1.0f, half_to_float(h[i]) * 80.0f / 203.0f), 1 / 2.2f);
                    raw = h[0] | (uint32_t(h[1]) << 16);
                } else if (fmt == DXGI_FORMAT_R10G10B10A2_UNORM) {
                    raw = reinterpret_cast<const uint32_t*>(p)[x];
                    for (int i = 0; i < 3; ++i) c[i] = float((raw >> (10 * i)) & 1023) / 1023.0f;
                } else {
                    raw = reinterpret_cast<const uint32_t*>(p)[x];
                    const bool bgra = fmt == DXGI_FORMAT_B8G8R8A8_UNORM;
                    for (int i = 0; i < 3; ++i) c[i] = float((raw >> (8 * (bgra ? 2 - i : i))) & 255) / 255.0f;
                }
                if (x == W / 2 && y == H / 2) clear = raw;   // the middle: no box ever covers it
                uint8_t* o = &bmp[54 + size_t(H - 1 - y) * row + 3 * x];
                for (int i = 0; i < 3; ++i) o[2 - i] = uint8_t(std::lround(c[i] * 255.0f));
            }
        for (uint32_t y = 0; y < H; ++y)
            for (uint32_t x = 0; x < W; ++x) {
                const uint8_t* p = m + fp.Offset + size_t(y) * fp.Footprint.RowPitch;
                const uint32_t raw = fmt == DXGI_FORMAT_R16G16B16A16_FLOAT
                                         ? reinterpret_cast<const uint16_t*>(p)[4 * x] | (uint32_t(reinterpret_cast<const uint16_t*>(p)[4 * x + 1]) << 16)
                                         : reinterpret_cast<const uint32_t*>(p)[x];
                marked += raw != clear;
            }
        rb->Unmap(0, nullptr);
        rb->Release(), bb->Release();
        std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(bmp.data()), std::streamsize(bmp.size()));
        return marked;
    }
};

}  // namespace

int main(int argc, char** argv) {
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX);   // a missing DLL fails the run, no dialog
    if (argc < 10) {
        fprintf(stderr, "usage: osr_asi_smoke ngx|direct <kit> <rw> <rh> <ow> <oh> <frames> <jitter file> <out dir> [options]\n");
        return 2;
    }
    try {
        const std::string mode = argv[1], kit = argv[2], outdir = argv[9];
        const uint32_t rw = atoi(argv[3]), rh = atoi(argv[4]), ow = atoi(argv[5]), oh = atoi(argv[6]);
        const int nf = atoi(argv[7]);
        std::string host_dll, asi, runtime, dlss, expect, data;
        char preset = 0;
        bool fast = false, filter0 = false, noopts = false, ldr = false, mvhi = false, nodepth = false, hdr10 = false;
        std::string present, keys, shot;
        int feature = ngx::kSuperSampling, fail_at = -1, cycles = 0;
        for (int i = 10; i < argc; ++i) {
            const std::string a = argv[i];
            const auto next = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
            if (a == "--host") host_dll = next();
            else if (a == "--asi") asi = next();
            else if (a == "--runtime") runtime = next();
            else if (a == "--dlss") dlss = next();
            else if (a == "--data") data = next();
            else if (a == "--preset") preset = next()[0];
            else if (a == "--fast") fast = true;
            else if (a == "--filter0") filter0 = true;
            else if (a == "--noopts") noopts = true;
            else if (a == "--ldr") ldr = true;
            else if (a == "--mvhi") mvhi = true;
            else if (a == "--nodepth") nodepth = true;
            else if (a == "--feature") feature = atoi(next().c_str());
            else if (a == "--expect") expect = next();
            else if (a == "--fail-at") fail_at = atoi(next().c_str());
            else if (a == "--present") present = next();
            else if (a == "--hdr10") hdr10 = true;
            else if (a == "--keys") keys = next();
            else if (a == "--shot") shot = next();
            else if (a == "--cycles") cycles = atoi(next().c_str());
        }
        std::vector<float> jit;
        {
            std::ifstream jf(argv[8]);
            float x, y;
            while (jf >> x >> y) jit.push_back(x), jit.push_back(y);
        }
        if (int(jit.size()) < 2 * nf) throw std::runtime_error("the jitter file has fewer frames");
        int flags = ngx::kFlagIsHdr | ngx::kFlagMvLowRes | ngx::kFlagDepthInverted;
        if (ldr) flags &= ~ngx::kFlagIsHdr;
        if (mvhi) flags &= ~ngx::kFlagMvLowRes;

        // NGX side: the host and (stand-in only) the plugin, before any device, as OptiScaler loads its plugins
        HMODULE host = nullptr;
        if (mode == "ngx") {
            if (!host_dll.empty()) {
                host = LoadLibraryA(host_dll.c_str());
                if (!host) throw std::runtime_error("cannot load " + host_dll);
                if (!asi.empty()) {
                    auto fl = proc<bool (*)(const wchar_t*, unsigned)>(host, "FakeLoadAsi");
                    if (!fl(std::wstring(asi.begin(), asi.end()).c_str(), 0)) throw std::runtime_error("cannot load " + asi);
                }
            } else {
                host = GetModuleHandleW(L"dxgi.dll");
            }
            if (!host || !GetProcAddress(host, "NVSDK_NGX_D3D12_CreateFeature")) throw std::runtime_error("no NGX host in the process");
        }

        Gpu g;
        g.init();
        Screen screen;
        if (!present.empty()) screen.init(g, present, hdr10, ow, oh);
        std::vector<std::pair<int, int>> presses;   // frame, key code
        for (size_t a = 0; a < keys.size();) {
            size_t b = keys.find(',', a);
            if (b == std::string::npos) b = keys.size();
            const std::string k = keys.substr(a, b - a);
            const size_t c = k.find(':');
            if (c != std::string::npos) {
                const std::string n = k.substr(c + 1);
                const int mods = (n.find("Ctrl+") != std::string::npos ? 0x100 : 0);
                const std::string base = n.substr(n.rfind('+') == std::string::npos ? 0 : n.rfind('+') + 1);
                const int vk = base == "Up" ? VK_UP : base == "Down" ? VK_DOWN : base == "Left" ? VK_LEFT : base == "Right" ? VK_RIGHT
                               : base == "Insert" ? VK_INSERT : base == "Space" ? VK_SPACE : base == "Enter" ? VK_RETURN : base == "Escape" ? VK_ESCAPE
                               : base == "Tab" ? VK_TAB : base[0] == 'F' && base.size() > 1 ? VK_F1 + atoi(base.c_str() + 1) - 1 : base[0];
                presses.push_back({atoi(k.substr(0, c).c_str()), vk | mods});
            }
            a = b + 1;
        }
        const auto SRV = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, UAV = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        ID3D12Resource* color = g.texture(rw, rh, DXGI_FORMAT_R16G16B16A16_FLOAT, SRV);
        ID3D12Resource* depth = g.texture(rw, rh, DXGI_FORMAT_R32_FLOAT, SRV);
        ID3D12Resource* mv = mvhi ? g.texture(ow, oh, DXGI_FORMAT_R32G32_FLOAT, SRV) : g.texture(rw, rh, DXGI_FORMAT_R16G16_FLOAT, SRV);
        ID3D12Resource* expo = g.texture(1, 1, DXGI_FORMAT_R32_FLOAT, SRV);
        ID3D12Resource* out = g.texture(ow, oh, DXGI_FORMAT_R16G16B16A16_FLOAT, UAV);
        const uint32_t opitch = (ow * 8 + 255) & ~255u;
        ID3D12Resource* rb = g.buffer(uint64_t(opitch) * oh, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);

        ngx::Parameter* p = nullptr;
        ngx::Handle* handle = nullptr;
        ngx::PfnEvaluate evaluate = nullptr;
        ngx::PfnRelease release = nullptr;
        ngx::PfnShutdown1 shutdown1 = nullptr;
        OsrApi api{};
        void* ctx = nullptr;
        if (mode == "ngx") {
            auto init = proc<ngx::PfnInit>(host, "NVSDK_NGX_D3D12_Init");
            auto alloc = proc<ngx::Result (*)(ngx::Parameter**)>(host, "NVSDK_NGX_D3D12_AllocateParameters");
            auto create = proc<ngx::PfnCreate>(host, "NVSDK_NGX_D3D12_CreateFeature");
            evaluate = proc<ngx::PfnEvaluate>(host, "NVSDK_NGX_D3D12_EvaluateFeature");
            release = proc<ngx::PfnRelease>(host, "NVSDK_NGX_D3D12_ReleaseFeature");
            shutdown1 = reinterpret_cast<ngx::PfnShutdown1>(GetProcAddress(host, "NVSDK_NGX_D3D12_Shutdown1"));
            wchar_t cwd[MAX_PATH];
            GetCurrentDirectoryW(MAX_PATH, cwd);
            const ngx::Result ir = init(0x5e5e, cwd, g.dev, 0x15);
            if (ngx::failed(ir)) throw std::runtime_error("NGX Init failed");
            if (ngx::failed(alloc(&p)) || !p) throw std::runtime_error("AllocateParameters failed");
            p->Set("Width", rw), p->Set("Height", rh), p->Set("OutWidth", ow), p->Set("OutHeight", oh);
            p->Set("PerfQualityValue", int(ngx::kMaxQuality));
            p->Set("DLSS.Feature.Create.Flags", flags);
            if (preset) p->Set("DLSS.Hint.Render.Preset.Quality", unsigned(preset == 'M' ? ngx::kPresetM : preset == 'L' ? ngx::kPresetL : ngx::kPresetK));
            const ngx::Result cr = create(g.cl, feature, p, &handle);
            if (ngx::failed(cr) || !handle) throw std::runtime_error("CreateFeature failed");
            const bool ours = handle->Id >= 0x4F535200u && handle->Id < 0x4F536200u;
            printf("feature %d created, handle 0x%08X (%s)\n", feature, handle->Id, ours ? "OpenSR plugin" : "host");
            if ((expect == "osr" && !ours) || (expect == "host" && ours)) throw std::runtime_error("the feature went to the wrong side");
        } else {
            HMODULE rt = LoadLibraryExA(runtime.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
            if (!rt) throw std::runtime_error("cannot load " + runtime);
            if (proc<PFN_OsrGetApi>(rt, "OsrGetApi")(OSR_ABI_VERSION, &api) != OSR_OK) throw std::runtime_error("OsrGetApi");
            const std::wstring wd(dlss.begin(), dlss.end()), wdata(data.begin(), data.end());
            OsrCreateInfo ci{};
            ci.size = sizeof ci;
            ci.preset = preset == 'M' ? OSR_PRESET_M : preset == 'L' ? OSR_PRESET_L : OSR_PRESET_K;
            ci.backend = OSR_BACKEND_D3D12;
            ci.d3d12_device = g.dev;
            ci.max_render_width = rw, ci.max_render_height = rh, ci.output_width = ow, ci.output_height = oh;
            ci.dlss_path = wd.c_str();
            if (!data.empty()) ci.data_dir = wdata.c_str();
            ci.flags = ((flags & ngx::kFlagIsHdr) ? OSR_CREATE_HDR : 0) | ((flags & ngx::kFlagMvLowRes) ? OSR_CREATE_MV_LOW_RES : 0) |
                       OSR_CREATE_DEPTH_INVERTED;
            ci.options = noopts ? 0 : OSR_OPTION_GIVEN | (fast ? OSR_OPTION_FAST : 0) | (filter0 ? OSR_OPTION_FILTER_FAST : 0);
            if (api.Create(&ci, &ctx) != OSR_OK) {
                char e[256] = {};
                api.GetLastError(e, sizeof e);
                throw std::runtime_error(std::string("Create: ") + e);
            }
        }

        std::vector<ID3D12Resource*> uploads;
        for (int fi = 0; fi < nf; ++fi) {
            char n[32];
            snprintf(n, sizeof n, "%04d.raw", fi);
            std::vector<uint8_t> col = load(kit + "/color/" + n);
            if (ldr) {
                auto* px = reinterpret_cast<uint16_t*>(col.data());
                for (size_t i = 0; i < col.size() / 2; ++i)
                    if (i % 4 != 3) {
                        const float v = half_to_float(px[i]);
                        px[i] = float_to_half(v > 0 ? v / (1.0f + v) : 0.0f);
                    }
            }
            g.upload(color, SRV, col, rw, rh, 8, uploads);
            g.upload(depth, SRV, load(kit + "/depth/" + n), rw, rh, 4, uploads);
            if (mvhi) {   // the nearest render pixel's vector, in output pixels
                const std::vector<uint8_t> m = load(kit + "/motion_vectors/" + n);
                std::vector<uint8_t> o(size_t(ow) * oh * 8);
                for (uint32_t y = 0; y < oh; ++y)
                    for (uint32_t x = 0; x < ow; ++x) {
                        const uint32_t sx = std::min(uint32_t((x + 0.5) * rw / ow), rw - 1), sy = std::min(uint32_t((y + 0.5) * rh / oh), rh - 1);
                        const auto* src = reinterpret_cast<const uint16_t*>(m.data()) + (size_t(sy) * rw + sx) * 2;
                        const float v[2] = {half_to_float(src[0]) * float(ow) / float(rw), half_to_float(src[1]) * float(oh) / float(rh)};
                        memcpy(o.data() + (size_t(y) * ow + x) * 8, v, 8);
                    }
                g.upload(mv, SRV, o, ow, oh, 8, uploads);
            } else {
                g.upload(mv, SRV, load(kit + "/motion_vectors/" + n), rw, rh, 4, uploads);
            }
            g.upload(expo, SRV, load(kit + "/exposure/" + n), 1, 1, 4, uploads);

            if (mode == "ngx") {
                p->Set("Color", fi == fail_at ? (ID3D12Resource*) nullptr : color);
                p->Set("Depth", nodepth ? (ID3D12Resource*) nullptr : depth);
                p->Set("MotionVectors", mv);
                p->Set("ExposureTexture", expo);
                p->Set("Output", out);
                p->Set("Jitter.Offset.X", jit[2 * fi]);
                p->Set("Jitter.Offset.Y", jit[2 * fi + 1]);
                p->Set("MV.Scale.X", 1.0f), p->Set("MV.Scale.Y", 1.0f);
                p->Set("Reset", fi == 0 ? 1 : 0);
                p->Set("DLSS.Render.Subrect.Dimensions.Width", rw), p->Set("DLSS.Render.Subrect.Dimensions.Height", rh);
                p->Set("DLSS.Pre.Exposure", 1.0f), p->Set("DLSS.Exposure.Scale", 1.0f), p->Set("Sharpness", 0.0f);
                const ngx::Result er = evaluate(g.cl, handle, p, nullptr);
                if (ngx::failed(er)) {
                    if (fi != fail_at) throw std::runtime_error("EvaluateFeature failed");
                    printf("frame %d: EvaluateFeature failed as asked (0x%08X)\n", fi, er);
                }
            } else {
                OsrFrame f{};
                f.size = sizeof f;
                f.flags = fi == 0 ? OSR_FRAME_RESET : 0;
                f.render_width = rw, f.render_height = rh;
                f.jitter_x = jit[2 * fi], f.jitter_y = jit[2 * fi + 1];
                f.mv_scale_x = f.mv_scale_y = 1.0f, f.pre_exposure = 1.0f, f.exposure_scale = 1.0f;
                f.color = {color, uint32_t(SRV), 0, 0};
                f.depth = {nodepth ? nullptr : depth, uint32_t(SRV), 0, 0};
                f.motion = {mv, uint32_t(SRV), 0, 0};
                f.exposure = {expo, uint32_t(SRV), 0, 0};
                f.output = {out, uint32_t(UAV), 0, 0};
                if (api.Evaluate(ctx, &f, g.cl) != OSR_OK) throw std::runtime_error("Evaluate failed");
            }

            g.barrier(out, UAV, D3D12_RESOURCE_STATE_COPY_SOURCE);
            D3D12_RESOURCE_DESC rd = out->GetDesc();
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
            g.dev->GetCopyableFootprints(&rd, 0, 1, 0, &fp, nullptr, nullptr, nullptr);
            D3D12_TEXTURE_COPY_LOCATION to{rb, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}}, from{out, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
            to.PlacedFootprint = fp;
            g.cl->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
            g.barrier(out, D3D12_RESOURCE_STATE_COPY_SOURCE, UAV);
            g.submit();
            for (auto* u : uploads) u->Release();
            uploads.clear();

            uint8_t* m = nullptr;
            hr(rb->Map(0, nullptr, reinterpret_cast<void**>(&m)), "map readback");
            snprintf(n, sizeof n, "/f%04d.rgba16f", fi);
            std::ofstream o(outdir + n, std::ios::binary);
            for (uint32_t y = 0; y < oh; ++y) o.write(reinterpret_cast<const char*>(m + uint64_t(y) * opitch), std::streamsize(ow) * 8);
            rb->Unmap(0, nullptr);
            if (!present.empty()) {
                for (const auto& [at, code] : presses)
                    if (at == fi) {   // to OpenSR.asi, and to OpenFG.asi when it is loaded too (the sidebars side by side)
                        int sent = 0;
                        for (const wchar_t* name : {L"OpenSR.asi", L"OpenFG.asi"}) {
                            HMODULE asim = GetModuleHandleW(name);
                            if (auto key = asim ? reinterpret_cast<void (*)(int)>(GetProcAddress(asim, "OnrAsiKey")) : nullptr) key(code), ++sent;
                        }
                        if (!sent) throw std::runtime_error("no OnrAsiKey in the plugin");
                    }
                screen.show(g);
            }
        }
        if (!shot.empty()) printf("shot %s: %zu pixels not the clear colour\n", shot.c_str(), screen.shot(g, shot));
        if (cycles > 0 && !present.empty()) {   // open / close the sidebar again and again: handles, memory, video memory
            auto send = [](int code) {
                for (const wchar_t* name : {L"OpenSR.asi", L"OpenFG.asi"})
                    if (HMODULE m = GetModuleHandleW(name))
                        if (auto key = reinterpret_cast<void (*)(int)>(GetProcAddress(m, "OnrAsiKey"))) key(code);
            };
            IDXGIFactory4* f4 = nullptr;
            IDXGIAdapter3* a3 = nullptr;
            hr(CreateDXGIFactory2(0, IID_PPV_ARGS(&f4)), "factory");
            hr(f4->EnumAdapterByLuid(g.dev->GetAdapterLuid(), IID_PPV_ARGS(&a3)), "adapter");
            const auto report = [&](int c) {
                PROCESS_MEMORY_COUNTERS_EX pm{};
                pm.cb = sizeof pm;
                GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pm), sizeof pm);
                DWORD handles = 0;
                GetProcessHandleCount(GetCurrentProcess(), &handles);
                DXGI_QUERY_VIDEO_MEMORY_INFO vm{};
                a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &vm);
                printf("cycle %d: handles %lu, private %.1f MB, video memory in use %.1f MB\n", c, handles, pm.PrivateUsage / 1048576.0,
                       vm.CurrentUsage / 1048576.0);
            };
            for (int c = 1; c <= cycles; ++c) {
                send(VK_INSERT);
                screen.show(g), screen.show(g);
                send(VK_INSERT);
                screen.show(g), screen.show(g), screen.show(g);   // hidden: with [Overlay] IdleMs=0 its GPU objects go here
                if (c == 1 || c == cycles / 2 || c == cycles) report(c);
            }
            a3->Release(), f4->Release();
        }

        if (mode == "ngx") {
            if (ngx::failed(release(handle))) throw std::runtime_error("ReleaseFeature failed");
            unsigned int remaining = 0;
            if (shutdown1) shutdown1(g.dev, &remaining);
        } else {
            api.Destroy(ctx);
        }
        printf("ok, %d frames\n", nf);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
