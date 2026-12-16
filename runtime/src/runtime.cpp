// SPDX-License-Identifier: GPL-3.0-or-later
// OpenSR runtime: presets K (PaddedWindow, model_k.cpp) and L / M (RRLite, model_rrl.cpp) on the game's D3D12
// device, recorded into the game's command list: input copies + conversion (here), the model's kernels, output copy
// (here). docs/FASE4-K-RUNTIME.md, docs/FASE8-KLM-RUNTIME.md.
// Structure after OpenFG runtime/src/runtime.cpp (ours, commit d6d22ad).
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#include <shlobj.h>

#include "context.hpp"
#include "embed.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>

namespace fs = std::filesystem;
using namespace osr;

namespace osr {
Fmt fmt_of(DXGI_FORMAT f) {
    switch (f) {
    case DXGI_FORMAT_R8G8B8A8_UNORM: case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: case DXGI_FORMAT_R8G8B8A8_TYPELESS: return F_RGBA8;
    case DXGI_FORMAT_B8G8R8A8_UNORM: case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: case DXGI_FORMAT_B8G8R8A8_TYPELESS:
    case DXGI_FORMAT_B8G8R8X8_UNORM: case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB: case DXGI_FORMAT_B8G8R8X8_TYPELESS: return F_BGRA8;
    case DXGI_FORMAT_R10G10B10A2_UNORM: case DXGI_FORMAT_R10G10B10A2_TYPELESS: return F_RGB10A2;
    case DXGI_FORMAT_R16G16B16A16_FLOAT: case DXGI_FORMAT_R16G16B16A16_TYPELESS: return F_RGBA16F;
    case DXGI_FORMAT_R16G16_FLOAT: case DXGI_FORMAT_R16G16_TYPELESS: return F_RG16F;
    case DXGI_FORMAT_R32G32_FLOAT: case DXGI_FORMAT_R32G32_TYPELESS: return F_RG32F;
    case DXGI_FORMAT_R32_FLOAT: case DXGI_FORMAT_R32_TYPELESS: case DXGI_FORMAT_D32_FLOAT: case DXGI_FORMAT_R32G8X24_TYPELESS:
    case DXGI_FORMAT_D32_FLOAT_S8X24_UINT: case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS: return F_R32F;
    case DXGI_FORMAT_R16_FLOAT: return F_R16F;
    case DXGI_FORMAT_R16_UNORM: case DXGI_FORMAT_D16_UNORM: case DXGI_FORMAT_R16_TYPELESS: return F_R16;
    case DXGI_FORMAT_R11G11B10_FLOAT: return F_R11G11B10F;
    case DXGI_FORMAT_R9G9B9E5_SHAREDEXP: return F_RGB9E5;
    case DXGI_FORMAT_R32G32B32A32_FLOAT: case DXGI_FORMAT_R32G32B32A32_TYPELESS: return F_RGBA32F;
    case DXGI_FORMAT_D24_UNORM_S8_UINT: case DXGI_FORMAT_R24G8_TYPELESS: case DXGI_FORMAT_R24_UNORM_X8_TYPELESS: return F_D24;
    default: return F_NONE;
    }
}
bool probe_typed_uav_store(ID3D12Device* dev, DXGI_FORMAT f) {
    if (!dev || f == DXGI_FORMAT_UNKNOWN) return false;
    D3D12_FEATURE_DATA_FORMAT_SUPPORT fs{};
    fs.Format = f;
    if (FAILED(dev->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &fs, sizeof fs))) return false;
    return (fs.Support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW) != 0 &&
           (fs.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE) != 0;
}
uint32_t bpp(Fmt f) {
    switch (f) {
    case F_RGBA16F: case F_RG32F: return 8;
    case F_R16F: case F_R16: return 2;
    case F_RGBA32F: return 16;
    default: return 4;
    }
}
// bits the ingest takes beside the format code, so it reads what a view of the texture's own format gives: 256 =
// sRGB-encoded 8-bit colour (decoded to linear), 512 = no alpha channel (X8: alpha 1)
static int fmt_bits(DXGI_FORMAT f) {
    switch (f) {
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: return 256;
    case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB: return 256 | 512;
    case DXGI_FORMAT_B8G8R8X8_UNORM: case DXGI_FORMAT_B8G8R8X8_TYPELESS: return 512;
    default: return 0;
    }
}
float half_val(double x) {   // the f16 value of x (round to nearest), as a float
    uint16_t h = f16_rne(x);
    int e = (h >> 10) & 31, m = h & 1023;
    double v = e == 0 ? std::ldexp(double(m), -24) : std::ldexp(double(m | 1024), e - 25);
    return float((h & 0x8000) ? -v : v);
}

}  // namespace osr

namespace {

std::mutex g_err_m;
std::string g_err;
void set_err(const std::string& e) {
    std::lock_guard<std::mutex> l(g_err_m);
    g_err = e;
}

std::wstring default_cache() {
    wchar_t env_buf[1024] = {};
    if (const DWORD n = GetEnvironmentVariableW(L"OSR_CACHE_DIR", env_buf, 1024); n > 0 && n < 1024)
        return std::wstring(env_buf, n);
    std::wstring cache;
    PWSTR la = nullptr;
    if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_LocalAppData, 0, nullptr, &la))) cache = std::wstring(la) + L"\\OpenNR\\sr";
    CoTaskMemFree(la);
    return cache;
}

fs::path module_dir() {
    if (!osr::embed::root.empty()) return osr::embed::root;
    HMODULE self = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, reinterpret_cast<LPCWSTR>(&set_err), &self);
    wchar_t mp[MAX_PATH] = {};
    GetModuleFileNameW(self, mp, MAX_PATH);
    return fs::path(mp).parent_path();
}

fs::path resolve_spv_dir(const fs::path& base) {
    if (!osr::embed::data_dir.empty()) return osr::embed::data_dir;
    std::error_code ec;
    const fs::path p1 = base / L"opensr-amd" / L"shaders";
    if (fs::exists(p1 / L"osr_pack.spv", ec)) return p1;
    return base / L"opensr";
}

// The GPU family from the EF_AMDGPU_MACH of the driver's ELF: RDNA4 (gfx1200 / gfx1201) runs the opensr kernels; RDNA3 and
// RDNA 3.5 (gfx1100-1103, gfx1150-1153) the set built for their fragment layout (CMake OSR_GFX11, opensr-gfx11 beside
// opensr, marker rdna3.txt); the RX 6000 (gfx1030-1032, gfx1034; not the APUs) the set without matrix instructions
// (CMake OSR_RDNA2, opensr-gfx103, marker rdna2.txt), also on any GPU with OSR_FORCE_RDNA2=1. Anything else is refused.
// Returns 4, 3 or 2.
int gpu_family(const std::vector<uint8_t>& elf, const std::string& gpu) {
    if (const char* f = getenv("OSR_FORCE_RDNA2"); f && !strcmp(f, "1")) return 2;
    const uint32_t mach = elf_mach(elf);
    if (mach == 0x48 || mach == 0x4e) return 4;
    for (uint32_t m : {0x41u, 0x46u, 0x47u, 0x44u, 0x43u, 0x4au, 0x55u, 0x58u})
        if (mach == m) return 3;
    for (uint32_t m : {0x36u, 0x37u, 0x38u, 0x3eu})
        if (mach == m) return 2;
    throw std::invalid_argument("GPU " + gpu + " (gfx mach 0x" + [&] { char b[16]; snprintf(b, sizeof b, "%x", mach); return std::string(b); }() +
                                ") is not an RX 9000 (RDNA4), RX 7000 (RDNA3) or RX 6000 (RDNA2): OpenSR runs on those only");
}

bool rdna3_set(const fs::path& d) { return fs::exists(d / L"rdna3.txt"); }
bool rdna2_set(const fs::path& d) { return fs::exists(d / L"rdna2.txt"); }

// RDNA3 / RDNA2: the kernel folder holding that set (data_dir as given when it is one, else opensr-gfx11 / opensr-gfx103
// beside it)
fs::path family_dir(const fs::path& d, int fam) {
    const bool r2 = fam == 2;
    if (r2 ? rdna2_set(d) : rdna3_set(d)) return d;
    const fs::path g = d.parent_path() / (d.filename().wstring() + (r2 ? L"-gfx103" : L"-gfx11"));
    if (!(r2 ? rdna2_set(g) : rdna3_set(g)))
        throw std::invalid_argument(std::string(r2 ? "RX 6000 (RDNA2) GPU: the RX 6000 kernels (" : "RX 7000 (RDNA3) GPU: the RX 7000 kernels (") +
                                    osr::u8::text(g.filename()) + ") are not installed");
    return g;
}

}  // namespace

namespace osr {

bool env_flag_on(const char* name) {
    if (!name || !name[0]) return false;
    char buf[8] = {};
    const DWORD n = GetEnvironmentVariableA(name, buf, sizeof buf);
    return n > 0 && !(n == 1 && buf[0] == '0');
}

namespace embed {
std::filesystem::path root;
std::filesystem::path data_dir;
bool (*adapter_ids)(const void*, AdapterIds&) = nullptr;
void set_retirement_fence(void* context, void* d3d12_fence, uint64_t submitted_val) {
    auto* c = static_cast<OsrContext*>(context);
    if (!c) return;
    std::lock_guard<std::mutex> l(c->m);
    if (c->gpu) c->gpu->set_retirement_fence(static_cast<ID3D12Fence*>(d3d12_fence), submitted_val);
}
}  // namespace embed

OsrContext::~OsrContext() {
    if (gpu) {
        if (model) model->destroy(*this);
        for (auto& [n, x] : b) gpu->destroy(x);
        if (prm.res) gpu->destroy(prm);
        for (auto& [n, x] : k) gpu->destroy(x);
        gpu.reset();
    }
    if (logf) fclose(logf);
}

void OsrContext::log(const char* fmt, ...) {
    if (!logf) return;
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    SYSTEMTIME t;
    GetLocalTime(&t);
    fprintf(logf, "%02d:%02d:%02d.%03d %s\n", t.wHour, t.wMinute, t.wSecond, t.wMilliseconds, buf);
    fflush(logf);
}

void OsrContext::create(const OsrCreateInfo& ci) {
    if (ci.preset != OSR_PRESET_K && ci.preset != OSR_PRESET_L && ci.preset != OSR_PRESET_M) throw std::invalid_argument("unknown preset");
    if (ci.backend != OSR_BACKEND_D3D12 || !ci.d3d12_device) throw std::invalid_argument("only the D3D12 backend is built");
    flags = ci.flags;
    options = ci.size >= offsetof(OsrCreateInfo, options) + sizeof(ci.options) ? ci.options : 0;
    model = ci.preset == OSR_PRESET_K ? make_model_k() : make_model_rrl(ci.preset);
    model->check_flags(flags);   // LDR / MV at output resolution: per model
    ow = ci.output_width, oh = ci.output_height, mw = ci.max_render_width, mh = ci.max_render_height;
    if (!ow || !oh || !mw || !mh || mw > ow || mh > oh || ow > 8192 || oh > 8192)
        throw std::invalid_argument("sizes: render must be 1..output per axis, output up to 8192");
    opitch = (ow + 31) / 32 * 32;
    auto* dev = static_cast<ID3D12Device*>(ci.d3d12_device);

    const fs::path dir = module_dir();
    const fs::path logp = ci.log_path && *ci.log_path ? fs::path(ci.log_path) : dir / L"opensr.log";
    logf = _wfopen(logp.c_str(), L"a");
    spv = ci.data_dir && *ci.data_dir ? fs::path(ci.data_dir) : resolve_spv_dir(dir);
    const std::wstring cache = ci.cache_dir && *ci.cache_dir ? std::wstring(ci.cache_dir) : default_cache();
    cache_root = cache;
    const char* pname = ci.preset == OSR_PRESET_K ? "K" : ci.preset == OSR_PRESET_L ? "L" : "M";
    log("OpenSR %s: create preset %s, %ux%u -> %ux%u, flags 0x%x", OSR_RUNTIME_VERSION, pname, mw, mh, ow, oh, flags);

    auto t0 = std::chrono::steady_clock::now();
    LUID luid = dev->GetAdapterLuid();
    const AdapterInfo ad = adapter_info(&luid, cache);
    if (!ad.ok) throw std::runtime_error("DXGI: the device's adapter was not found");
    if (ad.vendor != 0x1002) throw std::invalid_argument("GPU " + ad.name + " is not an AMD Radeon");
    gpu_name = ad.name;
    std::string e;
    gpu = std::make_unique<D3dGpu>();
    if (!gpu->init(dev, &vkc, ad.cache, e)) throw std::invalid_argument("D3D12 path: " + e);
    // without the AMD D3D12 driver (Linux through Proton) the kernels run on the Vulkan executor, which also gives the
    // GPU family (RADV has no pipeline ELF)
    const bool no_ext = !gpu->amd_ext();
    if (no_ext) {
        log("no AMD D3D12 driver extension: Vulkan executor");
        if (!gpu->init_vk(osr::u8::text(spv / L"osr_pack.spv"), [this](const char* s) { log("%s", s); }, e))
            throw std::runtime_error("Vulkan executor: " + e);
    }
    if (const int fam = no_ext ? gpu->vk_family() : gpu_family(gpu->elf_of(osr::u8::text(spv / L"osr_pack.spv"), 32), gpu_name); fam != 4) {   // the ELF the context loads anyway
        spv = family_dir(spv, fam);
        log("%s GPU: kernels from %s", fam == 2 ? "RX 6000 (RDNA2)" : "RX 7000 (RDNA3)", osr::u8::text(spv).c_str());
    } else if (rdna3_set(spv) && !fs::exists(spv / L"lds.txt")) {   // the layout-free test set runs anywhere
        throw std::invalid_argument("RX 9000 (RDNA4) GPU: " + osr::u8::text(spv) + " holds the RX 7000 (RDNA3) kernels, which give wrong output here");
    }
    rdna3 = rdna3_set(spv);
    rdna2 = rdna2_set(spv);
    if (!ci.dlss_path || !*ci.dlss_path) throw std::invalid_argument("no nvngx_dlss.dll given (the weights come from it)");
    // RX 6000: its D3D12 driver does not run our pipeline ELFs (a kit 2 dispatch hung the GPU), the kernels go to a
    // Vulkan device of the same adapter (gpu.hpp VkExec). Tests: OSR_VK_EXEC=1 does the same on any GPU; the RX 6000
    // set forced on another GPU (OSR_FORCE_RDNA2=1) stays on D3D12 without it
    const char* vx = getenv("OSR_VK_EXEC");
    const char* forced = getenv("OSR_FORCE_RDNA2");
    if (!no_ext && ((rdna2 && !(forced && !strcmp(forced, "1"))) || (vx && !strcmp(vx, "1")))) {
        log("Vulkan executor (%s)", vx && !strcmp(vx, "1") ? "OSR_VK_EXEC=1" : "RX 6000");
        if (!gpu->init_vk(osr::u8::text(spv / L"osr_pack.spv"), [this](const char* s) { log("%s", s); }, e))
            throw std::runtime_error("Vulkan executor: " + e);
    }

    // common buffers: ingested inputs, output
    const uint64_t R = uint64_t(mw) * mh;
    const uint64_t RM = (flags & OSR_CREATE_MV_LOW_RES) ? R : uint64_t(ow) * oh;   // motion vectors at render or output size
    mk("color", R * 8), mk("depth", R * 4), mk("mv", RM * 8), mk("expo", 256);
    mk("out", uint64_t(opitch) * oh * 8);
    prm = gpu->create_upload(uint64_t(D3dGpu::kSlots) * kSlotBytes);
    rgba16f_uav_ok = probe_typed_uav_store(dev, DXGI_FORMAT_R16G16B16A16_FLOAT);
    rgb9e5_uav_ok = probe_typed_uav_store(dev, DXGI_FORMAT_R9G9B9E5_SHAREDEXP);
    if (!gpu->vk() && model->views(flags)) {   // inputs and output through views of the game's textures, the copies as the reserve
        std::string why, swhy;
        if (const char* ev = getenv("OSR_DIRECT"); ev && !strcmp(ev, "0")) {
            why = "turned off (OSR_DIRECT=0)";
            swhy = why;
        } else if (gpu->init_views(why)) {
            // Indexed strictly by adapter LUID; invalidated on device recreation or driver/shader identity change.
            struct ViewCacheEntry {
                uint64_t dev_token = 0;
                std::wstring driver_cache;
                std::wstring spv_dir;
                std::string verdict;
                std::string sampler_verdict;
            };
            static std::mutex vm;
            static std::map<uint64_t, ViewCacheEntry> verdicts;
            const uint64_t key = luid_to_u64(dev->GetAdapterLuid());
            const uint64_t dev_tok = device_identity_token(dev);
            const std::wstring drv_key = gpu->cache_dir();
            const std::wstring spv_key = spv.wstring();
            std::lock_guard<std::mutex> g(vm);
            auto it = verdicts.find(key);
            if (dev_tok != 0 && it != verdicts.end() && it->second.dev_token == dev_tok &&
                it->second.driver_cache == drv_key && it->second.spv_dir == spv_key) {
                why = it->second.verdict;
                swhy = it->second.sampler_verdict;
            } else {
                why = check_views();
                swhy = why.empty() ? check_sampler_views() : why;
                if (dev_tok != 0) verdicts[key] = ViewCacheEntry{dev_tok, drv_key, spv_key, why, swhy};
                else verdicts.erase(key);
            }
        } else {
            swhy = why;
        }
        views_ok = why.empty();
        tex_hist_ok = views_ok && swhy.empty();
        if (views_ok)
            log("%s (check passed, typed UAV: RGBA16F=%d R9G9B9E5=%d, hw_sampler=%s)",
                model->views_in(flags) ? "views: colour / depth / motion read from the game's textures, output stored into it"
                                       : "views: output stored into the game's texture",
                int(rgba16f_uav_ok), int(rgb9e5_uav_ok), tex_hist_ok ? "ok" : swhy.c_str());
        else log("views: copies (%s)", why.c_str());
    }
    model->create(*this, ci.dlss_path);
    for (const char* n : {"osr_ingest", "osr_pack"}) K(n);
    auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    info.size = sizeof info;
    info.state = OSR_STATE_READY;
    info.preset = ci.preset;
    info.backend = OSR_BACKEND_D3D12;
    info.network_width = nw, info.network_height = nh;
    snprintf(info.message, sizeof info.message, "ready on %s (%s, preset %s)%s", gpu_name.c_str(), gpu->vk() ? "D3D12 + Vulkan" : "D3D12", pname,
             weights_by_content ? ", weights found by content (other build of 310.9.16)" : "");
    log("ready: %s, network %ux%u, pipelines %u cached / %u built%s, upload_submits=%u, %.0f ms", gpu_name.c_str(), nw, nh, gpu->cache_hits(), gpu->cache_misses(),
        vkc ? "" : ", no Vulkan device", gpu->upload_submits(), ms);
}

void OsrContext::ingest(const OsrTexture& t, const char* raw, const char* dst, int mode, uint32_t w, uint32_t h, float scale) {
    auto* tex = static_cast<ID3D12Resource*>(t.resource);
    Fmt f = F_NONE;
    if (tex) {
        D3D12_RESOURCE_DESC d = tex->GetDesc();
        f = fmt_of(d.Format);
        if (f == F_NONE) throw std::invalid_argument("input texture format " + std::to_string(int(d.Format)) + " not supported");
        const uint32_t pitch = pitch_of(w, f);
        // rows without padding in a format the models read as is (colour f16 RGBA, depth f32, motion f32 RG): the copy
        // goes straight into the model's buffer, no conversion pass
        if ((mode == 0 && f == F_RGBA16F && pitch == w * 8) || (mode == 1 && f == F_R32F && pitch == w * 4) ||
            (mode == 2 && f == F_RG32F && pitch == w * 8)) {
            gpu->copy_texture_to_buffer(tex, t.state, B(dst), 0, pitch, w, h, t.x, t.y);
            return;
        }
        // sized for the largest render size at once: dynamic resolution never reallocates in the middle of a game.
        // Motion vectors at output size (MVLowRes off) come in at ow x oh, past the render maximum
        const uint32_t xw = mode == 3 ? w : std::max(w, mw), xh = mode == 3 ? h : std::max(h, mh);
        ensure(raw, uint64_t(pitch_of(xw, f)) * xh);
        const Buffer& br = B(raw);
        const Buffer& bd = B(dst);
        gpu->copy_texture_to_buffer(tex, t.state, br, 0, pitch, w, h, t.x, t.y);
        ID3D12Resource* r_in[1] = {static_cast<ID3D12Resource*>(br.res)};
        ID3D12Resource* r_out[1] = {static_cast<ID3D12Resource*>(bd.res)};
        const PC pc = PC().a(br).a(bd).u(pitch).i(int(w)).i(int(h)).i(mode).i(int(f) | fmt_bits(d.Format)).i(1).f(scale);
        gpu->dispatch_tracked(K("osr_ingest"), pc.b, pc.n, gdiv(w, 16), gdiv(h, 16), 1, r_in, 1, r_out, 1);
    } else {   // exposure absent
        const Buffer& bd = B(dst);
        ID3D12Resource* r_out[1] = {static_cast<ID3D12Resource*>(bd.res)};
        const PC pc = PC().a(bd).a(bd).u(0).i(1).i(1).i(mode).i(0).i(0).f(scale);
        gpu->dispatch_tracked(K("osr_ingest"), pc.b, pc.n, 1, 1, 1, nullptr, 0, r_out, 1);
    }
}

// The views path on known data, on the own list: an rgba16f texture (finite halves, denormals first), an r32f one
// (denormals, negative zero), an rg16f one and an rgba16f motion one (the rg16f values in .xy, NaN / inf / denormals
// in .zw) read by osr_vcheck_v through views 0..3, view 0 stored into an rgba16f UAV; every value must come out with
// the bits the copy path gives the kernels. Empty when it does.
std::string OsrContext::check_views() {
    constexpr UINT W = 16, H = 4, N = W * H;
    auto h2f = [](uint16_t x) {
        uint32_t s = (x & 0x8000u) << 16, e = (x >> 10) & 31, m = x & 1023, u;
        if (e) u = s | ((e + 112u) << 23) | (m << 13);
        else if (!m) u = s;
        else {
            float v = std::ldexp(float(m), -24);
            memcpy(&u, &v, 4);
            u |= s;
        }
        return u;
    };
    std::vector<uint16_t> col(N * 4), mvh(N * 2), mv4(N * 4);
    std::vector<uint32_t> dep(N);
    for (uint32_t i = 0; i < N * 4; ++i) {
        uint16_t h = uint16_t(i * 2654435761u >> 7);
        if ((h & 0x7c00) == 0x7c00) h &= 0xbfff;   // no inf / NaN
        col[i] = i < 8 ? uint16_t(i + 1) : h;
        if (i < N * 2) mvh[i] = uint16_t(h ^ 0x3c00);
    }
    const uint16_t zw[6] = {0x7e00, 0x7c00, 0xfc00, 0x0001, 0x8000, 0x7bff};
    for (uint32_t i = 0; i < N; ++i)
        mv4[i * 4] = mvh[i * 2], mv4[i * 4 + 1] = mvh[i * 2 + 1], mv4[i * 4 + 2] = zw[i % 6], mv4[i * 4 + 3] = zw[(i + 3) % 6];
    for (uint32_t i = 0; i < N; ++i) dep[i] = i < 4 ? i + 1 : i == 4 ? 0x80000000u : (i * 2654435761u) & 0xbf7fffffu;
    ID3D12Device* dev = gpu->d3d();
    std::vector<ID3D12Resource*> own;
    auto res = [&](const D3D12_RESOURCE_DESC& rd, D3D12_HEAP_TYPE t, D3D12_RESOURCE_STATES st) {
        D3D12_HEAP_PROPERTIES hp{t};
        ID3D12Resource* r = nullptr;
        if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&r)))) throw std::runtime_error("check resource");
        own.push_back(r);
        return r;
    };
    auto tex = [&](DXGI_FORMAT f, bool uav) {
        return res({D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, W, H, 1, 1, f, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE},
                   D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
    };
    auto buf = [&](UINT64 n, D3D12_HEAP_TYPE t) {
        return res({D3D12_RESOURCE_DIMENSION_BUFFER, 0, n, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR},
                   t, t == D3D12_HEAP_TYPE_UPLOAD ? D3D12_RESOURCE_STATE_GENERIC_READ : D3D12_RESOURCE_STATE_COPY_DEST);
    };
    Buffer got = gpu->create(N * 9 * 4);
    std::string why;
    try {
        const DXGI_FORMAT fm[5] = {DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R16G16_FLOAT, DXGI_FORMAT_R16G16B16A16_FLOAT,
                                   DXGI_FORMAT_R16G16B16A16_FLOAT};
        ID3D12Resource* t[5] = {tex(fm[0], false), tex(fm[1], false), tex(fm[2], false), tex(fm[3], false), tex(fm[4], true)};
        ID3D12Resource *up = buf(256 * H * 4, D3D12_HEAP_TYPE_UPLOAD), *rb = buf(256 * H, D3D12_HEAP_TYPE_READBACK);
        uint8_t* mp = nullptr;
        if (FAILED(up->Map(0, nullptr, reinterpret_cast<void**>(&mp)))) throw std::runtime_error("check map");
        for (UINT y = 0; y < H; ++y) {
            memcpy(mp + y * 256, col.data() + y * W * 4, W * 8);
            memcpy(mp + 256 * H + y * 256, dep.data() + y * W, W * 4);
            memcpy(mp + 512 * H + y * 256, mvh.data() + y * W * 2, W * 4);
            memcpy(mp + 768 * H + y * 256, mv4.data() + y * W * 4, W * 8);
        }
        up->Unmap(0, nullptr);
        K("osr_vcheck_v");   // a missing kernel throws here, not with the own list's lock held
        gpu->begin_own();
        ID3D12GraphicsCommandList* l = gpu->list();
        D3D12_RESOURCE_BARRIER bar[5];
        for (int i = 0; i < 4; ++i) {
            D3D12_TEXTURE_COPY_LOCATION to{t[i], D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}}, from{up, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
            from.PlacedFootprint = {UINT64(256 * H * i), {fm[i], W, H, 1, 256}};
            l->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        }
        for (int i = 0; i < 5; ++i) {
            bar[i] = {D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
            bar[i].Transition = {t[i], D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST,
                               i < 4 ? D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE : D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
            if (i < 4) gpu->srv(t[i], i, fm[i]);
        }
        l->ResourceBarrier(5, bar);
        gpu->uav(t[4], kViewSrvs, fm[4]);
        run("osr_vcheck_v", 1, 1, PC().a(got).i(int(W)));
        gpu->barrier();
        bar[4].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS, bar[4].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        l->ResourceBarrier(1, &bar[4]);
        D3D12_TEXTURE_COPY_LOCATION to{rb, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}}, from{t[4], D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
        to.PlacedFootprint = {0, {fm[4], W, H, 1, 256}};
        l->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        gpu->submit_own();
        std::vector<uint32_t> g(N * 9);
        gpu->download(got, g.data(), N * 9 * 4);
        std::vector<uint16_t> st(N * 4);
        if (FAILED(rb->Map(0, nullptr, reinterpret_cast<void**>(&mp)))) throw std::runtime_error("check map");
        for (UINT y = 0; y < H; ++y) memcpy(st.data() + y * W * 4, mp + y * 256, W * 8);
        rb->Unmap(0, nullptr);
        for (uint32_t i = 0; i < N && why.empty(); ++i) {
            for (int c = 0; c < 4; ++c)
                if (g[i * 9 + c] != h2f(col[i * 4 + c])) why = "an rgba16f texel read through the view differs from its value";
            if (g[i * 9 + 4] != dep[i]) why = "an r32f texel read through the view differs from its bits";
            for (int c = 0; c < 2; ++c) {
                if (g[i * 9 + 5 + c] != h2f(mvh[i * 2 + c])) why = "an rg16f texel read through the view differs from its value";
                if (g[i * 9 + 7 + c] != h2f(mvh[i * 2 + c])) why = "an rgba16f motion texel read through the view differs from its value";
            }
        }
        if (why.empty() && st != col) why = "an rgba16f store through the UAV changed the bits";
    } catch (const std::exception& e) {
        why = e.what();
    }
    gpu->destroy(got);
    for (auto* r : own) r->Release();   // the own queue is idle
    return why;
}

// T2-a create-time probe of the Texture2D + hardware immutable linear sampler path (osr_scheck_tv.comp):
// verifies sub-pixel textureLod() bilinear interpolation AND typed UAV imageStore() on RGBA16F, R10G10B10A2_UNORM,
// and R16G16_FLOAT (slots SRV 3..5, UAV 17..19). Returns empty string on pass, or a diagnostic reason on fallback.
std::string OsrContext::check_sampler_views() {
    constexpr UINT W = 8, H = 4, N = W * H;
    ID3D12Device* dev = gpu->d3d();
    if (!rgba16f_uav_ok || !probe_typed_uav_store(dev, DXGI_FORMAT_R10G10B10A2_UNORM) ||
        !probe_typed_uav_store(dev, DXGI_FORMAT_R16G16_FLOAT))
        return "typed UAV store unsupported for RGBA16F/R10G10B10A2/RG16F";

    auto f2h = [](float f) -> uint16_t {
        uint32_t x;
        memcpy(&x, &f, 4);
        const uint32_t s = (x >> 16) & 0x8000u;
        const int e = int((x >> 23) & 0xffu) - 127 + 15;
        const uint32_t m = x & 0x7fffffu;
        if (e <= 0) return uint16_t(s);
        if (e >= 31) return uint16_t(s | 0x7c00u);
        return uint16_t(s | (uint32_t(e) << 10) | ((m + 0x1000u) >> 13));
    };
    auto h2f = osr::half_to_float;

    std::vector<uint16_t> ih_in(N * 4), mv_in(N * 2);
    std::vector<uint32_t> dsh_in(N);
    std::vector<float> ih_f(N * 4), dsh_f(N * 4), mv_f(N * 2);
    for (UINT y = 0; y < H; ++y) {
        for (UINT x = 0; x < W; ++x) {
            const UINT i = y * W + x;
            const float r = -0.5f + 0.25f * float(x) + 0.125f * float(y);
            const float g = 0.1f + 0.15f * float(x) - 0.2f * float(y);
            const float b = 0.05f * float(x * y) + 0.2f;
            ih_in[i * 4 + 0] = f2h(r), ih_in[i * 4 + 1] = f2h(g), ih_in[i * 4 + 2] = f2h(b), ih_in[i * 4 + 3] = f2h(0.0f);
            for (int c = 0; c < 4; ++c) ih_f[i * 4 + c] = h2f(ih_in[i * 4 + c]);

            const uint32_t dr = std::min(1023u, 64u + x * 120u + y * 20u);
            const uint32_t dg = std::min(1023u, 900u - x * 90u + y * 30u);
            const uint32_t db = std::min(1023u, 100u + x * 40u + y * 180u);
            dsh_in[i] = dr | (dg << 10) | (db << 20);
            dsh_f[i * 4 + 0] = float(dr) / 1023.0f;
            dsh_f[i * 4 + 1] = float(dg) / 1023.0f;
            dsh_f[i * 4 + 2] = float(db) / 1023.0f;
            dsh_f[i * 4 + 3] = 0.0f;

            const float mx = -3.0f + 0.75f * float(x) + 0.25f * float(y);
            const float my = 2.5f - 0.5f * float(x) - 0.75f * float(y);
            mv_in[i * 2 + 0] = f2h(mx), mv_in[i * 2 + 1] = f2h(my);
            mv_f[i * 2 + 0] = h2f(mv_in[i * 2 + 0]), mv_f[i * 2 + 1] = h2f(mv_in[i * 2 + 1]);
        }
    }

    const DXGI_FORMAT fm[3] = {DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R16G16_FLOAT};
    const UINT bpp_t[3] = {8, 4, 4};
    std::vector<ID3D12Resource*> own;
    Buffer got;
    std::string why;
    try {
        auto mk_tex = [&](DXGI_FORMAT f, bool uav_fl) {
            D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
            D3D12_RESOURCE_DESC d{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, W, H, 1, 1, f, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN,
                                  uav_fl ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE};
            ID3D12Resource* r = nullptr;
            if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d,
                                                    uav_fl ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_RESOURCE_STATE_COPY_DEST,
                                                    nullptr, IID_PPV_ARGS(&r))))
                throw std::runtime_error("scheck texture");
            own.push_back(r);
            return r;
        };
        auto mk_buf = [&](uint64_t sz, D3D12_HEAP_TYPE h, D3D12_RESOURCE_STATES st) {
            D3D12_HEAP_PROPERTIES hp{h};
            D3D12_RESOURCE_DESC d{D3D12_RESOURCE_DIMENSION_BUFFER, 0, sz, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
            ID3D12Resource* r = nullptr;
            if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, st, nullptr, IID_PPV_ARGS(&r))))
                throw std::runtime_error("scheck buffer");
            own.push_back(r);
            return r;
        };
        ID3D12Resource* src_t[3] = {mk_tex(fm[0], false), mk_tex(fm[1], false), mk_tex(fm[2], false)};
        ID3D12Resource* dst_t[3] = {mk_tex(fm[0], true), mk_tex(fm[1], true), mk_tex(fm[2], true)};
        ID3D12Resource* up = mk_buf(256 * H * 3, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        ID3D12Resource* rb = mk_buf(256 * H * 3, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        got = gpu->create(uint64_t(N) * 10 * sizeof(float));

        uint8_t* mp = nullptr;
        if (FAILED(up->Map(0, nullptr, reinterpret_cast<void**>(&mp)))) throw std::runtime_error("scheck up map");
        const void* src_p[3] = {ih_in.data(), dsh_in.data(), mv_in.data()};
        for (int i = 0; i < 3; ++i)
            for (UINT y = 0; y < H; ++y)
                memcpy(mp + 256 * H * i + y * 256, static_cast<const uint8_t*>(src_p[i]) + y * W * bpp_t[i], W * bpp_t[i]);
        up->Unmap(0, nullptr);

        K("osr_scheck_tv");   // load/compile outside own list lock
        gpu->begin_own();
        ID3D12GraphicsCommandList* l = gpu->list();
        for (int i = 0; i < 3; ++i) {
            D3D12_TEXTURE_COPY_LOCATION to{src_t[i], D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
            D3D12_TEXTURE_COPY_LOCATION from{up, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
            from.PlacedFootprint = {UINT64(256 * H * i), {fm[i], W, H, 1, 256}};
            l->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        }
        D3D12_RESOURCE_BARRIER bar[3];
        for (int i = 0; i < 3; ++i) {
            bar[i] = {D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
            bar[i].Transition = {src_t[i], D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST,
                                 D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE};
            gpu->srv(src_t[i], uint32_t(3 + i), fm[i]);
            gpu->uav(dst_t[i], uint32_t(kViewSrvs + 1 + i), fm[i]);
        }
        l->ResourceBarrier(3, bar);
        run("osr_scheck_tv", 1, 1, PC().a(got).i(int(W)).i(int(H)));
        gpu->barrier();
        for (int i = 0; i < 3; ++i) {
            bar[i].Transition = {dst_t[i], D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                 D3D12_RESOURCE_STATE_COPY_SOURCE};
        }
        l->ResourceBarrier(3, bar);
        for (int i = 0; i < 3; ++i) {
            D3D12_TEXTURE_COPY_LOCATION to{rb, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
            to.PlacedFootprint = {UINT64(256 * H * i), {fm[i], W, H, 1, 256}};
            D3D12_TEXTURE_COPY_LOCATION from{dst_t[i], D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
            l->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        }
        gpu->submit_own();

        std::vector<float> g(N * 10);
        gpu->download(got, g.data(), N * 10 * sizeof(float));
        if (FAILED(rb->Map(0, nullptr, reinterpret_cast<void**>(&mp)))) throw std::runtime_error("scheck rb map");

        auto bilerp = [&](const std::vector<float>& arr, int stride, int ch, UINT qx, UINT qy) -> float {
            // uv = (q + (0.75, 1.25)) / (W, H) -> texel coord p = uv * (W, H) - 0.5 = (qx + 0.25, qy + 0.75)
            const float px = float(qx) + 0.25f, py = float(qy) + 0.75f;
            const int x0 = std::clamp(int(std::floor(px)), 0, int(W) - 1);
            const int y0 = std::clamp(int(std::floor(py)), 0, int(H) - 1);
            const int x1 = std::clamp(x0 + 1, 0, int(W) - 1);
            const int y1 = std::clamp(y0 + 1, 0, int(H) - 1);
            const float fx = px - std::floor(px), fy = py - std::floor(py);
            const float v00 = arr[(y0 * W + x0) * stride + ch];
            const float v10 = arr[(y0 * W + x1) * stride + ch];
            const float v01 = arr[(y1 * W + x0) * stride + ch];
            const float v11 = arr[(y1 * W + x1) * stride + ch];
            return (v00 * (1.0f - fx) + v10 * fx) * (1.0f - fy) + (v01 * (1.0f - fx) + v11 * fx) * fy;
        };

        float max_s_err = 0.0f, max_u_err = 0.0f;
        for (UINT y = 0; y < H && why.empty(); ++y) {
            for (UINT x = 0; x < W && why.empty(); ++x) {
                const UINT i = y * W + x;
                for (int c = 0; c < 4 && why.empty(); ++c) {
                    if (!accum_finite_abs_err(max_s_err, g[i * 10 + c], bilerp(ih_f, 4, c, x, y)) ||
                        !accum_finite_abs_err(max_s_err, g[i * 10 + 4 + c], bilerp(dsh_f, 4, c, x, y))) {
                        why = "HW linear sampler returned non-finite value";
                    }
                }
                for (int c = 0; c < 2 && why.empty(); ++c) {
                    if (!accum_finite_abs_err(max_s_err, g[i * 10 + 8 + c], bilerp(mv_f, 2, c, x, y))) {
                        why = "HW linear sampler returned non-finite value";
                    }
                }
                if (!why.empty()) break;
                // Verify UAV stores round-trip (reject any non-finite readback value immediately)
                uint16_t u_ih[4];
                memcpy(u_ih, mp + 0 * 256 * H + y * 256 + x * 8, 8);
                for (int c = 0; c < 4 && why.empty(); ++c) {
                    if (!accum_finite_abs_err(max_u_err, h2f(u_ih[c]), g[i * 10 + c]))
                        why = "Texture2D typed UAV readback returned non-finite value";
                }
                uint32_t u_dsh = 0;
                memcpy(&u_dsh, mp + 1 * 256 * H + y * 256 + x * 4, 4);
                for (int c = 0; c < 3 && why.empty(); ++c) {
                    if (!accum_finite_abs_err(max_u_err, float((u_dsh >> (10 * c)) & 1023u) / 1023.0f, g[i * 10 + 4 + c]))
                        why = "Texture2D typed UAV readback returned non-finite value";
                }
                uint16_t u_mv[2];
                memcpy(u_mv, mp + 2 * 256 * H + y * 256 + x * 4, 4);
                for (int c = 0; c < 2 && why.empty(); ++c) {
                    if (!accum_finite_abs_err(max_u_err, h2f(u_mv[c]), g[i * 10 + 8 + c]))
                        why = "Texture2D typed UAV readback returned non-finite value";
                }
            }
        }
        rb->Unmap(0, nullptr);
        if (why.empty()) {
            if (!std::isfinite(max_s_err) || max_s_err > 1e-3f)
                why = "HW linear sampler error " + std::to_string(max_s_err) + " > 1e-3";
            else if (!std::isfinite(max_u_err) || max_u_err > 2.5e-3f)
                why = "Texture2D typed UAV store error " + std::to_string(max_u_err) + " > 2.5e-3";
        }
    } catch (const std::exception& e) {
        why = e.what();
    }
    gpu->destroy(got);
    for (auto* r : own) r->Release();
    return why;
}

// DXGI format of the view a model's *_v kernel reads input `kind` (0 colour, 1 depth, 2 motion) through, or UNKNOWN
// when its texel fetch might not give the value the copy path gives (unorm, sRGB, D24, R16 and f32 colour, which
// the copy path rounds to f16, stay on the copies)
static DXGI_FORMAT view_format(DXGI_FORMAT f, int kind) {
    switch (kind) {
    case 0:
        if (f == DXGI_FORMAT_R16G16B16A16_FLOAT || f == DXGI_FORMAT_R16G16B16A16_TYPELESS) return DXGI_FORMAT_R16G16B16A16_FLOAT;
        if (f == DXGI_FORMAT_R11G11B10_FLOAT || f == DXGI_FORMAT_R9G9B9E5_SHAREDEXP) return f;
        break;
    case 1:
        if (f == DXGI_FORMAT_R32_FLOAT || f == DXGI_FORMAT_R32_TYPELESS || f == DXGI_FORMAT_D32_FLOAT) return DXGI_FORMAT_R32_FLOAT;
        if (f == DXGI_FORMAT_R32G8X24_TYPELESS || f == DXGI_FORMAT_D32_FLOAT_S8X24_UINT || f == DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS)
            return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
        if (f == DXGI_FORMAT_R16_FLOAT) return f;
        break;
    default:   // the kernels take .xy of the fetch, so the blue / alpha a game leaves in rgba16f motion never reach them
        if (f == DXGI_FORMAT_R16G16_FLOAT || f == DXGI_FORMAT_R16G16_TYPELESS) return DXGI_FORMAT_R16G16_FLOAT;
        if (f == DXGI_FORMAT_R16G16B16A16_FLOAT || f == DXGI_FORMAT_R16G16B16A16_TYPELESS) return DXGI_FORMAT_R16G16B16A16_FLOAT;
        if (f == DXGI_FORMAT_R32G32_FLOAT || f == DXGI_FORMAT_R32G32_TYPELESS) return DXGI_FORMAT_R32G32_FLOAT;
    }
    return DXGI_FORMAT_UNKNOWN;
}

static DXGI_FORMAT direct_uav_format(DXGI_FORMAT f) {
    switch (f) {
    case DXGI_FORMAT_R16G16B16A16_FLOAT:
    case DXGI_FORMAT_R16G16B16A16_TYPELESS: return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case DXGI_FORMAT_R9G9B9E5_SHAREDEXP: return DXGI_FORMAT_R9G9B9E5_SHAREDEXP;
    default: return DXGI_FORMAT_UNKNOWN;
    }
}

static bool valid_uav_transition_state(uint32_t st) {
    constexpr uint32_t kForbidden = D3D12_RESOURCE_STATE_DEPTH_WRITE | D3D12_RESOURCE_STATE_DEPTH_READ |
                                    D3D12_RESOURCE_STATE_STREAM_OUT | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT |
                                    D3D12_RESOURCE_STATE_INDEX_BUFFER | D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER;
    return (st & kForbidden) == 0;
}

// This frame's views: all inputs the model reads must have one (else everything goes through the copies); the output
// is stored in place when the device supports TYPED_UNORDERED_ACCESS_VIEW | UAV_TYPED_STORE for its format and the
// resource allows UAV on a single 2D subresource in a valid transitionable state with no input alias.
uint32_t OsrContext::plan_views(const OsrFrame& fr, D3D12_RESOURCE_BARRIER* back) {
    direct_in = direct_out = false;
    if (!views_ok) return 0;
    bool vin = model->views_in(flags);
    const OsrTexture* in[3] = {&fr.color, model->needs_depth(flags) ? &fr.depth : nullptr, &fr.motion};
    DXGI_FORMAT vf[3] = {};
    for (int i = 0; i < 3 && vin; ++i) {
        if (!in[i]) continue;
        auto* r = static_cast<ID3D12Resource*>(in[i]->resource);
        const D3D12_RESOURCE_DESC d = r->GetDesc();
        if (d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.SampleDesc.Count != 1 || (d.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) ||
            !(vf[i] = view_format(d.Format, i))) {
            if (!model->views_out_alone()) return 0;
            vin = false;
        }
    }
    if (!vin) in[0] = in[1] = in[2] = nullptr;
    D3D12_RESOURCE_BARRIER to[4];
    uint32_t count = 0;
    auto move = [&](ID3D12Resource* r, uint32_t st, D3D12_RESOURCE_STATES want) {
        for (uint32_t i = 0; i < count; ++i)
            if (to[i].Transition.pResource == r) return;
        D3D12_RESOURCE_BARRIER x{D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
        x.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATES(st), want};
        to[count] = x;
        std::swap(x.Transition.StateBefore, x.Transition.StateAfter);
        back[count++] = x;
    };
    for (int i = 0; i < 3; ++i) {
        if (!in[i]) continue;
        auto* r = static_cast<ID3D12Resource*>(in[i]->resource);
        gpu->srv(r, uint32_t(i), vf[i]);
        if (!(in[i]->state & D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)) move(r, in[i]->state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }
    direct_in = vin;
    auto* out = static_cast<ID3D12Resource*>(fr.output.resource);
    const D3D12_RESOURCE_DESC od = out->GetDesc();
    const DXGI_FORMAT uav_fmt = direct_uav_format(od.Format);
    const bool fmt_uav_ok = (uav_fmt == DXGI_FORMAT_R16G16B16A16_FLOAT && rgba16f_uav_ok) ||
                            (uav_fmt == DXGI_FORMAT_R9G9B9E5_SHAREDEXP && rgb9e5_uav_ok);
    bool out_alias = false;
    if (direct_in) {
        for (int i = 0; i < 3; ++i)
            if (in[i] && in[i]->resource == out) out_alias = true;
    }
    if (fmt_uav_ok && !out_alias && valid_uav_transition_state(fr.output.state) &&
        od.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && od.SampleDesc.Count == 1 &&
        od.MipLevels == 1 && od.DepthOrArraySize == 1 &&
        (od.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)) {
        gpu->uav(out, kViewSrvs, uav_fmt);
        if (fr.output.state != D3D12_RESOURCE_STATE_UNORDERED_ACCESS) move(out, fr.output.state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        direct_out = true;
    }
    if (count) gpu->list()->ResourceBarrier(count, to);
    return count;
}

void OsrContext::evaluate(const OsrFrame& fr, ID3D12GraphicsCommandList* cl) {
    const uint32_t rw = fr.render_width, rh = fr.render_height;
    if (!rw || !rh || rw > mw || rh > mh) throw std::invalid_argument("render size outside the context maximum");
    const bool depth = fr.depth.resource || !model->needs_depth(flags);   // the K with MV at output size does not read it
    if (!fr.color.resource || !depth || !fr.motion.resource || !fr.output.resource)
        throw std::invalid_argument("colour, depth, motion and output textures are required");
    auto* out_tex = static_cast<ID3D12Resource*>(fr.output.resource);
    const Fmt fo = fmt_of(out_tex->GetDesc().Format);
    if (fo != F_RGBA16F && fo != F_R11G11B10F && fo != F_RGB9E5 && fo != F_RGBA32F && fo != F_RGBA8 && fo != F_BGRA8 && fo != F_RGB10A2)
        throw std::invalid_argument("output format " + std::to_string(int(out_tex->GetDesc().Format)) + " not supported");
    // a box past its texture (wrong MVLowRes flag, sub-rect outside) fails the frame: the copies would read or write
    // past the resource and the views would read zeros
    const bool mvlo = flags & OSR_CREATE_MV_LOW_RES;
    for (auto [t, name, w, h] : {std::tuple{&fr.color, "colour", rw, rh}, std::tuple{&fr.depth, "depth", rw, rh},
                                 std::tuple{&fr.motion, "motion", mvlo ? rw : ow, mvlo ? rh : oh}, std::tuple{&fr.exposure, "exposure", 1u, 1u},
                                 std::tuple{&fr.output, "output", ow, oh}}) {
        if (!t->resource) continue;
        const D3D12_RESOURCE_DESC d = static_cast<ID3D12Resource*>(t->resource)->GetDesc();
        // an input format the ingest does not read would fail the frame after the views' state moves were recorded
        if (t != &fr.output && (t != &fr.depth || model->needs_depth(flags)) && fmt_of(d.Format) == F_NONE)
            throw std::invalid_argument(std::string(name) + " texture format " + std::to_string(int(d.Format)) + " not supported");
        if (uint64_t(t->x) + w > d.Width || uint64_t(t->y) + h > d.Height)
            throw std::invalid_argument(std::string(name) + ": " + std::to_string(w) + "x" + std::to_string(h) + " at " + std::to_string(t->x) + "," +
                                        std::to_string(t->y) + " does not fit the " + std::to_string(d.Width) + "x" + std::to_string(d.Height) + " texture");
    }
    const bool reset = (fr.flags & OSR_FRAME_RESET) || frames == 0;
    const uint32_t slot = uint32_t(frames % D3dGpu::kSlots);

    // timings of the frame recorded kSlots - 1 ago (resolved into its slot by then)
    if (frames >= D3dGpu::kSlots - 1) {
        std::array<uint64_t, 5> ts{};
        if (gpu->read_stamps(uint32_t((frames + 1) % D3dGpu::kSlots), ts)) {
            const double f = 1000.0 / double(gpu->timestamp_frequency());
            const double tot = double(ts[4] - ts[0]) * f;
            info.gpu_ms_last = float(tot);
            ms_sum += tot, ++ms_n;
            for (int i = 0; i < 4; ++i) parts_sum[i] += double(ts[i + 1] - ts[i]) * f;
            info.gpu_ms_average = float(ms_sum / ms_n);
            for (int i = 0; i < 4; ++i) info.gpu_ms_parts[i] = float(parts_sum[i] / ms_n);
            if (ms_n == 120 || ms_n % 600 == 0)
                log("gpu %.3f ms per frame (copies + conversion %.3f, input %.3f, network %.3f, output %.3f), %u frames", info.gpu_ms_average,
                    info.gpu_ms_parts[0], info.gpu_ms_parts[1], info.gpu_ms_parts[2], info.gpu_ms_parts[3], ms_n);
        }
    }

    // the Vulkan executor cuts the list at the hand-over: a list whose state is not known yet (reset before the hooks
    // were in) passes this frame through, its output not written
    if (std::string why; !gpu->can_cut(cl, why)) {
        if (++skipped <= 8 || !(skipped & (skipped - 1))) log("frame %llu skipped, output not written (%llu so far): %s", (unsigned long long)frames, (unsigned long long)skipped, why.c_str());
        return;
    }
    model->stats(*this);
    gpu->bind(cl, slot);
    D3D12_RESOURCE_BARRIER back[4];
    uint32_t back_count = 0;
    try {
        gpu->stamp();
        back_count = plan_views(fr, back);
        if (const int path = views_ok ? 1 + int(direct_in) + 2 * int(direct_out) : 0; path != last_path) {
            if (views_ok) log("frame %llu: inputs %s, output %s", (unsigned long long)frames, direct_in ? "through views" : "copied",
                              direct_out ? "stored in place" : "copied");
            last_path = path;
        }
        if (!direct_in) {
            ingest(fr.color, "raw_color", "color", 0, rw, rh);
            if (fr.depth.resource) ingest(fr.depth, "raw_depth", "depth", 1, rw, rh);
            if (flags & OSR_CREATE_MV_LOW_RES) ingest(fr.motion, "raw_mv", "mv", 2, rw, rh);
            else ingest(fr.motion, "raw_mv", "mv", 2, ow, oh);
        }
        if (model->needs_host_exposure()) {
            const float pre = fr.pre_exposure != 0 ? fr.pre_exposure : 1.0f, es = fr.exposure_scale != 0 ? fr.exposure_scale : 1.0f;
            ingest(fr.exposure, "raw_expo", "expo", 3, 1, 1, es / pre);
        }
        gpu->stamp();
        ofmt = fo, out_packed = false;
        raw_out_addr = 0;
        raw_out_res = nullptr;
        if (!direct_out && fo != F_RGBA16F) {
            ensure("raw_out", uint64_t(pitch_of(ow, fo)) * oh);
            const Buffer& bro = B("raw_out");
            raw_out_addr = bro.addr;
            raw_out_res = static_cast<ID3D12Resource*>(bro.res);
        }
        model->evaluate(*this, fr, reset, slot);   // two stamps inside (after its input stage, after its network)
        const uint32_t pitch = pitch_of(ow, fo);
        if (!direct_out && fo != F_RGBA16F && !out_packed) {
            const Buffer& bo = B("out");
            const Buffer& bro = B("raw_out");
            ID3D12Resource* r_in[1] = {static_cast<ID3D12Resource*>(bo.res)};
            ID3D12Resource* r_out[1] = {static_cast<ID3D12Resource*>(bro.res)};
            const PC pc = PC().a(bo).a(bro).u(pitch).i(int(ow)).i(int(oh)).i(int(opitch)).i(int(fo));
            gpu->dispatch_tracked(K("osr_pack"), pc.b, pc.n, gdiv(ow, 16), gdiv(oh, 16), 1, r_in, 1, r_out, 1);
        }

        gpu->handover();   // Vulkan executor: the kernels end here, the rest of the list runs after them
        if (direct_out) {
            gpu->barrier();   // the stores done before the game's next use, whatever its state
        } else if (fo == F_RGBA16F) {
            gpu->copy_buffer_to_texture(B("out"), opitch * 8, out_tex, fr.output.state, ow, oh, fr.output.x, fr.output.y);
        } else {
            gpu->copy_buffer_to_texture(B("raw_out"), pitch, out_tex, fr.output.state, ow, oh, fr.output.x, fr.output.y);
        }
    } catch (...) {   // the game's list gets its textures' states back before the error goes out
        if (back_count) cl->ResourceBarrier(back_count, back);
        gpu->unbind();
        throw;
    }
    if (back_count) cl->ResourceBarrier(back_count, back);
    gpu->stamp();
    gpu->unbind();
    ++frames;
    info.frames = uint32_t(frames);
}

}  // namespace osr
// ---- C API

namespace {

template <class F> int32_t guarded(OsrContext* c, F&& f) {
    try {
        f();
        return OSR_OK;
    } catch (const std::invalid_argument& e) {
        if (c) c->log("error: %s", e.what());
        set_err(e.what());
        return OSR_INVALID_ARGUMENT;
    } catch (const std::exception& e) {
        if (c) c->log("error: %s", e.what());
        set_err(e.what());
        if (c) {
            c->info.state = OSR_STATE_FAILED;
            snprintf(c->info.message, sizeof c->info.message, "%s", e.what());
        }
        return strstr(e.what(), "removed") ? OSR_DEVICE_LOST : OSR_FAILED;
    }
}

int32_t api_check(const void* luid, const wchar_t* dlss) {
    return guarded(nullptr, [&] {
        // a warm ELF cache answers without a Vulkan device (the cached osr_pack ELF carries the gfx target)
        const AdapterInfo ad = adapter_info(luid, default_cache());
        if (ad.ok && ad.vendor != 0x1002) throw std::invalid_argument("GPU " + ad.name + " is not an AMD Radeon");
        const fs::path spv_base = resolve_spv_dir(module_dir());
        const std::string pack = osr::u8::text(spv_base / L"osr_pack.spv");
        const bool wine = GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "wine_get_version") != nullptr;
        if (!fs::exists(spv_base / L"osr_pack.spv")) throw std::invalid_argument("OpenSR shaders not installed: " + pack);
        if (!wine) {
            std::vector<uint8_t> elf = ad.ok ? cached_elf(ad.cache, pack, 32) : std::vector<uint8_t>();
            std::string name = ad.name;
            if (elf.empty()) {
                VkCompiler vc;
                std::string e;
                if (!vc.init(static_cast<const uint8_t*>(luid), e)) throw std::runtime_error("Vulkan: " + e);
                elf = vc.pipeline_elf(pack, 32);
                name = vc.name;
                if (ad.ok && !elf.empty()) store_elf(ad.cache, pack, 32, elf);
            }
            if (const int fam = gpu_family(elf, name); fam != 4) family_dir(spv_base, fam);
        }
        if (dlss && *dlss) {
            Blob b;
            std::string l;
            load_k_blob(dlss, b, l, default_cache());
        }
    });
}

int32_t api_create(const OsrCreateInfo* ci, void** ctx) {
    if (!ci || !ctx || ci->size < offsetof(OsrCreateInfo, options)) return set_err("bad OsrCreateInfo"), OSR_INVALID_ARGUMENT;
    auto c = std::make_unique<OsrContext>();
    int32_t r = guarded(c.get(), [&] { c->create(*ci); });
    if (r == OSR_OK) *ctx = c.release();
    return r;
}

int32_t api_destroy(void* ctx) {
    delete static_cast<OsrContext*>(ctx);
    return OSR_OK;
}

int32_t api_evaluate(void* ctx, const OsrFrame* fr, void* cl) {
    auto* c = static_cast<OsrContext*>(ctx);
    if (!c || !fr || !cl || fr->size < sizeof(OsrFrame)) return set_err("bad arguments"), OSR_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> l(c->m);
    return guarded(c, [&] { c->evaluate(*fr, static_cast<ID3D12GraphicsCommandList*>(cl)); });
}

int32_t api_info(void* ctx, OsrInfo* info) {
    auto* c = static_cast<OsrContext*>(ctx);
    if (!c || !info) return OSR_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> l(c->m);
    *info = c->info;
    return OSR_OK;
}

int32_t api_last_error(char* buf, uint32_t n) {
    std::lock_guard<std::mutex> l(g_err_m);
    if (buf && n) snprintf(buf, n, "%s", g_err.c_str());
    return OSR_OK;
}

}  // namespace

extern "C" OSR_EXPORT int32_t OsrGetApi(uint32_t abi, OsrApi* api) {
    if (abi != OSR_ABI_VERSION || !api) return OSR_UNSUPPORTED;
    api->abi_version = OSR_ABI_VERSION;
    api->Check = api_check;
    api->Create = api_create;
    api->Destroy = api_destroy;
    api->Evaluate = api_evaluate;
    api->GetInfo = api_info;
    api->GetLastError = api_last_error;
    return OSR_OK;
}
