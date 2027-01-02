// SPDX-License-Identifier: GPL-3.0-or-later
// OpenSR runtime: presets K (PaddedWindow, model_k.cpp) and L / M (RRLite, model_rrl.cpp) on the game's D3D12
// device, recorded into the game's command list: input copies + conversion (here), the model's kernels, output copy
// (here). docs/FASE4-K-RUNTIME.md, docs/FASE8-KLM-RUNTIME.md. The same on a Vulkan game's device and command buffer
// (Vulkan host, docs/FASE9-VULKAN.md): its device made through PrepareVkDevice (vk_host.cpp), the kernels on VkExec.
// Structure after OpenFG runtime/src/runtime.cpp (ours, commit d6d22ad).
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#include <shlobj.h>

#include "context.hpp"
#include "embed.hpp"
#include "fmt_x.hpp"
#include "selftest_mark.hpp"
#include "stack_guard.hpp"
#include "vk_host.hpp"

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
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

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
    default: return fmt_x(f);
    }
}
uint32_t bpp(Fmt f) {
    switch (f) {
    case F_RGBA16F: case F_RG32F: return 8;
    case F_R16F: case F_R16: return 2;
    case F_RGBA32F: return 16;
    default: return f >= F_X ? fmt_x(f)->bytes : 4;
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
// the same for a Vulkan image's format (the views a game gives NGX); bits as fmt_bits
static Fmt fmt_of_vk(uint32_t vf, int* bits = nullptr) {
    if (bits) *bits = vf == VK_FORMAT_R8G8B8A8_SRGB || vf == VK_FORMAT_B8G8R8A8_SRGB || vf == VK_FORMAT_A8B8G8R8_SRGB_PACK32 ? 256 : 0;
    switch (vf) {
    case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8G8B8A8_SRGB: case VK_FORMAT_A8B8G8R8_UNORM_PACK32: case VK_FORMAT_A8B8G8R8_SRGB_PACK32: return F_RGBA8;
    case VK_FORMAT_B8G8R8A8_UNORM: case VK_FORMAT_B8G8R8A8_SRGB: return F_BGRA8;
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return F_RGB10A2;
    case VK_FORMAT_R16G16B16A16_SFLOAT: return F_RGBA16F;
    case VK_FORMAT_R16G16_SFLOAT: return F_RG16F;
    case VK_FORMAT_R32G32_SFLOAT: return F_RG32F;
    case VK_FORMAT_R32_SFLOAT: case VK_FORMAT_D32_SFLOAT: case VK_FORMAT_D32_SFLOAT_S8_UINT: return F_R32F;
    case VK_FORMAT_R16_SFLOAT: return F_R16F;
    case VK_FORMAT_R16_UNORM: case VK_FORMAT_D16_UNORM: case VK_FORMAT_D16_UNORM_S8_UINT: return F_R16;
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32: return F_R11G11B10F;
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32: return F_RGB9E5;
    case VK_FORMAT_R32G32B32A32_SFLOAT: return F_RGBA32F;
    case VK_FORMAT_D24_UNORM_S8_UINT: case VK_FORMAT_X8_D24_UNORM_PACK32: return F_D24;
    default: return fmt_x_vk(VkFormat(vf));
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
    std::wstring cache;
    PWSTR la = nullptr;
    if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_LocalAppData, 0, nullptr, &la))) cache = std::wstring(la) + L"\\OpenNR\\sr";
    CoTaskMemFree(la);
    return cache;
}

bool has_kernels(const fs::path& base) {
    std::error_code ec;
    return fs::exists(base / L"opensr" / L"osr_pack.spv", ec) || fs::exists(base / L"opensr-amd" / L"shaders" / L"osr_pack.spv", ec);
}

// Where the kernel folders and the log are: beside the DLL, else beside the game's exe. RE Engine games with REFramework
// load every DLL from a copy in _storage_ and leave the folders behind.
fs::path module_dir() {
    if (!osr::embed::root.empty()) return osr::embed::root;
    HMODULE self = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, reinterpret_cast<LPCWSTR>(&set_err), &self);
    wchar_t mp[MAX_PATH] = {};
    GetModuleFileNameW(self, mp, MAX_PATH);
    const fs::path dll = fs::path(mp).parent_path();
    if (has_kernels(dll)) return dll;
    GetModuleFileNameW(nullptr, mp, MAX_PATH);
    const fs::path exe = fs::path(mp).parent_path();
    return has_kernels(exe) ? exe : dll;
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
    if (!mach) throw ElfRefused("the driver's pipeline ELF is not an AMDGPU one");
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
        for (auto& [n, x] : b)
            if (x.res) gpu->destroy(x);
        for (Buffer& x : own)
            if (x.res) gpu->destroy(x);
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
    const bool host = ci.backend == OSR_BACKEND_VULKAN_HOST;
    if (host ? !ci.vk_device || ci.vk_device->size < sizeof(OsrVkDevice) || !ci.vk_device->device || !ci.vk_device->physical_device
             : ci.backend != OSR_BACKEND_D3D12 || !ci.d3d12_device)
        throw std::invalid_argument("backend: D3D12 with its device, or the Vulkan host with vk_device");
    flags = ci.flags;
    options = ci.size >= offsetof(OsrCreateInfo, options) + sizeof(ci.options) ? ci.options : 0;
    model = ci.preset == OSR_PRESET_K ? make_model_k() : make_model_rrl(ci.preset);
    model->check_flags(flags);   // LDR / MV at output resolution: per model
    ow = ci.output_width, oh = ci.output_height, mw = ci.max_render_width, mh = ci.max_render_height;
    if (!ow || !oh || !mw || !mh || mw > ow || mh > oh || ow > 8192 || oh > 8192)
        throw std::invalid_argument("sizes: render must be 1..output per axis, output up to 8192");
    opitch = (ow + 31) / 32 * 32;
    auto* dev = host ? nullptr : static_cast<ID3D12Device*>(ci.d3d12_device);

    const fs::path dir = module_dir();
    module_root = dir;
    const fs::path logp = ci.log_path && *ci.log_path ? fs::path(ci.log_path) : dir / L"opensr.log";
    logf = _wfopen(logp.c_str(), L"a");
    spv = ci.data_dir && *ci.data_dir ? fs::path(ci.data_dir) : resolve_spv_dir(dir);
    const std::wstring cache = ci.cache_dir && *ci.cache_dir ? std::wstring(ci.cache_dir) : default_cache();
    cache_root = cache;
    const char* pname = ci.preset == OSR_PRESET_K ? "K" : ci.preset == OSR_PRESET_L ? "L" : "M";
    log("OpenSR %s: create preset %s, %ux%u -> %ux%u, flags 0x%x", OSR_RUNTIME_VERSION, pname, mw, mh, ow, oh, flags);
    if (!host) log("%s", session_info(dev).c_str());

    auto t0 = std::chrono::steady_clock::now();
    LUID luid{};
    if (host) {
        VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
        vkGetPhysicalDeviceProperties2(static_cast<VkPhysicalDevice>(ci.vk_device->physical_device), &p2);
        if (id.deviceLUIDValid) memcpy(&luid, id.deviceLUID, sizeof luid);
        log("Vulkan host: the game's device %p, %s", ci.vk_device->device, p2.properties.deviceName);
        if (p2.properties.vendorID != 0x1002) throw std::invalid_argument(std::string("GPU ") + p2.properties.deviceName + " is not an AMD Radeon");
        gpu_name = p2.properties.deviceName;
    } else {
        luid = dev->GetAdapterLuid();
    }
    // Vulkan host without a Win32 LUID (Wine): no ELF cache, the family from the device
    const AdapterInfo ad = host && !luid.LowPart && !luid.HighPart ? AdapterInfo{} : adapter_info(&luid, cache);
    if (!ad.ok && !host) throw std::runtime_error("DXGI: the device's adapter was not found");
    if (ad.ok && ad.vendor != 0x1002) throw std::invalid_argument("GPU " + ad.name + " is not an AMD Radeon");
    if (ad.ok) gpu_name = ad.name;
    std::string e;
    gpu = std::make_unique<D3dGpu>();
    if (host) {
        if (!gpu->init_host(*ci.vk_device, reinterpret_cast<const uint8_t*>(&luid), &vkc, ad.cache, osr::u8::text(spv / L"osr_pack.spv"),
                            [this](const char* s) { log("%s", s); }, e))
            throw std::runtime_error("Vulkan host: " + e);
    } else if (!gpu->init(dev, &vkc, ad.cache, e)) {
        throw std::invalid_argument("D3D12 path: " + e);
    }
    // without the AMD D3D12 driver (Linux through Proton) the kernels run on the Vulkan executor, which also gives the
    // GPU family (RADV has no pipeline ELF); so does the Vulkan host on RADV, else the driver's ELF as on D3D12
    // with the AMD driver but ELFs it does not take, or not ones this build knows (safe): the same
    const bool no_ext = !host && (!gpu->amd_ext() || !safe.empty());
    if (no_ext) {
        if (safe.empty()) log("no AMD D3D12 driver extension: Vulkan executor");
        else log("the driver's own compiler and the Vulkan executor, slower (%s)", safe.c_str());
        if (!gpu->init_vk(osr::u8::text(spv / L"osr_pack.spv"), [this](const char* s) { log("%s", s); }, e))
            throw std::runtime_error("Vulkan executor: " + e);
    }
    // OSR_FORCE_RDNA2=1 (tests): the RX 6000 set on any GPU, also on the Vulkan host
    const char* f2 = getenv("OSR_FORCE_RDNA2");
    const bool force2 = host && f2 && !strcmp(f2, "1");
    auto family = [&] {
        if (no_ext || (host && gpu->vk_mesa())) return gpu->vk_family();
        try {
            return gpu_family(gpu->elf_of(osr::u8::text(spv / L"osr_pack.spv"), 32), gpu_name);   // the ELF the context loads anyway
        } catch (const ElfRefused&) {
            if (!host) throw;
            return gpu->vk_family();
        }
    };
    if (const int fam = force2 ? 2 : family(); fam != 4) {
        spv = family_dir(spv, fam);
        log("%s GPU: kernels from %s", fam == 2 ? "RX 6000 (RDNA2)" : "RX 7000 (RDNA3)", osr::u8::text(spv).c_str());
    } else if (rdna3_set(spv) && !fs::exists(spv / L"lds.txt")) {   // the layout-free test set runs anywhere
        throw std::invalid_argument("RX 9000 (RDNA4) GPU: " + osr::u8::text(spv) + " holds the RX 7000 (RDNA3) kernels, which give wrong output here");
    }
    rdna3 = rdna3_set(spv);
    rdna2 = rdna2_set(spv);
    // RX 6000: K only (L / M run 20-28 ms at 1080p Quality on an RX 6800, and opensr-gfx103 ships without their kernels)
    if (rdna2 && ci.preset != OSR_PRESET_K) throw std::invalid_argument("RX 6000: preset K only");
    if (!ci.dlss_path || !*ci.dlss_path) throw std::invalid_argument("no nvngx_dlss.dll given (the weights come from it)");
    // RX 6000: its D3D12 driver does not run our pipeline ELFs (a kit 2 dispatch hung the GPU), the kernels go to a
    // Vulkan device of the same adapter (gpu.hpp VkExec). Tests: OSR_VK_EXEC=1 does the same on any GPU; the RX 6000
    // set forced on another GPU (OSR_FORCE_RDNA2=1) stays on D3D12 without it
    const char* vx = getenv("OSR_VK_EXEC");
    const char* forced = getenv("OSR_FORCE_RDNA2");
    if (!host && !no_ext && ((rdna2 && !(forced && !strcmp(forced, "1"))) || (vx && !strcmp(vx, "1")))) {
        log("Vulkan executor (%s)", vx && !strcmp(vx, "1") ? "OSR_VK_EXEC=1" : "RX 6000");
        if (!gpu->init_vk(osr::u8::text(spv / L"osr_pack.spv"), [this](const char* s) { log("%s", s); }, e))
            throw std::runtime_error("Vulkan executor: " + e);
    }

    // before any other kernel: the PSOs' check, the views' below
    std::optional<SelfTestMark> mark;
    if (!host && !gpu->vk()) {
        mark.emplace(ad.cache, dev);
        if (mark->left) {
            log("to try the D3D12 self-test again delete %s", osr::u8::text(mark->run).c_str());
            throw ElfRefused("the D3D12 self-test never ended on this driver");
        }
        try {
            K("osr_ingest");
        } catch (const ElfRefused&) {
            throw;
        } catch (...) {
            mark->stuck = gpu->stuck();
            throw;
        }
    }

    mk("expo", 256);
    for (const char* n : {"color", "depth", "mv", "out"}) b[n];   // staging
    prm = gpu->create_upload(uint64_t(D3dGpu::kSlots) * kSlotBytes);
    if (model->views(flags)) {   // inputs and output through views of the game's textures, the copies as the reserve
        std::string why;
        if (const char* ev = getenv("OSR_DIRECT"); ev && !strcmp(ev, "0")) why = "turned off (OSR_DIRECT=0)";
        else if (host && (rdna3 || rdna2)) why = "Vulkan host: not tried on this GPU";
        else if (gpu->init_views(why); host) {   // our own textures; the game's images only when asked
            sets_ok = why.empty();
            // 1: of the game's own images; 2: of our copies only; 0: none, copies through buffers
            const char* vv = getenv("OSR_VK_VIEWS");
            in_place = vv && *vv ? !strcmp(vv, "1") : (options & OSR_OPTION_VK_USAGE) != 0;
            if (sets_ok && vv && !strcmp(vv, "0")) why = "turned off (OSR_VK_VIEWS=0)";
        }
        else if (why.empty()) {   // the host's were compared with the copies on RX 9000 only (osr_rt_validate_vk)
            // the views' check depends on the driver, not on the context: once per adapter in the process (a game
            // recreates the feature on every resolution or mode change)
            static std::mutex vm;
            static std::map<uint64_t, std::string> verdicts;
            const LUID l = dev->GetAdapterLuid();
            const uint64_t key = (uint64_t(uint32_t(l.HighPart)) << 32) | l.LowPart;
            std::lock_guard<std::mutex> g(vm);
            auto it = verdicts.find(key);
            why = it != verdicts.end() ? it->second : (verdicts[key] = check_views());
        }
        views_ok = why.empty(), sets_ok |= views_ok;
        if (views_ok && host) log(in_place ? "views: of the game's images, of our copies where their usage is not known" : "views: of our copies of the game's images");
        else if (views_ok) log(model->views_in(flags) ? "views: colour / depth / motion read from the game's textures, output stored into it%s"
                                                      : "views: output stored into the game's texture%s", gpu->views_native() ? " (check passed; descriptors by the device under a layer's)" : " (check passed)");
        else log("views: copies (%s)", why.c_str());
    }
    if (mark) mark->passed = true, mark->stuck = gpu->stuck(), mark.reset();
    if (!views_ok) staging(true, true);
    model->create(*this, ci.dlss_path);
    K("osr_ingest");
    if (fmtx = fs::exists(spv / L"osr_fmtx.spv"); fmtx) K("osr_fmtx");
    else log("osr_fmtx.spv is not in %s: the less common texture formats are refused", osr::u8::text(spv).c_str());
    if (views_ok && (!gpu->vk() || host) && !rdna2) K("osr_ingest_v");
    if (gpu->radv_kernels()) log("RADV: %u kernels from radv/", gpu->radv_kernels());
    auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    info.size = sizeof info;
    info.state = OSR_STATE_READY;
    info.preset = ci.preset;
    info.backend = host ? OSR_BACKEND_VULKAN_HOST : OSR_BACKEND_D3D12;
    info.network_width = nw, info.network_height = nh;
    snprintf(info.message, sizeof info.message, "ready on %s (%s, preset %s%s)%s", gpu_name.c_str(), host ? "Vulkan" : gpu->vk() ? "D3D12 + Vulkan" : "D3D12", pname,
             model->mode_tag(),
             safe.empty() ? (weights_by_content ? ", weights found by content (other build of 310.9.16)" : "")
                          : ("; slower path, " + safe).c_str());
    log("ready: %s, network %ux%u, pipelines %u cached / %u built%s, %.0f ms", gpu_name.c_str(), nw, nh, gpu->cache_hits(), gpu->cache_misses(),
        vkc ? "" : ", no Vulkan device", ms);
}

// The ingested inputs and the output buffer. Where the textures have views most games never use them (140 MB at 4K
// Quality): made by the first frame that copies
void OsrContext::staging(bool in, bool out) {
    const uint64_t R = uint64_t(mw) * mh;
    if (in) mk("color", R * 8), mk("depth", R * 4), mk("mv", ((flags & OSR_CREATE_MV_LOW_RES) ? R : uint64_t(ow) * oh) * 8);   // motion vectors at render or output size
    if (out) mk("out", uint64_t(opitch) * oh * 8);
}

// The inputs the kernels do not read through views, all copied at once into our buffers (into the model's own where no
// conversion is needed), then the conversions, which run side by side.
void OsrContext::ingest(const OsrFrame& fr) {
    const uint32_t rw = fr.render_width, rh = fr.render_height;
    const bool mvlo = flags & OSR_CREATE_MV_LOW_RES, host = gpu->host();
    const float pre = fr.pre_exposure != 0 ? fr.pre_exposure : 1.0f, es = fr.exposure_scale != 0 ? fr.exposure_scale : 1.0f;
    const bool expo = model->needs_exposure(*this, fr);
    struct In {
        const OsrTexture* t;
        const char *raw, *dst;
        int mode;
        uint32_t w, h;
        Fmt f = F_NONE;
        int bits = 0;
        uint32_t pitch = 0;
        bool conv = false, view = false;
    } in[4] = {{&fr.color, "raw_color", "color", 0, rw, rh},
               {&fr.depth, "raw_depth", "depth", 1, rw, rh},
               {&fr.motion, "raw_mv", "mv", 2, mvlo ? rw : ow, mvlo ? rh : oh},
               {&fr.exposure, "raw_expo", "expo", 3, 1, 1}};
    std::vector<TexCopy> copies;
    for (In& x : in) {
        if (!x.t->resource || (x.mode == 3 ? !expo : direct_in || (x.mode == 1 && !model->needs_depth(flags)))) continue;
        if (x.mode != 3 && viewed[x.mode]) {
            x.view = true;
            continue;
        }
        if (host) x.f = fmt_of_vk(static_cast<const OsrVkImage*>(x.t->resource)->format, &x.bits);
        else {
            const DXGI_FORMAT d = static_cast<ID3D12Resource*>(x.t->resource)->GetDesc().Format;
            x.f = d == DXGI_FORMAT_R16_TYPELESS && x.mode != 1 ? F_R16F : fmt_of(d), x.bits = fmt_bits(d);   // UNORM only as depth
            if (x.f == F_NONE) throw std::invalid_argument("input texture format " + std::to_string(int(d)) + " not supported");
        }
        // in a format the models read as is (colour f16 RGBA, depth f32, motion f32 RG), rows without padding: the copy goes
        // straight into the model's buffer, no conversion pass. Vulkan copies rows of any length, D3D12 multiples of 256 bytes
        const bool same = (x.mode == 0 && x.f == F_RGBA16F) || (x.mode == 1 && x.f == F_R32F) || (x.mode == 2 && x.f == F_RG32F);
        x.pitch = same && host ? x.w * bpp(x.f) : pitch_of(x.w, x.f);
        x.conv = !same || x.pitch != x.w * bpp(x.f);
        if (x.conv) {   // sized for the largest render size at once: dynamic resolution never reallocates in the middle of a game.
                        // Motion vectors at output size (MVLowRes off) come in at ow x oh, past the render maximum
            const uint32_t xw = x.mode == 3 ? x.w : std::max(x.w, mw), xh = x.mode == 3 ? x.h : std::max(x.h, mh);
            ensure(x.raw, uint64_t(pitch_of(xw, x.f)) * xh);
        }
        copies.push_back({x.t, &B(x.conv ? x.raw : x.dst), x.pitch, bpp(x.f), x.w, x.h});
    }
    if (host && !copies.empty()) gpu->copy_images(copies, false);
    else if (!host) gpu->copy_to_buffers(copies);
    // the conversions read their own copies and write their own buffers: no barrier between them, one after the last
    bool any = false;
    for (const In& x : in) {
        const bool absent = expo && x.mode == 3 && !x.t->resource;
        if (!x.conv && !x.view && !absent) continue;
        if (std::exchange(any, true)) gpu->independent();
        if (x.view) {
            run("osr_ingest_v", gdiv(x.w, 16), gdiv(x.h, 16),
                PC().a(0).a(B(x.dst)).u(0).i(int(x.w)).i(int(x.h)).i(x.mode).i(0).i(1).f(1.0f).i(int(x.t->x)).i(int(x.t->y)));
            continue;
        }
        if (absent) run("osr_ingest", 1, 1, PC().a(B(x.dst)).a(B(x.dst)).u(0).i(1).i(1).i(3).i(0).i(0).f(es / pre));
        else convert(x.raw, x.dst, x.f, x.bits, x.pitch, x.w, x.h, x.mode, x.mode == 3 ? es / pre : 1.0f);
    }
}

// a game texture copied into `raw` -> the layout the kernels read
void OsrContext::convert(const std::string& raw, const std::string& dst, Fmt f, int bits, uint32_t pitch, uint32_t w, uint32_t h, int mode, float scale) {
    const FmtX* x = fmt_x(f);
    if (!x) return run("osr_ingest", gdiv(w, 16), gdiv(h, 16), PC().a(B(raw)).a(B(dst)).u(pitch).i(int(w)).i(int(h)).i(mode).i(int(f) | bits).i(1).f(scale));
    PC pc = PC().a(B(raw)).a(B(dst)).u(pitch).i(int(w)).i(int(h)).i(mode).f(scale).i(0).u(x->bytes).u(x->kind);
    for (auto& c : x->ch) pc.u(c[0] | c[1] << 8);
    run("osr_fmtx", gdiv(w, 16), gdiv(h, 16), pc);
}

void OsrContext::pack_out(Fmt f) {
    const FmtX* x = fmt_x(f);
    PC pc = PC().a(B("out")).a(B("raw_out")).u(pitch_of(ow, f)).i(int(ow)).i(int(oh)).i(4).f(1.0f).i(int(opitch)).u(x->bytes).u(x->kind);
    for (auto& c : x->ch) pc.u(c[0] | c[1] << 8);
    run("osr_fmtx", gdiv(ow, 16), gdiv(oh, 16), pc);
}

// whether the output can be stored in the format: it has red, green and blue
static bool fmt_out(Fmt f) {
    if (const FmtX* x = fmt_x(f)) return x->ch[2][1] != 0;
    return f == F_RGBA8_SRGB || f == F_BGRA8_SRGB || f == F_RGBA16F || f == F_R11G11B10F || f == F_RGB9E5 || f == F_RGBA32F || f == F_RGBA8 || f == F_BGRA8 || f == F_RGB10A2;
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
        gpu->begin_list();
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
            if (i < 4) gpu->srv(t[i], i, fm[i], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        }
        l->ResourceBarrier(5, bar);
        gpu->uav(t[4], kViewSrvs, fm[4]);
        run("osr_vcheck_v", 1, 1, PC().a(got).i(int(W)));
        gpu->barrier();
        gpu->handover();
        bar[4].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS, bar[4].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        l->ResourceBarrier(1, &bar[4]);
        D3D12_TEXTURE_COPY_LOCATION to{rb, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}}, from{t[4], D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
        to.PlacedFootprint = {0, {fm[4], W, H, 1, 256}};
        l->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        gpu->submit_list("the texture check");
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
    if (!gpu->stuck())
        for (auto* r : own) r->Release();   // the own queue is idle
    return why;
}

// DXGI format of the view a model's *_v kernel reads input `kind` (0 colour, 1 depth, 2 motion, 3 exposure) through, or UNKNOWN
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
    case 3:   // the exposure's red
        if (f == DXGI_FORMAT_R32_FLOAT || f == DXGI_FORMAT_R32_TYPELESS) return DXGI_FORMAT_R32_FLOAT;
        if (f == DXGI_FORMAT_R16_FLOAT || f == DXGI_FORMAT_R32G32B32A32_FLOAT || f == DXGI_FORMAT_R16G16B16A16_FLOAT || f == DXGI_FORMAT_R32G32_FLOAT ||
            f == DXGI_FORMAT_R16G16_FLOAT) return f;
        break;
    default:   // the kernels take .xy of the fetch, so the blue / alpha a game leaves in rgba16f motion never reach them
        if (f == DXGI_FORMAT_R16G16_FLOAT || f == DXGI_FORMAT_R16G16_TYPELESS) return DXGI_FORMAT_R16G16_FLOAT;
        if (f == DXGI_FORMAT_R16G16B16A16_FLOAT || f == DXGI_FORMAT_R16G16B16A16_TYPELESS) return DXGI_FORMAT_R16G16B16A16_FLOAT;
        if (f == DXGI_FORMAT_R32G32_FLOAT || f == DXGI_FORMAT_R32G32_TYPELESS) return DXGI_FORMAT_R32G32_FLOAT;
    }
    return DXGI_FORMAT_UNKNOWN;
}

// The same for the conversion (osr_ingest_v), which takes any float the view gives: the formats above and those the
// kernels' views leave out, as a view of them reads what the conversion of a copy does. sRGB stays with the copy, whose
// curve is the exact one
static DXGI_FORMAT ingest_format(DXGI_FORMAT f, int kind) {
    if (const DXGI_FORMAT v = view_format(f, kind)) return v;
    switch (f) {
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: case DXGI_FORMAT_R8G8B8A8_UNORM: return kind ? DXGI_FORMAT_UNKNOWN : DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS: case DXGI_FORMAT_B8G8R8A8_UNORM: return kind ? DXGI_FORMAT_UNKNOWN : DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS: case DXGI_FORMAT_R10G10B10A2_UNORM: return kind ? DXGI_FORMAT_UNKNOWN : DXGI_FORMAT_R10G10B10A2_UNORM;
    case DXGI_FORMAT_R32G32B32A32_TYPELESS: case DXGI_FORMAT_R32G32B32A32_FLOAT: return kind == 1 ? DXGI_FORMAT_UNKNOWN : DXGI_FORMAT_R32G32B32A32_FLOAT;
    case DXGI_FORMAT_R16_TYPELESS: case DXGI_FORMAT_D16_UNORM: case DXGI_FORMAT_R16_UNORM: return kind == 1 ? DXGI_FORMAT_R16_UNORM : DXGI_FORMAT_UNKNOWN;
    case DXGI_FORMAT_R24G8_TYPELESS: case DXGI_FORMAT_D24_UNORM_S8_UINT: case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
        return kind == 1 ? DXGI_FORMAT_R24_UNORM_X8_TYPELESS : DXGI_FORMAT_UNKNOWN;
    default: return DXGI_FORMAT_UNKNOWN;
    }
}

// This frame's views: all inputs the model reads must have one (else everything goes through the copies); the output
// is stored in place when it is an rgba16f texture that takes a UAV. A model without input views (views_in) has the
// output only; one with views_out_alone keeps the output's view on a frame whose inputs are copied. The textures are
// moved into a readable / UAV state when they are not in one; back: the moves to undo after the frame.
void OsrContext::plan_views(const OsrFrame& fr, std::vector<D3D12_RESOURCE_BARRIER>& back) {
    direct_in = direct_out = direct_expo = false;
    std::fill(viewed, viewed + 3, false);
    if (!views_ok) return;
    // K upscaled in place: its output kernel reads the colour around each pixel, so the colour is copied
    bool vin = model->views_in(flags) && (model->views_out_alone() || fr.color.resource != fr.output.resource);
    const bool conv = !gpu->vk() && !rdna2;   // osr_ingest_v is there
    const OsrTexture* in[4] = {&fr.color, model->needs_depth(flags) ? &fr.depth : nullptr, &fr.motion,
                               model->views_expo(flags) && fr.exposure.resource ? &fr.exposure : nullptr};
    DXGI_FORMAT vf[4] = {};
    for (int i = 0; i < 4 && vin; ++i) {
        if (!in[i]) continue;
        auto* r = static_cast<ID3D12Resource*>(in[i]->resource);
        const D3D12_RESOURCE_DESC d = r->GetDesc();
        if (d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.SampleDesc.Count != 1 || (d.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) ||
            !(vf[i] = view_format(d.Format, i)) || !gpu->viewable(r, vf[i])) {
            if (i == 3) in[3] = nullptr;   // the exposure alone goes through its copy
            else vin = false;
        }
    }
    if (!vin) in[3] = nullptr;
    for (int i = 0; i < 3 && !vin; ++i) {   // each input on its own: the conversion through its view, or the copy
        if (!in[i]) continue;
        const D3D12_RESOURCE_DESC d = static_cast<ID3D12Resource*>(in[i]->resource)->GetDesc();
        viewed[i] = conv && in[i]->resource != fr.output.resource && d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.SampleDesc.Count == 1 &&
                    !(d.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) && (vf[i] = ingest_format(d.Format, i));
        if (!viewed[i]) in[i] = nullptr;
    }
    std::vector<D3D12_RESOURCE_BARRIER> to;
    auto move = [&](ID3D12Resource* r, uint32_t st, D3D12_RESOURCE_STATES want) {
        for (auto& x : to)
            if (x.Transition.pResource == r) return;
        D3D12_RESOURCE_BARRIER x{D3D12_RESOURCE_BARRIER_TYPE_TRANSITION};
        x.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATES(st), want};
        to.push_back(x);
        std::swap(x.Transition.StateBefore, x.Transition.StateAfter);
        back.push_back(x);
    };
    for (int i = 0; i < 4; ++i) {
        if (!in[i]) continue;
        auto* r = static_cast<ID3D12Resource*>(in[i]->resource);
        const bool readable = in[i]->state & D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        gpu->srv(r, i == 3 ? kViewExpo : uint32_t(i), vf[i], readable ? in[i]->state : uint32_t(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE));
        if (!readable) move(r, in[i]->state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }
    direct_in = vin, direct_expo = in[3] != nullptr;
    if (!vin && !model->views_out_alone()) {
        if (!to.empty()) gpu->list()->ResourceBarrier(UINT(to.size()), to.data());
        return;
    }
    auto* out = static_cast<ID3D12Resource*>(fr.output.resource);
    const D3D12_RESOURCE_DESC od = out->GetDesc();
    // RGBA8 / BGRA8 / RGB10A2 / R11G11B10F / R9G9B9E5 / RGBA32F (D3D12 kernels only): the output kernel encodes as for the
    // copy and stores the value that the typed store turns into the same bits (osr_pack_value), without the buffer and the
    // copy. A typeless texture through the view of the format the copy takes it for (fmt_of)
    DXGI_FORMAT uf = od.Format;
    switch (od.Format) {
    case DXGI_FORMAT_R16G16B16A16_TYPELESS: uf = DXGI_FORMAT_R16G16B16A16_FLOAT; break;
    case DXGI_FORMAT_R32G32B32A32_TYPELESS: uf = DXGI_FORMAT_R32G32B32A32_FLOAT; break;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS: uf = DXGI_FORMAT_R10G10B10A2_UNORM; break;
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: uf = DXGI_FORMAT_R8G8B8A8_UNORM; break;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS: uf = DXGI_FORMAT_B8G8R8A8_UNORM; break;
    default: break;
    }
    if (uf != DXGI_FORMAT_R16G16B16A16_FLOAT) {
        const bool packed = packs() && (uf == DXGI_FORMAT_R8G8B8A8_UNORM || uf == DXGI_FORMAT_B8G8R8A8_UNORM ||
                                           uf == DXGI_FORMAT_R10G10B10A2_UNORM || uf == DXGI_FORMAT_R11G11B10_FLOAT ||
                                           uf == DXGI_FORMAT_R9G9B9E5_SHAREDEXP || uf == DXGI_FORMAT_R32G32B32A32_FLOAT);
        D3D12_FEATURE_DATA_FORMAT_SUPPORT fs{uf};
        if (!packed || FAILED(gpu->d3d()->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &fs, sizeof fs)) ||
            !(fs.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE))
            uf = DXGI_FORMAT_UNKNOWN;
    }
    if (uf != DXGI_FORMAT_UNKNOWN && od.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && od.SampleDesc.Count == 1 &&
        (od.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) && gpu->viewable(out, uf)) {
        gpu->uav(out, kViewSrvs, uf);
        if (fr.output.state != D3D12_RESOURCE_STATE_UNORDERED_ACCESS) move(out, fr.output.state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        direct_out = true;
    }
    if (!to.empty()) gpu->list()->ResourceBarrier(UINT(to.size()), to.data());
}

void OsrContext::timing() {
    if (frames < D3dGpu::kSlots - 1) return;
    std::vector<uint64_t> ts(5);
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

void OsrContext::log_path() {
    const int path = views_ok ? 1 + int(direct_in) + 2 * int(direct_out) + 4 * int(viewed[0]) + 8 * int(viewed[1]) + 16 * int(viewed[2]) : 0;
    if (path != last_path && views_ok)
        log("frame %llu: inputs %s, output %s", (unsigned long long)frames,
            direct_in ? "through views" : viewed[0] || viewed[1] || viewed[2] ? "converted" : "copied", direct_out ? "stored in place" : "copied");
    last_path = path;
}

void OsrContext::evaluate(const OsrFrame& fr, ID3D12GraphicsCommandList* cl) {
    if (gpu->host()) throw std::invalid_argument("Evaluate: the runtime runs on a Vulkan device, give it the VkCommandBuffer");
    const uint32_t rw = fr.render_width, rh = fr.render_height;
    if (!rw || !rh || rw > mw || rh > mh) throw std::invalid_argument("render size outside the context maximum");
    const bool depth = fr.depth.resource || !model->needs_depth(flags);   // the K with MV at output size does not read it
    if (!fr.color.resource || !depth || !fr.motion.resource || !fr.output.resource)
        throw std::invalid_argument("colour, depth, motion and output textures are required");
    auto* out_tex = static_cast<ID3D12Resource*>(fr.output.resource);
    Fmt fo = fmt_of(out_tex->GetDesc().Format);
    if (fmt_bits(out_tex->GetDesc().Format) & 256) fo = fo == F_RGBA8 ? F_RGBA8_SRGB : F_BGRA8_SRGB;   // read back through the sRGB curve
    if (!fmt_out(fo) || !takes(fo))
        throw std::invalid_argument("output format " + std::to_string(int(out_tex->GetDesc().Format)) + " not supported");
    // a box past its texture (wrong MVLowRes flag, sub-rect outside) fails the frame: the copies would read or write
    // past the resource and the views would read zeros
    const bool mvlo = flags & OSR_CREATE_MV_LOW_RES;
    for (auto [t, name, w, h] : {std::tuple{&fr.color, "colour", rw, rh}, std::tuple{&fr.depth, "depth", rw, rh},
                                 std::tuple{&fr.motion, "motion", mvlo ? rw : ow, mvlo ? rh : oh}, std::tuple{&fr.exposure, "exposure", 1u, 1u},
                                 std::tuple{&fr.output, "output", ow, oh}}) {
        if (!t->resource || (t == &fr.exposure && !model->views_expo(flags) && !model->needs_exposure(*this, fr))) continue;
        const D3D12_RESOURCE_DESC d = static_cast<ID3D12Resource*>(t->resource)->GetDesc();
        // an input format the ingest does not read would fail the frame after the views' state moves were recorded
        if (t != &fr.output && (t != &fr.depth || model->needs_depth(flags)) && !takes(fmt_of(d.Format)))
            throw std::invalid_argument(std::string(name) + " texture format " + std::to_string(int(d.Format)) + " not supported");
        if (uint64_t(t->x) + w > d.Width || uint64_t(t->y) + h > d.Height)
            throw std::invalid_argument(std::string(name) + ": " + std::to_string(w) + "x" + std::to_string(h) + " at " + std::to_string(t->x) + "," +
                                        std::to_string(t->y) + " does not fit the " + std::to_string(d.Width) + "x" + std::to_string(d.Height) + " texture");
    }
    const uint32_t slot = uint32_t(frames % D3dGpu::kSlots);
    timing();   // of the frame recorded kSlots - 1 ago (resolved into its slot by then)

    // the Vulkan executor cuts the list at the hand-over: a list whose state is not known yet (reset before the hooks
    // were in) passes this frame through, its output not written
    if (std::string why; !gpu->can_cut(cl, why)) {
        reset_owed |= (fr.flags & OSR_FRAME_RESET) != 0;
        if (++skipped <= 8 || !(skipped & (skipped - 1))) log("frame %llu skipped, output not written (%llu so far): %s", (unsigned long long)frames, (unsigned long long)skipped, why.c_str());
        return;
    }
    // a reset whose frame was skipped, or thrown away with its list, is this frame's, unless one after it asked again
    bool reset = reset_owed || (fr.flags & OSR_FRAME_RESET) || frames == 0;
    for (const LostFrame& l : gpu->take_lost()) reset |= l.reset && l.number >= last_reset;
    model->stats(*this);
    gpu->bind(cl, slot);
    std::vector<D3D12_RESOURCE_BARRIER> back;
    try {
        gpu->stamp();
        plan_views(fr, back);
        log_path();
        staging(!direct_in, !direct_out && (fo == F_RGBA16F || fo >= F_X));   // the other formats go to raw_out
        ingest(fr);
        gpu->stamp();
        ofmt = fo >= F_X ? F_RGBA16F : fo;
        if (!direct_out && fo != F_RGBA16F) ensure("raw_out", uint64_t(pitch_of(ow, fo)) * oh);
        model->evaluate(*this, fr, reset, slot);   // two stamps inside (after its input stage, after its network)
        if (fo >= F_X) pack_out(fo);
        gpu->handover({frames, reset});   // Vulkan executor: the kernels end here, the rest of the list runs after them
        if (direct_out) {   // the stores done before the game's next use, whatever its state; with the moves back in one call
            if (back.empty() || gpu->vk()) gpu->barrier();
            else back.insert(back.begin(), D3D12_RESOURCE_BARRIER{D3D12_RESOURCE_BARRIER_TYPE_UAV});
        } else if (fo == F_RGBA16F) {
            gpu->copy_buffer_to_texture(B("out"), opitch * 8, out_tex, fr.output.state, ow, oh, fr.output.x, fr.output.y);
        } else {
            gpu->copy_buffer_to_texture(B("raw_out"), pitch_of(ow, fo), out_tex, fr.output.state, ow, oh, fr.output.x, fr.output.y);
        }
    } catch (...) {   // the game's list gets its textures' states back before the error goes out
        if (!back.empty()) cl->ResourceBarrier(UINT(back.size()), back.data());
        gpu->unbind();
        throw;
    }
    if (!back.empty()) {
        cl->ResourceBarrier(UINT(back.size()), back.data());
        if (direct_out && !gpu->vk()) gpu->clear_tracked();
    }
    gpu->stamp();
    gpu->unbind();
    if (reset) last_reset = frames, reset_owed = false;
    ++frames;
    info.frames = uint32_t(frames);
}

static bool view_depth(VkFormat f) { return f == VK_FORMAT_D32_SFLOAT || f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_D16_UNORM; }
// a layout an image is read through a view in
static bool read_layout(VkFormat f, uint32_t l) {
    return l == VK_IMAGE_LAYOUT_GENERAL || l == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL || (view_depth(f) && l == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
}

// plan_views on the Vulkan host: the images the host says a kernel may sample / store (OsrVkImage::usage), in a layout for
// it (no moves), in the formats of view_format
void OsrContext::plan_views_vk(const OsrFrame& fr, Fmt fo) {
    direct_in = direct_out = direct_expo = false;
    std::fill(viewed, viewed + 3, false);
    if (!views_ok) return;
    auto img = [](const OsrTexture& t) -> const OsrVkImage& { return *static_cast<const OsrVkImage*>(t.resource); };
    for (const OsrTexture* t : {&fr.color, &fr.depth, &fr.motion, &fr.exposure})
        if (t->resource && img(*t).image == img(fr.output).image) return;   // upscaled in place: through the copies
    // conv: one of the formats only the conversion takes through a view (ingest_format)
    auto readable = [&](const OsrTexture& t, int kind, bool conv = false) {
        const OsrVkImage& im = img(t);
        const bool depth = view_depth(VkFormat(im.format));
        int bits = 0;
        const Fmt f = fmt_of_vk(im.format, &bits);
        const bool ok = conv        ? !bits && im.format != VK_FORMAT_D16_UNORM_S8_UINT &&
                                          (kind == 1 ? f == F_R16 : f == F_RGBA32F || (!kind && (f == F_RGBA8 || f == F_BGRA8 || f == F_RGB10A2)))
                        : kind == 0   ? f == F_RGBA16F || f == F_R11G11B10F || f == F_RGB9E5
                        : kind == 1 ? f == F_R32F || f == F_R16F
                        : kind == 2 ? f == F_RG16F || f == F_RG32F || f == F_RGBA16F
                                    : !depth && (f == F_R32F || f == F_R16F || f == F_RG16F || f == F_RG32F || f == F_RGBA16F || f == F_RGBA32F);
        return ok && (im.usage & VK_IMAGE_USAGE_SAMPLED_BIT) && read_layout(VkFormat(im.format), t.state);
    };
    const bool vin = model->views_in(flags), depth = model->needs_depth(flags);
    direct_in = vin && readable(fr.color, 0) && (!depth || readable(fr.depth, 1)) && readable(fr.motion, 2);
    for (int i = 0; i < 3 && !direct_in; ++i) {   // each input on its own: the conversion through its view, or the copy
        const OsrTexture& t = i == 0 ? fr.color : i == 1 ? fr.depth : fr.motion;
        viewed[i] = (i != 1 || depth) && (readable(t, i) || readable(t, i, true));
        if (viewed[i]) gpu->view(img(t), uint32_t(i), t.state, stood[i]);
    }
    if (vin && !direct_in && !model->views_out_alone()) return;
    direct_expo = direct_in && model->views_expo(flags) && fr.exposure.resource && readable(fr.exposure, 3);
    if (direct_in) {
        gpu->view(img(fr.color), 0, fr.color.state, stood[0]);
        if (depth) gpu->view(img(fr.depth), 1, fr.depth.state, stood[1]);
        gpu->view(img(fr.motion), 2, fr.motion.state, stood[2]);
        if (direct_expo) gpu->view(img(fr.exposure), kViewExpo, fr.exposure.state, stood[3]);
    }
    direct_out = (img(fr.output).usage & VK_IMAGE_USAGE_STORAGE_BIT) && fr.output.state == VK_IMAGE_LAYOUT_GENERAL &&
                 (fo == F_RGBA16F || (packs() && (fo == F_RGBA8 || fo == F_BGRA8 || fo == F_RGB10A2 || fo == F_R11G11B10F || fo == F_RGB9E5 || fo == F_RGBA32F)));
    if (direct_out) gpu->view(img(fr.output), kViewSrvs, fr.output.state, stood[4]);
}

// The Vulkan host's frame, all of it in the game's command buffer: the inputs read through views of the game's images (in_place), or
// copied into images of ours and read through views of those, or copied into our buffers and converted, the model, the output copied
// into the game's image when it was not stored there.
void OsrContext::evaluate_vk(const OsrFrame& game, void* cmd) {
    OsrFrame fr = game;
    const uint32_t rw = fr.render_width, rh = fr.render_height;
    if (!rw || !rh || rw > mw || rh > mh) throw std::invalid_argument("render size outside the context maximum");
    const bool depth = fr.depth.resource || !model->needs_depth(flags);
    if (!fr.color.resource || !depth || !fr.motion.resource || !fr.output.resource)
        throw std::invalid_argument("colour, depth, motion and output images are required");
    auto img = [](const OsrTexture& t) { return static_cast<const OsrVkImage*>(t.resource); };
    int obits = 0;
    Fmt fo = fmt_of_vk(img(fr.output)->format, &obits);
    if (obits & 256) fo = fo == F_RGBA8 ? F_RGBA8_SRGB : F_BGRA8_SRGB;
    if (!fmt_out(fo) || !takes(fo))
        throw std::invalid_argument("output VkFormat " + std::to_string(img(fr.output)->format) + " not supported");
    const bool mvlo = flags & OSR_CREATE_MV_LOW_RES;
    for (auto [t, name, w, h] : {std::tuple{&fr.color, "colour", rw, rh}, std::tuple{&fr.depth, "depth", rw, rh},
                                 std::tuple{&fr.motion, "motion", mvlo ? rw : ow, mvlo ? rh : oh}, std::tuple{&fr.exposure, "exposure", 1u, 1u},
                                 std::tuple{&fr.output, "output", ow, oh}}) {
        if (!t->resource || (t == &fr.exposure && !model->views_expo(flags) && !model->needs_exposure(*this, fr))) continue;
        const OsrVkImage& d = *img(*t);
        if (!d.image) throw std::invalid_argument(std::string(name) + ": no VkImage");
        if (t != &fr.output && (t != &fr.depth || model->needs_depth(flags)) && !takes(fmt_of_vk(d.format)))
            throw std::invalid_argument(std::string(name) + " VkFormat " + std::to_string(d.format) + " not supported");
        if (uint64_t(t->x) + w > d.width || uint64_t(t->y) + h > d.height)
            throw std::invalid_argument(std::string(name) + ": " + std::to_string(w) + "x" + std::to_string(h) + " at " + std::to_string(t->x) + "," +
                                        std::to_string(t->y) + " does not fit the " + std::to_string(d.width) + "x" + std::to_string(d.height) + " image");
    }
    const bool reset = (fr.flags & OSR_FRAME_RESET) || frames == 0;
    const uint32_t slot = uint32_t(frames % D3dGpu::kSlots);
    timing();
    model->stats(*this);
    gpu->bind_host(cmd, slot);
    try {
        gpu->stamp();
        OsrVkImage as[5];
        const OsrTexture* const from[5] = {&game.color, &game.depth, &game.motion, &game.exposure, &game.output};
        OsrTexture* const to[5] = {&fr.color, &fr.depth, &fr.motion, &fr.exposure, &fr.output};
        const uint32_t tw[5] = {rw, rw, mvlo ? rw : ow, 1, ow}, th[5] = {rh, rh, mvlo ? rh : oh, 1, oh};
        const bool expo = model->views_expo(flags), need[5] = {true, model->needs_depth(flags), true, expo, true};
        std::fill(stood, stood + 5, false);
        bool place = in_place;
        for (int i = 0; i < 4; ++i) place &= !from[i]->resource || img(*from[i])->image != img(game.output)->image;   // upscaled in place
        for (int i = 0; i < 5 && views_ok; ++i) {
            if (!need[i] || !from[i]->resource) continue;
            const OsrVkImage& g = *img(*from[i]);
            // the game's image itself: made for it, in a layout for it
            if (place && (i == 4 ? (g.usage & VK_IMAGE_USAGE_STORAGE_BIT) && from[i]->state == VK_IMAGE_LAYOUT_GENERAL
                                 : (g.usage & VK_IMAGE_USAGE_SAMPLED_BIT) && read_layout(VkFormat(g.format), from[i]->state)))
                continue;
            as[i] = g, as[i].usage = 0, to[i]->resource = &as[i];   // no view of it unless it gets a stand-in
            const Fmt f = i == 4 ? fo : fmt_of_vk(g.format);
            if (f >= F_RGBA8_SRGB || f == F_D24) continue;   // no kernel takes a view of these: the buffer copy
            // for the largest render size at once, as the buffers (ingest)
            stood[i] = gpu->stand_in(g, i < 3 ? std::max(tw[i], mw) : tw[i], i < 3 ? std::max(th[i], mh) : th[i], i == 4, own[i], as[i]);
            if (stood[i]) *to[i] = {&as[i], VK_IMAGE_LAYOUT_GENERAL, 0, 0};
        }
        plan_views_vk(fr, fo);
        const bool used[5] = {direct_in || viewed[0], direct_in || viewed[1], direct_in || viewed[2], direct_expo, direct_out};
        std::vector<TexCopy> copies;
        for (int i = 0; i < 5; ++i) {
            if (!stood[i] || !used[i]) *to[i] = *from[i];
            else if (i < 4) copies.push_back({from[i], &own[i], 0, 0, tw[i], th[i]});
        }
        if (!copies.empty()) gpu->copy_images(copies, false);
        log_path();
        staging(!direct_in, !direct_out && (fo == F_RGBA16F || fo >= F_X));   // the other formats go to raw_out
        ingest(fr);
        gpu->stamp();
        ofmt = fo >= F_X ? F_RGBA16F : fo;
        if (!direct_out && fo != F_RGBA16F) ensure("raw_out", uint64_t(pitch_of(ow, fo)) * oh);
        model->evaluate(*this, fr, reset, slot);   // two stamps inside (after its input stage, after its network)
        if (fo >= F_X) pack_out(fo);
        const bool f16 = fo == F_RGBA16F;
        if (!direct_out) gpu->copy_images({{&fr.output, &B(f16 ? "out" : "raw_out"), f16 ? opitch * 8 : pitch_of(ow, fo), bpp(fo), ow, oh}}, true);
        else if (stood[4]) gpu->copy_images({{&game.output, &own[4], 0, 0, ow, oh}}, true);
    } catch (...) {
        gpu->unbind();
        throw;
    }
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
    return with_stack_headroom([&] {
        return guarded(nullptr, [&] {
            // a warm ELF cache answers without a Vulkan device (the cached osr_pack ELF carries the gfx target)
            const AdapterInfo ad = adapter_info(luid, default_cache());
            if (ad.ok && ad.vendor != 0x1002) throw std::invalid_argument("GPU " + ad.name + " is not an AMD Radeon");
            const fs::path spv_base = resolve_spv_dir(module_dir());
            const std::string pack = osr::u8::text(spv_base / L"osr_pack.spv");
            std::vector<uint8_t> elf = ad.ok ? cached_elf(ad.cache, pack, 32) : std::vector<uint8_t>();
            std::string name = ad.name;
            uint32_t mach = elf_mach(elf);
            int fam = mach ? gpu_family(elf, name) : 0;
            if (!fam) {
                // No usable ELF (RADV; or a cached ELF without a gfx target, mach 0) or a warm-cache answer we could
                // not classify: ask Vulkan. Under Proton/Wine + RADV the device's Vulkan name is "AMD Radeon RX
                // 7600 XT" (no "RADV") and the cached/driver ELF carries no EF_AMDGPU_MACH (mach 0), so derive the
                // family from the cooperative-matrix features the Vulkan executor also uses (FP8 -> RDNA4, FP16
                // cooperative matrices -> RDNA3 / RDNA 3.5). Only RDNA3 / RDNA3.5 and RDNA4 are supported here.
                VkCompiler vc;
                std::string e;
                if (!vc.init(static_cast<const uint8_t*>(luid), e)) throw std::runtime_error("Vulkan: " + e);
                name = vc.name;
                if (!mach) {
                    elf = vc.pipeline_elf(pack, 32);
                    mach = elf_mach(elf);
                    if (ad.ok && mach) store_elf(ad.cache, pack, 32, elf);
                    if (mach) fam = gpu_family(elf, name);
                }
                if (!fam && !mach) {
                    if (!ad.ok && vc.vendor != 0x1002)
                        throw std::invalid_argument("GPU " + vc.name + " is not an AMD Radeon");
                    if (vc.fp8) fam = 4;
                    else if (vc.coopmat) fam = 3;
                    else throw std::invalid_argument("GPU " + vc.name + " is not an RX 9000 (RDNA4) or RX 7000 (RDNA3 / RDNA3.5) GPU");
                }
            }
            if (fam != 4) family_dir(spv_base, fam);
            if (dlss && *dlss) {
                Blob b;
                std::string l;
                load_k_blob(dlss, b, l, default_cache());
            }
        });
    });
}

int32_t api_create(const OsrCreateInfo* ci, void** ctx) {
    if (!ci || !ctx || ci->size < offsetof(OsrCreateInfo, options)) return set_err("bad OsrCreateInfo"), OSR_INVALID_ARGUMENT;
    return with_stack_headroom([&] {
        auto c = std::make_unique<OsrContext>();
        if (ci->backend == OSR_BACKEND_D3D12 && driver_path("safe")) c->safe = "OPENNR_DRIVER_PATH=safe";
        std::string refused;
        int32_t r = guarded(c.get(), [&] {
            try {
                c->create(*ci);
            } catch (const ElfRefused& e) {
                refused = e.what();
                throw;
            }
        });
        if (r != OSR_OK && !refused.empty() && ci->backend == OSR_BACKEND_D3D12) {
            c = nullptr;
            c = std::make_unique<OsrContext>();
            c->safe = refused;
            r = guarded(c.get(), [&] { c->create(*ci); });
        }
        if (r == OSR_OK) *ctx = c.release();
        return r;
    });
}

int32_t api_destroy(void* ctx) {
    delete static_cast<OsrContext*>(ctx);
    return OSR_OK;
}

int32_t api_evaluate(void* ctx, const OsrFrame* fr, void* cl) {
    auto* c = static_cast<OsrContext*>(ctx);
    if (!c || !fr || !cl || fr->size < sizeof(OsrFrame)) return set_err("bad arguments"), OSR_INVALID_ARGUMENT;
    std::lock_guard<std::mutex> l(c->m);
    if (c->gpu->host()) return guarded(c, [&] { c->evaluate_vk(*fr, cl); });
    return guarded(c, [&] { c->evaluate(*fr, static_cast<ID3D12GraphicsCommandList*>(cl)); });
}

int32_t api_prepare_vk(void* phys, const void* info, void* out, void** setup) {
    if (!phys || !info || !out || !setup) return set_err("PrepareVkDevice: missing arguments"), OSR_INVALID_ARGUMENT;
    std::string why;
    try {
        if (vk_host::prepare(static_cast<VkPhysicalDevice>(phys), static_cast<const VkDeviceCreateInfo*>(info), static_cast<VkDeviceCreateInfo*>(out),
                             setup, why))
            return OSR_OK;
    } catch (const std::exception& e) {
        why = e.what();
    }
    *static_cast<VkDeviceCreateInfo*>(out) = *static_cast<const VkDeviceCreateInfo*>(info);
    set_err(why);
    return OSR_UNSUPPORTED;
}

int32_t api_finish_vk(void* setup, void* device) {
    return vk_host::finish(setup, static_cast<VkDevice>(device)) ? OSR_OK : OSR_FAILED;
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
    if ((abi != OSR_ABI_VERSION && abi != OSR_ABI_VERSION_VK) || !api) return OSR_UNSUPPORTED;
    api->abi_version = abi;
    if (abi == OSR_ABI_VERSION_VK) {   // api is the head of an OsrApi2
        auto* a2 = reinterpret_cast<OsrApi2*>(api);
        a2->PrepareVkDevice = api_prepare_vk;
        a2->FinishVkDevice = api_finish_vk;
    }
    api->Check = api_check;
    api->Create = api_create;
    api->Destroy = api_destroy;
    api->Evaluate = api_evaluate;
    api->GetInfo = api_info;
    api->GetLastError = api_last_error;
    return OSR_OK;
}
