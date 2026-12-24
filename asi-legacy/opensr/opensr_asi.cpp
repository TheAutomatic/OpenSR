// SPDX-License-Identifier: GPL-3.0-or-later
// OpenSR.asi: the OpenSR runtime (DLSS Super Resolution, presets K / L / M, D3D12, RX 9000 and RX 7000) inside an
// OptiScaler plugin, for OptiScaler builds without OpenSR built in. Hooks mode (onr_asi): the game's DLSS feature is
// created and evaluated here; anything this plugin refuses or fails on goes to OptiScaler, which then upscales as
// configured. Inside the OptiScaler OpenNR build the plugin stays off (that build loads OpenSrRuntime.dll itself).
#include "onr_asi/asi.h"
#include "onr_asi/ngx_hooks.h"
#include "onr_asi/nvdll.h"
#include "onr_asi/overlay.h"

#include "embed.hpp"
#include "opensr_api.h"

#include <d3d12.h>
#include <winternl.h>
#include <d3dkmthk.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace onr_asi;

namespace {

constexpr const char* kVersion = "0.3.3-asi";

const char* kDefaultIni =
    "; OpenSR plugin for OptiScaler (DLSS Super Resolution presets K / L / M on AMD RX 9000 and RX 7000).\r\n"
    "; Needs [Plugins] LoadAsiPlugins=true in OptiScaler.ini and the game's DLSS turned on.\r\n"
    "; Preset, Fast and HistoryFilter can also be changed in game, in the OpenSR sidebar beside OptiScaler's menu: it\r\n"
    "; opens and closes with OptiScaler's menu key (Insert), or alone with Ctrl+F10.\r\n"
    "[General]\r\n"
    "; false: the plugin does nothing at all, OptiScaler upscales as configured\r\n"
    "Enabled=true\r\n"
    "; false: starts off (OptiScaler upscales) and can be turned on in the sidebar; the sidebar's switch is saved here\r\n"
    "Active=true\r\n"
    "\r\n"
    "[OpenSR]\r\n"
    "; K, L, M, or auto (the preset the game asks for when it is K, L or M; otherwise K). RX 6000: K only\r\n"
    "Preset=auto\r\n"
    "; L / M fast profile (faster, a little softer); false = the exact profile\r\n"
    "Fast=true\r\n"
    "; L / M history filter as the RTX does it (true, slower) or the cheaper earlier filter (false)\r\n"
    "HistoryFilter=false\r\n"
    "; RX 9000 with HistoryFilter=false: the history read through the texture filter (faster, not the same bits);\r\n"
    "; false = the history in buffers\r\n"
    "HistoryTexture=true\r\n"
    "; auto (the game's flag, or [InitFlags] AutoExposure of OptiScaler.ini), true (always compute exposure),\r\n"
    "; false (use the game's exposure texture)\r\n"
    "AutoExposure=auto\r\n"
    "; key that turns OpenSR off / on while playing (OptiScaler's upscaler takes over); empty = none\r\n"
    "ToggleKey=Ctrl+F11\r\n"
    "; full path of an nvngx_dlss.dll to read the weights from; empty = search (the opensr folder first, then the\r\n"
    "; game's own). Any version is tried: 310.5 and newer carry K, L and M (310.2 and 310.3 K alone)\r\n"
    "DlssPath=\r\n"
    "\r\n"
    "[Overlay]\r\n"
    "; the plugin's own sidebar, and notices when OpenSR takes over or hands back to OptiScaler\r\n"
    "Enabled=true\r\n"
    "Notifications=true\r\n"
    "; the sidebar opens and closes with OptiScaler's menu: optiscaler = [Menu] ShortcutKey of OptiScaler.ini (Insert);\r\n"
    "; or a key of its own (F9, Ctrl+F7...), or none\r\n"
    "MenuKey=optiscaler\r\n"
    "; a second key that opens / closes the sidebar alone\r\n"
    "PanelKey=Ctrl+F10\r\n"
    "; where the notices show: top-right, top-left, bottom-right, bottom-left\r\n"
    "Position=top-right\r\n"
    "; sidebar size (0.75 to 2); Language: auto (the Windows language), or a file of opensr\\lang (pt-BR, zh-CN); Theme 0-5\r\n"
    "Scale=1.0\r\n"
    "Language=auto\r\n"
    "Theme=0\r\n"
    "\r\n"
    "[Log]\r\n"
    "Enabled=true\r\n";

struct Settings {
    bool history_tex = true;    // [OpenSR] HistoryTexture
    int auto_exposure = -1;   // -1 the game's flag ([InitFlags] AutoExposure of OptiScaler.ini first)
    int toggle_key = 0;
    std::wstring dlss_override;
};

Settings g_set;
int g_opt_preset = 0, g_opt_fast = 0, g_opt_filter = 0;   // panel options ([OpenSR] Preset, Fast, HistoryFilter)
std::atomic<uint32_t> g_gen{0};                            // bumped when one of them changes: contexts are made again
OsrApi g_api{};
std::mutex g_m;
bool g_checked = false, g_usable = false;
LUID g_luid{};
std::string g_reason, g_blocked;
std::wstring g_dlss;
std::string g_dlss_shown;   // the file the weights come from, its version and where it was found, for the panel

std::wstring data_dir() { return host().dir + L"\\opensr"; }

std::string narrow(const std::wstring& w) {
    std::string s;
    for (wchar_t c : w) s += c < 128 ? char(c) : '?';
    return s;
}

std::string runtime_error() {
    char t[256] = {};
    g_api.GetLastError(t, sizeof t);
    return t;
}

// The adapter's identity from the kernel: OptiScaler reports NVIDIA through DXGI in the game's process.
bool kmt_ids(const void* luid, osr::embed::AdapterIds& out) {
    D3DKMT_OPENADAPTERFROMLUID o{};
    memcpy(&o.AdapterLuid, luid, sizeof(LUID));
    if (D3DKMTOpenAdapterFromLuid(&o) != 0) return false;
    D3DKMT_QUERY_DEVICE_IDS q{};
    D3DKMT_UMD_DRIVER_VERSION v{};
    D3DKMT_ADAPTERREGISTRYINFO r{};
    D3DKMT_QUERYADAPTERINFO qi{};
    qi.hAdapter = o.hAdapter;
    qi.Type = KMTQAITYPE_PHYSICALADAPTERDEVICEIDS, qi.pPrivateDriverData = &q, qi.PrivateDriverDataSize = sizeof q;
    bool ok = D3DKMTQueryAdapterInfo(&qi) == 0;
    qi.Type = KMTQAITYPE_UMD_DRIVER_VERSION, qi.pPrivateDriverData = &v, qi.PrivateDriverDataSize = sizeof v;
    ok = ok && D3DKMTQueryAdapterInfo(&qi) == 0;
    qi.Type = KMTQAITYPE_ADAPTERREGISTRYINFO, qi.pPrivateDriverData = &r, qi.PrivateDriverDataSize = sizeof r;
    const bool named = D3DKMTQueryAdapterInfo(&qi) == 0;
    D3DKMT_CLOSEADAPTER c{o.hAdapter};
    D3DKMTCloseAdapter(&c);
    if (!ok) return false;
    out.vendor = q.DeviceIds.VendorID;
    out.device = q.DeviceIds.DeviceID;
    out.subsys = (q.DeviceIds.SubSystemID << 16) | q.DeviceIds.SubVendorID;
    out.revision = q.DeviceIds.RevisionID;
    out.umd = v.DriverVersion.QuadPart;
    out.name = named ? narrow(r.AdapterString) : "GPU";
    return true;
}

// The same bytes: a copy of a file already asked about gets the same answer from the runtime.
bool same_file(const std::wstring& a, const std::wstring& b) {
    std::error_code ec;
    const auto n = fs::file_size(a, ec);
    if (ec || n != fs::file_size(b, ec) || ec) return false;
    FILE *fa = _wfopen(a.c_str(), L"rb"), *fb = _wfopen(b.c_str(), L"rb");
    bool same = fa && fb;
    std::vector<char> ba(1 << 20), bb(1 << 20);
    while (same) {
        const size_t ra = fread(ba.data(), 1, ba.size(), fa), rb = fread(bb.data(), 1, bb.size(), fb);
        same = ra == rb && memcmp(ba.data(), bb.data(), ra) == 0;
        if (ra < ba.size()) break;
    }
    if (fa) fclose(fa);
    if (fb) fclose(fb);
    return same;
}

// Asks the runtime once per adapter whether it runs here, with the first nvngx_dlss.dll it accepts. Every file found
// is a candidate whatever its version: the runtime finds the weights by content and checks them by SHA-256.
bool usable(LUID luid) {
    std::lock_guard<std::mutex> l(g_m);
    if (!g_blocked.empty()) return false;
    if (g_checked && luid.LowPart == g_luid.LowPart && luid.HighPart == g_luid.HighPart) return g_usable;
    g_checked = true, g_luid = luid, g_usable = false, g_dlss.clear(), g_dlss_shown.clear();
    DllSearch s{L"nvngx_dlss.dll", data_dir(), {L"nvngx_dlssd", L"nvngx_dlssg"}, g_set.dlss_override};
    const auto found = find_nvidia_dll(s);
    std::string first;
    int32_t rc = OSR_UNSUPPORTED;
    std::vector<std::wstring> asked;
    for (const auto& c : found) {
        const std::string ver = c.version.empty() ? "no version" : c.version;
        const auto twin = std::find_if(asked.begin(), asked.end(), [&](const std::wstring& a) { return same_file(a, c.path); });
        if (twin != asked.end()) {
            log("nvngx_dlss.dll %s (%s, version %s): the same file as %s, not asked again", narrow(c.path).c_str(), c.source,
                ver.c_str(), narrow(*twin).c_str());
            continue;
        }
        asked.push_back(c.path);
        rc = g_api.Check(&luid, c.path.c_str());
        const std::string why = rc == OSR_OK ? std::string() : runtime_error();
        log("nvngx_dlss.dll %s (%s, version %s): %s", narrow(c.path).c_str(), c.source, ver.c_str(), rc == OSR_OK ? "accepted" : why.c_str());
        if (rc == OSR_OK) {
            g_dlss = c.path;
            g_dlss_shown = narrow(fs::path(c.path).filename().wstring()) + " " + ver + " (" + c.source + ")";
            break;
        }
        if (first.empty()) first = why + " (version " + ver + ", " + c.source + ")";
        if (why.find("nvngx_dlss") == std::string::npos) break;   // the GPU is refused: no DLL changes that
    }
    if (asked.empty()) {   // still ask about the GPU, for the log
        rc = g_api.Check(&luid, nullptr);
        const std::string why = rc == OSR_OK ? std::string() : runtime_error();
        g_reason = !why.empty() ? why : !first.empty() ? first
                                       : "no nvngx_dlss.dll found (one of 310.5 or newer, as most recent games ship; or put one "
                                         "in the opensr folder beside OptiScaler)";
        log("not usable: %s", g_reason.c_str());
        return false;
    }
    if (rc != OSR_OK) {
        g_reason = first;
        log("not usable: %s", g_reason.c_str());
        return false;
    }
    g_usable = true;
    g_reason.clear();
    log("usable on adapter %08X:%08X, weights from %s: %s", unsigned(luid.HighPart), luid.LowPart, narrow(g_dlss).c_str(),
        g_dlss_shown.c_str());
    return true;
}

// sidebar status lines: "Label\tvalue"
std::string row(const char* label, const std::string& value) { return std::string(label) + "\t" + value + "\n"; }

std::string weights_row() {
    std::lock_guard<std::mutex> l(g_m);
    return g_dlss_shown.empty() ? std::string() : row(ONR_T("Weights"), g_dlss_shown);
}

void status_refused(const std::string& why) {
    ui::set_status(row(ONR_T("State"), std::string("!") + ONR_T("Not used: OptiScaler upscales")) + row(ONR_T("Reason"), why) + weights_row());
}

void block(const std::string& why) {
    std::lock_guard<std::mutex> l(g_m);
    if (g_blocked.empty()) g_blocked = why;
    g_usable = false;
    log("off for this session: %s", why.c_str());
}

struct Ctx {
    void* osr = nullptr;
    uint32_t mw = 0, mh = 0, ow = 0, oh = 0, preset = 0, gen = 0;
    int flags = 0;   // the game's create flags after OptiScaler.ini's [InitFlags] overrides
    bool auto_exposure = false, unreal = false, warn_ldr = false;
    uint64_t frames = 0;
};

const char* preset_name(uint32_t p) { return p == OSR_PRESET_M ? "M" : p == OSR_PRESET_L ? "L" : "K"; }

uint32_t preset_for(const ngx::Parameter* p) {
    const std::string w = ui::option_word(g_opt_preset);
    if (w == "K") return OSR_PRESET_K;
    if (w == "L") return OSR_PRESET_L;
    if (w == "M") return OSR_PRESET_M;
    int q = ngx::kMaxQuality;
    ngx::get_int(p, "PerfQualityValue", q);
    const char* mode = q == ngx::kMaxPerf ? "Performance" : q == ngx::kBalanced ? "Balanced" : q == ngx::kUltraPerformance ? "UltraPerformance"
                       : q == ngx::kUltraQuality ? "UltraQuality" : q == ngx::kDlaa ? "DLAA" : "Quality";
    unsigned hint = 0;
    ngx::get_uint(p, (std::string("DLSS.Hint.Render.Preset.") + mode).c_str(), hint);
    return hint == ngx::kPresetL ? OSR_PRESET_L : hint == ngx::kPresetM ? OSR_PRESET_M : OSR_PRESET_K;
}

// OptiScaler.ini's [InitFlags] overrides of the game's flags, as OptiScaler applies them to its own upscalers (and the
// OpenNR build to OpenSR): HDR, DepthInverted, JitterCancellation, DisplayResolution (= no MVLowRes), AutoExposure.
int init_flags(int f) {
    const auto over = [&](const char* key, int bit, bool inverted) {
        const std::string v = host_ini_string("InitFlags", key);
        if (_stricmp(v.c_str(), "true") == 0) f = inverted ? f & ~bit : f | bit;
        else if (_stricmp(v.c_str(), "false") == 0) f = inverted ? f | bit : f & ~bit;
    };
    over("HDR", ngx::kFlagIsHdr, false);
    over("DepthInverted", ngx::kFlagDepthInverted, false);
    over("JitterCancellation", ngx::kFlagMvJittered, false);
    over("DisplayResolution", ngx::kFlagMvLowRes, true);
    over("AutoExposure", ngx::kFlagAutoExposure, false);
    return f;
}

bool is_unreal() {
    if (ngx_init().engine == ngx::kEngineUnreal) return true;
    wchar_t exe[MAX_PATH] = {};
    GetModuleFileNameW(nullptr, exe, MAX_PATH);
    const std::wstring n = fs::path(exe).filename().wstring();
    return n.size() > 19 && _wcsicmp(n.c_str() + n.size() - 19, L"-Win64-Shipping.exe") == 0;
}

ID3D12Device* device_of(ID3D12GraphicsCommandList* list) {
    ID3D12Device* dev = nullptr;
    if (list) list->GetDevice(IID_PPV_ARGS(&dev));
    if (!dev && (dev = ngx_init().device) != nullptr) dev->AddRef();
    return dev;
}

// A runtime context for c with the panel's options as they are now (preset from them or the game's hint)
bool open(Ctx& c, ID3D12Device* dev, const ngx::Parameter* p, void*& out, uint32_t& preset, std::string& why) {
    preset = preset_for(p);
    const std::wstring dd = data_dir(), lp = host().dir + L"\\opensr.log";   // as with the DLL; the plugin logs to OpenSR-plugin.log
    OsrCreateInfo ci{};
    ci.size = sizeof ci;
    ci.preset = preset;
    ci.backend = OSR_BACKEND_D3D12;
    ci.d3d12_device = dev;
    ci.max_render_width = c.mw, ci.max_render_height = c.mh, ci.output_width = c.ow, ci.output_height = c.oh;
    ci.dlss_path = g_dlss.c_str();
    ci.data_dir = dd.c_str();
    ci.log_path = lp.c_str();
    const int f = c.flags;
    ci.flags = ((f & ngx::kFlagIsHdr) ? OSR_CREATE_HDR : 0) | ((f & ngx::kFlagMvLowRes) ? OSR_CREATE_MV_LOW_RES : 0) |
               ((f & ngx::kFlagDepthInverted) ? OSR_CREATE_DEPTH_INVERTED : 0) | ((f & ngx::kFlagMvJittered) ? OSR_CREATE_MV_JITTERED : 0) |
               (c.auto_exposure ? OSR_CREATE_AUTO_EXPOSURE : 0);
    const bool fast = ui::option_word(g_opt_fast) == "true", rtx_filter = ui::option_word(g_opt_filter) == "true";
    ci.options = OSR_OPTION_GIVEN | (fast ? OSR_OPTION_FAST : 0) | (rtx_filter ? 0 : OSR_OPTION_FILTER_FAST) |
                 (g_set.history_tex ? OSR_OPTION_HISTORY_TEX : 0);
    out = nullptr;
    int32_t rc = g_api.Create(&ci, &out);
    if (rc == OSR_INVALID_ARGUMENT && preset != OSR_PRESET_K && runtime_error().find("preset K only") != std::string::npos) {
        log("preset %s: %s, K instead", preset_name(preset), runtime_error().c_str());
        preset = ci.preset = OSR_PRESET_K;
        rc = g_api.Create(&ci, &out);
    }
    if (rc == OSR_OK && out) return true;
    why = "Create: " + runtime_error();
    // a refusal of these inputs (LDR colour, display-size motion vectors on a preset without them, sizes) is this
    // feature's; anything else stops OpenSR for the session
    if (rc != OSR_INVALID_ARGUMENT) block(why);
    return false;
}

void* create(ID3D12GraphicsCommandList* list, ngx::Parameter* p, std::string& why) {
    {
        std::lock_guard<std::mutex> l(g_m);
        if (!g_blocked.empty()) {
            why = "off for this session: " + g_blocked;
            return nullptr;
        }
    }
    ID3D12Device* dev = device_of(list);
    if (!dev) {
        why = "no D3D12 device";
        return nullptr;
    }
    const LUID luid = dev->GetAdapterLuid();
    unsigned rw = 0, rh = 0, ow = 0, oh = 0;
    int game = 0;
    ngx::get_uint(p, "Width", rw), ngx::get_uint(p, "Height", rh), ngx::get_uint(p, "OutWidth", ow), ngx::get_uint(p, "OutHeight", oh);
    ngx::get_int(p, "DLSS.Feature.Create.Flags", game);
    if (!rw || !rh || !ow || !oh)
        why = "no render or output size";
    else if (rw > ow || rh > oh)
        why = "render size " + std::to_string(rw) + "x" + std::to_string(rh) + " above the output";
    else if (ow > 8192 || oh > 8192)
        why = "output above 8192";
    else if (!usable(luid))
        why = "not usable: " + g_reason;
    if (!why.empty()) {
        dev->Release();
        status_refused(why);
        return nullptr;
    }

    auto c = std::make_unique<Ctx>();
    c->mw = rw, c->mh = rh, c->ow = ow, c->oh = oh;
    const int flags = c->flags = init_flags(game);
    if (flags != game) log("OptiScaler.ini [InitFlags] overrides: create flags 0x%X -> 0x%X", unsigned(game), unsigned(flags));
    c->auto_exposure = g_set.auto_exposure >= 0 ? g_set.auto_exposure == 1 : (flags & ngx::kFlagAutoExposure) != 0;
    c->unreal = is_unreal();
    c->gen = g_gen;
    ui::set_status(row(ONR_T("State"), std::string("~") + ONR_T("Starting")) + weights_row());
    const bool ok = open(*c, dev, p, c->osr, c->preset, why);
    dev->Release();
    if (!ok) {
        status_refused(why);
        return nullptr;
    }
    const char* pn = preset_name(c->preset);
    log("OpenSR active: preset %s, %ux%u -> %ux%u, colour %s, depth %s, MV %s %s, exposure %s%s", pn, rw, rh, ow, oh,
        (flags & ngx::kFlagIsHdr) ? "HDR" : "LDR", (flags & ngx::kFlagDepthInverted) ? "reversed Z" : "standard Z",
        (flags & ngx::kFlagMvLowRes) ? "render-size" : "display-size", (flags & ngx::kFlagMvJittered) ? "jittered" : "not jittered",
        c->auto_exposure ? "auto" : "the game's texture", c->unreal ? ", Unreal states" : "");
    ui::notify("on: preset %s, %ux%u -> %ux%u, weights from %s", pn, rw, rh, ow, oh, g_dlss_shown.c_str());
    c->warn_ldr = !(flags & ngx::kFlagIsHdr);
    return c.release();
}

// The panel changed an option: a new context with the same sizes and flags, the old one goes two seconds later.
void remake(Ctx& c, ID3D12GraphicsCommandList* list, const ngx::Parameter* p) {
    c.gen = g_gen;
    ID3D12Device* dev = device_of(list);
    if (!dev) return;
    void* fresh = nullptr;
    uint32_t preset = 0;
    std::string why;
    ui::set_status(row(ONR_T("State"), std::string("~") + ONR_T("Applying the change")) + weights_row());
    const bool ok = open(c, dev, p, fresh, preset, why);
    dev->Release();
    if (!ok) {
        log("options not applied: %s", why.c_str());
        ui::notify("could not apply the change: %s", why.c_str());
        return;
    }
    void* old = c.osr;
    c.osr = fresh, c.preset = preset, c.frames = 0;
    std::thread([old] {
        std::this_thread::sleep_for(std::chrono::seconds(2));
        g_api.Destroy(old);
    }).detach();
    log("options applied: preset %s", preset_name(preset));
}

D3D12_RESOURCE_STATES barrier(const char* key, D3D12_RESOURCE_STATES fallback) {
    const std::string v = host_ini_string("Hotfix", key);
    char* end = nullptr;
    const long n = v.empty() ? -1 : strtol(v.c_str(), &end, 0);
    return n >= 0 && end && *end == '\0' ? D3D12_RESOURCE_STATES(n) : fallback;
}

void transition(ID3D12GraphicsCommandList* l, ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
    D3D12_RESOURCE_BARRIER x{};
    x.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    x.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, a, b};
    l->ResourceBarrier(1, &x);
}

bool evaluate(void* ctx, ID3D12GraphicsCommandList* list, ngx::Parameter* p, std::string& why) {
    auto* c = static_cast<Ctx*>(ctx);
    if (!list) {
        why = "no command list";
        return false;
    }
    if (c->gen != g_gen) remake(*c, list, p);
    if (c->frames % 30 == 0) {
        OsrInfo info{};
        info.size = sizeof info;
        if (g_api.GetInfo(c->osr, &info) == OSR_OK) {
            if (c->frames % 600 == 0)
                log("%s, %u frames, GPU %.2f ms (avg %.2f: copies %.2f, input %.2f, network %.2f, output %.2f), network %ux%u",
                    info.message, info.frames, info.gpu_ms_last, info.gpu_ms_average, info.gpu_ms_parts[0], info.gpu_ms_parts[1],
                    info.gpu_ms_parts[2], info.gpu_ms_parts[3], info.network_width, info.network_height);
            if (info.state == OSR_STATE_FAILED) {
                why = std::string("the runtime failed: ") + info.message;
                block(why);
                return false;
            }
            char res[96], gpu[64] = "", parts[128] = "";
            snprintf(res, sizeof res, "%ux%u -> %ux%u, %s", c->mw, c->mh, c->ow, c->oh, (c->flags & ngx::kFlagIsHdr) ? "HDR" : "LDR");
            if (info.gpu_ms_average > 0) {
                snprintf(gpu, sizeof gpu, "%.2f ms", info.gpu_ms_average);
                snprintf(parts, sizeof parts, "%.2f / %.2f / %.2f / %.2f ms", info.gpu_ms_parts[0], info.gpu_ms_parts[1], info.gpu_ms_parts[2],
                         info.gpu_ms_parts[3]);
            }
            const bool fast = c->preset != OSR_PRESET_K && ui::option_word(g_opt_fast) == "true";
            const std::string preset = std::string(preset_name(c->preset)) + (ui::option_word(g_opt_preset) == "auto" ? " (auto)" : "") +
                                       (c->preset == OSR_PRESET_K ? "" : fast ? ", fast" : ", exact");
            ui::set_status(row(ONR_T("State"), std::string("+") + ONR_T("Active")) + row(ONR_T("Preset"), preset) + row(ONR_T("Resolution"), res) +
                           row(ONR_T("GPU time"), gpu[0] ? gpu : ONR_T("measuring")) +
                           (parts[0] ? row(ONR_T("Copies / input / network / output"), parts) : std::string()) + weights_row() +
                           (info.message[0] ? row(ONR_T("Runtime"), info.message) : std::string()));
        }
    }
    ID3D12Resource* color = ngx::get_d3d12(p, "Color");
    ID3D12Resource* depth = ngx::get_d3d12(p, "Depth");
    ID3D12Resource* motion = ngx::get_d3d12(p, "MotionVectors");
    ID3D12Resource* output = ngx::get_d3d12(p, "Output");
    ID3D12Resource* exposure = c->auto_exposure ? nullptr : ngx::get_d3d12(p, "ExposureTexture");
    const bool lowres = (c->flags & ngx::kFlagMvLowRes) != 0;
    if (!color || (!depth && (lowres || c->preset != OSR_PRESET_K)) || !motion || !output) {
        why = std::string("the game gave no ") + (!color ? "colour" : !motion ? "motion vectors" : !depth ? "depth" : "output");
        return false;
    }

    // The states DLSS takes (inputs readable by compute, output a UAV); OptiScaler.ini's [Hotfix] barriers say
    // otherwise, and Unreal keeps the colour as a render target and the motion vectors as a UAV.
    const auto read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    struct Move {
        ID3D12Resource* r;
        D3D12_RESOURCE_STATES from, to;
    };
    const Move moves[] = {{color, barrier("ColorResourceBarrier", c->unreal ? D3D12_RESOURCE_STATE_RENDER_TARGET : read), read},
                          {motion, barrier("MotionVectorResourceBarrier", c->unreal ? uav : read), read},
                          {depth, barrier("DepthResourceBarrier", read), read},
                          {exposure, barrier("ExposureResourceBarrier", read), read},
                          {output, barrier("OutputResourceBarrier", uav), uav}};

    OsrFrame f{};
    f.size = sizeof f;
    unsigned w = 0, h = 0;
    if (!ngx::get_uint(p, "DLSS.Render.Subrect.Dimensions.Width", w) || !ngx::get_uint(p, "DLSS.Render.Subrect.Dimensions.Height", h) || !w || !h)
        w = c->mw, h = c->mh, ngx::get_uint(p, "Width", w), ngx::get_uint(p, "Height", h);
    f.render_width = std::min<uint32_t>(w, c->mw);
    f.render_height = std::min<uint32_t>(h, c->mh);
    ngx::get_float(p, "Jitter.Offset.X", f.jitter_x);
    ngx::get_float(p, "Jitter.Offset.Y", f.jitter_y);
    if (!std::isfinite(f.jitter_x)) f.jitter_x = 0;
    if (!std::isfinite(f.jitter_y)) f.jitter_y = 0;
    // missing, non-finite or zero counts as one, as NGX does; a negative component is the game's axis
    const auto one = [&](const char* key, float& v, bool positive) {
        if (!ngx::get_float(p, key, v) || !std::isfinite(v) || (positive ? v <= 0 : v == 0)) v = 1.0f;
    };
    one("MV.Scale.X", f.mv_scale_x, false);
    one("MV.Scale.Y", f.mv_scale_y, false);
    one("DLSS.Pre.Exposure", f.pre_exposure, true);
    one("DLSS.Exposure.Scale", f.exposure_scale, true);
    unsigned reset = 0;
    if (ngx::get_uint(p, "Reset", reset) && reset == 1) f.flags |= OSR_FRAME_RESET;
    const auto sub = [&](OsrTexture& t, ID3D12Resource* r, uint32_t state, const char* kx, const char* ky) {
        t.resource = r, t.state = state;
        unsigned x = 0, y = 0;
        ngx::get_uint(p, kx, x), ngx::get_uint(p, ky, y);
        t.x = x, t.y = y;
    };
    sub(f.color, color, read, "DLSS.Input.Color.Subrect.Base.X", "DLSS.Input.Color.Subrect.Base.Y");
    sub(f.depth, depth, read, "DLSS.Input.Depth.Subrect.Base.X", "DLSS.Input.Depth.Subrect.Base.Y");
    sub(f.motion, motion, read, "DLSS.Input.MV.Subrect.Base.X", "DLSS.Input.MV.Subrect.Base.Y");
    f.exposure = {exposure, uint32_t(read), 0, 0};
    sub(f.output, output, uav, "DLSS.Output.Subrect.Base.X", "DLSS.Output.Subrect.Base.Y");

    for (const auto& m : moves)
        if (m.r && m.from != m.to) transition(list, m.r, m.from, m.to);
    const int32_t rc = g_api.Evaluate(c->osr, &f, list);
    for (const auto& m : moves)
        if (m.r && m.from != m.to) transition(list, m.r, m.to, m.from);
    if (rc != OSR_OK) {
        why = "Evaluate: " + runtime_error();
        block(why);
        return false;
    }
    if (c->warn_ldr) {
        c->warn_ldr = false;
        const auto fmt = color->GetDesc().Format;
        if (fmt == DXGI_FORMAT_R16G16B16A16_FLOAT || fmt == DXGI_FORMAT_R11G11B10_FLOAT || fmt == DXGI_FORMAT_R32G32B32A32_FLOAT)
            // the DLL gets the same flag from the game; some games mark a second, small feature (a menu preview) so
            log("note: the game marks this feature LDR with a floating-point colour (the DLSS DLL gets the same flag); "
                "only if the picture looks flat, set [InitFlags] HDR=true in OptiScaler.ini");
    }
    if (c->frames == 0)
        log("first frame %ux%u -> %ux%u, formats colour %d depth %d motion %d output %d exposure %d, pre-exposure %.3f, MV scale %.1f x %.1f",
            f.render_width, f.render_height, c->ow, c->oh, int(color->GetDesc().Format), depth ? int(depth->GetDesc().Format) : -1,
            int(motion->GetDesc().Format), int(output->GetDesc().Format), exposure ? int(exposure->GetDesc().Format) : -1, f.pre_exposure,
            f.mv_scale_x, f.mv_scale_y);
    ++c->frames;
    return true;
}

void release(void* ctx) {
    auto* c = static_cast<Ctx*>(ctx);
    // the game releases a feature without waiting for its lists: the context goes two seconds later
    std::thread([c] {
        std::this_thread::sleep_for(std::chrono::seconds(2));
        g_api.Destroy(c->osr);
        delete c;
    }).detach();
}

bool start(const Host& h) {
    if (h.kind == HostKind::OurFork) {
        log("the OptiScaler OpenNR build has OpenSR built in (OpenSrRuntime.dll): this plugin stays off");
        return false;
    }
    if (OsrGetApi(OSR_ABI_VERSION, &g_api) != OSR_OK) return false;
    osr::embed::root = h.dir;   // opensr\ (and opensr-gfx11\ for RX 7000, opensr-gfx103\ for RX 6000) beside OptiScaler, as with the DLL
    osr::embed::adapter_ids = kmt_ids;

    // the panel's options, read from the ini here (ini words: Preset auto/K/L/M, Fast true/false, HistoryFilter false/true)
    g_opt_preset = ui::add_option({ONR_T("Preset"), "OpenSR", "Preset", {"auto", "K", "L", "M"}, {ONR_T("Auto (the game's choice)"), "K", "L", "M"}, 0, "",
                                   ONR_T("K is the lightest; L and M are sharper and cost more GPU time. Auto: the preset the game asks for, K when it "
                                         "asks for another one.")});
    g_opt_fast = ui::add_option({ONR_T("Fast profile (L / M)"), "OpenSR", "Fast", {"true", "false"}, {}, 0, "",
                                 ONR_T("Faster and a little softer. Off: the exact profile.")});
    g_opt_filter = ui::add_option({ONR_T("RTX history filter (L / M)"), "OpenSR", "HistoryFilter", {"false", "true"}, {}, 0, "",
                                   ONR_T("The history filter as the RTX runs it, slower. Off: the cheaper earlier filter.")});
    ui::on_change([](int, int) { ++g_gen; });
    ui::set_status(row(ONR_T("State"), ONR_T("Waiting for the game's DLSS")));
    const std::string ae = ini_string("OpenSR", "AutoExposure", "auto");
    g_set.auto_exposure = ae == "true" ? 1 : ae == "false" ? 0 : -1;
    g_set.toggle_key = parse_key(ini_string("OpenSR", "ToggleKey", "Ctrl+F11"));
    g_set.history_tex = ini_string("OpenSR", "HistoryTexture", "true") != "false";
    const std::string dp = ini_string("OpenSR", "DlssPath", "");
    g_set.dlss_override = widen(dp.c_str());
    log("settings: preset %s, fast %s, RTX history filter %s, auto exposure %s, toggle key %s, data %s", ui::option_word(g_opt_preset).c_str(),
        ui::option_word(g_opt_fast).c_str(), ui::option_word(g_opt_filter).c_str(), ae.c_str(), key_name(g_set.toggle_key).c_str(),
        narrow(data_dir()).c_str());
    return install_ngx_d3d12(h.module, {ngx::kSuperSampling, 0x4F535200u, create, evaluate, release, g_set.toggle_key});
}

const Mod g_mod{"OpenSR", kVersion, kDefaultIni, start, ONR_T("DLSS Super Resolution"), ONR_T("OptiScaler upscales")};

}  // namespace

ONR_ASI_ENTRY(g_mod)
