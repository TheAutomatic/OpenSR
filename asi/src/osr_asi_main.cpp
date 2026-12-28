// SPDX-License-Identifier: GPL-3.0-or-later
// opensr-amd.asi: Native OptiScaler Plugin API v3 DLSS Super Resolution provider (OptiProvider_Dlss)
// with statically linked OpenSR runtime (D3D12, presets K / L / M on AMD RX 9000 & RX 7000).
// Provider lifecycle, exit guards, and MinGW<->MSVC NGX ABI adapted from OpenRR (asi/src/rr_asi_main.cpp).
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <combaseapi.h>

#include "MinHook.h"
#include "embed.hpp"
#include "opensr_api.h"
#include "optiscaler_plugin.h"
#include "osr_ngx_abi.hpp"
#include "osr_opti_plugin.hpp"
#include "path_u8.hpp"
#include "stack_guard.hpp"
#include "unreal_states.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifndef OPENSR_BUILD_STAMP
#define OPENSR_BUILD_STAMP "dev"
#endif

#ifdef _MSC_VER
#include <intrin.h>
#define OSR_RETURN_ADDRESS() _ReturnAddress()
#else
#define OSR_RETURN_ADDRESS() __builtin_return_address(0)
#endif

namespace fs = std::filesystem;

namespace {

// ---- Globals & Logging ----
HMODULE g_self = nullptr;
HMODULE g_host = nullptr;
std::wstring g_host_dir;
std::wstring g_data_dir;   // <host_dir>\opensr-amd (or <host_dir>\opensr fallback)
std::wstring g_spv_dir;    // <data_dir>\shaders (or <host_dir>\opensr fallback)

std::mutex g_log_m;
FILE* g_logf = nullptr;

std::once_flag g_init_once;
std::atomic<bool> g_initialized{false};
std::atomic<bool> g_exiting{false};
std::atomic<bool> g_terminate_logged{false};
std::atomic<bool> g_mh_inited{false};

OsrApi g_api{};
bool g_api_ok = false;

std::mutex g_state_m;
bool g_checked = false;
bool g_usable = false;
LUID g_checked_luid{};
std::string g_unusable_reason;
std::string g_blocked_reason;
std::wstring g_dlss_path;
std::string g_dlss_shown;
std::vector<std::wstring> g_ngx_feature_paths;
std::atomic<int> g_ngx_engine{NVSDK_NGX_ENGINE_TYPE_CUSTOM};
ID3D12Device* g_last_device = nullptr;

std::mutex g_status_m;
osr::plugin::Status g_status{};

void open_log_locked() {
    if (g_logf || g_host_dir.empty()) return;
    const std::wstring lp = g_host_dir + L"\\opensr-amd.log";
    g_logf = _wfopen(lp.c_str(), L"a");
}

void flush_log() {
    std::lock_guard<std::mutex> l(g_log_m);
    if (g_logf) fflush(g_logf);
}

void log_v(const char* fmt, va_list ap) {
    char buf[1536];
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    SYSTEMTIME t;
    GetLocalTime(&t);
    std::lock_guard<std::mutex> l(g_log_m);
    open_log_locked();
    if (g_logf) {
        std::fprintf(g_logf, "%02u:%02u:%02u.%03u %s\n", t.wHour, t.wMinute, t.wSecond, t.wMilliseconds, buf);
        std::fflush(g_logf);
    }
}

void log_msg(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    log_v(fmt, ap);
    va_end(ap);
}

std::string runtime_error() {
    if (!g_api_ok || !g_api.GetLastError) return {};
    char buf[256] = {};
    g_api.GetLastError(buf, sizeof buf);
    return buf;
}

void set_status_error(const std::string& err) {
    std::lock_guard<std::mutex> l(g_status_m);
    g_status.error = err;
    if (!g_dlss_shown.empty()) g_status.weights_source = g_dlss_shown;
}

void block_session(const std::string& why) {
    {
        std::lock_guard<std::mutex> l(g_state_m);
        if (g_blocked_reason.empty()) g_blocked_reason = why;
        g_usable = false;
    }
    set_status_error(why);
    log_msg("[opensr] disabled for this session: %s", why.c_str());
}

// ---- Path resolution (supports opensr-amd\shaders, RE9 _storage_ parent, and legacy opensr\) ----
void resolve_directories(HMODULE host_mod) {
    g_host = host_mod;
    const std::wstring host_file = osr::u8::module_file_w(host_mod);
    if (!host_file.empty()) {
        g_host_dir = fs::path(host_file).parent_path().wstring();
    } else {
        const std::wstring self_file = osr::u8::module_file_w(g_self);
        fs::path p = fs::path(self_file).parent_path();
        if (_wcsicmp(p.filename().c_str(), L"plugins") == 0) p = p.parent_path();
        g_host_dir = p.wstring();
    }

    auto probe_root = [](const fs::path& base) -> std::pair<fs::path, fs::path> {
        std::error_code ec;
        if (fs::exists(base / L"opensr-amd" / L"shaders" / L"osr_pack.spv", ec))
            return {base / L"opensr-amd", base / L"opensr-amd" / L"shaders"};
        if (fs::exists(base / L"opensr" / L"osr_pack.spv", ec))
            return {base / L"opensr", base / L"opensr"};
        return {};
    };

    const fs::path hdir(g_host_dir);
    auto [dd, sd] = probe_root(hdir);
    if (sd.empty() && _wcsicmp(hdir.filename().c_str(), L"_storage_") == 0) {
        std::tie(dd, sd) = probe_root(hdir.parent_path());
    }
    if (sd.empty()) {
        // Check beside opensr-amd.asi parent (e.g. <game>/OptiScaler/plugins/opensr-amd.asi -> <game>/opensr-amd)
        const std::wstring self_file = osr::u8::module_file_w(g_self);
        if (!self_file.empty()) {
            fs::path p = fs::path(self_file).parent_path();
            for (int up = 0; up < 3 && sd.empty(); ++up) {
                std::tie(dd, sd) = probe_root(p);
                p = p.parent_path();
            }
        }
    }
    if (sd.empty()) {
        dd = hdir / L"opensr-amd";
        sd = dd / L"shaders";
    }
    g_data_dir = dd.wstring();
    g_spv_dir = sd.wstring();
}

// ---- Kernel adapter identity via gdi32 D3DKMT (immune to DXGI NVIDIA spoofing) ----
bool kmt_ids(const void* luid_ptr, osr::embed::AdapterIds& out) {
    if (!luid_ptr) return false;
    struct KmtOpenAdapterFromLuid {
        LUID AdapterLuid;
        UINT hAdapter;
    };
    struct KmtCloseAdapter {
        UINT hAdapter;
    };
    struct KmtQueryAdapterInfo {
        UINT hAdapter;
        UINT Type;
        void* pPrivateDriverData;
        UINT PrivateDriverDataSize;
    };
    struct KmtDeviceIds {
        UINT VendorID;
        UINT DeviceID;
        UINT SubVendorID;
        UINT SubSystemID;
        UINT RevisionID;
        UINT BusType;
    };
    struct KmtPhysicalAdapterDeviceIds {
        UINT PhysicalAdapterIndex;
        KmtDeviceIds DeviceIds;
    };
    struct KmtUmdDriverVersion {
        LARGE_INTEGER DriverVersion;
    };
    struct KmtAdapterRegistryInfo {
        WCHAR AdapterString[260];
        WCHAR BiosString[260];
        WCHAR DacType[260];
        WCHAR ChipType[260];
    };
    constexpr UINT kUmdDriverVersion = 18;
    constexpr UINT kAdapterRegistryInfo = 8;
    constexpr UINT kPhysicalAdapterDeviceIds = 31;

    using PfnOpen = LONG(APIENTRY*)(KmtOpenAdapterFromLuid*);
    using PfnQuery = LONG(APIENTRY*)(const KmtQueryAdapterInfo*);
    using PfnClose = LONG(APIENTRY*)(const KmtCloseAdapter*);

    HMODULE gdi = GetModuleHandleW(L"gdi32.dll");
    if (!gdi) gdi = LoadLibraryW(L"gdi32.dll");
    if (!gdi) return false;
    auto fn_open = reinterpret_cast<PfnOpen>(GetProcAddress(gdi, "D3DKMTOpenAdapterFromLuid"));
    auto fn_query = reinterpret_cast<PfnQuery>(GetProcAddress(gdi, "D3DKMTQueryAdapterInfo"));
    auto fn_close = reinterpret_cast<PfnClose>(GetProcAddress(gdi, "D3DKMTCloseAdapter"));
    if (!fn_open || !fn_query || !fn_close) return false;

    KmtOpenAdapterFromLuid o{};
    std::memcpy(&o.AdapterLuid, luid_ptr, sizeof(LUID));
    if (fn_open(&o) != 0) return false;

    KmtPhysicalAdapterDeviceIds q{};
    KmtUmdDriverVersion v{};
    KmtAdapterRegistryInfo r{};
    KmtQueryAdapterInfo qi{};
    qi.hAdapter = o.hAdapter;

    qi.Type = kPhysicalAdapterDeviceIds;
    qi.pPrivateDriverData = &q;
    qi.PrivateDriverDataSize = sizeof q;
    bool ok = fn_query(&qi) == 0;

    qi.Type = kUmdDriverVersion;
    qi.pPrivateDriverData = &v;
    qi.PrivateDriverDataSize = sizeof v;
    ok = ok && fn_query(&qi) == 0;

    qi.Type = kAdapterRegistryInfo;
    qi.pPrivateDriverData = &r;
    qi.PrivateDriverDataSize = sizeof r;
    const bool named = fn_query(&qi) == 0;

    KmtCloseAdapter c{o.hAdapter};
    fn_close(&c);
    if (!ok) return false;

    out.vendor = q.DeviceIds.VendorID;
    out.device = q.DeviceIds.DeviceID;
    out.subsys = (q.DeviceIds.SubSystemID << 16) | q.DeviceIds.SubVendorID;
    out.revision = q.DeviceIds.RevisionID;
    out.umd = v.DriverVersion.QuadPart;
    out.name = named ? osr::u8::narrow(r.AdapterString) : "GPU";
    return true;
}

// ---- nvngx_dlss.dll discovery (wide paths, never bundled) ----
struct DllCandidate {
    std::wstring path;
    const char* source = "";
    std::string version;
};

std::string file_version_str(const std::wstring& path) {
    DWORD dummy = 0;
    const DWORD n = GetFileVersionInfoSizeW(path.c_str(), &dummy);
    if (!n) return {};
    std::vector<uint8_t> buf(n);
    VS_FIXEDFILEINFO* fi = nullptr;
    UINT len = 0;
    if (!GetFileVersionInfoW(path.c_str(), 0, n, buf.data()) ||
        !VerQueryValueW(buf.data(), L"\\", reinterpret_cast<void**>(&fi), &len) || !fi)
        return {};
    char v[64];
    std::snprintf(v, sizeof v, "%u.%u.%u.%u",
                  HIWORD(fi->dwFileVersionMS), LOWORD(fi->dwFileVersionMS),
                  HIWORD(fi->dwFileVersionLS), LOWORD(fi->dwFileVersionLS));
    return v;
}

bool same_file_bytes(const std::wstring& a, const std::wstring& b) {
    std::error_code ec;
    const auto na = fs::file_size(a, ec);
    if (ec) return false;
    const auto nb = fs::file_size(b, ec);
    if (ec || na != nb) return false;
    FILE* fa = _wfopen(a.c_str(), L"rb");
    FILE* fb = _wfopen(b.c_str(), L"rb");
    bool same = fa && fb;
    std::vector<char> ba(1 << 20), bb(1 << 20);
    while (same) {
        const size_t ra = std::fread(ba.data(), 1, ba.size(), fa);
        const size_t rb = std::fread(bb.data(), 1, bb.size(), fb);
        same = (ra == rb) && (std::memcmp(ba.data(), bb.data(), ra) == 0);
        if (ra < ba.size()) break;
    }
    if (fa) std::fclose(fa);
    if (fb) std::fclose(fb);
    return same;
}

std::vector<DllCandidate> find_dlss_dlls(const std::wstring& override_path,
                                         const std::vector<std::wstring>& feature_paths) {
    std::vector<DllCandidate> found;
    std::error_code ec;
    const auto add = [&](const fs::path& p, const char* source) {
        if (p.empty() || !fs::is_regular_file(p, ec)) return;
        const std::wstring pw = p.wstring();
        for (const auto& c : found)
            if (_wcsicmp(c.path.c_str(), pw.c_str()) == 0) return;
        found.push_back({pw, source, file_version_str(pw)});
    };
    const auto is_dlss_name = [](const std::wstring& name) {
        if (_wcsnicmp(name.c_str(), L"nvngx_dlss", 10) != 0) return false;
        if (_wcsicmp(fs::path(name).extension().c_str(), L".dll") != 0) return false;
        if (_wcsnicmp(name.c_str(), L"nvngx_dlssd", 11) == 0) return false;
        if (_wcsnicmp(name.c_str(), L"nvngx_dlssg", 11) == 0) return false;
        if (_wcsnicmp(name.c_str(), L"nvngx_dlssnr", 12) == 0) return false;
        return true;
    };

    if (!override_path.empty()) add(fs::path(override_path), "plugin setting");
    if (!g_data_dir.empty()) {
        for (const auto& e : fs::directory_iterator(fs::path(g_data_dir), ec))
            if (is_dlss_name(e.path().filename().wstring())) add(e.path(), "opensr-amd folder");
    }
    if (!g_host_dir.empty()) add(fs::path(g_host_dir) / L"nvngx_dlss.dll", "OptiScaler folder");
    if (HMODULE m = GetModuleHandleW(L"nvngx_dlss.dll")) {
        const std::wstring p = osr::u8::module_file_w(m);
        if (!p.empty()) add(fs::path(p), "loaded module");
    }
    for (const auto& fp : feature_paths) add(fs::path(fp) / L"nvngx_dlss.dll", "NGX feature path");

    const std::wstring exe = osr::u8::module_file_w(nullptr);
    const fs::path exe_dir = exe.empty() ? fs::path() : fs::path(exe).parent_path();
    if (!exe_dir.empty()) {
        add(exe_dir / L"nvngx_dlss.dll", "game exe folder");
        if (found.empty()) {
            fs::path top = exe_dir;
            for (int i = 0; i < 3 && top.has_parent_path() && top.parent_path() != top; ++i) top = top.parent_path();
            size_t visited = 0;
            for (auto it = fs::recursive_directory_iterator(top, fs::directory_options::skip_permission_denied, ec);
                 it != fs::recursive_directory_iterator() && visited < 40000; it.increment(ec), ++visited) {
                if (ec) break;
                if (it.depth() > 8) {
                    it.disable_recursion_pending();
                    continue;
                }
                if (_wcsicmp(it->path().filename().c_str(), L"nvngx_dlss.dll") == 0) add(it->path(), "game folder");
            }
        }
    }
    return found;
}

void note_feature_common_info(const NVSDK_NGX_FeatureCommonInfo* info) {
    if (!info || !info->PathListInfo.Path || !info->PathListInfo.Length) return;
    std::lock_guard<std::mutex> l(g_state_m);
    for (unsigned int i = 0; i < info->PathListInfo.Length && i < 64; ++i) {
        const wchar_t* p = info->PathListInfo.Path[i];
        if (!p || !*p) continue;
        std::wstring ws(p);
        bool exists = false;
        for (const auto& e : g_ngx_feature_paths)
            if (_wcsicmp(e.c_str(), ws.c_str()) == 0) { exists = true; break; }
        if (!exists) g_ngx_feature_paths.push_back(std::move(ws));
    }
}

bool check_usable(LUID luid) {
    std::lock_guard<std::mutex> l(g_state_m);
    if (!g_blocked_reason.empty()) return false;
    if (g_checked && luid.LowPart == g_checked_luid.LowPart && luid.HighPart == g_checked_luid.HighPart) return g_usable;
    g_checked = true;
    g_checked_luid = luid;
    g_usable = false;
    g_dlss_path.clear();
    g_dlss_shown.clear();

    if (!g_api_ok) {
        g_unusable_reason = "OsrGetApi failed";
        set_status_error(g_unusable_reason);
        return false;
    }

    const osr::plugin::Settings s = osr::plugin::current_settings();
    const std::wstring dlss_override = osr::u8::wide(s.dlss_path);
    const auto candidates = find_dlss_dlls(dlss_override, g_ngx_feature_paths);
    std::string first_err;
    int32_t rc = OSR_UNSUPPORTED;
    std::vector<std::wstring> asked;

    for (const auto& c : candidates) {
        const std::string ver = c.version.empty() ? "no version" : c.version;
        const auto twin = std::find_if(asked.begin(), asked.end(),
                                       [&](const std::wstring& a) { return same_file_bytes(a, c.path); });
        if (twin != asked.end()) {
            log_msg("[opensr] nvngx_dlss.dll %s (%s, v%s): identical to %s, skipped",
                    osr::u8::narrow(c.path).c_str(), c.source, ver.c_str(), osr::u8::narrow(*twin).c_str());
            continue;
        }
        asked.push_back(c.path);
        rc = g_api.Check(&luid, c.path.c_str());
        const std::string why = rc == OSR_OK ? std::string() : runtime_error();
        log_msg("[opensr] Check nvngx_dlss.dll %s (%s, v%s): %s",
                osr::u8::narrow(c.path).c_str(), c.source, ver.c_str(), rc == OSR_OK ? "accepted" : why.c_str());
        if (rc == OSR_OK) {
            g_dlss_path = c.path;
            g_dlss_shown = osr::u8::narrow(fs::path(c.path).filename().wstring()) + " " + ver + " (" + c.source + ")";
            break;
        }
        if (first_err.empty()) first_err = why + " (v" + ver + ", " + c.source + ")";
        if (why.find("nvngx_dlss") == std::string::npos) break;   // GPU unsupported; no other DLL changes that
    }

    if (asked.empty()) {
        rc = g_api.Check(&luid, nullptr);
        const std::string why = rc == OSR_OK ? std::string() : runtime_error();
        g_unusable_reason = !why.empty() ? why
                                         : "no nvngx_dlss.dll found (place nvngx_dlss.dll 310.5+ in opensr-amd\\ or game folder)";
        log_msg("[opensr] not usable: %s", g_unusable_reason.c_str());
        set_status_error(g_unusable_reason);
        return false;
    }
    if (rc != OSR_OK) {
        g_unusable_reason = first_err;
        log_msg("[opensr] not usable: %s", g_unusable_reason.c_str());
        set_status_error(g_unusable_reason);
        return false;
    }

    g_usable = true;
    g_unusable_reason.clear();
    set_status_error("");
    log_msg("[opensr] usable on adapter %08X:%08X, weights=%s",
            unsigned(luid.HighPart), unsigned(luid.LowPart), g_dlss_shown.c_str());
    return true;
}

// ---- Real GPU Fence Retirement Manager (zero Sleep(2000), zero detached threads) ----
struct DeviceFence {
    ID3D12Device* dev = nullptr;
    ID3D12Fence* fence = nullptr;
    uint64_t next_val = 0;
};

struct RetiringOsr {
    uint64_t uid = 0;
    ID3D12Device* dev = nullptr;       // AddRef'd until destroyed
    ID3D12Fence* fence = nullptr;      // AddRef'd until destroyed
    uint64_t target_val = 0;
    uint32_t pending_unsubmitted = 0;
    void* osr = nullptr;
};

struct HotfixBarriers {
    int color = -1;
    int motion = -1;
    int depth = -1;
    int exposure = -1;
    int output = -1;
};

struct FeatureCtx {
    uint64_t uid = 0;
    unsigned int handle_id = 0;
    NVSDK_NGX_Handle* allocated_handle = nullptr;
    ID3D12Device* dev = nullptr;       // AddRef'd
    ID3D12Fence* fence = nullptr;      // AddRef'd (from DeviceFence)
    void* osr = nullptr;
    uint32_t mw = 0, mh = 0, ow = 0, oh = 0;
    uint32_t preset = OSR_PRESET_K;
    uint32_t gen = 0;
    int flags = 0;
    bool auto_exposure = false;
    bool unreal = false;
    bool warn_ldr = false;
    bool no_grow = false;
    HotfixBarriers barriers{};
    uint64_t frames = 0;
    uint64_t last_submitted_val = 0;
    uint32_t pending_unsubmitted = 0;
    std::mutex eval_m;
};

std::mutex g_retire_m;
std::unordered_map<ID3D12Device*, DeviceFence> g_dev_fences;
// Contexts recorded into a list not seen in ExecuteCommandLists yet, by the list's tag (or the list, if it takes no tag).
struct RecordedList {
    IUnknown* tag = nullptr;           // AddRef'd
    ID3D12Device* dev = nullptr;
    bool covered = false;              // the hook sees the queues this list can run on
    std::vector<uint64_t> uids;
};
std::unordered_map<void*, RecordedList> g_recorded_lists;
std::unordered_map<unsigned int, std::unique_ptr<FeatureCtx>> g_features;
std::unordered_map<uint64_t, FeatureCtx*> g_uid_to_feature;
std::vector<RetiringOsr> g_retiring;
std::atomic<uint32_t> g_retiring_count{0};
std::atomic<uint64_t> g_next_uid{1};
std::atomic<unsigned int> g_next_handle_id{0x4F535200u};

using PfnExecuteCommandLists = void(STDMETHODCALLTYPE*)(ID3D12CommandQueue*, UINT, ID3D12CommandList* const*);
PfnExecuteCommandLists g_real_exec_cl = nullptr;
void* g_hooked_exec_cl_target = nullptr;
std::mutex g_hook_m;

void destroy_retired_batch(std::vector<RetiringOsr>& ready) {
    if (ready.empty()) return;
    const bool exiting = g_exiting.load(std::memory_order_acquire);
    for (auto& r : ready) {
        if (!exiting) {
            if (r.osr && g_api_ok && g_api.Destroy) {
                log_msg("[opensr] GPU fence retired (val=%llu): destroying OsrContext uid=%llu",
                        (unsigned long long)r.target_val, (unsigned long long)r.uid);
                g_api.Destroy(r.osr);
            }
            if (r.fence) r.fence->Release();
            if (r.dev) r.dev->Release();
        }
    }
    ready.clear();
}

// The object kept in the list's private data: the same through a layer that wraps the list and forwards its private data,
// and only our reference is left once the list is destroyed. Made by ole32, so it outlives this module.
IUnknown* list_tag(ID3D12CommandList* list, bool make) {
    static const GUID kListTag = {0x5d3c1a70, 0x8e42, 0x4b0f, {0x9a, 0x61, 0x0c, 0x7e, 0x24, 0xb8, 0xf3, 0x15}};
    IUnknown* tag = nullptr;
    UINT size = sizeof tag;
    if (SUCCEEDED(list->GetPrivateData(kListTag, &size, &tag)) && size == sizeof tag && tag) return tag;
    IStream* fresh = nullptr;
    if (!make || FAILED(CreateStreamOnHGlobal(nullptr, TRUE, &fresh))) return nullptr;
    if (SUCCEEDED(list->SetPrivateDataInterface(kListTag, fresh))) return fresh;
    fresh->Release();
    return nullptr;
}

// One recording of context `uid` is accounted for: submitted under fence value `val`, or never to run (0).
void settle_locked(uint64_t uid, ID3D12Fence* fence, uint64_t val) {
    if (auto ait = g_uid_to_feature.find(uid); ait != g_uid_to_feature.end() && ait->second) {
        FeatureCtx* fc = ait->second;
        if (val > fc->last_submitted_val) fc->last_submitted_val = val;
        if (fc->pending_unsubmitted > 0) --fc->pending_unsubmitted;
        if (fc->osr && val) osr::embed::set_retirement_fence(fc->osr, fence, val);
        return;
    }
    for (auto& r : g_retiring) {
        if (r.uid == uid) {
            if (val > r.target_val) r.target_val = val;
            if (r.pending_unsubmitted > 0) --r.pending_unsubmitted;
            break;
        }
    }
}

void collect_retired_locked(std::vector<RetiringOsr>& ready) {
    // lists destroyed without passing through the hook never ran, where the hook is known to see their queues
    for (auto it = g_recorded_lists.begin(); it != g_recorded_lists.end();) {
        RecordedList& l = it->second;
        const auto fit = g_dev_fences.find(l.dev);
        const bool proven = l.covered && fit != g_dev_fences.end() && fit->second.next_val > 0;
        if (l.tag && proven && (l.tag->AddRef(), l.tag->Release()) == 1) {
            for (uint64_t uid : l.uids) settle_locked(uid, nullptr, 0);
            l.tag->Release();
            it = g_recorded_lists.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = g_retiring.begin(); it != g_retiring.end();) {
        const bool removed = it->dev && it->dev->GetDeviceRemovedReason() != S_OK;
        const bool submitted_done = (it->target_val == 0) ||
                                    (it->fence && it->fence->GetCompletedValue() >= it->target_val);
        if (removed || (it->pending_unsubmitted == 0 && submitted_done)) {
            ready.push_back(*it);
            it = g_retiring.erase(it);
        } else {
            ++it;
        }
    }
    g_retiring_count.store(uint32_t(g_retiring.size()), std::memory_order_release);
}

void reap_retired_now() {
    if (g_exiting.load(std::memory_order_acquire)) return;
    if (g_retiring_count.load(std::memory_order_acquire) == 0) return;
    std::vector<RetiringOsr> ready;
    {
        std::lock_guard<std::mutex> l(g_retire_m);
        collect_retired_locked(ready);
    }
    destroy_retired_batch(ready);
}

void STDMETHODCALLTYPE hk_execute_command_lists(ID3D12CommandQueue* q, UINT num, ID3D12CommandList* const* lists) {
    g_real_exec_cl(q, num, lists);
    if (g_exiting.load(std::memory_order_acquire)) return;

    std::vector<RetiringOsr> ready;
    {
        std::lock_guard<std::mutex> l(g_retire_m);
        std::vector<uint64_t> matched_uids;
        if (lists && num && !g_recorded_lists.empty()) {
            for (UINT i = 0; i < num; ++i) {
                IUnknown* tag = lists[i] ? list_tag(lists[i], false) : nullptr;
                auto it = g_recorded_lists.find(tag ? static_cast<void*>(tag) : lists[i]);
                if (it != g_recorded_lists.end()) {
                    matched_uids.insert(matched_uids.end(), it->second.uids.begin(), it->second.uids.end());
                    if (it->second.tag) it->second.tag->Release();
                    g_recorded_lists.erase(it);
                }
                if (tag) tag->Release();
            }
        }
        if (!matched_uids.empty() && q) {
            ID3D12Device* qdev = nullptr;
            if (SUCCEEDED(q->GetDevice(IID_PPV_ARGS(&qdev))) && qdev) {
                auto fit = g_dev_fences.find(qdev);
                if (fit != g_dev_fences.end() && fit->second.fence) {
                    const uint64_t val = ++fit->second.next_val;
                    if (SUCCEEDED(q->Signal(fit->second.fence, val))) {
                        for (uint64_t uid : matched_uids) settle_locked(uid, fit->second.fence, val);
                    }
                }
                qdev->Release();
            }
        }
        if (!g_retiring.empty()) collect_retired_locked(ready);
    }
    destroy_retired_batch(ready);
}

// Whether queues of this type run ExecuteCommandLists through the hooked function (asked once per device and type).
bool hook_covers(ID3D12Device* dev, D3D12_COMMAND_LIST_TYPE type) {
    static std::map<std::pair<ID3D12Device*, D3D12_COMMAND_LIST_TYPE>, bool> known;
    std::lock_guard<std::mutex> l(g_hook_m);
    const auto [it, fresh] = known.try_emplace({dev, type}, false);
    if (!fresh || !g_hooked_exec_cl_target) return it->second;
    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = type;
    ID3D12CommandQueue* q = nullptr;
    if (SUCCEEDED(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q))) && q) {
        it->second = (*reinterpret_cast<void***>(q))[10] == g_hooked_exec_cl_target;
        q->Release();
    }
    return it->second;
}

ID3D12Fence* ensure_device_fence_and_hook(ID3D12Device* dev) {
    if (!dev) return nullptr;
    {
        std::lock_guard<std::mutex> l(g_hook_m);
        if (!g_hooked_exec_cl_target && g_mh_inited.load(std::memory_order_acquire)) {
            D3D12_COMMAND_QUEUE_DESC qd{};
            qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
            ID3D12CommandQueue* tmp_q = nullptr;
            if (SUCCEEDED(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&tmp_q))) && tmp_q) {
                void** vtbl = *reinterpret_cast<void***>(tmp_q);
                void* target = vtbl ? vtbl[10] : nullptr;
                tmp_q->Release();
                if (target) {
                    if (MH_CreateHook(target, reinterpret_cast<void*>(&hk_execute_command_lists),
                                      reinterpret_cast<void**>(&g_real_exec_cl)) == MH_OK &&
                        MH_EnableHook(target) == MH_OK) {
                        g_hooked_exec_cl_target = target;
                        log_msg("[opensr] hooked ID3D12CommandQueue::ExecuteCommandLists for GPU fence retirement proof");
                    } else {
                        log_msg("[opensr] warning: failed to hook ExecuteCommandLists");
                    }
                }
            }
        }
    }

    std::lock_guard<std::mutex> l(g_retire_m);
    auto it = g_dev_fences.find(dev);
    if (it != g_dev_fences.end() && it->second.fence) return it->second.fence;

    ID3D12Fence* fence = nullptr;
    if (FAILED(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))) || !fence) return nullptr;
    g_dev_fences[dev] = {dev, fence, 0};
    return fence;
}

void retire_osr_instance(uint64_t uid, ID3D12Device* dev, ID3D12Fence* fence,
                         uint64_t last_submitted_val, uint32_t pending_unsubmitted, void* osr_ctx) {
    if (!osr_ctx) return;
    if (g_exiting.load(std::memory_order_acquire)) return;

    std::vector<RetiringOsr> ready;
    {
        std::lock_guard<std::mutex> l(g_retire_m);
        RetiringOsr r{};
        r.uid = uid;
        r.dev = dev;
        r.fence = fence;
        r.target_val = last_submitted_val;
        r.pending_unsubmitted = pending_unsubmitted;
        r.osr = osr_ctx;
        if (r.dev) r.dev->AddRef();
        if (r.fence) r.fence->AddRef();
        g_retiring.push_back(r);
        collect_retired_locked(ready);
    }
    destroy_retired_batch(ready);
}

void wait_and_drain_retiring(ID3D12Device* filter_dev) {
    if (g_exiting.load(std::memory_order_acquire)) return;
    std::vector<RetiringOsr> to_destroy;
    {
        std::lock_guard<std::mutex> l(g_retire_m);
        for (auto it = g_retiring.begin(); it != g_retiring.end();) {
            if (!filter_dev || it->dev == filter_dev) {
                to_destroy.push_back(*it);
                it = g_retiring.erase(it);
            } else {
                ++it;
            }
        }
        g_retiring_count.store(uint32_t(g_retiring.size()), std::memory_order_release);
    }
    for (auto& r : to_destroy) {
        if (r.fence && r.target_val > 0 && r.dev && r.dev->GetDeviceRemovedReason() == S_OK) {
            if (r.fence->GetCompletedValue() < r.target_val) {
                HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
                if (ev) {
                    if (SUCCEEDED(r.fence->SetEventOnCompletion(r.target_val, ev))) {
                        const DWORD wr = WaitForSingleObject(ev, 5000);
                        log_msg("[opensr] shutdown GPU fence wait (target=%llu): %s (completed=%llu)",
                                (unsigned long long)r.target_val,
                                wr == WAIT_OBJECT_0 ? "signaled" : "timeout",
                                (unsigned long long)r.fence->GetCompletedValue());
                    }
                    CloseHandle(ev);
                }
            }
        }
    }
    destroy_retired_batch(to_destroy);

    // Release device fence entry if shutting down this device and no active features remain on it
    std::lock_guard<std::mutex> l(g_retire_m);
    for (auto it = g_dev_fences.begin(); it != g_dev_fences.end();) {
        if (filter_dev && it->first != filter_dev) { ++it; continue; }
        bool still_used = false;
        for (const auto& [id, f] : g_features)
            if (f && f->dev == it->first) { still_used = true; break; }
        if (!still_used) {
            if (it->second.fence) it->second.fence->Release();
            it = g_dev_fences.erase(it);
        } else {
            ++it;
        }
    }
}

// ---- Engine / Barrier Helpers ----
bool is_unreal_engine() {
    if (g_ngx_engine.load(std::memory_order_acquire) == NVSDK_NGX_ENGINE_TYPE_UNREAL) return true;
    const std::wstring exe = osr::u8::module_file_w(nullptr);
    if (exe.empty()) return false;
    return osr::unreal::is_unreal_exe(fs::path(exe).filename().c_str());
}

int hotfix_barrier_ini(const char* key) {
    if (g_host_dir.empty()) return -1;
    const std::string ini = osr::u8::narrow(g_host_dir) + "\\OptiScaler.ini";
    char v[32] = {};
    osr::u8::profile("Hotfix", key, "", v, sizeof v, ini);
    if (!v[0]) return -1;
    char* end = nullptr;
    const long n = std::strtol(v, &end, 0);
    return (n >= 0 && end && *end == '\0') ? int(n) : -1;
}

HotfixBarriers load_hotfix_barriers() {
    return {
        hotfix_barrier_ini("ColorResourceBarrier"),
        hotfix_barrier_ini("MotionVectorResourceBarrier"),
        hotfix_barrier_ini("DepthResourceBarrier"),
        hotfix_barrier_ini("ExposureResourceBarrier"),
        hotfix_barrier_ini("OutputResourceBarrier"),
    };
}

const char* preset_name(uint32_t p) {
    return p == OSR_PRESET_M ? "M" : p == OSR_PRESET_L ? "L" : "K";
}

uint32_t resolve_preset(const NVSDK_NGX_Parameter* p, const osr::plugin::Settings& s) {
    if (s.preset == "K") return OSR_PRESET_K;
    if (s.preset == "L") return OSR_PRESET_L;
    if (s.preset == "M") return OSR_PRESET_M;
    int q = NVSDK_NGX_PerfQuality_Value_MaxQuality;
    osr::ngx::get_int(p, "PerfQualityValue", q);
    const char* mode = q == NVSDK_NGX_PerfQuality_Value_MaxPerf ? "Performance"
                     : q == NVSDK_NGX_PerfQuality_Value_Balanced ? "Balanced"
                     : q == NVSDK_NGX_PerfQuality_Value_UltraPerformance ? "UltraPerformance"
                     : q == NVSDK_NGX_PerfQuality_Value_UltraQuality ? "UltraQuality"
                     : q == NVSDK_NGX_PerfQuality_Value_DLAA ? "DLAA"
                                                             : "Quality";
    unsigned int hint = 0;
    osr::ngx::get_uint(p, (std::string("DLSS.Hint.Render.Preset.") + mode).c_str(), hint);
    if (hint == NVSDK_NGX_DLSS_Hint_Render_Preset_M) return OSR_PRESET_M;
    if (hint == NVSDK_NGX_DLSS_Hint_Render_Preset_L) return OSR_PRESET_L;
    return OSR_PRESET_K;
}

bool create_runtime_ctx(const FeatureCtx& c, ID3D12Device* dev, const NVSDK_NGX_Parameter* p,
                        const osr::plugin::Settings& s, void*& out_osr, uint32_t& out_preset, std::string& why) {
    out_preset = resolve_preset(p, s);
    std::wstring dlss;
    {
        std::lock_guard<std::mutex> l(g_state_m);
        dlss = g_dlss_path;
    }
    const std::wstring lp = g_host_dir + L"\\opensr.log";
    OsrCreateInfo ci{};
    ci.size = sizeof ci;
    ci.preset = out_preset;
    ci.backend = OSR_BACKEND_D3D12;
    ci.d3d12_device = dev;
    ci.max_render_width = c.mw;
    ci.max_render_height = c.mh;
    ci.output_width = c.ow;
    ci.output_height = c.oh;
    ci.dlss_path = dlss.c_str();
    ci.data_dir = g_spv_dir.c_str();
    ci.log_path = lp.c_str();
    const int f = c.flags;
    ci.flags = ((f & NVSDK_NGX_DLSS_Feature_Flags_IsHDR) ? OSR_CREATE_HDR : 0) |
               ((f & NVSDK_NGX_DLSS_Feature_Flags_MVLowRes) ? OSR_CREATE_MV_LOW_RES : 0) |
               ((f & NVSDK_NGX_DLSS_Feature_Flags_DepthInverted) ? OSR_CREATE_DEPTH_INVERTED : 0) |
               ((f & NVSDK_NGX_DLSS_Feature_Flags_MVJittered) ? OSR_CREATE_MV_JITTERED : 0) |
               (c.auto_exposure ? OSR_CREATE_AUTO_EXPOSURE : 0);
    ci.options = OSR_OPTION_GIVEN | (s.fast ? OSR_OPTION_FAST : 0) | (s.history_filter ? 0 : OSR_OPTION_FILTER_FAST) |
                 (s.history_texture ? OSR_OPTION_HISTORY_TEX : 0) | (s.k_experimental ? OSR_OPTION_K_EXP : 0);

    out_osr = nullptr;
    int32_t rc = g_api.Create(&ci, &out_osr);
    if (rc == OSR_INVALID_ARGUMENT && out_preset != OSR_PRESET_K && runtime_error().find("preset K only") != std::string::npos) {
        log_msg("[opensr] preset %s: %s, K instead", preset_name(out_preset), runtime_error().c_str());
        out_preset = ci.preset = OSR_PRESET_K;
        rc = g_api.Create(&ci, &out_osr);
    }
    if (rc == OSR_OK && out_osr) return true;
    why = "OsrApi::Create failed (rc=" + std::to_string(rc) + "): " + runtime_error();
    // E_OUTOFMEMORY is of the moment, not of the session
    if (rc != OSR_INVALID_ARGUMENT && why.find("(0x8007000e)") == std::string::npos) block_session(why);
    return false;
}

void update_status_from_ctx(const FeatureCtx& c, const OsrInfo* info, bool active) {
    const osr::plugin::Settings s = osr::plugin::current_settings();
    std::lock_guard<std::mutex> l(g_status_m);
    g_status.active = active;
    g_status.preset = c.preset;
    g_status.render_w = c.mw;
    g_status.render_h = c.mh;
    g_status.output_w = c.ow;
    g_status.output_h = c.oh;
    g_status.hdr = (c.flags & NVSDK_NGX_DLSS_Feature_Flags_IsHDR) != 0;
    g_status.fast = s.fast;
    g_status.k_experimental = info && std::strstr(info->message, "preset K (exp)") != nullptr;
    g_status.weights_source = g_dlss_shown;
    if (info) {
        g_status.state = info->state;
        g_status.frames = info->frames;
        g_status.gpu_ms_last = info->gpu_ms_last;
        g_status.gpu_ms_avg = info->gpu_ms_average;
        for (int i = 0; i < 4; ++i) g_status.gpu_ms_parts[i] = info->gpu_ms_parts[i];
        g_status.net_w = info->network_width;
        g_status.net_h = info->network_height;
        g_status.message = info->message;
    }
}

void clear_status_if_idle() {
    bool any = false;
    {
        std::lock_guard<std::mutex> l(g_retire_m);
        any = !g_features.empty();
    }
    if (!any) {
        std::lock_guard<std::mutex> l(g_status_m);
        g_status.active = false;
        g_status.frames = 0;
        g_status.gpu_ms_last = 0.0f;
        g_status.gpu_ms_avg = 0.0f;
        g_status.message.clear();
    }
}

// ---- Native OptiScaler DLSS Provider (OptiProvider_Dlss) ----
NVSDK_NGX_Result provider_d3d12_init_common(ID3D12Device* dev, const NVSDK_NGX_FeatureCommonInfo* info,
                                            const char* entry_name, int engine_type) {
    return osr::with_stack_headroom([&]() -> NVSDK_NGX_Result {
        osr::pin_d3d12_module();
        if (engine_type >= 0) g_ngx_engine.store(engine_type, std::memory_order_release);
        note_feature_common_info(info);
        if (!dev) {
            log_msg("[opensr] %s: null device -> FAIL_InvalidParameter", entry_name);
            return NVSDK_NGX_Result_FAIL_InvalidParameter;
        }
        g_last_device = dev;
        ensure_device_fence_and_hook(dev);
        const LUID luid = dev->GetAdapterLuid();
        if (!check_usable(luid)) {
            log_msg("[opensr] %s: adapter %08X:%08X not usable -> FAIL_FeatureNotSupported",
                    entry_name, unsigned(luid.HighPart), unsigned(luid.LowPart));
            return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
        }
        log_msg("[opensr] %s: adapter %08X:%08X -> Success", entry_name, unsigned(luid.HighPart), unsigned(luid.LowPart));
        return NVSDK_NGX_Result_Success;
    });
}

NVSDK_NGX_Result OSR_NGX_MSABI provider_d3d12_init(unsigned long long, const wchar_t*, ID3D12Device* dev,
                                                   const NVSDK_NGX_FeatureCommonInfo* info, NVSDK_NGX_Version) {
    try { return provider_d3d12_init_common(dev, info, "NVSDK_NGX_D3D12_Init", -1); }
    catch (...) { return NVSDK_NGX_Result_Fail; }
}

NVSDK_NGX_Result OSR_NGX_MSABI provider_d3d12_init_ext(unsigned long long, const wchar_t*, ID3D12Device* dev,
                                                       NVSDK_NGX_Version, const NVSDK_NGX_FeatureCommonInfo* info) {
    try { return provider_d3d12_init_common(dev, info, "NVSDK_NGX_D3D12_Init_Ext", -1); }
    catch (...) { return NVSDK_NGX_Result_Fail; }
}

NVSDK_NGX_Result OSR_NGX_MSABI provider_d3d12_init_project_id(const char*, NVSDK_NGX_EngineType engine, const char*,
                                                              const wchar_t*, ID3D12Device* dev, NVSDK_NGX_Version,
                                                              const NVSDK_NGX_FeatureCommonInfo* info) {
    try { return provider_d3d12_init_common(dev, info, "NVSDK_NGX_D3D12_Init_ProjectID", int(engine)); }
    catch (...) { return NVSDK_NGX_Result_Fail; }
}

NVSDK_NGX_Result OSR_NGX_MSABI provider_d3d12_get_scratch(NVSDK_NGX_Feature feat, const NVSDK_NGX_Parameter*,
                                                          size_t* out) {
    if (!out) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    if (feat != NVSDK_NGX_Feature_SuperSampling) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    *out = 0;
    return NVSDK_NGX_Result_Success;
}

NVSDK_NGX_Result OSR_NGX_MSABI provider_d3d12_get_feat_req(IDXGIAdapter* adapter,
                                                           const NVSDK_NGX_FeatureDiscoveryInfo* info,
                                                           NVSDK_NGX_FeatureRequirement* out) {
    try {
        return osr::with_stack_headroom([&]() -> NVSDK_NGX_Result {
            if (!info || !out) return NVSDK_NGX_Result_FAIL_InvalidParameter;
            note_feature_common_info(info->FeatureInfo);
            if (info->FeatureID != NVSDK_NGX_Feature_SuperSampling) {
                out->FeatureSupported = NVSDK_NGX_FeatureSupportResult_AdapterUnsupported;
                return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
            }
            bool ok = false;
            if (adapter) {
                DXGI_ADAPTER_DESC desc{};
                if (SUCCEEDED(adapter->GetDesc(&desc))) ok = check_usable(desc.AdapterLuid);
            } else if (g_last_device) {
                ok = check_usable(g_last_device->GetAdapterLuid());
            }
            if (ok) {
                out->FeatureSupported = NVSDK_NGX_FeatureSupportResult_Supported;
                out->MinHWArchitecture = 0;
                std::snprintf(out->MinOSVersion, sizeof(out->MinOSVersion), "10.0.10240.16384");
                return NVSDK_NGX_Result_Success;
            }
            out->FeatureSupported = NVSDK_NGX_FeatureSupportResult_AdapterUnsupported;
            return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
        });
    } catch (...) {
        return NVSDK_NGX_Result_Fail;
    }
}

NVSDK_NGX_Result OSR_NGX_MSABI provider_d3d12_create(ID3D12GraphicsCommandList* list, NVSDK_NGX_Feature feature,
                                                     NVSDK_NGX_Parameter* params, NVSDK_NGX_Handle** out) {
    try {
        return osr::with_stack_headroom([&]() -> NVSDK_NGX_Result {
            reap_retired_now();
            if (feature != NVSDK_NGX_Feature_SuperSampling) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
            if (!params || !out) return NVSDK_NGX_Result_FAIL_InvalidParameter;

            ID3D12Device* dev = nullptr;
            if (list) list->GetDevice(IID_PPV_ARGS(&dev));
            if (!dev && g_last_device) { dev = g_last_device; dev->AddRef(); }
            if (!dev) {
                log_msg("[opensr] CreateFeature: no D3D12 device");
                return NVSDK_NGX_Result_FAIL_UnableToInitializeFeature;
            }
            struct DevRel { ID3D12Device* d; ~DevRel() { if (d) d->Release(); } } dev_guard{dev};
            g_last_device = dev;
            osr::pin_d3d12_module();

            const LUID luid = dev->GetAdapterLuid();
            if (!check_usable(luid)) {
                log_msg("[opensr] CreateFeature: not usable (%s)", g_unusable_reason.c_str());
                return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
            }

            unsigned int rw = 0, rh = 0, ow = 0, oh = 0;
            int flags = 0;
            osr::ngx::get_uint(params, "Width", rw);
            osr::ngx::get_uint(params, "Height", rh);
            osr::ngx::get_uint(params, "OutWidth", ow);
            osr::ngx::get_uint(params, "OutHeight", oh);
            osr::ngx::get_int(params, "DLSS.Feature.Create.Flags", flags);
            if (!rw || !rh || !ow || !oh || rw > ow || rh > oh || ow > 8192 || oh > 8192) {
                log_msg("[opensr] CreateFeature: invalid dimensions %ux%u -> %ux%u", rw, rh, ow, oh);
                return NVSDK_NGX_Result_FAIL_InvalidParameter;
            }

            ID3D12Fence* fence = ensure_device_fence_and_hook(dev);
            const osr::plugin::Settings s = osr::plugin::current_settings();

            auto ctx = std::make_unique<FeatureCtx>();
            ctx->uid = g_next_uid.fetch_add(1, std::memory_order_acq_rel);
            ctx->handle_id = g_next_handle_id.fetch_add(1, std::memory_order_acq_rel);
            ctx->dev = dev;
            ctx->dev->AddRef();
            ctx->fence = fence;
            if (ctx->fence) ctx->fence->AddRef();
            ctx->mw = rw;
            ctx->mh = rh;
            ctx->ow = ow;
            ctx->oh = oh;
            ctx->flags = flags;
            ctx->auto_exposure = s.auto_exposure >= 0 ? (s.auto_exposure == 1)
                                                      : ((flags & NVSDK_NGX_DLSS_Feature_Flags_AutoExposure) != 0);
            ctx->unreal = is_unreal_engine();
            ctx->barriers = load_hotfix_barriers();
            ctx->gen = osr::plugin::settings_generation();
            ctx->warn_ldr = !(flags & NVSDK_NGX_DLSS_Feature_Flags_IsHDR);

            std::string why;
            if (!create_runtime_ctx(*ctx, dev, params, s, ctx->osr, ctx->preset, why)) {
                log_msg("[opensr] CreateFeature failed: %s", why.c_str());
                if (ctx->fence) ctx->fence->Release();
                if (ctx->dev) ctx->dev->Release();
                set_status_error(why);
                return NVSDK_NGX_Result_FAIL_UnableToInitializeFeature;
            }

            auto* handle = new NVSDK_NGX_Handle{ctx->handle_id};
            ctx->allocated_handle = handle;
            OsrInfo info{};
            info.size = sizeof info;
            const bool have_info = (g_api.GetInfo(ctx->osr, &info) == OSR_OK);
            update_status_from_ctx(*ctx, have_info ? &info : nullptr, true);

            log_msg("[opensr] CreateFeature -> Success (handle=0x%08X, uid=%llu, preset=%s, %ux%u -> %ux%u, %s, %s, MV=%s, AE=%s, weights=%s)",
                    ctx->handle_id, (unsigned long long)ctx->uid, preset_name(ctx->preset), rw, rh, ow, oh,
                    (flags & NVSDK_NGX_DLSS_Feature_Flags_IsHDR) ? "HDR" : "LDR",
                    (flags & NVSDK_NGX_DLSS_Feature_Flags_DepthInverted) ? "revZ" : "stdZ",
                    (flags & NVSDK_NGX_DLSS_Feature_Flags_MVLowRes) ? "render" : "display",
                    ctx->auto_exposure ? "auto" : "tex", g_dlss_shown.c_str());

            {
                std::lock_guard<std::mutex> l(g_retire_m);
                FeatureCtx* raw = ctx.get();
                g_features[raw->handle_id] = std::move(ctx);
                g_uid_to_feature[raw->uid] = raw;
            }
            *out = handle;
            return NVSDK_NGX_Result_Success;
        });
    } catch (const std::exception& e) {
        log_msg("[opensr] CreateFeature exception: %s", e.what());
        return NVSDK_NGX_Result_Fail;
    } catch (...) {
        return NVSDK_NGX_Result_Fail;
    }
}

bool remake_live_context(FeatureCtx& c, const NVSDK_NGX_Parameter* params) {
    const uint32_t new_gen = osr::plugin::settings_generation();
    c.gen = new_gen;
    const osr::plugin::Settings s = osr::plugin::current_settings();
    void* fresh = nullptr;
    uint32_t new_preset = OSR_PRESET_K;
    std::string why;
    if (!create_runtime_ctx(c, c.dev, params, s, fresh, new_preset, why)) {
        log_msg("[opensr] live remake failed: %s", why.c_str());
        return false;
    }
    uint64_t old_uid = 0;
    uint64_t old_fv = 0;
    uint32_t old_pend = 0;
    void* old_osr = nullptr;
    {
        std::lock_guard<std::mutex> l(g_retire_m);
        old_uid = c.uid;
        old_fv = c.last_submitted_val;
        old_pend = c.pending_unsubmitted;
        old_osr = c.osr;
        g_uid_to_feature.erase(old_uid);
        c.uid = g_next_uid.fetch_add(1, std::memory_order_acq_rel);
        c.osr = fresh;
        c.preset = new_preset;
        c.frames = 0;
        c.last_submitted_val = 0;
        c.pending_unsubmitted = 0;
        g_uid_to_feature[c.uid] = &c;
    }
    c.barriers = load_hotfix_barriers();
    retire_osr_instance(old_uid, c.dev, c.fence, old_fv, old_pend, old_osr);
    log_msg("[opensr] live remake applied: preset=%s (old uid=%llu queued for GPU fence retirement val=%llu)",
            preset_name(new_preset), (unsigned long long)old_uid, (unsigned long long)old_fv);
    return true;
}

// Dynamic resolution past the size the game created with (DLSS takes any up to the output's): a context for that
void grow(FeatureCtx& c, const NVSDK_NGX_Parameter* params, ID3D12Resource* color, unsigned w, unsigned h) {
    if ((w <= c.mw && h <= c.mh) || w > c.ow || h > c.oh || c.no_grow) return;
    const D3D12_RESOURCE_DESC d = color->GetDesc();
    if (w > d.Width || h > d.Height) return;
    const uint32_t mw = c.mw, mh = c.mh;
    c.mw = std::max(mw, c.ow), c.mh = std::max(mh, c.oh);
    log_msg("[opensr] render %ux%u past the %ux%u it was created with", w, h, mw, mh);
    if (!remake_live_context(c, params)) c.mw = mw, c.mh = mh, c.no_grow = true;
}

NVSDK_NGX_Result OSR_NGX_MSABI provider_d3d12_evaluate(ID3D12GraphicsCommandList* list,
                                                       const NVSDK_NGX_Handle* handle,
                                                       const NVSDK_NGX_Parameter* params, void*) {
    try {
        reap_retired_now();
        if (!list || !handle || !params) return NVSDK_NGX_Result_FAIL_InvalidParameter;

        FeatureCtx* c = nullptr;
        {
            std::lock_guard<std::mutex> l(g_retire_m);
            auto it = g_features.find(handle->Id);
            if (it == g_features.end() || !it->second) return NVSDK_NGX_Result_FAIL_FeatureNotFound;
            c = it->second.get();
        }

        std::lock_guard<std::mutex> eval_lock(c->eval_m);
        if (c->gen != osr::plugin::settings_generation()) {
            remake_live_context(*c, params);
        }

        if (c->frames % 30 == 0) {
            OsrInfo info{};
            info.size = sizeof info;
            if (g_api.GetInfo(c->osr, &info) == OSR_OK) {
                update_status_from_ctx(*c, &info, true);
                if (c->frames > 0 && c->frames % 600 == 0) {
                    log_msg("[opensr] %s, %u frames, GPU %.2f ms (avg %.2f: copies %.2f, input %.2f, net %.2f, out %.2f)",
                            info.message, info.frames, info.gpu_ms_last, info.gpu_ms_average,
                            info.gpu_ms_parts[0], info.gpu_ms_parts[1], info.gpu_ms_parts[2], info.gpu_ms_parts[3]);
                }
                if (info.state == OSR_STATE_FAILED) {
                    block_session(std::string("runtime failed: ") + info.message);
                    return NVSDK_NGX_Result_Fail;
                }
            }
        }

        ID3D12Resource* color = osr::ngx::get_d3d12(params, "Color");
        ID3D12Resource* depth = osr::ngx::get_d3d12(params, "Depth");
        ID3D12Resource* motion = osr::ngx::get_d3d12(params, "MotionVectors");
        ID3D12Resource* output = osr::ngx::get_d3d12(params, "Output");
        ID3D12Resource* exposure = c->auto_exposure ? nullptr : osr::ngx::get_d3d12(params, "ExposureTexture");

        const bool lowres = (c->flags & NVSDK_NGX_DLSS_Feature_Flags_MVLowRes) != 0;
        if (!color || (!depth && (lowres || c->preset != OSR_PRESET_K)) || !motion || !output) {
            log_msg("[opensr] EvaluateFeature: missing input (color=%p depth=%p mv=%p out=%p)",
                    color, depth, motion, output);
            return NVSDK_NGX_Result_FAIL_MissingInput;
        }

        // Minimal, strictly balanced resource state transitions (zero ID3D12GraphicsCommandList hooks).
        const auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        const auto kUav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        struct Move {
            ID3D12Resource* r;
            D3D12_RESOURCE_STATES from, to;
        };
        const auto from = [](int ini, D3D12_RESOURCE_STATES fallback) {
            return ini >= 0 ? D3D12_RESOURCE_STATES(ini) : fallback;
        };
        const HotfixBarriers& hb = c->barriers;
        const Move moves[] = {
            {color, from(hb.color, c->unreal ? osr::unreal::state(color, false) : kRead), kRead},
            {motion, from(hb.motion, c->unreal ? osr::unreal::state(motion, true) : kRead), kRead},
            {depth, from(hb.depth, kRead), kRead},
            {exposure, from(hb.exposure, kRead), kRead},
            {output, from(hb.output, kUav), kUav},
        };

        OsrFrame f{};
        f.size = sizeof f;
        unsigned int w = 0, h = 0;
        if (!osr::ngx::get_uint(params, "DLSS.Render.Subrect.Dimensions.Width", w) ||
            !osr::ngx::get_uint(params, "DLSS.Render.Subrect.Dimensions.Height", h) || !w || !h) {
            w = c->mw;
            h = c->mh;
            osr::ngx::get_uint(params, "Width", w);
            osr::ngx::get_uint(params, "Height", h);
        } else {
            grow(*c, params, color, w, h);
        }
        f.render_width = std::min<uint32_t>(w, c->mw);
        f.render_height = std::min<uint32_t>(h, c->mh);

        osr::ngx::get_float(params, "Jitter.Offset.X", f.jitter_x);
        osr::ngx::get_float(params, "Jitter.Offset.Y", f.jitter_y);
        if (!std::isfinite(f.jitter_x)) f.jitter_x = 0.0f;
        if (!std::isfinite(f.jitter_y)) f.jitter_y = 0.0f;

        const auto read_one = [&](const char* key, float& v, bool positive) {
            if (!osr::ngx::get_float(params, key, v) || !std::isfinite(v) || (positive ? v <= 0.0f : v == 0.0f))
                v = 1.0f;
        };
        read_one("MV.Scale.X", f.mv_scale_x, false);
        read_one("MV.Scale.Y", f.mv_scale_y, false);
        read_one("DLSS.Pre.Exposure", f.pre_exposure, true);
        read_one("DLSS.Exposure.Scale", f.exposure_scale, true);

        unsigned int reset = 0;
        if (osr::ngx::get_uint(params, "Reset", reset) && reset == 1) f.flags |= OSR_FRAME_RESET;

        const auto fill_tex = [&](OsrTexture& t, ID3D12Resource* r, uint32_t st, const char* kx, const char* ky) {
            t.resource = r;
            t.state = st;
            unsigned int x = 0, y = 0;
            osr::ngx::get_uint(params, kx, x);
            osr::ngx::get_uint(params, ky, y);
            t.x = x;
            t.y = y;
        };
        fill_tex(f.color, color, kRead, "DLSS.Input.Color.Subrect.Base.X", "DLSS.Input.Color.Subrect.Base.Y");
        fill_tex(f.depth, depth, kRead, "DLSS.Input.Depth.Subrect.Base.X", "DLSS.Input.Depth.Subrect.Base.Y");
        fill_tex(f.motion, motion, kRead, "DLSS.Input.MV.Subrect.Base.X", "DLSS.Input.MV.Subrect.Base.Y");
        f.exposure = {exposure, uint32_t(kRead), 0, 0};
        fill_tex(f.output, output, kUav, "DLSS.Output.Subrect.Base.X", "DLSS.Output.Subrect.Base.Y");

        // Record forward barriers & guarantee symmetric restore on scope exit
        D3D12_RESOURCE_BARRIER fwd[5], rev[5];
        UINT n_bar = 0;
        for (const auto& m : moves) {
            if (!m.r || m.from == m.to) continue;
            bool dup = false;
            for (UINT i = 0; i < n_bar; ++i) if (fwd[i].Transition.pResource == m.r) { dup = true; break; }
            if (dup) continue;
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition = {m.r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, m.from, m.to};
            fwd[n_bar] = b;
            std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
            rev[n_bar] = b;
            ++n_bar;
        }
        if (n_bar) list->ResourceBarrier(n_bar, fwd);
        struct BarrierRestore {
            ID3D12GraphicsCommandList* cl;
            const D3D12_RESOURCE_BARRIER* rev;
            UINT n;
            ~BarrierRestore() {
                if (n) cl->ResourceBarrier(n, rev);
            }
        } restore_guard{list, rev, n_bar};

        // Bind recorded command list to this context UID before ExecuteCommandLists runs
        {
            IUnknown* tag = list_tag(list, true);
            const bool covered = tag && hook_covers(c->dev, list->GetType());
            std::lock_guard<std::mutex> l(g_retire_m);
            RecordedList& rec = g_recorded_lists[tag ? static_cast<void*>(tag) : list];
            if (tag && rec.tag) tag->Release();
            rec.tag = tag, rec.dev = c->dev, rec.covered = covered;
            rec.uids.push_back(c->uid);
            ++c->pending_unsubmitted;
        }

        const int32_t rc = g_api.Evaluate(c->osr, &f, list);
        if (rc != OSR_OK) {
            const std::string why = "OsrApi::Evaluate failed (rc=" + std::to_string(rc) + "): " + runtime_error();
            log_msg("[opensr] %s", why.c_str());
            if (rc != OSR_INVALID_ARGUMENT) block_session(why);
            return NVSDK_NGX_Result_Fail;
        }

        if (c->frames == 0) {
            log_msg("[opensr] EvaluateFeature first frame -> Success (%ux%u -> %ux%u, fmts col=%d dep=%d mv=%d out=%d exp=%d)",
                    f.render_width, f.render_height, c->ow, c->oh,
                    int(color->GetDesc().Format), depth ? int(depth->GetDesc().Format) : -1,
                    int(motion->GetDesc().Format), int(output->GetDesc().Format),
                    exposure ? int(exposure->GetDesc().Format) : -1);
            OsrInfo info{};
            info.size = sizeof info;
            if (g_api.GetInfo(c->osr, &info) == OSR_OK) update_status_from_ctx(*c, &info, true);
        }
        ++c->frames;
        return NVSDK_NGX_Result_Success;
    } catch (const std::exception& e) {
        log_msg("[opensr] EvaluateFeature exception: %s", e.what());
        return NVSDK_NGX_Result_Fail;
    } catch (...) {
        return NVSDK_NGX_Result_Fail;
    }
}

NVSDK_NGX_Result OSR_NGX_MSABI provider_d3d12_release(NVSDK_NGX_Handle* handle) {
    try {
        if (!handle) return NVSDK_NGX_Result_FAIL_InvalidParameter;
        std::unique_ptr<FeatureCtx> gone;
        uint64_t uid = 0, last_fv = 0;
        uint32_t pend = 0;
        {
            std::lock_guard<std::mutex> l(g_retire_m);
            auto it = g_features.find(handle->Id);
            if (it == g_features.end() || !it->second) return NVSDK_NGX_Result_FAIL_FeatureNotFound;
            gone = std::move(it->second);
            g_features.erase(it);
            g_uid_to_feature.erase(gone->uid);
            uid = gone->uid;
            last_fv = gone->last_submitted_val;
            pend = gone->pending_unsubmitted;
        }
        log_msg("[opensr] ReleaseFeature (handle=0x%08X, uid=%llu, frames=%llu, last_fence=%llu, unsubmitted=%u)",
                gone->handle_id, (unsigned long long)uid, (unsigned long long)gone->frames,
                (unsigned long long)last_fv, pend);
        if (gone->allocated_handle == handle) delete gone->allocated_handle;
        void* osr_ctx = gone->osr;
        gone->osr = nullptr;
        retire_osr_instance(uid, gone->dev, gone->fence, last_fv, pend, osr_ctx);
        if (gone->fence) gone->fence->Release();
        if (gone->dev) gone->dev->Release();
        clear_status_if_idle();
        return NVSDK_NGX_Result_Success;
    } catch (...) {
        return NVSDK_NGX_Result_Fail;
    }
}

unsigned int shutdown_devices(ID3D12Device* filter_dev) {
    std::vector<std::unique_ptr<FeatureCtx>> list;
    unsigned int remaining = 0;
    {
        std::lock_guard<std::mutex> l(g_retire_m);
        for (auto it = g_features.begin(); it != g_features.end();) {
            if (!filter_dev || (it->second && it->second->dev == filter_dev)) {
                g_uid_to_feature.erase(it->second->uid);
                list.push_back(std::move(it->second));
                it = g_features.erase(it);
            } else {
                ++it;
            }
        }
        remaining = static_cast<unsigned int>(g_features.size());
    }
    for (auto& gone : list) {
        if (!gone) continue;
        if (gone->allocated_handle) delete gone->allocated_handle;
        void* osr_ctx = gone->osr;
        gone->osr = nullptr;
        retire_osr_instance(gone->uid, gone->dev, gone->fence, gone->last_submitted_val, gone->pending_unsubmitted, osr_ctx);
        if (gone->fence) gone->fence->Release();
        if (gone->dev) gone->dev->Release();
    }
    wait_and_drain_retiring(filter_dev);
    clear_status_if_idle();
    return remaining;
}

NVSDK_NGX_Result OSR_NGX_MSABI provider_d3d12_shutdown() {
    try {
        log_msg("[opensr] NVSDK_NGX_D3D12_Shutdown");
        shutdown_devices(nullptr);
        return NVSDK_NGX_Result_Success;
    } catch (...) {
        return NVSDK_NGX_Result_Fail;
    }
}

// OptiProvider_Dlss Shutdown1 takes 2 arguments: (ID3D12Device*, unsigned int* OutRemaining)
NVSDK_NGX_Result OSR_NGX_MSABI provider_d3d12_shutdown1(ID3D12Device* dev, unsigned int* out_remaining) {
    try {
        log_msg("[opensr] NVSDK_NGX_D3D12_Shutdown1 (dev=%p)", dev);
        const unsigned int rem = shutdown_devices(dev);
        if (out_remaining) *out_remaining = rem;
        return NVSDK_NGX_Result_Success;
    } catch (...) {
        return NVSDK_NGX_Result_Fail;
    }
}

void* opensr_provider_get_proc(void*, const char* export_name) {
    if (!export_name) return nullptr;
    // OptiScaler resolves provider exports frequently (including every menu frame); log each export once.
    static std::atomic<uint32_t> logged_mask{0};
    auto ret = [&](void* fn, uint32_t slot) -> void* {
        const uint32_t bit = 1u << slot;
        if (fn && !(logged_mask.fetch_or(bit, std::memory_order_relaxed) & bit))
            log_msg("[opensr] GetProc(\"%s\") -> %p", export_name, fn);
        return fn;
    };
    if (std::strcmp(export_name, "NVSDK_NGX_D3D12_Init") == 0)
        return ret(reinterpret_cast<void*>(&provider_d3d12_init), 0);
    if (std::strcmp(export_name, "NVSDK_NGX_D3D12_Init_Ext") == 0)
        return ret(reinterpret_cast<void*>(&provider_d3d12_init_ext), 1);
    if (std::strcmp(export_name, "NVSDK_NGX_D3D12_Init_ProjectID") == 0)
        return ret(reinterpret_cast<void*>(&provider_d3d12_init_project_id), 2);
    if (std::strcmp(export_name, "NVSDK_NGX_D3D12_Shutdown") == 0)
        return ret(reinterpret_cast<void*>(&provider_d3d12_shutdown), 3);
    if (std::strcmp(export_name, "NVSDK_NGX_D3D12_Shutdown1") == 0)
        return ret(reinterpret_cast<void*>(&provider_d3d12_shutdown1), 4);
    if (std::strcmp(export_name, "NVSDK_NGX_D3D12_GetScratchBufferSize") == 0)
        return ret(reinterpret_cast<void*>(&provider_d3d12_get_scratch), 5);
    if (std::strcmp(export_name, "NVSDK_NGX_D3D12_CreateFeature") == 0)
        return ret(reinterpret_cast<void*>(&provider_d3d12_create), 6);
    if (std::strcmp(export_name, "NVSDK_NGX_D3D12_ReleaseFeature") == 0)
        return ret(reinterpret_cast<void*>(&provider_d3d12_release), 7);
    if (std::strcmp(export_name, "NVSDK_NGX_D3D12_GetFeatureRequirements") == 0)
        return ret(reinterpret_cast<void*>(&provider_d3d12_get_feat_req), 8);
    if (std::strcmp(export_name, "NVSDK_NGX_D3D12_EvaluateFeature") == 0)
        return ret(reinterpret_cast<void*>(&provider_d3d12_evaluate), 9);
    return nullptr;
}

// ---- Process Termination Exit Guard ----
using PfnNtTerminateProcess = LONG(NTAPI*)(HANDLE, LONG);
PfnNtTerminateProcess g_real_terminate = nullptr;
void* g_hooked_terminate_target = nullptr;

LONG NTAPI hk_terminate(HANDLE process, LONG status) {
    const bool self = (process == GetCurrentProcess()) ||
                      (process != nullptr && GetProcessId(process) == GetCurrentProcessId());
    if (self) {
        g_exiting.store(true, std::memory_order_release);
        if (!g_terminate_logged.exchange(true)) {
            osr::plugin::flush_pending_font();
            log_msg("[opensr] process exiting via NtTerminateProcess (status=0x%08lX)", (unsigned long)status);
            flush_log();
        }
    }
    return g_real_terminate(process, status);
}

void install_exit_guard() {
    const MH_STATUS mh = MH_Initialize();
    if (mh == MH_OK || mh == MH_ERROR_ALREADY_INITIALIZED) {
        g_mh_inited.store(true, std::memory_order_release);
        if (HMODULE ntdll = GetModuleHandleW(L"ntdll.dll")) {
            void* fn = reinterpret_cast<void*>(GetProcAddress(ntdll, "NtTerminateProcess"));
            if (fn && MH_CreateHook(fn, reinterpret_cast<void*>(&hk_terminate),
                                    reinterpret_cast<void**>(&g_real_terminate)) == MH_OK &&
                MH_EnableHook(fn) == MH_OK) {
                g_hooked_terminate_target = fn;
            }
        }
    }
}

void initialize_asi_from(void* caller) {
    std::call_once(g_init_once, [caller] {
        HMODULE host_mod = nullptr;
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(caller), &host_mod);
        if (!host_mod || host_mod == g_self) host_mod = GetModuleHandleW(nullptr);

        resolve_directories(host_mod);
        osr::embed::root = fs::path(g_host_dir);
        osr::embed::data_dir = fs::path(g_spv_dir);
        osr::embed::adapter_ids = &kmt_ids;
        g_api_ok = (OsrGetApi(OSR_ABI_VERSION, &g_api) == OSR_OK);

        install_exit_guard();
        g_initialized.store(true, std::memory_order_release);
        log_msg("[opensr] opensr-amd.asi v%s (%s) loaded by %s, spv=%s, api=%s",
                OSR_RUNTIME_VERSION, OPENSR_BUILD_STAMP,
                osr::u8::module_file(host_mod).c_str(),
                osr::u8::narrow(g_spv_dir).c_str(),
                g_api_ok ? "ok" : "failed");
    });
}

}  // namespace

namespace osr::plugin {

void log_line(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    log_v(fmt, ap);
    va_end(ap);
}

std::string host_folder() { return osr::u8::narrow(g_host_dir); }

std::string lang_folder() {
    const fs::path p = fs::path(g_data_dir) / L"lang";
    return osr::u8::text(p);
}

Status status_snapshot() {
    std::lock_guard<std::mutex> l(g_status_m);
    return g_status;
}

}  // namespace osr::plugin

extern "C" void InitializeASI() {
    try {
        initialize_asi_from(OSR_RETURN_ADDRESS());
    } catch (...) {
    }
}

extern "C" bool OptiPluginInit(const OptiPluginApi* api, OptiPlugin* plugin) {
    try {
        initialize_asi_from(OSR_RETURN_ADDRESS());
        return osr::plugin::init(api, plugin, &opensr_provider_get_proc);
    } catch (...) {
        return false;
    }
}

BOOL WINAPI DllMain(HINSTANCE module, DWORD reason, LPVOID reserved) {
    if (reason == DLL_PROCESS_ATTACH) {
        g_self = module;
        DisableThreadLibraryCalls(module);
    } else if (reason == DLL_PROCESS_DETACH && reserved) {
        // ExitProcess: never call into D3D12/Vulkan or join threads under loader lock.
        g_exiting.store(true, std::memory_order_release);
        if (g_initialized.load(std::memory_order_relaxed)) {
            log_msg("[opensr] process exiting (DLL_PROCESS_DETACH reserved!=null)");
        }
        if (std::unique_lock<std::mutex> lock(g_retire_m, std::try_to_lock); lock.owns_lock()) {
            for (auto& [id, ctx] : g_features) (void)ctx.release();
            g_features.clear();
            g_uid_to_feature.clear();
            g_retiring.clear();
            g_dev_fences.clear();
        }
        flush_log();
    } else if (reason == DLL_PROCESS_DETACH) {
        // Explicit FreeLibrary unload: cleanly wait/drain retired GPU fences and unhook.
        if (g_initialized.load(std::memory_order_relaxed)) {
            osr::plugin::flush_pending_font();
            shutdown_devices(nullptr);
            if (g_hooked_exec_cl_target) {
                MH_DisableHook(g_hooked_exec_cl_target);
                MH_RemoveHook(g_hooked_exec_cl_target);
                g_hooked_exec_cl_target = nullptr;
            }
            if (g_hooked_terminate_target) {
                MH_DisableHook(g_hooked_terminate_target);
                MH_RemoveHook(g_hooked_terminate_target);
                g_hooked_terminate_target = nullptr;
            }
            log_msg("[opensr] unloaded cleanly (FreeLibrary)");
        }
        flush_log();
        std::lock_guard<std::mutex> l(g_log_m);
        if (g_logf) { std::fclose(g_logf); g_logf = nullptr; }
    }
    return TRUE;
}
