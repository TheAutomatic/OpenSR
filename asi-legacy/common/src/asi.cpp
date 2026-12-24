// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 OpenNR
#include "onr_asi/asi.h"
#include "onr_asi/overlay.h"
#include "ui_internal.h"

#include <MinHook.h>
#include <psapi.h>

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <filesystem>
#include <mutex>
#include <vector>

namespace onr_asi {

std::wstring widen(const char* s) {
    if (!s || !*s) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    std::wstring w(size_t(n > 0 ? n - 1 : 0), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s, -1, w.data(), n);
    return w;
}

namespace {

Host g_host;
const Mod* g_mod = nullptr;
std::mutex g_log_m;
FILE* g_log = nullptr;
bool g_mh = false;

std::string narrow(const std::wstring& w) {
    if (w.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), int(w.size()), nullptr, 0, nullptr, nullptr);
    std::string s(size_t(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), int(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}

// GetPrivateProfileStringW reads an .ini without a UTF-16 BOM in the ANSI code page, so a UTF-8 one comes back as its
// bytes in that code page: those bytes are taken back and kept when they are valid UTF-8
std::string profile_value(const wchar_t* v) {
    char b[2048];
    BOOL lossy = FALSE;
    const int n = WideCharToMultiByte(CP_ACP, 0, v, -1, b, sizeof b, nullptr, &lossy);
    std::string s = n > 0 && !lossy && MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, b, -1, nullptr, 0) ? std::string(b) : narrow(v);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.pop_back();
    return s;
}

std::wstring module_path(HMODULE m) {
    std::wstring p(MAX_PATH, L'\0');
    for (;;) {
        const DWORD n = GetModuleFileNameW(m, p.data(), DWORD(p.size()));
        if (n == 0) return {};
        if (n < p.size()) return p.substr(0, n);
        p.resize(p.size() * 2);
    }
}

// ProductName / ProductVersion strings and FileVersion of a loaded module (read from the mapped image)
void read_version(HMODULE m, Host& h) {
    const std::wstring path = module_path(m);
    DWORD dummy = 0;
    const DWORD n = GetFileVersionInfoSizeW(path.c_str(), &dummy);
    if (!n) return;
    std::vector<uint8_t> buf(n);
    if (!GetFileVersionInfoW(path.c_str(), 0, n, buf.data())) return;
    VS_FIXEDFILEINFO* fi = nullptr;
    UINT len = 0;
    if (VerQueryValueW(buf.data(), L"\\", reinterpret_cast<void**>(&fi), &len) && fi) {
        h.major = HIWORD(fi->dwFileVersionMS);
        h.minor = LOWORD(fi->dwFileVersionMS);
    }
    struct Lang { WORD lang, cp; }* tr = nullptr;
    if (!VerQueryValueW(buf.data(), L"\\VarFileInfo\\Translation", reinterpret_cast<void**>(&tr), &len) || len < sizeof(Lang)) return;
    auto str = [&](const wchar_t* key) {
        wchar_t q[128];
        swprintf(q, 128, L"\\StringFileInfo\\%04x%04x\\%s", tr->lang, tr->cp, key);
        wchar_t* v = nullptr;
        return VerQueryValueW(buf.data(), q, reinterpret_cast<void**>(&v), &len) && v ? narrow(v) : std::string();
    };
    h.product = str(L"ProductName");
    h.version = str(L"ProductVersion");
}

bool contains_ci(const std::string& s, const char* what) {
    std::string a = s, b = what;
    for (auto& c : a) c = char(tolower(uint8_t(c)));
    for (auto& c : b) c = char(tolower(uint8_t(c)));
    return a.find(b) != std::string::npos;
}

void open_log() {
    if (ini_string("Log", "Enabled", "true") == "false") return;
    const std::wstring p = g_host.dir + L"\\" + widen(g_mod->name) + L"-plugin.log";
    g_log = _wfopen(p.c_str(), L"w");
}

}  // namespace

const char* host_kind_name(HostKind k) {
    switch (k) {
        case HostKind::OurFork: return "OptiScaler OpenNR build";
        case HostKind::Official: return "official OptiScaler";
        case HostKind::OfficialProviders: return "official OptiScaler with the provider API";
        default: return "unknown host";
    }
}

HMODULE module_from_address(const void* addr) {
    HMODULE m = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            static_cast<LPCWSTR>(addr), &m))
        return nullptr;
    return m;
}

Host identify_host(HMODULE m) {
    Host h;
    if (!m) return h;
    h.module = m;
    h.path = module_path(m);
    h.dir = std::filesystem::path(h.path).parent_path().wstring();
    h.ngx_exports = GetProcAddress(m, "NVSDK_NGX_D3D12_CreateFeature") != nullptr;
    read_version(m, h);
    if (!h.ngx_exports) return h;
    // our fork tags its product version ("0.6.10-opennr (...)"); the official one is "0.9.5-final (...)", "10.0.0..."
    if (contains_ci(h.version, "-opennr") || contains_ci(h.product, "opennr"))
        h.kind = HostKind::OurFork;
    else
        h.kind = h.major >= 10 ? HostKind::OfficialProviders : HostKind::Official;
    return h;
}

HMODULE find_optiscaler() {
    HMODULE mods[1024];
    DWORD bytes = 0;
    if (!K32EnumProcessModules(GetCurrentProcess(), mods, sizeof mods, &bytes)) return nullptr;
    for (DWORD i = 0; i < bytes / sizeof(HMODULE); ++i) {
        if (!GetProcAddress(mods[i], "NVSDK_NGX_D3D12_CreateFeature")) continue;
        Host h;
        read_version(mods[i], h);
        if (contains_ci(h.product, "optiscaler")) return mods[i];
    }
    return nullptr;
}

void initialize(const Mod& mod, void* caller) {
    if (g_mod) return;
    g_mod = &mod;
    HMODULE m = module_from_address(caller);
    g_host = identify_host(m);
    if (!g_host.ngx_exports) {   // started by something else (another ASI loader): look for OptiScaler itself
        if (HMODULE o = find_optiscaler()) g_host = identify_host(o);
    }
    if (g_host.dir.empty()) {    // nothing found: ini and log beside the plugin
        Host self = identify_host(module_from_address(reinterpret_cast<void*>(&initialize)));
        g_host.dir = std::filesystem::path(self.path).parent_path().parent_path().wstring();
    }
    if (mod.default_ini && GetFileAttributesW(ini_path().c_str()) == INVALID_FILE_ATTRIBUTES) {
        if (FILE* f = _wfopen(ini_path().c_str(), L"wb")) {
            fputs(mod.default_ini, f);
            fclose(f);
        }
    }
    open_log();
    log("%s %s, host %s (%s, %s %s)", mod.name, mod.version, narrow(g_host.path).c_str(), host_kind_name(g_host.kind),
        g_host.product.c_str(), g_host.version.c_str());
    if (g_host.kind == HostKind::Unknown) {
        log("no OptiScaler NGX entry points in the host: staying off");
        return;
    }
    if (!ini_bool("General", "Enabled", true)) {
        log("[General] Enabled=false: staying off");
        return;
    }
    ui::start();
    if (!mod.start(g_host)) log("staying off");
}

void plugin_init(const void* api) {
    // OptiPluginApi starts with { uint32_t size; uint32_t version; } in every build that has it
    if (!api) return;
    g_host.plugin_api = static_cast<const uint32_t*>(api)[1];
    log("OptiPluginInit: plugin API version %u", g_host.plugin_api);
}

const Host& host() { return g_host; }
const Mod& mod() { return *g_mod; }

std::wstring ini_path() { return g_host.dir + L"\\" + widen(g_mod ? g_mod->name : "plugin") + L".ini"; }

std::string ini_string(const char* section, const char* key, const char* fallback) {
    wchar_t v[512] = {};
    GetPrivateProfileStringW(widen(section).c_str(), widen(key).c_str(), L"\x01", v, 512, ini_path().c_str());
    if (v[0] == 1) return fallback ? fallback : "";
    return profile_value(v);
}

bool ini_bool(const char* section, const char* key, bool fallback) {
    std::string s = ini_string(section, key, "");
    for (auto& c : s) c = char(tolower(uint8_t(c)));
    if (s == "true" || s == "1" || s == "on" || s == "yes") return true;
    if (s == "false" || s == "0" || s == "off" || s == "no") return false;
    return fallback;
}

int ini_int(const char* section, const char* key, int fallback) {
    const std::string s = ini_string(section, key, "");
    if (s.empty() || s == "auto") return fallback;
    char* end = nullptr;
    const long v = strtol(s.c_str(), &end, 0);
    return end && *end == '\0' ? int(v) : fallback;
}

bool ini_set(const char* section, const char* key, const char* value) {
    return WritePrivateProfileStringW(widen(section).c_str(), widen(key).c_str(), widen(value).c_str(), ini_path().c_str()) != 0;
}

std::string host_ini_string(const char* section, const char* key) {
    wchar_t v[512] = {};
    const std::wstring p = g_host.dir + L"\\OptiScaler.ini";
    GetPrivateProfileStringW(widen(section).c_str(), widen(key).c_str(), L"", v, 512, p.c_str());
    const std::string s = profile_value(v);
    return s == "auto" ? std::string() : s;
}

void log(const char* fmt, ...) {
    if (!g_log) return;
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    SYSTEMTIME t;
    GetLocalTime(&t);
    std::lock_guard<std::mutex> l(g_log_m);
    fprintf(g_log, "%02d:%02d:%02d.%03d %s\n", t.wHour, t.wMinute, t.wSecond, t.wMilliseconds, buf);
    fflush(g_log);
}

namespace {

struct KeyName {
    const char* name;
    int vk;
};
const KeyName kKeys[] = {{"Insert", VK_INSERT}, {"Delete", VK_DELETE}, {"Home", VK_HOME},     {"End", VK_END},
                         {"PageUp", VK_PRIOR},  {"PageDown", VK_NEXT}, {"Pause", VK_PAUSE},   {"ScrollLock", VK_SCROLL},
                         {"Up", VK_UP},         {"Down", VK_DOWN},     {"Left", VK_LEFT},     {"Right", VK_RIGHT},
                         {"Backspace", VK_BACK}, {"Tab", VK_TAB},      {"Enter", VK_RETURN},  {"Space", VK_SPACE}};

std::atomic<bool> g_down[256];
std::atomic<bool> g_injected[256];

bool ours_in_front() {
    DWORD pid = 0;
    HWND w = GetForegroundWindow();
    return w && GetWindowThreadProcessId(w, &pid) && pid == GetCurrentProcessId();
}

}  // namespace

int parse_key(const std::string& text) {
    int mods = 0;
    std::string t = text;
    for (;;) {   // modifiers, "+" between
        const size_t plus = t.find('+');
        if (plus == std::string::npos || plus + 1 >= t.size()) break;
        const std::string m = t.substr(0, plus);
        if (_stricmp(m.c_str(), "Ctrl") == 0 || _stricmp(m.c_str(), "Control") == 0) mods |= kCtrl;
        else if (_stricmp(m.c_str(), "Shift") == 0) mods |= kShift;
        else if (_stricmp(m.c_str(), "Alt") == 0) mods |= kAlt;
        else return 0;
        t = t.substr(plus + 1);
    }
    if (t.empty()) return 0;
    int vk = 0;
    if ((t[0] == 'F' || t[0] == 'f') && t.size() > 1 && isdigit(uint8_t(t[1]))) {
        const int n = atoi(t.c_str() + 1);
        vk = n >= 1 && n <= 24 ? VK_F1 + n - 1 : 0;
    } else if (t.size() == 1 && isalnum(uint8_t(t[0]))) {
        vk = toupper(uint8_t(t[0]));
    } else {
        for (const auto& k : kKeys)
            if (_stricmp(t.c_str(), k.name) == 0) vk = k.vk;
        if (!vk) {
            char* end = nullptr;
            const long v = strtol(t.c_str(), &end, 0);
            vk = end && *end == '\0' && v > 0 && v < 256 ? int(v) : 0;
        }
    }
    return vk ? vk | mods : 0;
}

std::string key_name(int code) {
    if (!code) return "none";
    std::string s = (code & kCtrl) ? "Ctrl+" : "";
    if (code & kShift) s += "Shift+";
    if (code & kAlt) s += "Alt+";
    const int vk = code & 0xFF;
    if (vk >= VK_F1 && vk <= VK_F24) return s + "F" + std::to_string(vk - VK_F1 + 1);
    if (isalnum(vk)) return s + char(vk);
    for (const auto& k : kKeys)
        if (k.vk == vk) return s + k.name;
    char b[8];
    snprintf(b, sizeof b, "0x%02X", vk);
    return s + b;
}

bool key_pressed(int code) {
    const int vk = code & 0xFF;
    if (vk <= 0) return false;
    if (g_injected[vk].exchange(false)) return true;
    const bool now = ui::input::raw_down(vk);   // the real state: the sidebar or another mod may hold user32's
    const bool was = g_down[vk].exchange(now);
    if (!now || was || !ours_in_front()) return false;
    const auto held = [](int k) { return ui::input::raw_down(k); };
    return (!(code & kCtrl) || held(VK_CONTROL)) && (!(code & kShift) || held(VK_SHIFT)) && (!(code & kAlt) || held(VK_MENU));
}

void inject_key(int code) {
    if (code & 0xFF) g_injected[code & 0xFF] = true;
    ui::inject(code);
}

bool hook_export(HMODULE m, const char* name, void* detour, void** original) {
    void* target = reinterpret_cast<void*>(GetProcAddress(m, name));
    if (!target) {
        log("hook %s: not exported by the host", name);
        return false;
    }
    return hook_address(target, detour, original, name);
}

bool hook_address(void* target, void* detour, void** original, const char* name) {
    if (!g_mh) {
        const MH_STATUS s = MH_Initialize();
        if (s != MH_OK && s != MH_ERROR_ALREADY_INITIALIZED) {
            log("MinHook: %s", MH_StatusToString(s));
            return false;
        }
        g_mh = true;
    }
    MH_STATUS s = MH_CreateHook(target, detour, original);
    if (s == MH_OK) s = MH_EnableHook(target);
    if (s != MH_OK) {
        log("hook %s: %s", name, MH_StatusToString(s));
        return false;
    }
    return true;
}

}  // namespace onr_asi
