// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 OpenNR
//
// onr_asi: the shared shell of our OptiScaler ASI plugins (OpenSR, OpenFG). An ASI is loaded by OptiScaler from its
// plugins folder ([Plugins] LoadAsiPlugins=true) inside OptiScaler's DllMain, and InitializeASI is called right after.
// The shell finds the host module from the caller, tells which OptiScaler it is, opens the plugin's own ini and log
// beside it and hands over to the mod, which then installs its hooks (ngx_hooks.h) or stays off.
//
// A mod defines one onr_asi::Mod and puts ONR_ASI_ENTRY(mod) in one of its .cpp files.
#pragma once
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <cstdint>
#include <string>

namespace onr_asi {

enum class HostKind {
    Unknown,             // no OptiScaler NGX exports found: the plugin stays off
    OurFork,             // OptiScaler OpenNR build: OpenSR / OpenFG are built in, the plugin stays off
    Official,            // official OptiScaler without the provider plugin API (0.9.x): hooks mode
    OfficialProviders,   // official OptiScaler 10+ (plugin API with RegisterProvider): hooks mode for now
};
const char* host_kind_name(HostKind k);

struct Host {
    HMODULE module = nullptr;
    HostKind kind = HostKind::Unknown;
    std::wstring path;              // the host DLL (dxgi.dll, winmm.dll, OptiScaler.asi...)
    std::wstring dir;               // its folder: data folders, the plugin's ini and log
    std::string product;            // version resource: ProductName
    std::string version;            // version resource: ProductVersion
    uint32_t major = 0, minor = 0;  // FileVersion
    bool ngx_exports = false;       // exports NVSDK_NGX_D3D12_CreateFeature
    uint32_t plugin_api = 0;        // OptiPluginApi version given to OptiPluginInit (0: not called yet / none)
};

// Tells the host apart from its module alone (no side effects).
Host identify_host(HMODULE module);
// The module holding addr (refcount unchanged), or null.
HMODULE module_from_address(const void* addr);
// The loaded module that looks like OptiScaler (exports NVSDK_NGX_D3D12_CreateFeature, ProductName OptiScaler);
// for an ASI started by another loader. Null when none.
HMODULE find_optiscaler();

struct Mod {
    const char* name;        // "OpenSR": <name>.ini and <name>-plugin.log beside the host, log prefix
    const char* version;     // logged
    const char* default_ini; // written as <name>.ini when it is missing (may be null)
    // Called once from InitializeASI (loader lock held: hooks and file reads only, nothing that loads DLLs or makes
    // devices). The host is identified; false leaves the plugin off.
    bool (*start)(const Host& host);
    const char* what = nullptr;        // "DLSS Super Resolution": beside its name in the sidebar
    const char* host_does = nullptr;   // "OptiScaler upscales": what happens while the mod is off or refuses
};

// The InitializeASI body. caller = the return address of InitializeASI (inside OptiScaler).
void initialize(const Mod& mod, void* caller);
// The OptiPluginInit body (OptiScaler 10+ and our fork call it after InitializeASI). Only reads the API version.
void plugin_init(const void* api);
const Host& host();
const Mod& mod();
std::wstring widen(const char* utf8);

// ---- ini: <name>.ini beside the host (ANSI, UTF-8 without BOM or UTF-16); values as UTF-8 ----------------------------
std::wstring ini_path();
std::string ini_string(const char* section, const char* key, const char* fallback);
bool ini_bool(const char* section, const char* key, bool fallback);   // true/false/1/0/on/off/yes/no, else fallback
int ini_int(const char* section, const char* key, int fallback);      // "auto" or empty: fallback
bool ini_set(const char* section, const char* key, const char* value);
// A key of OptiScaler.ini (beside the host), as text; empty when absent or "auto".
std::string host_ini_string(const char* section, const char* key);

// ---- log: <name>-plugin.log beside the host, truncated at start; [Log] Enabled=false turns it off ------------------------
void log(const char* fmt, ...);

// ---- hotkey: a key from the ini ("F11", "0x7A", "122", "Ctrl+F10", "Shift+Alt+End", "Insert", "K"); 0 = none ----------
// The code is the virtual key in the low byte plus kCtrl / kShift / kAlt for the modifiers held with it.
constexpr int kCtrl = 0x100, kShift = 0x200, kAlt = 0x400;
int parse_key(const std::string& text);
std::string key_name(int code);   // "Ctrl+F10"
// True once per press (polled from a frame callback) while a window of the game's process has the focus, or when the
// press came through inject_key.
bool key_pressed(int code);
// A press as if typed (tests: the exported OnrAsiKey).
void inject_key(int code);

// ---- hooks (MinHook) ----------------------------------------------------------------------------------------------
// Hooks the export name of module m; original receives the trampoline. False (logged) when the export is missing or
// MinHook refuses. Hooks are enabled at once.
bool hook_export(HMODULE m, const char* name, void* detour, void** original);
// The same for a function address (a COM method read from a vtable); what names it in the log.
bool hook_address(void* target, void* detour, void** original, const char* what);

}  // namespace onr_asi

// The two exports OptiScaler looks for. InitializeASI is called inside OptiScaler's DllMain; OptiPluginInit (10+ and
// our fork) right after it. OnrAsiKey: a key press from outside (tests).
#define ONR_ASI_ENTRY(mod_object)                                                                  \
    extern "C" __declspec(dllexport) void InitializeASI() { onr_asi::initialize(mod_object, _ReturnAddress()); } \
    extern "C" __declspec(dllexport) bool OptiPluginInit(const void* api, void*) {               \
        onr_asi::plugin_init(api);                                                               \
        return true;                                                                             \
    }                                                                                            \
    extern "C" __declspec(dllexport) void OnrAsiKey(int code) { onr_asi::inject_key(code); }

#include <intrin.h>
#pragma intrinsic(_ReturnAddress)
