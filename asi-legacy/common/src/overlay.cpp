// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 OpenNR
#include "onr_asi/overlay.h"

#include "onr_asi/ngx_hooks.h"
#include "ui_internal.h"

#include <d3d12.h>
#include <dxgi1_6.h>

#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>

namespace onr_asi::ui {
namespace {

struct Opt {
    Option o;
    std::atomic<int> v{0};
};

std::mutex g_m;   // options, status, notice, injected keys
std::vector<std::unique_ptr<Opt>> g_opts;
void (*g_changed)(int, int) = nullptr;
std::string g_status, g_notice;
std::atomic<ULONGLONG> g_notice_until{0};
std::deque<int> g_injected;
Config g_cfg;
bool g_on = true;
std::atomic<bool> g_attached{false};
std::once_flag g_once;

std::string lower(std::string s) {
    for (auto& c : s) c = char(tolower(uint8_t(c)));
    return s;
}

float clamped(const char* key, float lo, float hi) {
    const float v = float(atof(ini_string("Overlay", key, "1").c_str()));
    return v >= lo && v <= hi ? v : 1.0f;
}

void read_config() {
    Config& c = g_cfg;
    c.notices = ini_bool("Overlay", "Notifications", true);
    c.panel_key = parse_key(ini_string("Overlay", "PanelKey", "Ctrl+F10"));
    const std::string mk = lower(ini_string("Overlay", "MenuKey", "optiscaler"));
    c.menu_key = mk == "optiscaler" || mk == "auto" ? -1 : mk.empty() || mk == "none" ? 0 : parse_key(mk);
    c.pass_menu_key = ini_bool("Overlay", "PassMenuKey", true);
    const std::string p = lower(ini_string("Overlay", "Position", "top-right"));
    c.corner = (p.find("bottom") != std::string::npos ? 2 : 0) | (p.find("left") != std::string::npos ? 0 : 1);
    c.scale = clamped("Scale", 0.5f, 3.0f);
    c.text_scale = clamped("TextScale", 0.75f, 2.0f);
    c.seconds = std::max(1, ini_int("Overlay", "NoticeSeconds", 5));
    c.idle_ms = std::max(0, ini_int("Overlay", "IdleMs", 5000));
    c.language = ini_string("Overlay", "Language", "auto");
    c.theme = std::clamp(ini_int("Overlay", "Theme", 0), 0, 5);
    const std::wstring dir = host().dir + L"\\" + std::wstring(mod().name, mod().name + strlen(mod().name));
    std::wstring d = dir;
    for (size_t i = host().dir.size() + 1; i < d.size(); ++i) d[i] = wchar_t(towlower(d[i]));
    const int n = WideCharToMultiByte(CP_UTF8, 0, d.c_str(), -1, nullptr, 0, nullptr, nullptr);
    std::string u(size_t(n > 0 ? n - 1 : 0), '\0');
    WideCharToMultiByte(CP_UTF8, 0, d.c_str(), -1, u.data(), n, nullptr, nullptr);
    c.lang_dir = u + "\\lang";
}

// ---- the Present hooks -----------------------------------------------------------------------------------------
using PresentFn = HRESULT(STDMETHODCALLTYPE*)(IDXGISwapChain*, UINT, UINT);
using Present1Fn = HRESULT(STDMETHODCALLTYPE*)(IDXGISwapChain1*, UINT, UINT, const DXGI_PRESENT_PARAMETERS*);
using ColorSpaceFn = HRESULT(STDMETHODCALLTYPE*)(IDXGISwapChain3*, DXGI_COLOR_SPACE_TYPE);
PresentFn o_present = nullptr;
Present1Fn o_present1 = nullptr;
ColorSpaceFn o_cs = nullptr;

ID3D12CommandQueue* queue_of(IDXGISwapChain* sc);

void frame(IDXGISwapChain* sc) {
    static thread_local bool inside = false;   // a Present inside a Present (wrappers): the outer one draws
    if (inside) return;
    inside = true;
    if (ID3D12CommandQueue* q = queue_of(sc)) {
        sidebar_present(sc, q);
        q->Release();
    }
    inside = false;
}

HRESULT STDMETHODCALLTYPE hk_present(IDXGISwapChain* sc, UINT sync, UINT flags) {
    if (!(flags & DXGI_PRESENT_TEST)) frame(sc);
    return o_present(sc, sync, flags);
}

HRESULT STDMETHODCALLTYPE hk_present1(IDXGISwapChain1* sc, UINT sync, UINT flags, const DXGI_PRESENT_PARAMETERS* p) {
    if (!(flags & DXGI_PRESENT_TEST)) frame(sc);
    return o_present1(sc, sync, flags, p);
}

HRESULT STDMETHODCALLTYPE hk_cs(IDXGISwapChain3* sc, DXGI_COLOR_SPACE_TYPE cs) {
    const HRESULT r = o_cs(sc, cs);
    if (SUCCEEDED(r)) sidebar_colour_space(sc, int(cs));
    return r;
}

// Every queue that ran work in the process (ExecuteCommandLists is hooked): the swapchain's queue is read from the
// swapchain object and drawn on only when it is one of them.
using ExecuteFn = void(STDMETHODCALLTYPE*)(ID3D12CommandQueue*, UINT, ID3D12CommandList* const*);
ExecuteFn o_execute = nullptr;
std::mutex g_q_m;
std::vector<void*> g_queues;
size_t g_q_off = 0;   // where a swapchain keeps its queue (found on the throwaway one), 0 unknown

void STDMETHODCALLTYPE hk_execute(ID3D12CommandQueue* q, UINT n, ID3D12CommandList* const* lists) {
    {
        std::lock_guard<std::mutex> l(g_q_m);
        if (std::find(g_queues.begin(), g_queues.end(), q) == g_queues.end()) g_queues.push_back(q);
    }
    o_execute(q, n, lists);
}

// The first pointer-sized field of obj (past the vtable, within 4 KB) that holds value; 0 when none.
size_t field_of(const void* obj, const void* value) {
    __try {
        for (size_t o = 8; o < 4096; o += 8)
            if (*reinterpret_cast<void* const*>(static_cast<const char*>(obj) + o) == value) return o;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
    }
    return 0;
}

void* read_field(const void* obj, size_t off) {
    __try {
        return *reinterpret_cast<void* const*>(static_cast<const char*>(obj) + off);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return nullptr;
    }
}

// The D3D12 queue the swapchain presents on (its GetDevice does not give it), AddRef'd; null for any other swapchain.
ID3D12CommandQueue* queue_of(IDXGISwapChain* sc) {
    if (!g_q_off) return nullptr;
    void* v = read_field(sc, g_q_off);
    std::lock_guard<std::mutex> l(g_q_m);
    if (!v || std::find(g_queues.begin(), g_queues.end(), v) == g_queues.end()) return nullptr;
    auto* q = static_cast<ID3D12CommandQueue*>(v);
    q->AddRef();
    return q;
}

LRESULT CALLBACK probe_proc(HWND w, UINT m, WPARAM a, LPARAM b) { return DefWindowProcW(w, m, a, b); }

// A 16x16 swapchain from the system dxgi.dll (OptiScaler leaves swapchains under 100 pixels alone as overlays):
// its vtable is the one of every real flip-model swapchain in the process.
void hook_present(ID3D12Device* dev) {
    wchar_t sys[MAX_PATH] = {};
    GetSystemDirectoryW(sys, MAX_PATH);
    HMODULE dx = LoadLibraryW((std::wstring(sys) + L"\\dxgi.dll").c_str());
    auto make = dx ? reinterpret_cast<HRESULT(WINAPI*)(UINT, REFIID, void**)>(GetProcAddress(dx, "CreateDXGIFactory2")) : nullptr;
    HINSTANCE self = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, reinterpret_cast<LPCWSTR>(&probe_proc), &self);
    WNDCLASSEXW wc{sizeof wc};
    wc.lpfnWndProc = probe_proc, wc.hInstance = self, wc.lpszClassName = L"onr_asi_probe";
    RegisterClassExW(&wc);
    HWND w = CreateWindowExW(WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE, wc.lpszClassName, L"", WS_POPUP, 0, 0, 16, 16, nullptr, nullptr, self, nullptr);
    ID3D12CommandQueue* q = nullptr;
    IDXGIFactory2* f = nullptr;
    IDXGISwapChain1* sc = nullptr;
    D3D12_COMMAND_QUEUE_DESC qd{D3D12_COMMAND_LIST_TYPE_DIRECT};
    DXGI_SWAP_CHAIN_DESC1 d{};
    d.Width = 16, d.Height = 16, d.Format = DXGI_FORMAT_R8G8B8A8_UNORM, d.SampleDesc = {1, 0};
    d.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT, d.BufferCount = 2, d.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    if (w && make && SUCCEEDED(make(0, IID_PPV_ARGS(&f))) && SUCCEEDED(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q))) &&
        SUCCEEDED(f->CreateSwapChainForHwnd(q, w, &d, nullptr, nullptr, &sc))) {
        g_q_off = field_of(sc, q);
        void** vt = *reinterpret_cast<void***>(sc);
        void** qvt = *reinterpret_cast<void***>(q);
        const bool ok = g_q_off &&
                        hook_address(qvt[10], reinterpret_cast<void*>(&hk_execute), reinterpret_cast<void**>(&o_execute), "ID3D12CommandQueue::ExecuteCommandLists") &&
                        hook_address(vt[8], reinterpret_cast<void*>(&hk_present), reinterpret_cast<void**>(&o_present), "IDXGISwapChain::Present");
        if (ok) {
            hook_address(vt[22], reinterpret_cast<void*>(&hk_present1), reinterpret_cast<void**>(&o_present1), "IDXGISwapChain1::Present1");
            hook_address(vt[38], reinterpret_cast<void*>(&hk_cs), reinterpret_cast<void**>(&o_cs), "IDXGISwapChain3::SetColorSpace1");
        }
        g_attached = ok;
        const int mk = g_cfg.menu_key < 0 ? optiscaler_menu_key() : g_cfg.menu_key;
        log("overlay: %s (queue field at 0x%zX; sidebar keys %s and %s)", ok ? "Present hooked" : "Present not hooked, nothing on screen", g_q_off,
            key_name(mk).c_str(), key_name(g_cfg.panel_key).c_str());
    } else {
        log("overlay: no throwaway swapchain, nothing on screen");
    }
    if (sc) sc->Release();
    if (q) q->Release();
    if (f) f->Release();
    if (w) DestroyWindow(w);
    UnregisterClassW(wc.lpszClassName, self);
}

}  // namespace

// ---- for the sidebar ------------------------------------------------------------------------------------------
const Config& config() { return g_cfg; }

void set_config_value(const char* key, const std::string& value) {
    ini_set("Overlay", key, value.c_str());
    read_config();
}

Snapshot snapshot() {
    Snapshot s;
    std::lock_guard<std::mutex> l(g_m);
    s.status = g_status;
    s.notice = g_notice;
    s.notice_on = notice_on();
    for (size_t i = 0; i < g_opts.size(); ++i) {
        const Opt& o = *g_opts[i];
        OptView v;
        v.id = int(i), v.value = o.v, v.o = o.o;
        if (o.o.needs >= 0 && o.o.needs < int(g_opts.size())) {
            const Opt& n = *g_opts[size_t(o.o.needs)];
            v.usable = n.o.words[size_t(n.v.load())] == "true";
        }
        s.opts.push_back(std::move(v));
    }
    return s;
}

bool notice_on() { return g_cfg.notices && GetTickCount64() < g_notice_until; }

void choose(int id, int value) {
    {
        std::lock_guard<std::mutex> l(g_m);
        if (id < 0 || id >= int(g_opts.size())) return;
        Opt& o = *g_opts[size_t(id)];
        if (value < 0 || value >= int(o.o.words.size()) || value == o.v) return;
        o.v = value;
        ini_set(o.o.section.c_str(), o.o.key.c_str(), o.o.words[size_t(value)].c_str());
        log("sidebar: %s = %s", o.o.label.c_str(), o.o.words[size_t(value)].c_str());
    }
    if (g_changed) g_changed(id, value);
}

void turn(bool on) {
    set_enabled(on);
    ini_set("General", "Active", on ? "true" : "false");
    if (on) notify("%s on", mod().name);
    else notify("%s off: %s", mod().name, mod().host_does ? mod().host_does : "OptiScaler takes over");
}

void inject(int code) {
    std::lock_guard<std::mutex> l(g_m);
    if (g_injected.size() < 64) g_injected.push_back(code);
}

bool take_injected(int& code) {
    std::lock_guard<std::mutex> l(g_m);
    if (g_injected.empty()) return false;
    code = g_injected.front();
    g_injected.pop_front();
    return true;
}

// ---- for the mod ------------------------------------------------------------------------------------------------
void start() {
    g_on = ini_bool("Overlay", "Enabled", true);
    read_config();
    if (!ini_bool("General", "Active", true)) {
        set_enabled(false);
        log("[General] Active=false: starts off (the sidebar or the toggle key turns it on)");
    }
}

int add_option(const Option& o) {
    std::lock_guard<std::mutex> l(g_m);
    auto p = std::make_unique<Opt>();
    p->o = o;
    int v = o.value;
    const std::string w = ini_string(o.section.c_str(), o.key.c_str(), "");
    for (size_t i = 0; i < o.words.size(); ++i)
        if (_stricmp(w.c_str(), o.words[i].c_str()) == 0) v = int(i);
    p->v = std::min(std::max(v, 0), int(o.words.size()) - 1);
    g_opts.push_back(std::move(p));
    return int(g_opts.size()) - 1;
}

int option(int id) {
    std::lock_guard<std::mutex> l(g_m);
    return id >= 0 && id < int(g_opts.size()) ? g_opts[size_t(id)]->v.load() : 0;
}

std::string option_word(int id) {
    std::lock_guard<std::mutex> l(g_m);
    return id >= 0 && id < int(g_opts.size()) ? g_opts[size_t(id)]->o.words[size_t(g_opts[size_t(id)]->v.load())] : std::string();
}

void on_change(void (*fn)(int, int)) { g_changed = fn; }

void set_status(const std::string& lines) {
    std::lock_guard<std::mutex> l(g_m);
    g_status = lines;
}

void notify(const char* fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    log("notice: %s", buf);
    if (!g_cfg.notices) return;
    std::lock_guard<std::mutex> l(g_m);
    g_notice = buf;
    g_notice_until = GetTickCount64() + ULONGLONG(g_cfg.seconds) * 1000;
}

void attach(ID3D12Device* device) {
    if (!g_on || !device || g_attached) return;
    std::call_once(g_once, [device] { hook_present(device); });
}

bool attached() { return g_attached; }

}  // namespace onr_asi::ui
