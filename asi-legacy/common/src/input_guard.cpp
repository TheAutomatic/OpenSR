// SPDX-License-Identifier: MIT
// From OpenRR-ASI (asi/src/rr_pe_control.cpp, TheAutomatic, MIT), adapted to the onr_asi shell. Adapted from mochi /
// DLSSNR-AMD (MIT, Copyright (c) 2026 mochizuki0323).
//
// While the sidebar is open the game does not see the mouse and the keyboard: user32's cursor and key queries answer
// as if nothing moved (the cursor frozen where it was, keys up), raw input is emptied and the game window's mouse and
// key messages are eaten (OptiScaler's menu key passes). The sidebar itself reads the real state from win32u, past
// every user32 hook (ours, OptiScaler's, the game's), on a thread of its own.
#include "ui_internal.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <thread>

namespace onr_asi::ui::input {
namespace {

using ClipCursorFn = BOOL(WINAPI*)(const RECT*);
using SetCursorPosFn = BOOL(WINAPI*)(int, int);
using GetCursorPosFn = BOOL(WINAPI*)(POINT*);
using GetCursorInfoFn = BOOL(WINAPI*)(CURSORINFO*);
using KeyStateFn = SHORT(WINAPI*)(int);
using GetKeyboardStateFn = BOOL(WINAPI*)(BYTE*);
using GetRawInputDataFn = UINT(WINAPI*)(HRAWINPUT, UINT, void*, UINT*, UINT);
using GetRawInputBufferFn = UINT(WINAPI*)(RAWINPUT*, UINT*, UINT);

ClipCursorFn g_real_clip = nullptr;
SetCursorPosFn g_real_setpos = nullptr;
GetCursorPosFn g_real_getpos = nullptr, g_real_physpos = nullptr;
GetCursorInfoFn g_real_cursorinfo = nullptr;
KeyStateFn g_real_async = nullptr, g_real_keystate = nullptr;
GetKeyboardStateFn g_real_keyboard = nullptr;
GetRawInputDataFn g_real_rawdata = nullptr;
GetRawInputBufferFn g_real_rawbuffer = nullptr;

using NtUserGetAsyncKeyStateFn = SHORT(WINAPI*)(int);
using NtUserGetCursorPosFn = BOOL(WINAPI*)(POINT*, DWORD);
NtUserGetAsyncKeyStateFn g_nt_async = nullptr;
NtUserGetCursorPosFn g_nt_getpos = nullptr;

void init_win32u() {
    static std::once_flag once;
    std::call_once(once, [] {
        HMODULE w32u = GetModuleHandleW(L"win32u.dll");
        if (!w32u) w32u = LoadLibraryW(L"win32u.dll");
        if (w32u) {
            g_nt_async = reinterpret_cast<NtUserGetAsyncKeyStateFn>(reinterpret_cast<void*>(GetProcAddress(w32u, "NtUserGetAsyncKeyState")));
            g_nt_getpos = reinterpret_cast<NtUserGetCursorPosFn>(reinterpret_cast<void*>(GetProcAddress(w32u, "NtUserGetCursorPos")));
        }
    });
}

SHORT raw_async_key_state(int vk) {
    init_win32u();
    if (g_nt_async) {
        int query_vk = vk;
        if ((vk == VK_LBUTTON || vk == VK_RBUTTON) && GetSystemMetrics(SM_SWAPBUTTON)) query_vk = vk == VK_LBUTTON ? VK_RBUTTON : VK_LBUTTON;
        return g_nt_async(query_vk);
    }
    return g_real_async ? g_real_async(vk) : GetAsyncKeyState(vk);
}

BOOL raw_get_cursor_pos(POINT* p) {
    init_win32u();
    if (g_nt_getpos) return g_nt_getpos(p, 1);
    return g_real_getpos ? g_real_getpos(p) : GetCursorPos(p);
}

std::mutex g_clip_mutex;
bool g_game_clipped = false;
RECT g_game_clip{};
POINT g_frozen{};
std::atomic<bool> g_open{false}, g_held{false};
std::atomic<int> g_pass_vk{VK_INSERT};
std::atomic<DWORD> g_watch_thread{0};

std::mutex g_state_m;
State g_state;

bool held() { return g_held.load() && GetCurrentThreadId() != g_watch_thread.load(); }
bool passed(int vk) { return vk > 0 && vk < 256 && vk == g_pass_vk.load(std::memory_order_relaxed); }

BOOL WINAPI clip_cursor(const RECT* r) {
    {
        std::lock_guard<std::mutex> lock(g_clip_mutex);
        g_game_clipped = r != nullptr;
        if (r) g_game_clip = *r;
    }
    return held() ? TRUE : g_real_clip(r);
}
BOOL WINAPI set_cursor_pos(int x, int y) { return held() ? TRUE : g_real_setpos(x, y); }
BOOL WINAPI get_cursor_pos(POINT* p) {
    if (!held() || !p) return g_real_getpos(p);
    *p = g_frozen;
    return TRUE;
}
BOOL WINAPI get_physical_cursor_pos(POINT* p) {
    if (!held() || !p) return g_real_physpos(p);
    *p = g_frozen;
    return TRUE;
}
BOOL WINAPI get_cursor_info(CURSORINFO* ci) {
    const BOOL ok = g_real_cursorinfo(ci);
    if (ok && ci && held()) ci->ptScreenPos = g_frozen;
    return ok;
}
SHORT WINAPI get_async_key_state(int vk) { return held() && !passed(vk) ? 0 : g_real_async(vk); }
SHORT WINAPI get_key_state(int vk) { return held() && !passed(vk) ? 0 : g_real_keystate(vk); }
BOOL WINAPI get_keyboard_state(BYTE* keys) {
    const BOOL ok = g_real_keyboard(keys);
    if (ok && keys && held()) {
        const int p = g_pass_vk.load(std::memory_order_relaxed);
        const BYTE k = p > 0 && p < 256 ? keys[p] : 0;
        std::memset(keys, 0, 256);
        if (p > 0 && p < 256) keys[p] = k;
    }
    return ok;
}
UINT WINAPI get_raw_input_data(HRAWINPUT h, UINT command, void* data, UINT* size, UINT header) {
    const UINT r = g_real_rawdata(h, command, data, size, header);
    if (held() && data && command == RID_INPUT && r != UINT(-1) && r >= sizeof(RAWINPUTHEADER)) {
        auto* in = static_cast<RAWINPUT*>(data);
        if (in->header.dwType == RIM_TYPEMOUSE) {
            in->data.mouse.lLastX = in->data.mouse.lLastY = 0;
            in->data.mouse.usButtonFlags = 0;
            in->data.mouse.usButtonData = 0;
        } else if (in->header.dwType == RIM_TYPEKEYBOARD && !passed(in->data.keyboard.VKey)) {
            in->data.keyboard.VKey = 0xFF;
            in->data.keyboard.MakeCode = 0;
            in->data.keyboard.Message = 0;
        }
    }
    return r;
}
UINT WINAPI get_raw_input_buffer(RAWINPUT* data, UINT* size, UINT header) {
    const UINT r = g_real_rawbuffer(data, size, header);
    return data && held() && r != UINT(-1) ? 0u : r;
}

bool hook_input() {
    static bool tried = false, ok = false;
    if (tried) return ok;
    tried = true;
    HMODULE user32 = GetModuleHandleW(L"user32.dll");
    struct Hook {
        const char* name;
        void* detour;
        void** real;
    } hooks[] = {
        {"ClipCursor", reinterpret_cast<void*>(&clip_cursor), reinterpret_cast<void**>(&g_real_clip)},
        {"SetCursorPos", reinterpret_cast<void*>(&set_cursor_pos), reinterpret_cast<void**>(&g_real_setpos)},
        {"GetCursorPos", reinterpret_cast<void*>(&get_cursor_pos), reinterpret_cast<void**>(&g_real_getpos)},
        {"GetPhysicalCursorPos", reinterpret_cast<void*>(&get_physical_cursor_pos), reinterpret_cast<void**>(&g_real_physpos)},
        {"GetCursorInfo", reinterpret_cast<void*>(&get_cursor_info), reinterpret_cast<void**>(&g_real_cursorinfo)},
        {"GetAsyncKeyState", reinterpret_cast<void*>(&get_async_key_state), reinterpret_cast<void**>(&g_real_async)},
        {"GetKeyState", reinterpret_cast<void*>(&get_key_state), reinterpret_cast<void**>(&g_real_keystate)},
        {"GetKeyboardState", reinterpret_cast<void*>(&get_keyboard_state), reinterpret_cast<void**>(&g_real_keyboard)},
        {"GetRawInputData", reinterpret_cast<void*>(&get_raw_input_data), reinterpret_cast<void**>(&g_real_rawdata)},
        {"GetRawInputBuffer", reinterpret_cast<void*>(&get_raw_input_buffer), reinterpret_cast<void**>(&g_real_rawbuffer)},
    };
    ok = user32 != nullptr;
    std::vector<void*> done;
    for (const Hook& h : hooks) {
        void* at = ok ? reinterpret_cast<void*>(GetProcAddress(user32, h.name)) : nullptr;
        if (!at || std::find(done.begin(), done.end(), at) != done.end()) continue;
        if (hook_address(at, h.detour, h.real, h.name)) done.push_back(at);
        else log("sidebar: %s not hooked, the game may still see it under the sidebar", h.name);
    }
    ok = ok && g_real_clip && g_real_setpos && g_real_getpos;
    if (!g_real_physpos) g_real_physpos = g_real_getpos;
    return ok;
}

void held_changed(bool open) {
    if (!hook_input()) {
        g_held = open;
        return;
    }
    if (open) {
        raw_get_cursor_pos(&g_frozen);
        g_held = true;
        g_real_clip(nullptr);
    } else {
        g_held = false;
        std::lock_guard<std::mutex> lock(g_clip_mutex);
        g_real_clip(g_game_clipped ? &g_game_clip : nullptr);
        g_real_setpos(g_frozen.x, g_frozen.y);
    }
}

HWND g_window = nullptr;
WNDPROC g_previous = nullptr;

LRESULT CALLBACK window_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    if (g_held) {
        if (msg == WM_MOUSEWHEEL) {
            std::lock_guard<std::mutex> l(g_state_m);
            g_state.wheel += GET_WHEEL_DELTA_WPARAM(wp);
        }
        if (msg == WM_CHAR && wp >= 32) {
            std::lock_guard<std::mutex> l(g_state_m);
            g_state.chars[g_state.chars_written % 64] = uint32_t(wp);
            ++g_state.chars_written;
        }
        const bool pass = (msg == WM_KEYDOWN || msg == WM_KEYUP || msg == WM_SYSKEYDOWN || msg == WM_SYSKEYUP) && passed(int(wp));
        if (!pass) {
            if (msg == WM_INPUT) return DefWindowProcW(hwnd, msg, wp, lp);
            if ((msg >= WM_KEYFIRST && msg <= WM_KEYLAST) || (msg >= WM_MOUSEFIRST && msg <= WM_MOUSELAST)) return 0;
        }
    }
    return CallWindowProcW(g_previous, hwnd, msg, wp, lp);
}

HWND game_window() {
    struct Find {
        HWND best = nullptr;
        long area = 0;
    } f;
    EnumWindows(
        [](HWND h, LPARAM p) -> BOOL {
            auto& f = *reinterpret_cast<Find*>(p);
            DWORD pid = 0;
            GetWindowThreadProcessId(h, &pid);
            RECT r{};
            if (pid == GetCurrentProcessId() && IsWindowVisible(h) && GetClientRect(h, &r)) {
                const long area = long(r.right - r.left) * long(r.bottom - r.top);
                if (area > f.area) f.area = area, f.best = h;
            }
            return TRUE;
        },
        reinterpret_cast<LPARAM>(&f));
    return f.best;
}

void watch() {
    g_watch_thread = GetCurrentThreadId();
    for (;;) {
        const bool open = g_open.load();
        if (open != g_held.load()) held_changed(open);
        if (open && g_real_clip) {
            RECT clip{}, screen{GetSystemMetrics(SM_XVIRTUALSCREEN), GetSystemMetrics(SM_YVIRTUALSCREEN), 0, 0};
            screen.right = screen.left + GetSystemMetrics(SM_CXVIRTUALSCREEN);
            screen.bottom = screen.top + GetSystemMetrics(SM_CYVIRTUALSCREEN);
            if (GetClipCursor(&clip) && !EqualRect(&clip, &screen)) g_real_clip(nullptr);
        }
        if (open) {
            if (!g_window || !IsWindow(g_window)) {
                g_window = game_window();
                if (g_window) {   // g_previous set first: a message may arrive as soon as the new procedure is in
                    g_previous = reinterpret_cast<WNDPROC>(GetWindowLongPtrW(g_window, GWLP_WNDPROC));
                    SetWindowLongPtrW(g_window, GWLP_WNDPROC, reinterpret_cast<LONG_PTR>(&window_proc));
                    log("sidebar: input comes from the game's window");
                }
            }
            State s;
            if (g_window) {
                CURSORINFO ci{};
                ci.cbSize = sizeof ci;
                s.cursor_shown = GetCursorInfo(&ci) && (ci.flags & CURSOR_SHOWING) && ci.hCursor;
                const bool focused = GetForegroundWindow() == g_window;
                for (int vk = 1; vk < 256; ++vk)
                    if (focused && (raw_async_key_state(vk) & 0x8000)) s.keys[vk / 32] |= 1u << (vk % 32);
                POINT p{};
                RECT r{};
                if (raw_get_cursor_pos(&p) && ScreenToClient(g_window, &p)) s.mouse_x = p.x, s.mouse_y = p.y;
                if (GetClientRect(g_window, &r)) s.client_w = uint32_t(r.right), s.client_h = uint32_t(r.bottom);
                s.buttons = (s.keys[0] & (1u << VK_LBUTTON) ? 1u : 0u) | (s.keys[0] & (1u << VK_RBUTTON) ? 2u : 0u) |
                            (s.keys[0] & (1u << VK_MBUTTON) ? 4u : 0u);
                s.have_window = true;
            }
            std::lock_guard<std::mutex> l(g_state_m);   // wheel and chars are window_proc's: kept as they are now
            s.wheel = g_state.wheel, s.chars_written = g_state.chars_written;
            std::memcpy(s.chars, g_state.chars, sizeof s.chars);
            g_state = s;
        }
        Sleep(open ? 4 : 50);
    }
}

}  // namespace

void hold(bool open, int pass_key) {
    g_pass_vk = pass_key & 0xFF;
    g_open = open;
    static std::once_flag started;
    if (open) std::call_once(started, [] { std::thread(watch).detach(); });
}

State state() {
    std::lock_guard<std::mutex> l(g_state_m);
    return g_state;
}

bool raw_down(int vk) { return vk > 0 && vk < 256 && (raw_async_key_state(vk) & 0x8000) != 0; }

}  // namespace onr_asi::ui::input
