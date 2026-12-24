// SPDX-License-Identifier: MIT
// From OpenRR-ASI (asi/src/rr_pe_menu.cpp, TheAutomatic, MIT), adapted to the onr_asi shell: D3D12 only, our options
// and status, several of our plugins side by side. Adapted from mochi / DLSSNR-AMD (MIT, Copyright (c) 2026
// mochizuki0323).
//
// The sidebar: an ImGui window drawn by this plugin beside OptiScaler's menu, opened and closed with OptiScaler's menu
// key ([Menu] ShortcutKey of OptiScaler.ini, Insert by default) and [Overlay] PanelKey. ImGui draws into an RGBA8
// image of the back buffer's size; a full-screen triangle then puts it over the back buffer on the swapchain's queue,
// right before the real Present, encoded for the swapchain: SDR, HDR10 (PQ, BT.2020) or scRGB, text at 203 nits.
// Nothing is drawn or kept on the GPU while it is hidden (the objects go after [Overlay] IdleMs).
//
// Where it goes: OptiScaler's menu is a panel of 680 x its scale in the middle of the screen. Our plugins stack in one
// column beside it, OpenSR above OpenFG, on its right; when OpenRR's plugin (openrr-amd.asi, which takes the right) is
// in the process, on its left. The windows do not move, so they never overlap and a click lands in one of them only.
#include "ui_internal.h"

#include "lang.hpp"
#include "onr_asi/ngx_hooks.h"

#include "imgui.h"
#include "imgui_impl_dx12.h"

#include <d3d12.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>

namespace onr_asi::ui {
namespace {

using lang::tr;

template <class T> void release(T*& p) {
    if (p) p->Release();
    p = nullptr;
}

void check(HRESULT hr, const char* what) {
    if (FAILED(hr)) {
        char t[160];
        std::snprintf(t, sizeof t, "%s failed (0x%08lx)", what, static_cast<unsigned long>(hr));
        throw std::runtime_error(t);
    }
}

// ---- where the bars of our plugins in this process are (one shared page per process) ----
struct Bars {
    struct Bar {
        uint32_t open;
        float height, notice_height;
        uint32_t notice_on;
    } bar[4];
};

Bars* bars() {
    static Bars* b = [] {
        wchar_t n[64];
        swprintf(n, 64, L"Local\\onr_asi_bars_%lu", GetCurrentProcessId());
        HANDLE h = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, sizeof(Bars), n);
        void* v = h ? MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(Bars)) : nullptr;
        static Bars local{};
        return v ? static_cast<Bars*>(v) : &local;
    }();
    return b;
}

// fixed order in the column: OpenSR, OpenFG, anything else
int slot() {
    static const int s = _stricmp(mod().name, "OpenSR") == 0 ? 0 : _stricmp(mod().name, "OpenFG") == 0 ? 1 : 2;
    return s;
}

bool openrr_here() {
    static ULONGLONG at = 0;
    static bool here = false;
    const ULONGLONG now = GetTickCount64();
    if (!at || now - at > 1000) at = now, here = GetModuleHandleW(L"openrr-amd.asi") != nullptr;
    return here;
}

// ---- the key that opens it ----
bool key_held(int code) {
    const auto down = [](int vk) { return input::raw_down(vk); };
    return down(code & 0xFF) && (!(code & kCtrl) || down(VK_CONTROL)) && (!(code & kShift) || down(VK_SHIFT)) && (!(code & kAlt) || down(VK_MENU));
}

bool ours_in_front() {
    DWORD pid = 0;
    HWND w = GetForegroundWindow();
    return w && GetWindowThreadProcessId(w, &pid) && pid == GetCurrentProcessId();
}

ImGuiKey key_of(unsigned vk) {
    if (vk >= 'A' && vk <= 'Z') return ImGuiKey(ImGuiKey_A + int(vk - 'A'));
    if (vk >= '0' && vk <= '9') return ImGuiKey(ImGuiKey_0 + int(vk - '0'));
    if (vk >= VK_F1 && vk <= VK_F12) return ImGuiKey(ImGuiKey_F1 + int(vk - VK_F1));
    switch (vk) {
        case VK_BACK: return ImGuiKey_Backspace; case VK_TAB: return ImGuiKey_Tab; case VK_RETURN: return ImGuiKey_Enter;
        case VK_ESCAPE: return ImGuiKey_Escape; case VK_SPACE: return ImGuiKey_Space; case VK_PRIOR: return ImGuiKey_PageUp;
        case VK_NEXT: return ImGuiKey_PageDown; case VK_END: return ImGuiKey_End; case VK_HOME: return ImGuiKey_Home;
        case VK_LEFT: return ImGuiKey_LeftArrow; case VK_UP: return ImGuiKey_UpArrow; case VK_RIGHT: return ImGuiKey_RightArrow;
        case VK_DOWN: return ImGuiKey_DownArrow; case VK_INSERT: return ImGuiKey_Insert; case VK_DELETE: return ImGuiKey_Delete;
        case VK_LSHIFT: return ImGuiKey_LeftShift; case VK_RSHIFT: return ImGuiKey_RightShift;
        case VK_LCONTROL: return ImGuiKey_LeftCtrl; case VK_RCONTROL: return ImGuiKey_RightCtrl;
        case VK_LMENU: return ImGuiKey_LeftAlt; case VK_RMENU: return ImGuiKey_RightAlt;
        default: return ImGuiKey_None;
    }
}

// The Windows display language as one of our file names ("pt-BR", "zh-CN"), when lang\ has it.
std::string windows_language(const std::string& folder) {
    wchar_t n[256] = {};   // the display languages, first one first (the locale name would be the region's format)
    ULONG count = 0, size = 256;
    if (!GetUserPreferredUILanguages(MUI_LANGUAGE_NAME, &count, n, &size) || !count) return {};
    const std::string full = lang::utf8(n), base = full.substr(0, full.find('-'));
    for (const auto& [stem, shown] : lang::list(folder))
        if (!stem.empty() && (_stricmp(stem.c_str(), full.c_str()) == 0 || _strnicmp(stem.c_str(), (base + "-").c_str(), base.size() + 1) == 0 ||
                              _stricmp(stem.c_str(), base.c_str()) == 0))
            return stem;
    return {};
}

std::string windows_fonts() {
    wchar_t w[MAX_PATH] = {};
    GetWindowsDirectoryW(w, MAX_PATH);
    return lang::utf8(w) + "\\Fonts\\";
}

// ---- the ImGui side ----
struct Menu {
    ImGuiContext* context = nullptr;
    std::chrono::steady_clock::time_point previous = std::chrono::steady_clock::now();
    bool open = false, focus = false;
    int menu_vk = 0, panel_vk = 0;
    bool menu_was = false, panel_was = false, esc_was = false;
    uint32_t keys_before[8] = {};
    int32_t wheel_seen = 0;
    uint32_t chars_seen = 0;
    std::vector<int> release_next;   // injected keys: up on the next frame
    float font_px = 0.f, style_scale = 1.f;
    int theme_now = -1;
    std::string lang_built = "\x01";
    std::vector<ImWchar> ranges;

    Menu() {
        context = ImGui::CreateContext();
        ImGui::SetCurrentContext(context);
        auto& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
        io.ConfigDebugHighlightIdConflicts = false;
        apply_style(1.f);
    }
    ~Menu() {
        if (context) ImGui::DestroyContext(context);
    }

    static constexpr int kThemes = 6;
    static ImVec4 theme_accent(int theme) {
        static const ImVec4 accents[kThemes] = {{0.00f, 0.40f, 0.77f, 1.f}, {0.08f, 0.62f, 0.58f, 1.f}, {0.52f, 0.36f, 0.86f, 1.f},
                                                {0.86f, 0.56f, 0.10f, 1.f}, {0.80f, 0.20f, 0.26f, 1.f}, {0.50f, 0.54f, 0.60f, 1.f}};
        return accents[std::clamp(theme, 0, kThemes - 1)];
    }

    static void apply_style(float scale, int theme = 0) {
        const ImVec4 accent = theme_accent(theme);
        const auto mix = [](const ImVec4& a, const ImVec4& b, float t, float alpha = 1.f) {
            return ImVec4(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t, alpha);
        };
        const ImVec4 bg_dark(0.09f, 0.09f, 0.10f, 1.f), bg_mid(0.11f, 0.11f, 0.12f, 1.f), bg_light(0.14f, 0.14f, 0.15f, 1.f);
        const ImVec4 black(0.f, 0.f, 0.f, 1.f), text(0.90f, 0.93f, 0.95f, 1.f), dim(0.54f, 0.58f, 0.62f, 1.f);
        const ImVec4 border(0.24f, 0.24f, 0.26f, 1.f);
        const auto tint = [&](const ImVec4& base, float strength = 1.f, float alpha = 1.f) { return mix(base, black, 0.12f * strength, alpha); };
        const auto soft = [&](float a = 1.f) { return mix(bg_dark, accent, 0.32f, a); };
        const auto med = [&](float a = 1.f) { return mix(bg_dark, accent, 0.55f, a); };
        const auto strong = [&](float a = 1.f) { return ImVec4(accent.x, accent.y, accent.z, a); };
        const ImVec4 readable = mix(accent, ImVec4(1.f, 1.f, 1.f, 1.f), 0.25f);
        ImGuiStyle st;
        ImGui::StyleColorsDark(&st);
        st.WindowRounding = 2, st.ChildRounding = 2, st.FrameRounding = 2, st.PopupRounding = 2;
        st.ScrollbarRounding = 2, st.GrabRounding = 2, st.TabRounding = 2;
        st.WindowBorderSize = 1, st.ChildBorderSize = 1, st.PopupBorderSize = 1, st.FrameBorderSize = 0;
        st.ScrollbarSize = 10, st.GrabMinSize = 10, st.SeparatorTextBorderSize = 1;
        st.WindowPadding = {8, 8}, st.FramePadding = {6, 3}, st.ItemSpacing = {8, 5}, st.ItemInnerSpacing = {6, 4};
        st.WindowTitleAlign = {0.0f, 0.5f};
        ImVec4* c = st.Colors;
        c[ImGuiCol_Text] = text;
        c[ImGuiCol_TextDisabled] = dim;
        c[ImGuiCol_WindowBg] = tint(bg_dark, 1.f, 0.93f);
        c[ImGuiCol_ChildBg] = tint(bg_mid, 1.1f, 0.35f);
        c[ImGuiCol_PopupBg] = tint(bg_dark, 1.f, 0.98f);
        c[ImGuiCol_Border] = border;
        c[ImGuiCol_BorderShadow] = {0, 0, 0, 0};
        c[ImGuiCol_FrameBg] = tint(bg_light, 0.5f, 0.6f);
        c[ImGuiCol_FrameBgHovered] = mix(bg_light, accent, 0.18f);
        c[ImGuiCol_FrameBgActive] = mix(bg_light, accent, 0.28f);
        c[ImGuiCol_TitleBg] = soft(0.85f);
        c[ImGuiCol_TitleBgActive] = mix(soft(), accent, 0.16f);
        c[ImGuiCol_TitleBgCollapsed] = soft(0.75f);
        c[ImGuiCol_ScrollbarBg] = tint(bg_dark, 0.6f, 0.4f);
        c[ImGuiCol_ScrollbarGrab] = soft();
        c[ImGuiCol_ScrollbarGrabHovered] = med();
        c[ImGuiCol_ScrollbarGrabActive] = strong();
        c[ImGuiCol_CheckMark] = readable;
        c[ImGuiCol_SliderGrab] = med();
        c[ImGuiCol_SliderGrabActive] = readable;
        c[ImGuiCol_Button] = soft();
        c[ImGuiCol_ButtonHovered] = med();
        c[ImGuiCol_ButtonActive] = strong();
        c[ImGuiCol_Header] = soft(0.9f);
        c[ImGuiCol_HeaderHovered] = med(0.95f);
        c[ImGuiCol_HeaderActive] = strong();
        c[ImGuiCol_Separator] = border;
        c[ImGuiCol_SeparatorHovered] = med(0.85f);
        c[ImGuiCol_SeparatorActive] = strong();
        c[ImGuiCol_ResizeGrip] = soft(0.3f);
        c[ImGuiCol_ResizeGripHovered] = strong(0.7f);
        c[ImGuiCol_ResizeGripActive] = strong(0.95f);
        c[ImGuiCol_Tab] = tint(bg_dark, 0.6f);
        c[ImGuiCol_TabHovered] = med(0.85f);
        c[ImGuiCol_TabSelected] = med();
        c[ImGuiCol_TableHeaderBg] = tint(bg_mid, 0.8f, 0.6f);
        c[ImGuiCol_TableBorderStrong] = border;
        c[ImGuiCol_TableBorderLight] = soft();
        c[ImGuiCol_TableRowBg] = {0, 0, 0, 0};
        c[ImGuiCol_TableRowBgAlt] = {1, 1, 1, 0.03f};
        c[ImGuiCol_TextSelectedBg] = med(0.38f);
        c[ImGuiCol_NavCursor] = readable;
        c[ImGuiCol_PlotHistogram] = mix(accent, ImVec4(1, 1, 1, 1), 0.35f, 0.85f);
        st.ScaleAllSizes(scale);
        ImGui::GetStyle() = st;
    }

    std::string language() const {
        const Config& c = config();
        return _stricmp(c.language.c_str(), "auto") == 0 ? windows_language(c.lang_dir) : c.language;
    }

    // The fonts for a back buffer of this height: Segoe UI (Arial, Tahoma, ImGui's own when Windows has none of them),
    // with the letters of the language chosen; letters it lacks come from the language's @font or the Windows CJK
    // fonts. True when they were made again (the backend's font texture goes with them).
    bool fonts_for(uint32_t height) {
        const Config& c = config();
        const bool lang_changed = lang::sync(c.lang_dir, language());
        const std::string lang_now = lang::table().name + "#" + std::to_string(lang::table().entries);
        if (c.theme != theme_now && font_px > 0.f) theme_now = c.theme, apply_style(style_scale, theme_now);
        const float menu_px = std::clamp(std::round(float(height) / 1080.f * 17.f * c.scale), 12.f, 72.f);
        const float px = std::clamp(std::round(menu_px * c.text_scale), 9.f, 144.f);
        if (px == font_px && lang_now == lang_built && !lang_changed) return false;
        font_px = px;
        lang_built = lang_now;
        auto& io = ImGui::GetIO();
        const auto& cps = lang::table().code_points;
        const auto build = [&](const std::vector<unsigned>& missing, const std::string& extra) {
            io.Fonts->Clear();
            ImFontGlyphRangesBuilder rb;
            rb.AddRanges(io.Fonts->GetGlyphRangesDefault());
            for (unsigned cp : cps) rb.AddChar(ImWchar(cp));
            ImVector<ImWchar> built;
            rb.BuildRanges(&built);
            ranges.assign(built.begin(), built.end());
            ImFont* main = nullptr;
            const std::string fonts = windows_fonts();
            for (const char* f : {"segoeui.ttf", "arial.ttf", "tahoma.ttf"}) {
                if (GetFileAttributesW(lang::wide(fonts + f).c_str()) == INVALID_FILE_ATTRIBUTES) continue;
                ImFontConfig cfg;
                cfg.OversampleH = 2, cfg.OversampleV = 1;
                if ((main = io.Fonts->AddFontFromFileTTF((fonts + f).c_str(), px, &cfg, ranges.data()))) break;
            }
            if (!main) {
                ImFontConfig cfg;
                cfg.SizePixels = px;
                main = io.Fonts->AddFontDefault(&cfg);
            }
            if (!missing.empty() && !extra.empty()) {
                static std::vector<ImWchar> more;   // kept: the atlas reads it when it builds
                more.clear();
                for (unsigned cp : missing) more.push_back(ImWchar(cp)), more.push_back(ImWchar(cp));
                more.push_back(0);
                ImFontConfig mc;
                mc.MergeMode = true, mc.OversampleH = 2, mc.OversampleV = 1;
                io.Fonts->AddFontFromFileTTF(extra.c_str(), px, &mc, more.data());
            }
            io.Fonts->Build();
            std::vector<unsigned> lacking;
            for (unsigned cp : cps)
                if (!main->FindGlyphNoFallback(ImWchar(cp))) lacking.push_back(cp);
            return lacking;
        };
        lang::suspended() = false;
        std::vector<unsigned> lacking = build({}, {});
        if (!lacking.empty()) {
            std::vector<std::string> tries;
            const std::string& named = lang::table().font;
            if (!named.empty()) tries.push_back(named.size() > 1 && (named[1] == ':' || named[0] == '\\') ? named : c.lang_dir + "\\" + named);
            for (const char* f : {"msyh.ttc", "simhei.ttf", "YuGothR.ttc", "malgun.ttf"}) tries.push_back(windows_fonts() + f);
            bool found = false;
            for (const std::string& f : tries) {
                if (GetFileAttributesW(lang::wide(f).c_str()) == INVALID_FILE_ATTRIBUTES) continue;
                if (build(lacking, f).empty()) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                lang::suspended() = true;   // English rather than boxes
                build({}, {});
                log("sidebar: no font has the letters of %s, English stays", lang::table().name.c_str());
            }
        }
        theme_now = c.theme;
        style_scale = menu_px / 17.f;
        apply_style(style_scale, theme_now);
        return true;
    }

    // Keys that open / close it (real state, a window of the game in front) and keys sent by tests.
    void toggles() {
        const Config& c = config();
        menu_vk = c.menu_key < 0 ? optiscaler_menu_key() : c.menu_key;
        panel_vk = c.panel_key;
        const bool front = ours_in_front();
        const bool m = menu_vk && front && key_held(menu_vk), p = panel_vk && front && key_held(panel_vk);
        const bool was_open = open;
        if (m && !menu_was) open = !open;
        if (p && !panel_was) open = !open;
        menu_was = m, panel_was = p;
        const bool esc = front && input::raw_down(VK_ESCAPE);
        if (open && was_open && esc && !esc_was) open = false;
        esc_was = esc;
        int code = 0;
        auto& io = ImGui::GetIO();
        for (int k : release_next) io.AddKeyEvent(key_of(unsigned(k)), false);
        release_next.clear();
        while (take_injected(code)) {
            if ((menu_vk && (code & 0xFF) == (menu_vk & 0xFF)) || (panel_vk && code == panel_vk)) {
                open = !open;
            } else if (open && (code & 0xFF) == VK_ESCAPE) {
                open = false;
            } else if (open) {
                if (const ImGuiKey k = key_of(unsigned(code & 0xFF)); k != ImGuiKey_None) io.AddKeyEvent(k, true), release_next.push_back(code & 0xFF);
            }
        }
        if (open && !was_open) focus = true;
        input::hold(open, c.pass_menu_key ? menu_vk : 0);
    }

    void mouse_and_keys(uint32_t width, uint32_t height) {
        auto& io = ImGui::GetIO();
        const input::State s = input::state();
        const auto down = [&](unsigned vk) { return (s.keys[vk / 32] >> (vk % 32)) & 1u; };
        const auto was = [&](unsigned vk) { return (keys_before[vk / 32] >> (vk % 32)) & 1u; };
        io.MouseDrawCursor = open && s.have_window && !s.cursor_shown;
        if (open && s.have_window) {
            const float sx = s.client_w ? float(width) / float(s.client_w) : 1.f, sy = s.client_h ? float(height) / float(s.client_h) : 1.f;
            io.AddMousePosEvent(float(s.mouse_x) * sx, float(s.mouse_y) * sy);
            for (int b = 0; b < 3; ++b) io.AddMouseButtonEvent(b, (s.buttons >> b) & 1u);
            if (s.wheel != wheel_seen) io.AddMouseWheelEvent(0.f, float(s.wheel - wheel_seen) / 120.f);
            for (unsigned vk = 8; vk < 256; ++vk)
                if (down(vk) != was(vk) && vk != unsigned(menu_vk & 0xFF) && vk != unsigned(panel_vk & 0xFF))
                    if (const ImGuiKey k = key_of(vk); k != ImGuiKey_None) io.AddKeyEvent(k, down(vk) != 0);
            io.AddKeyEvent(ImGuiMod_Ctrl, down(VK_CONTROL) != 0);
            io.AddKeyEvent(ImGuiMod_Shift, down(VK_SHIFT) != 0);
            io.AddKeyEvent(ImGuiMod_Alt, down(VK_MENU) != 0);
            const uint32_t n = std::min(s.chars_written - chars_seen, 64u);
            for (uint32_t ch = s.chars_written - n; ch != s.chars_written; ++ch) io.AddInputCharacter(s.chars[ch % 64]);
        }
        wheel_seen = s.wheel, chars_seen = s.chars_written;
        std::memcpy(keys_before, s.keys, sizeof keys_before);
    }

    // ---- what it shows ----
    static void tone_text(const std::string& v) {
        const char t = v.empty() ? 0 : v[0];
        const bool toned = t == '!' || t == '+' || t == '~';
        const std::string body = toned ? v.substr(1) : v;
        const ImVec4 colour = t == '!' ? ImVec4(1.f, 0.62f, 0.25f, 1.f) : t == '+' ? ImVec4(0.45f, 0.85f, 0.45f, 1.f)
                              : t == '~' ? ImGui::GetStyle().Colors[ImGuiCol_CheckMark] : ImGui::GetStyle().Colors[ImGuiCol_Text];
        ImGui::PushStyleColor(ImGuiCol_Text, colour);
        ImGui::TextWrapped("%s", tr(body.c_str()));
        ImGui::PopStyleColor();
    }

    void status(const std::string& text) {
        if (!ImGui::BeginTable("##status", 2, ImGuiTableFlags_SizingFixedFit)) return;
        ImGui::TableSetupColumn("##k", ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn("##v", ImGuiTableColumnFlags_WidthStretch);
        for (size_t a = 0; a < text.size();) {
            size_t b = text.find('\n', a);
            if (b == std::string::npos) b = text.size();
            const std::string line = text.substr(a, b - a);
            a = b + 1;
            const size_t tab = line.find('\t');
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            if (tab == std::string::npos) {
                ImGui::TableSetColumnIndex(1);
                tone_text(line);
                continue;
            }
            ImGui::TextDisabled("%s", tr(line.substr(0, tab).c_str()));
            ImGui::TableSetColumnIndex(1);
            tone_text(line.substr(tab + 1));
        }
        ImGui::EndTable();
    }

    void option(const OptView& v) {
        const Option& o = v.o;
        const std::string id = "##" + o.section + "." + o.key;
        const bool boolean = o.words.size() == 2 && ((o.words[0] == "true" && o.words[1] == "false") || (o.words[0] == "false" && o.words[1] == "true"));
        if (!v.usable) ImGui::BeginDisabled();
        if (boolean) {
            bool on = o.words[size_t(v.value)] == "true";
            if (ImGui::Checkbox((std::string(tr(o.label.c_str())) + id).c_str(), &on)) choose(v.id, o.words[0] == "true" ? (on ? 0 : 1) : (on ? 1 : 0));
        } else {
            std::vector<const char*> items;
            for (size_t i = 0; i < o.words.size(); ++i) items.push_back(tr((o.shown.empty() ? o.words[i] : o.shown[i]).c_str()));
            int x = v.value;
            ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x * 0.55f);
            if (ImGui::Combo((std::string(tr(o.label.c_str())) + id).c_str(), &x, items.data(), int(items.size())) && x != v.value) choose(v.id, x);
        }
        if (!o.tip.empty() && ImGui::BeginItemTooltip()) {
            ImGui::PushTextWrapPos(ImGui::GetFontSize() * 28.f);
            ImGui::TextUnformatted(tr(o.tip.c_str()));
            ImGui::PopTextWrapPos();
            ImGui::EndTooltip();
        }
        if (!o.note.empty()) {
            ImGui::Indent();
            ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyle().Colors[ImGuiCol_TextDisabled]);
            ImGui::TextWrapped("%s", tr(o.note.c_str()));
            ImGui::PopStyleColor();
            ImGui::Unindent();
        }
        if (!v.usable) ImGui::EndDisabled();
    }

    void sidebar_settings() {
        const Config& c = config();
        const auto langs = lang::list(c.lang_dir);
        std::vector<const char*> items{tr("Windows language")};
        int sel = 0;
        for (const auto& [stem, shown] : langs) {
            items.push_back(shown.c_str());
            if (_stricmp(c.language.c_str(), "auto") != 0 && _stricmp(stem.c_str(), c.language.c_str()) == 0) sel = int(items.size()) - 1;
        }
        ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x * 0.55f);
        if (ImGui::Combo((std::string(tr("Language")) + "##lang").c_str(), &sel, items.data(), int(items.size())))
            set_config_value("Language", sel == 0 ? "auto" : langs[size_t(sel - 1)].first);
        const char* themes[] = {tr("Blue"), tr("Teal"), tr("Violet"), tr("Amber"), tr("Crimson"), tr("Graphite")};
        int th = c.theme;
        ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x * 0.55f);
        if (ImGui::Combo((std::string(tr("Theme")) + "##theme").c_str(), &th, themes, kThemes)) set_config_value("Theme", std::to_string(th));
        float s = c.scale;
        ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x * 0.55f);
        if (ImGui::SliderFloat((std::string(tr("Size")) + "##scale").c_str(), &s, 0.75f, 2.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp)) {
            char b[16];
            std::snprintf(b, sizeof b, "%.2f", double(s));
            set_config_value("Scale", b);
        }
        ImGui::TextDisabled(tr("Opens with OptiScaler's menu (%s); %s alone."), key_name(menu_vk).c_str(), key_name(panel_vk).c_str());
    }

    void draw(const Snapshot& s) {
        ImGui::TextDisabled("%s %s  |  D3D12", host().product.empty() ? "OptiScaler" : host().product.c_str(), host().version.c_str());
        ImGui::Separator();
        bool on = enabled();
        char label[128];
        std::snprintf(label, sizeof label, tr("Enable %s"), mod().name);
        if (ImGui::Checkbox((std::string(label) + "##on").c_str(), &on)) turn(on);
        const char* aside = !on && mod().host_does ? mod().host_does : mod().what;
        if (aside) {
            ImGui::SameLine();
            ImGui::TextDisabled("(%s)", tr(aside));
        }
        ImGui::Spacing();
        if (ImGui::CollapsingHeader((std::string(tr("Status")) + "##status_h").c_str(), ImGuiTreeNodeFlags_DefaultOpen)) status(s.status);
        if (!s.opts.empty()) {
            ImGui::Spacing();
            if (ImGui::CollapsingHeader((std::string(tr("Settings")) + "##settings_h").c_str(), ImGuiTreeNodeFlags_DefaultOpen))
                for (const OptView& v : s.opts) option(v);
        }
        ImGui::Spacing();
        if (ImGui::CollapsingHeader((std::string(tr("Sidebar")) + "##sidebar_h").c_str())) sidebar_settings();
        ImGui::Spacing();
        ImGui::Separator();
        if (ImGui::Button((std::string(tr("Close")) + "##close").c_str())) open = false;
    }

    // One ImGui frame: the sidebar when open, the notice when one is showing.
    void build(const Snapshot& s, uint32_t width, uint32_t height) {
        auto& io = ImGui::GetIO();
        const auto now = std::chrono::steady_clock::now();
        io.DeltaTime = std::clamp(std::chrono::duration<float>(now - previous).count(), .001f, .1f);
        previous = now;
        io.DisplaySize = {float(width), float(height)};
        ImGui::NewFrame();
        const float u = style_scale;
        const ImVec2 ds = io.DisplaySize;
        Bars* b = bars();
        const int me = slot();
        if (open) {
            const float opti_w = std::min(680.f * optiscaler_menu_scale(ds.y), ds.x - 20.f);
            const float our_w = std::min(440.f * u, ds.x - 16.f * u);
            float x = (ds.x + opti_w) * 0.5f + 8.f * u;   // right of OptiScaler's menu
            if (openrr_here() || x + our_w > ds.x) x = std::max(8.f * u, (ds.x - opti_w) * 0.5f - 8.f * u - our_w);
            float y = 24.f * u;
            for (int i = 0; i < me && i < 4; ++i)
                if (b->bar[i].open) y += b->bar[i].height + 8.f * u;
            ImGui::SetNextWindowPos({x, y}, ImGuiCond_Always);
            ImGui::SetNextWindowSizeConstraints({our_w, 0.f}, {our_w, std::max(100.f, ds.y - y - 8.f * u)});
            if (focus) ImGui::SetNextWindowFocus(), focus = false;
            bool keep = true;
            char title[96];
            std::snprintf(title, sizeof title, "%s %s###%s", mod().name, mod().version, mod().name);
            if (ImGui::Begin(title, &keep, ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse |
                                               ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_AlwaysAutoResize))
                draw(s);
            if (me < 4) b->bar[me].height = ImGui::GetWindowSize().y;
            ImGui::End();
            if (!keep) open = false;
        } else if (s.notice_on) {
            const Config& c = config();
            const float m = 12.f * u;
            float y = 0.f;
            for (int i = 0; i < me && i < 4; ++i)
                if (b->bar[i].notice_on) y += b->bar[i].notice_height + 6.f * u;
            const bool right = c.corner & 1, bottom = c.corner & 2;
            ImGui::SetNextWindowPos({right ? ds.x - m : m, bottom ? ds.y - m - y : m + y}, ImGuiCond_Always, {right ? 1.f : 0.f, bottom ? 1.f : 0.f});
            ImGui::SetNextWindowBgAlpha(0.88f);
            char id[48];
            std::snprintf(id, sizeof id, "##notice_%s", mod().name);
            if (ImGui::Begin(id, nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoSavedSettings |
                                              ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav)) {
                ImGui::PushTextWrapPos(std::min(520.f * u, ds.x * 0.45f));
                ImGui::TextColored(ImGui::GetStyle().Colors[ImGuiCol_CheckMark], "%s", mod().name);
                ImGui::TextWrapped("%s", s.notice.c_str());
                if (menu_vk) ImGui::TextDisabled(tr("%s: %s sidebar"), key_name(menu_vk).c_str(), mod().name);
                ImGui::PopTextWrapPos();
            }
            if (me < 4) b->bar[me].notice_height = ImGui::GetWindowSize().y;
            ImGui::End();
        }
        ImGui::Render();
    }
};

// ---- the composite over the back buffer ----
const char kComposeHlsl[] = R"(
Texture2D<float4> menu : register(t0);
cbuffer Push : register(b0) { uint mode; float scale; };
float4 vs(uint id : SV_VertexID) : SV_Position {
    float2 p = float2((id << 1) & 2, id & 2);
    return float4(p * 2.0 - 1.0, 0.0, 1.0);
}
float3 srgb_to_linear(float3 c) {
    return c > 0.04045 ? pow((c + 0.055) / 1.055, 2.4) : c / 12.92;
}
float3 pq(float3 n) {
    const float m1 = 0.1593017578125, m2 = 78.84375, c1 = 0.8359375, c2 = 18.8515625, c3 = 18.6875;
    float3 p = pow(max(n, 0.0), m1);
    return pow((c1 + c2 * p) / (1.0 + c3 * p), m2);
}
float4 ps(float4 pos : SV_Position) : SV_Target {
    float4 m = menu.Load(int3(int2(pos.xy), 0));
    if (m.a <= 0.0) discard;
    float3 c = saturate(m.rgb / m.a);
    if (mode == 1u) {
        c = srgb_to_linear(c);
    } else if (mode == 2u) {
        c = srgb_to_linear(c) * scale;
    } else if (mode == 3u) {
        float3 l = srgb_to_linear(c);
        float3 w = float3(dot(float3(0.627404, 0.329283, 0.043313), l),
                          dot(float3(0.069097, 0.919540, 0.011362), l),
                          dot(float3(0.016391, 0.088013, 0.895595), l));
        c = pq(w * scale);
    }
    return float4(c * m.a, m.a);
}
)";

struct Encoding {
    uint32_t mode;
    float scale;
    const char* name;
};

std::mutex g_spaces_mutex;
std::map<IDXGISwapChain*, int> g_spaces;
int g_last_space = -1;

Encoding encoding_of(IDXGISwapChain* sc, DXGI_FORMAT format) {
    constexpr float kWhiteNits = 203.f;
    bool known = false;
    DXGI_COLOR_SPACE_TYPE space = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
    {
        std::lock_guard<std::mutex> lock(g_spaces_mutex);
        const auto it = g_spaces.find(sc);
        if (it != g_spaces.end()) space = DXGI_COLOR_SPACE_TYPE(it->second), known = true;
        // another swapchain's space only for an HDR-capable format (an 8-bit one after HDR was turned off is SDR)
        else if (g_last_space >= 0 && (format == DXGI_FORMAT_R10G10B10A2_UNORM || format == DXGI_FORMAT_R16G16B16A16_FLOAT))
            space = DXGI_COLOR_SPACE_TYPE(g_last_space), known = true;
    }
    if (!known) {
        if (format == DXGI_FORMAT_R16G16B16A16_FLOAT) {
            space = DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709;
        } else if (format == DXGI_FORMAT_R10G10B10A2_UNORM) {
            IDXGIOutput* out = nullptr;
            IDXGIOutput6* out6 = nullptr;
            DXGI_OUTPUT_DESC1 d{};
            if (SUCCEEDED(sc->GetContainingOutput(&out)) && out && SUCCEEDED(out->QueryInterface(IID_PPV_ARGS(&out6))) && out6 &&
                SUCCEEDED(out6->GetDesc1(&d)) && d.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020)
                space = DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
            release(out6);
            release(out);
        }
    }
    if (space == DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709) return {2, kWhiteNits / 80.f, "scRGB, white at 203 nits"};
    if (space == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020) return {3, kWhiteNits / 10000.f, "HDR10 (PQ), white at 203 nits"};
    switch (format) {
        case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
            return {1, 1.f, "sRGB format"};
        default: return {0, 1.f, "SDR"};
    }
}

// d3dcompiler_47 and d3d12's serialiser, found when first needed (the plugin loads before the game made a device)
ID3DBlob* compile(const char* entry, const char* target) {
    using Fn = HRESULT(WINAPI*)(LPCVOID, SIZE_T, LPCSTR, const D3D_SHADER_MACRO*, ID3DInclude*, LPCSTR, LPCSTR, UINT, UINT, ID3DBlob**, ID3DBlob**);
    static const Fn fn = [] {
        HMODULE m = LoadLibraryW(L"d3dcompiler_47.dll");
        return m ? reinterpret_cast<Fn>(reinterpret_cast<void*>(GetProcAddress(m, "D3DCompile"))) : nullptr;
    }();
    if (!fn) throw std::runtime_error("no d3dcompiler_47.dll");
    ID3DBlob *code = nullptr, *errors = nullptr;
    const HRESULT hr = fn(kComposeHlsl, sizeof kComposeHlsl - 1, "onr_sidebar_compose", nullptr, nullptr, entry, target, D3DCOMPILE_OPTIMIZATION_LEVEL3, 0,
                          &code, &errors);
    std::string why = errors ? std::string(static_cast<const char*>(errors->GetBufferPointer()), errors->GetBufferSize()) : "";
    release(errors);
    if (FAILED(hr) || !code) throw std::runtime_error("the composite shader " + std::string(entry) + " did not compile: " + why);
    return code;
}

HRESULT serialize_root(const D3D12_ROOT_SIGNATURE_DESC* desc, ID3DBlob** blob) {
    HMODULE m = GetModuleHandleW(L"d3d12.dll");
    const auto fn = m ? reinterpret_cast<PFN_D3D12_SERIALIZE_ROOT_SIGNATURE>(reinterpret_cast<void*>(GetProcAddress(m, "D3D12SerializeRootSignature")))
                      : nullptr;
    return fn ? fn(desc, D3D_ROOT_SIGNATURE_VERSION_1, blob, nullptr) : E_NOTIMPL;
}

struct D3D12Overlay {
    static constexpr uint32_t kFrames = 6, kSrvs = 64;
    ID3D12Device* device{};
    ID3D12CommandQueue* queue{};
    ID3D12CommandAllocator* allocators[kFrames]{};
    uint64_t done_at[kFrames]{};
    ID3D12GraphicsCommandList* list{};
    ID3D12Fence* fence{};
    uint64_t fence_value{};
    HANDLE event{};
    uint32_t frame{};
    ID3D12DescriptorHeap* rtvs{};
    ID3D12DescriptorHeap* srvs{};
    uint32_t rtv_step{}, srv_step{};
    bool srv_used[kSrvs]{};
    ID3D12Resource* menu{};
    uint32_t width{}, height{};
    ID3D12RootSignature* root{};
    std::map<DXGI_FORMAT, ID3D12PipelineState*> pipelines;
    ID3DBlob* vs_code{};
    ID3DBlob* ps_code{};
    bool backend = false;

    D3D12Overlay(ID3D12Device* d, ID3D12CommandQueue* q) : device(d), queue(q) {
        device->AddRef();
        queue->AddRef();
        try {
            create();
        } catch (...) {
            free_objects();
            throw;
        }
    }

    void create() {
        for (auto& a : allocators) check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&a)), "a command allocator");
        check(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocators[0], nullptr, IID_PPV_ARGS(&list)), "the command list");
        list->Close();
        check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "the fence");
        event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        D3D12_DESCRIPTOR_HEAP_DESC hd{};
        hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV, hd.NumDescriptors = 2;
        check(device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&rtvs)), "the render-target heap");
        hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, hd.NumDescriptors = kSrvs, hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        check(device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&srvs)), "the shader-resource heap");
        rtv_step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        srv_step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        srv_used[0] = true;
        D3D12_DESCRIPTOR_RANGE range{};
        range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV, range.NumDescriptors = 1;
        D3D12_ROOT_PARAMETER params[2]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[0].DescriptorTable.NumDescriptorRanges = 1, params[0].DescriptorTable.pDescriptorRanges = &range;
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[1].Constants.Num32BitValues = 2;
        params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        D3D12_ROOT_SIGNATURE_DESC rd{};
        rd.NumParameters = 2, rd.pParameters = params;
        ID3DBlob* blob = nullptr;
        check(serialize_root(&rd, &blob), "the root signature's serialisation");
        const HRESULT rr = device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root));
        blob->Release();
        check(rr, "the root signature");
        vs_code = compile("vs", "vs_5_0");
        ps_code = compile("ps", "ps_5_0");
        ImGui_ImplDX12_InitInfo init;
        init.Device = device;
        init.CommandQueue = queue;
        init.NumFramesInFlight = int(kFrames);
        init.RTVFormat = DXGI_FORMAT_R8G8B8A8_UNORM;
        init.DSVFormat = DXGI_FORMAT_UNKNOWN;
        init.UserData = this;
        init.SrvDescriptorHeap = srvs;
        init.SrvDescriptorAllocFn = [](ImGui_ImplDX12_InitInfo* info, D3D12_CPU_DESCRIPTOR_HANDLE* cpu, D3D12_GPU_DESCRIPTOR_HANDLE* gpu) {
            auto* o = static_cast<D3D12Overlay*>(info->UserData);
            uint32_t i = 1;
            while (i < kSrvs - 1 && o->srv_used[i]) ++i;
            o->srv_used[i] = true;
            *cpu = o->srv_cpu(i), *gpu = o->srv_gpu(i);
        };
        init.SrvDescriptorFreeFn = [](ImGui_ImplDX12_InitInfo* info, D3D12_CPU_DESCRIPTOR_HANDLE cpu, D3D12_GPU_DESCRIPTOR_HANDLE) {
            auto* o = static_cast<D3D12Overlay*>(info->UserData);
            const uint32_t i = uint32_t((cpu.ptr - o->srvs->GetCPUDescriptorHandleForHeapStart().ptr) / o->srv_step);
            if (i < kSrvs) o->srv_used[i] = false;
        };
        backend = ImGui_ImplDX12_Init(&init);
        if (!backend) throw std::runtime_error("ImGui's D3D12 backend did not start");
    }

    ~D3D12Overlay() {
        if (!wait_all()) {
            log("sidebar: its last list did not finish in 2 s; its objects are kept, not freed");
            if (backend) {   // ImGui's backend let go without freeing its objects either, so a later Init starts clean
                ImGuiIO& io = ImGui::GetIO();
                io.BackendRendererUserData = nullptr, io.BackendRendererName = nullptr;
                io.BackendFlags &= ~ImGuiBackendFlags_RendererHasVtxOffset;
            }
            return;
        }
        if (backend) ImGui_ImplDX12_Shutdown();
        free_objects();
    }

    void free_objects() {
        for (auto& p : pipelines) p.second->Release();
        release(vs_code), release(ps_code), release(root), release(menu), release(srvs), release(rtvs);
        if (event) CloseHandle(event);
        release(fence), release(list);
        for (auto& a : allocators) release(a);
        release(queue), release(device);
    }

    D3D12_CPU_DESCRIPTOR_HANDLE srv_cpu(uint32_t i) const {
        D3D12_CPU_DESCRIPTOR_HANDLE h = srvs->GetCPUDescriptorHandleForHeapStart();
        h.ptr += SIZE_T(i) * srv_step;
        return h;
    }
    D3D12_GPU_DESCRIPTOR_HANDLE srv_gpu(uint32_t i) const {
        D3D12_GPU_DESCRIPTOR_HANDLE h = srvs->GetGPUDescriptorHandleForHeapStart();
        h.ptr += UINT64(i) * srv_step;
        return h;
    }
    D3D12_CPU_DESCRIPTOR_HANDLE rtv(uint32_t i) const {
        D3D12_CPU_DESCRIPTOR_HANDLE h = rtvs->GetCPUDescriptorHandleForHeapStart();
        h.ptr += SIZE_T(i) * rtv_step;
        return h;
    }

    bool wait(uint64_t value) {
        if (!value || fence->GetCompletedValue() >= value) return true;
        if (SUCCEEDED(fence->SetEventOnCompletion(value, event))) WaitForSingleObject(event, 2000);
        return fence->GetCompletedValue() >= value;
    }
    bool wait_all() { return !fence || wait(fence_value); }

    bool ensure_menu(uint32_t w, uint32_t h) {
        if (menu && w == width && h == height) return true;
        if (!wait_all()) return false;
        release(menu);
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D, rd.Width = w, rd.Height = h, rd.DepthOrArraySize = 1;
        rd.MipLevels = 1, rd.Format = DXGI_FORMAT_R8G8B8A8_UNORM, rd.SampleDesc.Count = 1;
        rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        D3D12_CLEAR_VALUE clear{};
        clear.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        check(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, &clear, IID_PPV_ARGS(&menu)),
              "the sidebar image");
        device->CreateRenderTargetView(menu, nullptr, rtv(0));
        device->CreateShaderResourceView(menu, nullptr, srv_cpu(0));
        width = w, height = h;
        return true;
    }

    ID3D12PipelineState* pipeline(DXGI_FORMAT format) {
        const auto it = pipelines.find(format);
        if (it != pipelines.end()) return it->second;
        D3D12_GRAPHICS_PIPELINE_STATE_DESC pd{};
        pd.pRootSignature = root;
        pd.VS = {vs_code->GetBufferPointer(), vs_code->GetBufferSize()};
        pd.PS = {ps_code->GetBufferPointer(), ps_code->GetBufferSize()};
        auto& rt = pd.BlendState.RenderTarget[0];
        rt.BlendEnable = TRUE;
        rt.SrcBlend = D3D12_BLEND_ONE, rt.DestBlend = D3D12_BLEND_INV_SRC_ALPHA, rt.BlendOp = D3D12_BLEND_OP_ADD;
        rt.SrcBlendAlpha = D3D12_BLEND_ZERO, rt.DestBlendAlpha = D3D12_BLEND_ONE, rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
        rt.LogicOp = D3D12_LOGIC_OP_NOOP;
        rt.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
        pd.SampleMask = UINT_MAX;
        pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        pd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        pd.RasterizerState.DepthClipEnable = TRUE;
        pd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        pd.NumRenderTargets = 1;
        pd.RTVFormats[0] = format;
        pd.SampleDesc.Count = 1;
        ID3D12PipelineState* p = nullptr;
        check(device->CreateGraphicsPipelineState(&pd, IID_PPV_ARGS(&p)), "the composite pipeline");
        return pipelines[format] = p;
    }

    static void transition(ID3D12GraphicsCommandList* l, ID3D12Resource* r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) {
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, from, to};
        l->ResourceBarrier(1, &b);
    }

    void present(IDXGISwapChain* sc, Menu& ui, const Snapshot& s) {
        DXGI_SWAP_CHAIN_DESC desc{};
        check(sc->GetDesc(&desc), "GetDesc");
        const uint32_t w = desc.BufferDesc.Width, h = desc.BufferDesc.Height;
        if (!w || !h) return;
        IDXGISwapChain3* sc3 = nullptr;
        check(sc->QueryInterface(IID_PPV_ARGS(&sc3)), "IDXGISwapChain3");
        const UINT index = sc3->GetCurrentBackBufferIndex();
        sc3->Release();
        ID3D12Resource* back = nullptr;
        check(sc->GetBuffer(index, IID_PPV_ARGS(&back)), "GetBuffer");
        struct Hold {
            ID3D12Resource*& r;
            ~Hold() { release(r); }
        } hold{back};
        if (!ensure_menu(w, h)) return;
        const Encoding enc = encoding_of(sc, desc.BufferDesc.Format);
        ID3D12PipelineState* compose = pipeline(desc.BufferDesc.Format);
        if (!wait(done_at[frame])) return;
        if (ui.fonts_for(h)) {
            if (!wait_all()) return;
            ImGui_ImplDX12_InvalidateDeviceObjects();
        }
        ImGui_ImplDX12_NewFrame();
        ui.build(s, w, h);
        check(allocators[frame]->Reset(), "the command allocator's reset");
        check(list->Reset(allocators[frame], nullptr), "the command list's reset");
        transition(list, menu, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
        const float clear[4] = {0, 0, 0, 0};
        const D3D12_CPU_DESCRIPTOR_HANDLE menu_rtv = rtv(0), back_rtv = rtv(1);
        list->ClearRenderTargetView(menu_rtv, clear, 0, nullptr);
        list->OMSetRenderTargets(1, &menu_rtv, FALSE, nullptr);
        list->SetDescriptorHeaps(1, &srvs);
        ImGui_ImplDX12_RenderDrawData(ImGui::GetDrawData(), list);
        transition(list, menu, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        device->CreateRenderTargetView(back, nullptr, back_rtv);
        transition(list, back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET);
        list->OMSetRenderTargets(1, &back_rtv, FALSE, nullptr);
        D3D12_VIEWPORT vp{0, 0, float(w), float(h), 0, 1};
        D3D12_RECT scissor{0, 0, LONG(w), LONG(h)};
        list->RSSetViewports(1, &vp);
        list->RSSetScissorRects(1, &scissor);
        list->SetPipelineState(compose);
        list->SetGraphicsRootSignature(root);
        list->SetDescriptorHeaps(1, &srvs);
        list->SetGraphicsRootDescriptorTable(0, srv_gpu(0));
        uint32_t scale_bits;
        std::memcpy(&scale_bits, &enc.scale, 4);
        list->SetGraphicsRoot32BitConstant(1, enc.mode, 0);
        list->SetGraphicsRoot32BitConstant(1, scale_bits, 1);
        list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list->DrawInstanced(3, 1, 0, 0);
        transition(list, back, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT);
        check(list->Close(), "the command list's close");
        ID3D12CommandList* lists[] = {list};
        queue->ExecuteCommandLists(1, lists);
        done_at[frame] = fence_value + 1;
        check(queue->Signal(fence, ++fence_value), "the fence signal");
        frame = (frame + 1) % kFrames;
    }
};

std::mutex g_mutex;
// never freed at process exit (the device may be gone by then): the overlay goes when hidden, the menu stays
Menu* g_menu = nullptr;
D3D12Overlay* g_overlay = nullptr;

void drop_overlay() {
    delete g_overlay;
    g_overlay = nullptr;
}
ULONGLONG g_hidden_since = 0;
IDXGISwapChain* g_failed_for = nullptr;
IDXGISwapChain* g_said_for = nullptr;
std::atomic<bool> g_visible{false};

// the swapchain drawn on: the largest one presented in the last second (a game with a second, small one)
IDXGISwapChain* g_primary = nullptr;
uint64_t g_primary_area = 0;
ULONGLONG g_primary_seen = 0;

bool primary(IDXGISwapChain* sc) {
    DXGI_SWAP_CHAIN_DESC d{};
    if (FAILED(sc->GetDesc(&d))) return false;
    const uint64_t area = uint64_t(d.BufferDesc.Width) * d.BufferDesc.Height;
    const ULONGLONG now = GetTickCount64();
    if (sc == g_primary) {
        g_primary_area = area, g_primary_seen = now;
        return true;
    }
    if (!g_primary || now - g_primary_seen > 1000 || area > g_primary_area) {
        g_primary = sc, g_primary_area = area, g_primary_seen = now;
        return true;
    }
    return false;
}

}  // namespace

void sidebar_colour_space(IDXGISwapChain* sc, int space) {
    std::lock_guard<std::mutex> lock(g_spaces_mutex);
    g_spaces[sc] = space;
    g_last_space = space;
}

bool sidebar_visible() { return g_visible; }

void sidebar_present(IDXGISwapChain* sc, ID3D12CommandQueue* q) {
    std::unique_lock<std::mutex> lock(g_mutex, std::try_to_lock);
    if (!lock.owns_lock() || !primary(sc)) return;
    if (!g_menu) g_menu = new Menu();
    Menu& m = *g_menu;
    ImGui::SetCurrentContext(m.context);
    m.toggles();
    const bool notice = notice_on();
    Bars* b = bars();
    const int me = slot();
    if (me < 4) b->bar[me].open = m.open, b->bar[me].notice_on = !m.open && notice;
    g_visible = m.open || notice;
    if (!g_visible) {
        const ULONGLONG now = GetTickCount64();
        if (!g_hidden_since) g_hidden_since = now;
        if (g_overlay && now - g_hidden_since >= ULONGLONG(config().idle_ms)) {
            drop_overlay();
            log("sidebar: hidden, its GPU objects are freed");
        }
        return;
    }
    g_hidden_since = 0;
    try {
        if (g_overlay && g_overlay->queue != q) drop_overlay();
        static ID3D12CommandQueue* failed_on = nullptr;   // no new try every frame on a queue it already failed on
        if (!g_overlay && q == failed_on) return;
        if (!g_overlay) {
            ID3D12Device* d = nullptr;
            if (FAILED(q->GetDevice(IID_PPV_ARGS(&d))) || !d) throw std::runtime_error("the swapchain's queue gives no device");
            struct Rel {
                ID3D12Device* d;
                ~Rel() { d->Release(); }
            } rel{d};
            try {
                g_overlay = new D3D12Overlay(d, q);
            } catch (...) {
                failed_on = q;
                throw;
            }
        }
        DXGI_SWAP_CHAIN_DESC desc{};
        check(sc->GetDesc(&desc), "GetDesc");
        static const char* said_as = nullptr;
        if (const char* as = encoding_of(sc, desc.BufferDesc.Format).name; g_said_for != sc || as != said_as) {
            g_said_for = sc, said_as = as;
            log("sidebar: drawn over a %ux%u swapchain, DXGI format %d: %s", desc.BufferDesc.Width, desc.BufferDesc.Height, int(desc.BufferDesc.Format),
                encoding_of(sc, desc.BufferDesc.Format).name);
        }
        m.mouse_and_keys(desc.BufferDesc.Width, desc.BufferDesc.Height);
        g_overlay->present(sc, m, snapshot());
    } catch (const std::exception& e) {
        if (g_failed_for != sc) {
            g_failed_for = sc;
            log("sidebar: not drawn on this swapchain: %s", e.what());
        }
    }
}

}  // namespace onr_asi::ui
