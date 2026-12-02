// SPDX-License-Identifier: GPL-3.0-or-later
// OptiScaler Plugin API v3 integration for OpenSR (adapted from OpenRR asi/src/rr_opti_plugin.cpp).
// Uses host Get/Set/SaveSettings ([Plugin.<name>] in OptiScaler.ini) with zero independent INI writers.
#include "osr_opti_plugin.hpp"

#include "opensr_api.h"
#include "osr_lang.hpp"
#include "path_u8.hpp"

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#ifndef OPENSR_BUILD_STAMP
#define OPENSR_BUILD_STAMP "dev"
#endif

namespace osr::plugin {
namespace {

const OptiPluginApi* g_api = nullptr;
OptiPlugin* g_plugin = nullptr;
std::atomic<bool> g_active{false};
std::atomic<bool> g_provider_registered{false};
std::atomic<bool> g_disabled_at_launch{false};
std::atomic<bool> g_missing_provider_api{false};
std::atomic<uint32_t> g_gen{0};

std::mutex g_settings_m;
Settings g_settings{};

std::string trim(std::string s) {
    const auto a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return {};
    const auto b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

std::string lower(std::string s) {
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string fmt(const char* pattern, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, pattern);
    std::vsnprintf(buf, sizeof(buf), pattern, ap);
    va_end(ap);
    return std::string(buf);
}

const char* tr_id(const char* text, const char* id_suffix) {
    thread_local char buf[512];
    std::snprintf(buf, sizeof(buf), "%s%s", text ? text : "", id_suffix ? id_suffix : "");
    return buf;
}

bool optiscaler_has_custom_ttf() {
    const std::string base = host_folder();
    if (base.empty()) return false;
    const std::string ini_path = base + "\\OptiScaler.ini";
    char hq_buf[32]{};
    osr::u8::profile("Menu", "UseHQFont", "auto", hq_buf, sizeof(hq_buf), ini_path);
    const std::string hq = lower(trim(hq_buf));
    if (hq == "false" || hq == "0" || hq == "off" || hq == "no") return false;
    char font_buf[1024]{};
    osr::u8::profile("Menu", "TTFFontPath", "auto", font_buf, sizeof(font_buf), ini_path);
    const std::string raw = trim(font_buf);
    if (raw.empty() || lower(raw) == "auto") return false;
    const DWORD attrs = osr::u8::attributes(raw);
    return attrs != INVALID_FILE_ATTRIBUTES && !(attrs & FILE_ATTRIBUTE_DIRECTORY);
}

bool table_needs_non_latin_font() {
    const auto& cps = osr::lang::table().code_points;
    return std::any_of(cps.begin(), cps.end(), [](unsigned cp) { return cp > 0x00FFu; });
}

std::string normalize_preset(const std::string& raw) {
    const std::string l = lower(trim(raw));
    if (l == "k") return "K";
    if (l == "l") return "L";
    if (l == "m") return "M";
    return "auto";
}

int parse_auto_exposure(const std::string& raw) {
    const std::string l = lower(trim(raw));
    if (l == "true" || l == "1" || l == "on" || l == "yes") return 1;
    if (l == "false" || l == "0" || l == "off" || l == "no") return 0;
    return -1;
}

const char* auto_exposure_str(int v) {
    return v == 1 ? "true" : v == 0 ? "false" : "auto";
}

void load_settings_from_host(const OptiPluginApi* api, OptiPlugin* plugin) {
    Settings s{};
    if (OPTI_API_HAS(api, GetBool)) {
        s.enabled = api->GetBool(plugin, "Enabled", true);
        s.fast = api->GetBool(plugin, "Fast", true);
        s.history_filter = api->GetBool(plugin, "HistoryFilter", false);
    }
    if (OPTI_API_HAS(api, GetString)) {
        char buf[1024]{};
        api->GetString(plugin, "Preset", buf, sizeof(buf), "auto");
        s.preset = normalize_preset(buf);

        buf[0] = 0;
        api->GetString(plugin, "AutoExposure", buf, sizeof(buf), "auto");
        s.auto_exposure = parse_auto_exposure(buf);

        buf[0] = 0;
        api->GetString(plugin, "DlssPath", buf, sizeof(buf), "");
        s.dlss_path = trim(buf);
        if (lower(s.dlss_path) == "auto") s.dlss_path.clear();

        buf[0] = 0;
        api->GetString(plugin, "Language", buf, sizeof(buf), "");
        s.language = trim(buf);
        if (lower(s.language) == "auto") s.language.clear();
    }
    std::lock_guard<std::mutex> lock(g_settings_m);
    g_settings = std::move(s);
}

void persist_settings_to_host(const Settings& s, bool trigger_reinit) {
    {
        std::lock_guard<std::mutex> lock(g_settings_m);
        g_settings = s;
    }
    if (g_api && g_plugin) {
        if (OPTI_API_HAS(g_api, SetBool)) {
            g_api->SetBool(g_plugin, "Enabled", s.enabled);
            g_api->SetBool(g_plugin, "Fast", s.fast);
            g_api->SetBool(g_plugin, "HistoryFilter", s.history_filter);
        }
        if (OPTI_API_HAS(g_api, SetString)) {
            g_api->SetString(g_plugin, "Preset", s.preset.c_str());
            g_api->SetString(g_plugin, "AutoExposure", auto_exposure_str(s.auto_exposure));
            if (!s.dlss_path.empty()) g_api->SetString(g_plugin, "DlssPath", s.dlss_path.c_str());
            else if (OPTI_API_HAS(g_api, ResetValue)) g_api->ResetValue(g_plugin, "DlssPath");
            if (!s.language.empty()) g_api->SetString(g_plugin, "Language", s.language.c_str());
            else if (OPTI_API_HAS(g_api, ResetValue)) g_api->ResetValue(g_plugin, "Language");
        }
        if (OPTI_API_HAS(g_api, SaveSettings)) {
            g_api->SaveSettings(g_plugin);
        }
    }
    if (trigger_reinit) {
        bump_settings_generation();
        if (g_api && g_plugin && OPTI_API_HAS(g_api, ReInitUpscalers)) {
            g_api->ReInitUpscalers(g_plugin);
        }
    }
}

struct TabState {
    bool opti_font_ready_at_launch = false;
    bool font_checked = false;
    bool reinit_requested_notice = false;
    ULONGLONG reinit_notice_until = 0;
    std::vector<std::pair<std::string, std::string>> cached_langs;
    ULONGLONG langs_checked_ms = 0;

    void refresh_langs() {
        const ULONGLONG now = GetTickCount64();
        if (!cached_langs.empty() && langs_checked_ms != 0 && (now - langs_checked_ms) < 1500) return;
        langs_checked_ms = now;
        cached_langs = osr::lang::list(lang_folder());
    }

    void sync_language(const std::string& lang_name) {
        if (!font_checked) {
            opti_font_ready_at_launch = optiscaler_has_custom_ttf();
            font_checked = true;
        }
        (void)osr::lang::sync(lang_folder(), lang_name);
        osr::lang::suspended() = table_needs_non_latin_font() && !opti_font_ready_at_launch;
    }

    void draw() {
        using osr::lang::tr;

        Settings s = current_settings();
        sync_language(s.language);
        const Status st = status_snapshot();

        // ---- Status card ----
        g_api->Section(tr("Status"));
        g_api->TextDisabled(fmt("OpenSR %s (%s)  |  D3D12", OSR_RUNTIME_VERSION, OPENSR_BUILD_STAMP).c_str());

        if (g_missing_provider_api.load(std::memory_order_acquire)) {
            g_api->TextColored(1.0f, 0.45f, 0.40f, 1.0f,
                               tr("OptiScaler Plugin API v3 (RegisterProvider) is unavailable. Update to OptiScaler v0.10 nightly."));
        } else if (g_disabled_at_launch.load(std::memory_order_acquire)) {
            g_api->TextColored(0.95f, 0.78f, 0.25f, 1.0f,
                               tr("OpenSR provider registration was disabled at startup (Enabled = false). Enable it below and restart."));
        } else if (!g_provider_registered.load(std::memory_order_acquire)) {
            g_api->TextColored(1.0f, 0.45f, 0.40f, 1.0f,
                               tr("OpenSR could not register as an OptiScaler DLSS provider. Check opensr-amd.log."));
        } else if (!st.active) {
            if (!st.error.empty()) {
                g_api->TextColored(1.0f, 0.45f, 0.40f, 1.0f, fmt(tr("Unavailable: %s"), st.error.c_str()).c_str());
            } else {
                g_api->TextDisabled(tr("Idle: select OpenSR as the DX12 upscaler in OptiScaler to activate."));
            }
            if (!st.weights_source.empty()) {
                g_api->TextDisabled(fmt(tr("Weights: %s"), st.weights_source.c_str()).c_str());
            }
        } else {
            const char* st_name = st.state == OSR_STATE_READY ? tr("Ready")
                                : st.state == OSR_STATE_FAILED ? tr("Failed")
                                                               : tr("Starting");
            if (st.state == OSR_STATE_READY) {
                g_api->TextColored(0.45f, 0.85f, 0.45f, 1.0f, fmt(tr("State: %s"), st_name).c_str());
            } else if (st.state == OSR_STATE_FAILED) {
                g_api->TextColored(1.0f, 0.45f, 0.40f, 1.0f, fmt(tr("State: %s (%s)"), st_name, st.message.c_str()).c_str());
            } else {
                g_api->TextColored(0.95f, 0.78f, 0.25f, 1.0f, fmt(tr("State: %s"), st_name).c_str());
            }

            const char* pname = st.preset == OSR_PRESET_M ? "M" : st.preset == OSR_PRESET_L ? "L" : "K";
            const char* prof = st.preset == OSR_PRESET_K ? "" : (st.fast ? " (fast)" : " (exact)");
            g_api->Text(fmt(tr("Preset: %s%s  |  %ux%u -> %ux%u (%s)"),
                            pname, prof, st.render_w, st.render_h, st.output_w, st.output_h,
                            st.hdr ? "HDR" : "LDR").c_str());
            if (st.gpu_ms_avg > 0.0f) {
                g_api->Text(fmt(tr("GPU time: %.2f ms (avg %.2f ms)  |  Frames: %u"),
                                double(st.gpu_ms_last), double(st.gpu_ms_avg), st.frames).c_str());
                g_api->TextDisabled(fmt(tr("Copies / input / network / output: %.2f / %.2f / %.2f / %.2f ms"),
                                        double(st.gpu_ms_parts[0]), double(st.gpu_ms_parts[1]),
                                        double(st.gpu_ms_parts[2]), double(st.gpu_ms_parts[3])).c_str());
            } else {
                g_api->TextDisabled(fmt(tr("Frames: %u (measuring GPU time...)"), st.frames).c_str());
            }
            if (!st.weights_source.empty()) {
                g_api->TextDisabled(fmt(tr("Weights: %s"), st.weights_source.c_str()).c_str());
            }
            if (!st.message.empty()) {
                g_api->TextDisabled(fmt(tr("Runtime: %s"), st.message.c_str()).c_str());
            }
        }

        // ---- Settings card ----
        g_api->Section(tr("Super Resolution Settings"));

        bool enabled = s.enabled;
        if (g_api->Checkbox(tr_id(tr("Enable OpenSR Provider"), "##osr_enabled"), &enabled)) {
            s.enabled = enabled;
            persist_settings_to_host(s, false);
        }
        g_api->ItemTooltip(tr("Registers OpenSR as a native OptiScaler DX12 DLSS upscaler provider (restart required when toggling)."));

        int32_t preset_idx = s.preset == "K" ? 1 : s.preset == "L" ? 2 : s.preset == "M" ? 3 : 0;
        const char* preset_items[] = {tr("Auto (game/OptiScaler hint)"), "K", "L", "M"};
        if (g_api->Combo(tr_id(tr("Preset"), "##osr_preset"), &preset_idx, preset_items, 4, nullptr)) {
            s.preset = preset_idx == 1 ? "K" : preset_idx == 2 ? "L" : preset_idx == 3 ? "M" : "auto";
            persist_settings_to_host(s, true);
        }
        g_api->ItemTooltip(tr("K is lightest; L and M are RRLite presets (sharper, more GPU time). Auto follows the game or OptiScaler preset hint."));

        bool fast = s.fast;
        if (g_api->Checkbox(tr_id(tr("Fast Profile (Presets L / M)"), "##osr_fast"), &fast)) {
            s.fast = fast;
            persist_settings_to_host(s, true);
        }
        g_api->ItemTooltip(tr("Uses the faster RRLite kernel profile. Disable for the exact profile."));

        bool rtx_filter = s.history_filter;
        if (g_api->Checkbox(tr_id(tr("RTX History Filter (Presets L / M)"), "##osr_filter"), &rtx_filter)) {
            s.history_filter = rtx_filter;
            persist_settings_to_host(s, true);
        }
        g_api->ItemTooltip(tr("Runs the measured RTX history filter (slower). Off uses the faster bilinear approximation."));

        int32_t ae_idx = s.auto_exposure == 1 ? 1 : s.auto_exposure == 0 ? 2 : 0;
        const char* ae_items[] = {tr("Auto (game / InitFlags)"), tr("Always On"), tr("Always Off")};
        if (g_api->Combo(tr_id(tr("Auto Exposure"), "##osr_ae"), &ae_idx, ae_items, 3, nullptr)) {
            s.auto_exposure = ae_idx == 1 ? 1 : ae_idx == 2 ? 0 : -1;
            persist_settings_to_host(s, true);
        }

        if (OPTI_API_HAS(g_api, ReInitUpscalers)) {
            g_api->Spacing();
            if (g_api->Button(tr_id(tr("Re-init Upscaler"), "##osr_reinit"))) {
                if (OPTI_API_HAS(g_api, SaveSettings)) g_api->SaveSettings(g_plugin);
                bump_settings_generation();
                if (g_api->ReInitUpscalers(g_plugin)) {
                    reinit_requested_notice = true;
                    reinit_notice_until = GetTickCount64() + 3000;
                }
            }
            if (reinit_requested_notice && GetTickCount64() < reinit_notice_until) {
                g_api->SameLine();
                g_api->TextColored(0.45f, 0.85f, 0.45f, 1.0f, tr("Re-init requested"));
            }
        }

        // ---- Language card ----
        refresh_langs();
        if (cached_langs.size() > 1) {
            g_api->Section(tr("Language"));
            std::vector<const char*> lang_items;
            lang_items.reserve(cached_langs.size());
            int32_t lang_sel = 0;
            const std::string cur_l = lower(s.language);
            for (const auto& [stem, shown] : cached_langs) {
                const bool non_ascii = std::any_of(shown.begin(), shown.end(), [](unsigned char ch) { return ch >= 0x80; });
                lang_items.push_back((!opti_font_ready_at_launch && non_ascii && !stem.empty()) ? stem.c_str() : shown.c_str());
                if (lower(stem) == cur_l) lang_sel = int32_t(lang_items.size()) - 1;
            }
            if (g_api->Combo(tr_id(tr("Language"), "##osr_lang"), &lang_sel, lang_items.data(), int32_t(lang_items.size()), nullptr)) {
                if (lang_sel >= 0 && size_t(lang_sel) < cached_langs.size()) {
                    s.language = cached_langs[size_t(lang_sel)].first;
                    persist_settings_to_host(s, false);
                }
            }
        }
    }
};

void draw_tab(void*) {
    try {
        if (!g_api) return;
        static TabState state;
        state.draw();
    } catch (...) {
    }
}

bool has_required_tab_api(const OptiPluginApi* api) {
    return api &&
           OPTI_API_HAS(api, RegisterTab) &&
           OPTI_API_HAS(api, Section) &&
           OPTI_API_HAS(api, SameLine) &&
           OPTI_API_HAS(api, Spacing) &&
           OPTI_API_HAS(api, ItemTooltip) &&
           OPTI_API_HAS(api, Text) &&
           OPTI_API_HAS(api, TextDisabled) &&
           OPTI_API_HAS(api, TextColored) &&
           OPTI_API_HAS(api, Button) &&
           OPTI_API_HAS(api, Checkbox) &&
           OPTI_API_HAS(api, Combo);
}

}  // namespace

Settings current_settings() {
    std::lock_guard<std::mutex> lock(g_settings_m);
    return g_settings;
}

uint32_t settings_generation() {
    return g_gen.load(std::memory_order_acquire);
}

void bump_settings_generation() {
    g_gen.fetch_add(1, std::memory_order_acq_rel);
}

void host_log(OptiLogLevel level, const char* msg) {
    if (g_api && g_plugin && OPTI_API_HAS(g_api, Log) && msg) {
        g_api->Log(g_plugin, level, msg);
    }
}

bool init(const OptiPluginApi* api, OptiPlugin* plugin, OptiGetProcFn provider_get_proc) {
    try {
        if (!plugin || !has_required_tab_api(api)) return false;
        if (g_active.exchange(true, std::memory_order_acq_rel)) return true;
        g_api = api;
        g_plugin = plugin;

        load_settings_from_host(api, plugin);
        const Settings s = current_settings();

        const bool tab_ok = api->RegisterTab(plugin, "OpenSR", "OpenSR DLSS Super Resolution for AMD GPUs", &draw_tab, nullptr);
        if (!tab_ok) {
            g_active.store(false, std::memory_order_release);
            log_line("[opensr] OptiPluginInit: RegisterTab failed");
            return false;
        }

        if (!s.enabled) {
            g_disabled_at_launch.store(true, std::memory_order_release);
            log_line("[opensr] OptiPluginInit: Enabled=false; skipping OptiProvider_Dlss registration");
            host_log(OptiLog_Info, "OpenSR tab registered; DLSS provider disabled in [Plugin.*] (Enabled=false)");
            return true;
        }

        if (!OPTI_API_HAS(api, RegisterProvider) || !provider_get_proc) {
            g_missing_provider_api.store(true, std::memory_order_release);
            log_line("[opensr] OptiPluginInit: OptiScaler Plugin API v%u lacks RegisterProvider (v3 required)", unsigned(api->version));
            host_log(OptiLog_Warn, "OptiScaler Plugin API v3 (RegisterProvider) is required for OpenSR");
            return true;
        }

        const bool reg_ok = api->RegisterProvider(plugin, "OpenSR", OptiProvider_Dlss, provider_get_proc, nullptr);
        g_provider_registered.store(reg_ok, std::memory_order_release);
        log_line("[opensr] OptiPluginInit: API v%u, tab=ok, RegisterProvider(\"OpenSR\", OptiProvider_Dlss)=%s, preset=%s, fast=%s, filter=%s",
                 unsigned(api->version), reg_ok ? "true" : "false", s.preset.c_str(),
                 s.fast ? "true" : "false", s.history_filter ? "rtx" : "fast");
        host_log(reg_ok ? OptiLog_Info : OptiLog_Error,
                 reg_ok ? "Registered OpenSR tab and DLSS provider" : "Failed to register OpenSR DLSS provider");
        return reg_ok;
    } catch (...) {
        return false;
    }
}

}  // namespace osr::plugin
