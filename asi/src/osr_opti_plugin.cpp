// SPDX-License-Identifier: GPL-3.0-or-later
// OptiScaler Plugin API v3 integration for OpenSR (adapted from OpenRR asi/src/rr_opti_plugin.cpp).
// Plugin settings are stored via host Get/Set/SaveSettings ([Plugin.<name>] in OptiScaler.ini);
// direct in-place editing of OptiScaler.ini is strictly limited to the user-triggered one-click
// [Menu] UseHQFont / TTFFontPath CJK font helper.
#include "osr_opti_plugin.hpp"

#include "opensr_api.h"
#include "osr_lang.hpp"
#include "path_u8.hpp"

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <mutex>
#include <string>
#include <utility>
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

bool is_existing_file(const std::string& path) {
    if (path.empty()) return false;
    const DWORD attrs = osr::u8::attributes(path);
    return attrs != INVALID_FILE_ATTRIBUTES && !(attrs & FILE_ATTRIBUTE_DIRECTORY);
}

bool is_abs_path(const std::string& p) {
    return (p.size() >= 2 && p[1] == ':') || (!p.empty() && (p[0] == '\\' || p[0] == '/'));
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

std::string optiscaler_ini_path() {
    const std::string base = host_folder();
    return base.empty() ? std::string() : (base + "\\OptiScaler.ini");
}

std::string windows_fonts_dir() {
    wchar_t wdir[MAX_PATH]{};
    const UINT n = GetWindowsDirectoryW(wdir, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        std::string dir = osr::u8::narrow(std::wstring(wdir, n));
        if (!dir.empty() && dir.back() == '\\') dir.pop_back();
        return dir + "\\Fonts";
    }
    return "C:\\Windows\\Fonts";
}

bool optiscaler_has_custom_ttf() {
    const std::string ini_path = optiscaler_ini_path();
    if (ini_path.empty()) return false;
    char hq_buf[32]{};
    osr::u8::profile("Menu", "UseHQFont", "auto", hq_buf, sizeof(hq_buf), ini_path);
    const std::string hq = lower(trim(hq_buf));
    if (hq == "false" || hq == "0" || hq == "off" || hq == "no") return false;

    char font_buf[1024]{};
    osr::u8::profile("Menu", "TTFFontPath", "auto", font_buf, sizeof(font_buf), ini_path);
    const std::string raw = trim(font_buf);
    if (raw.empty() || lower(raw) == "auto") return false;
    if (is_existing_file(raw)) return true;
    if (!is_abs_path(raw)) {
        const std::string base = host_folder();
        if (!base.empty() && is_existing_file(base + "\\" + raw)) return true;
    }
    return false;
}

bool table_needs_non_latin_font() {
    const auto& cps = osr::lang::table().code_points;
    return std::any_of(cps.begin(), cps.end(), [](unsigned cp) { return cp > 0x00FFu; });
}

std::string pick_cjk_font_path(const std::string& resolved_lang) {
    const std::string folder = lang_folder();
    std::vector<std::string> candidates;
    const std::string& named = osr::lang::table().font;
    if (!named.empty()) {
        candidates.push_back(is_abs_path(named) ? named : folder + "\\" + named);
    }
    if (!folder.empty()) {
        candidates.push_back(folder + "\\fonts\\NotoSansCJKsc-Regular.ttf");
        osr::u8::list(folder + "\\fonts\\NotoSansCJK*.ttf", [&](const std::string& file, DWORD attrs) {
            if (!(attrs & FILE_ATTRIBUTE_DIRECTORY)) {
                candidates.push_back(folder + "\\fonts\\" + file);
            }
        });
    }

    const std::string wfonts = windows_fonts_dir();
    const std::string l = lower(resolved_lang);
    auto add_sys = [&](std::initializer_list<const char*> names) {
        for (const char* name : names) candidates.push_back(wfonts + "\\" + name);
    };
    if (l == "ja" || l.rfind("ja-", 0) == 0) {
        add_sys({"YuGothM.ttc", "YuGothR.ttc", "meiryo.ttc", "msgothic.ttc", "msyh.ttc", "simhei.ttf", "malgun.ttf"});
    } else if (l == "ko" || l.rfind("ko-", 0) == 0) {
        add_sys({"malgun.ttf", "msyh.ttc", "simhei.ttf", "YuGothM.ttc", "YuGothR.ttc", "meiryo.ttc"});
    } else {
        add_sys({"msyh.ttc", "simhei.ttf", "msyhbd.ttc", "YuGothM.ttc", "YuGothR.ttc", "meiryo.ttc", "malgun.ttf"});
    }

    for (std::string& c : candidates) {
        std::replace(c.begin(), c.end(), '/', '\\');
        if (is_existing_file(c)) return c;
    }
    return {};
}

// ---- UTF-8/wide-safe in-place OptiScaler.ini editor (strictly for [Menu] UseHQFont / TTFFontPath) ----
class IniFile {
public:
    explicit IniFile(std::string p) : path_(std::move(p)) {}

    bool load() {
        const HANDLE h = osr::u8::create_file(path_, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                              FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) return false;
        std::string raw;
        char buf[4096];
        DWORD got = 0;
        bool ok = true;
        while ((ok = (ReadFile(h, buf, sizeof buf, &got, nullptr) != 0)) && got > 0) {
            raw.append(buf, got);
        }
        CloseHandle(h);
        if (!ok) return false;
        osr::u8::decode_ini_text(raw);
        text_ = std::move(raw);
        crlf_ = text_.find("\r\n") != std::string::npos;
        return true;
    }

    std::string get(const std::string& sec, const std::string& key, const std::string& def = {}) const {
        const std::string want_s = lower(sec), want_k = lower(key);
        std::string cur_s;
        for (size_t at = 0; at < text_.size();) {
            const size_t eol = text_.find('\n', at);
            const std::string line = text_.substr(at, eol == std::string::npos ? std::string::npos : eol - at);
            at = eol == std::string::npos ? text_.size() : eol + 1;
            const std::string t = trim(line);
            if (t.empty() || t.front() == ';' || t.front() == '#') continue;
            if (t.front() == '[') {
                const auto e = t.find(']');
                cur_s = lower(trim(t.substr(1, e == std::string::npos ? std::string::npos : e - 1)));
                continue;
            }
            const auto eq = t.find('=');
            if (cur_s == want_s && eq != std::string::npos && lower(trim(t.substr(0, eq))) == want_k) {
                return trim(t.substr(eq + 1));
            }
        }
        return def;
    }

    void set(const std::string& sec, const std::string& key, const std::string& value) {
        const std::string want_s = lower(sec), want_k = lower(key);
        const std::string nl = crlf_ ? "\r\n" : "\n";
        std::string out, cur_s;
        bool done = false;
        for (size_t at = 0; at < text_.size();) {
            const size_t eol = text_.find('\n', at);
            const std::string line = text_.substr(at, eol == std::string::npos ? std::string::npos : eol - at + 1);
            at = eol == std::string::npos ? text_.size() : eol + 1;
            const std::string t = trim(line);
            const bool is_comment = t.empty() || t.front() == ';' || t.front() == '#';
            if (!is_comment && t.front() == '[') {
                if (!done && cur_s == want_s) {
                    if (!out.empty() && out.back() != '\n') out += nl;
                    out += key + " = " + value + nl;
                    done = true;
                }
                const auto e = t.find(']');
                cur_s = lower(trim(t.substr(1, e == std::string::npos ? std::string::npos : e - 1)));
            } else if (!is_comment && cur_s == want_s) {
                const auto eq = t.find('=');
                if (eq != std::string::npos && lower(trim(t.substr(0, eq))) == want_k) {
                    if (!done) {
                        out += key + " = " + value + (!line.empty() && line.back() == '\n' ? nl : "");
                        done = true;
                    }
                    continue;
                }
            }
            out += line;
        }
        if (!done) {
            if (!out.empty() && out.back() != '\n') out += nl;
            if (cur_s != want_s) {
                out += nl + "[" + sec + "]" + nl;
            }
            out += key + " = " + value + nl;
        }
        if (out != text_) {
            text_ = std::move(out);
            dirty_ = true;
        }
    }

    bool save() {
        if (!dirty_) return true;
        const std::string tmp_u8 = path_ + ".opensr.tmp";
        FILE* f = osr::u8::fopen(tmp_u8.c_str(), "wb");
        if (!f) return false;
        const bool wrote = text_.empty() || std::fwrite(text_.data(), 1, text_.size(), f) == text_.size();
        const bool closed = std::fclose(f) == 0;
        const std::wstring tmp_w = osr::u8::wide(tmp_u8);
        const std::wstring dst_w = osr::u8::wide(path_);
        bool moved = false;
        if (wrote && closed) {
            for (int attempt = 0; attempt < 3; ++attempt) {
                if (MoveFileExW(tmp_w.c_str(), dst_w.c_str(), MOVEFILE_REPLACE_EXISTING)) {
                    moved = true;
                    break;
                }
                const DWORD err = GetLastError();
                if (err != ERROR_SHARING_VIOLATION && err != ERROR_ACCESS_DENIED) break;
                Sleep(10);
            }
        }
        if (!moved) {
            DeleteFileW(tmp_w.c_str());
            return false;
        }
        dirty_ = false;
        return true;
    }

private:
    std::string path_;
    std::string text_;
    bool crlf_ = true;
    bool dirty_ = false;
};

struct IniStamp {
    uint64_t mtime = 0;
    uint64_t size = 0;
    bool valid() const { return mtime != 0; }
    bool operator==(const IniStamp& o) const { return mtime == o.mtime && size == o.size; }
    bool operator!=(const IniStamp& o) const { return !(*this == o); }
};

IniStamp ini_stamp(const std::string& path) {
    WIN32_FILE_ATTRIBUTE_DATA d{};
    if (!osr::u8::attributes_ex(path, &d)) return {};
    return {
        (uint64_t(d.ftLastWriteTime.dwHighDateTime) << 32) | d.ftLastWriteTime.dwLowDateTime,
        (uint64_t(d.nFileSizeHigh) << 32) | d.nFileSizeLow,
    };
}

enum class FontRepairResult { Unreadable, CustomFont, Ok, Repaired };

FontRepairResult repair_cjk_font_ini(const std::string& ini_path, const std::string& font_path,
                                     bool allow_create, bool force_font_path, IniStamp* out_stamp) {
    if (ini_path.empty() || font_path.empty()) return FontRepairResult::Unreadable;
    IniFile opti_ini(ini_path);
    if (!opti_ini.load()) {
        const DWORD attrs = osr::u8::attributes(ini_path);
        const DWORD err = GetLastError();
        if (!allow_create || attrs != INVALID_FILE_ATTRIBUTES || err != ERROR_FILE_NOT_FOUND) {
            return FontRepairResult::Unreadable;
        }
    }

    auto strip_ini_val = [](std::string v) {
        v = trim(v);
        if (v.size() >= 2 && (v.front() == '"' || v.front() == '\'') && v.back() == v.front()) {
            return v.substr(1, v.size() - 2);
        }
        return v;
    };

    const std::string hq = lower(strip_ini_val(opti_ini.get("Menu", "UseHQFont", "auto")));
    const bool hq_disabled = (hq == "false" || hq == "0" || hq == "off" || hq == "no");
    const std::string cur_font = strip_ini_val(opti_ini.get("Menu", "TTFFontPath", "auto"));
    const bool font_auto = cur_font.empty() || lower(cur_font) == "auto";

    if (!force_font_path && !font_auto) {
        if (lower(cur_font) != lower(font_path)) return FontRepairResult::CustomFont;
        if (!hq_disabled) return FontRepairResult::Ok;
    }

    opti_ini.set("Menu", "UseHQFont", "true");
    if (force_font_path || font_auto) {
        opti_ini.set("Menu", "TTFFontPath", font_path);
    }
    if (!opti_ini.save()) return FontRepairResult::Unreadable;
    if (out_stamp) *out_stamp = ini_stamp(ini_path);
    return FontRepairResult::Repaired;
}

// Guards [Menu] UseHQFont / TTFFontPath against being overwritten back to "auto" when OptiScaler flushes its
// in-memory config during the same session before the user restarts. Zero background threads; immortal singleton.
struct PendingFontGuard {
    std::mutex mutex;
    std::atomic<bool> active{false};
    std::string ini_path;
    std::string font_path;
    IniStamp last_known_stamp{};
    ULONGLONG last_check_ms = 0;
};

std::atomic<PendingFontGuard*> g_pending_font_ptr{nullptr};

void arm_pending_font(const std::string& ini_path, const std::string& font_path, IniStamp stamp) {
    PendingFontGuard* g = g_pending_font_ptr.load(std::memory_order_acquire);
    if (!g) {
        auto* fresh = new PendingFontGuard();
        if (g_pending_font_ptr.compare_exchange_strong(g, fresh, std::memory_order_acq_rel, std::memory_order_acquire)) {
            g = fresh;
        } else {
            delete fresh;
        }
    }
    std::lock_guard<std::mutex> lock(g->mutex);
    g->ini_path = ini_path;
    g->font_path = font_path;
    g->last_known_stamp = stamp;
    g->last_check_ms = GetTickCount64();
    g->active.store(true, std::memory_order_release);
}

void reapply_pending_font_now() {
    PendingFontGuard* g = g_pending_font_ptr.load(std::memory_order_acquire);
    if (!g || !g->active.load(std::memory_order_acquire)) return;
    std::unique_lock<std::mutex> lock(g->mutex, std::try_to_lock);
    if (!lock.owns_lock() || !g->active.load(std::memory_order_relaxed)) return;

    IniStamp new_stamp{};
    const FontRepairResult r = repair_cjk_font_ini(g->ini_path, g->font_path, /*allow_create=*/false,
                                                   /*force_font_path=*/false, &new_stamp);
    if (r == FontRepairResult::Repaired) {
        g->last_known_stamp = new_stamp;
        log_line("[opensr] restored OptiScaler.ini [Menu] TTFFontPath after host settings save");
    } else if (r == FontRepairResult::CustomFont) {
        g->active.store(false, std::memory_order_release);
    } else if (r == FontRepairResult::Ok) {
        g->last_known_stamp = ini_stamp(g->ini_path);
    }
}

void poll_pending_font() {
    PendingFontGuard* g = g_pending_font_ptr.load(std::memory_order_acquire);
    if (!g || !g->active.load(std::memory_order_acquire)) return;
    std::unique_lock<std::mutex> lock(g->mutex, std::try_to_lock);
    if (!lock.owns_lock() || !g->active.load(std::memory_order_relaxed)) return;

    const ULONGLONG now = GetTickCount64();
    if (now >= g->last_check_ms && (now - g->last_check_ms) < 500) return;
    g->last_check_ms = now;

    const IniStamp cur_stamp = ini_stamp(g->ini_path);
    if (!cur_stamp.valid() || cur_stamp == g->last_known_stamp) return;

    IniStamp new_stamp{};
    const FontRepairResult r = repair_cjk_font_ini(g->ini_path, g->font_path, /*allow_create=*/false,
                                                   /*force_font_path=*/false, &new_stamp);
    if (r == FontRepairResult::Repaired) {
        g->last_known_stamp = new_stamp;
        log_line("[opensr] restored OptiScaler.ini [Menu] TTFFontPath after external save");
    } else if (r == FontRepairResult::CustomFont) {
        g->last_known_stamp = cur_stamp;
        g->active.store(false, std::memory_order_release);
    } else if (r == FontRepairResult::Ok) {
        g->last_known_stamp = cur_stamp;
    }
}

std::string normalize_preset(const std::string& raw) {
    const std::string l = lower(trim(raw));
    if (l == "k") return "K";
    if (l == "l") return "L";
    if (l == "m") return "M";
    return "auto";
}

std::string normalize_language(const std::string& raw) {
    const std::string t = trim(raw);
    const std::string l = lower(t);
    if (l.empty() || l == "auto") return "auto";
    if (l == "en" || l == "english") return "en";
    return t;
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
        s.history_texture = api->GetBool(plugin, "HistoryTexture", true);
        s.k_experimental = api->GetBool(plugin, "PresetKExperimental", false);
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
        api->GetString(plugin, "Language", buf, sizeof(buf), "auto");
        s.language = normalize_language(buf);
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
            g_api->SetBool(g_plugin, "PresetKExperimental", s.k_experimental);
        }
        if (OPTI_API_HAS(g_api, SetString)) {
            g_api->SetString(g_plugin, "Preset", s.preset.c_str());
            g_api->SetString(g_plugin, "AutoExposure", auto_exposure_str(s.auto_exposure));
            if (!s.dlss_path.empty()) g_api->SetString(g_plugin, "DlssPath", s.dlss_path.c_str());
            else if (OPTI_API_HAS(g_api, ResetValue)) g_api->ResetValue(g_plugin, "DlssPath");
            const std::string lang_val = normalize_language(s.language);
            g_api->SetString(g_plugin, "Language", lang_val.c_str());
        }
        if (OPTI_API_HAS(g_api, SaveSettings)) {
            g_api->SaveSettings(g_plugin);
            reapply_pending_font_now();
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
    bool font_configured_pending_restart = false;
    std::string font_error;
    bool reinit_requested_notice = false;
    ULONGLONG reinit_notice_until = 0;
    std::vector<std::pair<std::string, std::string>> cached_lang_files;
    ULONGLONG langs_checked_ms = 0;

    void refresh_langs() {
        const ULONGLONG now = GetTickCount64();
        if (langs_checked_ms != 0 && now >= langs_checked_ms && (now - langs_checked_ms) < 1500) return;
        langs_checked_ms = now;
        cached_lang_files = osr::lang::list_files(lang_folder());
    }

    std::string sync_language(const std::string& lang_setting) {
        if (!font_checked) {
            opti_font_ready_at_launch = optiscaler_has_custom_ttf();
            font_checked = true;
        }
        const std::string folder = lang_folder();
        const std::string resolved = osr::lang::resolve_language(folder, lang_setting);
        (void)osr::lang::sync(folder, resolved);
        osr::lang::suspended() = table_needs_non_latin_font() && !opti_font_ready_at_launch;
        return resolved;
    }

    void draw() {
        using osr::lang::tr;

        Settings s = current_settings();
        const std::string resolved_lang = sync_language(s.language);
        const Status st = status_snapshot();

        // ---- Status card ----
        g_api->Section(tr("Status"));
        g_api->TextDisabled(fmt("OpenSR %s (%s)  |  D3D12", OSR_RUNTIME_VERSION, OPENSR_BUILD_STAMP).c_str());

        if (g_missing_provider_api.load(std::memory_order_acquire)) {
            g_api->TextColored(1.0f, 0.45f, 0.40f, 1.0f,
                               tr("OptiScaler Plugin API v3 (RegisterProvider) is unavailable. Please update to OptiScaler v0.10 nightly."));
        } else if (g_disabled_at_launch.load(std::memory_order_acquire)) {
            g_api->TextColored(0.95f, 0.78f, 0.25f, 1.0f,
                               tr("OpenSR provider registration was disabled at startup ([Plugin.opensr-amd] Enabled = false). Enable it below and restart the game."));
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
            const std::string preset_str = st.preset == OSR_PRESET_K
                ? (st.k_experimental ? fmt(tr("%s (%s)"), pname, tr("experimental")) : std::string(pname))
                : fmt(tr("%s (%s)"), pname, st.fast ? tr("fast") : tr("exact"));
            g_api->Text(fmt(tr("Preset: %s  |  %ux%u -> %ux%u (%s)"),
                            preset_str.c_str(), st.render_w, st.render_h, st.output_w, st.output_h,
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
        if (g_api->Checkbox(tr_id(tr("Enable OpenSR (Super Resolution)"), "##osr_enabled"), &enabled)) {
            s.enabled = enabled;
            persist_settings_to_host(s, false);
        }
        g_api->ItemTooltip(tr("Registers OpenSR as an OptiScaler Super Resolution provider (restart required when toggling). Use OptiScaler's Upscalers -> DX12 Upscaler selector to switch providers live."));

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
        g_api->ItemTooltip(tr("Runs the measured RTX software history filter (slower). Off uses the faster hardware/fast history filter."));

        bool k_exp = s.k_experimental;
        if (g_api->Checkbox(tr_id(tr("Experimental Fast Mode (Preset K)"), "##osr_k_exp"), &k_exp)) {
            s.k_experimental = k_exp;
            persist_settings_to_host(s, true);
        }
        g_api->ItemTooltip(tr("RDNA 4 only. Enables FP8 WMMA, folded 16-channel PDL head (PDL16), and linear Catmull-Rom fast path for extra speed and lower VRAM (~24 MiB at 4K). Off (default) uses lossless pure FP16."));

        int32_t ae_idx = s.auto_exposure == 1 ? 1 : s.auto_exposure == 0 ? 2 : 0;
        const char* ae_items[] = {tr("Auto (game / InitFlags)"), tr("Always On"), tr("Always Off")};
        if (g_api->Combo(tr_id(tr("Auto Exposure"), "##osr_ae"), &ae_idx, ae_items, 3, nullptr)) {
            s.auto_exposure = ae_idx == 1 ? 1 : ae_idx == 2 ? 0 : -1;
            persist_settings_to_host(s, true);
        }
        g_api->ItemTooltip(tr("Controls DLSS auto-exposure. Auto follows the game's InitFlags."));

        if (OPTI_API_HAS(g_api, ReInitUpscalers)) {
            g_api->Spacing();
            if (g_api->Button(tr_id(tr("Re-init Upscaler"), "##osr_reinit"))) {
                if (OPTI_API_HAS(g_api, SaveSettings)) {
                    g_api->SaveSettings(g_plugin);
                    reapply_pending_font_now();
                }
                bump_settings_generation();
                if (g_api->ReInitUpscalers(g_plugin)) {
                    reinit_requested_notice = true;
                    reinit_notice_until = GetTickCount64() + 3000;
                }
            }
            g_api->ItemTooltip(tr("Recreates the active upscaler so preset or profile changes take effect without restarting."));
            if (reinit_requested_notice && GetTickCount64() < reinit_notice_until) {
                g_api->SameLine();
                g_api->TextColored(0.45f, 0.85f, 0.45f, 1.0f, tr("Re-init requested"));
            }
        }

        // ---- Language card ----
        g_api->Section(tr("Language"));
        refresh_langs();
        std::vector<std::string> lang_values;
        std::vector<const char*> lang_items;
        lang_values.reserve(cached_lang_files.size() + 2);
        lang_items.reserve(cached_lang_files.size() + 2);

        lang_values.push_back("auto");
        lang_items.push_back(tr("Auto (Windows language)"));
        lang_values.push_back("en");
        lang_items.push_back("English");

        int32_t lang_sel = (lower(s.language) == "en") ? 1 : 0;
        const std::string cur_l = lower(s.language);
        for (const auto& [stem, shown] : cached_lang_files) {
            // While OptiScaler lacks a CJK font, show ASCII stem for non-ASCII labels so the dropdown stays readable.
            const bool non_ascii = std::any_of(shown.begin(), shown.end(),
                                               [](unsigned char ch) { return ch >= 0x80; });
            lang_values.push_back(stem);
            lang_items.push_back((!opti_font_ready_at_launch && non_ascii && !stem.empty())
                                     ? stem.c_str()
                                     : shown.c_str());
            if (lower(stem) == cur_l) lang_sel = int32_t(lang_items.size()) - 1;
        }
        if (g_api->Combo(tr_id(tr("Language"), "##osr_lang"), &lang_sel, lang_items.data(),
                         int32_t(lang_items.size()), nullptr)) {
            if (lang_sel >= 0 && size_t(lang_sel) < lang_values.size()) {
                s.language = lang_values[size_t(lang_sel)];
                persist_settings_to_host(s, false);
                log_line("[opensr] Language -> %s", s.language.c_str());
            }
        }
        g_api->ItemTooltip(tr("opensr-amd\\lang\\<name>.txt; the file reloads when it changes."));

        if (table_needs_non_latin_font() && !opti_font_ready_at_launch) {
            if (font_configured_pending_restart) {
                g_api->TextColored(0.45f, 0.85f, 0.45f, 1.0f,
                                   tr("Updated OptiScaler.ini ([Menu] TTFFontPath). Restart the game to display non-Latin text."));
            } else {
                g_api->TextColored(0.95f, 0.78f, 0.25f, 1.0f,
                                   tr("OptiScaler's built-in font has Latin glyphs only. Configure [Menu] TTFFontPath in OptiScaler.ini and restart to display this language."));
                if (g_api->Button(tr_id(tr("Configure CJK Font in OptiScaler.ini"), "##osr_cfg_font"))) {
                    const std::string font_path = pick_cjk_font_path(resolved_lang);
                    if (font_path.empty()) {
                        font_error = tr("No CJK font file found in opensr-amd\\lang\\fonts or C:\\Windows\\Fonts.");
                    } else {
                        const std::string opti_path = optiscaler_ini_path();
                        IniStamp stamp{};
                        if (repair_cjk_font_ini(opti_path, font_path, /*allow_create=*/true,
                                                /*force_font_path=*/true, &stamp) == FontRepairResult::Repaired) {
                            arm_pending_font(opti_path, font_path, stamp);
                            font_configured_pending_restart = true;
                            font_error.clear();
                            log_line("[opensr] configured OptiScaler.ini [Menu] UseHQFont=true, TTFFontPath=%s",
                                     font_path.c_str());
                        } else {
                            font_error = tr("Could not write OptiScaler.ini. Check file permissions.");
                            log_line("[opensr] failed to write OptiScaler.ini for CJK font");
                        }
                    }
                }
                if (!font_error.empty()) {
                    g_api->TextColored(1.0f, 0.45f, 0.40f, 1.0f, font_error.c_str());
                }
            }
        }
    }
};

void draw_tab(void*) {
    try {
        if (!g_api) return;
        poll_pending_font();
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

void flush_pending_font() {
    try {
        PendingFontGuard* g = g_pending_font_ptr.load(std::memory_order_acquire);
        if (!g || !g->active.load(std::memory_order_acquire)) return;
        std::unique_lock<std::mutex> lock(g->mutex, std::try_to_lock);
        if (!lock.owns_lock() || !g->active.load(std::memory_order_relaxed)) return;

        IniStamp new_stamp{};
        if (repair_cjk_font_ini(g->ini_path, g->font_path, /*allow_create=*/false,
                                /*force_font_path=*/false, &new_stamp) == FontRepairResult::Repaired) {
            g->last_known_stamp = new_stamp;
        }
        g->active.store(false, std::memory_order_release);
    } catch (...) {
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
        log_line("[opensr] OptiPluginInit: API v%u, tab=ok, RegisterProvider(\"OpenSR\", OptiProvider_Dlss)=%s, preset=%s, fast=%s, filter=%s, k_exp=%s",
                 unsigned(api->version), reg_ok ? "true" : "false", s.preset.c_str(),
                 s.fast ? "true" : "false", s.history_filter ? "rtx" : "fast",
                 s.k_experimental ? "true" : "false");
        host_log(reg_ok ? OptiLog_Info : OptiLog_Error,
                 reg_ok ? "Registered OpenSR tab and DLSS provider" : "Failed to register OpenSR DLSS provider");
        return reg_ok;
    } catch (...) {
        return false;
    }
}

}  // namespace osr::plugin
