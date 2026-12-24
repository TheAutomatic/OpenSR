// SPDX-License-Identifier: MIT
// From OpenRR-ASI (asi/src/rr_pe_config.cpp, TheAutomatic, MIT): OptiScaler's menu key and scale, read from
// OptiScaler.ini the way that file was read there. Adapted from mochi / DLSSNR-AMD (MIT, Copyright (c) 2026
// mochizuki0323).
#include "ui_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <mutex>

namespace onr_asi::ui {

namespace {
uint64_t stamp_of(const std::wstring& path) {
    WIN32_FILE_ATTRIBUTE_DATA d{};
    if (!GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &d)) return 0;
    return (uint64_t(d.ftLastWriteTime.dwHighDateTime) << 32) | d.ftLastWriteTime.dwLowDateTime;
}
}  // namespace

// [Menu] ShortcutKey (a key name or virtual-key number; auto or absent: Insert), read at most once a second.
int optiscaler_menu_key() {
    static std::mutex m;
    static ULONGLONG at = 0;
    static int key = VK_INSERT;
    std::lock_guard<std::mutex> l(m);
    const ULONGLONG now = GetTickCount64();
    if (at && now - at < 1000) return key;
    at = now;
    const int k = parse_key(host_ini_string("Menu", "ShortcutKey"));
    key = k ? k : VK_INSERT;
    return key;
}

// [Menu] Scale, or OptiScaler's own choice for a display of this height (one tenth per 108 lines, at least 0.5).
float optiscaler_menu_scale(float display_h) {
    static std::mutex scale_m;
    static ULONGLONG last_check_ms = 0;
    static uint64_t last_stamp = ~0ull;
    static float last_display_h = -1.0f, cached_scale = 1.0f;
    std::lock_guard<std::mutex> lock(scale_m);
    const ULONGLONG now = GetTickCount64();
    if (display_h == last_display_h && last_check_ms && now - last_check_ms < 500) return cached_scale;
    last_check_ms = now;
    const uint64_t st = stamp_of(host().dir + L"\\OptiScaler.ini");
    if (display_h == last_display_h && st == last_stamp) return cached_scale;
    last_display_h = display_h, last_stamp = st;
    const std::string t = host_ini_string("Menu", "Scale");
    if (!t.empty()) {
        const float v = float(std::atof(t.c_str()));
        if (std::isfinite(v) && v >= 0.5f && v <= 4.0f) return cached_scale = v;
    }
    return cached_scale = std::max(0.5f, std::floor(display_h / 108.0f) / 10.0f);
}

}  // namespace onr_asi::ui
