// SPDX-License-Identifier: MIT
// Ported from OpenRR (asi/src/rr_path_u8.hpp + asi/src/rr_path_win.hpp), adapted from DLSSNR-AMD (MIT, Copyright (c) 2026 mochizuki0323).
#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>

namespace osr::u8 {

// UTF-8 -> UTF-16 (Win32 CP_UTF8 with safe fallback)
inline std::wstring wide(const char* s) {
    if (!s || !*s) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    if (n <= 1) return {};
    std::wstring w(size_t(n - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s, -1, w.data(), n);
    return w;
}
inline std::wstring wide(const std::string& s) { return wide(s.c_str()); }

// UTF-16 -> UTF-8 (Win32 CP_UTF8)
inline std::string narrow(const wchar_t* w) {
    if (!w || !*w) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string s(size_t(n - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    return s;
}
inline std::string narrow(const std::wstring& w) { return narrow(w.c_str()); }

inline std::filesystem::path path(const char* s) { return std::filesystem::path(wide(s)); }
inline std::filesystem::path path(const std::string& s) { return path(s.c_str()); }
inline const std::filesystem::path& path(const std::filesystem::path& p) { return p; }

inline std::string text(const std::filesystem::path& p) { return narrow(p.wstring()); }

inline FILE* fopen(const char* p, const char* mode) {
    return ::_wfopen(wide(p).c_str(), wide(mode).c_str());
}
inline FILE* fopen(const std::string& p, const char* mode) { return fopen(p.c_str(), mode); }

inline DWORD module_file(HMODULE m, char* out, DWORD size) {
    if (size) out[0] = 0;
    wchar_t w[MAX_PATH * 4];
    const DWORD n = GetModuleFileNameW(m, w, MAX_PATH * 4);
    if (!n || n >= MAX_PATH * 4 || !size) return 0;
    const int got = WideCharToMultiByte(CP_UTF8, 0, w, int(n), out, int(size) - 1, nullptr, nullptr);
    if (got <= 0) { out[0] = 0; return 0; }
    out[got] = 0;
    return DWORD(got);
}

inline std::string module_file(HMODULE m) {
    std::wstring w(32768, L'\0');
    const DWORD n = GetModuleFileNameW(m, w.data(), DWORD(w.size()));
    if (!n || n >= w.size()) return {};
    w.resize(n);
    return narrow(w);
}

inline std::wstring module_file_w(HMODULE m) {
    std::wstring w(32768, L'\0');
    const DWORD n = GetModuleFileNameW(m, w.data(), DWORD(w.size()));
    if (!n || n >= w.size()) return {};
    w.resize(n);
    return w;
}

inline DWORD attributes(const std::string& p) {
    DWORD r, e;
    { const std::wstring w = wide(p); r = GetFileAttributesW(w.c_str()); e = GetLastError(); }
    SetLastError(e);
    return r;
}

inline BOOL attributes_ex(const std::string& p, WIN32_FILE_ATTRIBUTE_DATA* d) {
    BOOL r;
    DWORD e;
    { const std::wstring w = wide(p); r = GetFileAttributesExW(w.c_str(), GetFileExInfoStandard, d); e = GetLastError(); }
    SetLastError(e);
    return r;
}

inline HANDLE create_file(const std::string& p, DWORD access, DWORD share, SECURITY_ATTRIBUTES* sa,
                          DWORD disposition, DWORD flags, HANDLE templ) {
    HANDLE r;
    DWORD e;
    { const std::wstring w = wide(p); r = CreateFileW(w.c_str(), access, share, sa, disposition, flags, templ); e = GetLastError(); }
    SetLastError(e);
    return r;
}

template <class F> inline void list(const std::string& pattern, F f) {
    WIN32_FIND_DATAW fd{};
    const HANDLE h = FindFirstFileW(wide(pattern).c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return;
    do f(narrow(fd.cFileName), fd.dwFileAttributes);
    while (FindNextFileW(h, &fd));
    FindClose(h);
}

inline void decode_ini_text(std::string& text) {
    if (text.size() >= 2 && static_cast<unsigned char>(text[0]) == 0xFF && static_cast<unsigned char>(text[1]) == 0xFE) {
        std::wstring w((text.size() - 2) / 2, L'\0');
        for (size_t i = 0; i < w.size(); ++i)
            w[i] = wchar_t(static_cast<unsigned char>(text[2 + 2 * i]) | (static_cast<unsigned char>(text[3 + 2 * i]) << 8));
        text = narrow(w);
    } else if (text.size() >= 2 && static_cast<unsigned char>(text[0]) == 0xFE && static_cast<unsigned char>(text[1]) == 0xFF) {
        std::wstring w((text.size() - 2) / 2, L'\0');
        for (size_t i = 0; i < w.size(); ++i)
            w[i] = wchar_t((static_cast<unsigned char>(text[2 + 2 * i]) << 8) | static_cast<unsigned char>(text[3 + 2 * i]));
        text = narrow(w);
    }
    if (text.compare(0, 3, "\xEF\xBB\xBF") == 0) text.erase(0, 3);
}

inline DWORD profile(const char* section, const char* key, const char* def, char* out, DWORD size, const char* file) {
    const auto lower = [](std::string s) {
        for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
        return s;
    };
    const auto trim = [](std::string s) {
        const size_t a = s.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) return std::string();
        return s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1);
    };
    std::string value = def ? def : "";
    std::string text;
    if (FILE* f = fopen(file, "rb")) {
        char buf[4096];
        for (size_t got; (got = std::fread(buf, 1, sizeof buf, f)) > 0;) text.append(buf, got);
        std::fclose(f);
    }
    decode_ini_text(text);
    const std::string want_sec = lower(section ? section : ""), want_key = lower(key ? key : "");
    bool in = false;
    for (size_t at = 0; at < text.size();) {
        const size_t eol = text.find('\n', at);
        std::string line = trim(text.substr(at, eol == std::string::npos ? std::string::npos : eol - at));
        at = eol == std::string::npos ? text.size() : eol + 1;
        if (line.empty()) continue;
        if (line.front() == '[') {
            const size_t close = line.find(']');
            const bool was = in;
            in = lower(trim(line.substr(1, close == std::string::npos ? std::string::npos : close - 1))) == want_sec;
            if (was && !in) break;
            continue;
        }
        const size_t eq = line.find('=');
        if (!in || eq == std::string::npos || lower(trim(line.substr(0, eq))) != want_key) continue;
        value = trim(line.substr(eq + 1));
        if (value.size() >= 2 && (value.front() == '"' || value.front() == '\'') && value.back() == value.front())
            value = value.substr(1, value.size() - 2);
        break;
    }
    if (!size) return 0;
    const size_t n = std::min<size_t>(value.size(), size - 1);
    std::memcpy(out, value.data(), n);
    out[n] = 0;
    return DWORD(n);
}

inline DWORD profile(const char* section, const char* key, const char* def, char* out, DWORD size, const std::string& file) {
    return profile(section, key, def, out, size, file.c_str());
}

}  // namespace osr::u8
