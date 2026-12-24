// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 OpenNR
#include "onr_asi/nvdll.h"

#include "onr_asi/asi.h"
#include "onr_asi/ngx_hooks.h"

#include <filesystem>

namespace fs = std::filesystem;

namespace onr_asi {

std::string file_version(const std::wstring& path) {
    DWORD dummy = 0;
    const DWORD n = GetFileVersionInfoSizeW(path.c_str(), &dummy);
    if (!n) return {};
    std::vector<uint8_t> buf(n);
    VS_FIXEDFILEINFO* fi = nullptr;
    UINT len = 0;
    if (!GetFileVersionInfoW(path.c_str(), 0, n, buf.data()) || !VerQueryValueW(buf.data(), L"\\", reinterpret_cast<void**>(&fi), &len) || !fi)
        return {};
    char v[64];
    snprintf(v, sizeof v, "%u.%u.%u.%u", HIWORD(fi->dwFileVersionMS), LOWORD(fi->dwFileVersionMS), HIWORD(fi->dwFileVersionLS),
             LOWORD(fi->dwFileVersionLS));
    return v;
}

std::vector<DllCandidate> find_nvidia_dll(const DllSearch& s) {
    std::vector<DllCandidate> found;
    std::error_code ec;
    const auto add = [&](const fs::path& p, const char* source) {
        if (!fs::is_regular_file(p, ec)) return;
        for (const auto& c : found)
            if (_wcsicmp(c.path.c_str(), p.c_str()) == 0) return;
        found.push_back({p.wstring(), source, file_version(p.wstring())});
    };
    const std::wstring stem = fs::path(s.file).stem().wstring();
    const auto ours = [&](const std::wstring& name) {
        if (_wcsnicmp(name.c_str(), stem.c_str(), stem.size()) != 0 || _wcsicmp(fs::path(name).extension().c_str(), L".dll") != 0) return false;
        for (const wchar_t* x : s.exclude)
            if (_wcsnicmp(name.c_str(), x, wcslen(x)) == 0) return false;
        return true;
    };

    if (!s.override_path.empty()) add(s.override_path, "ini");
    if (!s.data_dir.empty())
        for (const auto& e : fs::directory_iterator(s.data_dir, ec))
            if (ours(e.path().filename().wstring())) add(e.path(), "plugin data folder");
    if (!host().dir.empty()) add(fs::path(host().dir) / s.file, "OptiScaler's folder");
    if (HMODULE m = GetModuleHandleW(s.file)) {
        wchar_t p[MAX_PATH] = {};
        if (GetModuleFileNameW(m, p, MAX_PATH)) add(p, "loaded by the game");
    }
    for (const auto& p : ngx_init().feature_paths) add(fs::path(p) / s.file, "NGX Init path");
    wchar_t exe[MAX_PATH] = {};
    GetModuleFileNameW(nullptr, exe, MAX_PATH);
    const fs::path exe_dir = fs::path(exe).parent_path();
    add(exe_dir / s.file, "beside the game's exe");

    if (s.walk_game_tree && found.empty()) {
        // Unreal keeps it under Engine\Plugins\...\Binaries\ThirdParty\NVIDIA\NGX\Win64 a few levels above the exe:
        // walk from up to three levels up, down to depth 8, with a cap on the entries visited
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
            if (_wcsicmp(it->path().filename().c_str(), s.file) == 0) add(it->path(), "game folder");
        }
    }
    return found;
}

}  // namespace onr_asi
