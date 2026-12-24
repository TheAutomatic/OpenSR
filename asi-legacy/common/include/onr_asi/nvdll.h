// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 OpenNR
//
// Finds the player's NVIDIA DLL a runtime reads its weights from (nvngx_dlss.dll, nvngx_dlssd.dll, nvngx_dlssg.dll).
// Nothing from NVIDIA ships with the plugins: the file is only read, never loaded.
#pragma once
#include <string>
#include <vector>

namespace onr_asi {

struct DllCandidate {
    std::wstring path;
    const char* source;       // where it was found, for the log
    std::string version;      // "310.9.16.0" from the version resource, empty when it has none
};

struct DllSearch {
    const wchar_t* file;                  // L"nvngx_dlss.dll"
    // The mod's data folder: any file there whose name starts with the file's stem (nvngx_dlss*.dll) counts, so
    // copies kept for the plugin alone never meet the game's own lookup. Prefixes in exclude are skipped
    // (nvngx_dlssd, nvngx_dlssg when looking for nvngx_dlss).
    std::wstring data_dir;
    std::vector<const wchar_t*> exclude;
    std::wstring override_path;           // from the ini, first when set
    bool walk_game_tree = true;           // last resort: around the game's exe (a few levels up, some down)
};

// In order: ini override, data folder, the host's folder, the module already loaded, the paths the game gave NGX Init,
// the exe's folder, the game's tree. No duplicates.
std::vector<DllCandidate> find_nvidia_dll(const DllSearch& s);
// "a.b.c.d" of a file's version resource, empty when it has none.
std::string file_version(const std::wstring& path);

}  // namespace onr_asi
