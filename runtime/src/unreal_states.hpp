// SPDX-License-Identifier: GPL-3.0-or-later
// The states Unreal games leave the DLSS inputs in, for the plugins: OptiScaler does not tell them its own per-game ones.
#pragma once
#include <windows.h>
#include <d3d12.h>

namespace osr::unreal {

// Unreal Engine executables that may not declare NVSDK_NGX_ENGINE_TYPE_UNREAL to NGX.
inline bool is_unreal_exe(const wchar_t* exe) {
    if (!exe) return false;
    const size_t n = wcslen(exe);
    if (n > 19 && _wcsicmp(exe + n - 19, L"-Win64-Shipping.exe") == 0) return true;
    if (n > 20 && _wcsicmp(exe + n - 20, L"-WinGDK-Shipping.exe") == 0) return true;
    return _wcsicmp(exe, L"ff7rebirth_.exe") == 0;
}

// The games whose colour (and motion vectors) OptiScaler's misc/GameConfigs.cpp keeps in NON_PIXEL_SHADER_RESOURCE
inline bool readable(const wchar_t* exe, bool motion) {
    if (!exe) return false;
    for (const wchar_t* p : {L"returnal", L"hellbladegame", L"outriders", L"medium", L"sackboy", L"pumpkinjack", L"dungeonhaven",
                             L"pal7", L"avowed"}) {
        const size_t n = wcslen(p);
        if (_wcsnicmp(exe, p, n) == 0 && (_wcsicmp(exe + n, L"-win64-shipping.exe") == 0 || _wcsicmp(exe + n, L"-wingdk-shipping.exe") == 0))
            return !motion || wcscmp(p, L"avowed") != 0;
    }
    return _wcsicmp(exe, L"observersystemredux.exe") == 0;
}

// Colour: a render target. Motion vectors: a UAV. A texture made without the flag for that state cannot be in it, and a
// barrier that says so makes the game's Close fail with E_INVALIDARG.
inline D3D12_RESOURCE_STATES state(ID3D12Resource* r, bool motion) {
    struct ExeCache {
        bool color;
        bool motion;
    };
    static const ExeCache kReadable = []() -> ExeCache {
        constexpr DWORD kBuf = 1024;
        wchar_t path[kBuf] = {};
        const DWORD n = GetModuleFileNameW(nullptr, path, kBuf);
        if (n == 0 || n >= kBuf) return {false, false};
        const wchar_t* sep = wcsrchr(path, L'\\');
        const wchar_t* exe = sep ? sep + 1 : path;
        return {readable(exe, false), readable(exe, true)};
    }();
    const auto flag = motion ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    if (!r || !(r->GetDesc().Flags & flag) || (motion ? kReadable.motion : kReadable.color))
        return D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    return motion ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_RESOURCE_STATE_RENDER_TARGET;
}

}  // namespace osr::unreal
