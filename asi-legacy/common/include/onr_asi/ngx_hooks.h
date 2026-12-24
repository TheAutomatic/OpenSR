// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 OpenNR
//
// Hooks mode: the plugin sits in front of the host's NVSDK_NGX_D3D12_* exports. CreateFeature of the mod's feature goes
// to the mod; when the mod declines, the host creates the feature as it always would. The handles the mod's features
// get are its own (from handle_base up); EvaluateFeature / ReleaseFeature of any other handle, every other feature and
// every other export go to the host untouched.
//
// Fallback: a mod feature whose evaluate fails (or that the user turns off, set_enabled(false)) is handed to the host:
// the host's feature is created with the parameters of that frame and used from then on under the same handle, so
// the game never sees the switch.
#pragma once
#include "asi.h"
#include "ngx.h"

#include <string>
#include <vector>

namespace onr_asi {

struct NgxFeature {
    int feature;               // ngx::Feature this mod takes (one per mod)
    unsigned int handle_base;  // first handle id of the mod's features; distinct per mod (OpenSR 0x4F535200)
    // A context for this feature, or null: the host creates it (why is logged). list may be null for some games.
    void* (*create)(ID3D12GraphicsCommandList* list, ngx::Parameter* params, std::string& why);
    // Records one frame. false: the frame failed (why is logged), the host takes the feature over.
    bool (*evaluate)(void* ctx, ID3D12GraphicsCommandList* list, ngx::Parameter* params, std::string& why);
    void (*release)(void* ctx);   // the game released the feature (its GPU work may still be in flight)
    int toggle_key = 0;           // virtual key polled at each evaluate: turns the mod off / on (set_enabled)
};

// What the game passed to NGX Init (paths the real NGX searches for feature DLLs, the engine).
struct NgxInit {
    int engine = -1;                 // ngx::EngineType, -1 when the game used plain Init
    std::wstring app_data_path;
    std::vector<std::wstring> feature_paths;
    ID3D12Device* device = nullptr;
};

// Hooks the D3D12 NGX exports of the host for this feature. Call once, from Mod::start.
bool install_ngx_d3d12(HMODULE host, const NgxFeature& feature);
NgxInit ngx_init();
// Off: the mod's features are handed to the host at their next evaluate and new ones go to the host; on: new ones
// come to the mod, and a feature handed over by turning off is taken back at its next evaluate (one handed over on a
// failure stays with the host).
void set_enabled(bool on);
bool enabled();
// Counters for logs and tests.
struct NgxStats {
    unsigned created = 0, declined = 0, evaluated = 0, handed_over = 0, passed = 0;
};
NgxStats ngx_stats();

}  // namespace onr_asi
