// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "optiscaler_plugin.h"

#include <cstdint>
#include <string>

namespace osr::plugin {

struct Settings {
    bool enabled = true;
    std::string preset = "auto";        // "auto", "K", "L", "M"
    bool fast = true;                   // L / M fast profile
    bool history_filter = false;        // true = RTX measured filter, false = faster earlier filter
    bool history_texture = true;        // L / M history in textures where the runtime allows it (RX 9000, fast filter)
    bool k_experimental = false;        // Preset K RDNA 4 experimental fast mode (PDL16 + HL_RLIN + FP8 WMMA), default OFF
    int auto_exposure = -1;             // -1 = auto (game/OptiScaler flag), 0 = off, 1 = on
    std::string dlss_path;              // optional explicit nvngx_dlss.dll override (UTF-8)
    std::string language = "auto";      // "auto" = Windows UI language, "en" = English, else <name>.txt
};

struct Status {
    bool active = false;
    uint32_t state = 0;                 // OsrState
    uint32_t preset = 0;                // OsrPreset
    uint32_t render_w = 0, render_h = 0;
    uint32_t output_w = 0, output_h = 0;
    uint32_t net_w = 0, net_h = 0;
    bool hdr = true;
    bool fast = true;
    bool k_experimental = false;
    uint32_t frames = 0;
    float gpu_ms_last = 0.0f;
    float gpu_ms_avg = 0.0f;
    float gpu_ms_parts[4] = {};
    std::string weights_source;
    std::string message;
    std::string error;
};

// Host callbacks implemented by osr_asi_main.cpp
void log_line(const char* fmt, ...);
std::string host_folder();
std::string lang_folder();
Status status_snapshot();
uint32_t settings_generation();
void bump_settings_generation();

// Settings stored via OptiScaler host API ([Plugin.<name>] in OptiScaler.ini)
Settings current_settings();

// Called from exported OptiPluginInit
bool init(const OptiPluginApi* api, OptiPlugin* plugin, OptiGetProcFn provider_get_proc);

// Re-assert pending CJK font configuration in OptiScaler.ini on clean shutdown (outside loader lock)
void flush_pending_font();

// Helper to emit a log line to OptiScaler host log if available
void host_log(OptiLogLevel level, const char* msg);

}  // namespace osr::plugin
