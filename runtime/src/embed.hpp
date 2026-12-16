// SPDX-License-Identifier: GPL-3.0-or-later
// Settings for a host that links the runtime in (the OpenSR.asi build). OpenSrRuntime.dll never sets them.
#pragma once
#include <cstdint>
#include <filesystem>
#include <string>

namespace osr::embed {

// Folder holding opensr\ (kernels) and the default opensr.log; empty: the runtime module's folder.
extern std::filesystem::path root;
// Optional explicit SPIR-V kernel directory (e.g. <host_dir>\opensr-amd\shaders). When empty, runtime checks
// <root>\opensr-amd\shaders and <root>\opensr.
extern std::filesystem::path data_dir;

// The adapter's identity without DXGI (OptiScaler reports another vendor through DXGI to the game's process). The
// fields DXGI_ADAPTER_DESC1 / CheckInterfaceSupport give; false when unknown (then DXGI is asked).
struct AdapterIds {
    uint32_t vendor = 0, device = 0, subsys = 0, revision = 0;
    int64_t umd = 0;
    std::string name;
};
extern bool (*adapter_ids)(const void* luid, AdapterIds& out);

// Attach/advance the real GPU retirement fence on an OsrContext's D3dGpu (internal to static ASI build).
void set_retirement_fence(void* context, void* d3d12_fence, uint64_t submitted_val);

}  // namespace osr::embed
