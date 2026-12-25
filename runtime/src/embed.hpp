// SPDX-License-Identifier: GPL-3.0-or-later
// Settings for a host that links the runtime in (the OpenSR.asi build). OpenSrRuntime.dll never sets them.
#pragma once
#include <cstdint>
#include <filesystem>
#include <string>

namespace osr::embed {

// Folder holding opensr\ (kernels) and the default opensr.log; empty: the runtime module's folder.
extern std::filesystem::path root;
// Kernel folder chosen by the host (opensr-amd.asi: <host>\opensr-amd\shaders); empty: <root>\opensr-amd\shaders when it
// holds the kernels, else <root>\opensr.
extern std::filesystem::path data_dir;

// The adapter's identity without DXGI (OptiScaler reports another vendor through DXGI to the game's process). The
// fields DXGI_ADAPTER_DESC1 / CheckInterfaceSupport give; false when unknown (then DXGI is asked).
struct AdapterIds {
    uint32_t vendor = 0, device = 0, subsys = 0, revision = 0;
    int64_t umd = 0;
    std::string name;
};
extern bool (*adapter_ids)(const void* luid, AdapterIds& out);

// The fence the host's queue signals after each submission that used this context (opensr-amd.asi hooks
// ExecuteCommandLists). Accepted and ignored: the runtime retires its per-frame resources by its own bind count.
void set_retirement_fence(void* context, void* d3d12_fence, uint64_t submitted_val);

}  // namespace osr::embed
