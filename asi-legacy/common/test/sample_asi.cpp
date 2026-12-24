// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 OpenNR
// The smallest mod on the shell: takes feature 1 when the parameter "Accept" is 1, fails a frame when "Fail" is 1.
#include "onr_asi/asi.h"
#include "onr_asi/ngx_hooks.h"

namespace {

struct Counts {
    int created, evaluated, released;
};
Counts g_c{};

void* create(ID3D12GraphicsCommandList*, onr_asi::ngx::Parameter* p, std::string& why) {
    unsigned accept = 0;
    onr_asi::ngx::get_uint(p, "Accept", accept);
    if (accept != 1) {
        why = "Accept is not 1";
        return nullptr;
    }
    ++g_c.created;
    return new int(0);
}

bool evaluate(void* ctx, ID3D12GraphicsCommandList*, onr_asi::ngx::Parameter* p, std::string& why) {
    unsigned fail = 0;
    onr_asi::ngx::get_uint(p, "Fail", fail);
    if (fail == 1) {
        why = "Fail is 1";
        return false;
    }
    ++*static_cast<int*>(ctx);
    ++g_c.evaluated;
    return true;
}

void release(void* ctx) {
    ++g_c.released;
    delete static_cast<int*>(ctx);
}

bool start(const onr_asi::Host& host) {
    if (host.kind == onr_asi::HostKind::OurFork) {
        onr_asi::log("our fork: staying off");
        return false;
    }
    return onr_asi::install_ngx_d3d12(host.module, {1, 0x4F530000u, create, evaluate, release});
}

const onr_asi::Mod g_mod{"Sample", "test", "[General]\r\nEnabled=true\r\n", start};

}  // namespace

ONR_ASI_ENTRY(g_mod)

extern "C" __declspec(dllexport) const Counts* SampleCounts() { return &g_c; }
extern "C" __declspec(dllexport) int SampleHostKind() { return int(onr_asi::host().kind); }
extern "C" __declspec(dllexport) void SampleEnable(bool on) { onr_asi::set_enabled(on); }
extern "C" __declspec(dllexport) int SampleFeaturePaths() { return int(onr_asi::ngx_init().feature_paths.size()); }
