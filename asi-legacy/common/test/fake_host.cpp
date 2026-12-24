// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 OpenNR
// A stand-in for OptiScaler: exports the D3D12 NGX entry points (counting what reaches them), a parameter block, and
// loads an ASI the way OptiScaler does (LoadLibrary, InitializeASI, OptiPluginInit from inside this module).
#include "onr_asi/ngx.h"

#include <windows.h>

#include <map>
#include <string>

using namespace onr_asi;

namespace {

struct Params final : ngx::Parameter {
    std::map<std::string, unsigned long long> u;
    std::map<std::string, float> f;
    std::map<std::string, void*> p;
    void Set(const char* n, unsigned long long v) override { u[n] = v; }
    void Set(const char* n, float v) override { f[n] = v; }
    void Set(const char* n, double v) override { f[n] = float(v); }
    void Set(const char* n, unsigned int v) override { u[n] = v; }
    void Set(const char* n, int v) override { u[n] = (unsigned long long) (long long) v; }
    void Set(const char* n, ID3D11Resource* v) override { p[n] = v; }
    void Set(const char* n, ID3D12Resource* v) override { p[n] = v; }
    void Set(const char* n, void* v) override { p[n] = v; }
    template <class T>
    ngx::Result get_u(const char* n, T* v) const {
        auto it = u.find(n);
        if (it == u.end()) return ngx::kFail;
        *v = T(it->second);
        return ngx::kSuccess;
    }
    ngx::Result Get(const char* n, unsigned long long* v) const override { return get_u(n, v); }
    ngx::Result Get(const char* n, float* v) const override {
        auto it = f.find(n);
        if (it == f.end()) return ngx::kFail;
        *v = it->second;
        return ngx::kSuccess;
    }
    ngx::Result Get(const char* n, double* v) const override {
        float x;
        const ngx::Result r = Get(n, &x);
        if (r == ngx::kSuccess) *v = x;
        return r;
    }
    ngx::Result Get(const char* n, unsigned int* v) const override { return get_u(n, v); }
    ngx::Result Get(const char* n, int* v) const override { return get_u(n, v); }
    ngx::Result Get(const char* n, ID3D11Resource** v) const override { return get_p(n, v); }
    ngx::Result Get(const char* n, ID3D12Resource** v) const override { return get_p(n, v); }
    ngx::Result Get(const char* n, void** v) const override { return get_p(n, v); }
    template <class T>
    ngx::Result get_p(const char* n, T** v) const {
        auto it = p.find(n);
        if (it == p.end()) return ngx::kFail;
        *v = static_cast<T*>(it->second);
        return ngx::kSuccess;
    }
    void Reset() override { u.clear(), f.clear(), p.clear(); }
};

struct Counts {
    int init, create, evaluate, evaluate_c, release, shutdown;
};
Counts g_c{};
unsigned g_next = 1;
struct InitSeen {
    int version;
    const ngx::FeatureCommonInfo* info;
};
InitSeen g_seen{};

ngx::Result seen(int version, const ngx::FeatureCommonInfo* info) {
    ++g_c.init;
    g_seen = {version, info};
    return ngx::kSuccess;
}

}  // namespace

#define API extern "C" __declspec(dllexport)

// The four D3D12 Init exports in OptiScaler's argument order (Init has no info, Init_ProjectID has the version before
// the info).
API ngx::Result NVSDK_NGX_D3D12_Init(unsigned long long, const wchar_t*, ID3D12Device*, int ver) {
    return seen(ver, nullptr);
}
API ngx::Result NVSDK_NGX_D3D12_Init_Ext(unsigned long long, const wchar_t*, ID3D12Device*, int ver, const ngx::FeatureCommonInfo* info) {
    return seen(ver, info);
}
API ngx::Result NVSDK_NGX_D3D12_Init_with_ProjectID(const char*, int, const char*, const wchar_t*, ID3D12Device*,
                                                    const ngx::FeatureCommonInfo* info, int ver) {
    return seen(ver, info);
}
API ngx::Result NVSDK_NGX_D3D12_Init_ProjectID(const char*, int, const char*, const wchar_t*, ID3D12Device*, int ver,
                                               const ngx::FeatureCommonInfo* info) {
    return seen(ver, info);
}
API const InitSeen* FakeInitSeen() { return &g_seen; }
API ngx::Result NVSDK_NGX_D3D12_AllocateParameters(ngx::Parameter** out) {
    *out = new Params;
    return ngx::kSuccess;
}
API ngx::Result NVSDK_NGX_D3D12_DestroyParameters(ngx::Parameter* p) {
    delete static_cast<Params*>(p);
    return ngx::kSuccess;
}
API ngx::Result NVSDK_NGX_D3D12_CreateFeature(ID3D12GraphicsCommandList*, int, ngx::Parameter*, ngx::Handle** out) {
    ++g_c.create;
    *out = new ngx::Handle{g_next++};
    return ngx::kSuccess;
}
API ngx::Result NVSDK_NGX_D3D12_EvaluateFeature(ID3D12GraphicsCommandList*, const ngx::Handle* h, ngx::Parameter*, void*) {
    ++g_c.evaluate;
    return h && h->Id < 0x1000 ? ngx::kSuccess : ngx::kFeatureNotFound;
}
API ngx::Result NVSDK_NGX_D3D12_EvaluateFeature_C(ID3D12GraphicsCommandList*, const ngx::Handle* h, ngx::Parameter*, void*) {
    ++g_c.evaluate_c;
    return h && h->Id < 0x1000 ? ngx::kSuccess : ngx::kFeatureNotFound;
}
API ngx::Result NVSDK_NGX_D3D12_ReleaseFeature(ngx::Handle* h) {
    ++g_c.release;
    if (!h || h->Id >= 0x1000) return ngx::kFeatureNotFound;
    delete h;
    return ngx::kSuccess;
}
API ngx::Result NVSDK_NGX_D3D12_Shutdown1(ID3D12Device*, unsigned int* remaining) {
    ++g_c.shutdown;
    if (remaining) *remaining = 1;
    return ngx::kSuccess;
}

API const Counts* FakeCounts() { return &g_c; }

// As OptiScaler: LoadLibrary, InitializeASI, then OptiPluginInit with an API block whose first two fields are size and
// version (the rest is never touched by the shell).
API bool FakeLoadAsi(const wchar_t* path, unsigned api_version) {
    HMODULE m = LoadLibraryW(path);
    if (!m) return false;
    if (auto init = reinterpret_cast<void (*)()>(GetProcAddress(m, "InitializeASI"))) init();
    if (auto pi = reinterpret_cast<bool (*)(const void*, void*)>(GetProcAddress(m, "OptiPluginInit")); pi && api_version) {
        static uint32_t api[2];
        api[0] = 8, api[1] = api_version;
        pi(api, nullptr);
    }
    return true;
}
