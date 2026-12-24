// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 OpenNR
#include "onr_asi/ngx_hooks.h"

#include "onr_asi/asi.h"
#include "onr_asi/overlay.h"

#include <d3d12.h>

#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <set>

namespace onr_asi {
namespace ngx {

bool get_uint(const Parameter* p, const char* key, unsigned int& v) {
    unsigned int x = 0;
    if (p->Get(key, &x) != kSuccess) {
        int i = 0;   // some games set sizes as int
        if (p->Get(key, &i) != kSuccess) return false;
        x = unsigned(i);
    }
    v = x;
    return true;
}

bool get_int(const Parameter* p, const char* key, int& v) {
    int x = 0;
    if (p->Get(key, &x) != kSuccess) {
        unsigned int u = 0;
        if (p->Get(key, &u) != kSuccess) return false;
        x = int(u);
    }
    v = x;
    return true;
}

bool get_float(const Parameter* p, const char* key, float& v) {
    float x = 0;
    if (p->Get(key, &x) != kSuccess) return false;
    v = x;
    return true;
}

ID3D12Resource* get_d3d12(const Parameter* p, const char* key) {
    void* v = nullptr;
    if (p->Get(key, &v) == kSuccess && v) return static_cast<ID3D12Resource*>(v);
    ID3D12Resource* r = nullptr;
    if (p->Get(key, &r) == kSuccess) return r;
    return nullptr;
}

}  // namespace ngx

namespace {

struct Entry {
    ngx::Handle* handle = nullptr;      // given to the game
    void* ctx = nullptr;                // the mod's context, null once handed over
    ngx::Handle* host_handle = nullptr; // the host's feature after a hand-over
    bool host_failed = false;           // the host could not take it either
    bool mod_failed = false;            // handed over on a failure: never taken back
};

NgxFeature g_f{};
std::mutex g_m;
std::map<unsigned int, std::unique_ptr<Entry>> g_entries;   // by handle id
std::set<ngx::Handle*> g_shut;   // handles of features gone with a Shutdown, kept until the game releases them
unsigned int g_next = 0;
std::atomic<bool> g_on{true};
NgxInit g_init;
NgxStats g_stats;

ngx::PfnInit o_init = nullptr;
ngx::PfnInitExt o_init_ext = nullptr;
ngx::PfnInitProject o_init_project = nullptr;
ngx::PfnInitProjectId o_init_project2 = nullptr;
ngx::PfnCreate o_create = nullptr;
ngx::PfnEvaluate o_evaluate = nullptr, o_evaluate_c = nullptr;
ngx::PfnRelease o_release = nullptr;
ngx::PfnShutdown o_shutdown = nullptr;
ngx::PfnShutdown1 o_shutdown1 = nullptr;

const char* host_does() { return mod().host_does ? mod().host_does : "OptiScaler takes over"; }

void note_init(const wchar_t* data_path, ID3D12Device* device, const ngx::FeatureCommonInfo* info) {
    if (device) ui::attach(device);   // the sidebar can open from here on, before the game asks for the feature
    std::lock_guard<std::mutex> l(g_m);
    if (data_path) g_init.app_data_path = data_path;
    if (device) g_init.device = device;
    if (info && info->PathListInfo.Path)
        for (unsigned i = 0; i < info->PathListInfo.Length && i < 64; ++i)
            if (const wchar_t* p = info->PathListInfo.Path[i]) g_init.feature_paths.emplace_back(p);
}

ngx::Result __cdecl hk_init(unsigned long long app, const wchar_t* path, ID3D12Device* dev, int ver) {
    note_init(path, dev, nullptr);
    return o_init(app, path, dev, ver);
}

ngx::Result __cdecl hk_init_ext(unsigned long long app, const wchar_t* path, ID3D12Device* dev, int ver, const ngx::FeatureCommonInfo* info) {
    note_init(path, dev, info);
    return o_init_ext(app, path, dev, ver, info);
}

ngx::Result __cdecl hk_init_project(const char* id, int engine, const char* ev, const wchar_t* path, ID3D12Device* dev,
                                    const ngx::FeatureCommonInfo* info, int ver) {
    note_init(path, dev, info);
    g_init.engine = engine;
    return o_init_project(id, engine, ev, path, dev, info, ver);
}

// OptiScaler's own Init_ProjectID export passes the SDK version before the feature info (Init_with_ProjectID is the
// other way around), so it needs a signature of its own.
ngx::Result __cdecl hk_init_project2(const char* id, int engine, const char* ev, const wchar_t* path, ID3D12Device* dev,
                                     int ver, const ngx::FeatureCommonInfo* info) {
    note_init(path, dev, info);
    g_init.engine = engine;
    return o_init_project2(id, engine, ev, path, dev, ver, info);
}

ngx::Result __cdecl hk_create(ID3D12GraphicsCommandList* list, int feature, ngx::Parameter* params, ngx::Handle** out) {
    if (feature != g_f.feature || !params || !out) {
        ++g_stats.passed;
        return o_create(list, feature, params, out);
    }
    {   // the on-screen box needs the game's device once
        ID3D12Device* dev = nullptr;
        if (list) list->GetDevice(IID_PPV_ARGS(&dev));
        if (!dev && (dev = ngx_init().device) != nullptr) dev->AddRef();
        if (dev) ui::attach(dev), dev->Release();
    }
    if (!g_on) {
        ++g_stats.declined;
        log("feature %d: turned off, the host creates it", feature);
        return o_create(list, feature, params, out);
    }
    std::string why;
    void* ctx = nullptr;
    try {
        ctx = g_f.create(list, params, why);
    } catch (...) {
        why = "exception in create";
    }
    if (!ctx) {
        ++g_stats.declined;
        log("feature %d: the host creates it (%s)", feature, why.c_str());
        static std::string last;
        if (why != last) ui::notify("not used, %s: %s", host_does(), why.c_str()), last = why;
        return o_create(list, feature, params, out);
    }
    auto e = std::make_unique<Entry>();
    std::lock_guard<std::mutex> l(g_m);
    e->handle = new ngx::Handle{g_f.handle_base + g_next++};
    e->ctx = ctx;
    *out = e->handle;
    log("feature %d: created, handle 0x%08X", feature, e->handle->Id);
    g_entries[e->handle->Id] = std::move(e);
    ++g_stats.created;
    return ngx::kSuccess;
}

Entry* find(const ngx::Handle* h) {
    if (!h) return nullptr;
    std::lock_guard<std::mutex> l(g_m);
    auto it = g_entries.find(h->Id);
    return it == g_entries.end() || it->second->handle != h ? nullptr : it->second.get();
}

// The host's own feature in place of the mod's, made from this frame's parameters (the game keeps the create keys in
// the block it evaluates with). The mod's context goes away.
ngx::Result hand_over(Entry& e, ID3D12GraphicsCommandList* list, ngx::Parameter* params, const char* why) {
    if (e.ctx) {
        g_f.release(e.ctx);
        e.ctx = nullptr;
        ++g_stats.handed_over;
        log("handle 0x%08X: handed to the host (%s)", e.handle->Id, why);
        if (e.mod_failed) ui::notify("handed back to OptiScaler: %s", why);
    }
    if (!e.host_handle && !e.host_failed) {
        const ngx::Result r = o_create(list, g_f.feature, params, &e.host_handle);
        if (ngx::failed(r) || !e.host_handle) {
            e.host_failed = true;
            e.host_handle = nullptr;
            log("handle 0x%08X: the host could not create the feature either (0x%08X)", e.handle->Id, r);
        }
    }
    return e.host_handle ? ngx::kSuccess : ngx::kFail;
}

ngx::Result evaluate(ngx::PfnEvaluate orig, ID3D12GraphicsCommandList* list, const ngx::Handle* h, ngx::Parameter* params, void* cb) {
    Entry* e = find(h);
    if (!e) return orig(list, h, params, cb);
    if (g_f.toggle_key && key_pressed(g_f.toggle_key)) {
        set_enabled(!g_on);
        if (g_on) ui::notify("on (%s)", key_name(g_f.toggle_key).c_str());
        else ui::notify("off, %s (%s turns it back on)", host_does(), key_name(g_f.toggle_key).c_str());
    }
    if (!e->ctx && g_on && !e->mod_failed) {   // turned back on: the mod takes its feature back
        std::string why;
        void* ctx = nullptr;
        try {
            ctx = g_f.create(list, params, why);
        } catch (...) {
            why = "exception in create";
        }
        if (ctx) {
            if (e->host_handle) o_release(e->host_handle);
            e->host_handle = nullptr, e->host_failed = false, e->ctx = ctx;
            log("handle 0x%08X: taken back from the host", e->handle->Id);
        } else {
            e->mod_failed = true;
            log("handle 0x%08X: stays with the host (%s)", e->handle->Id, why.c_str());
        }
    }
    std::string why = "turned off";
    if (e->ctx && g_on) {
        bool ok = false;
        try {
            ok = g_f.evaluate(e->ctx, list, params, why);
        } catch (...) {
            why = "exception in evaluate";
        }
        if (ok) {
            ++g_stats.evaluated;
            return ngx::kSuccess;
        }
        e->mod_failed = true;
    }
    if (ngx::failed(hand_over(*e, list, params, why.c_str()))) return ngx::kFail;
    return orig(list, e->host_handle, params, cb);
}

ngx::Result __cdecl hk_evaluate(ID3D12GraphicsCommandList* list, const ngx::Handle* h, ngx::Parameter* params, void* cb) {
    return evaluate(o_evaluate, list, h, params, cb);
}

ngx::Result __cdecl hk_evaluate_c(ID3D12GraphicsCommandList* list, const ngx::Handle* h, ngx::Parameter* params, void* cb) {
    return evaluate(o_evaluate_c, list, h, params, cb);
}

ngx::Result __cdecl hk_release(ngx::Handle* h) {
    std::unique_ptr<Entry> e;
    {
        std::lock_guard<std::mutex> l(g_m);
        if (g_shut.erase(h)) {   // released after the Shutdown: nothing of it is left on either side
            delete h;
            return ngx::kSuccess;
        }
        auto it = h ? g_entries.find(h->Id) : g_entries.end();
        if (it != g_entries.end() && it->second->handle == h) {
            e = std::move(it->second);
            g_entries.erase(it);
        }
    }
    if (!e) return o_release(h);
    if (e->ctx) g_f.release(e->ctx);
    if (e->host_handle) o_release(e->host_handle);
    log("handle 0x%08X: released", h->Id);
    delete e->handle;
    return ngx::kSuccess;
}

void release_all() {
    std::map<unsigned int, std::unique_ptr<Entry>> all;
    {
        std::lock_guard<std::mutex> l(g_m);
        all.swap(g_entries);
        for (auto& [id, e] : all) g_shut.insert(e->handle);   // the game may still release it
    }
    for (auto& [id, e] : all)
        if (e->ctx) g_f.release(e->ctx);   // host features go with the host's own shutdown
}

ngx::Result __cdecl hk_shutdown() {
    release_all();
    return o_shutdown();
}

ngx::Result __cdecl hk_shutdown1(ID3D12Device* dev, unsigned int* remaining) {
    release_all();
    return o_shutdown1(dev, remaining);
}

template <class T, class D>
bool hook(HMODULE m, const char* name, D detour, T& original) {
    return hook_export(m, name, reinterpret_cast<void*>(detour), reinterpret_cast<void**>(&original));
}

}  // namespace

bool install_ngx_d3d12(HMODULE host, const NgxFeature& f) {
    g_f = f;
    // required: the feature's own path
    if (!hook(host, "NVSDK_NGX_D3D12_CreateFeature", hk_create, o_create) ||
        !hook(host, "NVSDK_NGX_D3D12_EvaluateFeature", hk_evaluate, o_evaluate) ||
        !hook(host, "NVSDK_NGX_D3D12_ReleaseFeature", hk_release, o_release))
        return false;
    // optional: the C evaluate most games call through the SDK helpers, Init for the paths, Shutdown
    hook(host, "NVSDK_NGX_D3D12_EvaluateFeature_C", hk_evaluate_c, o_evaluate_c);
    hook(host, "NVSDK_NGX_D3D12_Init", hk_init, o_init);
    hook(host, "NVSDK_NGX_D3D12_Init_Ext", hk_init_ext, o_init_ext);
    hook(host, "NVSDK_NGX_D3D12_Init_with_ProjectID", hk_init_project, o_init_project);
    hook(host, "NVSDK_NGX_D3D12_Init_ProjectID", hk_init_project2, o_init_project2);
    hook(host, "NVSDK_NGX_D3D12_Shutdown", hk_shutdown, o_shutdown);
    hook(host, "NVSDK_NGX_D3D12_Shutdown1", hk_shutdown1, o_shutdown1);
    log("NGX D3D12 hooks installed for feature %d", f.feature);
    return true;
}

NgxInit ngx_init() {
    std::lock_guard<std::mutex> l(g_m);
    return g_init;
}

void set_enabled(bool on) {
    if (g_on.exchange(on) != on) log("turned %s", on ? "on" : "off");
}

bool enabled() { return g_on; }

NgxStats ngx_stats() { return g_stats; }

}  // namespace onr_asi
