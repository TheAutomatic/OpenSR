// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 OpenNR
// onr_asi_test <test dir>: the sample plugin on the fake official host (hooks mode: the Init exports, its feature,
// declines, other features, hand-over on failure and on turning off) and on the fake fork host (stays off, everything
// reaches the host).
#include "onr_asi/ngx.h"

#include <windows.h>

#include <cstdio>
#include <string>

using namespace onr_asi;

namespace {

struct HostCounts {
    int init, create, evaluate, evaluate_c, release, shutdown;
};
struct SampleCounts {
    int created, evaluated, released;
};

int g_fail = 0;
#define CHECK(c)                                                         \
    do {                                                                 \
        if (!(c)) {                                                      \
            printf("  FAIL line %d: %s\n", __LINE__, #c);                \
            ++g_fail;                                                    \
        }                                                                \
    } while (0)

struct Api {
    HMODULE host = nullptr, asi = nullptr;
    ngx::Result (*alloc)(ngx::Parameter**);
    ngx::PfnCreate create;
    ngx::PfnEvaluate evaluate, evaluate_c;
    ngx::PfnRelease release;
    const HostCounts* (*hc)();
    const SampleCounts* (*sc)();
    int (*kind)();
    void (*enable)(bool);
};

bool load(const std::wstring& dir, const char* flavour, Api& a) {
    const std::wstring hp = dir + L"\\" + std::wstring(flavour, flavour + strlen(flavour)) + L"\\fake_host.dll";
    a.host = LoadLibraryW(hp.c_str());
    if (!a.host) return false;
    auto fl = reinterpret_cast<bool (*)(const wchar_t*, unsigned)>(GetProcAddress(a.host, "FakeLoadAsi"));
    // each flavour loads its own copy of the plugin (a module per path: separate state)
    const std::wstring src = dir + L"\\Sample.asi", dst = dir + L"\\" + std::wstring(flavour, flavour + strlen(flavour)) + L"\\plugins";
    CreateDirectoryW(dst.c_str(), nullptr);
    CopyFileW(src.c_str(), (dst + L"\\Sample.asi").c_str(), FALSE);
    if (!fl || !fl((dst + L"\\Sample.asi").c_str(), strcmp(flavour, "fork") == 0 ? 5 : 0)) return false;
    a.asi = GetModuleHandleW((dst + L"\\Sample.asi").c_str());
    a.alloc = reinterpret_cast<decltype(a.alloc)>(GetProcAddress(a.host, "NVSDK_NGX_D3D12_AllocateParameters"));
    a.create = reinterpret_cast<ngx::PfnCreate>(GetProcAddress(a.host, "NVSDK_NGX_D3D12_CreateFeature"));
    a.evaluate = reinterpret_cast<ngx::PfnEvaluate>(GetProcAddress(a.host, "NVSDK_NGX_D3D12_EvaluateFeature"));
    a.evaluate_c = reinterpret_cast<ngx::PfnEvaluate>(GetProcAddress(a.host, "NVSDK_NGX_D3D12_EvaluateFeature_C"));
    a.release = reinterpret_cast<ngx::PfnRelease>(GetProcAddress(a.host, "NVSDK_NGX_D3D12_ReleaseFeature"));
    a.hc = reinterpret_cast<decltype(a.hc)>(GetProcAddress(a.host, "FakeCounts"));
    a.sc = reinterpret_cast<decltype(a.sc)>(GetProcAddress(a.asi, "SampleCounts"));
    a.kind = reinterpret_cast<decltype(a.kind)>(GetProcAddress(a.asi, "SampleHostKind"));
    a.enable = reinterpret_cast<decltype(a.enable)>(GetProcAddress(a.asi, "SampleEnable"));
    return a.alloc && a.create && a.evaluate && a.evaluate_c && a.release && a.hc && a.sc && a.kind && a.enable;
}

// Each D3D12 Init export, called as the game does: the host gets the version and the info as passed, and the plugin
// keeps the info's feature path (a hook with the arguments swapped reads the version as the info pointer and crashes).
void inits(const Api& a) {
    struct Seen {
        int version;
        const ngx::FeatureCommonInfo* info;
    };
    auto seen = reinterpret_cast<const Seen* (*)()>(GetProcAddress(a.host, "FakeInitSeen"));
    auto paths = reinterpret_cast<int (*)()>(GetProcAddress(a.asi, "SampleFeaturePaths"));
    if (!seen || !paths) {
        printf("  FAIL: FakeInitSeen / SampleFeaturePaths\n");
        ++g_fail;
        return;
    }
    const wchar_t* path = L"C:\\features";
    const ngx::FeatureCommonInfo ci{{&path, 1}, nullptr};
    int n = paths();
    auto after = [&](const char* name, ngx::Result r, bool with_info = true) {
        const ngx::FeatureCommonInfo* info = with_info ? &ci : nullptr;
        const bool ok = r == ngx::kSuccess && seen()->version == 0x15 && seen()->info == info && paths() == (info ? ++n : n);
        printf("  %s: %s\n", name, ok ? "ok" : "FAIL");
        g_fail += !ok;
    };
    auto get = [&](const char* name) { return GetProcAddress(a.host, name); };
    after("Init", reinterpret_cast<ngx::PfnInit>(get("NVSDK_NGX_D3D12_Init"))(1, L".", nullptr, 0x15), false);
    after("Init_Ext", reinterpret_cast<ngx::PfnInitExt>(get("NVSDK_NGX_D3D12_Init_Ext"))(1, L".", nullptr, 0x15, &ci));
    after("Init_with_ProjectID",
          reinterpret_cast<ngx::PfnInitProject>(get("NVSDK_NGX_D3D12_Init_with_ProjectID"))("p", 0, "1", L".", nullptr, &ci, 0x15));
    after("Init_ProjectID",
          reinterpret_cast<ngx::PfnInitProjectId>(get("NVSDK_NGX_D3D12_Init_ProjectID"))("p", 0, "1", L".", nullptr, 0x15, &ci));
}

void official(const std::wstring& dir) {
    printf("official host (hooks mode)\n");
    Api a{};
    if (!load(dir, "official", a)) {
        printf("  FAIL: load\n");
        ++g_fail;
        return;
    }
    CHECK(a.kind() == 2);   // HostKind::Official
    inits(a);
    const HostCounts& h = *a.hc();
    const SampleCounts& s = *a.sc();
    ngx::Parameter* p = nullptr;
    a.alloc(&p);

    // another feature: the host's
    ngx::Handle* rr = nullptr;
    CHECK(a.create(nullptr, ngx::kRayReconstruction, p, &rr) == ngx::kSuccess && rr && rr->Id < 0x1000);
    CHECK(h.create == 1);
    CHECK(a.evaluate(nullptr, rr, p, nullptr) == ngx::kSuccess && h.evaluate == 1);
    CHECK(a.release(rr) == ngx::kSuccess && h.release == 1);

    // the mod's feature, declined: the host creates it
    ngx::Handle* d = nullptr;
    p->Set("Accept", 0u);
    CHECK(a.create(nullptr, ngx::kSuperSampling, p, &d) == ngx::kSuccess && d && d->Id < 0x1000);
    CHECK(h.create == 2 && s.created == 0);
    CHECK(a.release(d) == ngx::kSuccess && h.release == 2);

    // accepted: the mod's handle, evaluated by the mod through both evaluate exports
    ngx::Handle* m = nullptr;
    p->Set("Accept", 1u);
    CHECK(a.create(nullptr, ngx::kSuperSampling, p, &m) == ngx::kSuccess && m && m->Id >= 0x4F530000u);
    CHECK(h.create == 2 && s.created == 1);
    CHECK(a.evaluate(nullptr, m, p, nullptr) == ngx::kSuccess);
    CHECK(a.evaluate_c(nullptr, m, p, nullptr) == ngx::kSuccess);
    CHECK(s.evaluated == 2 && h.evaluate == 1 && h.evaluate_c == 0);

    // a failed frame: handed to the host under the same handle, which stays the host's
    p->Set("Fail", 1u);
    CHECK(a.evaluate(nullptr, m, p, nullptr) == ngx::kSuccess);
    CHECK(h.create == 3 && h.evaluate == 2 && s.released == 1);
    p->Set("Fail", 0u);
    CHECK(a.evaluate_c(nullptr, m, p, nullptr) == ngx::kSuccess);
    CHECK(h.evaluate_c == 1 && s.evaluated == 2);
    CHECK(a.release(m) == ngx::kSuccess && h.release == 3);

    // turned off: new features go to the host; a running one is handed over at its next frame
    a.enable(false);
    ngx::Handle* off = nullptr;
    CHECK(a.create(nullptr, ngx::kSuperSampling, p, &off) == ngx::kSuccess && off && off->Id < 0x1000 && h.create == 4);
    CHECK(a.release(off) == ngx::kSuccess);
    a.enable(true);
    ngx::Handle* on = nullptr;
    CHECK(a.create(nullptr, ngx::kSuperSampling, p, &on) == ngx::kSuccess && on && on->Id >= 0x4F530000u && s.created == 2);
    a.enable(false);
    CHECK(a.evaluate(nullptr, on, p, nullptr) == ngx::kSuccess && h.create == 5 && s.released == 2);
    // turned back on: taken back from the host at the next frame
    a.enable(true);
    const int rel = h.release;
    CHECK(a.evaluate(nullptr, on, p, nullptr) == ngx::kSuccess && s.created == 3 && h.release == rel + 1 && s.evaluated == 3);
    CHECK(a.release(on) == ngx::kSuccess && s.released == 3);

    // an unknown handle id in the mod's range is the host's business
    ngx::Handle fake{0x4F53FFFFu};
    CHECK(a.evaluate(nullptr, &fake, p, nullptr) == ngx::kFeatureNotFound);

    // Shutdown1 passes the remaining count pointer through to the host
    unsigned int left = 0;
    auto shutdown1 = reinterpret_cast<ngx::PfnShutdown1>(GetProcAddress(a.host, "NVSDK_NGX_D3D12_Shutdown1"));
    CHECK(shutdown1 && shutdown1(nullptr, &left) == ngx::kSuccess && left == 1);
}

void fork(const std::wstring& dir) {
    printf("fork host (plugin stays off)\n");
    Api a{};
    if (!load(dir, "fork", a)) {
        printf("  FAIL: load\n");
        ++g_fail;
        return;
    }
    CHECK(a.kind() == 1);   // HostKind::OurFork
    const HostCounts& h = *a.hc();
    ngx::Parameter* p = nullptr;
    a.alloc(&p);
    p->Set("Accept", 1u);
    ngx::Handle* m = nullptr;
    CHECK(a.create(nullptr, ngx::kSuperSampling, p, &m) == ngx::kSuccess && m && m->Id < 0x1000 && h.create == 1);
    CHECK(a.evaluate(nullptr, m, p, nullptr) == ngx::kSuccess && h.evaluate == 1 && a.sc()->evaluated == 0);
    CHECK(a.release(m) == ngx::kSuccess && h.release == 1);
}

}  // namespace

int wmain(int argc, wchar_t** argv) {
    if (argc < 2) {
        printf("usage: onr_asi_test <test dir>\n");
        return 2;
    }
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX);   // a missing DLL fails the test, no dialog
    official(argv[1]);
    fork(argv[1]);
    printf(g_fail ? "%d checks failed\n" : "all checks passed\n", g_fail);
    return g_fail ? 1 : 0;
}
