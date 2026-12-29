// SPDX-License-Identifier: GPL-3.0-or-later
// Unit tests for Stage A P0/P1 fixes:
// 1. UTF-8 wide path handling (CP_UTF8 -> WCHAR + GetFileAttributesExW on non-ASCII/Chinese directory)
// 2. vkc.cpp elf_mach() "\x7fELF" validation
// 3. patch_elf() and elf_threads() truncated/malformed ELF bounds checks
// 4. DllSections PE header & section table bounds checks
// 5. create_carrier_root_signature() on live D3D12 device
// 6. MinGW <-> MSVC NVSDK_NGX_ParameterVtbl 17-slot ABI dispatch
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>

#include "aco_pal.hpp"
#include "dll_map.hpp"
#include "gpu.hpp"
#include "osr_lang.hpp"
#include "osr_ngx_abi.hpp"
#include "path_u8.hpp"
#include "stack_guard.hpp"
#include "unreal_states.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check_cond(bool ok, const char* what) {
    if (ok) {
        std::printf("[PASS] %s\n", what);
    } else {
        std::fprintf(stderr, "[FAIL] %s\n", what);
        ++g_fail;
    }
}

void test_utf8_paths() {
    namespace fs = std::filesystem;
    // UTF-8 Chinese path: "测试_中文_opensr"
    const std::string sub_u8 = "\xe6\xb5\x8b\xe8\xaf\x95_\xe4\xb8\xad\xe6\x96\x87_opensr";
    const fs::path base = fs::temp_directory_path() / osr::u8::path(sub_u8);
    std::error_code ec;
    fs::remove_all(base, ec);
    fs::create_directories(base, ec);
    const fs::path file = base / osr::u8::path("\xe6\xa0\xb8\xe5\xbf\x83.spv");
    const std::string file_u8 = osr::u8::text(file);

    FILE* f = osr::u8::fopen(file_u8, "wb");
    check_cond(f != nullptr, "osr::u8::fopen creates non-ASCII UTF-8 file");
    if (f) {
        const char payload[12] = "OpenSR_UTF8";
        std::fwrite(payload, 1, sizeof(payload), f);
        std::fclose(f);
    }

    WIN32_FILE_ATTRIBUTE_DATA fa{};
    const BOOL ok = osr::u8::attributes_ex(file_u8, &fa);
    check_cond(ok && fa.nFileSizeLow == 12, "osr::u8::attributes_ex (GetFileAttributesExW) reads non-ASCII UTF-8 file");

    const std::string roundtrip = osr::u8::narrow(osr::u8::wide(file_u8));
    check_cond(roundtrip == file_u8, "osr::u8::wide/narrow UTF-8 roundtrip lossless");

    fs::remove_all(base, ec);
}

void test_elf_mach_and_bounds() {
    // 1. Space-ELF bug must be rejected
    std::vector<uint8_t> bad_space(64, 0);
    std::memcpy(bad_space.data(), " ELF", 4);
    bad_space[4] = 2;
    bad_space[18] = 224;
    bad_space[48] = 0x4e;
    check_cond(osr::elf_mach(bad_space) == 0, "elf_mach rejects ' ELF' (old bug)");

    // 2. Valid \x7fELF AMDGPU gfx1201 (0x4e) must be accepted
    std::vector<uint8_t> good = bad_space;
    good[0] = 0x7f;
    check_cond(osr::elf_mach(good) == 0x4e, "elf_mach accepts \\x7fELF AMDGPU gfx1201 (0x4e)");

    // 3. Truncated ELF (<64 bytes)
    std::vector<uint8_t> tiny = {0x7f, 'E', 'L', 'F'};
    check_cond(osr::elf_mach(tiny) == 0, "elf_mach rejects truncated ELF");

    // 4. patch_elf on truncated spill_threshold must throw, not crash
    auto expect_throw = [](auto&& fn, const char* name) {
        try {
            fn();
            check_cond(false, name);
        } catch (const std::exception&) {
            check_cond(true, name);
        }
    };
    {
        const char key[] = "\xb0.spill_threshold";
        std::vector<uint8_t> trunc(key, key + 17);
        expect_throw([&] { (void)osr::patch_elf(trunc); }, "patch_elf throws on truncated spill_threshold");
    }
    {
        // spill_threshold=0 with bogus section table offset
        std::vector<uint8_t> bogus(64, 0);
        bogus[0] = 0x7f; bogus[1] = 'E'; bogus[2] = 'L'; bogus[3] = 'F'; bogus[4] = 2;
        uint64_t shoff = 0xFFFFFFFF00000000ull;
        std::memcpy(bogus.data() + 0x28, &shoff, 8);
        uint16_t shsize = 64, shnum = 4, shstr = 1;
        std::memcpy(bogus.data() + 0x3a, &shsize, 2);
        std::memcpy(bogus.data() + 0x3c, &shnum, 2);
        std::memcpy(bogus.data() + 0x3e, &shstr, 2);
        const char key[] = "\xb0.spill_threshold\x00";
        bogus.insert(bogus.end(), key, key + 18);
        expect_throw([&] { (void)osr::patch_elf(bogus); }, "patch_elf throws on out-of-bounds shoff");
    }
    {
        const char key[] = "\xb7.threadgroup_dimensions\x93\xcd\x01";
        std::vector<uint8_t> trunc(key, key + sizeof(key) - 1);
        uint32_t t[3] = {};
        expect_throw([&] { osr::elf_threads(trunc, t); }, "elf_threads throws on truncated uint16 encoding");
    }
}

void test_pe_bounds() {
    auto expect_throw = [](auto&& fn, const char* name) {
        try {
            fn();
            check_cond(false, name);
        } catch (const std::exception&) {
            check_cond(true, name);
        }
    };
    std::vector<uint8_t> non_mz(128, 0);
    expect_throw([&] { osr::DllSections s(non_mz); }, "DllSections rejects non-MZ header");

    std::vector<uint8_t> bad_pe(128, 0);
    bad_pe[0] = 'M'; bad_pe[1] = 'Z';
    uint32_t pe_off = 0xFFFFFFF0u;
    std::memcpy(bad_pe.data() + 0x3c, &pe_off, 4);
    expect_throw([&] { osr::DllSections s(bad_pe); }, "DllSections rejects overflow e_lfanew");

    // Valid MZ+PE with overflow section count
    std::vector<uint8_t> bad_nsec(256, 0);
    bad_nsec[0] = 'M'; bad_nsec[1] = 'Z';
    uint32_t pe = 0x40;
    std::memcpy(bad_nsec.data() + 0x3c, &pe, 4);
    bad_nsec[pe] = 'P'; bad_nsec[pe + 1] = 'E';
    uint16_t nsec = 5000;
    std::memcpy(bad_nsec.data() + pe + 6, &nsec, 2);
    expect_throw([&] { osr::DllSections s(bad_nsec); }, "DllSections rejects out-of-bounds nsec");
}

void test_carrier_root_sig() {
    ID3D12RootSignature* rs = nullptr;
    std::string err;
    check_cond(!osr::create_carrier_root_signature(nullptr, osr::kRootDwords, &rs, &err) && rs == nullptr,
               "create_carrier_root_signature rejects null device");

    IDXGIFactory4* fac = nullptr;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&fac))) || !fac) {
        check_cond(false, "CreateDXGIFactory2 for carrier root signature test");
        return;
    }
    IDXGIAdapter1* ad = nullptr;
    for (UINT i = 0; fac->EnumAdapters1(i, &ad) == S_OK; ++i) {
        DXGI_ADAPTER_DESC1 d{};
        ad->GetDesc1(&d);
        if (!(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) break;
        ad->Release();
        ad = nullptr;
    }
    fac->Release();
    if (!ad) {
        check_cond(false, "no hardware adapter for carrier root signature test");
        return;
    }
    ID3D12Device* dev = nullptr;
    HRESULT hr = D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev));
    ad->Release();
    if (FAILED(hr) || !dev) {
        check_cond(false, "D3D12CreateDevice for carrier root signature test");
        return;
    }

    check_cond(!osr::create_carrier_root_signature(dev, 0, &rs, &err) && rs == nullptr,
               "create_carrier_root_signature rejects 0 dwords");

    const bool ok = osr::create_carrier_root_signature(dev, osr::kRootDwords, &rs, &err);
    check_cond(ok && rs != nullptr, "create_carrier_root_signature succeeds on live D3D12 device");
    if (rs) rs->Release();

    const std::string sinfo = osr::session_info(dev);
    check_cond(sinfo.find("driver ") != std::string::npos || sinfo.find("VRAM ") != std::string::npos,
               "session_info resolves CreateDXGIFactory2 dynamically");
    const LUID luid = dev->GetAdapterLuid();
    const osr::AdapterInfo ainfo = osr::adapter_info(&luid, L"");
    check_cond(ainfo.ok && !ainfo.name.empty(), "adapter_info resolves CreateDXGIFactory2 dynamically");
    dev->Release();
}

// Mock MSVC-layout NVSDK_NGX_Parameter to verify all 17 vtable slots
struct MockParam {
    const NVSDK_NGX_ParameterVtbl* vtbl;
    std::map<std::string, uint64_t> u64s;
    std::map<std::string, float> flts;
    std::map<std::string, void*> ptrs;
    int resets = 0;
};

static void OSR_NGX_MSABI mp_set_vp(NVSDK_NGX_Parameter* p, const char* k, void* v) { reinterpret_cast<MockParam*>(p)->ptrs[k] = v; }
static void OSR_NGX_MSABI mp_set_d12(NVSDK_NGX_Parameter* p, const char* k, ID3D12Resource* v) { reinterpret_cast<MockParam*>(p)->ptrs[k] = v; }
static void OSR_NGX_MSABI mp_set_d11(NVSDK_NGX_Parameter* p, const char* k, ID3D11Resource* v) { reinterpret_cast<MockParam*>(p)->ptrs[k] = v; }
static void OSR_NGX_MSABI mp_set_i(NVSDK_NGX_Parameter* p, const char* k, int v) { reinterpret_cast<MockParam*>(p)->u64s[k] = uint64_t(int64_t(v)); }
static void OSR_NGX_MSABI mp_set_u(NVSDK_NGX_Parameter* p, const char* k, unsigned int v) { reinterpret_cast<MockParam*>(p)->u64s[k] = v; }
static void OSR_NGX_MSABI mp_set_d(NVSDK_NGX_Parameter* p, const char* k, double v) { reinterpret_cast<MockParam*>(p)->flts[k] = float(v); }
static void OSR_NGX_MSABI mp_set_f(NVSDK_NGX_Parameter* p, const char* k, float v) { reinterpret_cast<MockParam*>(p)->flts[k] = v; }
static void OSR_NGX_MSABI mp_set_ull(NVSDK_NGX_Parameter* p, const char* k, unsigned long long v) { reinterpret_cast<MockParam*>(p)->u64s[k] = v; }

static NVSDK_NGX_Result OSR_NGX_MSABI mp_get_vp(const NVSDK_NGX_Parameter* p, const char* k, void** v) {
    auto* m = reinterpret_cast<const MockParam*>(p);
    auto it = m->ptrs.find(k);
    if (it == m->ptrs.end()) return NVSDK_NGX_Result_Fail;
    *v = it->second;
    return NVSDK_NGX_Result_Success;
}
static NVSDK_NGX_Result OSR_NGX_MSABI mp_get_d12(const NVSDK_NGX_Parameter* p, const char* k, ID3D12Resource** v) {
    void* vp = nullptr;
    if (mp_get_vp(p, k, &vp) != NVSDK_NGX_Result_Success) return NVSDK_NGX_Result_Fail;
    *v = static_cast<ID3D12Resource*>(vp);
    return NVSDK_NGX_Result_Success;
}
static NVSDK_NGX_Result OSR_NGX_MSABI mp_get_d11(const NVSDK_NGX_Parameter* p, const char* k, ID3D11Resource** v) {
    void* vp = nullptr;
    if (mp_get_vp(p, k, &vp) != NVSDK_NGX_Result_Success) return NVSDK_NGX_Result_Fail;
    *v = static_cast<ID3D11Resource*>(vp);
    return NVSDK_NGX_Result_Success;
}
static NVSDK_NGX_Result OSR_NGX_MSABI mp_get_i(const NVSDK_NGX_Parameter* p, const char* k, int* v) {
    auto* m = reinterpret_cast<const MockParam*>(p);
    auto it = m->u64s.find(k);
    if (it == m->u64s.end()) return NVSDK_NGX_Result_Fail;
    *v = int(it->second);
    return NVSDK_NGX_Result_Success;
}
static NVSDK_NGX_Result OSR_NGX_MSABI mp_get_u(const NVSDK_NGX_Parameter* p, const char* k, unsigned int* v) {
    auto* m = reinterpret_cast<const MockParam*>(p);
    auto it = m->u64s.find(k);
    if (it == m->u64s.end()) return NVSDK_NGX_Result_Fail;
    *v = static_cast<unsigned int>(it->second);
    return NVSDK_NGX_Result_Success;
}
static NVSDK_NGX_Result OSR_NGX_MSABI mp_get_d(const NVSDK_NGX_Parameter* p, const char* k, double* v) {
    auto* m = reinterpret_cast<const MockParam*>(p);
    auto it = m->flts.find(k);
    if (it == m->flts.end()) return NVSDK_NGX_Result_Fail;
    *v = it->second;
    return NVSDK_NGX_Result_Success;
}
static NVSDK_NGX_Result OSR_NGX_MSABI mp_get_f(const NVSDK_NGX_Parameter* p, const char* k, float* v) {
    auto* m = reinterpret_cast<const MockParam*>(p);
    auto it = m->flts.find(k);
    if (it == m->flts.end()) return NVSDK_NGX_Result_Fail;
    *v = it->second;
    return NVSDK_NGX_Result_Success;
}
static NVSDK_NGX_Result OSR_NGX_MSABI mp_get_ull(const NVSDK_NGX_Parameter* p, const char* k, unsigned long long* v) {
    auto* m = reinterpret_cast<const MockParam*>(p);
    auto it = m->u64s.find(k);
    if (it == m->u64s.end()) return NVSDK_NGX_Result_Fail;
    *v = it->second;
    return NVSDK_NGX_Result_Success;
}
static void OSR_NGX_MSABI mp_reset(NVSDK_NGX_Parameter* p) { ++reinterpret_cast<MockParam*>(p)->resets; }

void test_ngx_vtable_abi() {
    static const NVSDK_NGX_ParameterVtbl kVtbl = {
        mp_set_vp, mp_set_d12, mp_set_d11, mp_set_i, mp_set_u, mp_set_d, mp_set_f, mp_set_ull,
        mp_get_vp, mp_get_d12, mp_get_d11, mp_get_i, mp_get_u, mp_get_d, mp_get_f, mp_get_ull,
        mp_reset
    };
    MockParam mp{};
    mp.vtbl = &kVtbl;
    auto* p = reinterpret_cast<NVSDK_NGX_Parameter*>(&mp);

    p->Set("Width", 1280u);
    p->Set("Height", 720u);
    p->Set("Jitter.Offset.X", 0.25f);
    p->Set("Color", reinterpret_cast<ID3D12Resource*>(uintptr_t(0x12340000)));
    unsigned int w = 0, h = 0;
    float jx = 0.0f;
    check_cond(osr::ngx::get_uint(p, "Width", w) && w == 1280u &&
               osr::ngx::get_uint(p, "Height", h) && h == 720u &&
               osr::ngx::get_float(p, "Jitter.Offset.X", jx) && jx == 0.25f &&
               osr::ngx::get_d3d12(p, "Color") == reinterpret_cast<ID3D12Resource*>(uintptr_t(0x12340000)),
               "NVSDK_NGX_ParameterVtbl 17-slot MSVC ABI dispatch matches");
}

void test_nan_and_env_helpers() {
    // [P2-1] accum_finite_abs_err must NEVER swallow NaN or +/-Inf (unlike std::max(err, NaN))
    float max_e = 0.0f;
    check_cond(osr::accum_finite_abs_err(max_e, 1.0005f, 1.0f) && std::abs(max_e - 0.0005f) < 1e-6f,
               "accum_finite_abs_err accumulates finite error");
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    check_cond(!osr::accum_finite_abs_err(max_e, qnan, 1.0f),
               "accum_finite_abs_err rejects NaN in got");
    check_cond(!osr::accum_finite_abs_err(max_e, 1.0f, qnan),
               "accum_finite_abs_err rejects NaN in ref");
    check_cond(!osr::accum_finite_abs_err(max_e, inf, 1.0f) && !osr::accum_finite_abs_err(max_e, -inf, 1.0f),
               "accum_finite_abs_err rejects +/-Inf");

    // [P3] half_to_float must decode FP16 NaN (0x7e00) and +/-Inf (0x7c00/0xfc00) as non-finite
    //      and fail accum_finite_abs_err() directly (plus preserve normals & subnormals)
    check_cond(osr::half_to_float(0x3c00u) == 1.0f && osr::half_to_float(0xbc00u) == -1.0f &&
               osr::half_to_float(0x0000u) == 0.0f && osr::half_to_float(0x0001u) == std::ldexp(1.0f, -24),
               "half_to_float decodes normal, zero, and subnormal values");
    const float h_nan = osr::half_to_float(0x7e00u);
    const float h_pinf = osr::half_to_float(0x7c00u);
    const float h_ninf = osr::half_to_float(0xfc00u);
    check_cond(std::isnan(h_nan) && !osr::accum_finite_abs_err(max_e, h_nan, 1.0f),
               "half_to_float(0x7e00) decodes to NaN and fails accum_finite_abs_err");
    check_cond(std::isinf(h_pinf) && h_pinf > 0.0f && !osr::accum_finite_abs_err(max_e, h_pinf, 1.0f),
               "half_to_float(0x7c00) decodes to +Inf and fails accum_finite_abs_err");
    check_cond(std::isinf(h_ninf) && h_ninf < 0.0f && !osr::accum_finite_abs_err(max_e, h_ninf, 1.0f),
               "half_to_float(0xfc00) decodes to -Inf and fails accum_finite_abs_err");

    // [P2-2] env_flag_on uses Win32 GetEnvironmentVariableA as single source of truth
    //        (never falls back to stale CRT getenv() after SetEnvironmentVariableA(k, nullptr))
    const char* kVar = "OSR_TEST_BOOL_FLAG_UNIT";
    SetEnvironmentVariableA(kVar, nullptr);
    _putenv_s(kVar, "");
    check_cond(!osr::env_flag_on(kVar), "env_flag_on false when unset/empty");
    _putenv_s(kVar, "0");
    check_cond(!osr::env_flag_on(kVar), "env_flag_on false for _putenv_s(\"0\")");
    _putenv_s(kVar, "1");
    check_cond(osr::env_flag_on(kVar), "env_flag_on true for _putenv_s(\"1\")");
    // Delete via Win32 API ONLY (CRT getenv() still holds stale "1") -> must return false!
    SetEnvironmentVariableA(kVar, nullptr);
    check_cond(!osr::env_flag_on(kVar), "env_flag_on false after Win32-only delete (ignores stale CRT getenv)");
    SetEnvironmentVariableA(kVar, "0");
    check_cond(!osr::env_flag_on(kVar), "env_flag_on false for SetEnvironmentVariableA(\"0\")");
    SetEnvironmentVariableA(kVar, "true");
    check_cond(osr::env_flag_on(kVar), "env_flag_on true for SetEnvironmentVariableA(\"true\")");
    SetEnvironmentVariableA(kVar, nullptr);
    _putenv_s(kVar, "");
}

void test_i18n_lang() {
    namespace fs = std::filesystem;
    const fs::path base = fs::temp_directory_path() / L"opensr_i18n_unit_test";
    std::error_code ec;
    fs::remove_all(base, ec);
    fs::create_directories(base, ec);
    const std::string dir_u8 = osr::u8::text(base);

    // Create English.txt (must be skipped by list_files) and zh-CN.txt (with 1 intentional printf mismatch)
    if (FILE* f = osr::u8::fopen(dir_u8 + "\\English.txt", "wb")) {
        const char* en = "msgid \"@language\"\nmsgstr \"English\"\n";
        std::fwrite(en, 1, std::strlen(en), f);
        std::fclose(f);
    }
    if (FILE* f = osr::u8::fopen(dir_u8 + "\\zh-CN.txt", "wb")) {
        const char* zh =
            "msgid \"@language\"\nmsgstr \"\xe7\xae\x80\xe4\xbd\x93\xe4\xb8\xad\xe6\x96\x87\"\n\n"
            "msgid \"@font\"\nmsgstr \"fonts/NotoSansCJKsc-Regular.ttf\"\n\n"
            "msgid \"Status\"\nmsgstr \"\xe7\x8a\xb6\xe6\x80\x81\"\n\n"
            "msgid \"Weights: %s\"\nmsgstr \"\xe6\x9d\x83\xe9\x87\x8d\xef\xbc\x9a%s\"\n\n"
            "msgid \"Bad: %s\"\nmsgstr \"\xe9\x94\x99\xe8\xaf\xaf\xef\xbc\x9a%d\"\n";
        std::fwrite(zh, 1, std::strlen(zh), f);
        std::fclose(f);
    }

    const auto listed = osr::lang::list_files(dir_u8);
    check_cond(listed.size() == 1 && listed[0].first == "zh-CN" &&
               listed[0].second == "\xe7\xae\x80\xe4\xbd\x93\xe4\xb8\xad\xe6\x96\x87",
               "osr::lang::list_files discovers zh-CN and skips English.txt");

    check_cond(osr::lang::resolve_language(dir_u8, "en").empty() &&
               osr::lang::resolve_language(dir_u8, "zh-CN") == "zh-CN",
               "osr::lang::resolve_language handles explicit en and stem");

    osr::lang::suspended() = false;
    check_cond(osr::lang::load(dir_u8, "zh-CN"), "osr::lang::load succeeds on synthetic zh-CN.txt");
    const auto& t = osr::lang::table();
    const bool has_cjk = std::any_of(t.code_points.begin(), t.code_points.end(),
                                     [](unsigned cp) { return cp > 0x00FFu; });
    check_cond(t.entries == 2 && t.rejected == 1 && t.font == "fonts/NotoSansCJKsc-Regular.ttf" && has_cjk,
               "osr::lang::load validates printf specifiers, reads @font, and detects non-Latin codepoints");
    check_cond(std::strcmp(osr::lang::tr("Status"), "\xe7\x8a\xb6\xe6\x80\x81") == 0 &&
               std::strcmp(osr::lang::tr("Bad: %s"), "Bad: %s") == 0,
               "osr::lang::tr returns translated string and keeps rejected printf string in English");

    osr::lang::suspended() = true;
    check_cond(std::strcmp(osr::lang::tr("Status"), "Status") == 0,
               "osr::lang::suspended() safely falls back to English");
    osr::lang::suspended() = false;

    // If real staged opensr-amd\lang folder sits next to this exe, verify all 4 real catalogs load with 0 rejected!
    const fs::path exe_dir = fs::path(osr::u8::module_file_w(nullptr)).parent_path();
    const fs::path staged_lang = exe_dir / L"opensr-amd" / L"lang";
    if (fs::is_directory(staged_lang, ec)) {
        const std::string sl_u8 = osr::u8::text(staged_lang);
        for (const char* stem : {"zh-CN", "ja", "ko", "pt-BR"}) {
            const bool loaded = osr::lang::load(sl_u8, stem);
            const auto& rt = osr::lang::table();
            const bool non_lat = std::any_of(rt.code_points.begin(), rt.code_points.end(),
                                             [](unsigned cp) { return cp > 0x00FFu; });
            const bool expect_nl = std::strcmp(stem, "pt-BR") != 0;
            const std::string label = std::string("staged catalog ") + stem + ".txt loads cleanly (0 rejected)";
            check_cond(loaded && rt.entries > 30 && rt.rejected == 0 && !rt.display.empty() && non_lat == expect_nl,
                       label.c_str());
        }
    }

    (void)osr::lang::load("", "");
    fs::remove_all(base, ec);
}

void test_aco_record_wave() {
    auto make_rec = [](uint32_t ws, uint32_t wg) {
        osr::aco::Bytes b(100, 0);
        std::memcpy(b.data(), "OSRACO01", 8);
        const uint32_t code = 0xbf810000u;  // s_endpgm
        std::memcpy(b.data() + 96, &code, 4);
        const uint64_t ch = osr::aco::hash(b.data() + 96, 4);
        osr::aco::write<uint64_t>(b, 16, ch);
        osr::aco::write<uint32_t>(b, 36, 4);   // exec
        osr::aco::write<uint32_t>(b, 40, wg);  // wg
        osr::aco::write<int32_t>(b, 56, -1);   // set0 absent
        osr::aco::write<int32_t>(b, 60, -1);   // push absent
        osr::aco::write<int32_t>(b, 64, -1);   // grid absent
        osr::aco::write<uint32_t>(b, 72, 4);   // sz
        osr::aco::write<uint32_t>(b, 76, 0x4e);  // gfx1201
        osr::aco::write<uint32_t>(b, 84, ws);  // wave size
        return b;
    };
    auto expect_throw = [](const osr::aco::Bytes& b, const char* name) {
        try {
            (void)osr::aco::Record::parse(b);
            check_cond(false, name);
        } catch (const std::runtime_error&) {
            check_cond(true, name);
        }
    };

    const auto r0 = osr::aco::Record::parse(make_rec(0, 64));
    check_cond(r0.wave == 32 && r0.wg == 64, "aco::Record::parse maps legacy wave=0 to 32");

    const auto r64 = osr::aco::Record::parse(make_rec(64, 256));
    check_cond(r64.wave == 64 && r64.wg == 256, "aco::Record::parse accepts wave=64 with wg=256");

    expect_throw(make_rec(16, 64), "aco::Record::parse rejects invalid wave=16");
    expect_throw(make_rec(64, 32), "aco::Record::parse rejects wave=64 when wg % wave != 0");

    auto bad80 = make_rec(64, 64);
    bad80[80] = 1;
    expect_throw(bad80, "aco::Record::parse rejects non-zero reserved byte 80");

    auto bad88 = make_rec(64, 64);
    bad88[88] = 1;
    expect_throw(bad88, "aco::Record::parse rejects non-zero reserved byte 88");
}

osr::aco::Bytes make_synthetic_pal_elf(uint32_t mach, uint32_t wave, uint32_t wg_x, uint32_t wg_y, uint32_t wg_z) {
    using namespace osr::aco;
    auto push_val_str = [](const char* s) {
        Value v;
        v.kind = Value::String;
        v.s = s;
        return v;
    };
    auto make_arr = [](std::initializer_list<uint64_t> xs) {
        Value v;
        v.kind = Value::Array;
        for (uint64_t x : xs) v.items.emplace_back(x);
        return v;
    };

    Value cs;
    cs.kind = Value::Map;
    cs.set(".wavefront_size", Value(wave));
    cs.set(".entry_point_symbol", push_val_str("_amdgpu_cs_main"));
    cs.set(".threadgroup_dimensions", make_arr({wg_x, wg_y, wg_z}));
    Value reg_map;
    reg_map.kind = Value::Array;
    reg_map.items.emplace_back(0x10000000u);
    for (int i = 1; i < 32; ++i) reg_map.items.emplace_back(0xffffffffu);
    cs.set(".user_data_reg_map", std::move(reg_map));
    cs.set(".user_sgprs", Value(1));
    cs.set(".sgpr_count", Value(16));
    cs.set(".vgpr_count", Value(16));
    cs.set(".lds_size", Value(0));
    cs.set(".float_mode", Value(192));
    cs.set(".wgp_mode", Value::boolean(false));
    cs.set(".mem_ordered", Value::boolean(true));
    cs.set(".image_op", Value::boolean(false));
    cs.set(".forward_progress", Value::boolean(false));
    cs.set(".scratch_en", Value::boolean(false));
    cs.set(".scratch_memory_size", Value(0));

    Value stages;
    stages.kind = Value::Map;
    stages.set(".cs", std::move(cs));

    Value cr;
    cr.kind = Value::Map;
    cr.set(".tgid_x_en", Value::boolean(true));
    cr.set(".tgid_y_en", Value::boolean(true));
    cr.set(".tgid_z_en", Value::boolean(false));
    cr.set(".tg_size_en", Value::boolean(false));
    cr.set(".tidig_comp_cnt", Value(1));
    cr.set(".x_interleave", Value(4));
    cr.set(".y_interleave", Value(4));

    Value pipe;
    pipe.kind = Value::Map;
    pipe.set(".api", push_val_str("Vulkan"));
    pipe.set(".type", push_val_str("Cs"));
    pipe.set(".user_data_limit", Value(10));
    pipe.set(".spill_threshold", Value(65535));
    pipe.set(".hardware_stages", std::move(stages));
    pipe.set(".compute_registers", std::move(cr));

    Value pipes;
    pipes.kind = Value::Array;
    pipes.items.push_back(std::move(pipe));

    Value meta;
    meta.kind = Value::Map;
    meta.set("amdpal.version", make_arr({3, 6}));
    meta.set("amdpal.pipelines", std::move(pipes));

    Bytes md;
    encode(md, meta);
    Bytes note;
    const Bytes owner = {'A', 'M', 'D', 'G', 'P', 'U', 0};
    word(note, uint32_t(owner.size()));
    word(note, uint32_t(md.size()));
    word(note, 32u);
    note.insert(note.end(), owner.begin(), owner.end());
    while (note.size() % 4) note.push_back(0);
    note.insert(note.end(), md.begin(), md.end());
    while (note.size() % 4) note.push_back(0);

    Bytes text(256, 0);
    write<uint32_t>(text, 0, 0xbfb00000u);  // s_endpgm
    for (size_t i = 4; i < text.size(); i += 4) write<uint32_t>(text, i, 0xbf9f0000u);

    // String tables: .strtab (symbols) and .shstrtab (section names)
    Bytes strtab = {0};
    const uint32_t sym_name_off = uint32_t(strtab.size());
    const char* cs_name = "_amdgpu_cs_main";
    strtab.insert(strtab.end(), cs_name, cs_name + std::strlen(cs_name) + 1);

    // .symtab: null sym (24 B) + _amdgpu_cs_main (24 B, STT_FUNC=2, shndx=1 (.text))
    Bytes symtab(48, 0);
    write<uint32_t>(symtab, 24 + 0, sym_name_off);
    symtab[24 + 4] = 0x12;  // STB_GLOBAL | STT_FUNC
    write<uint16_t>(symtab, 24 + 6, 1);  // .text section index
    write<uint64_t>(symtab, 24 + 8, 0);  // st_value
    write<uint64_t>(symtab, 24 + 16, 4); // st_size

    Bytes shstrtab = {0};
    auto add_shname = [&](const char* s) -> uint32_t {
        const uint32_t off = uint32_t(shstrtab.size());
        shstrtab.insert(shstrtab.end(), s, s + std::strlen(s) + 1);
        return off;
    };
    const uint32_t n_text = add_shname(".text");
    const uint32_t n_note = add_shname(".note");
    const uint32_t n_sym = add_shname(".symtab");
    const uint32_t n_str = add_shname(".strtab");
    const uint32_t n_shstr = add_shname(".shstrtab");

    std::vector<Section> secs(6);
    std::vector<Bytes> data(6);
    std::memset(&secs[0], 0, sizeof(Section));
    secs[1] = {n_text, 1, 6, 0, 0, 0, 0, 0, 256, 0}; data[1] = std::move(text);
    secs[2] = {n_note, 7, 0, 0, 0, 0, 0, 0, 4, 0};   data[2] = std::move(note);
    secs[3] = {n_sym, 2, 0, 0, 0, 0, 4, 1, 8, 24};   data[3] = std::move(symtab);
    secs[4] = {n_str, 3, 0, 0, 0, 0, 0, 0, 1, 0};    data[4] = std::move(strtab);
    secs[5] = {n_shstr, 3, 0, 0, 0, 0, 0, 0, 1, 0};  data[5] = std::move(shstrtab);

    Bytes out(64, 0);
    std::memcpy(out.data(), "\x7f" "ELF", 4);
    out[4] = 2; out[5] = 1; out[6] = 1; out[7] = 65;  // ELFCLASS64, LSB, ELFOSABI_AMDGPU_PAL
    write<uint16_t>(out, 16, 1);    // ET_REL
    write<uint16_t>(out, 18, 224);  // EM_AMDGPU
    write<uint32_t>(out, 20, 1);
    write<uint32_t>(out, 48, mach);
    write<uint16_t>(out, 52, 64);
    write<uint16_t>(out, 58, 64);
    write<uint16_t>(out, 60, uint16_t(secs.size()));
    write<uint16_t>(out, 62, 5);    // .shstrtab
    for (size_t i = 1; i < secs.size(); ++i) {
        const size_t align = std::max<uint64_t>(secs[i].align, 1);
        out.resize((out.size() + align - 1) & ~(align - 1));
        secs[i].offset = out.size();
        secs[i].size = data[i].size();
        out.insert(out.end(), data[i].begin(), data[i].end());
    }
    out.resize((out.size() + 7) & ~size_t(7));
    write<uint64_t>(out, 40, uint64_t(out.size()));
    for (const auto& s : secs) {
        const size_t p = out.size();
        out.resize(p + 64);
        write(out, p, s);
    }
    return out;
}

osr::aco::Value extract_pal_meta(const osr::aco::Bytes& elf_bytes) {
    using namespace osr::aco;
    Elf e(elf_bytes);
    const Bytes& src = e.data[e.find(".note")];
    size_t pos = 0;
    while (pos < src.size()) {
        const uint32_t ns = read<uint32_t>(src, pos);
        const uint32_t ds = read<uint32_t>(src, pos + 4);
        const uint32_t type = read<uint32_t>(src, pos + 8);
        pos += 12 + ((uint64_t(ns) + 3) & ~uint64_t(3));
        const size_t desc = pos;
        pos += (uint64_t(ds) + 3) & ~uint64_t(3);
        if (type == 32) return unpack(Bytes(src.begin() + desc, src.begin() + desc + ds));
    }
    throw std::runtime_error("no PAL metadata note");
}

void test_aco_template_splice() {
    using namespace osr::aco;
    auto make_rec_raw = [](uint32_t mach, uint32_t ws, uint32_t wg, uint32_t rsrc1, uint32_t rsrc2,
                           uint32_t shared, uint32_t push_bytes, uint32_t user, int set0, int push,
                           const std::vector<std::pair<int, int>>& inlines) {
        Bytes code(8, 0);
        write<uint32_t>(code, 0, 0xbfb00000u);  // s_endpgm
        write<uint32_t>(code, 4, 0xbf9f0000u);  // s_code_end
        Bytes b(96 + 8 * inlines.size() + code.size(), 0);
        std::memcpy(b.data(), "OSRACO01", 8);
        write<uint64_t>(b, 8, 0x123456789abcdef0ull);
        write<uint64_t>(b, 16, hash(code.data(), code.size()));
        write<uint32_t>(b, 24, rsrc1);
        write<uint32_t>(b, 28, rsrc2);
        write<uint32_t>(b, 32, 0);
        write<uint32_t>(b, 36, 4);
        write<uint32_t>(b, 40, wg);
        write<uint32_t>(b, 44, shared);
        write<uint32_t>(b, 48, push_bytes);
        write<uint32_t>(b, 52, user);
        write<int32_t>(b, 56, set0);
        write<int32_t>(b, 60, push);
        write<int32_t>(b, 64, -1);
        write<uint32_t>(b, 68, uint32_t(inlines.size()));
        write<uint32_t>(b, 72, uint32_t(code.size()));
        write<uint32_t>(b, 76, mach);
        write<uint32_t>(b, 84, ws);
        for (size_t i = 0; i < inlines.size(); ++i) {
            write<int32_t>(b, 96 + 8 * i, inlines[i].first);
            write<int32_t>(b, 100 + 8 * i, inlines[i].second);
        }
        std::memcpy(b.data() + 96 + 8 * inlines.size(), code.data(), code.size());
        return Record::parse(b);
    };

    // 1. Wave32 [16,16,1] template hosting a 1D [32,1,1] spilled-push kernel with LDS
    const Bytes tmpl32 = make_synthetic_pal_elf(0x4e, 32, 16, 16, 1);
    const uint32_t rsrc1_32 = (7u) | (192u << 12) | (1u << 26);  // 64 VGPRs (8*8), fp16_ovfl=1, wgp=0
    const uint32_t rsrc2_32 = (1u << 1) | (1u << 7) | (16u << 15);  // 1 user SGPR (push ptr), tgid_x, 8192B LDS
    const Record rec32 = make_rec_raw(0x4e, 32, 32, rsrc1_32, rsrc2_32, 4096, 64, 1, -1, 0, {});
    const Bytes spliced32 = splice(tmpl32, rec32, {32, 1, 1});
    const Value meta32 = extract_pal_meta(spliced32);
    const Value& p32 = meta32.at("amdpal.pipelines").items[0];
    const Value& cs32 = p32.at(".hardware_stages").at(".cs");
    const Value& cr32 = p32.at(".compute_registers");
    const auto& dims32 = cs32.at(".threadgroup_dimensions").items;
    check_cond(dims32.size() == 3 && dims32[0].number() == 32 && dims32[1].number() == 1 && dims32[2].number() == 1,
               "aco::splice rewrites .threadgroup_dimensions from [16,16,1] template to [32,1,1]");
    check_cond(p32.at(".spill_threshold").number() == kPushBase &&
                   cs32.at(".shader_spill_threshold").number() == kPushBase &&
                   p32.at(".user_data_limit").number() == kUserDataLimit &&
                   cs32.at(".sgpr_count").number() == 106 &&
                   cs32.at(".vgpr_count").number() == 64 &&
                   cs32.at(".lds_size").number() == 8192 &&
                   cr32.at(".x_interleave").number() == 0 &&
                   cr32.at(".y_interleave").number() == 0,
               "aco::splice updates spill_threshold, shader_spill_threshold, sgpr_count, vgpr_count, lds_size, and interleave");

    // 2. Wave64 [16,16,1] template hosting a wave64 views kernel with WGP=1
    const Bytes tmpl64 = make_synthetic_pal_elf(0x48, 64, 16, 16, 1);
    const uint32_t rsrc1_64 = (14u) | (192u << 12) | (1u << 29);  // 60 VGPRs (15*4), wgp=1
    const uint32_t rsrc2_64 = (3u << 1) | (1u << 7) | (1u << 8);  // 3 user SGPRs (set0 + 2 inline)
    const Record rec64 = make_rec_raw(0x48, 64, 256, rsrc1_64, rsrc2_64, 0, 16, 3, 0, -1, {{1, 0}, {2, 1}});
    const Bytes spliced64 = splice(tmpl64, rec64, {16, 16, 1});
    const Value meta64 = extract_pal_meta(spliced64);
    const Value& p64 = meta64.at("amdpal.pipelines").items[0];
    const Value& cs64 = p64.at(".hardware_stages").at(".cs");
    check_cond(cs64.at(".wavefront_size").number() == 64 &&
                   cs64.at(".vgpr_count").number() == 60 &&
                   cs64.at(".user_data_reg_map").items[1].number() == kDescriptorSlot &&
                   cs64.at(".image_op").raw == Bytes{0xc3} &&
                   cs64.at(".wgp_mode").raw == Bytes{0xc3} &&
                   p64.at(".spill_threshold").number() == 65535 &&
                   cs64.at(".shader_spill_threshold").number() == 65535,
               "aco::splice handles gfx1200 wave64 views kernel with VGPR granularity 4 and set0=65");

    // 3. Negative tests: mismatched workgroup product, zero dimension, wave mismatch
    auto expect_throw = [](auto&& fn, const char* name) {
        try {
            fn();
            check_cond(false, name);
        } catch (const std::exception&) {
            check_cond(true, name);
        }
    };
    expect_throw([&] { (void)splice(tmpl32, rec32, {16, 16, 1}); },
                 "aco::splice rejects workgroup dimensions whose product differs from record.wg");
    expect_throw([&] { (void)splice(tmpl32, rec32, {32, 0, 1}); },
                 "aco::splice rejects zero workgroup dimension");
    expect_throw([&] { (void)splice(tmpl32, rec64, {16, 16, 1}); },
                 "aco::splice rejects wave64 record into wave32 template");
}

void test_live_rdna4_pure_aco() {
    namespace fs = std::filesystem;
    const char* req_env = std::getenv("OSR_TEST_REQUIRE_LIVE_ACO");
    const bool require_live = req_env && std::strcmp(req_env, "1") == 0;
    const fs::path exe_dir = fs::path(osr::u8::module_file_w(nullptr)).parent_path();
    fs::path shaders_dir = exe_dir / L"opensr-amd" / L"shaders";
    std::error_code ec;
    if (!fs::is_regular_file(shaders_dir / L"osr_pack.spv", ec)) {
        shaders_dir = exe_dir / L"stage" / L"opensr-amd" / L"shaders";
    }
    const fs::path pack_spv = shaders_dir / L"osr_pack.spv";
    if (!fs::is_regular_file(pack_spv, ec)) {
        if (require_live) check_cond(false, "live Pure-ACO: missing staged opensr-amd/shaders");
        else std::printf("[SKIP] live RDNA4 Pure-ACO test (no staged opensr-amd/shaders beside exe or stage/)\n");
        return;
    }

    IDXGIFactory4* fac = nullptr;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&fac))) || !fac) {
        check_cond(false, "live Pure-ACO: CreateDXGIFactory2");
        return;
    }
    const fs::path tmp_cache = fs::temp_directory_path() / L"opensr_unit_aco_cold_cache";

    // Clear any ambient overrides: default discovery MUST find opensr-amd/aco/<target>/manifest.msgpack on Pure-ACO builds.
    SetEnvironmentVariableA("OSR_ACO", nullptr);
    SetEnvironmentVariableA("OSR_ACO_DIR", nullptr);
    SetEnvironmentVariableA("OSR_ACO_TARGET", nullptr);

    ID3D12Device* dev = nullptr;
    std::unique_ptr<osr::VkCompiler> vkc;
    std::unique_ptr<osr::D3dGpu> gpu;
    bool any_amd = false;
    bool found_rdna4 = false;
    std::string err;
    IDXGIAdapter1* ad = nullptr;
    for (UINT i = 0; fac->EnumAdapters1(i, &ad) == S_OK; ++i) {
        DXGI_ADAPTER_DESC1 d{};
        ad->GetDesc1(&d);
        if ((d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) || d.VendorId != 0x1002u) {
            ad->Release();
            ad = nullptr;
            continue;
        }
        any_amd = true;
        ID3D12Device* cand_dev = nullptr;
        const HRESULT hr = D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&cand_dev));
        ad->Release();
        ad = nullptr;
        if (FAILED(hr) || !cand_dev) continue;

        fs::remove_all(tmp_cache, ec);
        fs::create_directories(tmp_cache, ec);
        vkc.reset();
        gpu = std::make_unique<osr::D3dGpu>();
        if (!gpu->init(cand_dev, &vkc, tmp_cache.wstring(), err) || !gpu->amd_ext()) {
            gpu.reset();
            vkc.reset();
            cand_dev->Release();
            continue;
        }
        uint32_t cand_mach = 0;
        try {
            cand_mach = osr::elf_mach(gpu->elf_of(osr::u8::text(pack_spv), 32));
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  skipping AMD adapter %u (%ls): %s\n", i, d.Description, e.what());
        }
        if (osr::aco::is_gfx12(cand_mach)) {
            dev = cand_dev;
            found_rdna4 = true;
            break;
        }
        gpu.reset();
        vkc.reset();
        cand_dev->Release();
    }
    fac->Release();
    if (!found_rdna4) {
        fs::remove_all(tmp_cache, ec);
        if (require_live) {
            check_cond(false, any_amd ? "live RDNA4 test: no RDNA4 AMD hardware adapter found"
                                      : "live RDNA4 test: no AMD hardware adapter found");
        } else {
            std::printf("[SKIP] live RDNA4 test (%s)\n",
                        any_amd ? "no RDNA4 AMD hardware adapter" : "no AMD hardware adapter");
        }
        return;
    }
    check_cond(true, "live RDNA4 test: D3dGpu::init with AMD extension on RDNA4");

    std::string view_why;
    check_cond(gpu->init_views(view_why), "live RDNA4 test: D3dGpu::init_views succeeds");

    // Load 6 diverse kernels spanning all 3 layouts (bda/views/tex), wave32 & wave64, and multiple workgroup shapes.
    struct Case { const wchar_t* file; uint32_t sub; };
    const Case cases[] = {
        {L"osr_pack.spv", 32},
        {L"osr_ingest.spv", 32},
        {L"osr_vcheck_v.spv", 32},
        {L"rrl_blk64_0mf8txfe8.spv", 32},
        {L"rrl_post3_b0xp_tv.spv", 64},
        {L"hl_output_p_tv.spv", 64},
    };
#ifdef OPENSR_PURE_ACO
    bool all_aco = true;
    for (const Case& c : cases) {
        const fs::path sp = shaders_dir / c.file;
        try {
            osr::Kernel k = gpu->load(osr::u8::text(sp), c.sub);
            const bool is_aco = k.pso != nullptr && k.aco && k.compiler.rfind("ACO ", 0) == 0;
            if (!is_aco) {
                std::fprintf(stderr, "  expected ACO for %ls, got aco=%d compiler='%s'\n", c.file, int(k.aco), k.compiler.c_str());
                all_aco = false;
            }
            gpu->destroy(k);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  failed loading %ls: %s\n", c.file, e.what());
            all_aco = false;
        }
    }
    check_cond(all_aco, "live Pure-ACO: all 6 diverse kernels loaded via default aco/<target>/manifest.msgpack");
    // Cold cache must compile at most the 2 template ELFs (osr_pack wave32 + wave64): ZERO per-shader LLPC compiles!
    check_cond(gpu->cache_misses() <= 2,
               "live Pure-ACO: <= 2 LLPC template compiles (osr_pack w32+w64 only, ZERO per-shader LLPC compile)");

    // Real 64 KiB fiber + forced CreateThread failure on live D3dGpu::load(): must execute load_impl once with 0 recursion!
    if (void* main_fiber = ConvertThreadToFiber(nullptr)) {
        struct LoadFallbackState {
            void* main_fiber = nullptr;
            osr::D3dGpu* gpu = nullptr;
            std::string spv;
            size_t fiber_hr = 0;
            bool ok = false;
            static VOID WINAPI entry(LPVOID p) {
                auto* s = static_cast<LoadFallbackState*>(p);
                s->fiber_hr = osr::current_stack_headroom();
                osr::detail::force_thread_fail().store(true, std::memory_order_release);
                try {
                    osr::Kernel k = s->gpu->load(s->spv, 32);
                    s->ok = (k.pso != nullptr && k.aco);
                    s->gpu->destroy(k);
                } catch (...) {
                    s->ok = false;
                }
                osr::detail::force_thread_fail().store(false, std::memory_order_release);
                SwitchToFiber(s->main_fiber);
            }
        } lfs{main_fiber, gpu.get(), osr::u8::text(shaders_dir / L"osr_pack.spv")};
        if (void* small_fiber = CreateFiberEx(16u * 1024u, 64u * 1024u, 0, &LoadFallbackState::entry, &lfs)) {
            SwitchToFiber(small_fiber);
            DeleteFiber(small_fiber);
            check_cond(lfs.fiber_hr < 512u * 1024u && lfs.ok,
                       "live Pure-ACO: D3dGpu::load on 64 KiB fiber with CreateThread failure runs inline once (0 recursion)");
        }
        ConvertFiberToThread();
    }

    // Negative check: missing/corrupt ACO dir must FAIL FAST (NO silent LLPC fallback on RDNA4!)
    const fs::path empty_aco = tmp_cache / L"empty_aco";
    fs::create_directories(empty_aco, ec);
    SetEnvironmentVariableA("OSR_ACO_DIR", osr::u8::text(empty_aco).c_str());
    bool threw_on_missing = false;
    try {
        osr::Kernel k = gpu->load(osr::u8::text(shaders_dir / L"rrl_blk64_0mf8txfe8.spv"), 32);
        gpu->destroy(k);
    } catch (const std::exception&) {
        threw_on_missing = true;
    }
    SetEnvironmentVariableA("OSR_ACO_DIR", nullptr);
    check_cond(threw_on_missing, "live Pure-ACO: missing manifest fails fast (NO silent LLPC fallback)");

    // Opt-in A/B switch check: OSR_ACO=0 must select LLPC explicitly.
    SetEnvironmentVariableA("OSR_ACO", "0");
    bool llpc_opt_in = false;
    try {
        osr::Kernel k = gpu->load(osr::u8::text(pack_spv), 32);
        llpc_opt_in = (k.pso != nullptr && !k.aco && k.compiler.find("LLPC (OSR_ACO=0)") != std::string::npos);
        gpu->destroy(k);
    } catch (const std::exception&) {
        llpc_opt_in = false;
    }
    SetEnvironmentVariableA("OSR_ACO", nullptr);
    check_cond(llpc_opt_in, "live Pure-ACO: explicit OSR_ACO=0 selects LLPC for A/B verification");
#else
    bool all_llpc = true;
    for (const Case& c : cases) {
        const fs::path sp = shaders_dir / c.file;
        try {
            osr::Kernel k = gpu->load(osr::u8::text(sp), c.sub);
            if (!(k.pso != nullptr && !k.aco)) {
                std::fprintf(stderr, "  expected LLPC for %ls, got aco=%d compiler='%s'\n", c.file, int(k.aco), k.compiler.c_str());
                all_llpc = false;
            }
            gpu->destroy(k);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  failed loading %ls: %s\n", c.file, e.what());
            all_llpc = false;
        }
    }
    check_cond(all_llpc, "live non-ACO: all 6 diverse kernels loaded via LLPC with default env");

    SetEnvironmentVariableA("OSR_ACO", "0");
    bool llpc_explicit = false;
    try {
        osr::Kernel k = gpu->load(osr::u8::text(pack_spv), 32);
        llpc_explicit = (k.pso != nullptr && !k.aco);
        gpu->destroy(k);
    } catch (const std::exception&) {
        llpc_explicit = false;
    }
    SetEnvironmentVariableA("OSR_ACO", nullptr);
    check_cond(llpc_explicit, "live non-ACO: explicit OSR_ACO=0 selects LLPC");
#endif

    gpu.reset();
    vkc.reset();
    dev->Release();
    fs::remove_all(tmp_cache, ec);
}

}  // namespace

void test_unreal_states() {
    const wchar_t* both_games[] = {
        L"Returnal-Win64-Shipping.exe",
        L"returnal-wingdk-shipping.exe",
        L"HellbladeGame-Win64-Shipping.exe",
        L"Outriders-Win64-Shipping.exe",
        L"Medium-Win64-Shipping.exe",
        L"Sackboy-Win64-Shipping.exe",
        L"PumpkinJack-Win64-Shipping.exe",
        L"DungeonHaven-Win64-Shipping.exe",
        L"Pal7-Win64-Shipping.exe",
    };
    bool ok = true;
    for (const wchar_t* exe : both_games) {
        if (!osr::unreal::readable(exe, false) || !osr::unreal::readable(exe, true)) ok = false;
    }
    check_cond(ok, "osr::unreal::readable matches all 8 Unreal color+motion whitelist entries");
    check_cond(osr::unreal::readable(L"Avowed-Win64-Shipping.exe", false) &&
                   !osr::unreal::readable(L"Avowed-Win64-Shipping.exe", true) &&
                   osr::unreal::readable(L"avowed-wingdk-shipping.exe", false) &&
                   !osr::unreal::readable(L"avowed-wingdk-shipping.exe", true),
               "osr::unreal::readable treats Avowed as readable color only (motion remains UAV-capable)");
    check_cond(osr::unreal::readable(L"ObserverSystemRedux.exe", false) &&
                   osr::unreal::readable(L"observersystemredux.exe", true),
               "osr::unreal::readable matches ObserverSystemRedux.exe");
    check_cond(!osr::unreal::readable(nullptr, false) &&
                   !osr::unreal::readable(L"SomeGame-Win64-Shipping.exe", false) &&
                   !osr::unreal::readable(L"SomeGame-Win64-Shipping.exe", true) &&
                   !osr::unreal::readable(L"Returnal.exe", false) &&
                   !osr::unreal::readable(L"ObserverSystemRedux-Win64-Shipping.exe", false) &&
                   !osr::unreal::readable(L"ff7rebirth_.exe", false) &&
                   !osr::unreal::readable(L"ff7rebirth_.exe", true),
               "osr::unreal::readable rejects null and non-whitelisted executables (including ff7rebirth_.exe)");
    check_cond(osr::unreal::is_unreal_exe(L"ff7rebirth_.exe") &&
                   osr::unreal::is_unreal_exe(L"FF7REBIRTH_.EXE") &&
                   osr::unreal::is_unreal_exe(L"SomeGame-Win64-Shipping.exe") &&
                   osr::unreal::is_unreal_exe(L"SomeGame-WinGDK-Shipping.exe") &&
                   !osr::unreal::is_unreal_exe(nullptr) &&
                   !osr::unreal::is_unreal_exe(L"Cyberpunk2077.exe") &&
                   !osr::unreal::is_unreal_exe(L"-Win64-Shipping.exe"),
               "osr::unreal::is_unreal_exe matches ff7rebirth_.exe and Unreal shipping suffixes");
    check_cond(osr::unreal::state(nullptr, false) == D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE &&
                   osr::unreal::state(nullptr, true) == D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               "osr::unreal::state returns NON_PIXEL_SHADER_RESOURCE for null resource");

    IDXGIFactory4* fac = nullptr;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&fac))) || !fac) return;
    IDXGIAdapter1* ad = nullptr;
    for (UINT i = 0; fac->EnumAdapters1(i, &ad) == S_OK; ++i) {
        DXGI_ADAPTER_DESC1 d{};
        ad->GetDesc1(&d);
        if (!(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) break;
        ad->Release();
        ad = nullptr;
    }
    fac->Release();
    if (!ad) return;
    ID3D12Device* dev = nullptr;
    const HRESULT hr = D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev));
    ad->Release();
    if (FAILED(hr) || !dev) return;

    auto mk_tex = [&](D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES st) -> ID3D12Resource* {
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, 64, 64, 1, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, {1, 0},
                               D3D12_TEXTURE_LAYOUT_UNKNOWN, fl};
        ID3D12Resource* r = nullptr;
        if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&r)))) return nullptr;
        return r;
    };
    const auto kSrv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    ID3D12Resource* plain = mk_tex(D3D12_RESOURCE_FLAG_NONE, kSrv);
    ID3D12Resource* rt = mk_tex(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET);
    ID3D12Resource* uav = mk_tex(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    check_cond(plain && rt && uav &&
                   osr::unreal::state(plain, false) == kSrv &&
                   osr::unreal::state(plain, true) == kSrv &&
                   osr::unreal::state(rt, false) == D3D12_RESOURCE_STATE_RENDER_TARGET &&
                   osr::unreal::state(rt, true) == kSrv &&
                   osr::unreal::state(uav, false) == kSrv &&
                   osr::unreal::state(uav, true) == D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               "osr::unreal::state enforces ALLOW_RENDER_TARGET / ALLOW_UNORDERED_ACCESS flags");
    if (uav) uav->Release();
    if (rt) rt->Release();
    if (plain) plain->Release();
    dev->Release();
}

void test_stack_guard_and_d3d12_pin() {
    const DWORD main_tid = GetCurrentThreadId();
    const size_t hr = osr::current_stack_headroom();
    check_cond(hr >= 64u * 1024u, "osr::current_stack_headroom reports >= 64 KiB on normal thread");

    // Fast path: runs inline on caller thread when headroom >= min_bytes
    DWORD fast_tid = 0;
    const int fast_val = osr::with_stack_headroom([&] {
        fast_tid = GetCurrentThreadId();
        return 42;
    }, 64u * 1024u);
    check_cond(fast_val == 42 && fast_tid == main_tid, "osr::with_stack_headroom fast path stays on caller thread");

    // Forced slow path: hops to fresh 2 MiB worker thread, preserves return value and exceptions
    DWORD slow_tid = 0;
    size_t worker_hr = 0;
    const int slow_val = osr::with_stack_headroom([&] {
        slow_tid = GetCurrentThreadId();
        worker_hr = osr::current_stack_headroom();
        return 99;
    }, hr + (64u << 20), 2u << 20);
    check_cond(slow_val == 99 && slow_tid != 0 && slow_tid != main_tid && worker_hr >= (1u << 20),
               "osr::with_stack_headroom slow path hops to >= 1 MiB worker thread");

    bool caught = false;
    try {
        osr::with_stack_headroom([] { throw std::runtime_error("fiber_boom"); }, hr + (64u << 20), 2u << 20);
    } catch (const std::runtime_error& e) {
        caught = std::strcmp(e.what(), "fiber_boom") == 0;
    }
    check_cond(caught, "osr::with_stack_headroom propagates C++ exceptions from worker thread");

    // Real 64 KiB Win32 fiber test
    if (void* main_fiber = ConvertThreadToFiber(nullptr)) {
        struct FiberState {
            void* main_fiber = nullptr;
            size_t fiber_hr = 0;
            size_t worker_hr = 0;
            DWORD fiber_tid = 0;
            DWORD worker_tid = 0;
            int val = 0;
            static VOID WINAPI entry(LPVOID p) {
                auto* s = static_cast<FiberState*>(p);
                s->fiber_tid = GetCurrentThreadId();
                s->fiber_hr = osr::current_stack_headroom();
                s->val = osr::with_stack_headroom([&] {
                    s->worker_tid = GetCurrentThreadId();
                    s->worker_hr = osr::current_stack_headroom();
                    return 77;
                });
                SwitchToFiber(s->main_fiber);
            }
        } fs{main_fiber};
        if (void* small_fiber = CreateFiberEx(16u * 1024u, 64u * 1024u, 0, &FiberState::entry, &fs)) {
            SwitchToFiber(small_fiber);
            DeleteFiber(small_fiber);
            check_cond(fs.fiber_hr < 512u * 1024u && fs.val == 77 && fs.worker_tid != fs.fiber_tid &&
                           fs.worker_hr >= (1u << 20),
                       "osr::with_stack_headroom rescues real 64 KiB Win32 fiber onto 2 MiB worker thread");
        }

        // Fault-injection: forced CreateThread failure on 64 KiB fiber executes fn inline exactly once (0 recursion)
        struct FailState {
            void* main_fiber = nullptr;
            size_t fiber_hr = 0;
            DWORD fiber_tid = 0;
            DWORD nonvoid_tid = 0;
            DWORD void_tid = 0;
            int nonvoid_calls = 0;
            int void_calls = 0;
            int val = 0;
            bool exc_ok = false;
            static VOID WINAPI entry(LPVOID p) {
                auto* s = static_cast<FailState*>(p);
                s->fiber_tid = GetCurrentThreadId();
                s->fiber_hr = osr::current_stack_headroom();
                osr::detail::force_thread_fail().store(true, std::memory_order_release);
                s->val = osr::with_stack_headroom([&] {
                    ++s->nonvoid_calls;
                    s->nonvoid_tid = GetCurrentThreadId();
                    return 123;
                });
                osr::with_stack_headroom([&] {
                    ++s->void_calls;
                    s->void_tid = GetCurrentThreadId();
                });
                try {
                    osr::with_stack_headroom([] { throw std::runtime_error("inline_exc"); });
                } catch (const std::runtime_error& e) {
                    s->exc_ok = std::strcmp(e.what(), "inline_exc") == 0;
                }
                osr::detail::force_thread_fail().store(false, std::memory_order_release);
                SwitchToFiber(s->main_fiber);
            }
        } fls{main_fiber};
        if (void* small_fiber2 = CreateFiberEx(16u * 1024u, 64u * 1024u, 0, &FailState::entry, &fls)) {
            SwitchToFiber(small_fiber2);
            DeleteFiber(small_fiber2);
            check_cond(fls.fiber_hr < 512u * 1024u && fls.val == 123 && fls.nonvoid_calls == 1 &&
                           fls.void_calls == 1 && fls.nonvoid_tid == fls.fiber_tid && fls.void_tid == fls.fiber_tid &&
                           fls.exc_ok,
                       "osr::with_stack_headroom CreateThread-failure fallback runs inline once (0 recursion)");
        }
        ConvertFiberToThread();
    }

    // Pin d3d12.dll and verify returned module handle matches loaded d3d12.dll
    HMODULE pinned = osr::pin_d3d12_module();
    HMODULE d3d = GetModuleHandleW(L"d3d12.dll");
    check_cond(d3d != nullptr && pinned == d3d, "osr::pin_d3d12_module returns and pins loaded d3d12.dll");
}

int main() {
    test_utf8_paths();
    test_elf_mach_and_bounds();
    test_pe_bounds();
    test_carrier_root_sig();
    test_ngx_vtable_abi();
    test_nan_and_env_helpers();
    test_i18n_lang();
    test_aco_record_wave();
    test_aco_template_splice();
    test_unreal_states();
    test_stack_guard_and_d3d12_pin();
    test_live_rdna4_pure_aco();
    if (g_fail) {
        std::fprintf(stderr, "FAILED: %d checks failed\n", g_fail);
        return 1;
    }
    std::printf("ALL UNIT TESTS PASSED\n");
    return 0;
}
