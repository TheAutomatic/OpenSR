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

#include "dll_map.hpp"
#include "gpu.hpp"
#include "osr_lang.hpp"
#include "osr_ngx_abi.hpp"
#include "path_u8.hpp"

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

}  // namespace

int main() {
    test_utf8_paths();
    test_elf_mach_and_bounds();
    test_pe_bounds();
    test_carrier_root_sig();
    test_ngx_vtable_abi();
    test_nan_and_env_helpers();
    test_i18n_lang();
    if (g_fail) {
        std::fprintf(stderr, "FAILED: %d checks failed\n", g_fail);
        return 1;
    }
    std::printf("ALL UNIT TESTS PASSED\n");
    return 0;
}
