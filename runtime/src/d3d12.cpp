// SPDX-License-Identifier: GPL-3.0-or-later
// Copied from OpenFG runtime/src/d3d12.cpp (ours, commit d6d22ad). D3dGpu: OpenRR's D3dDevice (OpenNR-Denoiser gpu/src/d3d12.cpp, ours, commit 3d36ea5) without image views,
// sampler table and indirect dispatch; texture copies with a box.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <cfgmgr32.h>
#include <initguid.h>
#include <devpkey.h>
#include <psapi.h>
#pragma comment(lib, "cfgmgr32.lib")
#pragma comment(lib, "gdi32.lib")

#include "aco_pal.hpp"
#include "elf_trim.hpp"
#include "embed.hpp"
#include "gpu.hpp"
#include "opensr_api.h"
#include "path_u8.hpp"
#include "selftest_mark.hpp"
#include "split.hpp"
#include "stack_guard.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <cwctype>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace osr {

// The AMD D3D12 driver extension (amdxc64.dll, AmdExtD3DCreateInterface). Kept outside the anonymous namespace
// with explicit GUID constants so MinGW/GCC 16+ builds cleanly without uuid attribute warnings or pure-virtual
// devirtualization (ported from OpenRR gpu/src/d3d12.cpp).
constexpr GUID kIID_AmdFactory = {0x014937EC, 0x9288, 0x446F, {0xA9, 0xAC, 0xD7, 0x5A, 0x8E, 0x3A, 0x98, 0x4F}};
constexpr GUID kIID_AmdDevice5 = {0xBDC14598, 0xB7D2, 0x4A8D, {0x9C, 0xA5, 0x67, 0x84, 0x8E, 0x2A, 0xF7, 0x45}};
constexpr GUID kIID_IDXGIDevice = {0x54EC77FA, 0x1377, 0x44E6, {0x8C, 0x32, 0x88, 0xFD, 0x5F, 0x44, 0xC8, 0x4C}};

struct AmdFactory : IUnknown {
    virtual HRESULT STDMETHODCALLTYPE CreateInterface(IUnknown* outer, REFIID riid, void** out) = 0;
};
struct AmdElfInfo {
    uint32_t type = 2;   // pipeline ELF
    void* next = nullptr;
    const void* elf = nullptr;
    size_t size = 0;
    uint32_t threads[3] = {1, 1, 1};
};
struct AmdDevice5 : IUnknown {
    virtual HRESULT STDMETHODCALLTYPE CreateGraphicsPipelineState(const void*, const void*, REFIID, void**) = 0;
    virtual void STDMETHODCALLTYPE PushMarker(ID3D12GraphicsCommandList*, const char*) = 0;
    virtual void STDMETHODCALLTYPE PopMarker(ID3D12GraphicsCommandList*) = 0;
    virtual void STDMETHODCALLTYPE SetMarker(ID3D12GraphicsCommandList*, const char*) = 0;
    virtual HRESULT STDMETHODCALLTYPE CheckExtFeatureSupport(uint32_t, void*, size_t) const = 0;
    virtual HRESULT STDMETHODCALLTYPE CreateComputePipelineState(const void*, const void*, REFIID, void**) = 0;
    virtual HRESULT STDMETHODCALLTYPE CreatePipelineState(const void*, const void*, REFIID, void**) = 0;
    virtual void STDMETHODCALLTYPE SetPrimitiveTopology(ID3D12GraphicsCommandList*, uint32_t) = 0;
    virtual HRESULT STDMETHODCALLTYPE CreateComputePipelineFromElf(AmdElfInfo*, REFIID, void**) = 0;
};

namespace {

constexpr uint8_t kNopCs[] = {
#include "nop_cs.inc"
};

// Resolve CreateDXGIFactory2 lazily so opensr-amd.asi has no load-time dependency on dxgi.dll.
// Holds a module reference across factory and caller-adapter lifetime.
struct DxgiFactoryScope {
    HMODULE mod = nullptr;
    IDXGIFactory4* fac = nullptr;
    DxgiFactoryScope() {
        if (!GetModuleHandleExW(0, L"dxgi.dll", &mod))
            mod = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        auto fn = mod ? reinterpret_cast<decltype(&CreateDXGIFactory2)>(
                            reinterpret_cast<void*>(GetProcAddress(mod, "CreateDXGIFactory2")))
                      : nullptr;
        if (!fn || FAILED(fn(0, IID_PPV_ARGS(&fac)))) fac = nullptr;
    }
    ~DxgiFactoryScope() {
        if (fac) fac->Release();
        if (mod) FreeLibrary(mod);
    }
    DxgiFactoryScope(const DxgiFactoryScope&) = delete;
    DxgiFactoryScope& operator=(const DxgiFactoryScope&) = delete;
};

// The ELF chained to the extension's CreateComputePipelineState with a D3D12 desc holding our root signature and an
// empty DXIL kernel (shaders/nop.hlsl): the driver runs the ELF and the D3D12 runtime knows the PSO's root signature.
// After CreateComputePipelineFromElf (rs null here) it knows none and the debug layer flags every Dispatch (953).
HRESULT elf_pso(void* ext, ID3D12RootSignature* rs, AmdElfInfo& info, ID3D12PipelineState** pso) {
    auto* x = static_cast<AmdDevice5*>(ext);
    if (!rs) return x->CreateComputePipelineFromElf(&info, IID_PPV_ARGS(pso));
    D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
    d.pRootSignature = rs;
    d.CS = {kNopCs, sizeof kNopCs};
    return x->CreateComputePipelineState(&info, &d, IID_PPV_ARGS(pso));
}

void check(HRESULT hr, const char* what) {
    if (FAILED(hr)) {
        char b[160];
        snprintf(b, sizeof b, "%s failed (0x%08lx)", what, (unsigned long)hr);
        throw std::runtime_error(b);
    }
}

template <class T> void release(T*& p) {
    if (p) p->Release(), p = nullptr;
}

ID3D12Resource* buffer(ID3D12Device* dev, uint64_t size, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_STATES state, bool uav) {
    D3D12_HEAP_PROPERTIES hp{heap};
    D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_BUFFER, 0, std::max<uint64_t>(size, 256), 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0},
                           D3D12_TEXTURE_LAYOUT_ROW_MAJOR, uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE};
    ID3D12Resource* r = nullptr;
    check(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS(&r)), "CreateCommittedResource");
    return r;
}

// the whole file by one ReadFile; false when it cannot be opened or read
bool read_all(const std::filesystem::path& p, std::vector<uint8_t>& d) {
    HANDLE h = CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER sz{};
    DWORD got = 0;
    const bool ok = GetFileSizeEx(h, &sz) && sz.QuadPart < (1ll << 30) && (d.resize(size_t(sz.QuadPart)), true) &&
                    (d.empty() || (ReadFile(h, d.data(), DWORD(d.size()), &got, nullptr) && got == d.size()));
    CloseHandle(h);
    return ok;
}

// The verified ELFs of this process, by cache, SPIR-V file and subgroup size, valid while that file keeps its size
// and write time: Check and every Create after the first (the game recreates the feature on a resolution or mode
// change) take them from memory instead of reading the SPIR-V for the key and the ELF from the cache (~1.5 ms each).
struct ElfMemo {
    uint64_t size = 0, time = 0;
    std::vector<uint8_t> elf;
};
std::mutex g_elf_m;
std::map<std::wstring, ElfMemo> g_elf;

bool file_stamp(const std::string& p, uint64_t& size, uint64_t& time) {
    WIN32_FILE_ATTRIBUTE_DATA fa{};
    if (!osr::u8::attributes_ex(p, &fa)) return false;
    size = (uint64_t(fa.nFileSizeHigh) << 32) | fa.nFileSizeLow;
    time = (uint64_t(fa.ftLastWriteTime.dwHighDateTime) << 32) | fa.ftLastWriteTime.dwLowDateTime;
    return true;
}

std::wstring memo_key(const std::wstring& cache, const std::string& spv_path, uint32_t subgroup) {
    return cache + L"|" + osr::u8::wide(spv_path) + L"|" + std::to_wstring(subgroup);
}

D3D12_RESOURCE_BARRIER transition(ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
    D3D12_RESOURCE_BARRIER x{};
    x.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    x.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, a, b};
    return x;
}

uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    auto b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

std::string hex(uint64_t v) {
    char b[17];
    snprintf(b, sizeof b, "%016llx", (unsigned long long)v);
    return b;
}

constexpr char kCacheMagic[8] = {'O', 'S', 'R', 'E', 'L', 'F', '1', 0};

}  // namespace

// Vulkan (XGL) user data: entry 0 global table, entries 1..64 push constant dwords 0..63, entry 65 descriptor set 0;
// entries at or past the spill threshold are read from the spill table at byte 4 * entry. D3D12: entries 0..3 are
// the driver's and root parameter 0 starts at entry 4. Root constants = push dwords 3..60 (entries 4..61 as in
// Vulkan), then dwords 0..2 (entries 62..64); only the SGPRs that held entries 1..3 are pointed at 62..64 (OpenRR
// FASE9/FASE10, unchanged).
std::vector<uint8_t> patch_elf(const std::vector<uint8_t>& vk) {
    std::vector<uint8_t> e = vk;
    auto need = [&](size_t at, size_t n) {
        if (at > e.size() || n > e.size() - at) throw std::runtime_error("ELF: truncated");
    };
    auto find = [&](const char* key, size_t n) {
        auto k = reinterpret_cast<const uint8_t*>(key);
        auto it = std::search(e.begin(), e.end(), k, k + n);
        if (it == e.end() || std::search(it + 1, e.end(), k, k + n) != e.end()) throw std::runtime_error(std::string("ELF: one ") + (key + 1) + " expected");
        return size_t(it - e.begin()) + n;
    };
    // a layout newer than the one this knows is refused here, before the driver or the GPU sees the ELF
    const size_t v = find("\xae" "amdpal.version", 15);
    need(v, 3);
    if (e[v] != 0x92 || e[v + 1] != 3 || (e[v + 2] > 6 && !driver_path("trust")))
        throw std::runtime_error("PAL metadata version " + std::to_string(e[v + 1]) + "." + std::to_string(e[v + 2]) + ", 3.6 expected");
    size_t t = find("\xb0.spill_threshold", 17);
    need(t, 1);
    uint32_t thr = 0;
    if (e[t] < 0x80) {
        thr = e[t];
    } else if (e[t] == 0xcc) {
        need(t, 2);
        thr = e[t + 1];
    } else if (e[t] == 0xcd) {
        need(t, 3);
        thr = uint32_t((uint32_t(e[t + 1]) << 8) | e[t + 2]);
    }
    if (thr <= 3) {
        auto rd = [&](uint64_t at, size_t n) {
            uint64_t v = 0;
            if (at > e.size() || n > e.size() - size_t(at)) throw std::runtime_error("ELF: truncated");
            memcpy(&v, e.data() + size_t(at), n);
            return v;
        };
        static const uint8_t kElfMagic[4] = {0x7f, 'E', 'L', 'F'};
        if (e.size() < 64 || memcmp(e.data(), kElfMagic, 4) != 0 || e[4] != 2) throw std::runtime_error("ELF: invalid header");
        const uint64_t shoff = rd(0x28, 8);
        const uint32_t shsize = uint32_t(rd(0x3a, 2)), shnum = uint32_t(rd(0x3c, 2)), shstr = uint32_t(rd(0x3e, 2));
        if (shsize < 64 || shnum == 0 || shstr >= shnum) throw std::runtime_error("ELF: invalid section table");
        if (shoff > e.size() || uint64_t(shnum) > (e.size() - shoff) / shsize) throw std::runtime_error("ELF: section table out of bounds");
        const uint64_t str_hdr = shoff + uint64_t(shstr) * shsize;
        const uint64_t names = rd(str_hdr + 0x18, 8);
        const uint64_t names_size = rd(str_hdr + 0x20, 8);
        if (names > e.size() || names_size > e.size() - names) throw std::runtime_error("ELF: shstrtab out of bounds");
        // SMEM: SOFFSET in bits 63:57, "none" = SGPR_NULL: 125 on gfx10 (EF_AMDGPU_MACH 0x33..0x3f, 0x42, 0x45), else 124
        const uint32_t mach = uint32_t(rd(0x30, 4)) & 0xff;
        const uint32_t null_sgpr = (mach >= 0x33 && mach <= 0x3f) || mach == 0x42 || mach == 0x45 ? 125 : 124;
        bool text = false;
        for (uint32_t s = 0; s < shnum; ++s) {
            const uint64_t h = shoff + uint64_t(s) * shsize;
            const uint32_t name_off = uint32_t(rd(h, 4));
            if (name_off >= names_size) throw std::runtime_error("ELF: section name out of bounds");
            const uint8_t* ns = e.data() + size_t(names + name_off);
            const size_t nrem = size_t(names_size - name_off);
            const void* nul = memchr(ns, 0, nrem);
            if (!nul) throw std::runtime_error("ELF: unterminated section name");
            const char* nm = reinterpret_cast<const char*>(ns);
            if (strcmp(nm, ".text")) continue;
            text = true;
            const uint64_t off = rd(h + 0x18, 8), size = rd(h + 0x20, 8);
            if (off > e.size() || size > e.size() - off) throw std::runtime_error("ELF: .text out of bounds");
            for (uint64_t rel = 0; rel + 8 <= size; rel += 4) {
                const uint32_t w0 = uint32_t(rd(off + rel, 4)), w1 = uint32_t(rd(off + rel + 4, 4));
                const uint32_t imm = w1 & 0xffffff;
                if ((w0 & 0xfc000000u) != 0xf4000000u) continue;
                if (imm >= 4 * std::max(thr, 1u) && imm < 16)
                    throw std::runtime_error("ELF: a scalar load may read push constant dwords 0..2 through the spill table");
                // an offset from an SGPR (or M0) may land on them too: the spill table's pointer goes through copies, so
                // any base counts
                if ((w1 >> 25) != null_sgpr)
                    throw std::runtime_error("ELF: a scalar load with a register offset may read push constant dwords 0..2 through the spill table");
            }
        }
        if (!text) throw std::runtime_error("ELF: no .text");
    }
    size_t i = find("\xb2.user_data_reg_map", 19);
    need(i, 3);
    if (e[i] != 0xdc) throw std::runtime_error("ELF: reg map is not an array16");
    uint32_t n = (uint32_t(e[i + 1]) << 8) | e[i + 2];
    i += 3;
    for (uint32_t s = 0; s < n; ++s) {
        need(i, 1);
        if (e[i] == 0xce) {
            need(i, 5);
            const uint32_t x = uint32_t(e[i + 1]) << 24 | uint32_t(e[i + 2]) << 16 | uint32_t(e[i + 3]) << 8 | e[i + 4];
            if (x != 0xffffffff && x != 0x10000000 && x != 0x10000002 && x != 0x10000006) throw std::runtime_error("ELF: unknown user data in the reg map");
            i += 5;
            continue;
        }
        uint8_t v = e[i];
        if (v >= 0x80) throw std::runtime_error("ELF: reg map entry is not a fixint");
        if (v >= 1 && v <= 3) e[i] = uint8_t(62 + (v - 1));
        else if (v >= 62 && v != 65) throw std::runtime_error("ELF: an SGPR reads push constant dwords past 60");
        ++i;
    }
    i = find("\xb0.user_data_limit", 17);
    need(i, 1);
    if (e[i] >= 0x80) throw std::runtime_error("ELF: user_data_limit is not a fixint");
    e[i] = uint8_t(4 + kRootDwords);
    return e;
}

void elf_threads(const std::vector<uint8_t>& e, uint32_t t[3]) {
    const char key[] = "\xb7.threadgroup_dimensions";
    auto k = reinterpret_cast<const uint8_t*>(key);
    auto it = std::search(e.begin(), e.end(), k, k + 24);
    if (it == e.end()) throw std::runtime_error("ELF: no threadgroup_dimensions");
    const size_t rem = size_t(e.end() - it);
    if (rem < 28 || it[24] != 0x93) throw std::runtime_error("ELF: no threadgroup_dimensions");
    for (int d = 0, i = 25; d < 3; ++d) {
        if (size_t(i) >= rem) throw std::runtime_error("ELF: truncated threadgroup_dimensions");
        const uint8_t c = it[i];
        uint32_t v = 0;
        if (c < 0x80) {
            v = c;
            i += 1;
        } else if (c == 0xcc) {
            if (size_t(i + 2) > rem) throw std::runtime_error("ELF: truncated threadgroup_dimensions");
            v = it[i + 1];
            i += 2;
        } else if (c == 0xcd) {
            if (size_t(i + 3) > rem) throw std::runtime_error("ELF: truncated threadgroup_dimensions");
            v = (uint32_t(it[i + 1]) << 8) | it[i + 2];
            i += 3;
        }
        if (!v) throw std::runtime_error("ELF: unexpected threadgroup_dimensions encoding");
        t[d] = v;
    }
}

bool create_carrier_root_signature(ID3D12Device* dev, uint32_t dwords, ID3D12RootSignature** out_rs, std::string* err) {
    if (out_rs) *out_rs = nullptr;
    if (err) err->clear();
    auto fail = [&](const char* what, HRESULT hr) {
        if (err) {
            char b[160];
            snprintf(b, sizeof b, "%s failed (0x%08lx)", what, static_cast<unsigned long>(hr));
            *err = b;
        }
        return false;
    };
    if (!dev || !out_rs || dwords == 0) {
        return fail("create_carrier_root_signature: invalid argument", E_INVALIDARG);
    }

    struct ComRel {
        IUnknown* p = nullptr;
        ~ComRel() {
            if (p) p->Release();
        }
    };

    D3D12_ROOT_PARAMETER rp{};
    rp.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    rp.Constants.Num32BitValues = dwords;
    D3D12_ROOT_SIGNATURE_DESC rsd{1, &rp, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
    ID3DBlob* blob = nullptr;
    ID3DBlob* msg = nullptr;
    HMODULE d3d12 = pin_d3d12_module();
    if (!d3d12) return fail("GetModuleHandleW(d3d12.dll)", HRESULT_FROM_WIN32(ERROR_MOD_NOT_FOUND));
    auto serialize = reinterpret_cast<decltype(&D3D12SerializeRootSignature)>(
        reinterpret_cast<void*>(GetProcAddress(d3d12, "D3D12SerializeRootSignature")));
    if (!serialize) return fail("GetProcAddress(D3D12SerializeRootSignature)", HRESULT_FROM_WIN32(ERROR_PROC_NOT_FOUND));
    HRESULT hr = serialize(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &msg);
    ComRel hold_blob{blob}, hold_msg{msg};
    if (FAILED(hr) || !blob) return fail("D3D12SerializeRootSignature", FAILED(hr) ? hr : E_FAIL);

    D3D12_HEAP_DESC hd{};
    hd.SizeInBytes = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
    hd.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
    hd.Alignment = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
    hd.Flags = D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS;
    ID3D12Heap* heap = nullptr;
    hr = dev->CreateHeap(&hd, IID_PPV_ARGS(&heap));
    ComRel hold_heap{heap};
    if (FAILED(hr) || !heap) return fail("CreateHeap", FAILED(hr) ? hr : E_FAIL);

    ID3D12Device* native = nullptr;
    hr = heap->GetDevice(IID_PPV_ARGS(&native));
    ComRel hold_native{native};
    if (FAILED(hr) || !native) return fail("ID3D12Heap::GetDevice", FAILED(hr) ? hr : E_FAIL);

    hr = native->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(out_rs));
    if (FAILED(hr) || !*out_rs) {
        *out_rs = nullptr;
        return fail("CreateRootSignature", FAILED(hr) ? hr : E_FAIL);
    }
    return true;
}

static void root_constants(const void* push, uint32_t size, uint32_t* rc, bool aco, bool pad) {
    const uint32_t at = pad ? 4 : 0;   // RX 6000 set: the push block starts at byte 16 (OSR_PC0)
    if (size + 4 * at > kMaxPushBytes) throw std::runtime_error("push constants do not fit the root signature");
    uint32_t w[61] = {};
    memcpy(w + at, push, size);
    if (aco) {   // the ACO prologue reads push dword d at entry 4 + d (aco_pal.hpp)
        memcpy(rc, w, sizeof w);
    } else {
        for (uint32_t i = 3; i < 61; ++i) rc[i - 3] = w[i];
        for (uint32_t i = 0; i < 3; ++i) rc[58 + i] = w[i];
    }
    rc[61] = 0;
}

namespace {
// RDNA4 Pure-ACO selection & verified manifest cache.
// Default on RDNA4 (gfx1201 / gfx1200): strict Pure-ACO for every kernel (zero per-shader LLPC compile,
// zero silent LLPC fallback). Explicit opt-in A/B overrides via OSR_ACO:
//   unset / empty / "1" -> strict Pure-ACO on RDNA4 (default)
//   "0"                 -> explicit opt-in LLPC mode (A/B benchmarking & tests)
//   "stem1,stem2,..."   -> strict Pure-ACO for listed stems, LLPC for unlisted stems
constexpr const char* kAcoLayoutVersion = "opensr-d3d12-v1";
constexpr const char* kAcoMesaCommit = "fdf425f62482414d8de33b623f2519819b5cb6a0";

const char* aco_target_name(uint32_t mach) {
    switch (mach & 0xffu) {
    case 0x4eu: return "gfx1201";
    case 0x48u: return "gfx1200";
    default: return nullptr;
    }
}

#ifdef OPENSR_TEST_HOOKS
uint32_t aco_target_mach(const char* target) {
    if (!target) return 0u;
    if (!std::strcmp(target, "gfx1201")) return 0x4eu;
    if (!std::strcmp(target, "gfx1200")) return 0x48u;
    return 0u;
}
#endif

bool env_string(const char* name, std::string& out) {
    out.clear();
    if (!name || !*name) return false;
    char buf[512] = {};
    const DWORD n = GetEnvironmentVariableA(name, buf, sizeof buf);
    if (n == 0) return false;
    if (n < sizeof buf) {
        out.assign(buf, n);
        return true;
    }
    std::string big(n, '\0');
    const DWORD n2 = GetEnvironmentVariableA(name, big.data(), n);
    if (n2 == 0 || n2 >= n) return false;
    big.resize(n2);
    out = std::move(big);
    return true;
}

enum class AcoSelect { StrictAco, OptOutLlpc };

AcoSelect aco_select_rdna4(const std::string& name) {
    std::string val;
    if (!env_string("OSR_ACO", val) || val.empty()) {
#ifdef OPENSR_PURE_ACO
        return AcoSelect::StrictAco;
#else
        return AcoSelect::OptOutLlpc;
#endif
    }
    if (val == "1") return AcoSelect::StrictAco;
    if (val == "0") return AcoSelect::OptOutLlpc;
    for (size_t pos = 0; pos < val.size();) {
        const size_t comma = val.find(',', pos);
        const size_t end = (comma == std::string::npos) ? val.size() : comma;
        if (end - pos == name.size() && val.compare(pos, end - pos, name) == 0) return AcoSelect::StrictAco;
        pos = (comma == std::string::npos) ? val.size() : comma + 1;
    }
    return AcoSelect::OptOutLlpc;
}

struct AcoManifestEntry {
    std::string spv_hash;
    std::string code_hash;
    std::string layout;
    std::string record;
    uint32_t wave_size = 32;
    std::array<uint32_t, 3> workgroup = {1, 1, 1};
};

struct AcoManifest {
    uint64_t mpk_size = 0, mpk_time = 0;
    uint64_t json_size = 0, json_time = 0;
    std::string target;
    std::map<std::string, AcoManifestEntry> records;
};

std::mutex g_aco_manifest_m;
std::map<std::wstring, std::shared_ptr<const AcoManifest>> g_aco_manifests;

std::shared_ptr<const AcoManifest> load_aco_manifest(const std::filesystem::path& root, const char* expected_target) {
    const std::filesystem::path mpk_path = root / L"manifest.msgpack";
    const std::filesystem::path json_path = root / L"manifest.json";
    const std::string mpk_u8 = osr::u8::text(mpk_path);
    const std::string json_u8 = osr::u8::text(json_path);
    uint64_t ms = 0, mt = 0, js = 0, jt = 0;
    const bool stamped = file_stamp(mpk_u8, ms, mt) && file_stamp(json_u8, js, jt);
    const std::wstring cache_key = root.wstring() + L"|" + osr::u8::wide(expected_target);
    if (stamped) {
        std::lock_guard<std::mutex> l(g_aco_manifest_m);
        auto it = g_aco_manifests.find(cache_key);
        if (it != g_aco_manifests.end() && it->second->mpk_size == ms && it->second->mpk_time == mt &&
            it->second->json_size == js && it->second->json_time == jt) {
            return it->second;
        }
    }
    std::vector<uint8_t> mpk_bytes, json_bytes;
    if (!read_all(mpk_path, mpk_bytes)) throw std::runtime_error("missing ACO manifest: " + mpk_u8);
    if (!read_all(json_path, json_bytes)) throw std::runtime_error("missing ACO manifest JSON: " + json_u8);
    const aco::Value index = aco::unpack(mpk_bytes);
    auto req_num = [&](const char* field, uint64_t expected) {
        aco::require(index.at(field).number() == expected, "ACO manifest configuration mismatch");
    };
    req_num("schema", 1);
    req_num("layout_push_bytes", 256);
    const uint64_t patch_ver = index.at("patch_version").number();
    aco::require(patch_ver == 6 || patch_ver == 7, "unsupported ACO capture patch version");
    aco::require(index.at("target").s == expected_target && index.at("layout_version").s == kAcoLayoutVersion &&
                     index.at("mesa_commit").s == kAcoMesaCommit,
                 "ACO manifest provenance mismatch");
    aco::require(aco::hash(json_bytes.data(), json_bytes.size()) == index.at("manifest_hash").number(),
                 "ACO manifest checksum mismatch");
    const aco::Value& recs = index.at("records");
    aco::require(recs.kind == aco::Value::Map && !recs.fields.empty(), "ACO manifest records map empty");

    auto parsed = std::make_shared<AcoManifest>();
    parsed->mpk_size = ms;
    parsed->mpk_time = mt;
    parsed->json_size = js;
    parsed->json_time = jt;
    parsed->target = expected_target;
    for (const auto& [key, val] : recs.fields) {
        AcoManifestEntry e;
        e.spv_hash = val.at("spv_hash").s;
        e.code_hash = val.at("code_hash").s;
        e.layout = val.at("layout").s;
        e.record = val.at("record").s;
        aco::require(e.spv_hash == key && e.record == key + ".osra", "ACO record identity mismatch");
        aco::require(e.layout == "bda" || e.layout == "views" || e.layout == "tex", "ACO record layout invalid");
        const uint64_t ws = val.at("wave_size").number();
        aco::require(ws == 32 || ws == 64, "ACO record wave_size invalid");
        e.wave_size = uint32_t(ws);
        const aco::Value& dims = val.at("workgroup");
        aco::require(dims.kind == aco::Value::Array && dims.items.size() == 3, "ACO workgroup dimensions");
        for (unsigned i = 0; i < 3; ++i) {
            const uint64_t d = dims.items[i].number();
            aco::require(d > 0 && d <= 1024, "ACO workgroup dimension range");
            e.workgroup[i] = uint32_t(d);
        }
        parsed->records.emplace(key, std::move(e));
    }
    if (stamped) {
        std::lock_guard<std::mutex> l(g_aco_manifest_m);
        g_aco_manifests[cache_key] = parsed;
    }
    return parsed;
}
}  // namespace

namespace {
// the cut's log lines go to the context of the last executor made (a process holds one feature at a time, or two for
// OptiScaler's two seconds)
std::mutex g_slog_m;
const std::function<void(const char*)>* g_slog = nullptr;
void split_sink(const char* s) {
    std::lock_guard<std::mutex> l(g_slog_m);
    if (g_slog && *g_slog) (*g_slog)(s);
}
}  // namespace

struct D3dGpu::Prof {
    std::string file, device;
    uint64_t frames = 0, skipped = 0;
    std::vector<std::string> keys;                        // kernel (#n: its n-th dispatch in the frame), in frame order
    std::map<std::string, std::array<double, 3>> rows;   // key -> gap before (barrier), busy, frames seen
    std::map<std::string, std::string> grid;             // key -> its last grid
    double vk = 0, in = 0, cut = 0, out = 0, gaps = 0, busy = 0, tail = 0;
    double hin = 0, hout = 0;   // the two hand-overs, when the queues' timestamps are one clock (same frequency)
};

// one frame's stamps, 8 frames old: the Vulkan executor's from its slot (begin waited for it) and the game queue's
void D3dGpu::prof_take() {
    Prof& p = *prof_;
    std::vector<std::string> names;
    std::vector<uint64_t> ts;
    uint64_t d[4] = {};
    {
        D3D12_RANGE r{size_t(slot_) * kSlotQueries * 8, size_t(slot_) * kSlotQueries * 8 + 32};
        uint8_t* m = nullptr;
        if (FAILED(qrb_->Map(0, &r, reinterpret_cast<void**>(&m)))) return;
        memcpy(d, m + r.Begin, 32);
        memset(m + r.Begin, 0, 32);
        const D3D12_RANGE none{};
        qrb_->Unmap(0, &none);
    }
    if (!vx_->last_profile(names, ts)) return;
    if (!d[0] || d[1] < d[0] || d[2] < d[1] || d[3] < d[2]) return void(++p.skipped);
    const double fv = 1e6 / double(vx_->frequency), fd = 1e6 / double(d3d_freq_);   // microseconds
    std::map<std::string, int> seen;
    double prev = double(ts[0]);
    for (size_t i = 0; i < names.size(); ++i) {
        const size_t sp = names[i].find(' ');
        const std::string kn = names[i].substr(0, sp);
        const std::string k = kn + (seen[kn]++ ? " #" + std::to_string(seen[kn]) : "");
        auto [it, fresh] = p.rows.try_emplace(k, std::array<double, 3>{});
        if (fresh) p.keys.push_back(k);
        p.grid[k] = sp == std::string::npos ? "" : names[i].substr(sp + 1);
        const double t0 = double(ts[1 + 2 * i]), t1 = double(ts[2 + 2 * i]);
        it->second[0] += (t0 - prev) * fv, it->second[1] += (t1 - t0) * fv, it->second[2] += 1;
        p.gaps += (t0 - prev) * fv, p.busy += (t1 - t0) * fv;
        prev = t1;
    }
    p.tail += (double(ts.back()) - prev) * fv;
    p.vk += double(ts.back() - ts[0]) * fv;
    p.in += double(d[1] - d[0]) * fd, p.cut += double(d[2] - d[1]) * fd, p.out += double(d[3] - d[2]) * fd;
    if (vx_->frequency == d3d_freq_) p.hin += (double(ts[0]) - double(d[1])) * fd, p.hout += (double(d[2]) - double(ts.back())) * fd;
    ++p.frames;
}

void D3dGpu::prof_stamp(uint32_t i) {
    if (prof_ && cl_) cl_->EndQuery(qh_, D3D12_QUERY_TYPE_TIMESTAMP, slot_ * kSlotQueries + i);
}

void D3dGpu::prof_write() {
    Prof& p = *prof_;
    if (!p.frames) return;
    FILE* f = osr::u8::fopen(p.file, "a");
    if (!f) return;
    const double n = double(p.frames);
    fprintf(f, "# OpenSR per dispatch profile (OSR_VK_PROFILE), %s, %llu frames (%llu without the game queue's stamps)\n", p.device.c_str(),
            (unsigned long long)p.frames, (unsigned long long)p.skipped);
    fprintf(f, "# us per frame: gap = from the previous dispatch's end (or the frame's start) to this one's start, its barrier\n");
    fprintf(f, "%-4s %-20s %-10s %9s %9s %7s\n", "#", "dispatch", "grid", "gap", "busy", "frames");
    for (size_t i = 0; i < p.keys.size(); ++i) {
        const auto& r = p.rows[p.keys[i]];
        fprintf(f, "%-4zu %-20s %-10s %9.2f %9.2f %6.0f%%\n", i, p.keys[i].c_str(), p.grid[p.keys[i]].c_str(), r[0] / r[2], r[1] / r[2], 100 * r[2] / n);
    }
    fprintf(f, "TOTAL vulkan %.2f us = busy %.2f + gaps %.2f + tail %.2f\n", p.vk / n, p.busy / n, p.gaps / n, p.tail / n);
    fprintf(f, "TOTAL game queue: start to cut %.2f us (copies in), cut %.2f us (waits for Vulkan), after the cut %.2f us (copy out)\n",
            p.in / n, p.cut / n, p.out / n);
    fprintf(f, "TOTAL hand-over %.2f us per frame (the cut minus the Vulkan frame: the two fence waits)", (p.cut - p.vk) / n);
    if (vx_ && vx_->frequency == d3d_freq_) fprintf(f, ": game queue -> Vulkan %.2f, Vulkan -> game queue %.2f", p.hin / n, p.hout / n);
    fprintf(f, "\n\n");
    fclose(f);
}

D3dGpu::~D3dGpu() {
    if (q_ && fence_ && !wait_own()) return;   // our queue still holds work: everything it may read stays
    if (prof_) prof_write();
    if (vx_) {
        std::lock_guard<std::mutex> l(g_slog_m);
        if (g_slog == &log_) g_slog = nullptr;
    }
    vx_.reset();
    for (auto& g : grave_)
        if (g.obj) g.obj->Release();
    grave_.clear();
    release(ext_fence_);
    release(qrb_), release(qh_), release(fence_), release(own_), release(ca_), release(q_), release(rs_), release(heap_), release(vdev_);
    if (ext_) static_cast<IUnknown*>(ext_)->Release();
    release(dev_);
}

// The adapter's PCI vendor from Plug and Play (the display interface whose adapter has this LUID), 0 when unknown: a GPU
// spoofer that rewrites DXGI's or D3DKMT's ids (AmdSpoofing.asi) does not change the device's instance id
bool env_flag_on(const char* name) {
    if (!name || !*name) return false;
    char buf[16] = {};
    const DWORD n = GetEnvironmentVariableA(name, buf, sizeof buf);
    if (n == 0) return false;
    if (n == 1 && buf[0] == '0') return false;
    return true;
}

static uint32_t pnp_vendor(const void* luid) {
    struct KmtOpenAdapterFromDeviceName {
        PCWSTR pDeviceName;
        UINT hAdapter;
        LUID AdapterLuid;
    };
    struct KmtCloseAdapter {
        UINT hAdapter;
    };
    using PfnOpen = LONG(APIENTRY*)(KmtOpenAdapterFromDeviceName*);
    using PfnClose = LONG(APIENTRY*)(const KmtCloseAdapter*);
    HMODULE gdi = GetModuleHandleW(L"gdi32.dll");
    if (!gdi) gdi = LoadLibraryW(L"gdi32.dll");
    if (!gdi) return 0;
    auto fn_open = reinterpret_cast<PfnOpen>(GetProcAddress(gdi, "D3DKMTOpenAdapterFromDeviceName"));
    auto fn_close = reinterpret_cast<PfnClose>(GetProcAddress(gdi, "D3DKMTCloseAdapter"));
    if (!fn_open || !fn_close) return 0;

    GUID display = {0x1ca05180, 0xa699, 0x450a, {0x9a, 0x0c, 0xde, 0x4f, 0xbe, 0x3d, 0xdd, 0x89}};   // GUID_DISPLAY_DEVICE_ARRIVAL
    ULONG n = 0;
    if (CM_Get_Device_Interface_List_SizeW(&n, &display, nullptr, CM_GET_DEVICE_INTERFACE_LIST_PRESENT) != CR_SUCCESS || n < 2) return 0;
    std::vector<wchar_t> list(n);
    if (CM_Get_Device_Interface_ListW(&display, nullptr, list.data(), n, CM_GET_DEVICE_INTERFACE_LIST_PRESENT) != CR_SUCCESS) return 0;
    for (const wchar_t* i = list.data(); *i; i += wcslen(i) + 1) {
        KmtOpenAdapterFromDeviceName o{i, 0, {}};
        if (fn_open(&o) != 0) continue;
        KmtCloseAdapter c{o.hAdapter};
        fn_close(&c);
        if (memcmp(&o.AdapterLuid, luid, sizeof(LUID))) continue;
        wchar_t id[512] = {};
        DEVPROPTYPE t;
        ULONG size = sizeof id - sizeof(wchar_t);
        unsigned v = 0;
        if (CM_Get_Device_Interface_PropertyW(i, &DEVPKEY_Device_InstanceId, &t, reinterpret_cast<PBYTE>(id), &size, 0) != CR_SUCCESS ||
            swscanf(id, L"PCI\\VEN_%x", &v) != 1)
            return 0;
        return v;
    }
    return 0;
}

// What the game's process and the PC are, for the log: a hang or a removed device is judged by these, and a log alone
// often is all a player sends. The module the device's calls go to is D3D12Core.dll, or the layer that wraps it.
std::string session_info(ID3D12Device* dev) {
    const auto base = [](const std::wstring& p) { return osr::u8::text(std::filesystem::path(p).filename()); };
    wchar_t p[MAX_PATH] = {};
    GetModuleFileNameW(nullptr, p, MAX_PATH);
    SYSTEMTIME t;
    GetLocalTime(&t);
    char b[160];
    snprintf(b, sizeof b, " %04d-%02d-%02d", t.wYear, t.wMonth, t.wDay);
    std::string s = base(p) + b;

    {
        DxgiFactoryScope dxgi;
        struct AdRel {
            IDXGIAdapter3* p = nullptr;
            ~AdRel() { if (p) p->Release(); }
        } ad;
        if (dxgi.fac && SUCCEEDED(dxgi.fac->EnumAdapterByLuid(dev->GetAdapterLuid(), IID_PPV_ARGS(&ad.p))) && ad.p) {
            LARGE_INTEGER v{};
            DXGI_QUERY_VIDEO_MEMORY_INFO m{};
            if (SUCCEEDED(ad.p->CheckInterfaceSupport(kIID_IDXGIDevice, &v))) {
                snprintf(b, sizeof b, ", driver %u.%u.%u.%u", HIWORD(v.HighPart), LOWORD(v.HighPart), HIWORD(v.LowPart), LOWORD(v.LowPart));
                s += b;
            }
            if (SUCCEEDED(ad.p->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &m))) {
                snprintf(b, sizeof b, ", VRAM %.1f of %.1f GB", double(m.CurrentUsage) / (1u << 30), double(m.Budget) / (1u << 30));
                s += b;
            }
        }
    }
    DWORD tdr = 0, n = sizeof tdr;
    if (RegGetValueW(HKEY_LOCAL_MACHINE, L"SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers", L"TdrDelay", RRF_RT_REG_DWORD, nullptr, &tdr, &n) ==
        ERROR_SUCCESS)
        s += ", TdrDelay " + std::to_string(tdr) + " s";

    HMODULE h = nullptr;
    s += ", device of ";
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, **reinterpret_cast<LPCWSTR**>(dev), &h) &&
        GetModuleFileNameW(h, p, MAX_PATH))
        s += base(p);
    else s += "unknown code";

    // ReShade under any file name, by its export; the overlays by name
    static constexpr const wchar_t* overlays[] = {L"SpecialK64.dll", L"RTSSHooks64.dll", L"GameOverlayRenderer64.dll", L"DiscordHook64.dll",
                                                  L"graphics-hook64.dll", L"EOSOVH-Win64-Shipping.dll", L"amdihk64.dll"};
    std::string o;
    HMODULE mods[1024];
    DWORD bytes = 0;
    if (K32EnumProcessModules(GetCurrentProcess(), mods, sizeof mods, &bytes))
        for (DWORD i = 0; i < std::min<DWORD>(bytes, sizeof mods) / sizeof(HMODULE); ++i)
            if (GetProcAddress(mods[i], "ReShadeRegisterAddon") && GetModuleFileNameW(mods[i], p, MAX_PATH)) o += ", ReShade (" + base(p) + ")";
    for (const wchar_t* w : overlays)
        if (GetModuleHandleW(w)) o += ", " + base(w);
    return s + (o.empty() ? ", no known overlay" : o);
}
namespace {
bool is_wine_runtime() {
    HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    return ntdll && GetProcAddress(ntdll, "wine_get_version") != nullptr;
}

// Real AMD display adapter identity from the Windows device registry (Wine populates these keys from the host PCI device).
// Used only as a Wine/Proton fallback when D3DKMT/DXGI fails or reports a non-AMD vendor under GPU spoofing.
struct RegAmdAdapter {
    bool ok = false;
    bool unique_device_id = false;
    uint32_t device = 0;
    std::wstring name;
};

struct RegKey {
    HKEY h = nullptr;
    ~RegKey() { if (h) RegCloseKey(h); }
    RegKey() = default;
    RegKey(const RegKey&) = delete;
    RegKey& operator=(const RegKey&) = delete;
};

RegAmdAdapter registry_amd_adapter(const void* luid, uint32_t reported_vendor) {
    RegAmdAdapter out;
    auto reg_str = [](HKEY k, const wchar_t* name) -> std::wstring {
        wchar_t buf[256] = {};
        DWORD sz = sizeof buf;
        if (RegGetValueW(k, nullptr, name, RRF_RT_REG_SZ | RRF_RT_REG_EXPAND_SZ | RRF_NOEXPAND, nullptr, buf, &sz) != ERROR_SUCCESS)
            return {};
        return buf;
    };
    auto reg_dword = [](HKEY k, const wchar_t* name, uint32_t& dst) -> bool {
        DWORD val = 0, sz = sizeof val;
        if (RegGetValueW(k, nullptr, name, RRF_RT_REG_DWORD, nullptr, &val, &sz) != ERROR_SUCCESS) return false;
        dst = val;
        return true;
    };
    auto reg_qword = [](HKEY k, const wchar_t* name, uint64_t& dst) -> bool {
        uint64_t val = 0;
        DWORD sz = sizeof val;
        if (RegGetValueW(k, nullptr, name, RRF_RT_REG_QWORD, nullptr, &val, &sz) != ERROR_SUCCESS) return false;
        dst = val;
        return true;
    };
    auto clean_name = [](std::wstring s) -> std::wstring {
        if (!s.empty() && s[0] == L'@') {
            const size_t comma = s.rfind(L',');
            if (comma != std::wstring::npos) s = s.substr(comma + 1);
        }
        return s.empty() ? L"AMD Radeon" : s;
    };
    auto lower_copy = [](std::wstring s) {
        std::transform(s.begin(), s.end(), s.begin(), [](wchar_t c) { return wchar_t(std::towlower(c)); });
        return s;
    };

    // Pass 1 (Wine/Proton 10+): exact LUID match in HKLM\SOFTWARE\Microsoft\DirectX\{GUID}.
    if (luid) {
        uint64_t target_luid = 0;
        std::memcpy(&target_luid, luid, sizeof target_luid);
        RegKey dx;
        if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, L"SOFTWARE\\Microsoft\\DirectX", 0, KEY_READ | KEY_WOW64_64KEY, &dx.h) == ERROR_SUCCESS && dx.h) {
            for (DWORD idx = 0;; ++idx) {
                wchar_t sub[128];
                DWORD n = 128;
                if (RegEnumKeyExW(dx.h, idx, sub, &n, nullptr, nullptr, nullptr, nullptr) != ERROR_SUCCESS) break;
                RegKey k;
                if (RegOpenKeyExW(dx.h, sub, 0, KEY_READ | KEY_WOW64_64KEY, &k.h) != ERROR_SUCCESS || !k.h) continue;
                uint64_t entry_luid = 0;
                if (!reg_qword(k.h, L"AdapterLuid", entry_luid) || entry_luid != target_luid) continue;
                uint32_t ven = 0, dev = 0;
                if (!reg_dword(k.h, L"VendorId", ven)) continue;
                if (ven != 0x1002u) return out;
                if (reg_dword(k.h, L"DeviceId", dev) && dev != 0) {
                    out.ok = true;
                    out.unique_device_id = true;
                    out.device = dev;
                    out.name = clean_name(reg_str(k.h, L"Description"));
                    return out;
                }
            }
        }
    }

    // Pass 2 (older Wine prefixes without DirectX\{GUID} match): display-class PCI instances.
    auto parse_ids = [&](const std::wstring& s, uint32_t& ven, uint32_t& dev) -> bool {
        const std::wstring low = lower_copy(s);
        auto grab = [&](const wchar_t* key, uint32_t& dst) -> bool {
            const size_t p = low.find(key);
            if (p == std::wstring::npos || p + 8 > low.size()) return false;
            wchar_t tmp[5] = {};
            for (int i = 0; i < 4; ++i) {
                if (!std::iswxdigit(low[p + 4 + i])) return false;
                tmp[i] = low[p + 4 + i];
            }
            dst = uint32_t(std::wcstoul(tmp, nullptr, 16));
            return dst != 0;
        };
        return grab(L"ven_", ven) && grab(L"dev_", dev);
    };
    struct DispCand { uint32_t ven = 0, dev = 0; std::wstring name; };
    std::vector<DispCand> cands;
    RegKey ep;
    if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, L"SYSTEM\\CurrentControlSet\\Enum\\PCI", 0, KEY_READ | KEY_WOW64_64KEY, &ep.h) == ERROR_SUCCESS && ep.h) {
        for (DWORD idx = 0;; ++idx) {
            wchar_t sub[256];
            DWORD n = 256;
            if (RegEnumKeyExW(ep.h, idx, sub, &n, nullptr, nullptr, nullptr, nullptr) != ERROR_SUCCESS) break;
            uint32_t ven = 0, dev = 0;
            if (!parse_ids(std::wstring(sub, n), ven, dev)) continue;
            RegKey dk;
            if (RegOpenKeyExW(ep.h, sub, 0, KEY_READ | KEY_WOW64_64KEY, &dk.h) != ERROR_SUCCESS || !dk.h) continue;
            for (DWORD iidx = 0;; ++iidx) {
                wchar_t isub[256];
                DWORD in = 256;
                if (RegEnumKeyExW(dk.h, iidx, isub, &in, nullptr, nullptr, nullptr, nullptr) != ERROR_SUCCESS) break;
                RegKey ik;
                if (RegOpenKeyExW(dk.h, isub, 0, KEY_READ | KEY_WOW64_64KEY, &ik.h) != ERROR_SUCCESS || !ik.h) continue;
                if (lower_copy(reg_str(ik.h, L"ClassGUID")) != L"{4d36e968-e325-11ce-bfc1-08002be10318}") continue;
                std::wstring desc = reg_str(ik.h, L"DeviceDesc");
                if (desc.empty()) desc = reg_str(ik.h, L"DriverDesc");
                bool seen = false;
                for (DispCand& c : cands) {
                    if (c.ven == ven && c.dev == dev) {
                        if (c.name.empty() && !desc.empty()) c.name = desc;
                        seen = true;
                        break;
                    }
                }
                if (!seen) cands.push_back({ven, dev, desc});
            }
        }
    }
    if (reported_vendor != 0 && reported_vendor != 0x1002u) {
        for (const DispCand& c : cands)
            if (c.ven == reported_vendor) return out;
    } else if (reported_vendor == 0) {
        for (const DispCand& c : cands)
            if (c.ven != 0x1002u && c.ven != 0x1414u) return out;
    }
    std::vector<const DispCand*> amd;
    for (const DispCand& c : cands)
        if (c.ven == 0x1002u) amd.push_back(&c);
    if (amd.empty()) return out;
    out.ok = true;
    out.unique_device_id = (amd.size() == 1);
    out.device = out.unique_device_id ? amd[0]->dev : 0;
    out.name = out.unique_device_id ? clean_name(amd[0]->name) : L"AMD Radeon";
    return out;
}
}  // namespace

AdapterInfo adapter_info(const void* luid, const std::wstring& cache_base) {
    AdapterInfo a;
    if (!luid) return a;
    const bool wine = is_wine_runtime();
    const auto fill = [&](UINT vendor, UINT device, UINT subsys, UINT revision, LONGLONG umd, const char* name) {
        a.ok = true;
        const uint32_t real = wine ? 0 : pnp_vendor(luid);
        a.vendor = real ? real : vendor;
        a.name = name;
        const std::string key = std::to_string(vendor) + "|" + std::to_string(device) + "|" + std::to_string(subsys) + "|" +
                                std::to_string(revision) + "|" + std::to_string(umd) + "|patch 1|d3d key";
        if (!cache_base.empty()) a.cache = cache_base + L"\\elf-" + std::filesystem::path(hex(fnv(key.data(), key.size()))).wstring();
    };
    bool primary_ok = false;
    UINT p_vendor = 0, p_device = 0, p_subsys = 0, p_rev = 0;
    LONGLONG p_umd = 0;
    std::string p_name;
    if (osr::embed::adapter_ids) {   // the ASI build: D3DKMT bypasses DXGI spoofing
        osr::embed::AdapterIds id;
        if (osr::embed::adapter_ids(luid, id)) {
            primary_ok = true;
            p_vendor = id.vendor; p_device = id.device; p_subsys = id.subsys;
            p_rev = id.revision; p_umd = id.umd; p_name = id.name;
        }
    }
    if (!primary_ok) {
        DxgiFactoryScope dxgi;
        struct AdRel {
            IDXGIAdapter1* p = nullptr;
            ~AdRel() { if (p) p->Release(); }
        } ad;
        if (dxgi.fac) {
            LUID l;
            memcpy(&l, luid, sizeof l);
            if (SUCCEEDED(dxgi.fac->EnumAdapterByLuid(l, IID_PPV_ARGS(&ad.p))) && ad.p) {
                DXGI_ADAPTER_DESC1 d{};
                LARGE_INTEGER umd{};
                if (SUCCEEDED(ad.p->GetDesc1(&d))) {
                    const bool umd_ok = SUCCEEDED(ad.p->CheckInterfaceSupport(kIID_IDXGIDevice, &umd));
                    if (umd_ok || wine) {
                        primary_ok = true;
                        p_vendor = d.VendorId; p_device = d.DeviceId; p_subsys = d.SubSysId;
                        p_rev = d.Revision; p_umd = umd_ok ? umd.QuadPart : 0; p_name = osr::u8::narrow(d.Description);
                    }
                }
            }
        }
    }
    if (primary_ok && (p_vendor == 0x1002u || !wine)) {
        fill(p_vendor, p_device, p_subsys, p_rev, p_umd, p_name.c_str());
        return a;
    }
    if (wine) {   // Wine/Proton fallback when D3DKMT/DXGI fails or reports a non-AMD vendor under spoofing
        if (const RegAmdAdapter reg = registry_amd_adapter(luid, primary_ok ? p_vendor : 0); reg.ok) {
            fill(0x1002, reg.device, 0, 0, 0, osr::u8::narrow(reg.name).c_str());
            if (!cache_base.empty()) {
                if (reg.unique_device_id) {
                    char key[32];
                    std::snprintf(key, sizeof key, "vk-%04x", reg.device);
                    a.cache = cache_base + L"\\" + osr::u8::wide(key);
                } else {
                    a.cache = cache_base + L"\\vk-amd";
                }
            }
            return a;
        }
    }
    if (primary_ok) fill(p_vendor, p_device, p_subsys, p_rev, p_umd, p_name.c_str());
    return a;
}

static std::filesystem::path elf_file(const std::wstring& cache, const std::string& spv_path, uint32_t subgroup) {
    const std::filesystem::path sp = osr::u8::path(spv_path);
    std::vector<uint8_t> spv;
    if (!read_all(sp, spv)) throw std::runtime_error("cannot open " + spv_path);
    const uint64_t key = fnv(spv.data(), spv.size(), fnv(&subgroup, 4));
    return std::filesystem::path(cache) / (sp.stem().wstring() + L"-" + osr::u8::wide(hex(key)) + L".elf");
}

std::vector<uint8_t> cached_elf(const std::wstring& cache, const std::string& spv_path, uint32_t subgroup) {
    if (cache.empty()) return {};
    uint64_t size = 0, time = 0;
    const bool stamped = file_stamp(spv_path, size, time);
    const std::wstring mk = memo_key(cache, spv_path, subgroup);
    if (stamped) {
        std::lock_guard<std::mutex> l(g_elf_m);
        auto it = g_elf.find(mk);
        if (it != g_elf.end() && it->second.size == size && it->second.time == time) return it->second.elf;
    }
    std::vector<uint8_t> d;
    read_all(elf_file(cache, spv_path, subgroup), d);
    uint64_t h = 0;
    if (d.size() > 16 && !memcmp(d.data(), kCacheMagic, 8) && (memcpy(&h, d.data() + 8, 8), h == fnv(d.data() + 16, d.size() - 16))) {
        std::vector<uint8_t> elf(d.begin() + 16, d.end());
        if (stamped) {
            std::lock_guard<std::mutex> l(g_elf_m);
            g_elf[mk] = {size, time, elf};
        }
        return elf;
    }
    return {};
}

void store_elf(const std::wstring& cache, const std::string& spv_path, uint32_t subgroup, const std::vector<uint8_t>& elf) {
    if (cache.empty()) return;
    const std::filesystem::path file = elf_file(cache, spv_path, subgroup);
    std::error_code ec;
    std::filesystem::create_directories(file.parent_path(), ec);
    std::filesystem::path tmp = file;
    tmp += L".tmp";
    std::ofstream o(tmp, std::ios::binary);
    uint64_t h = fnv(elf.data(), elf.size());
    o.write(kCacheMagic, 8);
    o.write(reinterpret_cast<const char*>(&h), 8);
    o.write(reinterpret_cast<const char*>(elf.data()), std::streamsize(elf.size()));
    o.close();
    if (o) std::filesystem::rename(tmp, file, ec);
    else std::filesystem::remove(tmp, ec);
}

// The compute units: D3D12 does not tell them, Vulkan does (VK_AMD_shader_core_properties). Kept in the adapter's ELF
// cache (same key: adapter ids and driver), so Vulkan is asked once per driver: through the compiler's device when an
// ELF was missing, else with an instance alone. Once per adapter in the process.
uint32_t D3dGpu::compute_units() {
    static std::mutex m;
    static std::map<uint64_t, uint32_t> memo;
    LUID l;
    memcpy(&l, luid_, sizeof l);
    const uint64_t key = (uint64_t(uint32_t(l.HighPart)) << 32) | l.LowPart;
    std::lock_guard<std::mutex> g(m);
    if (auto it = memo.find(key); it != memo.end()) return it->second;
    constexpr char magic[8] = {'O', 'S', 'R', 'C', 'U', 'S', '1', 0};
    const std::filesystem::path f = cache_.empty() ? std::filesystem::path() : std::filesystem::path(cache_) / L"compute-units";
    std::vector<uint8_t> d;
    uint32_t n = 0;
    if (!f.empty() && read_all(f, d) && d.size() == 12 && !memcmp(d.data(), magic, 8)) memcpy(&n, d.data() + 8, 4);
    else if (*compiler_ ? (n = (*compiler_)->cus, true) : vk_compute_units(reinterpret_cast<const uint8_t*>(&l), n)) {
        if (!f.empty()) {   // an answer (0 too: the driver does not say), written as the ELFs are
            std::error_code ec;
            std::filesystem::create_directories(f.parent_path(), ec);
            std::filesystem::path tmp = f;
            tmp += L".tmp";
            std::ofstream o(tmp, std::ios::binary);
            o.write(magic, 8), o.write(reinterpret_cast<const char*>(&n), 4), o.close();
            if (o) std::filesystem::rename(tmp, f, ec);
            else std::filesystem::remove(tmp, ec);
        }
    }
    return memo[key] = n;
}

bool D3dGpu::init(ID3D12Device* dev, std::unique_ptr<VkCompiler>* compiler, const std::wstring& cache, std::string& err) {
    try {
        pin_d3d12_module();
        dev_ = dev;
        dev_->AddRef();
        const LUID luid = dev->GetAdapterLuid();
        memcpy(luid_, &luid, sizeof luid);
        compiler_ = compiler;
        cache_ = cache;
        HMODULE umd = GetModuleHandleA("amdxc64.dll");
        auto create = umd ? reinterpret_cast<HRESULT(__cdecl*)(IUnknown*, REFIID, void**)>(GetProcAddress(umd, "AmdExtD3DCreateInterface")) : nullptr;
        // no AMD D3D12 driver (Linux: Proton's vkd3d-proton): no ELF PSOs, the context takes the Vulkan executor
        HRESULT hr = S_OK;
        // Proton brings an amdxc64.dll of its own without IAmdExtD3DDevice5: that is no AMD driver either
        AmdFactory* f = nullptr;
        if (create && !getenv("OSR_NO_AMD_EXT") && SUCCEEDED(create(dev_, kIID_AmdFactory, (void**)&f))) {   // OSR_NO_AMD_EXT=1: that path on Windows (tests)
            AmdDevice5* x = nullptr;
            hr = f->CreateInterface(dev_, kIID_AmdDevice5, (void**)&x);
            f->Release();
            if (SUCCEEDED(hr)) ext_ = x;
        }

        std::string rs_err;
        if (!create_carrier_root_signature(dev_, kRootDwords, &rs_, &rs_err))
            throw std::runtime_error(rs_err.empty() ? "create_carrier_root_signature failed" : rs_err);

        D3D12_COMMAND_QUEUE_DESC qd{D3D12_COMMAND_LIST_TYPE_DIRECT};
        check(dev_->CreateCommandQueue(&qd, IID_PPV_ARGS(&q_)), "CreateCommandQueue");
        check(dev_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca_)), "CreateCommandAllocator");
        check(dev_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca_, nullptr, IID_PPV_ARGS(&own_)), "CreateCommandList");
        own_->Close();
        check(dev_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_)), "CreateFence");
        check(q_->GetTimestampFrequency(&ts_freq_), "GetTimestampFrequency");
        D3D12_QUERY_HEAP_DESC qhd{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, kSlots * kSlotQueries};
        check(dev_->CreateQueryHeap(&qhd, IID_PPV_ARGS(&qh_)), "CreateQueryHeap");
        qrb_ = buffer(dev_, uint64_t(kSlots) * kSlotQueries * 8, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
        void* m = nullptr;
        check(qrb_->Map(0, nullptr, &m), "Map");
        memset(m, 0, size_t(kSlots) * kSlotQueries * 8);
        qrb_->Unmap(0, nullptr);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

// The ELFs read set 0 at the low 32 bits in its user data entry with the high bits of their own code address, 32
// bytes a view: the convention of the driver's own descriptor tables, so a shader-visible heap fits (OpenRR
// D3dDevice::init). Not bound with SetDescriptorHeaps: the game's list keeps its own heaps.
bool D3dGpu::init_views(std::string& why) {
    if (vx_) return vx_->init_views(why);
    if (heap_) return true;
    if (dev_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) != 32) return why = "the descriptor size is not 32 bytes", false;
    D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kSlots * kViews, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
    // under ReShade's add-on hooks the handles of a heap are its own, not the heap's memory and address: the heap and its
    // views are then made by the device under it (the one a memory heap answers with, as create_carrier_root_signature)
    ID3D12Heap* mh = nullptr;
    ID3D12Device* native = nullptr;
    D3D12_HEAP_DESC md{D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT, {D3D12_HEAP_TYPE_DEFAULT}, 0, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS};
    if (SUCCEEDED(dev_->CreateHeap(&md, IID_PPV_ARGS(&mh)))) mh->GetDevice(IID_PPV_ARGS(&native)), mh->Release();
    why = "CreateDescriptorHeap failed";
    for (ID3D12Device* d : {dev_, native}) {
        ID3D12DescriptorHeap* h = nullptr;
        if (!d || FAILED(d->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&h)))) continue;
        const uint64_t cpu = h->GetCPUDescriptorHandleForHeapStart().ptr;
        MEMORY_BASIC_INFORMATION mi{};
        if (VirtualQuery(reinterpret_cast<void*>(cpu), &mi, sizeof mi) && mi.State == MEM_COMMIT &&
            (mi.Protect & (PAGE_READWRITE | PAGE_WRITECOMBINE | PAGE_NOCACHE))) {
            heap_ = h, heap_cpu_ = cpu, heap_gpu_ = h->GetGPUDescriptorHandleForHeapStart().ptr;
            vdev_ = d, d->AddRef(), why.clear();
            break;
        }
        h->Release();
        why = "the descriptor heap is not CPU memory (a layer wraps the device)";
    }
    if (native) native->Release();
    return heap_ != nullptr;
}

void D3dGpu::srv(ID3D12Resource* r, uint32_t index, uint32_t fmt, uint32_t state) {
    if (vx_) return vx_->view(r, index, fmt, state);
    D3D12_SHADER_RESOURCE_VIEW_DESC d{};
    d.Format = DXGI_FORMAT(fmt);
    d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    d.Texture2D.MipLevels = 1;
    vdev_->CreateShaderResourceView(r, &d, {size_t(heap_cpu_ + (uint64_t(slot_) * kViews + index) * 32)});
}

void D3dGpu::uav(ID3D12Resource* r, uint32_t index, uint32_t fmt) {
    if (vx_) return vx_->view(r, index, fmt, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
    d.Format = DXGI_FORMAT(fmt);
    d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    vdev_->CreateUnorderedAccessView(r, nullptr, &d, {size_t(heap_cpu_ + (uint64_t(slot_) * kViews + index) * 32)});
}

void D3dGpu::srv(const Buffer& t, uint32_t index, uint32_t fmt) {
    if (vx_) return vx_->view(t, index);
    srv(static_cast<ID3D12Resource*>(t.res), index, fmt);
}

void D3dGpu::uav(const Buffer& t, uint32_t index, uint32_t fmt) {
    if (vx_) return vx_->view(t, index);
    uav(static_cast<ID3D12Resource*>(t.res), index, fmt);
}

bool D3dGpu::wait_own() {
    if (fence_->GetCompletedValue() >= fv_) return true;
    HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    fence_->SetEventOnCompletion(fv_, ev);
    WaitForSingleObject(ev, 20000);
    CloseHandle(ev);
    return fence_->GetCompletedValue() >= fv_;
}

void D3dGpu::begin_own() {
    if (vx_) {
        vx_->begin_own();
        slot_ = kSlots - 1, nquery_ = 0;
        return;
    }
    begin_list();
}

void D3dGpu::begin_list() {
    if (stuck_) throw std::runtime_error("our own D3D12 queue did not finish its last list");
    std::unique_lock<std::mutex> l(own_m_);
    check(ca_->Reset(), "CommandAllocator::Reset");
    check(own_->Reset(ca_, nullptr), "CommandList::Reset");
    bind(own_, kSlots - 1);
    l.release();   // submit_list unlocks
}

void D3dGpu::submit_own(const char* what) {
    if (vx_) return vx_->submit_own();
    submit_list(what);
}

void D3dGpu::submit_list(const char* what) {
    unbind();
    const ULONGLONG t0 = GetTickCount64();
    HRESULT hr = own_->Close();
    if (SUCCEEDED(hr)) {
        ID3D12CommandList* l = own_;
        q_->ExecuteCommandLists(1, &l);
        hr = q_->Signal(fence_, ++fv_);
        if (SUCCEEDED(hr)) stuck_ = !wait_own();
    }
    own_m_.unlock();
    check(hr, "own list");
    if (hr = dev_->GetDeviceRemovedReason(); FAILED(hr)) {
        char b[160];
        snprintf(b, sizeof b, "the D3D12 device was removed (0x%08lx) while %s of ours ran, %.1f s after its submit", (unsigned long)hr, what,
                 double(GetTickCount64() - t0) / 1000);
        throw std::runtime_error(b);
    }
    // the allocator and whatever the list reads are still the GPU's: no Reset, no Release from here on
    if (stuck_) throw std::runtime_error(std::string("our own D3D12 queue did not finish ") + what + " in 20 s");
}

void D3dGpu::set_retirement_fence(ID3D12Fence* fence, uint64_t submitted_val) {
    if (vx_) return;
    if (ext_fence_ != fence) {
        if (ext_fence_) ext_fence_->Release();
        ext_fence_ = fence;
        if (ext_fence_) ext_fence_->AddRef();
    }
    if (submitted_val > ext_fv_) ext_fv_ = submitted_val;
    reap_retired();
}

void D3dGpu::reap_retired() {
    if (grave_.empty()) return;
    const bool removed = dev_ && dev_->GetDeviceRemovedReason() != S_OK;
    const uint64_t own_done = fence_ ? fence_->GetCompletedValue() : ~0ull;
    const uint64_t ext_done = ext_fence_ ? ext_fence_->GetCompletedValue() : 0;
    std::erase_if(grave_, [&](GraveItem& g) {
        if (!g.obj) return true;
        const bool own_ok = removed || g.own_fv == 0 || own_done >= g.own_fv;
        const bool ext_ok = removed || (g.needs_ext ? (ext_fence_ && ext_done >= g.ext_fv) : (g.bind_seq <= binds_));
        if (own_ok && ext_ok) {
            g.obj->Release();
            g.obj = nullptr;
            return true;
        }
        return false;
    });
}

void D3dGpu::bury(IUnknown* u) {
    if (!u) return;
    GraveItem g{};
    g.bind_seq = binds_ + kSlots + 2;
    g.own_fv = fv_;
    if (ext_fence_) {
        g.needs_ext = true;
        g.ext_fv = (cl_ && cl_ != own_) ? (ext_fv_ + 1) : ext_fv_;
    }
    g.obj = u;
    grave_.push_back(g);
    reap_retired();
}

void D3dGpu::bind(ID3D12GraphicsCommandList* cl, uint32_t slot) {
    ++binds_;
    reap_retired();
    cl_ = cl;
    slot_ = slot % kSlots;
    nquery_ = 0;
    handed_ = false;
    if (vx_) {
        vx_->begin(slot_);
        if (prof_) prof_take(), prof_stamp(0);
        return;
    }
    desc_lo_ = heap_ ? uint32_t(heap_gpu_ + uint64_t(slot_) * kViews * 32) : 0;
    bound_ = nullptr;
    dirty_ = false;
    ntracked_ = 0;
    cl_->SetComputeRootSignature(rs_);
}

void D3dGpu::bind_host(void* cmd, uint32_t slot) {
    ++binds_;
    slot_ = slot % kSlots;
    nquery_ = 0;
    vx_->begin_host(cmd, slot_);
}

void D3dGpu::unbind() {
    if (host_ && vx_) vx_->end_host();
    if (cl_ && (!moves_.empty() || (!vx_ && (dirty_ || ntracked_ > 0)))) barrier();
    if (prof_ && cl_) prof_stamp(3), cl_->ResolveQueryData(qh_, D3D12_QUERY_TYPE_TIMESTAMP, slot_ * kSlotQueries, 4, qrb_, uint64_t(slot_) * kSlotQueries * 8);
    if (cl_ && nquery_ && !vx_) cl_->ResolveQueryData(qh_, D3D12_QUERY_TYPE_TIMESTAMP, slot_ * kSlotQueries, nquery_, qrb_, uint64_t(slot_) * kSlotQueries * 8);
    cl_ = nullptr;
    bound_ = nullptr;
}

bool D3dGpu::read_stamps(uint32_t slot, std::vector<uint64_t>& ts) {
    const size_t n = ts.size();
    if (!n || n > kSlotQueries) return false;
    slot %= kSlots;
    if (vx_) return vx_->read_stamps(slot * kSlotQueries, ts);
    D3D12_RANGE r{size_t(slot) * kSlotQueries * 8, size_t(slot) * kSlotQueries * 8 + n * 8};
    uint8_t* m = nullptr;
    if (FAILED(qrb_->Map(0, &r, reinterpret_cast<void**>(&m)))) return false;
    memcpy(ts.data(), m + r.Begin, n * 8);
    bool ok = ts.front() && ts.back() && ts.back() >= ts.front();
    memset(m + r.Begin, 0, n * 8);   // for our next read only: the GPU never reads a readback heap
    const D3D12_RANGE none{};
    qrb_->Unmap(0, &none);
    return ok;
}

Buffer D3dGpu::create_tex(uint32_t w, uint32_t h, uint32_t fmt) {
    if (vx_) return vx_->create_tex(w, h, fmt);
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, w, h, 1, 1, DXGI_FORMAT(fmt), {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN,
                           D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS};
    ID3D12Resource* r = nullptr;
    check(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&r)), "texture");
    Buffer b;
    b.res = r;
    return b;
}

void D3dGpu::move(const Buffer& t, uint32_t& state, uint32_t want) {
    if (state == want) return;
    if (vx_) return void((vx_->changed(), state = want));
    auto* r = static_cast<ID3D12Resource*>(t.res);
    moves_.push_back(transition(r, D3D12_RESOURCE_STATES(state), D3D12_RESOURCE_STATES(want)));
    track_clear_res(r);
    state = want;
}

Buffer D3dGpu::create(uint64_t size, bool shared) {
    if (vx_) return vx_->create(size, shared);
    Buffer b;
    ID3D12Resource* r = buffer(dev_, size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
    b.res = r;
    b.addr = r->GetGPUVirtualAddress();
    b.size = size;
    return b;
}

Buffer D3dGpu::create_upload(uint64_t size) {
    if (vx_) return vx_->create_upload(size);
    Buffer b;
    ID3D12Resource* r = buffer(dev_, size, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
    b.res = r;
    b.addr = r->GetGPUVirtualAddress();
    b.size = size;
    check(r->Map(0, nullptr, &b.map), "Map (upload)");
    return b;
}

void D3dGpu::destroy(Buffer& b) {
    if (vx_) return vx_->free(b);
    bury(static_cast<ID3D12Resource*>(b.res));
    b = Buffer{};
}

void D3dGpu::upload(const Buffer& b, const void* src, uint64_t size, uint64_t off) {
    if (vx_) return vx_->upload(b, src, size, off);
    ID3D12Resource* up = buffer(dev_, size, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
    void* p = nullptr;
    up->Map(0, nullptr, &p);
    memcpy(p, src, size_t(size));
    up->Unmap(0, nullptr);
    try {
        begin_own();
        auto* r = static_cast<ID3D12Resource*>(b.res);
        D3D12_RESOURCE_BARRIER t = transition(r, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
        own_->ResourceBarrier(1, &t);
        own_->CopyBufferRegion(r, off, up, 0, size);
        std::swap(t.Transition.StateBefore, t.Transition.StateAfter);
        own_->ResourceBarrier(1, &t);
        submit_own("an upload");
    } catch (...) {
        if (!stuck_) up->Release();
        throw;
    }
    up->Release();
}

void D3dGpu::download(const Buffer& b, void* dst, uint64_t size, uint64_t off) {
    if (vx_) return vx_->download(b, dst, size, off);
    ID3D12Resource* rb = buffer(dev_, size, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
    try {
        begin_own();
        auto* r = static_cast<ID3D12Resource*>(b.res);
        D3D12_RESOURCE_BARRIER t = transition(r, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
        own_->ResourceBarrier(1, &t);
        own_->CopyBufferRegion(rb, 0, r, off, size);
        std::swap(t.Transition.StateBefore, t.Transition.StateAfter);
        own_->ResourceBarrier(1, &t);
        submit_own("a readback");
    } catch (...) {
        if (!stuck_) rb->Release();
        throw;
    }
    void* p = nullptr;
    rb->Map(0, nullptr, &p);
    memcpy(dst, p, size_t(size));
    rb->Unmap(0, nullptr);
    rb->Release();
}

void D3dGpu::copy_to_buffers(const std::vector<TexCopy>& cs) {
    std::vector<D3D12_RESOURCE_BARRIER> bar;
    for (const TexCopy& c : cs) {
        auto* d = vx_ ? VkExec::d3d(*c.buf) : static_cast<ID3D12Resource*>(c.buf->res);
        if (!d) throw std::runtime_error("texture copy into a buffer the list cannot reach");
        bar.push_back(transition(d, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST));
        auto* t = static_cast<ID3D12Resource*>(c.tex->resource);
        if (c.tex->state != D3D12_RESOURCE_STATE_COPY_SOURCE && std::none_of(bar.begin(), bar.end(), [&](auto& x) { return x.Transition.pResource == t; }))
            bar.push_back(transition(t, D3D12_RESOURCE_STATES(c.tex->state), D3D12_RESOURCE_STATE_COPY_SOURCE));
    }
    if (bar.empty()) return;
    if (dirty_ || ntracked_ > 0 || !moves_.empty()) barrier();
    cl_->ResourceBarrier(UINT(bar.size()), bar.data());
    for (const TexCopy& c : cs) {
        auto* t = static_cast<ID3D12Resource*>(c.tex->resource);
        D3D12_RESOURCE_DESC rd = t->GetDesc();
        rd.Alignment = 0;   // GetCopyableFootprints refuses USE_TIGHT_ALIGNMENT with an alignment
        D3D12_TEXTURE_COPY_LOCATION to{vx_ ? VkExec::d3d(*c.buf) : static_cast<ID3D12Resource*>(c.buf->res), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
        dev_->GetCopyableFootprints(&rd, 0, 1, 0, &to.PlacedFootprint, nullptr, nullptr, nullptr);
        auto& fp = to.PlacedFootprint.Footprint;
        fp.Width = c.w, fp.Height = c.h, fp.RowPitch = c.pitch;
        const D3D12_TEXTURE_COPY_LOCATION from{t, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
        const D3D12_BOX box{c.tex->x, c.tex->y, 0, c.tex->x + c.w, c.tex->y + c.h, 1};
        cl_->CopyTextureRegion(&to, 0, 0, 0, &from, &box);
    }
    for (auto& x : bar) std::swap(x.Transition.StateBefore, x.Transition.StateAfter);
    cl_->ResourceBarrier(UINT(bar.size()), bar.data());
}

void D3dGpu::copy_buffer_to_texture(const Buffer& src, uint32_t pitch, ID3D12Resource* tex, uint32_t state, uint32_t w, uint32_t h,
                                    uint32_t x0, uint32_t y0) {
    auto* s = vx_ ? VkExec::d3d(src) : static_cast<ID3D12Resource*>(src.res);
    if (!s) throw std::runtime_error("texture copy from a buffer the list cannot reach");
    if (dirty_ || ntracked_ > 0 || !moves_.empty()) barrier();
    D3D12_RESOURCE_BARRIER bar[2] = {transition(s, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE),
                                     transition(tex, D3D12_RESOURCE_STATES(state), D3D12_RESOURCE_STATE_COPY_DEST)};
    const UINT nb = state == D3D12_RESOURCE_STATE_COPY_DEST ? 1 : 2;
    cl_->ResourceBarrier(nb, bar);
    D3D12_RESOURCE_DESC rd = tex->GetDesc();
    rd.Alignment = 0;   // GetCopyableFootprints refuses USE_TIGHT_ALIGNMENT with an alignment
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
    dev_->GetCopyableFootprints(&rd, 0, 1, 0, &fp, nullptr, nullptr, nullptr);
    fp.Footprint.Width = w, fp.Footprint.Height = h, fp.Footprint.RowPitch = pitch;
    D3D12_TEXTURE_COPY_LOCATION from{s, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
    from.PlacedFootprint = fp;
    D3D12_TEXTURE_COPY_LOCATION to{tex, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
    to.SubresourceIndex = 0;
    D3D12_BOX box{0, 0, 0, w, h, 1};
    cl_->CopyTextureRegion(&to, x0, y0, 0, &from, &box);
    for (auto& t : bar) std::swap(t.Transition.StateBefore, t.Transition.StateAfter);
    cl_->ResourceBarrier(nb, bar);
}

bool D3dGpu::pure_aco_all() const {
    if (vx_ || !ext_) return false;
    std::string val;
    if (!env_string("OSR_ACO", val) || val.empty()) {
#ifdef OPENSR_PURE_ACO
        return true;
#else
        return false;
#endif
    }
    return val == "1";
}

bool D3dGpu::elf_cached(const std::string& spv_path, uint32_t subgroup) const { return !cached_elf(cache_, spv_path, subgroup).empty(); }

VkCompiler& D3dGpu::compiler() {
    if (!*compiler_) {   // the first missing ELF: a Vulkan device on the same adapter, only to compile
        auto c = std::make_unique<VkCompiler>();
        std::string e;
        if (!c->init(luid_, e)) throw std::runtime_error("Vulkan compiler: " + e);
        *compiler_ = std::move(c);
    }
    return **compiler_;
}

std::vector<uint8_t> D3dGpu::elf_of(const std::string& spv_path, uint32_t subgroup) {
    std::vector<uint8_t> elf = cached_elf(cache_, spv_path, subgroup);
    if (!elf.empty()) {
        ++hits_;
        return elf;
    }
    elf = with_stack_headroom([&] { return compiler().pipeline_elf(spv_path, subgroup); });
    if (elf.empty()) throw ElfRefused("the Vulkan driver gave no pipeline ELF for " + osr::u8::text(osr::u8::path(spv_path).stem()));
    ++misses_;
    store_elf(cache_, spv_path, subgroup, elf);
    return elf;
}

// The desc path of elf_pso is not documented as such: osr_pack made that way converts 8 x 8 known texels (f16 0 / 1 ->
// RGBA8) on our own list and the bytes are read back. Empty when they are right, else why not. rs null: the plain ELF
// call, the fallback, checked the same way. Only a PSO the driver refuses is an answer; a list that does not finish or
// a removed device is thrown (the readback was never written, and nothing more of ours should run).
std::string D3dGpu::rs_check(const std::string& pack_spv, ID3D12RootSignature* rs) {
    if (cl_) return "first kernel loaded while recording";
    Kernel k;
    k.pad = std::filesystem::exists(osr::u8::path(pack_spv).parent_path() / "rdna2.txt");
    bool ours = true;   // no memory or no device: not the ELF's fault
    try {
        const std::vector<uint8_t> e = patch_elf(elf_of(pack_spv, 32));
        AmdElfInfo info;
        elf_threads(e, info.threads);
        info.elf = e.data(), info.size = e.size();
        ID3D12PipelineState* p = nullptr;
        const HRESULT hr = elf_pso(ext_, rs, info, &p);
        ours = hr != E_OUTOFMEMORY && SUCCEEDED(dev_->GetDeviceRemovedReason());
        check(hr, "CreateComputePipelineState (ELF)");
        k.pso = p;
    } catch (const std::exception& x) {
        if (!ours) throw;
        return std::string("check: ") + x.what();
    }
    uint16_t px[64][4];
    uint32_t want[64], got[64] = {};
    for (uint32_t i = 0; i < 64; ++i) {
        for (uint32_t c = 0; c < 4; ++c) px[i][c] = c == 3 || (i >> c & 1) ? 0x3c00 : 0;
        want[i] = 0xff000000u | (i & 1 ? 0xffu : 0) | (i & 2 ? 0xff00u : 0) | (i & 4 ? 0xff0000u : 0);
    }
    Buffer src = create(sizeof px), dst = create(sizeof want);
    upload(src, px, sizeof px);
    const struct { uint64_t src, dst; uint32_t pitch; int32_t w, h, spitch, fmt; } pc{src.addr, dst.addr, 32, 8, 8, 8, 1};
    begin_own();
    dispatch(k, &pc, sizeof pc, 1);
    submit_own("the pipeline check's dispatch");
    download(dst, got, sizeof got);
    destroy(k), destroy(src), destroy(dst);
    return memcmp(got, want, sizeof want) ? "check: wrong output" : "";
}

Kernel D3dGpu::load(const std::string& spv_path, uint32_t subgroup, bool aco) {
    return with_stack_headroom([&] { return load_impl(spv_path, subgroup, aco); });
}

Kernel D3dGpu::load_impl(const std::string& spv_path, uint32_t subgroup, bool aco) {
    // Under Pure-ACO (OPENSR_PURE_ACO / OSR_ACO=1), each kernel uses its pinned offline wave size;
    // the LLPC wave-width overrides (OSR_K_WAVE32, OSR_K_IN64, OSR_RRL_WAVE32) and `aco` flag apply under LLPC only.
    (void)aco;
    const std::filesystem::path sp = osr::u8::path(spv_path);
    const std::filesystem::path sp_dir = sp.parent_path();
    if (vx_) return vx_->load(spv_path, subgroup, std::filesystem::exists(sp_dir / L"rdna2.txt"));
    std::string note;
    if (!rs_fail_.empty()) throw ElfRefused(rs_fail_);   // the views' check catches it, the next kernel must not go on without one
    const std::filesystem::path pack_path = sp_dir / L"osr_pack.spv";
    const std::string pack_u8 = osr::u8::text(pack_path);
    if (rs_pso_ < 0) {   // the first kernel of the device decides for all (OSR_ELF_ONLY: the plain ELF call, tests and A/B)
        rs_pso_ = 0;
        const std::string why = getenv("OSR_ELF_ONLY") ? "OSR_ELF_ONLY" : rs_check(pack_u8, rs_);
        if (why.starts_with("check: "))   // the fallback is checked too: no ELF path that works, the Vulkan executor
            if (const std::string plain = rs_check(pack_u8, nullptr); !plain.empty())
                throw ElfRefused(rs_fail_ = "pipeline checks failed (root signature: " + why + "; plain ELF: " + plain + ")");
        rs_pso_ = why.empty();
        if (!why.empty()) note = "PSOs without root signature (" + why + ")";
    }
    // our root signature on the PSO after a passed check; this kernel alone through the plain ELF call if that fails
    auto make = [&](AmdElfInfo& i, ID3D12PipelineState** p) {
        if (rs_pso_ == 1) {
            if (SUCCEEDED(elf_pso(ext_, rs_, i, p)) && *p) return S_OK;
            *p = nullptr;
            note = "PSO without root signature";
        }
        return elf_pso(ext_, nullptr, i, p);
    };

    Kernel k;
    k.name = osr::u8::text(sp.stem());
    k.views = views_kernel(k.name);
    const bool is_rdna3_set = std::filesystem::exists(sp_dir / L"rdna3.txt");
    const bool is_rdna2_set = std::filesystem::exists(sp_dir / L"rdna2.txt");
    const bool is_lds_set = std::filesystem::exists(sp_dir / L"lds.txt");
    k.pad = is_rdna2_set;
    if (k.views && !heap_) throw std::runtime_error(k.name + ": views kernel without a descriptor heap");

    // RDNA4 (gfx1201 / gfx1200) strict Pure-ACO path via template ELF splicing:
    // ONLY osr_pack.spv is compiled/cached as a tiny relocation-free template (once for wave=32 and once for wave=64).
    // ZERO per-shader LLPC compilation and ZERO silent LLPC fallback on RDNA4.
    // RDNA3 (shaders-gfx11/), RDNA2, and lds-test sets stay on LLPC untouched.
    if (!is_rdna3_set && !is_rdna2_set && !is_lds_set && std::filesystem::exists(pack_path)) {
        const std::vector<uint8_t> tmpl32 = elf_of(pack_u8, 32);
        const uint32_t gpu_mach = elf_mach(tmpl32);
        if (aco::is_gfx12(gpu_mach)) {
            if (aco_select_rdna4(k.name) == AcoSelect::StrictAco) {
                try {
                    const char* target = aco_target_name(gpu_mach);
                    uint32_t expected_mach = gpu_mach;
                    std::filesystem::path aco_root;
#ifdef OPENSR_TEST_HOOKS
                    std::string env_tgt, env_dir;
                    if (env_string("OSR_ACO_TARGET", env_tgt) && !env_tgt.empty()) {
                        expected_mach = aco_target_mach(env_tgt.c_str());
                        aco::require(expected_mach != 0, "unsupported offline ACO target");
                        target = aco_target_name(expected_mach);
                    }
                    if (env_string("OSR_ACO_DIR", env_dir) && !env_dir.empty()) {
                        aco_root = osr::u8::path(env_dir);
                    }
#endif
                    aco::require(target != nullptr, "no offline ACO target for GPU");
                    if (aco_root.empty()) {
                        const std::filesystem::path pkg_root = sp_dir.parent_path() / L"aco" / osr::u8::wide(target);
                        const std::filesystem::path flat_root = sp_dir / L"aco" / osr::u8::wide(target);
                        aco_root = std::filesystem::exists(pkg_root / L"manifest.msgpack")
                                       ? pkg_root
                                       : (std::filesystem::exists(flat_root / L"manifest.msgpack") ? flat_root : pkg_root);
                    }
                    const auto manifest = load_aco_manifest(aco_root, target);
                    std::vector<uint8_t> spv;
                    if (!read_all(sp, spv) || spv.empty()) throw std::runtime_error("cannot open SPIR-V: " + spv_path);
                    const uint64_t spv_h = aco::hash(spv.data(), spv.size());
                    const std::string key = hex(spv_h);
                    auto it = manifest->records.find(key);
                    if (it == manifest->records.end()) throw std::runtime_error("no ACO record in manifest for spv=" + key);
                    const AcoManifestEntry& entry = it->second;
                    const char* expected_layout = tex_kernel(k.name) ? "tex" : k.views ? "views" : "bda";
                    aco::require(entry.layout == expected_layout, "ACO record layout mismatch");
                    std::vector<uint8_t> rb;
                    const std::filesystem::path rp = aco_root / osr::u8::path(entry.record);
                    if (!read_all(rp, rb)) throw std::runtime_error("missing ACO record: " + osr::u8::text(rp));
                    const aco::Record r = aco::Record::parse(rb);
                    aco::require(r.spv_hash == spv_h, "ACO record spv_hash mismatch");
                    aco::require(hex(r.code_hash) == entry.code_hash, "ACO record code_hash mismatch");
                    aco::require(r.mach == expected_mach, "ACO record target arch mismatch");
                    aco::require(r.wave == entry.wave_size, "ACO record wave_size mismatch");
                    aco::require(r.push_bytes <= kMaxPushBytes, "ACO record push_bytes exceeds root signature");
                    aco::require(r.set0 < 0 || k.views, "ACO record reads set 0 but kernel has no views");

                    const std::vector<uint8_t> tmpl = (r.wave == 32) ? tmpl32 : elf_of(pack_u8, r.wave);
                    const uint32_t tmpl_mach = elf_mach(tmpl);
#ifdef OPENSR_TEST_HOOKS
                    aco::require(aco::is_gfx12(tmpl_mach), "ACO template ELF mach mismatch");
#else
                    aco::require(tmpl_mach == expected_mach, "ACO template ELF mach mismatch");
#endif
                    std::vector<uint8_t> spliced;
                    try {
                        spliced = aco::splice(tmpl, r, entry.workgroup);
                    } catch (const std::exception& x) {
                        if (const HRESULT removed = dev_->GetDeviceRemovedReason(); FAILED(removed)) {
                            char hr_buf[16];
                            snprintf(hr_buf, sizeof hr_buf, "0x%08lx", (unsigned long)removed);
                            throw std::runtime_error(k.name + ": the D3D12 device was removed (" + hr_buf + ") while loading ACO (" + x.what() + ")");
                        }
                        throw ElfRefused(k.name + ": " + x.what());
                    }
                    AmdElfInfo info;
                    info.elf = spliced.data();
                    info.size = spliced.size();
                    std::copy(entry.workgroup.begin(), entry.workgroup.end(), info.threads);
                    ID3D12PipelineState* pso = nullptr;
                    const HRESULT hr = make(info, &pso);
                    if (FAILED(hr) || !pso) {
                        release(pso);
                        char b[64];
                        snprintf(b, sizeof b, "ACO ELF pipeline failed (0x%08lx)", (unsigned long)hr);
                        if (hr == E_OUTOFMEMORY || FAILED(dev_->GetDeviceRemovedReason())) throw std::runtime_error(b);
                        throw ElfRefused(k.name + ": the driver refused the ACO ELF (" + b + ")");
                    }
                    pso->SetName(sp.stem().wstring().c_str());
                    k.aco = true;
                    k.compiler = "ACO " + key + " w" + std::to_string(r.wave);
                    if (!note.empty()) k.compiler += ", " + note;
                    k.pso = pso;
                    return k;
                } catch (const ElfRefused&) {
                    throw;
                } catch (const std::exception& x) {
                    if (const HRESULT removed = dev_->GetDeviceRemovedReason(); FAILED(removed)) {
                        char hr_buf[16];
                        snprintf(hr_buf, sizeof hr_buf, "0x%08lx", (unsigned long)removed);
                        throw std::runtime_error(k.name + ": the D3D12 device was removed (" + hr_buf + ") while loading ACO (" + x.what() + ")");
                    }
                    throw std::runtime_error(k.name + ": required ACO: " + x.what());
                }
            }
            k.compiler = "LLPC (OSR_ACO=0)";
        }
    }

    // LLPC path: RDNA3 (shaders-gfx11/), RDNA2/lds sets, or explicit opt-in OSR_ACO=0 A/B mode on RDNA4.
    std::vector<uint8_t> elf = elf_of(spv_path, subgroup);
    AmdElfInfo info;
    elf_threads(elf, info.threads);
    std::vector<uint8_t> patched;
    try {
        patched = patch_elf(elf);
    } catch (const std::exception& x) {
        throw ElfRefused(k.name + ": " + x.what());
    }
    static const char* const trim = getenv("OSR_ELF_TRIM");   // 0: the driver's code as it came
    if (const uint32_t m = elf_mach(patched); (m == 0x48 || m == 0x4e) && !(trim && *trim == '0')) elf_trim(patched);
    info.elf = patched.data();
    info.size = patched.size();
    ID3D12PipelineState* pso = nullptr;
    const HRESULT hr = make(info, &pso);
    if (hr == E_OUTOFMEMORY || FAILED(dev_->GetDeviceRemovedReason())) check(hr, ("ELF pipeline " + k.name).c_str());
    if (FAILED(hr) || !pso) throw ElfRefused("the driver refused the ELF of " + k.name);
    pso->SetName(sp.stem().wstring().c_str());
    if (!note.empty()) k.compiler = k.compiler.empty() ? note : k.compiler + ", " + note;
    k.pso = pso;
    return k;
}

void D3dGpu::destroy(Kernel& k) {
    if (vx_) return vx_->free(k);
    bury(static_cast<ID3D12PipelineState*>(k.pso));
    k = Kernel{};
}

void D3dGpu::dispatch(const Kernel& k, const void* push, uint32_t push_size, uint32_t gx, uint32_t gy, uint32_t gz) {
    if (vx_) return vx_->dispatch(k, push, push_size, gx, gy, gz);
    if (!cl_) throw std::runtime_error("D3dGpu: recording outside bind()");
    if (dirty_ || ntracked_ > 0 || !moves_.empty()) barrier();   // every dispatch sees the previous ones (the chain is a strict sequence)
    if (bound_ != &k) cl_->SetPipelineState(static_cast<ID3D12PipelineState*>(k.pso)), bound_ = &k;
    uint32_t rc[kRootDwords];
    root_constants(push, push_size, rc, k.aco, k.pad);
    if (k.views) rc[61] = desc_lo_;
    cl_->SetComputeRoot32BitConstants(0, kRootDwords, rc, 0);
    if (gx && gy && gz) cl_->Dispatch(gx, gy, gz);
    dirty_ = true;
}

void D3dGpu::track_clear_res(ID3D12Resource* r) {
    for (uint32_t i = 0; i < ntracked_; ++i) {
        if (tracked_[i].res == r) {
            tracked_[i].flags = 0;
            return;
        }
    }
}

void D3dGpu::dispatch_sync(const Kernel& k, const void* push, uint32_t push_size, uint32_t gx, uint32_t gy, uint32_t gz,
                           std::initializer_list<ID3D12Resource*> reads, std::initializer_list<ID3D12Resource*> writes) {
    if (vx_) return vx_->dispatch(k, push, push_size, gx, gy, gz);
    if (!cl_) throw std::runtime_error("D3dGpu: recording outside bind()");
    if (dirty_ || !moves_.empty()) {
        barrier();
    } else {
        D3D12_RESOURCE_BARRIER bars[32];
        uint32_t nbar = 0;
        bool need_global = false;
        auto push_bar = [&](ID3D12Resource* r) {
            for (uint32_t j = 0; j < nbar; ++j)
                if (bars[j].UAV.pResource == r) return;
            if (nbar >= 32) { need_global = true; return; }
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
            b.UAV.pResource = r;
            bars[nbar++] = b;
        };
        for (ID3D12Resource* r : reads) {
            if (!r) continue;
            for (uint32_t i = 0; i < ntracked_; ++i) {
                if (tracked_[i].res == r && (tracked_[i].flags & 2u)) { push_bar(r); break; }
            }
        }
        for (ID3D12Resource* w : writes) {
            if (!w) continue;
            for (uint32_t i = 0; i < ntracked_; ++i) {
                if (tracked_[i].res == w && tracked_[i].flags != 0u) { push_bar(w); break; }
            }
        }
        if (need_global) {
            barrier();
        } else if (nbar > 0) {
            cl_->ResourceBarrier(nbar, bars);
            for (uint32_t j = 0; j < nbar; ++j) track_clear_res(bars[j].UAV.pResource);
        }
    }
    if (bound_ != &k) cl_->SetPipelineState(static_cast<ID3D12PipelineState*>(k.pso)), bound_ = &k;
    uint32_t rc[kRootDwords];
    root_constants(push, push_size, rc, k.aco, k.pad);
    if (k.views) rc[61] = desc_lo_;
    cl_->SetComputeRoot32BitConstants(0, kRootDwords, rc, 0);
    if (gx && gy && gz) cl_->Dispatch(gx, gy, gz);
    auto record = [&](ID3D12Resource* r, uint8_t bit) {
        if (!r) return;
        for (uint32_t i = 0; i < ntracked_; ++i) {
            if (tracked_[i].res == r) { tracked_[i].flags |= bit; return; }
        }
        if (ntracked_ >= kMaxTracked) {
            barrier();
        }
        tracked_[ntracked_++] = {r, bit};
    };
    for (ID3D12Resource* r : reads) record(r, 1u);
    for (ID3D12Resource* w : writes) record(w, 2u);
}

void D3dGpu::barrier() {
    if (vx_) return vx_->barrier();
    if (!cl_) return;
    D3D12_RESOURCE_BARRIER u{};
    u.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    moves_.push_back(u);
    cl_->ResourceBarrier(UINT(moves_.size()), moves_.data());
    moves_.clear();
    dirty_ = false;
    ntracked_ = 0;
}

void D3dGpu::independent() {
    if (vx_) return vx_->independent();
    dirty_ = false;
}

void D3dGpu::stamp() {
    if (vx_ && vx_->vkd3d && cl_ && (!nquery_ || handed_)) return vx_->stamp_list(cl_, slot_ * kSlotQueries + nquery_, !nquery_), void(++nquery_);
    if (vx_) {
        if (nquery_ < kSlotQueries && vx_->stamp(slot_ * kSlotQueries + nquery_)) ++nquery_;
        return;
    }
    if (cl_ && nquery_ < kSlotQueries) cl_->EndQuery(qh_, D3D12_QUERY_TYPE_TIMESTAMP, slot_ * kSlotQueries + nquery_++);
}

void D3dGpu::handover(LostFrame frame) {
    if (!vx_) return;
    if (!vx_->vkd3d) stamp();   // the frame's last timestamp: the output copy after it is the game's queue's
    prof_stamp(1);
    vx_->handover(cl_, frame);
    handed_ = true;
    prof_stamp(2);   // into the continuation
}

bool D3dGpu::init_vk(const std::string& pack_spv, std::function<void(const char*)> log, std::string& err) {
    log_ = std::move(log);
    auto say = [&](const char* s) {
        if (log_) log_(s);
    };
    say("Vulkan executor: stage 1, the Vulkan device (vkd3d-proton's through its interop, else the game's adapter's by LUID)");
    auto x = std::make_unique<VkExec>();
    if (!x->init(dev_, cache_, err)) return false;
    char b[512];
    snprintf(b, sizeof b, "Vulkan executor: %s, driver %s%s", x->name.c_str(), x->driver_info.c_str(),
             x->vkd3d ? " (vkd3d-proton interop: its own device, no shared handles)" : "");
    say(b);
    if (!x->note.empty()) say(("Vulkan executor: " + x->note).c_str());
    vx_ = std::move(x);
    d3d_freq_ = ts_freq_;
    ts_freq_ = vx_->frequency;
    if (vx_->profile) {
        prof_ = std::make_shared<Prof>();
        prof_->file = getenv("OSR_VK_PROFILE"), prof_->device = vx_->name;
    }
    {
        std::lock_guard<std::mutex> l(g_slog_m);
        g_slog = &log_;
    }
    split::set_log(split_sink);
    const bool vkd3d = vx_->vkd3d;
    if (vkd3d) {
        say("Vulkan executor: stage 2 not needed: the kernels are recorded into the game's command list itself (no cut)");
    } else {
        say("Vulkan executor: stage 2, hooks for the command-list cut");
        std::string why;
        split::prepare(own_, &why);   // hooks the list, queue and device classes; own_ is followed from its next Reset
        if (split::disabled()) {
            err = "the command-list cut is not possible here: " + why;
            vx_.reset();
            return false;
        }
        HMODULE self = nullptr;   // the hooks point into this module: never unloaded from here on
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN, reinterpret_cast<LPCWSTR>(&split::prepare), &self);
    }
    // once per adapter in the process (a game recreates the feature on every resolution change, and the queue a cut
    // list ran on is kept by the hooks for good)
    static std::mutex vm;
    static std::map<uint64_t, std::string> verdicts;
    const LUID l = dev_->GetAdapterLuid();
    const uint64_t key = (uint64_t(uint32_t(l.HighPart)) << 32) | l.LowPart;
    std::lock_guard<std::mutex> g(vm);
    err.clear();
    if (auto it = verdicts.find(key); it != verdicts.end()) {
        err = it->second;
        say(err.empty() ? "Vulkan executor: stages 3 and 4 passed earlier in this process" : "Vulkan executor: stages 3 and 4 failed earlier in this process");
    } else {
        for (int cut = 0; cut < 2 && err.empty(); ++cut) {
            say(!cut    ? "Vulkan executor: stage 3, osr_pack 8x8 on Vulkan alone"
                : vkd3d ? "Vulkan executor: stage 4, osr_pack 8x8 from D3D12 through Vulkan back to D3D12 (recorded into our own list through the interop)"
                        : "Vulkan executor: stage 4, osr_pack 8x8 from D3D12 through Vulkan back to D3D12 (a cut of our own list)");
            err = vk_check(pack_spv, cut != 0);
        }
        verdicts[key] = err;
    }
    if (!err.empty()) {
        vx_.reset();
        return false;
    }
    if (vkd3d) snprintf(b, sizeof b, "Vulkan executor: ready (vkd3d-proton interop, buffers: %s)", vx_->buffer_handles);
    else snprintf(b, sizeof b, "Vulkan executor: ready (fences imported as %s handles, buffers: %s)", vx_->fence_handles, vx_->buffer_handles);
    say(b);
    return true;
}

// osr_pack on 8 x 8 known texels (f16 0 / 1 -> RGBA8), as rs_check: on Vulkan alone, or with the texels copied in by a
// D3D12 list and the result copied out by its second half, the list cut between (the path of a game's frame)
std::string D3dGpu::vk_check(const std::string& pack_spv, bool cut) {
    Kernel k;
    Buffer src, dst;
    ID3D12Resource *up = nullptr, *rb = nullptr;
    bool idle = true;
    std::string why;
    uint16_t px[64][4];
    uint32_t want[64], got[64] = {};
    for (uint32_t i = 0; i < 64; ++i) {
        for (uint32_t c = 0; c < 4; ++c) px[i][c] = c == 3 || (i >> c & 1) ? 0x3c00 : 0;
        want[i] = 0xff000000u | (i & 1 ? 0xffu : 0) | (i & 2 ? 0xff00u : 0) | (i & 4 ? 0xff0000u : 0);
    }
    try {
        k = load(pack_spv, 32);
        src = create(sizeof px, cut), dst = create(sizeof want, cut);
        const struct { uint64_t src, dst; uint32_t pitch; int32_t w, h, spitch, fmt; } pc{src.addr, dst.addr, 32, 8, 8, 8, 1};
        if (!cut) {
            upload(src, px, sizeof px);
            begin_own();
            dispatch(k, &pc, sizeof pc, 1);
            submit_own();
            download(dst, got, sizeof got);
        } else {
            up = buffer(dev_, sizeof px, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
            rb = buffer(dev_, sizeof got, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
            void* m = nullptr;
            check(up->Map(0, nullptr, &m), "Map");
            memcpy(m, px, sizeof px);
            up->Unmap(0, nullptr);
            check(ca_->Reset(), "CommandAllocator::Reset");
            check(own_->Reset(ca_, nullptr), "CommandList::Reset");
            if (std::string w; !can_cut(own_, w)) throw std::runtime_error("our own list cannot be cut: " + w);
            auto* s = VkExec::d3d(src);
            auto* d = VkExec::d3d(dst);
            bind(own_, 0);
            D3D12_RESOURCE_BARRIER t = transition(s, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            own_->ResourceBarrier(1, &t);
            own_->CopyBufferRegion(s, 0, up, 0, sizeof px);
            std::swap(t.Transition.StateBefore, t.Transition.StateAfter);
            own_->ResourceBarrier(1, &t);
            dispatch(k, &pc, sizeof pc, 1);
            handover();
            t = transition(d, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
            own_->ResourceBarrier(1, &t);
            own_->CopyBufferRegion(rb, 0, d, 0, sizeof got);
            std::swap(t.Transition.StateBefore, t.Transition.StateAfter);
            own_->ResourceBarrier(1, &t);
            unbind();
            check(own_->Close(), "CommandList::Close");
            ID3D12CommandList* l = own_;
            q_->ExecuteCommandLists(1, &l);
            check(q_->Signal(fence_, ++fv_), "Signal");
            if (fence_->GetCompletedValue() < fv_) {
                HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
                fence_->SetEventOnCompletion(fv_, ev);
                idle = WaitForSingleObject(ev, 20000) == WAIT_OBJECT_0;
                CloseHandle(ev);
            }
            check(dev_->GetDeviceRemovedReason(), "the D3D12 device was removed");
            if (!idle) throw std::runtime_error("the D3D12 queue did not finish in 20 s (waiting for the Vulkan side)");
            check(rb->Map(0, nullptr, &m), "Map");
            memcpy(got, m, sizeof got);
            rb->Unmap(0, nullptr);
        }
        if (memcmp(got, want, sizeof want)) why = "wrong output";
    } catch (const std::exception& e) {
        why = e.what();
        if (cl_) unbind();
    }
    if (k.pso) destroy(k);
    if (src.res) destroy(src);
    if (dst.res) destroy(dst);
    if (idle) {   // else the queue may still read them: kept
        if (up) up->Release();
        if (rb) rb->Release();
    }
    const char* path = vx_ && vx_->vkd3d ? " (vkd3d-proton interop)" : "";
    return why.empty() ? why : std::string(cut ? "D3D12 -> Vulkan -> D3D12 check" : "Vulkan check") + path + ": " + why;
}

bool D3dGpu::init_host(const OsrVkDevice& vd, const uint8_t luid[8], std::unique_ptr<VkCompiler>* compiler, const std::wstring& cache,
                       const std::string& pack_spv, std::function<void(const char*)> log, std::string& err) {
    host_ = true;
    memcpy(luid_, luid, sizeof luid_);
    compiler_ = compiler;
    cache_ = cache;
    log_ = std::move(log);
    auto x = std::make_unique<VkExec>();
    if (!x->init_host(vd, cache, err)) return false;
    char b[512];
    snprintf(b, sizeof b, "Vulkan host: %s, driver %s, the game's device%s%s", x->name.c_str(), x->driver_info.c_str(), x->coopmat ? ", matrices" : "",
             x->fp8 ? ", FP8" : "");
    if (log_) log_(b);
    vx_ = std::move(x);
    ts_freq_ = vx_->frequency;
    err = vk_check(pack_spv, false);   // the features and the buffer addresses arrived: osr_pack on known texels, our queue
    if (!err.empty()) vx_.reset();
    else if (log_ && !vx_->note.empty()) log_(("Vulkan host: kernels " + vx_->note).c_str());
    return err.empty();
}

}  // namespace osr
