// SPDX-License-Identifier: GPL-3.0-or-later
// The runtime context shared by the models (runtime.cpp: C API, device, inputs, output, timing) and the model
// interface. Models: model_k.cpp (preset K, PaddedWindow), model_rrl.cpp (presets L and M, RRLite).
// Ownership for parallel work: docs/../OpenSR/COORD-KLM.md.
#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>

#include "opensr_api.h"

#include "cache_keys.hpp"
#include "gpu.hpp"
#include "path_u8.hpp"
#include "weights.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace osr {

enum Fmt { F_NONE = 0, F_RGBA8 = 1, F_BGRA8, F_RGB10A2, F_RGBA16F, F_RG16F, F_RG32F, F_R32F, F_R16F, F_R16, F_R11G11B10F, F_RGBA32F, F_D24, F_RGB9E5 };
Fmt fmt_of(DXGI_FORMAT f);
uint32_t bpp(Fmt f);
bool probe_typed_uav_store(ID3D12Device* dev, DXGI_FORMAT f);
inline uint32_t pitch_of(uint32_t w, Fmt f) { return (w * bpp(f) + 255u) & ~255u; }
inline uint32_t gdiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
float half_val(double x);   // the f16 value of x (round to nearest), as a float

// push constants: u64 addresses 8-aligned, 4-byte scalars in order (std430 / scalar push blocks of the kernels)
struct PC {
    uint8_t b[256] = {};
    uint32_t n = 0;
    PC& a(const Buffer& x, uint64_t off = 0) { return a(x.addr + off); }
    PC& a(uint64_t v) {
        n = (n + 7) & ~7u;
        memcpy(b + n, &v, 8), n += 8;
        return *this;
    }
    PC& i(int32_t v) { memcpy(b + n, &v, 4), n += 4; return *this; }
    PC& u(uint32_t v) { memcpy(b + n, &v, 4), n += 4; return *this; }
    PC& f(float v) { memcpy(b + n, &v, 4), n += 4; return *this; }
};

// parameter block writer (byte offsets of the kernels' blocks)
struct Blk {
    uint8_t* p;
    void f2(uint32_t o, double x, double y) { float v[2] = {float(x), float(y)}; memcpy(p + o, v, 8); }
    void f1(uint32_t o, double x) { float v = float(x); memcpy(p + o, &v, 4); }
    void i(uint32_t o, std::initializer_list<int32_t> v) { memcpy(p + o, v.begin(), 4 * v.size()); }
    void a(uint32_t o, uint64_t x) { memcpy(p + o, &x, 8); }
};

struct OsrContext;

// One model (preset family) inside a context. create() runs once from OsrContext::create (device ready, sizes set);
// evaluate() records the model's part of the frame between the input copies and the output copy: it reads the
// ingested buffers "color" / "depth" / "mv" / "expo" and writes the output f16x4 buffer "out" (opitch pixels per
// row), calling c.gpu->stamp() twice (after its input stage and after its network) so GetInfo keeps 4 parts.
struct Model {
    virtual ~Model() = default;
    virtual void create(OsrContext& c, const std::wstring& dlss) = 0;
    virtual void evaluate(OsrContext& c, const OsrFrame& fr, bool reset, uint32_t slot) = 0;
    virtual uint32_t preset() const = 0;
    virtual void destroy(OsrContext&) {}
    virtual void stats(OsrContext&) {}   // tests: logs the buffers the previous frame left (before this frame's recording)
    // creation flags the model takes (throws std::invalid_argument on the rest); by default HDR colour and motion
    // vectors at render resolution only. MV at output resolution: the "mv" buffer is output sized.
    virtual void check_flags(uint32_t flags) const {
        if (!(flags & OSR_CREATE_HDR)) throw std::invalid_argument("LDR colour is not supported yet (ldr kernel variants not ported)");
        if (!(flags & OSR_CREATE_MV_LOW_RES)) throw std::invalid_argument("display-resolution motion vectors are not supported yet (mvhi kernel variants not ported)");
    }
    virtual bool needs_depth(uint32_t) const { return true; }
    virtual bool needs_host_exposure() const { return true; }
    // whether its kernels have *_v variants that read colour / depth / motion through views and store the output
    // (OsrContext::direct_in / direct_out per frame); by default the copies only
    virtual bool views(uint32_t) const { return false; }
    // whether those include the inputs (else only the output is stored through a view, the inputs are copied), and
    // whether the output is stored through its view also on a frame whose inputs are copied (no view for one of them)
    virtual bool views_in(uint32_t f) const { return views(f); }
    virtual bool views_out_alone() const { return false; }
};
std::unique_ptr<Model> make_model_k();
std::unique_ptr<Model> make_model_rrl(uint32_t preset);
// weights / version checks of each model for OsrApi::Check (throws on refusal)
void check_k_weights(const std::wstring& dlss);
void check_rrl_weights(const std::wstring& dlss, uint32_t preset);

struct OsrContext {
    std::mutex m;
    FILE* logf = nullptr;
    std::unique_ptr<VkCompiler> vkc;   // made only when an ELF is missing from the cache
    std::string gpu_name;
    std::unique_ptr<D3dGpu> gpu;
    std::unique_ptr<Model> model;
    std::map<std::string, Kernel> k;
    std::filesystem::path spv;
    std::wstring cache_root;   // ci.cache_dir or the default: also where the places of another build's weights are kept
    bool rdna3 = false;   // spv holds the kernels built for RDNA3's fragment layout (marker rdna3.txt, CMake OSR_GFX11)
    bool rdna2 = false;   // spv holds the RX 6000 kernels, no matrix instructions (marker rdna2.txt, CMake OSR_RDNA2)
    uint32_t mw = 0, mh = 0, ow = 0, oh = 0, nw = 0, nh = 0, opitch = 0, flags = 0;
    uint32_t options = 0;   // OsrCreateOptions; without OSR_OPTION_GIVEN the environment decides
    // this frame's output format; a model that stores it itself into "raw_out" (rows of pitch_of bytes) sets
    // out_packed in evaluate() and the osr_pack pass is skipped
    Fmt ofmt = F_RGBA16F;
    bool out_packed = false;
    uint64_t raw_out_addr = 0;          // cached GPU VA of "raw_out" for the current frame (avoids map lookup in evaluate)
    ID3D12Resource* raw_out_res = nullptr;
    bool weights_by_content = false;   // the DLL is another build of 310.9.16 (dll_find.cpp)
    bool views_ok = false;                       // the model's *_v kernels may run (create-time check passed)
    bool tex_hist_ok = false;                    // T2-a: Texture2D + HW immutable linear sampler probe passed
    bool rgba16f_uav_ok = false;                 // TYPED_UNORDERED_ACCESS_VIEW | UAV_TYPED_STORE for RGBA16F
    bool rgb9e5_uav_ok = false;                  // TYPED_UNORDERED_ACCESS_VIEW | UAV_TYPED_STORE for R9G9B9E5_SHAREDEXP
    bool direct_in = false, direct_out = false;  // this frame: inputs read through views, output stored through one
    int last_path = 0;                           // logged when it changes
    uint64_t skipped = 0;                        // Vulkan executor: frames whose list could not be cut yet
    std::map<std::string, Buffer> b;
    Buffer prm;   // upload ring: per slot kSlotBytes
    static constexpr uint32_t kSlotBytes = 1024;
    uint64_t frames = 0;
    OsrInfo info{};
    double ms_sum = 0, parts_sum[4] = {};
    uint32_t ms_n = 0;

    ~OsrContext();
    void log(const char* fmt, ...);
    Buffer& B(const std::string& n) { return b.at(n); }
    // the buffers the game's list copies into or out of (runtime.cpp: ingest, output)
    static bool shared(const std::string& n) { return n == "color" || n == "depth" || n == "mv" || n == "out" || !n.compare(0, 4, "raw_"); }
    Buffer& mk(const std::string& n, uint64_t size) {
        auto& x = b[n];
        if (!x.res) x = gpu->create(size, shared(n));
        return x;
    }
    void ensure(const std::string& n, uint64_t size) {
        auto& x = b[n];
        if (x.res && x.size >= size) return;
        if (x.res) gpu->destroy(x);
        x = gpu->create(size, shared(n));
    }
    const Kernel& K(const std::string& n) {
        auto it = k.find(n);
        if (it != k.end()) return it->second;
        Kernel& x = k[n] = gpu->load(osr::u8::text(spv / osr::u8::path(n + ".spv")), 32);
        if (!x.compiler.empty()) log("kernel %s: %s", n.c_str(), x.compiler.c_str());
        return x;
    }
    void run(const std::string& n, uint32_t gx, uint32_t gy, const PC& pc) { gpu->dispatch(K(n), pc.b, pc.n, gx, gy, 1); }
    uint8_t* slot_ptr(uint32_t slot) { return static_cast<uint8_t*>(prm.map) + uint64_t(slot) * kSlotBytes; }
    uint64_t slot_addr(uint32_t slot) const { return prm.addr + uint64_t(slot) * kSlotBytes; }

    void create(const OsrCreateInfo& ci);
    void evaluate(const OsrFrame& fr, ID3D12GraphicsCommandList* cl);
    void ingest(const OsrTexture& t, const char* raw, const char* dst, int mode, uint32_t w, uint32_t h, float scale = 1.0f);
    std::string check_views();
    std::string check_sampler_views();
    uint32_t plan_views(const OsrFrame& fr, D3D12_RESOURCE_BARRIER* back);
};

}  // namespace osr
