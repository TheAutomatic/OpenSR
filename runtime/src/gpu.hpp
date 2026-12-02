// SPDX-License-Identifier: GPL-3.0-or-later
// Copied from OpenFG runtime/src/gpu.hpp (ours, commit d6d22ad). The kernels on the host's D3D12 device. As OpenRR (OpenNR-Denoiser, ours, commit 3d36ea5,
// gpu/include/opennr_rr/d3d12.hpp + gpu/src/d3d12.cpp, docs/FASE10-D3D12-RUNTIME.md): the pipeline ELF the AMD
// Vulkan driver builds for our SPIR-V goes to the AMD D3D12 driver (IAmdExtD3DDevice5::CreateComputePipelineFromElf)
// with the push constants moved to root constants; buffers are reached by GPU virtual address, no descriptor heap.
// Trimmed here: no image views, no sampler table, no indirect dispatch.
#pragma once
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

struct ID3D12Device;
struct ID3D12CommandQueue;
struct ID3D12CommandAllocator;
struct ID3D12GraphicsCommandList;
struct ID3D12Fence;
struct ID3D12RootSignature;
struct ID3D12QueryHeap;
struct ID3D12Resource;
struct ID3D12DescriptorHeap;
struct IUnknown;

namespace osr {

struct Buffer {
    void* res = nullptr;   // ID3D12Resource*
    uint64_t addr = 0;
    uint64_t size = 0;
    void* map = nullptr;   // upload buffers: persistently mapped
};

struct Tex2D {
    void* res = nullptr;   // ID3D12Resource*
    uint32_t w = 0, h = 0;
    uint32_t fmt = 0;      // DXGI_FORMAT
    uint32_t state = 0;    // current D3D12_RESOURCE_STATES (initial COMMON = 0)
};

struct Kernel {
    void* pso = nullptr;   // ID3D12PipelineState*
    std::string name;
    bool views = false;    // name ends in "_v": set 0 = the views of the bound recording (root constant 61)
    bool aco = false;      // ACO machine code (aco_pal.hpp): push dwords 0..60 in root constants 0..60, in order
    std::string compiler;  // for the log when ACO was asked for: "ACO <record>" or "LLPC (<why>)"; empty otherwise
};

// Kernels named *_v read set 0: kViewSrvs sampled images (binding 0), then 2 storage images (binding 1, legacy
// OpenRR layout); kernels named *_tv / *_tbv extend binding 1 to kViewUavs (8) storage images and bind an immutable
// linear-clamp sampler at binding 2. Every descriptor is 32 bytes; slots 0..17 share identical offsets across both.
constexpr uint32_t kViewSrvs = 16, kViewUavs = 8, kViews = kViewSrvs + kViewUavs;
inline bool tex_views_kernel(const std::string& stem) {
    return (stem.size() > 3 && !stem.compare(stem.size() - 3, 3, "_tv")) ||
           (stem.size() > 4 && !stem.compare(stem.size() - 4, 4, "_tbv"));
}
inline bool views_kernel(const std::string& stem) {
    return (stem.size() > 2 && !stem.compare(stem.size() - 2, 2, "_v")) || tex_views_kernel(stem);
}

// Unified boolean environment flag helper: unset, empty, or "0" -> false; any other non-empty value -> true.
bool env_flag_on(const char* name);

// Accumulate |got - ref| into max_err, returning false immediately on any non-finite value
// (prevents std::max(max_err, NaN) from silently swallowing NaN).
inline bool accum_finite_abs_err(float& max_err, float got, float ref) {
    if (!std::isfinite(got) || !std::isfinite(ref)) return false;
    const float err = std::abs(got - ref);
    if (!std::isfinite(err)) return false;
    if (err > max_err) max_err = err;
    return true;
}

// Exact IEEE-754 binary16 -> binary32 decode (preserves subnormals, +/-Inf, and NaN).
inline float half_to_float(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 31 ? (m ? std::numeric_limits<float>::quiet_NaN()
                                 : std::numeric_limits<float>::infinity())
                    : e     ? std::ldexp(float(m | 1024), e - 25)
                            : std::ldexp(float(m), -24);
    return (h & 0x8000u) ? -v : v;
}

// A Vulkan device on the same adapter that only compiles: SPIR-V -> the driver's pipeline ELF.
class VkCompiler {
public:
    VkCompiler();
    ~VkCompiler();
    bool init(const uint8_t luid[8], std::string& err);
    std::vector<uint8_t> pipeline_elf(const std::string& spv_path, uint32_t subgroup);
    std::string name, driver_info;
    uint32_t driver_version = 0;
    bool coopmat = false;
    bool fp8 = false;   // VK_EXT_shader_float8 with E4M3 cooperative matrices (RDNA4)
    uint32_t cus = 0;   // compute units (vk_compute_units), 0 unknown

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

// The ELF cache of an adapter, keyed by the D3D12 driver (DXGI adapter ids + UMD version) so that a warm cache needs
// no Vulkan device: the Vulkan compiler is only made when an ELF is missing.
struct AdapterInfo {
    bool ok = false;
    uint32_t vendor = 0;
    std::string name;
    std::wstring cache;   // empty: no cache
};
AdapterInfo adapter_info(const void* luid, const std::wstring& cache_base);
// Compute units of the Vulkan device with this LUID, asked with an instance only (no device): false when Vulkan has
// no such device; n = 0 when the driver does not say (no VK_AMD_shader_core_properties)
bool vk_compute_units(const uint8_t luid[8], uint32_t& n);
std::vector<uint8_t> cached_elf(const std::wstring& cache, const std::string& spv_path, uint32_t subgroup);   // empty: absent
void store_elf(const std::wstring& cache, const std::string& spv_path, uint32_t subgroup, const std::vector<uint8_t>& elf);

constexpr uint32_t kRootDwords = 62;
constexpr uint32_t kMaxPushBytes = 61 * 4;
std::vector<uint8_t> patch_elf(const std::vector<uint8_t>& vk_elf);
void elf_threads(const std::vector<uint8_t>& elf, uint32_t t[3]);
// EF_AMDGPU_MACH of the driver's pipeline ELF (0x48 gfx1200, 0x4e gfx1201); 0 when it is not an AMDGPU ELF
uint32_t elf_mach(const std::vector<uint8_t>& elf);
// Carrier root signature creation bypassing D3D12 device wrappers (ported from OpenRR gpu/src/d3d12.cpp).
bool create_carrier_root_signature(ID3D12Device* dev, uint32_t dwords, ID3D12RootSignature** out_rs, std::string* err = nullptr);

class D3dGpu {
public:
    static constexpr uint32_t kSlots = 8;          // recordings in flight (upload ring, timestamps)
    static constexpr uint32_t kSlotQueries = 64;

    ~D3dGpu();
    // *compiler is made (on the device's adapter) the first time an ELF is not in the cache
    bool init(ID3D12Device* dev, std::unique_ptr<VkCompiler>* compiler, const std::wstring& cache, std::string& err);
    std::vector<uint8_t> elf_of(const std::string& spv_path, uint32_t subgroup);   // from the cache, else compiled
    bool elf_cached(const std::string& spv_path, uint32_t subgroup) const;          // in the cache (no compile)
    VkCompiler& compiler();                                                         // the Vulkan device, made if missing
    ID3D12Device* d3d() const { return dev_; }
    const std::wstring& cache_dir() const { return cache_; }
    uint64_t timestamp_frequency() const { return ts_freq_; }
    uint32_t cache_hits() const { return hits_; }
    uint32_t cache_misses() const { return misses_; }
    uint32_t upload_submits() const { return upload_submits_; }
    // compute units of the adapter, 0 unknown: once per adapter in the process, kept in the ELF cache
    uint32_t compute_units();

    // recording into cl until unbind() (ring slot for uploads and timestamps)
    void bind(ID3D12GraphicsCommandList* cl, uint32_t slot);
    void unbind();
    // Optional real GPU retirement fence (owned by the host/ASI queue tracker) so deferred resource releases
    // in grave_ wait for actual GPU fence completion rather than a fixed bind count.
    void set_retirement_fence(ID3D12Fence* fence, uint64_t submitted_val);
    void reap_retired();
    ID3D12GraphicsCommandList* list() const { return cl_; }
    bool read_stamps(uint32_t slot, std::vector<uint64_t>& ts);
    // a list of its own (create-time work, tests): begin_own(), recording, submit_own() waits
    void begin_own();
    void submit_own();

    Buffer create(uint64_t size);
    Buffer create_upload(uint64_t size);   // CPU-written, read by the kernels through its address (parameter rings)
    void destroy(Buffer& b);
    Tex2D create_tex2d(uint32_t w, uint32_t h, uint32_t dxgi_format);
    void destroy(Tex2D& t);
    void transition_batch(Tex2D* const* texs, const uint32_t* want_states, uint32_t count);
    struct UploadItem {
        Buffer dst;
        const void* src = nullptr;
        uint64_t size = 0;
        uint64_t dst_off = 0;
    };
    void upload(const Buffer& b, const void* src, uint64_t size, uint64_t off = 0);   // own list, waits
    void upload_batch(const std::vector<UploadItem>& items);                           // coalesced single staging + submit_own
    void download(const Buffer& b, void* dst, uint64_t size, uint64_t off = 0);       // own list, waits
    Kernel load(const std::string& spv_path, uint32_t subgroup = 0);
    void destroy(Kernel& k);
    void dispatch(const Kernel& k, const void* push, uint32_t push_size, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1);
    void dispatch_tracked(const Kernel& k, const void* push, uint32_t push_size, uint32_t gx, uint32_t gy, uint32_t gz,
                          ID3D12Resource* const* reads, uint32_t nreads, ID3D12Resource* const* writes, uint32_t nwrites);
    void barrier();   // UAV barrier (all buffers)
    void stamp();
    uint32_t queries() const { return nquery_; }

    // texture (subresource 0, box from (x0, y0)) -> buffer at off, rows `pitch` bytes apart (multiple of 256);
    // the texture goes to COPY_SOURCE and back to `state`
    void copy_texture_to_buffer(ID3D12Resource* tex, uint32_t state, const Buffer& dst, uint64_t off, uint32_t pitch, uint32_t w,
                                uint32_t h, uint32_t x0 = 0, uint32_t y0 = 0);
    // Views of textures for the *_v kernels, in the bound recording's slot of a shader-visible heap (as OpenRR's
    // D3dDevice::srv / uav). init_views makes the heap: false when the descriptor size is not the 32 bytes the ELFs
    // assume or the heap's CPU handle is not plain memory (ReShade's add-on hooks): the copy path stays.
    bool init_views(std::string& why);
    bool views() const { return heap_ != nullptr; }
    void srv(ID3D12Resource* r, uint32_t index, uint32_t dxgi_format);
    void uav(ID3D12Resource* r, uint32_t index, uint32_t dxgi_format);   // index kViewSrvs or kViewSrvs + 1

    // buffer rows `pitch` apart -> texture (0, 0) w x h, the texture to COPY_DEST and back
    void copy_buffer_to_texture(const Buffer& src, uint32_t pitch, ID3D12Resource* tex, uint32_t state, uint32_t w, uint32_t h,
                                uint32_t x0 = 0, uint32_t y0 = 0);

private:
    void wait_own();
    void bury(IUnknown* u);
    void flush_tracked_resource(ID3D12Resource* res);
    std::string rs_check(const std::string& pack_spv);

    static constexpr uint32_t kTrackerCap = 64;
    static constexpr uint8_t kPendingRead = 1;
    static constexpr uint8_t kPendingWrite = 2;
    struct TrackedRes {
        ID3D12Resource* res = nullptr;
        uint8_t flags = 0;
    };
    TrackedRes tracked_[kTrackerCap] = {};
    uint32_t ntracked_ = 0;

    ID3D12Device* dev_ = nullptr;
    void* ext_ = nullptr;   // IAmdExtD3DDevice5
    std::unique_ptr<VkCompiler>* compiler_ = nullptr;
    std::wstring cache_;
    ID3D12RootSignature* rs_ = nullptr;
    ID3D12CommandQueue* q_ = nullptr;
    ID3D12CommandAllocator* ca_ = nullptr;
    ID3D12GraphicsCommandList* own_ = nullptr;
    ID3D12Fence* fence_ = nullptr;
    uint64_t fv_ = 0;
    ID3D12QueryHeap* qh_ = nullptr;
    ID3D12Resource* qrb_ = nullptr;
    uint64_t ts_freq_ = 1;
    ID3D12GraphicsCommandList* cl_ = nullptr;
    uint32_t slot_ = 0, nquery_ = 0;
    ID3D12DescriptorHeap* heap_ = nullptr;
    uint64_t heap_cpu_ = 0, heap_gpu_ = 0;
    uint32_t desc_lo_ = 0;   // root constant 61 of the *_v kernels in the bound recording
    bool dirty_ = false;
    const Kernel* bound_ = nullptr;
    std::mutex own_m_;
    uint32_t hits_ = 0, misses_ = 0, upload_submits_ = 0;
    struct GraveItem {
        uint64_t own_fv = 0;       // retired on own queue when fence_->GetCompletedValue() >= own_fv
        uint64_t ext_fv = 0;       // retired on external queue when ext_fence_->GetCompletedValue() >= ext_fv
        bool needs_ext = false;
        IUnknown* obj = nullptr;
    };
    std::vector<GraveItem> grave_;
    ID3D12Fence* ext_fence_ = nullptr;
    uint64_t ext_fv_ = 0;
    int rs_pso_ = -1;   // the PSOs carry our root signature (load, rs_check): -1 not decided yet
};

}  // namespace osr
