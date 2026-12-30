// SPDX-License-Identifier: GPL-3.0-or-later
// Copied from OpenFG runtime/src/gpu.hpp (ours, commit d6d22ad). The kernels on the host's D3D12 device. As OpenRR (OpenNR-Denoiser, ours, commit 3d36ea5,
// gpu/include/opennr_rr/d3d12.hpp + gpu/src/d3d12.cpp, docs/FASE10-D3D12-RUNTIME.md): the pipeline ELF the AMD
// Vulkan driver builds for our SPIR-V goes to the AMD D3D12 driver (IAmdExtD3DDevice5::CreateComputePipelineFromElf)
// with the push constants moved to root constants; buffers are reached by GPU virtual address, no descriptor heap.
// Trimmed here: no image views, no sampler table, no indirect dispatch.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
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
struct D3D12_RESOURCE_BARRIER;
struct OsrTexture;
struct OsrVkDevice;
struct OsrVkImage;

namespace osr {

struct Buffer {
    void* res = nullptr;   // ID3D12Resource*; with the Vulkan executor its VkBuf (vkexec.cpp)
    uint64_t addr = 0;
    uint64_t size = 0;
    void* map = nullptr;   // upload buffers: persistently mapped
};

// a w x h box of a game texture (from its x, y) and the buffer rows, `pitch` bytes apart, of `texel` bytes a texel (or, on the
// Vulkan host, a stand_in image)
struct TexCopy {
    const OsrTexture* tex;
    const Buffer* buf;
    uint32_t pitch, texel, w, h;
};

struct Kernel {
    void* pso = nullptr;   // ID3D12PipelineState*
    std::string name;
    bool views = false;    // name ends in "_v": set 0 = the views of the bound recording (root constant 61)
    bool pad = false;      // RX 6000 set: push block from byte 16, push dwords 0..2 unread (OSR_PC0)
    bool ubo = false;      // the weights as a uniform buffer (VkExec::weights)
    bool aco = false;      // ACO machine code (aco_pal.hpp): push dwords 0..60 in root constants 0..60, in order
    std::string compiler;  // for the log when ACO was asked for: "ACO <record>" or "LLPC (<why>)"; empty otherwise
};

// Kernels named *_v read set 0: kViewSrvs sampled images (binding 0), then 2 storage images (binding 1), 32 bytes a
// descriptor, the layout of OpenRR's d3d_ kernels (OpenNR-Denoiser gpu/src/vk.cpp d3d_layout_, ours). *_tv / *_tbv
// (OSR_OPTION_HISTORY_TEX): kViews - kViewSrvs storage images and a linear clamp sampler at binding 2.
constexpr uint32_t kViewSrvs = 16, kViews = kViewSrvs + 8;
constexpr uint32_t kViewExpo = 8;   // the game's exposure texture (k_expo_v), after the views of the *_tv kernels
inline bool ends(const std::string& s, const char* e) { const size_t n = strlen(e); return s.size() > n && !s.compare(s.size() - n, n, e); }
inline bool tex_kernel(const std::string& stem) { return ends(stem, "_tv") || ends(stem, "_tbv"); }
inline bool views_kernel(const std::string& stem) { return ends(stem, "_v") || tex_kernel(stem); }

// Unified boolean environment flag helper: unset, empty, or "0" -> false; any other non-empty value -> true.
bool env_flag_on(const char* name);

// Accumulate |got - ref| into max_err, returning false immediately on any non-finite value.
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
    uint32_t vendor = 0;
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
std::string session_info(ID3D12Device* dev);   // exe, date, driver, VRAM, TdrDelay, who wraps the device, overlays: one log line
AdapterInfo adapter_info(const void* luid, const std::wstring& cache_base);
// Compute units of the Vulkan device with this LUID, asked with an instance only (no device): false when Vulkan has
// no such device; n = 0 when the driver does not say (no VK_AMD_shader_core_properties)
bool vk_compute_units(const uint8_t luid[8], uint32_t& n);
std::vector<uint8_t> cached_elf(const std::wstring& cache, const std::string& spv_path, uint32_t subgroup);   // empty: absent
void store_elf(const std::wstring& cache, const std::string& spv_path, uint32_t subgroup, const std::vector<uint8_t>& elf);

constexpr uint32_t kRootDwords = 62;
constexpr uint32_t kMaxPushBytes = 61 * 4;
constexpr uint64_t kWeightsUbo = 4ull << 20;   // the uniform buffer of include/osr_lane.glsl
// The driver's ELF is not one this build knows, or the driver refuses ours: the context takes the Vulkan executor.
struct ElfRefused : std::runtime_error {
    using std::runtime_error::runtime_error;
};
std::vector<uint8_t> patch_elf(const std::vector<uint8_t>& vk_elf);
void elf_threads(const std::vector<uint8_t>& elf, uint32_t t[3]);
// EF_AMDGPU_MACH of the driver's pipeline ELF (0x48 gfx1200, 0x4e gfx1201); 0 when it is not an AMDGPU ELF
uint32_t elf_mach(const std::vector<uint8_t>& elf);
// Carrier root signature creation bypassing D3D12 device wrappers (ported from OpenRR gpu/src/d3d12.cpp).
bool create_carrier_root_signature(ID3D12Device* dev, uint32_t dwords, ID3D12RootSignature** out_rs, std::string* err = nullptr);

// A recorded frame, as its owner numbers it, and whether it asked for a reset.
struct LostFrame {
    uint64_t number = 0;
    bool reset = false;
};

// RX 6000 (and OSR_VK_EXEC=1): the kernels on a Vulkan device of the game's adapter instead of ELFs in D3D12 PSOs
// (vkexec.cpp). Buffers the game's list copies into or out of are D3D12 shared resources imported into Vulkan; a
// frame's Vulkan commands run between the halves of the game's list, cut at the hand-over (split.cpp): the game's
// queue signals a shared fence, Vulkan waits for it, runs the network and signals another that the queue waits for.
class VkExec {
public:
    VkExec();
    ~VkExec();
    // cache: the adapter's ELF cache folder, where the Vulkan pipeline cache is kept (empty: none)
    bool init(ID3D12Device* dev, const std::wstring& cache, std::string& err);
    // The Vulkan host backend (docs/FASE9-VULKAN.md): the game's own device, made through vk_host::prepare; our own
    // recordings on the queue that added, a frame recorded straight into the game's command buffer between begin_host
    // and end_host (full barriers around it)
    bool init_host(const OsrVkDevice& vd, const std::wstring& cache, std::string& err);
    void begin_host(void* cmd, uint32_t slot);
    void end_host();
    // in the recording: the images into the buffers, or the buffers into the images (to_image), one barrier before all of
    // them and one after. An image in another layout than GENERAL goes to the copy's layout and back
    void copy_images(const std::vector<TexCopy>& cs, bool to_image);
    std::string name, driver_info;
    bool coopmat = false, fp8 = false;   // cooperative matrices, and on FP8 (the GPU family when there is no driver ELF)
    bool mesa = false;                   // Vulkan host on RADV: no pipeline ELF
    bool vkd3d = false;                  // vkd3d-proton's own Vulkan device through its interop (Proton)
    std::string note;                    // a choice worth a line in the log
    // the Win32 handle types the D3D12 fences / buffers were imported as (D3D12's own, or opaque under Wine)
    const char* fence_handles = "D3D12 fence";
    const char* buffer_handles = "no shared buffer yet";
    uint32_t hits = 0, misses = 0;   // pipelines from the pipeline cache / built
    uint32_t radv_kernels = 0;       // kernels loaded from <set>/radv (CMake OSR_ACO; OSR_RADV_KERNELS=0 / 1: never / on any driver)
    bool init_views(std::string& why);
    bool viewable(ID3D12Resource* r, uint32_t dxgi_format) const;
    void view(ID3D12Resource* r, uint32_t index, uint32_t dxgi_format, uint32_t state);
    void view(const OsrVkImage& im, uint32_t index, uint32_t layout, bool own);   // Vulkan host; own: a stand_in
    Buffer create_tex(uint32_t w, uint32_t h, uint32_t dxgi_format);     // Vulkan host: an image of ours, in GENERAL
    void view(const Buffer& tex, uint32_t index);                        // of create_tex
    // our own copy of a game's image: `own` (made, or made again larger, at need) as the image in its place, for the first w x h
    // texels. False where the device has no such image
    bool stand_in(const OsrVkImage& im, uint32_t w, uint32_t h, bool out, Buffer& own, OsrVkImage& as);
    void changed();   // a create_tex image goes from written to read or back: a barrier before the next dispatch
    void stamp_list(ID3D12GraphicsCommandList* cl, uint32_t query, bool first);
    uint64_t frequency = 1;   // timestamp ticks per second
    bool profile = false;     // OSR_VK_PROFILE: every dispatch timed (last_profile)
    // the profile of the frame begin() just waited for: names of its dispatches, then ticks: frame start, each
    // dispatch's start (after its barrier) and end, frame end. False when there is none
    bool last_profile(std::vector<std::string>& names, std::vector<uint64_t>& ts);
    Buffer create(uint64_t size, bool shared);
    Buffer create_upload(uint64_t size);
    void free(Buffer& b);   // freed once kSlots + 2 more recordings began (as D3dGpu::bury)
    void upload(const Buffer& b, const void* src, uint64_t size, uint64_t off);
    void download(const Buffer& b, void* dst, uint64_t size, uint64_t off);
    // the weights blob (kWeightsUbo bytes at least) as the uniform buffer of the kernels that declare one (osr_lane.glsl),
    // for the recordings from now on
    void weights(const Buffer& b);
    Kernel load(const std::string& spv_path, uint32_t subgroup, bool pad);
    void free(Kernel& k);
    void begin(uint32_t slot);   // a frame's recording into the slot's command buffer
    void begin_own();
    void submit_own();           // submits and waits
    void dispatch(const Kernel& k, const void* push, uint32_t push_size, uint32_t gx, uint32_t gy, uint32_t gz);
    void barrier();
    void independent();          // the next dispatch does not depend on the previous one: no barrier between them
    bool stamp(uint32_t query);  // false when nothing is being recorded
    bool read_stamps(uint32_t first, std::vector<uint64_t>& ts);
    // the list's state is known (its Reset was seen) and it may be cut; throws when the cut is off for good
    bool can_cut(ID3D12GraphicsCommandList* cl, std::string& why);
    // ends the frame's recording and cuts cl here: its Vulkan commands run when the game executes the list
    void handover(ID3D12GraphicsCommandList* cl, LostFrame frame);
    std::vector<LostFrame> take_lost();   // the frames thrown away unexecuted since the last call
    static ID3D12Resource* d3d(const Buffer& b);   // the D3D12 side of a shared buffer, null for the others

private:
    void write_stats(const std::string& name, void* pipe);   // a VkPipeline
    void init_vkd3d();
    void init_device();
    void init_common(const std::wstring& cache);
    void init_fences();
    struct Impl;
    std::unique_ptr<Impl> p_;
};

class D3dGpu {
public:
    static constexpr uint32_t kSlots = 8;          // recordings in flight (upload ring, timestamps)
    static constexpr uint32_t kSlotQueries = 64;

    ~D3dGpu();
    // *compiler is made (on the device's adapter) the first time an ELF is not in the cache
    bool init(ID3D12Device* dev, std::unique_ptr<VkCompiler>* compiler, const std::wstring& cache, std::string& err);
    // the Vulkan host backend: no D3D12 device, everything on the VkExec of the game's device, checked on osr_pack
    bool init_host(const OsrVkDevice& vd, const uint8_t luid[8], std::unique_ptr<VkCompiler>* compiler, const std::wstring& cache,
                   const std::string& pack_spv, std::function<void(const char*)> log, std::string& err);
    bool host() const { return host_; }
    void bind_host(void* cmd, uint32_t slot);   // a frame into the game's command buffer until unbind()
    void copy_images(const std::vector<TexCopy>& cs, bool to_image) { vx_->copy_images(cs, to_image); }
    bool stand_in(const OsrVkImage& im, uint32_t w, uint32_t h, bool out, Buffer& own, OsrVkImage& as) { return vx_->stand_in(im, w, h, out, own, as); }
    void view(const OsrVkImage& im, uint32_t index, uint32_t layout, bool own) { vx_->view(im, index, layout, own); }
    std::vector<uint8_t> elf_of(const std::string& spv_path, uint32_t subgroup);   // from the cache, else compiled
    bool elf_cached(const std::string& spv_path, uint32_t subgroup) const;          // in the cache (no compile)
    VkCompiler& compiler();                                                         // the Vulkan device, made if missing
    ID3D12Device* d3d() const { return dev_; }
    uint64_t timestamp_frequency() const { return ts_freq_; }
    uint32_t cache_hits() const { return vx_ ? vx_->hits : hits_; }
    uint32_t cache_misses() const { return vx_ ? vx_->misses : misses_; }
    // compute units of the adapter, 0 unknown: once per adapter in the process, kept in the ELF cache
    uint32_t compute_units();

    // recording into cl until unbind() (ring slot for uploads and timestamps)
    void bind(ID3D12GraphicsCommandList* cl, uint32_t slot);
    void unbind();
    void set_retirement_fence(ID3D12Fence* fence, uint64_t submitted_val);
    void reap_retired();
    ID3D12GraphicsCommandList* list() const { return cl_; }
    bool read_stamps(uint32_t slot, std::vector<uint64_t>& ts);
    // a list of its own (create-time work, tests): begin_own(), recording, submit_own() waits
    void begin_own();
    void submit_own(const char* what = "a list");   // what: for the error when it does not finish
    // the same on a D3D12 list whatever runs the kernels (with the Vulkan executor: vkd3d-proton, a frame of its own)
    void begin_list();
    void submit_list(const char* what = "a list");

    // shared: the game's list copies into or out of it (with the Vulkan executor a D3D12 shared resource)
    Buffer create(uint64_t size, bool shared = false);
    Buffer create_tex(uint32_t w, uint32_t h, uint32_t dxgi_format);   // 2D, UAV, in COMMON (res only, no address)
    void move(const Buffer& t, uint32_t& state, uint32_t want);   // a texture to `want` before the next dispatch (state: where it is)
    Buffer create_upload(uint64_t size);   // CPU-written, read by the kernels through its address (parameter rings)
    void destroy(Buffer& b);
    void upload(const Buffer& b, const void* src, uint64_t size, uint64_t off = 0);   // own list, waits
    void download(const Buffer& b, void* dst, uint64_t size, uint64_t off = 0);       // own list, waits
    Kernel load(const std::string& spv_path, uint32_t subgroup = 0, bool aco = true);   // aco: its ACO record where aco.txt names it
    void destroy(Kernel& k);
    void dispatch(const Kernel& k, const void* push, uint32_t push_size, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1);
    // Per-resource UAV barrier tracking (zero-alloc 64-slot table; falls back to global UAV(nullptr) on overflow or unbind).
    void dispatch_sync(const Kernel& k, const void* push, uint32_t push_size, uint32_t gx, uint32_t gy, uint32_t gz,
                       std::initializer_list<ID3D12Resource*> reads, std::initializer_list<ID3D12Resource*> writes);
    void barrier();   // UAV barrier (all buffers)
    // Mark tracked/dirty UAV state as flushed after an external global UAV(nullptr) barrier.
    void clear_tracked() { dirty_ = false; ntracked_ = 0; }
    void independent();   // no barrier before the next dispatch (it does not touch the previous ones' output)
    void stamp();
    uint32_t queries() const { return nquery_; }

    // textures (subresource 0) -> buffers, pitches multiples of 256; the textures go to COPY_SOURCE and back to their
    // states, one ResourceBarrier before all the copies and one after
    void copy_to_buffers(const std::vector<TexCopy>& cs);
    // Views of textures for the *_v kernels, in the bound recording's slot of a shader-visible heap (as OpenRR's
    // D3dDevice::srv / uav). init_views makes the heap: false when the descriptor size is not the 32 bytes the ELFs
    // assume or the heap's CPU handle is not plain memory: the copy path stays.
    bool init_views(std::string& why);
    bool viewable(ID3D12Resource* r, uint32_t dxgi_format) const { return !vx_ || vx_->viewable(r, dxgi_format); }
    bool views_native() const { return vdev_ && vdev_ != dev_; }   // made by the device under a layer's
    void srv(ID3D12Resource* r, uint32_t index, uint32_t dxgi_format, uint32_t state = 0);   // state: its D3D12 state while the kernels run (Vulkan executor)
    void uav(ID3D12Resource* r, uint32_t index, uint32_t dxgi_format);   // index kViewSrvs or kViewSrvs + 1
    void srv(const Buffer& tex, uint32_t index, uint32_t dxgi_format);   // of create_tex
    void uav(const Buffer& tex, uint32_t index, uint32_t dxgi_format);

    // buffer rows `pitch` apart -> texture (0, 0) w x h, the texture to COPY_DEST and back
    void copy_buffer_to_texture(const Buffer& src, uint32_t pitch, ID3D12Resource* tex, uint32_t state, uint32_t w, uint32_t h,
                                uint32_t x0 = 0, uint32_t y0 = 0);

    // the Vulkan executor (RX 6000, OSR_VK_EXEC=1): made after init, checked on osr_pack (Vulkan alone, then a D3D12 ->
    // Vulkan -> D3D12 round trip through a cut of the own list), every stage logged before it runs
    bool init_vk(const std::string& pack_spv, std::function<void(const char*)> log, std::string& err);
    bool vk() const { return vx_ != nullptr; }
    void weights(const Buffer& b) { vx_->weights(b); }   // Vulkan executor only
    bool amd_ext() const { return ext_ != nullptr; }   // the AMD D3D12 driver extension (ELF PSOs)
    bool pure_aco_all() const;   // true only when every RDNA4 kernel runs strictly from offline Pure-ACO records
    // the GPU family from the Vulkan executor's device, for drivers without pipeline ELFs (RADV): 4 with FP8 matrices,
    // 3 with matrices, else 2
    int vk_family() const { return vx_->fp8 ? 4 : vx_->coopmat ? 3 : 2; }
    bool vk_mesa() const { return vx_ && vx_->mesa; }
    uint32_t radv_kernels() const { return vx_ ? vx_->radv_kernels : 0; }
    bool stuck() const { return stuck_; }   // a list of ours did not finish: nothing it reads may be released
    const void* key() const { return vx_ ? static_cast<const void*>(vx_.get()) : dev_; }   // buffers are of this device
    bool can_cut(ID3D12GraphicsCommandList* cl, std::string& why) { return !vx_ || vx_->can_cut(cl, why); }
    // the Vulkan executor: the frame's kernels end here, the list is cut (`frame` comes back in take_lost
    // if it is thrown away); D3D12: nothing
    void handover(LostFrame frame = {});
    std::vector<LostFrame> take_lost() { return vx_ ? vx_->take_lost() : std::vector<LostFrame>{}; }

private:
    bool wait_own();   // false: the own list did not finish in 20 s
    void bury(IUnknown* u);
    std::string vk_check(const std::string& pack_spv, bool cut);
    std::string rs_check(const std::string& pack_spv, ID3D12RootSignature* rs);

    ID3D12Device* dev_ = nullptr;
    bool host_ = false;
    uint8_t luid_[8] = {};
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
    bool handed_ = false;   // Vulkan executor: the bound recording is past its hand-over
    ID3D12DescriptorHeap* heap_ = nullptr;
    ID3D12Device* vdev_ = nullptr;   // the device that made heap_ (under ReShade's add-on hooks not dev_)
    uint64_t heap_cpu_ = 0, heap_gpu_ = 0;
    uint32_t desc_lo_ = 0;   // root constant 61 of the *_v kernels in the bound recording
    bool dirty_ = false;
    std::vector<D3D12_RESOURCE_BARRIER> moves_;   // of move(), recorded with the next barrier
    struct TrackedRes {
        ID3D12Resource* res = nullptr;
        uint8_t flags = 0;   // 1 = pending read, 2 = pending write
    };
    static constexpr uint32_t kMaxTracked = 64;
    TrackedRes tracked_[kMaxTracked]{};
    uint32_t ntracked_ = 0;
    void track_clear_res(ID3D12Resource* r);
    const Kernel* bound_ = nullptr;
    std::mutex own_m_;
    uint32_t hits_ = 0, misses_ = 0;
    struct GraveItem {
        uint64_t bind_seq = 0;
        uint64_t own_fv = 0;
        uint64_t ext_fv = 0;
        bool needs_ext = false;
        IUnknown* obj = nullptr;
    };
    std::vector<GraveItem> grave_;
    ID3D12Fence* ext_fence_ = nullptr;
    uint64_t ext_fv_ = 0;
    uint64_t binds_ = 0;
    bool stuck_ = false;   // a list of ours did not finish: no more own work
    std::string rs_fail_;   // neither kind of PSO passed the check: no kernel loads
    int rs_pso_ = -1;   // the PSOs carry our root signature (load, rs_check): -1 not decided yet
    std::unique_ptr<VkExec> vx_;
    std::function<void(const char*)> log_;
    // OSR_VK_PROFILE=<file> with the Vulkan executor: the game queue's side of each frame (4 stamps in its list: start,
    // before the cut, after it, end) with the executor's per dispatch stamps, summed and written out when this goes
    struct Prof;
    std::shared_ptr<Prof> prof_;
    uint64_t d3d_freq_ = 1;
    Kernel load_impl(const std::string& spv_path, uint32_t subgroup, bool aco);
    void prof_stamp(uint32_t i);
    void prof_take();
    void prof_write();
};

}  // namespace osr
