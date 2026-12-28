// SPDX-License-Identifier: GPL-3.0-or-later
// VkExec (gpu.hpp): the kernels on a Vulkan device of the game's adapter, for the RX 6000, whose D3D12 driver does not
// take our pipeline ELFs. Device pick by LUID and the feature chain as VkCompiler (vkc.cpp); D3D12 shared buffers and
// fences imported into Vulkan as the mochizuki runtime does (OptiScaler dlssnr/backend/mochizuki_runtime, ours); the
// frame's submit between the halves of the game's list as OpenRR's Enqueue (OpenNR-Denoiser, ours).
// Under Proton the D3D12 device is vkd3d-proton's: its Vulkan device, queue and buffers come through its interop
// interface and a frame's commands are recorded into the game's own command buffer at the hand-over, no cut and no
// shared handles (the approach of TheAutomatic's OpenRR-ASI Linux port, OpenRR d23944a).
// A Vulkan game (host backend, docs/FASE9-VULKAN.md): its own device, made through vk_host::prepare, and its command
// buffer, recorded into directly; the inputs and the output are copied between its images and our buffers.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#define VK_USE_PLATFORM_WIN32_KHR
#ifdef OPENSR_VK_LAZY
extern "C" void osr_vk_load(void);
#endif
#include <vulkan/vulkan.h>

#include "gpu.hpp"
#include "opensr_api.h"
#include "path_u8.hpp"
#include "split.hpp"
#include "vk_host.hpp"
#include "vk_instance.hpp"
#include "vk_twin.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace osr {

namespace {

struct VkBuf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    ID3D12Resource* d3d = nullptr;   // shared buffers: the D3D12 resource the memory is
    uint64_t off = 0;                // vkd3d-proton: the resource's place in its VkBuffer (not ours to destroy)
    VkImage img = VK_NULL_HANDLE;    // create_tex: an image instead of a buffer, always in GENERAL
    VkImageView view = VK_NULL_HANDLE;
    VkFormat fmt = VK_FORMAT_UNDEFINED;
    uint32_t w = 0, h = 0;
};

bool has_depth(VkFormat f) {
    return f == VK_FORMAT_D32_SFLOAT || f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_D24_UNORM_S8_UINT ||
           f == VK_FORMAT_X8_D24_UNORM_PACK32 || f == VK_FORMAT_D16_UNORM || f == VK_FORMAT_D16_UNORM_S8_UINT;
}
bool has_stencil(VkFormat f) { return f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D16_UNORM_S8_UINT; }
VkImageAspectFlags aspects(VkFormat f) {   // every aspect: for a layout transition
    return has_depth(f) ? VK_IMAGE_ASPECT_DEPTH_BIT | (has_stencil(f) ? VK_IMAGE_ASPECT_STENCIL_BIT : 0) : VK_IMAGE_ASPECT_COLOR_BIT;
}

}  // namespace

// External linkage is required so GCC 16+ does not devirtualize calls on an
// anonymous-namespace pure virtual interface to __cxa_pure_virtual.
// vkd3d-proton's interop interfaces (include/vkd3d_device_vkd3d_ext.idl, LGPL-2.1-or-later, the vkd3d-proton authors)
constexpr GUID kIIDInteropDevice = {0x39da4e09, 0xbd1c, 0x4198, {0x9f, 0xae, 0x86, 0xbb, 0xe3, 0xbe, 0x41, 0xfd}};
constexpr GUID kIIDInteropDevice1 = {0x902d8115, 0x59eb, 0x4406, {0x95, 0x18, 0xfe, 0x00, 0xf9, 0x91, 0xee, 0x65}};

struct ID3D12DXVKInteropDevice : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE GetDXGIAdapter(REFIID iid, void** object) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetInstanceExtensions(UINT* count, const char** extensions) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetDeviceExtensions(UINT* count, const char** extensions) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetDeviceFeatures(const VkPhysicalDeviceFeatures2** features) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetVulkanHandles(VkInstance* instance, VkPhysicalDevice* physical, VkDevice* device) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetVulkanQueueInfo(ID3D12CommandQueue* queue, VkQueue* vk_queue, UINT32* family) = 0;
    virtual void STDMETHODCALLTYPE GetVulkanImageLayout(ID3D12Resource* resource, D3D12_RESOURCE_STATES state, VkImageLayout* layout) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetVulkanResourceInfo(ID3D12Resource* resource, UINT64* handle, UINT64* offset) = 0;
    virtual HRESULT STDMETHODCALLTYPE LockCommandQueue(ID3D12CommandQueue* queue) = 0;
    virtual HRESULT STDMETHODCALLTYPE UnlockCommandQueue(ID3D12CommandQueue* queue) = 0;
};
struct ID3D12DXVKInteropDevice1 : public ID3D12DXVKInteropDevice {
    virtual HRESULT STDMETHODCALLTYPE GetVulkanResourceInfo1(ID3D12Resource* resource, UINT64* handle, UINT64* offset, VkFormat* format) = 0;
    virtual HRESULT STDMETHODCALLTYPE CreateInteropCommandQueue(const D3D12_COMMAND_QUEUE_DESC* desc, UINT32 family, ID3D12CommandQueue** queue) = 0;
    virtual HRESULT STDMETHODCALLTYPE CreateInteropCommandAllocator(D3D12_COMMAND_LIST_TYPE type, UINT32 family, ID3D12CommandAllocator** allocator) = 0;
    virtual HRESULT STDMETHODCALLTYPE BeginVkCommandBufferInterop(ID3D12CommandList* list, VkCommandBuffer* cmd) = 0;
    virtual HRESULT STDMETHODCALLTYPE EndVkCommandBufferInterop(ID3D12CommandList* list) = 0;
};

namespace {

// the Vulkan format of a view format of runtime.cpp view_format
VkFormat vk_format(DXGI_FORMAT f) {
    switch (f) {
    case DXGI_FORMAT_R16G16B16A16_FLOAT: return VK_FORMAT_R16G16B16A16_SFLOAT;
    case DXGI_FORMAT_R11G11B10_FLOAT: return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    case DXGI_FORMAT_R9G9B9E5_SHAREDEXP: return VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
    case DXGI_FORMAT_R32_FLOAT: case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS: return VK_FORMAT_R32_SFLOAT;
    case DXGI_FORMAT_R16_FLOAT: return VK_FORMAT_R16_SFLOAT;
    case DXGI_FORMAT_R16G16_FLOAT: return VK_FORMAT_R16G16_SFLOAT;
    case DXGI_FORMAT_R32G32_FLOAT: return VK_FORMAT_R32G32_SFLOAT;
    case DXGI_FORMAT_R10G10B10A2_UNORM: return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    default: return VK_FORMAT_UNDEFINED;
    }
}

// everything before in the queue's order done and visible to everything after
void full_barrier(VkCommandBuffer c) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

void vcheck(VkResult r, const char* what) {
    if (r != VK_SUCCESS)
        throw std::runtime_error(std::string(what) + " failed (VkResult " + std::to_string(int(r)) + ")" +
                                 (r == VK_ERROR_DEVICE_LOST ? ": the Vulkan device was removed" : ""));
}

void hcheck(HRESULT hr, const char* what) {
    if (FAILED(hr)) {
        char b[160];
        snprintf(b, sizeof b, "%s failed (0x%08lx)", what, (unsigned long)hr);
        throw std::runtime_error(b);
    }
}

constexpr uint64_t kWaitNs = 20'000'000'000ull;
constexpr uint32_t kSlots = D3dGpu::kSlots, kQueries = D3dGpu::kSlotQueries;
constexpr uint32_t kNormalQueries = 5;   // runtime.cpp: pre-ingest, post-ingest, post-input, post-network, end
constexpr uint32_t kProfQueries = 256;   // OSR_VK_PROFILE: frame start, two per dispatch, end
static_assert(kNormalQueries <= kQueries, "normal frame timestamps exceed slot query budget");

}  // namespace

struct VkExec::Impl {
    // what a cut's job reaches: the executor while it lives (the game may execute a list after the context is gone)
    struct Link {
        std::mutex m;
        Impl* x = nullptr;
        std::vector<LostFrame> lost;   // their lists were thrown away
    };
    enum : uint8_t { Free, Recording, Recorded, Submitted };

    ID3D12Device* d3d = nullptr;
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    uint32_t qf = 0;
    VkPhysicalDeviceMemoryProperties mp{};
    VkPipelineLayout layout = VK_NULL_HANDLE;
    // the kernels with the weights as a uniform buffer (osr_lane.glsl): set 0, binding 0
    VkDescriptorSetLayout uset = VK_NULL_HANDLE;
    VkPipelineLayout ulayout = VK_NULL_HANDLE;
    VkDescriptorPool upool = VK_NULL_HANDLE;
    VkDescriptorSet wset = VK_NULL_HANDLE;
    // the views kernels' set 0 (make_views_layout), kViewSets per slot: a frame's views are written before the first
    // dispatch that reads them, and into the next set when more come after it (a bound set may not change)
    static constexpr uint32_t kViewSets = 4;
    VkSampler lin = VK_NULL_HANDLE;
    VkDescriptorSetLayout vset = VK_NULL_HANDLE;
    VkPipelineLayout vlayout = VK_NULL_HANDLE;
    VkDescriptorPool vpool = VK_NULL_HANDLE;
    VkDescriptorSet vsets[kSlots * kViewSets] = {};
    VkDescriptorImageInfo vinfo[kViews] = {};   // the frame's views so far, by vhas
    uint32_t vhas = 0, vnext = 0;               // vnext: the slot's sets already bound
    bool vnew = false;                          // views since the last set
    std::vector<VkBuf*> fresh;                  // create_tex images not in GENERAL yet
    bool radv = false;   // the kernels of <set>/radv where there is one
    bool dot2 = false;   // RADV with SPV_VALVE_mixed_float_dot_product (Mesa 26.1): the RX 6000 ones are made of it
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd[kSlots] = {}, own = VK_NULL_HANDLE;
    VkFence done[kSlots] = {}, ownf = VK_NULL_HANDLE;
    uint8_t st[kSlots] = {};   // under link->m
    bool lost = false;         // under link->m
    std::string why;           // what was lost, for the next begin()
    std::recursive_mutex own_m;
    std::mutex qm;   // the queue: frames from the game's ExecuteCommandLists, the own recordings from ours
    VkQueryPool qp = VK_NULL_HANDLE;
    // Monotonic per-slot high-water mark of queries touched in qp (<= kQueries). Never shrinks so a lost/aborted
    // recording cannot leave a previously written query unreset; untouched queries above the mark remain reset
    // from init_common()'s host vkResetQueryPool.
    uint32_t qp_hwm[kSlots] = {};
    // OSR_VK_PROFILE: a frame's start, every dispatch's start (after its barrier) and end, and the frame's end, in a pool
    // of their own; read back when the slot comes round again (begin)
    VkQueryPool pq = VK_NULL_HANDLE;
    std::vector<std::string> pnames[kSlots];
    uint32_t pn[kSlots] = {};
    // OSR_VK_STATS: the driver's statistics of every pipeline (VK_KHR_pipeline_executable_properties)
    bool exec_props = false;
    std::filesystem::path stats_file;
    VkPipelineCache pc = VK_NULL_HANDLE;
    std::filesystem::path pc_file;
    bool pc_new = false;   // pipelines were built since the file was written
    std::unique_ptr<VkTwin> twin;   // Vulkan host: the kernels compiled apart from the game's driver profile
    PFN_vkGetMemoryWin32HandlePropertiesKHR memprops = nullptr;
    PFN_vkImportSemaphoreWin32HandleKHR importsem = nullptr;
    ID3D12Fence *fto = nullptr, *ffrom = nullptr;   // D3D12 -> Vulkan (copies in), Vulkan -> D3D12 (network done)
    VkSemaphore sto = VK_NULL_HANDLE, sfrom = VK_NULL_HANDLE;
    uint64_t value = 0;   // under link->m
    std::shared_ptr<Link> link;
    // vkd3d-proton: the device is its own; our own recordings go on the Vulkan queue of a D3D12 queue of ours, under
    // its lock; a frame's commands are kept here until the hand-over records them into the game's command buffer
    ID3D12DXVKInteropDevice1* vi = nullptr;
    ID3D12CommandQueue* oq = nullptr;
    bool hosted = false;   // a Vulkan game's device: its queue is shared by every context of the process
    bool hviews = false;   // that device takes the *_v kernels
    bool defer = false;
    std::vector<std::function<void(VkCommandBuffer)>> ops;

    VkCommandBuffer cur = VK_NULL_HANDLE;   // the recording (a slot's or the own one)
    uint32_t slot = 0;
    bool dirty = false;
    uint32_t pushed = 256;   // bytes of the recording's push constants past the zeros (all at its start)
    bool xfer = false;   // a fill since the last barrier: the next one covers transfers too
    VkPipeline bound = VK_NULL_HANDLE;
    std::shared_ptr<split::Snapshot> snap;
    uint64_t ticks = 0;
    std::vector<std::pair<uint64_t, std::function<void()>>> grave;

    uint32_t mtype(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid = 0) const {
        for (int pass = 0; pass < 2; ++pass)
            for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
                if ((bits >> i & 1) && (mp.memoryTypes[i].propertyFlags & want) == want && (pass || !(mp.memoryTypes[i].propertyFlags & avoid)))
                    return i;
        throw std::runtime_error("no Vulkan memory type for a buffer");
    }

    // into the recording, or kept for the hand-over (vkd3d-proton)
    template <class F> void rec(F&& f) {
        if (cur) f(cur);
        else ops.emplace_back(std::forward<F>(f));
    }

    // a host-visible buffer of n bytes (staging, upload rings)
    VkBuf* host(uint64_t n, VkBufferUsageFlags use, bool cached) {
        auto* r = new VkBuf;
        try {
            VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bi.size = std::max<uint64_t>(n, 256);
            bi.usage = use;
            vcheck(vkCreateBuffer(dev, &bi, nullptr, &r->buf), "vkCreateBuffer (host)");
            VkMemoryRequirements req;
            vkGetBufferMemoryRequirements(dev, r->buf, &req);
            VkMemoryAllocateFlagsInfo fi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
            fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, (use & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) ? &fi : nullptr};
            ai.allocationSize = req.size;
            const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                               (cached ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT : 0);
            ai.memoryTypeIndex = mtype(req.memoryTypeBits, want, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            vcheck(vkAllocateMemory(dev, &ai, nullptr, &r->mem), "vkAllocateMemory (host)");
            vcheck(vkBindBufferMemory(dev, r->buf, r->mem, 0), "vkBindBufferMemory (host)");
        } catch (...) {
            drop(r);
            throw;
        }
        return r;
    }

    void view_start() { vhas = vnext = 0, vnew = false; }
    void view_put(uint32_t index, const VkDescriptorImageInfo& ii) { vinfo[index] = ii, vhas |= 1u << index, vnew = true; }

    // the set of the frame's views, written when views came since the last one
    VkDescriptorSet view_set() {
        if (vnew) {
            if (vnext == kViewSets) throw std::runtime_error("VkExec: too many changes of the views in a frame");
            VkWriteDescriptorSet w[kViews];
            uint32_t n = 0;
            for (uint32_t i = 0; i < kViews; ++i) {
                if (!(vhas >> i & 1)) continue;
                const bool out = i >= kViewSrvs;
                w[n] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                w[n].dstSet = vsets[slot * kViewSets + vnext], w[n].dstBinding = out, w[n].dstArrayElement = out ? i - kViewSrvs : i;
                w[n].descriptorCount = 1, w[n].descriptorType = out ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
                w[n++].pImageInfo = &vinfo[i];
            }
            vkUpdateDescriptorSets(dev, n, w, 0, nullptr);
            ++vnext, vnew = false;
        }
        if (!vnext) throw std::runtime_error("VkExec: views kernel without views");
        return vsets[slot * kViewSets + vnext - 1];
    }

    Buffer image(uint32_t w, uint32_t h, VkFormat f, VkImageUsageFlags usage);
    // the new images out of UNDEFINED, colours zeroed; the caller's barrier follows
    void settle(VkCommandBuffer c) {
        if (fresh.empty()) return;
        const VkClearColorValue zero{};
        const VkImageSubresourceRange all{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        std::vector<VkImageMemoryBarrier> ibs;
        for (const VkBuf* i : fresh) {
            VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            ib.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, ib.image = i->img, ib.subresourceRange = all;
            ib.subresourceRange.aspectMask = aspects(i->fmt);
            ibs.push_back(ib);
        }
        vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, uint32_t(ibs.size()), ibs.data());
        for (const VkBuf* i : fresh)
            if (!has_depth(i->fmt)) vkCmdClearColorImage(c, i->img, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &all);
        fresh.clear();
    }
    void drop(VkBuf* r) {
        std::erase(fresh, r);
        if (r->view) vkDestroyImageView(dev, r->view, nullptr);
        if (r->img) vkDestroyImage(dev, r->img, nullptr);
        if (r->buf && !(vi && r->d3d)) vkDestroyBuffer(dev, r->buf, nullptr);
        if (r->mem) vkFreeMemory(dev, r->mem, nullptr);
        if (r->d3d) r->d3d->Release();
        delete r;
    }

    void submit(VkCommandBuffer c, VkFence f, const void* next = nullptr, const VkSemaphore* wait = nullptr, const VkSemaphore* signal = nullptr) {
        const VkPipelineStageFlags ws = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, next};
        si.waitSemaphoreCount = wait ? 1 : 0;
        si.pWaitSemaphores = wait;
        si.pWaitDstStageMask = &ws;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &c;
        si.signalSemaphoreCount = signal ? 1 : 0;
        si.pSignalSemaphores = signal;
        static std::mutex host_qm;
        std::lock_guard<std::mutex> l(hosted ? host_qm : qm);
        if (vi) hcheck(vi->LockCommandQueue(oq), "vkd3d-proton LockCommandQueue");
        const VkResult r = vkQueueSubmit(q, 1, &si, f);
        if (vi) vi->UnlockCommandQueue(oq);
        vcheck(r, "vkQueueSubmit");
    }

    void wait(VkFence f, const char* what) {
        const VkResult r = vkWaitForFences(dev, 1, &f, VK_TRUE, kWaitNs);
        if (r == VK_TIMEOUT) throw std::runtime_error(std::string(what) + ": the Vulkan device did not finish in 20 s");
        vcheck(r, what);
        vkResetFences(dev, 1, &f);
    }

    // a recording of our own, submitted and waited for (create-time work)
    template <class F> void once(F&& f) {
        std::lock_guard<std::recursive_mutex> l(own_m);
        vcheck(vkResetCommandBuffer(own, 0), "vkResetCommandBuffer");
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vcheck(vkBeginCommandBuffer(own, &bi), "vkBeginCommandBuffer");
        full_barrier(own);   // a fence wait alone does not make writes visible to the next submits' shaders
        f(own);
        full_barrier(own);
        vcheck(vkEndCommandBuffer(own), "vkEndCommandBuffer");
        submit(own, ownf);
        wait(ownf, "own recording");
    }

    // the pipeline cache written once new pipelines were built (at the next recording: the context is made by then)
    void save_pipelines() {
        if (!pc_new || pc_file.empty()) return;
        pc_new = false;
        size_t n = 0;
        if (vkGetPipelineCacheData(dev, pc, &n, nullptr) != VK_SUCCESS || !n) return;
        std::vector<char> d(n);
        if (vkGetPipelineCacheData(dev, pc, &n, d.data()) != VK_SUCCESS) return;
        std::error_code ec;
        std::filesystem::create_directories(pc_file.parent_path(), ec);
        std::filesystem::path tmp = pc_file;
        tmp += L".tmp";
        std::ofstream o(tmp, std::ios::binary);
        o.write(d.data(), std::streamsize(n));
        o.close();
        if (o) std::filesystem::rename(tmp, pc_file, ec);
        else std::filesystem::remove(tmp, ec);
    }

    void tick() {
        ++ticks;
        std::erase_if(grave, [&](auto& g) { return g.first <= ticks && (g.second(), true); });
    }

    void mark_qp(uint32_t query) {
        const uint32_t s = query / kQueries, idx = query % kQueries;
        if (s < kSlots && idx + 1 > qp_hwm[s]) qp_hwm[s] = idx + 1;
    }

    void reset_qp(VkCommandBuffer c, uint32_t s, uint32_t min_count) {
        if (s >= kSlots) return;
        const uint32_t n = std::min(kQueries, std::max(qp_hwm[s], min_count));
        if (n > 0) vkCmdResetQueryPool(c, qp, s * kQueries, n);
    }

    void start(VkCommandBuffer c, uint32_t s) {
        vcheck(vkResetCommandBuffer(c, 0), "vkResetCommandBuffer");
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vcheck(vkBeginCommandBuffer(c, &bi), "vkBeginCommandBuffer");
        reset_qp(c, s, c == own ? 0u : (pq ? kQueries : kNormalQueries));
        cur = c, slot = s, dirty = false, xfer = false, bound = VK_NULL_HANDLE, pushed = 256;
        view_start();
        if (pq && c != own) {
            vkCmdResetQueryPool(c, pq, s * kProfQueries, kProfQueries);
            vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pq, s * kProfQueries);
            pnames[s].clear(), pn[s] = 1;
        }
    }

    // the profile stamps of the frame last run in slot s (its fence waited for)
    void read_profile(uint32_t s) {
        last_names.clear(), last_ts.clear();
        if (!pq || pn[s] < 2) return;
        last_ts.resize(pn[s]);
        if (vkGetQueryPoolResults(dev, pq, s * kProfQueries, pn[s], pn[s] * 8, last_ts.data(), 8, VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
            last_ts.clear();
        else last_names = pnames[s];
    }
    std::vector<std::string> last_names;
    std::vector<uint64_t> last_ts;

    void stop(const std::string& what) {
        char b[48];
        snprintf(b, sizeof b, " (D3D12 device 0x%08lx)", (unsigned long)d3d->GetDeviceRemovedReason());
        lost = true, why = what + b;
    }

    // inside the game's ExecuteCommandLists, the list's first half handed to queue g: g signals, the frame's commands
    // wait for it on our queue and signal back, g waits for that before the second half. Under link->m.
    void run(ID3D12CommandQueue* g, uint32_t s) {
        if (lost || st[s] != Recorded) return;   // nothing of ours: the queue goes on
        const uint64_t v = ++value;
        if (FAILED(g->Signal(fto, v))) {
            stop("the game queue's Signal failed"), st[s] = Free;
            return;
        }
        VkTimelineSemaphoreSubmitInfo tv{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        tv.waitSemaphoreValueCount = tv.signalSemaphoreValueCount = 1;
        tv.pWaitSemaphoreValues = tv.pSignalSemaphoreValues = &v;
        try {
            submit(cmd[s], done[s], &tv, &sto, &sfrom);
        } catch (const std::exception& e) {
            stop(e.what()), st[s] = Free;   // no wait on the game's queue: its second half runs without our output
            return;
        }
        st[s] = Submitted;
        if (FAILED(g->Wait(ffrom, v))) stop("the game queue's Wait failed");
    }

    ~Impl() {
        if (link) {
            std::lock_guard<std::mutex> l(link->m);
            link->x = nullptr;
        }
        if (vi || hosted) {   // vkd3d-proton's or the game's device: our own recordings were waited for, the frames are the game's
            for (auto& g : grave) g.second();
            grave.clear();
            save_pipelines();
            if (pc) vkDestroyPipelineCache(dev, pc, nullptr);
            if (qp) vkDestroyQueryPool(dev, qp, nullptr);
            for (uint32_t s = 0; s < kSlots; ++s)
                if (done[s]) vkDestroyFence(dev, done[s], nullptr);
            if (ownf) vkDestroyFence(dev, ownf, nullptr);
            if (pool) vkDestroyCommandPool(dev, pool, nullptr);
            if (layout) vkDestroyPipelineLayout(dev, layout, nullptr);
            if (ulayout) vkDestroyPipelineLayout(dev, ulayout, nullptr);
            if (upool) vkDestroyDescriptorPool(dev, upool, nullptr);
            if (uset) vkDestroyDescriptorSetLayout(dev, uset, nullptr);
            if (vlayout) vkDestroyPipelineLayout(dev, vlayout, nullptr);
            if (vpool) vkDestroyDescriptorPool(dev, vpool, nullptr);
            if (vset) vkDestroyDescriptorSetLayout(dev, vset, nullptr);
            if (lin) vkDestroySampler(dev, lin, nullptr);
            if (oq) oq->Release();
            if (vi) vi->Release();
            return;
        }
        if (dev) {
            // frames on our queue: bounded waits; one stuck behind a signal of the game's queue that never came is let
            // go (and the game's queue with it) before the device goes
            auto idle = [&] {
                bool all = true;
                for (uint32_t s = 0; s < kSlots; ++s)
                    if (st[s] == Submitted) all = vkWaitForFences(dev, 1, &done[s], VK_TRUE, 2'000'000'000ull) == VK_SUCCESS && all;
                return all;
            };
            if (!idle()) {
                if (fto) fto->Signal(value + 1);
                idle();
                if (ffrom) ffrom->Signal(value + 1);
            }
            vkDeviceWaitIdle(dev);
            for (auto& g : grave) g.second();
            grave.clear();
            save_pipelines();
            if (pc) vkDestroyPipelineCache(dev, pc, nullptr);
            if (qp) vkDestroyQueryPool(dev, qp, nullptr);
            if (pq) vkDestroyQueryPool(dev, pq, nullptr);
            for (uint32_t s = 0; s < kSlots; ++s)
                if (done[s]) vkDestroyFence(dev, done[s], nullptr);
            if (ownf) vkDestroyFence(dev, ownf, nullptr);
            if (pool) vkDestroyCommandPool(dev, pool, nullptr);
            if (layout) vkDestroyPipelineLayout(dev, layout, nullptr);
            if (ulayout) vkDestroyPipelineLayout(dev, ulayout, nullptr);
            if (upool) vkDestroyDescriptorPool(dev, upool, nullptr);
            if (uset) vkDestroyDescriptorSetLayout(dev, uset, nullptr);
            if (sto) vkDestroySemaphore(dev, sto, nullptr);
            if (sfrom) vkDestroySemaphore(dev, sfrom, nullptr);
            vkDestroyDevice(dev, nullptr);
        }
        if (fto) fto->Release();
        if (ffrom) ffrom->Release();
        if (inst) vkDestroyInstance(inst, nullptr);
    }
};

VkExec::VkExec() : p_(std::make_unique<Impl>()) {}
VkExec::~VkExec() = default;

bool VkExec::init(ID3D12Device* d3d, const std::wstring& cache, std::string& err) {
    Impl& x = *p_;
    try {
#ifdef OPENSR_VK_LAZY
        osr_vk_load();
#endif
        x.d3d = d3d;
        if (SUCCEEDED(d3d->QueryInterface(kIIDInteropDevice1, reinterpret_cast<void**>(&x.vi))) && x.vi) {
            init_vkd3d();
        } else {
            if (ID3D12DXVKInteropDevice* old = nullptr; SUCCEEDED(d3d->QueryInterface(kIIDInteropDevice, reinterpret_cast<void**>(&old))) && old) {
                old->Release();
                throw std::runtime_error("vkd3d-proton without ID3D12DXVKInteropDevice1 (too old: use a current Proton)");
            }
            init_device();
        }
        init_common(cache);
        if (!x.vi) init_fences();
        x.link = std::make_shared<Impl::Link>();
        x.link->x = p_.get();
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

// vkd3d-proton (Proton): its Vulkan device, enabled extensions and features as they are
void VkExec::init_vkd3d() {
    Impl& x = *p_;
    vkd3d = true;
    hcheck(x.vi->GetVulkanHandles(&x.inst, &x.phys, &x.dev), "vkd3d-proton GetVulkanHandles");
    if (!x.inst || !x.phys || !x.dev) throw std::runtime_error("vkd3d-proton GetVulkanHandles gave no device");
    VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &drv};
    vkGetPhysicalDeviceProperties2(x.phys, &p2);
    name = p2.properties.deviceName;
    driver_info = drv.driverInfo;
    if (drv.driverID != 0 && drv.driverID != VK_DRIVER_ID_MESA_RADV &&
        drv.driverID != VK_DRIVER_ID_AMD_PROPRIETARY && drv.driverID != VK_DRIVER_ID_AMD_OPEN_SOURCE)
        throw std::invalid_argument("GPU " + name + " is not an AMD Radeon");
    if (p2.properties.limits.timestampPeriod <= 0) throw std::runtime_error("the Vulkan device has no timestamps");
    frequency = uint64_t(1e9 / double(p2.properties.limits.timestampPeriod) + 0.5);
    x.radv = drv.driverID == VK_DRIVER_ID_MESA_RADV;

    UINT ne = 0;
    hcheck(x.vi->GetDeviceExtensions(&ne, nullptr), "vkd3d-proton GetDeviceExtensions");
    std::vector<const char*> exts(ne);
    hcheck(x.vi->GetDeviceExtensions(&ne, exts.data()), "vkd3d-proton GetDeviceExtensions");
    auto has = [&](const char* e) { return std::any_of(exts.begin(), exts.end(), [&](const char* v) { return v && !strcmp(v, e); }); };
    const VkPhysicalDeviceFeatures2* f2 = nullptr;
    hcheck(x.vi->GetDeviceFeatures(&f2), "vkd3d-proton GetDeviceFeatures");
    if (!f2) throw std::runtime_error("vkd3d-proton GetDeviceFeatures gave none");
    const VkPhysicalDeviceVulkan11Features* v11 = nullptr;
    const VkPhysicalDeviceVulkan12Features* v12 = nullptr;
    const VkPhysicalDeviceVulkan13Features* v13 = nullptr;
    const VkPhysicalDeviceCooperativeMatrixFeaturesKHR* cm = nullptr;
    const VkPhysicalDeviceShaderFloat8FeaturesEXT* f8 = nullptr;
    for (auto* s = static_cast<const VkBaseInStructure*>(f2->pNext); s; s = s->pNext) {
        switch (s->sType) {
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES: v11 = reinterpret_cast<decltype(v11)>(s); break;
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: v12 = reinterpret_cast<decltype(v12)>(s); break;
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: v13 = reinterpret_cast<decltype(v13)>(s); break;
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR: cm = reinterpret_cast<decltype(cm)>(s); break;
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT: f8 = reinterpret_cast<decltype(f8)>(s); break;
        default: break;
        }
    }
    if (!v11 || !v12 || !v13 || !v12->bufferDeviceAddress || !v12->hostQueryReset || !v12->shaderFloat16 || !v11->storageBuffer16BitAccess ||
        !f2->features.shaderInt64 || !v13->subgroupSizeControl || !v13->computeFullSubgroups)
        throw std::runtime_error("vkd3d-proton's Vulkan device lacks buffer addresses / query reset / float16 / 16-bit storage / int64 / subgroup size control");
    coopmat = has(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) && cm && cm->cooperativeMatrix;
    if (!coopmat && x.radv) {
        // vkd3d-proton's official builds turn the matrices off where there are no FP8 ones (RX 7000), and that GPU passed
        // for an RX 6000 here; RADV builds the kernels whatever the device enabled, so the GPU itself is asked
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR c{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        VkPhysicalDeviceFeatures2 q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &c};
        vkGetPhysicalDeviceFeatures2(x.phys, &q);
        coopmat = c.cooperativeMatrix;
    }
    fp8 = coopmat && has(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME) && f8 && f8->shaderFloat8CooperativeMatrix && !getenv("OSR_NO_FP8");
    // the RX 9000 set declares workgroup memory explicit layout, which vkd3d-proton does not enable; the driver builds
    // it all the same (vkd3d-proton 3.2 on Windows: bit-exact to our own device), and the RX 7000 set is wrong on an
    // RX 9000
    if (fp8 && !has(VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME))
        note = "RX 9000 set without VK_KHR_workgroup_memory_explicit_layout enabled on vkd3d-proton's device";

    // our own recordings: the Vulkan queue of a D3D12 queue of ours
    D3D12_COMMAND_QUEUE_DESC qd{D3D12_COMMAND_LIST_TYPE_DIRECT};
    hcheck(x.d3d->CreateCommandQueue(&qd, IID_PPV_ARGS(&x.oq)), "CreateCommandQueue");
    UINT32 qf = 0;
    hcheck(x.vi->GetVulkanQueueInfo(x.oq, &x.q, &qf), "vkd3d-proton GetVulkanQueueInfo");
    if (!x.q) throw std::runtime_error("vkd3d-proton GetVulkanQueueInfo gave no queue");
    x.qf = qf;
    uint32_t nqf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(x.phys, &nqf, nullptr);
    std::vector<VkQueueFamilyProperties> qfp(nqf);
    vkGetPhysicalDeviceQueueFamilyProperties(x.phys, &nqf, qfp.data());
    if (x.qf >= nqf || !qfp[x.qf].timestampValidBits) throw std::runtime_error("vkd3d-proton's direct queue has no timestamps");
    vkGetPhysicalDeviceMemoryProperties(x.phys, &x.mp);
}

// a Vulkan device of our own on the D3D12 adapter (Windows)
void VkExec::init_device() {
    Impl& x = *p_;
    ID3D12Device* d3d = x.d3d;
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "opensr";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    vcheck(create_instance(ici, &x.inst), "vkCreateInstance");
    // the device with the D3D12 adapter's LUID, whatever other GPUs the PC has
    const LUID luid = d3d->GetAdapterLuid();
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(x.inst, &n, nullptr);
    std::vector<VkPhysicalDevice> devs(n);
    vkEnumeratePhysicalDevices(x.inst, &n, devs.data());
    float period = 0;
    for (auto d : devs) {
        VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES, &id};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &drv};
        vkGetPhysicalDeviceProperties2(d, &p2);
        if (!x.phys && id.deviceLUIDValid && !memcmp(id.deviceLUID, &luid, VK_LUID_SIZE)) {
            x.phys = d;
            name = p2.properties.deviceName;
            driver_info = drv.driverInfo;
            period = p2.properties.limits.timestampPeriod;
        }
    }
    if (!x.phys) throw std::runtime_error("no Vulkan device with the D3D12 adapter's LUID");
    if (period <= 0) throw std::runtime_error("the Vulkan device has no timestamps");
    frequency = uint64_t(1e9 / double(period) + 0.5);

    uint32_t ne = 0;
    vkEnumerateDeviceExtensionProperties(x.phys, nullptr, &ne, nullptr);
    std::vector<VkExtensionProperties> exts(ne);
    vkEnumerateDeviceExtensionProperties(x.phys, nullptr, &ne, exts.data());
    auto has = [&](const char* e) { return std::any_of(exts.begin(), exts.end(), [&](auto& v) { return !strcmp(v.extensionName, e); }); };
    std::vector<const char*> want{VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME, VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME};
    for (const char* e : want)
        if (!has(e)) throw std::runtime_error(std::string("no ") + e);
    // every feature the device has, as the compiler's device (vkc.cpp), so the driver builds the same code
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &v13};
    VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &v12};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v11};
    if (has(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) {
        want.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        v13.pNext = &cm;
    }
    VkPhysicalDeviceShaderFloat8FeaturesEXT f8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT};
    if (has(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME) && !getenv("OSR_NO_FP8")) {
        want.push_back(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME);
        f8.pNext = v13.pNext, v13.pNext = &f8;
    }
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pe{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
    if (getenv("OSR_VK_STATS") && has(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME)) {   // test kits: the driver's register counts
        want.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
        pe.pNext = v13.pNext, v13.pNext = &pe;
    }
    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wx{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR};
    if (has(VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME) && !getenv("OSR_NO_FP8")) {
        want.push_back(VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME);
        wx.pNext = v13.pNext, v13.pNext = &wx;
    }
    vkGetPhysicalDeviceFeatures2(x.phys, &f2);
    coopmat = cm.cooperativeMatrix;
    fp8 = coopmat && f8.shaderFloat8CooperativeMatrix;
    x.exec_props = pe.pipelineExecutableInfo;
    if (!v12.bufferDeviceAddress || !v12.timelineSemaphore || !v12.hostQueryReset || !v12.shaderFloat16 || !v11.storageBuffer16BitAccess ||
        !f2.features.shaderInt64 || !v13.subgroupSizeControl || !v13.computeFullSubgroups)
        throw std::runtime_error("the Vulkan device lacks buffer addresses / timeline semaphores / query reset / float16 / 16-bit storage / int64 / subgroup size control");
    uint32_t nqf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(x.phys, &nqf, nullptr);
    std::vector<VkQueueFamilyProperties> qfp(nqf);
    vkGetPhysicalDeviceQueueFamilyProperties(x.phys, &nqf, qfp.data());
    x.qf = nqf;
    for (uint32_t i = 0; i < nqf && x.qf == nqf; ++i)
        if ((qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qfp[i].timestampValidBits) x.qf = i;
    if (x.qf == nqf) throw std::runtime_error("no Vulkan compute queue with timestamps");
    float prio = 1.f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = x.qf;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = uint32_t(want.size());
    dci.ppEnabledExtensionNames = want.data();
    vcheck(vkCreateDevice(x.phys, &dci, nullptr, &x.dev), "vkCreateDevice");
    vkGetDeviceQueue(x.dev, x.qf, 0, &x.q);
    vkGetPhysicalDeviceMemoryProperties(x.phys, &x.mp);
    x.memprops = reinterpret_cast<PFN_vkGetMemoryWin32HandlePropertiesKHR>(vkGetDeviceProcAddr(x.dev, "vkGetMemoryWin32HandlePropertiesKHR"));
    x.importsem = reinterpret_cast<PFN_vkImportSemaphoreWin32HandleKHR>(vkGetDeviceProcAddr(x.dev, "vkImportSemaphoreWin32HandleKHR"));
    if (!x.memprops || !x.importsem) throw std::runtime_error("no Win32 handle import functions");
}

void VkExec::init_common(const std::wstring& cache) {
    Impl& x = *p_;
    if (const char* e = getenv("OSR_RADV_KERNELS"); e && *e) x.radv = *e != '0';
    // by RADV's version: Wine hides the extensions it does not know, and RADV builds the instruction enabled or not
    VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &drv};
    vkGetPhysicalDeviceProperties2(x.phys, &p2);
    x.dot2 = drv.driverID == VK_DRIVER_ID_MESA_RADV && p2.properties.driverVersion >= VK_MAKE_VERSION(26, 1, 0);
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 256};
    VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    lci.pushConstantRangeCount = 1;
    lci.pPushConstantRanges = &pcr;
    vcheck(vkCreatePipelineLayout(x.dev, &lci, nullptr, &x.layout), "vkCreatePipelineLayout");
    const VkDescriptorSetLayoutBinding ub{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = 1, dli.pBindings = &ub;
    vcheck(vkCreateDescriptorSetLayout(x.dev, &dli, nullptr, &x.uset), "vkCreateDescriptorSetLayout");
    lci.setLayoutCount = 1, lci.pSetLayouts = &x.uset;
    vcheck(vkCreatePipelineLayout(x.dev, &lci, nullptr, &x.ulayout), "vkCreatePipelineLayout");
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = x.qf;
    vcheck(vkCreateCommandPool(x.dev, &pci, nullptr, &x.pool), "vkCreateCommandPool");
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = x.pool;
    cai.commandBufferCount = kSlots;
    vcheck(vkAllocateCommandBuffers(x.dev, &cai, x.cmd), "vkAllocateCommandBuffers");
    cai.commandBufferCount = 1;
    vcheck(vkAllocateCommandBuffers(x.dev, &cai, &x.own), "vkAllocateCommandBuffers");
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    for (uint32_t s = 0; s < kSlots; ++s) vcheck(vkCreateFence(x.dev, &fci, nullptr, &x.done[s]), "vkCreateFence");
    vcheck(vkCreateFence(x.dev, &fci, nullptr, &x.ownf), "vkCreateFence");
    VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpi.queryCount = kSlots * kQueries;
    vcheck(vkCreateQueryPool(x.dev, &qpi, nullptr, &x.qp), "vkCreateQueryPool");
    vkResetQueryPool(x.dev, x.qp, 0, kSlots * kQueries);
    if (getenv("OSR_VK_PROFILE") && !x.vi && !x.hosted) {
        profile = true;
        qpi.queryCount = kSlots * kProfQueries;
        vcheck(vkCreateQueryPool(x.dev, &qpi, nullptr, &x.pq), "vkCreateQueryPool");
        vkResetQueryPool(x.dev, x.pq, 0, kSlots * kProfQueries);
    }
    if (const char* f = getenv("OSR_VK_STATS"); f && *f && x.exec_props) x.stats_file = osr::u8::path(f);
    // the driver builds a pipeline in up to ~1 s (the RX 6000 set's unrolled loops): kept across runs. The data
    // carries the driver's own identity; another driver's is refused by it and rebuilt
    std::vector<char> pd;
    if (!cache.empty()) {
        x.pc_file = std::filesystem::path(cache) / L"vk-pipelines.bin";
        std::ifstream f(x.pc_file, std::ios::binary);
        if (f) pd.assign(std::istreambuf_iterator<char>(f), {});
    }
    VkPipelineCacheCreateInfo pci2{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    pci2.initialDataSize = pd.size();
    pci2.pInitialData = pd.empty() ? nullptr : pd.data();
    if (vkCreatePipelineCache(x.dev, &pci2, nullptr, &x.pc) != VK_SUCCESS) {
        pci2.initialDataSize = 0, pci2.pInitialData = nullptr;
        vcheck(vkCreatePipelineCache(x.dev, &pci2, nullptr, &x.pc), "vkCreatePipelineCache");
    }
}

void VkExec::init_fences() {
    Impl& x = *p_;
    ID3D12Device* d3d = x.d3d;
    // the two fences of the hand-over: D3D12 fences, shared, imported as timeline semaphores
    for (auto [f, s] : {std::pair{&x.fto, &x.sto}, std::pair{&x.ffrom, &x.sfrom}}) {
        hcheck(d3d->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(f)), "CreateFence (shared)");
        HANDLE h = nullptr;
        hcheck(d3d->CreateSharedHandle(*f, nullptr, GENERIC_ALL, nullptr, &h), "CreateSharedHandle (fence)");
        VkSemaphoreTypeCreateInfo ty{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        ty.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &ty};
        VkResult r = vkCreateSemaphore(x.dev, &sci, nullptr, s);
        if (r == VK_SUCCESS) {
            VkImportSemaphoreWin32HandleInfoKHR im{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR};
            im.semaphore = *s;
            im.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT;
            im.handle = h;
            r = x.importsem(x.dev, &im);
            if (r != VK_SUCCESS) {   // Wine / Proton (vkd3d-proton) may take its shared fences only as opaque handles
                im.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
                if ((r = x.importsem(x.dev, &im)) == VK_SUCCESS) fence_handles = "opaque Win32";
            }
        }
        CloseHandle(h);
        vcheck(r, "import of a D3D12 fence");
    }
}

ID3D12Resource* VkExec::d3d(const Buffer& b) { return b.res ? static_cast<VkBuf*>(b.res)->d3d : nullptr; }

Buffer VkExec::create(uint64_t size, bool shared) {
    Impl& x = *p_;
    if (x.hosted) shared = false;   // the game's images are copied by Vulkan commands
    auto* r = new VkBuf;
    Buffer b;
    if (x.vi) {   // vkd3d-proton: a D3D12 committed buffer (zeroed) and its place in vkd3d-proton's VkBuffer
        try {
            D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
            D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_BUFFER, 0, (std::max<uint64_t>(size, 256) + 65535) & ~65535ull, 1, 1, 1,
                                   DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS};
            hcheck(x.d3d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&r->d3d)),
                   "CreateCommittedResource");
            UINT64 h = 0;
            hcheck(x.vi->GetVulkanResourceInfo(r->d3d, &h, &r->off), "vkd3d-proton GetVulkanResourceInfo");
            if (!h) throw std::runtime_error("vkd3d-proton GetVulkanResourceInfo gave no buffer");
            r->buf = reinterpret_cast<VkBuffer>(h);
            VkBufferDeviceAddressInfo dai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
            dai.buffer = r->buf;
            b.addr = vkGetBufferDeviceAddress(x.dev, &dai) + r->off;
            buffer_handles = "vkd3d-proton's own (interop)";
        } catch (...) {
            x.drop(r);
            throw;
        }
        b.res = r;
        b.size = size;
        return b;
    }
    try {
        VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, shared ? &ext : nullptr};
        bi.size = std::max<uint64_t>(size, 256);
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                   VK_BUFFER_USAGE_TRANSFER_DST_BIT | (shared ? 0 : VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        VkMemoryAllocateFlagsInfo fi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &fi};
        VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
        VkImportMemoryWin32HandleInfoKHR im{VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR, &ded};
        HANDLE h = nullptr;
        if (shared) {
            // a D3D12 committed buffer (zeroed, as D3dGpu's) the game's list copies into or out of. 16 MB at least:
            // in Cyberpunk 2077 the driver refused, for a while, the handles of smaller shared buffers (mochizuki runtime)
            D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
            D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_BUFFER, 0, std::max<uint64_t>((bi.size + 65535) & ~65535ull, 16ull << 20), 1, 1, 1,
                                   DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE};
            hcheck(x.d3d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_SHARED, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&r->d3d)),
                   "CreateCommittedResource (shared)");
            hcheck(x.d3d->CreateSharedHandle(r->d3d, nullptr, GENERIC_ALL, nullptr, &h), "CreateSharedHandle (buffer)");
            bi.size = rd.Width;
            ai.allocationSize = x.d3d->GetResourceAllocationInfo(0, 1, &rd).SizeInBytes;
        }
        VkResult res = vkCreateBuffer(x.dev, &bi, nullptr, &r->buf);
        if (res == VK_SUCCESS) {
            VkMemoryRequirements req;
            vkGetBufferMemoryRequirements(x.dev, r->buf, &req);
            ai.allocationSize = std::max(ai.allocationSize, req.size);
            uint32_t bits = req.memoryTypeBits;
            if (shared) {
                VkMemoryWin32HandlePropertiesKHR hp{VK_STRUCTURE_TYPE_MEMORY_WIN32_HANDLE_PROPERTIES_KHR};
                res = x.memprops(x.dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT, h, &hp);
                bits &= hp.memoryTypeBits;
                ded.buffer = r->buf;
                im.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT;
                im.handle = h;
                fi.pNext = &im;
            }
            if (res == VK_SUCCESS) {
                ai.memoryTypeIndex = x.mtype(bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                res = vkAllocateMemory(x.dev, &ai, nullptr, &r->mem);
            }
        }
        if (shared && res == VK_SUCCESS) buffer_handles = "D3D12 resource handles";
        if (shared && res != VK_SUCCESS) {   // Wine / Proton (vkd3d-proton): the shared resource as an opaque handle
            if (r->buf) vkDestroyBuffer(x.dev, r->buf, nullptr), r->buf = VK_NULL_HANDLE;
            ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
            res = vkCreateBuffer(x.dev, &bi, nullptr, &r->buf);
            if (res == VK_SUCCESS) {
                VkMemoryRequirements req;
                vkGetBufferMemoryRequirements(x.dev, r->buf, &req);
                ai.allocationSize = std::max(ai.allocationSize, req.size);
                ded.buffer = r->buf;
                im.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
                ai.memoryTypeIndex = x.mtype(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                if ((res = vkAllocateMemory(x.dev, &ai, nullptr, &r->mem)) == VK_SUCCESS) buffer_handles = "opaque Win32 handles";
            }
        }
        if (h) CloseHandle(h);
        vcheck(res, shared ? "import of a D3D12 buffer" : "vkAllocateMemory");
        vcheck(vkBindBufferMemory(x.dev, r->buf, r->mem, 0), "vkBindBufferMemory");
        if (!shared) {   // zeroed as a D3D12 committed buffer is
            if (x.cur) vkCmdFillBuffer(x.cur, r->buf, 0, VK_WHOLE_SIZE, 0), x.dirty = x.xfer = true;
            else x.once([&](VkCommandBuffer c) { vkCmdFillBuffer(c, r->buf, 0, VK_WHOLE_SIZE, 0); });
        }
        VkBufferDeviceAddressInfo dai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        dai.buffer = r->buf;
        b.addr = vkGetBufferDeviceAddress(x.dev, &dai);
    } catch (...) {
        x.drop(r);
        throw;
    }
    b.res = r;
    b.size = size;
    return b;
}

Buffer VkExec::create_upload(uint64_t size) {
    Impl& x = *p_;
    VkBuf* r = x.host(size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, false);
    Buffer b;
    try {
        vcheck(vkMapMemory(x.dev, r->mem, 0, VK_WHOLE_SIZE, 0, &b.map), "vkMapMemory");
    } catch (...) {
        x.drop(r);
        throw;
    }
    VkBufferDeviceAddressInfo dai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    dai.buffer = r->buf;
    b.addr = vkGetBufferDeviceAddress(x.dev, &dai);
    b.res = r;
    b.size = size;
    return b;
}

void VkExec::free(Buffer& b) {
    if (auto* r = static_cast<VkBuf*>(b.res)) p_->grave.push_back({p_->ticks + kSlots + 2, [x = p_.get(), r] { x->drop(r); }});
    b = Buffer{};
}

void VkExec::upload(const Buffer& b, const void* src, uint64_t size, uint64_t off) {
    Impl& x = *p_;
    VkBuf* s = x.host(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false);
    try {
        void* m = nullptr;
        vcheck(vkMapMemory(x.dev, s->mem, 0, VK_WHOLE_SIZE, 0, &m), "vkMapMemory");
        memcpy(m, src, size_t(size));
        vkUnmapMemory(x.dev, s->mem);
        auto* d = static_cast<VkBuf*>(b.res);
        const VkBufferCopy c{0, d->off + off, size};
        x.once([&](VkCommandBuffer cb) { vkCmdCopyBuffer(cb, s->buf, d->buf, 1, &c); });
    } catch (...) {
        x.drop(s);
        throw;
    }
    x.drop(s);
}

void VkExec::download(const Buffer& b, void* dst, uint64_t size, uint64_t off) {
    Impl& x = *p_;
    VkBuf* s = x.host(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
    try {
        auto* r = static_cast<VkBuf*>(b.res);
        const VkBufferCopy c{r->off + off, 0, size};
        x.once([&](VkCommandBuffer cb) { vkCmdCopyBuffer(cb, r->buf, s->buf, 1, &c); });
        void* m = nullptr;
        vcheck(vkMapMemory(x.dev, s->mem, 0, VK_WHOLE_SIZE, 0, &m), "vkMapMemory");
        memcpy(dst, m, size_t(size));
        vkUnmapMemory(x.dev, s->mem);
    } catch (...) {
        x.drop(s);
        throw;
    }
    x.drop(s);
}

void VkExec::weights(const Buffer& b) {
    Impl& x = *p_;
    if (x.upool) x.grave.push_back({x.ticks + kSlots + 2, [d = x.dev, p = x.upool] { vkDestroyDescriptorPool(d, p, nullptr); }});
    x.upool = VK_NULL_HANDLE, x.wset = VK_NULL_HANDLE;
    const VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1};
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = 1, pi.poolSizeCount = 1, pi.pPoolSizes = &ps;
    vcheck(vkCreateDescriptorPool(x.dev, &pi, nullptr, &x.upool), "vkCreateDescriptorPool");
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = x.upool, ai.descriptorSetCount = 1, ai.pSetLayouts = &x.uset;
    vcheck(vkAllocateDescriptorSets(x.dev, &ai, &x.wset), "vkAllocateDescriptorSets");
    const auto* r = static_cast<const VkBuf*>(b.res);
    const VkDescriptorBufferInfo bi{r->buf, r->off, kWeightsUbo};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = x.wset, w.descriptorCount = 1, w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, w.pBufferInfo = &bi;
    vkUpdateDescriptorSets(x.dev, 1, &w, 0, nullptr);
}

// A 2D image of ours the *_tv / *_tbv kernels sample and store. Zeroed, as the D3D12 one, by the first frame recorded after
// it (begin_host): on the queue family that uses it
Buffer VkExec::create_tex(uint32_t w, uint32_t h, uint32_t dxgi) {
    if (!p_->hosted) throw std::runtime_error("VkExec: textures are for the Vulkan host");
    return p_->image(w, h, vk_format(DXGI_FORMAT(dxgi)), VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
}
bool VkExec::stand_in(const OsrVkImage& im, uint32_t w, uint32_t h, bool out, Buffer& own, OsrVkImage& as) {
    Impl& x = *p_;
    const auto f = VkFormat(im.format);
    auto* r = static_cast<VkBuf*>(own.res);
    if (!r || r->fmt != f || r->w < w || r->h < h) {
        const VkImageUsageFlags u = out ? VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT
                                        : VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        VkImageFormatProperties fp;
        if (vkGetPhysicalDeviceImageFormatProperties(x.phys, f, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL, u, 0, &fp) != VK_SUCCESS) return false;
        free(own);
        own = x.image(w, h, f, u);
        x.settle(x.cur), full_barrier(x.cur);
        r = static_cast<VkBuf*>(own.res);
    }
    as = {reinterpret_cast<uint64_t>(r->img), reinterpret_cast<uint64_t>(r->view), im.format, r->w, r->h,
          uint32_t(out ? VK_IMAGE_USAGE_STORAGE_BIT : VK_IMAGE_USAGE_SAMPLED_BIT), 0, 0};
    return true;
}
Buffer VkExec::Impl::image(uint32_t w, uint32_t h, VkFormat f, VkImageUsageFlags usage) {
    Impl& x = *this;
    auto* r = new VkBuf;
    try {
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D, ci.format = f, ci.extent = {w, h, 1}, ci.mipLevels = 1, ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.usage = usage;
        r->fmt = f, r->w = w, r->h = h;
        vcheck(vkCreateImage(x.dev, &ci, nullptr, &r->img), "vkCreateImage");
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(x.dev, r->img, &req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size, ai.memoryTypeIndex = x.mtype(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vcheck(vkAllocateMemory(x.dev, &ai, nullptr, &r->mem), "vkAllocateMemory (image)");
        vcheck(vkBindImageMemory(x.dev, r->img, r->mem, 0), "vkBindImageMemory");
        VkImageViewCreateInfo vc{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vc.image = r->img, vc.viewType = VK_IMAGE_VIEW_TYPE_2D, vc.format = ci.format;
        vc.subresourceRange = {VkImageAspectFlags(has_depth(f) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0, 1, 0, 1};
        vcheck(vkCreateImageView(x.dev, &vc, nullptr, &r->view), "vkCreateImageView");
        x.fresh.push_back(r);
    } catch (...) {
        x.drop(r);
        throw;
    }
    Buffer b;
    b.res = r;
    return b;
}

void VkExec::view(const Buffer& t, uint32_t index) {
    p_->view_put(index, {VK_NULL_HANDLE, static_cast<const VkBuf*>(t.res)->view, VK_IMAGE_LAYOUT_GENERAL});
}

// The views of the *_v kernels (vkd3d-proton and the Vulkan host: the game's images are on this device)
bool VkExec::init_views(std::string& why) {
    Impl& x = *p_;
    if (x.hosted && (!x.hviews || mesa)) return why = mesa ? "not tried on Mesa" : "the Vulkan host reads copies (a device without partially bound descriptors or stores without a format)", false;
    if (!x.vi && !x.hosted) return why = "the Vulkan executor reads copies", false;
    if (x.vpool) return true;
    constexpr uint32_t n = kSlots * Impl::kViewSets;
    const VkDescriptorPoolSize ps[3] = {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, n * kViewSrvs}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, n * (kViews - kViewSrvs)},
                                        {VK_DESCRIPTOR_TYPE_SAMPLER, n}};
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = n, pi.poolSizeCount = 3, pi.pPoolSizes = ps;
    if (!make_views_layout(x.dev, x.lin, x.vset, x.vlayout) || vkCreateDescriptorPool(x.dev, &pi, nullptr, &x.vpool) != VK_SUCCESS)
        return why = "Vulkan descriptor set for the views failed", false;
    std::vector<VkDescriptorSetLayout> ls(n, x.vset);
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = x.vpool, ai.descriptorSetCount = n, ai.pSetLayouts = ls.data();
    if (vkAllocateDescriptorSets(x.dev, &ai, x.vsets) != VK_SUCCESS) return why = "Vulkan descriptor sets for the views failed", false;
    return true;
}

// The image's own format, or the float one of an R32 / R16 typeless texture (vkd3d-proton makes those as UINT and lets
// the float view); a depth image only as itself
bool VkExec::viewable(ID3D12Resource* r, uint32_t dxgi) const {
    UINT64 h = 0, off = 0;
    VkFormat made = VK_FORMAT_UNDEFINED;
    if (FAILED(p_->vi->GetVulkanResourceInfo1(r, &h, &off, &made)) || !h) return false;
    const VkFormat f = vk_format(DXGI_FORMAT(dxgi));
    const DXGI_FORMAT d = r->GetDesc().Format;
    return f != VK_FORMAT_UNDEFINED && (made == f || (f == VK_FORMAT_R32_SFLOAT && (made == VK_FORMAT_D32_SFLOAT || made == VK_FORMAT_D32_SFLOAT_S8_UINT)) ||
                                        d == DXGI_FORMAT_R32_TYPELESS || d == DXGI_FORMAT_R16_TYPELESS);
}

// a view of the recording: destroyed some recordings later, never kept (the game may destroy a texture and get its
// handle again for another one)
void VkExec::view(ID3D12Resource* r, uint32_t index, uint32_t dxgi, uint32_t state) {
    Impl& x = *p_;
    UINT64 h = 0, off = 0;
    VkFormat made = VK_FORMAT_UNDEFINED;
    hcheck(x.vi->GetVulkanResourceInfo1(r, &h, &off, &made), "vkd3d-proton GetVulkanResourceInfo1");
    const bool out = index >= kViewSrvs, depth = made == VK_FORMAT_D32_SFLOAT || made == VK_FORMAT_D32_SFLOAT_S8_UINT;
    VkImageViewUsageCreateInfo ui{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
    ui.usage = out ? VK_IMAGE_USAGE_STORAGE_BIT : VK_IMAGE_USAGE_SAMPLED_BIT;
    VkImageViewCreateInfo vc{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, &ui};
    vc.image = reinterpret_cast<VkImage>(h);
    vc.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vc.format = depth ? made : vk_format(DXGI_FORMAT(dxgi));
    vc.subresourceRange = {VkImageAspectFlags(depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0, 1, 0, 1};
    VkDescriptorImageInfo ii{VK_NULL_HANDLE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL};
    vcheck(vkCreateImageView(x.dev, &vc, nullptr, &ii.imageView), "vkCreateImageView");
    x.grave.push_back({x.ticks + kSlots + 2, [d = x.dev, v = ii.imageView] { vkDestroyImageView(d, v, nullptr); }});
    if (!out) x.vi->GetVulkanImageLayout(r, D3D12_RESOURCE_STATES(state), &ii.imageLayout);
    x.view_put(index, ii);
}

// the same for a Vulkan game's image, or its stand_in. Not through the game's own view of it: that one may be an array's, of another usage or of
// the depth and the stencil at once
void VkExec::view(const OsrVkImage& im, uint32_t index, uint32_t layout, bool own) {
    Impl& x = *p_;
    if (own) return x.view_put(index, {VK_NULL_HANDLE, reinterpret_cast<VkImageView>(im.view), VkImageLayout(layout)});
    const VkFormat f = VkFormat(im.format);
    const bool depth = f == VK_FORMAT_D32_SFLOAT || f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_D16_UNORM;
    VkImageViewUsageCreateInfo ui{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
    ui.usage = index >= kViewSrvs ? VK_IMAGE_USAGE_STORAGE_BIT : VK_IMAGE_USAGE_SAMPLED_BIT;
    VkImageViewCreateInfo vc{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, &ui};
    vc.image = reinterpret_cast<VkImage>(im.image);
    vc.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vc.format = f;
    vc.subresourceRange = {VkImageAspectFlags(depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), im.mip, 1, im.layer, 1};
    VkImageView v = VK_NULL_HANDLE;
    vcheck(vkCreateImageView(x.dev, &vc, nullptr, &v), "vkCreateImageView");
    x.grave.push_back({x.ticks + kSlots + 2, [d = x.dev, v] { vkDestroyImageView(d, v, nullptr); }});
    x.view_put(index, {VK_NULL_HANDLE, v, VkImageLayout(layout)});
}

Kernel VkExec::load(const std::string& path, uint32_t subgroup, bool pad) {
    Impl& x = *p_;
    Kernel k;
    std::filesystem::path sp = osr::u8::path(path);
    k.name = sp.stem().string();
    k.pad = pad;
    k.views = views_kernel(k.name);
    if (k.views && !x.vpool) throw std::runtime_error(k.name + ": views kernel without descriptor sets");
    if (const auto r = sp.parent_path() / "radv" / sp.filename(); x.radv && std::filesystem::exists(r) &&
        (x.dot2 || !std::filesystem::exists(sp.parent_path() / "rdna2.txt"))) sp = r, ++radv_kernels;
    std::ifstream f(sp, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<char> code((std::istreambuf_iterator<char>(f)), {});
    VkShaderModuleCreateInfo sci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    sci.codeSize = code.size();
    sci.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule mod = VK_NULL_HANDLE;
    vcheck(vkCreateShaderModule(x.dev, &sci, nullptr, &mod), "vkCreateShaderModule");
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = mod;
    cpi.stage.pName = "main";
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    rss.requiredSubgroupSize = subgroup;
    for (size_t i = 5; i + 3 < code.size() / 4; i += sci.pCode[i] >> 16 ? sci.pCode[i] >> 16 : 1)
        if ((sci.pCode[i] & 0xffff) == 71 && sci.pCode[i + 2] == 34) k.ubo = !k.views;   // OpDecorate DescriptorSet
    if (subgroup) {
        cpi.stage.pNext = &rss;
        // full subgroups only where the spec allows them (workgroup width a multiple of the subgroup): the 16 x 16
        // kernels get none, as the driver gives them anyway (VUID-VkPipelineShaderStageCreateInfo-pNext-02757)
        uint32_t wx = 0;
        const auto* w = reinterpret_cast<const uint32_t*>(code.data());
        for (size_t i = 5; i + 3 < code.size() / 4; i += w[i] >> 16 ? w[i] >> 16 : 1)
            if ((w[i] & 0xffff) == 16 && w[i + 2] == 17) wx = w[i + 3];   // OpExecutionMode LocalSize x
        if (wx % subgroup == 0) cpi.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    }
    cpi.layout = k.views ? x.vlayout : k.ubo ? x.ulayout : x.layout;
    if (!x.stats_file.empty()) cpi.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
    VkPipelineCreationFeedback fb{};
    VkPipelineCreationFeedbackCreateInfo fci{VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO};
    fci.pPipelineCreationFeedback = &fb;
    cpi.pNext = &fci;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (x.twin) {
        try {
            bool hit = false;
            pipe = x.twin->make(path, subgroup, sci, cpi, k.ubo, k.views, hit);
            ++(hit ? hits : misses);
        } catch (const std::exception& e) {   // compiled on the game's device from here on
            note = std::string("compiled under the game's driver profile: ") + e.what();
            x.twin.reset();
        }
    }
    const bool twin = pipe != VK_NULL_HANDLE;
    const VkResult r = twin ? VK_SUCCESS : vkCreateComputePipelines(x.dev, x.pc, 1, &cpi, nullptr, &pipe);
    if (r == VK_SUCCESS && !twin) {
        const bool hit = (fb.flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT) && (fb.flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT);
        ++(hit ? hits : misses);
        x.pc_new |= !hit;
    }
    vkDestroyShaderModule(x.dev, mod, nullptr);
    vcheck(r, ("vkCreateComputePipelines " + k.name).c_str());
    k.pso = reinterpret_cast<void*>(pipe);
    if (!x.stats_file.empty()) write_stats(k.name, reinterpret_cast<void*>(pipe));
    return k;
}

// OSR_VK_STATS=<file>: one line per pipeline, the driver's statistics as it names them (test kits: VGPRs, SGPRs, LDS,
// scratch of the real card's compiler)
void VkExec::write_stats(const std::string& name, void* pipe) {
    Impl& x = *p_;
    auto gpe = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(vkGetDeviceProcAddr(x.dev, "vkGetPipelineExecutablePropertiesKHR"));
    auto gst = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(vkGetDeviceProcAddr(x.dev, "vkGetPipelineExecutableStatisticsKHR"));
    if (!gpe || !gst) return;
    VkPipelineInfoKHR pi{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
    pi.pipeline = reinterpret_cast<VkPipeline>(pipe);
    uint32_t ne = 0;
    if (gpe(x.dev, &pi, &ne, nullptr) != VK_SUCCESS) return;
    std::vector<VkPipelineExecutablePropertiesKHR> ep(ne, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
    if (gpe(x.dev, &pi, &ne, ep.data()) != VK_SUCCESS) return;
    std::string line = name;
    for (uint32_t e = 0; e < ne; ++e) {
        VkPipelineExecutableInfoKHR ei{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
        ei.pipeline = reinterpret_cast<VkPipeline>(pipe), ei.executableIndex = e;
        uint32_t ns = 0;
        if (gst(x.dev, &ei, &ns, nullptr) != VK_SUCCESS) continue;
        std::vector<VkPipelineExecutableStatisticKHR> st(ns, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
        if (gst(x.dev, &ei, &ns, st.data()) != VK_SUCCESS) continue;
        line += std::string("\tsubgroup ") + std::to_string(ep[e].subgroupSize);
        for (auto& s : st) {
            char v[64];
            switch (s.format) {
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR: snprintf(v, sizeof v, "%u", s.value.b32); break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR: snprintf(v, sizeof v, "%lld", (long long)s.value.i64); break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR: snprintf(v, sizeof v, "%llu", (unsigned long long)s.value.u64); break;
            default: snprintf(v, sizeof v, "%g", s.value.f64);
            }
            line += std::string("\t") + s.name + "=" + v;
        }
    }
    std::ofstream o(x.stats_file, std::ios::app);
    o << line << "\n";
}

void VkExec::free(Kernel& k) {
    if (k.pso) p_->grave.push_back({p_->ticks + kSlots + 2, [d = p_->dev, pipe = reinterpret_cast<VkPipeline>(k.pso)] { vkDestroyPipeline(d, pipe, nullptr); }});
    k = Kernel{};
}

void VkExec::begin(uint32_t slot) {
    Impl& x = *p_;
    const uint32_t s = slot % kSlots;
    if (x.vi) {   // kept until the hand-over; nothing to wait for (the slots turn as D3dGpu's)
        x.tick();
        x.save_pipelines();
        x.ops.clear();
        x.defer = true, x.slot = s, x.dirty = false, x.bound = VK_NULL_HANDLE, x.pushed = 256;
        x.view_start();
        return;
    }
    uint8_t st;
    {
        std::lock_guard<std::mutex> l(x.link->m);
        if (x.lost) throw std::runtime_error("the Vulkan executor stopped: " + x.why);
        st = x.st[s];
        if (st == Impl::Recorded) throw std::runtime_error("the frame recorded 8 evaluations ago was never executed");
    }
    if (st == Impl::Submitted) x.wait(x.done[s], "the frame of 8 evaluations ago");
    if (x.pq) {
        if (st == Impl::Submitted) x.read_profile(s);
        else x.last_names.clear(), x.last_ts.clear();
    }
    {
        std::lock_guard<std::mutex> l(x.link->m);
        x.st[s] = Impl::Recording;
    }
    x.tick();
    x.save_pipelines();
    x.start(x.cmd[s], s);
}

void VkExec::begin_own() {
    Impl& x = *p_;
    x.own_m.lock();
    try {
        x.tick();
        x.start(x.own, kSlots - 1);
    } catch (...) {
        x.own_m.unlock();
        throw;
    }
}

void VkExec::submit_own() {
    Impl& x = *p_;
    x.cur = VK_NULL_HANDLE;
    try {
        full_barrier(x.own);
        vcheck(vkEndCommandBuffer(x.own), "vkEndCommandBuffer");
        x.submit(x.own, x.ownf);
        x.wait(x.ownf, "own recording");
    } catch (...) {
        x.own_m.unlock();
        throw;
    }
    x.own_m.unlock();
}

void VkExec::dispatch(const Kernel& k, const void* push, uint32_t push_size, uint32_t gx, uint32_t gy, uint32_t gz) {
    Impl& x = *p_;
    if (!x.cur && !x.defer) throw std::runtime_error("VkExec: recording outside begin()");
    // the push block as D3dGpu's root constants: the RX 6000 set's from byte 16, the rest zeros
    const uint32_t at = k.pad ? 16 : 0;
    if (push_size + at > kMaxPushBytes) throw std::runtime_error("push constants do not fit");
    uint8_t w[256] = {};
    memcpy(w + at, push, push_size);
    // of the block only what may differ from the last push: the rest is zeros there already
    const uint32_t mine = (at + push_size + 3) & ~3u, wn = std::max(mine, x.pushed);
    x.pushed = mine;
    if (x.dirty) barrier();   // every dispatch sees the previous ones (the chain is a strict sequence)
    const auto pipe = reinterpret_cast<VkPipeline>(k.pso);
    const bool bind = x.bound != pipe;
    x.bound = pipe;
    const bool prof = x.pq && x.cur && x.cur != x.own && x.pn[x.slot] + 3 <= kProfQueries;
    if (prof) vkCmdWriteTimestamp(x.cur, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, x.pq, x.slot * kProfQueries + x.pn[x.slot]++);
    if (k.ubo && !x.wset) throw std::runtime_error(k.name + ": no weights buffer");
    x.rec([=, layout = k.views ? x.vlayout : k.ubo ? x.ulayout : x.layout, set = k.views ? x.view_set() : k.ubo ? x.wset : VK_NULL_HANDLE](VkCommandBuffer c) {
        if (bind) vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        if (set) vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(c, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, wn, w);
        if (gx && gy && gz) vkCmdDispatch(c, gx, gy, gz);
    });
    if (prof) {
        vkCmdWriteTimestamp(x.cur, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, x.pq, x.slot * kProfQueries + x.pn[x.slot]++);
        x.pnames[x.slot].push_back(k.name + " " + std::to_string(gx) + "x" + std::to_string(gy) + "x" + std::to_string(gz));
    }
    x.dirty = true;
}

void VkExec::barrier() {
    Impl& x = *p_;
    if (!x.cur && !x.defer) return;
    static const bool full = getenv("OSR_VK_FULL_BARRIER") != nullptr;   // diagnostics: everything waits for everything
    if (full) {
        x.rec([](VkCommandBuffer c) { full_barrier(c); });
        x.dirty = x.xfer = false;
        return;
    }
    // dispatch to dispatch: compute stage and shader accesses only (the frame's commands are dispatches; a fill in the
    // middle of a frame, a buffer made then, widens the next one to transfers)
    x.rec([xf = x.xfer](VkCommandBuffer c) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | (xf ? VK_ACCESS_TRANSFER_WRITE_BIT : 0);
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | (xf ? VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT : 0);
        const VkPipelineStageFlags st = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | (xf ? VK_PIPELINE_STAGE_TRANSFER_BIT : 0);
        vkCmdPipelineBarrier(c, st, st, 0, 1, &mb, 0, nullptr, 0, nullptr);
    });
    x.dirty = x.xfer = false;
}

void VkExec::changed() { p_->dirty |= p_->bound != VK_NULL_HANDLE; }

void VkExec::independent() {
    static const bool full = getenv("OSR_VK_FULL_BARRIER") != nullptr;
    if (!full) p_->dirty = false;
}

bool VkExec::stamp(uint32_t query) {
    Impl& x = *p_;
    if (!x.cur && !x.defer) return false;
    x.mark_qp(query);
    x.rec([qp = x.qp, query](VkCommandBuffer c) { vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, query); });
    return true;
}

// vkd3d-proton: a stamp at this point of the game's list, for the frame's first (before the copies in, which are D3D12
// commands ahead of the hand-over; it resets the slot's queries) and last (after the copy out)
void VkExec::stamp_list(ID3D12GraphicsCommandList* cl, uint32_t query, bool first) {
    Impl& x = *p_;
    VkCommandBuffer c = VK_NULL_HANDLE;
    hcheck(x.vi->BeginVkCommandBufferInterop(cl, &c), "vkd3d-proton BeginVkCommandBufferInterop");
    if (first) x.reset_qp(c, query / kQueries, kNormalQueries);
    x.mark_qp(query);
    vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, x.qp, query);
    x.vi->EndVkCommandBufferInterop(cl);
}

bool VkExec::last_profile(std::vector<std::string>& names, std::vector<uint64_t>& ts) {
    names = p_->last_names, ts = p_->last_ts;
    return !ts.empty() && ts.size() == 2 * names.size() + 2;
}

bool VkExec::read_stamps(uint32_t first, std::vector<uint64_t>& ts) {
    const size_t n = ts.size();
    if (!n || n > kQueries) return false;
    if (vkGetQueryPoolResults(p_->dev, p_->qp, first, uint32_t(n), n * 8, ts.data(), 8, VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) return false;
    return ts.front() && ts.back() >= ts.front();
}

bool VkExec::can_cut(ID3D12GraphicsCommandList* cl, std::string& why) {
    if (p_->vi) return true;   // vkd3d-proton: no cut, the commands go into the list itself
    if (!split::prepare(cl, &why)) {
        if (split::disabled()) throw std::runtime_error("the command-list cut is off: " + why);
        return false;
    }
    p_->snap = split::snapshot(cl);
    if (!p_->snap) return why = "the command list's state is not known", false;
    return true;
}

std::vector<LostFrame> VkExec::take_lost() {
    std::lock_guard<std::mutex> l(p_->link->m);
    return std::exchange(p_->link->lost, {});
}

void VkExec::handover(ID3D12GraphicsCommandList* cl, LostFrame frame) {
    Impl& x = *p_;
    if (x.vi) {   // vkd3d-proton: the frame's commands into the list's own command buffer, between full barriers
        if (!x.defer) throw std::runtime_error("VkExec: hand-over outside a frame");
        x.defer = false;
        auto ops = std::move(x.ops);
        x.ops.clear();
        VkCommandBuffer c = VK_NULL_HANDLE;
        hcheck(x.vi->BeginVkCommandBufferInterop(cl, &c), "vkd3d-proton BeginVkCommandBufferInterop");
        if (!c) throw std::runtime_error("vkd3d-proton BeginVkCommandBufferInterop gave no command buffer");
        full_barrier(c);
        for (auto& o : ops) o(c);
        full_barrier(c);
        x.vi->EndVkCommandBufferInterop(cl);
        return;
    }
    if (!x.cur || x.cur == x.own) throw std::runtime_error("VkExec: hand-over outside a frame");
    const uint32_t s = x.slot;
    if (x.pq && x.pn[s] < kProfQueries) vkCmdWriteTimestamp(x.cur, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, x.pq, s * kProfQueries + x.pn[s]++);
    x.cur = VK_NULL_HANDLE;
    auto set = [&](uint8_t v) {
        std::lock_guard<std::mutex> l(x.link->m);
        x.st[s] = v;
    };
    if (const VkResult r = vkEndCommandBuffer(x.cmd[s]); r != VK_SUCCESS) {
        set(Impl::Free);
        vcheck(r, "vkEndCommandBuffer");
    }
    set(Impl::Recorded);
    std::shared_ptr<Impl::Link> l = x.link;
    split::Job job{[l, s](ID3D12CommandQueue* q) {
                       std::lock_guard<std::mutex> g(l->m);
                       if (l->x) l->x->run(q, s);
                   },
                   [l, s, frame] {   // the list was reset or released unexecuted
                       std::lock_guard<std::mutex> g(l->m);
                       l->lost.push_back(frame);
                       if (l->x && l->x->st[s] == Impl::Recorded) l->x->st[s] = Impl::Free;
                   }};
    std::string why;
    const bool ok = split::cut(cl, std::move(job), x.snap, &why);
    x.snap.reset();
    if (!ok) {
        set(Impl::Free);
        throw std::runtime_error("the command list could not be cut: " + why);
    }
}

bool VkExec::init_host(const OsrVkDevice& vd, const std::wstring& cache, std::string& err) {
    Impl& x = *p_;
    try {
#ifdef OPENSR_VK_LAZY
        osr_vk_load();
#endif
        vk_host::DeviceInfo di;
        x.hosted = true;   // before anything can throw: ~Impl destroys a device that is not the game's
        x.dev = static_cast<VkDevice>(vd.device);
        if (!vk_host::find(x.dev, di)) throw std::runtime_error("the game's Vulkan device was not made with PrepareVkDevice");
        x.inst = static_cast<VkInstance>(vd.instance), x.phys = static_cast<VkPhysicalDevice>(vd.physical_device);
        VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &drv};
        vkGetPhysicalDeviceProperties2(x.phys, &p2);
        name = p2.properties.deviceName;
        driver_info = drv.driverInfo;
        if (p2.properties.limits.timestampPeriod <= 0) throw std::runtime_error("the Vulkan device has no timestamps");
        frequency = uint64_t(1e9 / double(p2.properties.limits.timestampPeriod) + 0.5);
        x.radv = mesa = drv.driverID == VK_DRIVER_ID_MESA_RADV;
        coopmat = di.coopmat, fp8 = di.fp8, x.hviews = di.views;
        vkGetDeviceQueue(x.dev, di.family, di.index, &x.q);
        if (!x.q) throw std::runtime_error("the runtime's queue is not on the game's device");
        x.qf = di.family;
        vkGetPhysicalDeviceMemoryProperties(x.phys, &x.mp);
        // the game's device has other features than our own: pipelines of their own file
        init_common(cache.empty() ? cache : cache + L"\\host");
        if (!di.binaries) note = "compiled under the game's driver profile: no pipeline binaries";
        else if (x.stats_file.empty()) try {
            x.twin = std::make_unique<VkTwin>(x.phys, x.dev, cache.empty() ? cache : cache + L"\\host-bin");
            note = "compiled apart from the game's driver profile";
        } catch (const std::exception& e) {
            note = std::string("compiled under the game's driver profile: ") + e.what();
        }
        x.link = std::make_shared<Impl::Link>();
        x.link->x = p_.get();
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

void VkExec::begin_host(void* cmd, uint32_t slot) {
    Impl& x = *p_;
    auto c = static_cast<VkCommandBuffer>(cmd);
    x.tick();
    x.save_pipelines();
    x.cur = c, x.slot = slot % kSlots, x.dirty = x.xfer = false, x.bound = VK_NULL_HANDLE, x.pushed = 256;
    x.view_start();
    x.settle(c);
    x.reset_qp(c, x.slot, kNormalQueries);
    full_barrier(c);   // the game's writes into the inputs, and its reads of the output, before ours
}

void VkExec::end_host() {
    Impl& x = *p_;
    if (x.cur) full_barrier(x.cur);   // ours before whatever the game records next
    x.cur = VK_NULL_HANDLE;
}

void VkExec::copy_images(const std::vector<TexCopy>& cs, bool to_image) {
    Impl& x = *p_;
    if (!x.cur || x.cur == x.own) throw std::runtime_error("VkExec: image copy outside a frame");
    const VkImageLayout copy = to_image ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    auto img = [](const TexCopy& c) -> const OsrVkImage& { return *static_cast<const OsrVkImage*>(c.tex->resource); };
    std::vector<VkImageMemoryBarrier> ibs;
    for (const TexCopy& c : cs) {
        const OsrVkImage& im = img(c);
        const VkFormat f = VkFormat(im.format);
        const VkImageLayout was = VkImageLayout(c.tex->state);
        if (was == VK_IMAGE_LAYOUT_GENERAL || was == copy) continue;
        VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        ib.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        ib.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        ib.oldLayout = was, ib.newLayout = copy;
        ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.image = reinterpret_cast<VkImage>(im.image);
        ib.subresourceRange = {aspects(f), im.mip, 1, im.layer, 1};
        if (std::none_of(ibs.begin(), ibs.end(), [&](auto& o) { return o.image == ib.image && o.subresourceRange.baseMipLevel == im.mip && o.subresourceRange.baseArrayLayer == im.layer; }))
            ibs.push_back(ib);
    }
    // our kernels' writes are done and visible to the copies; the game's are since begin_host's barrier
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    const bool wrote = x.dirty || x.xfer;
    if (wrote || !ibs.empty())
        vkCmdPipelineBarrier(x.cur, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, wrote, &mb, 0, nullptr, uint32_t(ibs.size()), ibs.data());
    for (const TexCopy& c : cs) {
        const OsrVkImage& im = img(c);
        const auto* b = static_cast<const VkBuf*>(c.buf->res);
        VkBufferImageCopy r{};
        r.bufferOffset = b->off;
        r.bufferRowLength = c.texel ? c.pitch / c.texel : 0, r.bufferImageHeight = c.h;
        r.imageSubresource = {VkImageAspectFlags(has_depth(VkFormat(im.format)) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), im.mip, im.layer, 1};
        r.imageOffset = {int32_t(c.tex->x), int32_t(c.tex->y), 0};
        r.imageExtent = {c.w, c.h, 1};
        const VkImageLayout at = VkImageLayout(c.tex->state) == VK_IMAGE_LAYOUT_GENERAL ? VK_IMAGE_LAYOUT_GENERAL : copy;
        if (b->img) {
            VkImageCopy ic{};
            ic.srcSubresource = r.imageSubresource, ic.srcOffset = r.imageOffset, ic.extent = r.imageExtent;
            ic.dstSubresource = {r.imageSubresource.aspectMask, 0, 0, 1};
            if (to_image) std::swap(ic.srcSubresource, ic.dstSubresource), std::swap(ic.srcOffset, ic.dstOffset);
            const auto g = reinterpret_cast<VkImage>(im.image);
            if (to_image) vkCmdCopyImage(x.cur, b->img, VK_IMAGE_LAYOUT_GENERAL, g, at, 1, &ic);
            else vkCmdCopyImage(x.cur, g, at, b->img, VK_IMAGE_LAYOUT_GENERAL, 1, &ic);
            continue;
        }
        if (to_image) vkCmdCopyBufferToImage(x.cur, b->buf, reinterpret_cast<VkImage>(im.image), at, 1, &r);
        else vkCmdCopyImageToBuffer(x.cur, reinterpret_cast<VkImage>(im.image), at, b->buf, 1, &r);
    }
    x.dirty = x.xfer = false;
    if (to_image && ibs.empty()) return;   // the frame's last writes: end_host's barrier
    // the copies' writes visible to our kernels, the images back in their layouts
    for (auto& ib : ibs) {
        std::swap(ib.oldLayout, ib.newLayout);
        ib.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        ib.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    }
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(x.cur, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, uint32_t(ibs.size()), ibs.data());
}

}  // namespace osr
