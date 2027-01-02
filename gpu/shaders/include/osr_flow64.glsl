// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// 2D 3x3 Window-Level Wavefront Flow Sync (Wave64) with incrementing epoch (zero per-frame clear),
// 9-lane parallel polling (lanes 0..8), and 1<<18 spin cap for TDR safety.
#ifndef OSR_FLOW64_GLSL
#define OSR_FLOW64_GLSL

layout(buffer_reference, std430, buffer_reference_align = 4) coherent buffer W64FlowBuf { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer W64FlowDesc {
    uint64_t wait_buf;   // 0: upstream completion grid (0 = no wait)
    uint64_t sig_buf;    // 8: own completion grid (0 = no signal)
    int unx, uny;        // 16, 20: upstream grid dimensions
    int ux_off, uy_off;  // 24, 28: (-sx + (usx >> 1)) for down, or (-sx/2 + usx) for up
    int nx_mode;         // 32: (nx << 2) | mode  (mode 1 = downsample 2*wx, 2 = upsample wx/2)
    uint epoch;          // 36: incrementing frame epoch (>= 1)
};

void w64_flow_wait(uint64_t desc_addr, int wx, int wy) {
    if (desc_addr == 0ul) return;
    W64FlowDesc D = W64FlowDesc(desc_addr);
    const uint64_t wbuf = D.wait_buf;
    if (wbuf == 0ul) return;
    const int unx = D.unx, uny = D.uny;
    const int mode = D.nx_mode & 3;
    const int ux0 = (mode == 1) ? ((8 * wx + D.ux_off) >> 2) : ((4 * wx + D.ux_off) >> 3);
    const int uy0 = (mode == 1) ? ((8 * wy + D.uy_off) >> 2) : ((4 * wy + D.uy_off) >> 3);
    const uint epoch = D.epoch;
    const uint l = gl_SubgroupInvocationID;
    const bool act = l < 9u;
    const int ux = clamp(ux0 + int(l % 3u), 0, unx - 1);
    const int uy = clamp(uy0 + int(l / 3u), 0, uny - 1);
    const uint idx = uint(uy * unx + ux);
    W64FlowBuf fb = W64FlowBuf(wbuf);
    for (uint spin = 0u; spin < (1u << 18); ++spin) {
        uint val = epoch;
        if (act) val = atomicLoad(fb.v[idx], gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsAcquire);
        if (subgroupAll(val >= epoch)) break;
    }
    memoryBarrierBuffer();
}

void w64_flow_signal(uint64_t desc_addr, int wx, int wy) {
    if (desc_addr == 0ul) return;
    W64FlowDesc D = W64FlowDesc(desc_addr);
    const uint64_t sbuf = D.sig_buf;
    if (sbuf == 0ul) return;
    const int nx = D.nx_mode >> 2;
    const uint epoch = D.epoch;
    memoryBarrierBuffer();
    if (gl_SubgroupInvocationID == 0u) {
        atomicStore(W64FlowBuf(sbuf).v[uint(wy * nx + wx)], epoch,
                    gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsRelease);
    }
}

#endif // OSR_FLOW64_GLSL
