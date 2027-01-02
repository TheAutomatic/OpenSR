#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Capture all OpenSR RDNA4 SPIR-V shaders with pinned Mesa 26.3.3 RADV/ACO and pack OSRACO01 records.

Ported from OtterRR asi/build/build_aco_records.py and adapted for OpenSR's D3D12 ABI:
  - Dual-sentinel address32 verification (0x13579bdf vs 0x2468ace1)
  - Strict ONR_M0 invariant check (writes=0, constdata=0, pc_relative=0)
  - Strict scratch_bytes=0, workgroup % wave_size == 0, push_bytes <= 244, PAL ABI user-SGPR validation
  - Builds both gfx1201 (0x4e, RX 9070/XT) and gfx1200 (0x48, RX 9060/XT)
  - Emits manifest.json + manifest.msgpack + <spv_hash>.osra with atomic staging/swap
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess

LAYOUT_VERSION = "opensr-d3d12-v1"
TARGETS = {"gfx1201": 0x4E, "gfx1200": 0x48}
PINNED_MESA_COMMIT = "fdf425f62482414d8de33b623f2519819b5cb6a0"
PATCH_VERSION = 7
MAX_PUSH_BYTES = 244

# Data-driven per-kernel ACO capture policy table.
# Keys are shader stems (without .spv). Each entry overrides defaults from default_policy(stem):
#   wave:             32 or 64
#   mode:             "default" | "cu" (ONR_ACO_CU_MODE=1) | "wgp" (ONR_ACO_WGP_MODE=1)
#   b128:             bool (ONR_ACO_LDS_B128=1/0)
#   sticky_fp16_ovfl: bool (ONR_ACO_STICKY_FP16_OVFL=1/0, default True)
#   precision:        "" (Mesa default) | "native" | "local" | "global"
#   sample_wait_zero: bool (ONR_ACO_SAMPLE_WAIT_ZERO=1/0, default False)
#   vector_loads:     bool (ONR_ACO_VECTOR_LOADS=1/0, default False)
#   shared_cmat:      "off" | "load" | "loadstore" (default "off")
#   cmat_address:     bool (ONR_ACO_CMAT_ADDRESS=1/0, default False)
KERNEL_OVERRIDES: dict[str, dict] = {
    # --- Preset M (Wave 6 verified 12/12 bit-exact beating LLPC across 1080p/1440p/4K) ---
    # Wave 4: VMEM=256/64 on the 6 M/L shared rrl_blk64/96/128* kernels (rrl_blk64_0mf8txfe8 168v->144v).
    "rrl_blk64_0mf8txfe8": {"wave": 32, "mode": "default", "b128": False, "vmem_window": 256, "vmem_max_moves": 64},
    "rrl_blk96_0mf8txf":   {"wave": 32, "mode": "default", "b128": False, "vmem_window": 256, "vmem_max_moves": 64},
    "rrl_blk128_0mf8txf":  {"wave": 32, "mode": "default", "b128": True,  "vmem_window": 256, "vmem_max_moves": 64},
    "rrl_blk128_0f8txf":   {"wave": 32, "mode": "default", "b128": False, "vmem_window": 256, "vmem_max_moves": 64},
    "rrl_fc3_128_96f8x":   {"wave": 32, "mode": "default", "b128": False},
    "rrl_blk96_2f8txf":    {"wave": 32, "mode": "cu",      "b128": False, "vmem_window": 256, "vmem_max_moves": 64},
    "rrl_fc3_96_64f8x":    {"wave": 32, "mode": "default", "b128": False},
    "rrl_blk64_2f8txfhp":  {"wave": 32, "mode": "default", "b128": False, "vmem_window": 256, "vmem_max_moves": 64},
    "rrl_feat_f8_b0x_tv":  {"wave": 64, "mode": "cu",      "b128": False},
    "rrl_post3_b0xp_tv":   {"wave": 64, "mode": "cu",      "b128": False},
    "rrl_post3_b0xp_ot_tv": {"wave": 64, "mode": "cu",     "b128": False},
    "rrl_downx_io_v":      {"wave": 64, "mode": "cu",      "b128": False},
    "rrl_downx_ot_io_tv":  {"wave": 64, "mode": "cu",      "b128": False},
    "rrl_expo_v":          {"wave": 32, "mode": "cu",      "b128": False},
    # --- Preset L (verified 15/15 bit-exact beating LLPC across 1080p/1440p/4K) ---
    "rrl_blk32_1_f8txfe8":  {"wave": 32, "mode": "cu",      "b128": False},
    "rrl_blk32_1_f8txf":    {"wave": 32, "mode": "cu",      "b128": False},
    "rrl_blk32_1_f8txfc":   {"wave": 32, "mode": "cu",      "b128": False},
    "rrl_blk32_1_f8txfce8": {"wave": 32, "mode": "cu",      "b128": False},
    "rrl_blk32_2h_f8txfp":  {"wave": 32, "mode": "wgp",     "b128": True},
    "rrl_blk32_2h_f8txf":   {"wave": 32, "mode": "wgp",     "b128": True},
    "rrl_blk32_2h_f8txfc":  {"wave": 32, "mode": "wgp",     "b128": True},
    "rrl_blk64_0m32f8txf":  {"wave": 32, "mode": "wgp",     "b128": False},
    "rrl_blk64_0m32f8txfc": {"wave": 32, "mode": "wgp",     "b128": False},
    "rrl_blk64_2f8txf":     {"wave": 32, "mode": "cu",      "b128": False},
    "rrl_blk64_2f8txfc":    {"wave": 32, "mode": "cu",      "b128": False},
    "rrl_fc3_64_32f8x":     {"wave": 32, "mode": "default", "b128": False},
    "rrl_post4_b0xp_tv":    {"wave": 64, "mode": "cu",      "b128": False},
    "rrl_post4_b0xp_ot_tv": {"wave": 64, "mode": "cu",      "b128": False},
    # --- Preset K (verified 71/71 bit-exact beating LLPC across 1080p/1440p/4K) ---
    # 18 PaddedWindow blocks: wave32, CU mode, b128=1
    "blk_enc0":             {"wave": 32, "mode": "cu",      "b128": True},
    "blk_dec0":             {"wave": 32, "mode": "cu",      "b128": True},
    "blk_dec0_pdl16":       {"wave": 32, "mode": "cu",      "b128": True},
    "blk_enc1_f8":          {"wave": 32, "mode": "cu",      "b128": True},
    "blk_enc2_f8":          {"wave": 32, "mode": "cu",      "b128": True},
    "blk_enc3_f8":          {"wave": 32, "mode": "cu",      "b128": True},
    "blk_enc4_f8":          {"wave": 32, "mode": "cu",      "b128": True},
    "blk_dec4_f8":          {"wave": 32, "mode": "cu",      "b128": True},
    "blk_dec3_f8":          {"wave": 32, "mode": "cu",      "b128": True},
    "blk_dec2_f8":          {"wave": 32, "mode": "cu",      "b128": True},
    "blk_dec1_f8":          {"wave": 32, "mode": "cu",      "b128": True},
    # exp/k-wave64-opt1: C=32/64/96 single-Wave64 + C=128 4xWave64 PaddedWindow blocks
    "blk_enc0_w64":         {"wave": 64, "mode": "cu",      "b128": False},
    "blk_dec0_w64":         {"wave": 64, "mode": "cu",      "b128": False},
    "blk_dec0_pdl16_w64":   {"wave": 64, "mode": "cu",      "b128": False},
    "blk_enc1_f8_w64":      {"wave": 64, "mode": "cu",      "b128": False},
    "blk_enc2_f8_w64":      {"wave": 64, "mode": "cu",      "b128": False},
    "blk_enc3_f8_w64":      {"wave": 64, "mode": "cu",      "b128": False},
    "blk_enc4_f8_w64":      {"wave": 64, "mode": "cu",      "b128": False},
    "blk_dec4_f8_w64":      {"wave": 64, "mode": "cu",      "b128": False},
    "blk_dec3_f8_w64":      {"wave": 64, "mode": "cu",      "b128": False},
    "blk_dec2_f8_w64":      {"wave": 64, "mode": "cu",      "b128": False},
    "blk_dec1_f8_w64":      {"wave": 64, "mode": "cu",      "b128": False},
    "blk_enc1_w64":         {"wave": 64, "mode": "cu",      "b128": False},
    "blk_enc2_w64":         {"wave": 64, "mode": "cu",      "b128": False},
    "blk_dec2_w64":         {"wave": 64, "mode": "cu",      "b128": False},
    "blk_dec1_w64":         {"wave": 64, "mode": "cu",      "b128": False},
    "blk_enc1":             {"wave": 32, "mode": "cu",      "b128": True, "min_waves": 16},
    "blk_enc2":             {"wave": 32, "mode": "cu",      "b128": True},
    "blk_enc3":             {"wave": 32, "mode": "cu",      "b128": True},
    "blk_enc4":             {"wave": 32, "mode": "cu",      "b128": True},
    "blk_dec4":             {"wave": 32, "mode": "cu",      "b128": True},
    "blk_dec3":             {"wave": 32, "mode": "cu",      "b128": True},
    "blk_dec2":             {"wave": 32, "mode": "cu",      "b128": True},
    "blk_dec1":             {"wave": 32, "mode": "cu",      "b128": True},
    # 11 head/token-split blocks: wave32, WGP mode, b128=1
    "blk_enc4_a":           {"wave": 32, "mode": "wgp",     "b128": True},
    "blk_enc4_b":           {"wave": 32, "mode": "wgp",     "b128": True},
    "blk_dec5_a":           {"wave": 32, "mode": "wgp",     "b128": True},
    "blk_dec5_b":           {"wave": 32, "mode": "wgp",     "b128": True},
    "blk_dec4_a":           {"wave": 32, "mode": "wgp",     "b128": True},
    "blk_dec4_b":           {"wave": 32, "mode": "wgp",     "b128": True},
    "blk_enc3_t":           {"wave": 32, "mode": "wgp",     "b128": True},
    "blk_enc4_t":           {"wave": 32, "mode": "wgp",     "b128": True},
    "blk_dec4_t":           {"wave": 32, "mode": "wgp",     "b128": True},
    "blk_dec3_t":           {"wave": 32, "mode": "wgp",     "b128": True},
    "blk_dec5":             {"wave": 32, "mode": "wgp",     "b128": True},
    # 3 wave32 exposure / hl_input_v kernels: wave32, CU mode, b128=0
    "hl_input_v":           {"wave": 32, "mode": "cu",      "b128": False},
    "k_expo":               {"wave": 32, "mode": "cu",      "b128": False},
    "k_expo_v":             {"wave": 32, "mode": "cu",      "b128": False},
}


def kernel_layout(stem: str) -> str:
    """Match runtime/src/gpu.hpp tex_kernel() / views_kernel() classification."""
    if stem.endswith("_tv") or stem.endswith("_tbv"):
        return "tex"
    if stem.endswith("_v"):
        return "views"
    return "bda"


def default_policy(stem: str) -> dict:
    """Default capture policy for any OpenSR RDNA4 kernel not explicitly overridden."""
    # Wave64 for front/back pixel kernels (matches model_rrl.cpp k64() and model_k.cpp k64()).
    # Note: hl_input_v defaults to wave32 in model_k.cpp unless OSR_K_IN64 is set.
    if stem.startswith(("rrl_feat", "rrl_post", "rrl_down")):
        wave = 64
    elif stem.startswith(("hl_input", "hl_output")) and stem != "hl_input_v":
        wave = 64
    else:
        wave = 32
    pol = {
        "wave": wave,
        "mode": "cu" if stem.startswith(("rrl_post4", "hl_input", "hl_output")) else "default",
        "b128": False,
        "sticky_fp16_ovfl": True,
        "precision": "",
        "sample_wait_zero": False,
        "vector_loads": False,
        "shared_cmat": "off",
        "cmat_address": False,
        # Wave 3/4 strictly lossless (0-ULP) GFX12 scheduler & temporal-hint defaults:
        "ilp_window": 64,
        "vopd_window": 64,
        "lds_window": 512,
        "lds_max_moves": 256,
        # Wave 4: VMEM=128/32 on dOut kernels (rrl_post*, rrl_down*, hl_output*).
        "vmem_window": 128 if stem.startswith(("rrl_post", "rrl_down", "hl_output")) else 0,
        "vmem_max_moves": 32 if stem.startswith(("rrl_post", "rrl_down", "hl_output")) else 0,
        "min_waves": 0,
        "store_nt": (
            "img_dmaskf" if stem.startswith("rrl_post") else
            "all" if stem.startswith(("rrl_down", "hl_output")) else
            ""
        ),
        "load_th": "rt_nt" if stem.startswith(("hl_input", "hl_output")) else "",
    }
    if stem in KERNEL_OVERRIDES:
        pol.update(KERNEL_OVERRIDES[stem])
    if pol["wave"] not in (32, 64):
        raise ValueError(f"{stem}: invalid wave size {pol['wave']}")
    if pol["mode"] not in ("default", "cu", "wgp"):
        raise ValueError(f"{stem}: invalid mode {pol['mode']}")
    if pol["precision"] not in ("", "native", "local", "global"):
        raise ValueError(f"{stem}: invalid precision {pol['precision']}")
    if pol["shared_cmat"] not in ("off", "load", "loadstore"):
        raise ValueError(f"{stem}: invalid shared_cmat {pol['shared_cmat']}")
    return pol


def fnv(data: bytes) -> int:
    h = 1469598103934665603
    for b in data:
        h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def dimensions(data: bytes) -> tuple[int, int, int]:
    if len(data) < 20 or len(data) % 4 != 0:
        raise ValueError("invalid SPIR-V size")
    w = struct.unpack("<" + "I" * (len(data) // 4), data)
    if w[0] != 0x07230203:
        raise ValueError("invalid SPIR-V magic")
    constants: dict[int, int] = {}
    dims = None
    ids = None
    p = 5
    while p < len(w):
        n, op = w[p] >> 16, w[p] & 65535
        if n == 0 or p + n > len(w):
            raise ValueError("invalid SPIR-V instruction")
        a = w[p + 1 : p + n]
        if op == 16 and len(a) >= 5 and a[1] == 17:
            dims = a[2:5]
        elif op == 331 and len(a) >= 5 and a[1] == 38:
            ids = a[2:5]
        elif op == 43 and len(a) >= 3:
            constants[a[1]] = a[2]
        p += n
    if ids:
        dims = tuple(constants[x] for x in ids)
    if not dims or len(dims) != 3 or not all(dims):
        raise ValueError("no literal workgroup dimensions")
    return (int(dims[0]), int(dims[1]), int(dims[2]))


def adapt_code(code: bytes, other: bytes, exec_size: int, info: dict, other_info: dict, logs: tuple[str, str]):
    """Validate dual-sentinel capture output and source-level ACO ONR_M0 report."""
    if exec_size <= 0 or exec_size > len(code) or exec_size % 4 or len(code) % 4:
        raise ValueError("invalid code sizes")
    if any(x[0] != 0xBF9F0000 for x in struct.iter_unpack("<I", code[exec_size:])):
        raise ValueError("constant data after executable code is unsupported")
    if code != other or info != other_info:
        raise ValueError("address32 sentinel captures differ in code or resource/argument metadata")
    reports = []
    for log in logs:
        lines = re.findall(r"^ONR_M0 (.+)$", log, re.MULTILINE)
        if len(lines) != 1:
            raise ValueError("expected exactly one source-level ACO address report")
        report = {k: int(v) for k, v in (x.split("=") for x in lines[0].split())}
        if set(report) != {"subst", "writes", "constdata", "pc_relative"}:
            raise ValueError("invalid ACO address report")
        if report["writes"] or report["constdata"] or report["pc_relative"]:
            raise ValueError(f"unsupported body state: {report}")
        reports.append(report)
    if reports[0] != reports[1]:
        raise ValueError("address32 substitution reports differ")
    return code, reports[0]


def validate_pal_abi(info: dict, code: bytes, dims: tuple[int, int, int], expected_ws: int, layout: str) -> None:
    """Mirror runtime/src/aco_pal.hpp Record::parse() and Arguments() invariants at build time."""
    if info["scratch_bytes"] != 0:
        raise ValueError(f"scratch_bytes={info['scratch_bytes']} (must be 0)")
    if info["wave_size"] != expected_ws:
        raise ValueError(f"wave_size={info['wave_size']} != expected {expected_ws}")
    if info["push_bytes"] > MAX_PUSH_BYTES or info["push_bytes"] % 4 != 0:
        raise ValueError(f"push_bytes={info['push_bytes']} outside [0, {MAX_PUSH_BYTES}]")
    wg_prod = dims[0] * dims[1] * dims[2]
    if info["workgroup_size"] != wg_prod:
        raise ValueError(f"workgroup_size={info['workgroup_size']} != {dims}")
    if wg_prod <= 0 or wg_prod > 1024 or (wg_prod % expected_ws) != 0:
        raise ValueError(f"workgroup_size={wg_prod} invalid for wave_size={expected_ws}")
    rsrc2 = info["rsrc2"]
    rsrc3 = info["rsrc3"]
    if (rsrc2 & ~0x00FF9FBE) != 0 or (rsrc3 & ~0xFF0) != 0:
        raise ValueError(f"unsupported rsrc2/rsrc3 bits: rsrc2=0x{rsrc2:08x} rsrc3=0x{rsrc3:08x}")
    user = info["user_sgprs"]
    if user != ((rsrc2 >> 1) & 31):
        raise ValueError(f"user_sgprs={user} != rsrc2 field {((rsrc2 >> 1) & 31)}")
    if info["shared_bytes"] > (((rsrc2 >> 15) & 511) * 512):
        raise ValueError("LDS allocation mismatch")
    if info["set0"] >= 0 and layout == "bda":
        raise ValueError("record reads set0 but kernel layout is bda")

    used = [False] * user

    def take(reg: int) -> None:
        if reg < 0 or reg >= user or used[reg]:
            raise ValueError(f"overlapping/out-of-range user SGPR {reg} (user={user})")
        used[reg] = True

    if info["set0"] >= 0:
        take(info["set0"])
    if info["push"] >= 0:
        take(info["push"])
    for reg, dw in info["inline"]:
        take(reg)
        if dw < 0 or dw >= 61 or dw * 4 >= info["push_bytes"]:
            raise ValueError(f"inline push dword {dw} outside push_bytes={info['push_bytes']}")
    if info["grid"] >= 0:
        for j in range(3):
            take(info["grid"] + j)
    if not all(used):
        raise ValueError(f"unhandled user SGPRs: used={used}")

    # Mirror aco::Arguments prologue register move constraints.
    pal_user = 1
    moves: list[tuple[int, int]] = []
    if info["set0"] >= 0:
        moves.append((info["set0"], pal_user))
        pal_user += 1
    extra = (2 if info["grid"] >= 0 else 0) + (1 if info["push"] >= 0 else 0)
    spill_needed = (info["push"] >= 0) or (pal_user + len(info["inline"]) + extra > 16)
    limit = 16 - (2 if info["grid"] >= 0 else 0) - (1 if spill_needed else 0)
    for dst, _ in info["inline"]:
        if pal_user < limit:
            moves.append((dst, pal_user))
            pal_user += 1
    if spill_needed:
        pal_user += 1
    if info["grid"] >= 0:
        pal_user += 2
    if pal_user > 16:
        raise ValueError(f"PAL argument limit exceeded ({pal_user} > 16)")
    for dst, src in moves:
        if dst > src:
            raise ValueError(f"unsupported parallel argument copy dst={dst} > src={src}")


def pack(info: dict, code: bytes, spv_hash: int, mach: int) -> bytes:
    """Pack a 96-byte OSRACO01 header + inline pairs + machine code (matches runtime/src/aco_pal.hpp)."""
    pairs = info["inline"]
    if len(pairs) > 32:
        raise ValueError(f"too many inline push SGPRs: {len(pairs)}")
    ws = int(info.get("wave_size", 32))
    if ws not in (32, 64):
        raise ValueError(f"unsupported wave size: {ws}")
    if info["scratch_bytes"] != 0:
        raise ValueError(f"non-zero scratch_bytes unsupported: {info['scratch_bytes']}")
    fields = [
        info[k]
        for k in ("rsrc1", "rsrc2", "rsrc3", "exec_bytes", "workgroup_size", "shared_bytes", "push_bytes", "user_sgprs")
    ]
    header = struct.pack(
        "<8sQQ8I3i7I",
        b"OSRACO01",
        spv_hash,
        fnv(code),
        *fields,
        info["set0"],
        info["push"],
        info["grid"],
        len(pairs),
        len(code),
        mach,
        0,  # reserved bytes 80..83 (scratch must be 0)
        ws,
        0,  # reserved bytes 88..91
        0,  # reserved bytes 92..95
    )
    assert len(header) == 96
    return header + b"".join(struct.pack("<ii", r, dw) for r, dw in pairs) + code


def msgpack(value) -> bytes:
    if isinstance(value, bool):
        return b"\xc3" if value else b"\xc2"
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"negative int unsupported: {value}")
        return b"\xcf" + struct.pack(">Q", value)
    if isinstance(value, str):
        data = value.encode("utf-8")
        return b"\xdb" + struct.pack(">I", len(data)) + data
    if isinstance(value, list):
        return b"\xdd" + struct.pack(">I", len(value)) + b"".join(map(msgpack, value))
    if isinstance(value, dict):
        return b"\xdf" + struct.pack(">I", len(value)) + b"".join(msgpack(k) + msgpack(v) for k, v in value.items())
    raise TypeError(type(value))


def _unpack_msgpack(data: bytes):
    mv = memoryview(data)

    def read(pos: int, n: int):
        if pos + n > len(mv):
            raise ValueError("truncated msgpack")
        return bytes(mv[pos : pos + n]), pos + n

    def decode(pos: int):
        if pos >= len(mv):
            raise ValueError("unexpected EOF in msgpack")
        b = mv[pos]
        pos += 1
        if b <= 0x7F:
            return b, pos
        if b >= 0xE0:
            return b - 256, pos
        if 0x80 <= b <= 0x8F:
            n = b & 0x0F
            out = {}
            for _ in range(n):
                k, pos = decode(pos)
                v, pos = decode(pos)
                out[k] = v
            return out, pos
        if 0x90 <= b <= 0x9F:
            n = b & 0x0F
            out = []
            for _ in range(n):
                v, pos = decode(pos)
                out.append(v)
            return out, pos
        if 0xA0 <= b <= 0xBF:
            raw, pos = read(pos, b & 0x1F)
            return raw.decode("utf-8"), pos
        if b == 0xC0:
            return None, pos
        if b == 0xC2:
            return False, pos
        if b == 0xC3:
            return True, pos
        if b in (0xCC, 0xCD, 0xCE, 0xCF, 0xD0, 0xD1, 0xD2, 0xD3):
            fmts = {0xCC: ">B", 0xCD: ">H", 0xCE: ">I", 0xCF: ">Q", 0xD0: ">b", 0xD1: ">h", 0xD2: ">i", 0xD3: ">q"}
            fmt = fmts[b]
            raw, pos = read(pos, struct.calcsize(fmt))
            return struct.unpack(fmt, raw)[0], pos
        if b in (0xD9, 0xDA, 0xDB):
            fmts = {0xD9: ">B", 0xDA: ">H", 0xDB: ">I"}
            fmt = fmts[b]
            raw_len, pos = read(pos, struct.calcsize(fmt))
            n = struct.unpack(fmt, raw_len)[0]
            raw, pos = read(pos, n)
            return raw.decode("utf-8"), pos
        if b in (0xDC, 0xDD):
            fmts = {0xDC: ">H", 0xDD: ">I"}
            fmt = fmts[b]
            raw_len, pos = read(pos, struct.calcsize(fmt))
            n = struct.unpack(fmt, raw_len)[0]
            out = []
            for _ in range(n):
                v, pos = decode(pos)
                out.append(v)
            return out, pos
        if b in (0xDE, 0xDF):
            fmts = {0xDE: ">H", 0xDF: ">I"}
            fmt = fmts[b]
            raw_len, pos = read(pos, struct.calcsize(fmt))
            n = struct.unpack(fmt, raw_len)[0]
            out = {}
            for _ in range(n):
                k, pos = decode(pos)
                v, pos = decode(pos)
                out[k] = v
            return out, pos
        raise ValueError(f"unsupported msgpack tag: 0x{b:02x}")

    val, end = decode(0)
    if end != len(mv):
        raise ValueError("trailing bytes in msgpack")
    return val


def _expected_index(m: dict, manifest_bytes: bytes) -> dict:
    recs = m["records"]
    index = {k: m[k] for k in ("schema", "target", "layout_version", "layout_push_bytes", "mesa_commit", "patch_version")}
    index["manifest_hash"] = fnv(manifest_bytes)
    idx_recs = {}
    for k, r in recs.items():
        idx_recs[k] = {
            "spv": r["spv"],
            "spv_hash": r["spv_hash"],
            "code_hash": r["code_hash"],
            "workgroup": r["workgroup"],
            "layout": r["layout"],
            "wave_size": int(r["wave_size"]),
            "record": r["record"],
        }
    index["records"] = idx_recs
    return index


def _is_consistent_package(pkg_dir: Path, expected_target: str | None = None) -> bool:
    manifest_path = pkg_dir / "manifest.json"
    msgpack_path = pkg_dir / "manifest.msgpack"
    if not manifest_path.is_file() or not msgpack_path.is_file():
        return False
    try:
        manifest_bytes = manifest_path.read_bytes()
        msgpack_bytes = msgpack_path.read_bytes()
        if not manifest_bytes or not msgpack_bytes:
            return False
        m = json.loads(manifest_bytes.decode("utf-8"))
        recs = m.get("records")
        if not isinstance(recs, dict) or not recs or m.get("failures") != []:
            return False
        target = m.get("target")
        if (
            target not in TARGETS
            or (expected_target is not None and target != expected_target)
            or (pkg_dir.name in TARGETS and target != pkg_dir.name)
        ):
            return False
        if (
            m.get("schema") != 1
            or m.get("layout_version") != LAYOUT_VERSION
            or m.get("layout_push_bytes") != 256
            or m.get("patch_version") != PATCH_VERSION
            or m.get("mesa_commit") != PINNED_MESA_COMMIT
        ):
            return False
        for k, r in recs.items():
            if not isinstance(r, dict):
                return False
            wg = r.get("workgroup")
            r_ws = r.get("wave_size")
            if (
                r.get("spv_hash") != k
                or r.get("record") != f"{k}.osra"
                or not isinstance(r.get("spv"), str)
                or not r["spv"].endswith(".spv")
                or not isinstance(r.get("code_hash"), str)
                or not r["code_hash"]
                or r.get("layout") not in ("bda", "views", "tex")
                or r_ws not in (32, 64)
                or isinstance(r_ws, bool)
                or not isinstance(wg, list)
                or len(wg) != 3
                or not all(isinstance(x, int) and not isinstance(x, bool) and 0 < x <= 1024 for x in wg)
            ):
                return False
        expected_idx = _expected_index(m, manifest_bytes)
        if _unpack_msgpack(msgpack_bytes) != expected_idx or msgpack_bytes != msgpack(expected_idx):
            return False
        disk_osras = {p.name: p for p in pkg_dir.glob("*.osra")}
        expected_osras = {r["record"] for r in recs.values()}
        if set(disk_osras) != expected_osras:
            return False
        expected_mach = TARGETS[target]
        for r in recs.values():
            raw = disk_osras[r["record"]].read_bytes()
            if hashlib.sha256(raw).hexdigest() != r["record_sha256"]:
                return False
            if len(raw) < 96 or raw[:8] != b"OSRACO01":
                return False
            if struct.unpack_from("<I", raw, 76)[0] != expected_mach:
                return False
            if struct.unpack_from("<I", raw, 80)[0] != 0:
                return False
            ws_raw = struct.unpack_from("<I", raw, 84)[0]
            if ws_raw not in (32, 64) or ws_raw != r["wave_size"]:
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError, UnicodeDecodeError):
        return False


def _resolve_jobs(cli_jobs: int | None) -> int:
    if cli_jobs is not None:
        return cli_jobs
    env_val = os.environ.get("OPENSR_BUILD_JOBS", "").strip()
    if env_val:
        try:
            n = int(env_val)
            if n >= 1:
                return n
        except ValueError:
            pass
    return os.cpu_count() or 1


def _policy_env(base_env: dict, pol: dict) -> dict:
    env = dict(base_env)
    for k in (
        "ONR_ACO_PRECISION",
        "ONR_ACO_CU_MODE",
        "ONR_ACO_WGP_MODE",
        "ONR_ACO_LDS_B128",
        "ONR_ACO_STICKY_FP16_OVFL",
        "ONR_ACO_SAMPLE_WAIT_ZERO",
        "ONR_ACO_VECTOR_LOADS",
        "ONR_ACO_SHARED_CMAT",
        "ONR_ACO_CMAT_ADDRESS",
        "ONR_ACO_WAVE_SIZE",
        "ONR_ACO_ILP_WINDOW",
        "ONR_ACO_VOPD_WINDOW",
        "ONR_ACO_LDS_WINDOW",
        "ONR_ACO_LDS_MAX_MOVES",
        "ONR_ACO_VMEM_WINDOW",
        "ONR_ACO_VMEM_MAX_MOVES",
        "ONR_ACO_MIN_WAVES",
        "ONR_ACO_STORE_NT",
        "ONR_ACO_LOAD_TH",
        "ONR_ACO_ILP_VMEM_LAT",
        "ONR_ACO_ILP_LDS_LAT",
        "ONR_ACO_SMEM_WINDOW",
        "ONR_ACO_BARRIER_WINDOW",
        "ONR_ACO_SMEM_MAX_MOVES",
        "ONR_ACO_LDSDIR_MAX_MOVES",
        "ONR_ACO_CLAUSE_GRAB",
        "ONR_ACO_STORE_CLAUSE_GRAB",
        "ONR_ACO_WAVE_MIN_FACTOR",
        "ONR_ACO_PRESERVE_WAVES",
    ):
        env.pop(k, None)
    if pol["precision"]:
        env["ONR_ACO_PRECISION"] = pol["precision"]
    if pol["mode"] == "cu":
        env["ONR_ACO_CU_MODE"] = "1"
    elif pol["mode"] == "wgp":
        env["ONR_ACO_WGP_MODE"] = "1"
    env["ONR_ACO_LDS_B128"] = "1" if pol["b128"] else "0"
    if pol["sticky_fp16_ovfl"]:
        env["ONR_ACO_STICKY_FP16_OVFL"] = "1"
    if pol["sample_wait_zero"]:
        env["ONR_ACO_SAMPLE_WAIT_ZERO"] = "1"
    if pol["vector_loads"]:
        env["ONR_ACO_VECTOR_LOADS"] = "1"
    if pol["shared_cmat"] != "off":
        env["ONR_ACO_SHARED_CMAT"] = pol["shared_cmat"]
    if pol["cmat_address"]:
        env["ONR_ACO_CMAT_ADDRESS"] = "1"
    if pol["ilp_window"]:
        env["ONR_ACO_ILP_WINDOW"] = str(pol["ilp_window"])
    if pol["vopd_window"]:
        env["ONR_ACO_VOPD_WINDOW"] = str(pol["vopd_window"])
    if pol["lds_window"]:
        env["ONR_ACO_LDS_WINDOW"] = str(pol["lds_window"])
    if pol["lds_max_moves"]:
        env["ONR_ACO_LDS_MAX_MOVES"] = str(pol["lds_max_moves"])
    if pol["vmem_window"]:
        env["ONR_ACO_VMEM_WINDOW"] = str(pol["vmem_window"])
    if pol["vmem_max_moves"]:
        env["ONR_ACO_VMEM_MAX_MOVES"] = str(pol["vmem_max_moves"])
    if pol["min_waves"]:
        env["ONR_ACO_MIN_WAVES"] = str(pol["min_waves"])
    if pol["store_nt"]:
        env["ONR_ACO_STORE_NT"] = pol["store_nt"]
    if pol["load_th"]:
        env["ONR_ACO_LOAD_TH"] = pol["load_th"]
    return env


def _run_capture_pair(capture_bin: str, spv_str: str, wave: int, layout: str, env_pair: dict, pair_prefix: Path):
    """Execute one sentinel capture subprocess and read its generated artifacts."""
    for ext in (".code", ".json", ".layouts"):
        pair_prefix.with_suffix(ext).unlink(missing_ok=True)
    result = subprocess.run(
        [capture_bin, "--wave-size", str(wave), "--layout", layout, spv_str],
        env=env_pair,
        text=True,
        capture_output=True,
    )
    log = result.stdout + result.stderr
    pair_prefix.with_suffix(".log").write_text(log)
    result.check_returncode()
    layouts_path = pair_prefix.with_suffix(".layouts")
    layouts_bytes = layouts_path.read_bytes() if layouts_path.exists() else b""
    return (
        json.loads(pair_prefix.with_suffix(".json").read_text()),
        pair_prefix.with_suffix(".code").read_bytes(),
        log,
        layouts_bytes,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("shaders_dir", type=Path, help="Staged RDNA4 shaders directory containing *.spv and radv/*.spv")
    ap.add_argument("--out", required=True, type=Path, help="Output ACO root (writes <out>/<target>/)")
    ap.add_argument("--toolchain", type=Path, default=Path("build/aco-tools/toolchain.json"))
    ap.add_argument("--capture", type=Path, default=Path("build/aco-tools/osr_aco_capture"))
    ap.add_argument("--target", choices=tuple(TARGETS), default="gfx1201")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--capture-dir", type=Path, help="Build-only capture diagnostics (outside the package stage)")
    ap.add_argument("--jobs", "-j", type=int, default=None)
    ns = ap.parse_args()
    if ns.jobs is not None and ns.jobs < 1:
        ap.error("--jobs must be >= 1")
    jobs = _resolve_jobs(ns.jobs)

    cfg = json.loads(ns.toolchain.read_text())
    if cfg.get("mesa_commit") != PINNED_MESA_COMMIT:
        raise SystemExit(f"FATAL: toolchain mesa_commit mismatch: {cfg.get('mesa_commit')} != {PINNED_MESA_COMMIT}")
    if cfg.get("patch_version") != PATCH_VERSION:
        raise SystemExit(f"FATAL: toolchain patch_version mismatch: {cfg.get('patch_version')} != {PATCH_VERSION}")

    expected_mach = TARGETS[ns.target]
    root = ns.out / ns.target
    backup_root = root.parent / f".{ns.target}.backup"
    root.parent.mkdir(parents=True, exist_ok=True)
    if not _is_consistent_package(root, ns.target) and _is_consistent_package(backup_root, ns.target):
        if root.exists():
            shutil.rmtree(root)
        os.replace(backup_root, root)
    elif _is_consistent_package(root, ns.target) and backup_root.exists():
        shutil.rmtree(backup_root, ignore_errors=True)
    had_consistent_root = _is_consistent_package(root, ns.target)

    manifest_path = root / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    except (OSError, ValueError):
        manifest = {}
    if not isinstance(manifest, dict) or manifest.get("failures") != []:
        manifest = {}

    shaders_dir = ns.shaders_dir.resolve()
    radv_dir = shaders_dir / "radv"
    files = sorted(p.resolve() for p in shaders_dir.glob("*.spv"))
    if not files:
        raise SystemExit(f"FATAL: no top-level *.spv files found in {shaders_dir}")

    stems = {p.stem for p in files}
    unknown_overrides = sorted(set(KERNEL_OVERRIDES) - stems)
    if unknown_overrides:
        raise SystemExit(f"FATAL: KERNEL_OVERRIDES references missing shaders: {unknown_overrides}")

    # Read each runtime SPV + its radv/ counterpart once up front.
    spv_items = []
    seen_keys: dict[str, str] = {}
    for idx, spv in enumerate(files):
        rt_data = spv.read_bytes()
        rt_hash = fnv(rt_data)
        key = f"{rt_hash:016x}"
        if key in seen_keys:
            raise SystemExit(f"FATAL: duplicate SPV hash {key} for {seen_keys[key]} and {spv.name}")
        seen_keys[key] = spv.name
        cap_spv = (radv_dir / spv.name) if (radv_dir / spv.name).is_file() else spv
        cap_data = cap_spv.read_bytes()
        cap_key = f"{fnv(cap_data):016x}"
        pol = default_policy(spv.stem)
        lay = kernel_layout(spv.stem)
        spv_items.append((idx, spv, rt_data, rt_hash, key, cap_spv, cap_data, cap_key, pol, lay))

    fingerprint = hashlib.sha256(
        ns.capture.read_bytes()
        + ns.toolchain.read_bytes()
        + Path(__file__).read_bytes()
        + b"\0"
        + ns.target.encode()
    ).hexdigest()

    stage_root = root.parent / f".{ns.target}.staging.{os.getpid()}"
    shutil.rmtree(stage_root, ignore_errors=True)
    stage_root.mkdir(parents=True, exist_ok=True)
    raw = ns.capture_dir if ns.capture_dir else (stage_root / "capture")
    raw.mkdir(parents=True, exist_ok=True)

    drirc_dir = cfg.get("drirc", {}).get("conf_dir") or os.environ.get("DRIRC_CONFIGDIR", "")
    base_env = dict(
        os.environ,
        VK_ICD_FILENAMES=cfg["icd"],
        LD_PRELOAD=cfg["shim"],
        AMDGPU_GPU_ID=ns.target.upper(),
        MESA_SHADER_CACHE_DISABLE="true",
        LD_LIBRARY_PATH=cfg["library_path"],
    )
    if drirc_dir:
        base_env["DRIRC_CONFIGDIR"] = drirc_dir

    records = {}
    failures = []
    try:
        hit_records = {}
        miss_items = []
        for idx, spv, rt_data, rt_hash, key, cap_spv, cap_data, cap_key, pol, lay in spv_items:
            previous = manifest.get("records", {}).get(key)
            record_path = root / f"{key}.osra"
            stage_record_path = stage_root / f"{key}.osra"
            if (
                not ns.refresh
                and manifest.get("target") == ns.target
                and manifest.get("fingerprint") == fingerprint
                and previous
                and previous.get("capture_spv_hash") == cap_key
                and previous.get("policy") == pol
                and record_path.exists()
            ):
                cached_bytes = record_path.read_bytes()
                if (
                    previous.get("record_sha256") == hashlib.sha256(cached_bytes).hexdigest()
                    and len(cached_bytes) >= 96
                    and cached_bytes[:8] == b"OSRACO01"
                    and struct.unpack_from("<I", cached_bytes, 76)[0] == expected_mach
                ):
                    stage_record_path.write_bytes(cached_bytes)
                    hit_records[idx] = previous
                    continue
            env = _policy_env(base_env, pol)
            miss_items.append((idx, spv, rt_data, rt_hash, key, cap_spv, cap_data, cap_key, pol, lay, env))

        capture_bin = str(ns.capture.resolve())
        captured_by_idx = {}
        capture_errors = {}

        if miss_items:
            # Longest-job-first: large kernels launch first across both sentinels.
            ordered_misses = sorted(miss_items, key=lambda m: (-len(m[6]), m[0]))
            pair_results: dict[int, dict[int, tuple]] = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(jobs, max(1, len(ordered_misses) * 2))) as ex:
                all_futures = []
                pair_fut_meta = {}
                siblings = {}
                try:
                    for idx, spv, rt_data, rt_hash, key, cap_spv, cap_data, cap_key, pol, lay, env in ordered_misses:
                        cap_str = str(cap_spv)
                        prefix_a = raw / f"{spv.stem}-{key}-a"
                        prefix_b = raw / f"{spv.stem}-{key}-b"
                        env_a = dict(env, ONR_ACO_CAPTURE=str(prefix_a.resolve()), ONR_ACO_ADDR32_HI="0x13579bdf")
                        env_b = dict(env, ONR_ACO_CAPTURE=str(prefix_b.resolve()), ONR_ACO_ADDR32_HI="0x2468ace1")
                        fa = ex.submit(_run_capture_pair, capture_bin, cap_str, pol["wave"], lay, env_a, prefix_a)
                        fb = ex.submit(_run_capture_pair, capture_bin, cap_str, pol["wave"], lay, env_b, prefix_b)
                        pair_fut_meta[fa] = (idx, 0)
                        pair_fut_meta[fb] = (idx, 1)
                        siblings[fa] = fb
                        siblings[fb] = fa
                        all_futures.extend((fa, fb))

                    pending = set(all_futures)
                    while pending:
                        done, pending = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
                        for f in done:
                            idx, pair_idx = pair_fut_meta[f]
                            try:
                                res = f.result()
                            except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
                                if idx not in capture_errors:
                                    capture_errors[idx] = exc
                                sib = siblings[f]
                                if sib.cancel():
                                    pending.discard(sib)
                            else:
                                pair_results.setdefault(idx, {})[pair_idx] = res
                                if 0 in pair_results[idx] and 1 in pair_results[idx]:
                                    captured_by_idx[idx] = (pair_results[idx][0], pair_results[idx][1])
                except BaseException:
                    for f in all_futures:
                        f.cancel()
                    concurrent.futures.wait(all_futures)
                    raise

        for idx, spv, rt_data, rt_hash, key, cap_spv, cap_data, cap_key, pol, lay in spv_items:
            if idx in hit_records:
                records[key] = hit_records[idx]
                continue
            if idx in capture_errors:
                err = capture_errors[idx]
                failures.append(dict(spv=spv.name, error=str(err)))
                print(f"[{ns.target}] {spv.name}: FAILED: {err}", flush=True)
                continue
            try:
                (info, code, log, layouts), (other_info, other, other_log, other_layouts) = captured_by_idx[idx]
                if layouts != other_layouts:
                    raise ValueError("descriptor layouts differ between sentinel captures")
                rt_dims = dimensions(rt_data)
                cap_dims = dimensions(cap_data)
                if rt_dims != cap_dims:
                    raise ValueError(f"workgroup dimensions differ between runtime SPV {rt_dims} and radv SPV {cap_dims}")
                code, address_report = adapt_code(code, other, info["exec_bytes"], info, other_info, (log, other_log))
                validate_pal_abi(info, code, rt_dims, pol["wave"], lay)
                record_data = pack(info, code, rt_hash, expected_mach)
                (stage_root / f"{key}.osra").write_bytes(record_data)
                records[key] = dict(
                    info,
                    spv=spv.name,
                    spv_hash=key,
                    capture_spv_hash=cap_key,
                    code_hash=f"{fnv(code):016x}",
                    workgroup=list(rt_dims),
                    layout=lay,
                    policy=pol,
                    record_sha256=hashlib.sha256(record_data).hexdigest(),
                    address_report=address_report,
                    record=f"{key}.osra",
                )
            except (ValueError, KeyError, OSError, subprocess.SubprocessError) as e:
                failures.append(dict(spv=spv.name, error=str(e)))
                print(f"[{ns.target}] {spv.name}: FAILED: {e}", flush=True)

        output = dict(
            schema=1,
            target=ns.target,
            layout_version=LAYOUT_VERSION,
            layout_push_bytes=256,
            mesa_commit=cfg["mesa_commit"],
            patch_version=cfg["patch_version"],
            fingerprint=fingerprint,
            records=records,
            failures=failures,
        )
        failure_report = (ns.capture_dir if ns.capture_dir else (root / "capture")) / "failures.json"
        msgpack_path = root / "manifest.msgpack"
        if failures:
            failure_report.parent.mkdir(parents=True, exist_ok=True)
            failure_report.write_text(json.dumps(output, indent=2) + "\n")
            if not had_consistent_root:
                manifest_path.unlink(missing_ok=True)
                msgpack_path.unlink(missing_ok=True)
            raise SystemExit(f"[{ns.target}] {len(failures)} capture(s) failed; see {failure_report}")

        failure_report.unlink(missing_ok=True)
        stage_manifest = stage_root / "manifest.json"
        stage_manifest.write_text(json.dumps(output, indent=2) + "\n")
        (stage_root / "manifest.msgpack").write_bytes(msgpack(_expected_index(output, stage_manifest.read_bytes())))
        if not _is_consistent_package(stage_root, ns.target):
            raise ValueError("staged package failed consistency check")

        had_root_before_swap = root.exists()
        if had_root_before_swap and backup_root.exists():
            if _is_consistent_package(root, ns.target):
                shutil.rmtree(backup_root)
            else:
                raise RuntimeError(f"refusing to overwrite backup {backup_root} while {root} is inconsistent")
        published = False
        try:
            if had_root_before_swap:
                os.replace(root, backup_root)
            os.replace(stage_root, root)
            published = True
        except BaseException:
            if had_root_before_swap and backup_root.exists() and not root.exists():
                os.replace(backup_root, root)
            raise
        if published and _is_consistent_package(root, ns.target) and backup_root.exists():
            shutil.rmtree(backup_root, ignore_errors=True)
        print(
            f"[aco:{ns.target}] {len(records)}/{len(files)} records ready "
            f"({len(hit_records)} cached, {len(miss_items)} captured) -> {root}",
            flush=True,
        )
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)


if __name__ == "__main__":
    main()
