#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Compiles all OpenSR SPIR-V kernels (exact parity with runtime/CMakeLists.txt v0.1.4) in parallel.
Usage: build_shaders.py <glslangValidator> <repo_root> <out_dir> [--gfx11 | --rdna2] [--spirv-opt PATH] [--no-radv] [--jobs N] [--prune]
"""
import argparse
import os
import re
import shutil
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

UNROLL_PASSES = [
    "--merge-return", "--inline-entry-points-exhaustive", "--eliminate-dead-functions",
    "--private-to-local", "--eliminate-local-single-block", "--eliminate-local-single-store",
    "--ssa-rewrite", "--ccp", "--loop-unroll", "--ccp", "--simplify-instructions",
    "--eliminate-dead-branches", "--merge-blocks", "--eliminate-dead-code-aggressive",
]
LANE_EXTRA_PASSES = [
    "--scalar-replacement=0", "--ssa-rewrite", "--simplify-instructions",
    "--redundancy-elimination", "--eliminate-dead-code-aggressive",
    "--strip-debug", "--compact-ids",
]


def mark_spv_loops_unroll(path: Path) -> None:
    """Marks every OpLoopMerge with LoopControl None as Unroll (parity with runtime/cmake/spv_unroll.py)."""
    raw = path.read_bytes()
    w = list(struct.unpack(f"<{len(raw) // 4}I", raw))
    i = 5
    while i < len(w):
        n, op = w[i] >> 16, w[i] & 0xFFFF
        if op == 246 and w[i + 3] == 0:  # OpLoopMerge, LoopControl None
            w[i + 3] = 1
        i += n or 1
    path.write_bytes(struct.pack(f"<{len(w)}I", *w))


def collect_specs(gpu_sh: Path, rt_sh: Path, gfx11: bool, rdna2: bool, build_radv: bool):
    specs = []
    frag_defs = ["OSR_RDNA2=1"] if rdna2 else (["OSR_GFX11=1"] if gfx11 else [])

    def spv(name: str, src: Path, *defs: str):
        if frag_defs and ("f8" in name or "tlay" in name):
            return
        if rdna2 and name.startswith("rrl_"):
            return
        dlist = frag_defs + list(defs)
        if rdna2 and name in ("blk_enc1", "blk_dec1", "blk_dec1_i8"):
            dlist.append("R2DE=1")
        is_lane = bool(re.match(r"^blk_.*_l[ab]?$", name))
        specs.append((f"{name}.spv", src, dlist, rdna2, is_lane))
        if build_radv:
            if rdna2 and is_lane:
                specs.append((f"radv/{name}.spv", src, dlist + ["OSR_ACO=1"], True, True))
            elif not rdna2 and re.match(r"^(blk_|rrl_blk|rrl_fc)", name):
                specs.append((f"radv/{name}.spv", src, dlist + ["OSR_ACO=1"], False, False))

    # Preset K network blocks
    if gfx11:
        spv("blk_enc0", gpu_sh / "pwin_reg.comp", "C=32", "H=2", "MODE=1", "FUSE_MERGE=1", "NOUT=64", "TM=1")
    else:
        spv("blk_enc0", gpu_sh / "pwin_win.comp")
    x96 = [] if gfx11 else ["X96=1"]
    spv("blk_enc1", gpu_sh / "pwin_block.comp", "PREF=1", "C=64", "H=2", "LIN=1", "MODE=0", "SPLIT=2", "FUSE_MERGE=1", "NOUT=64")
    spv("blk_enc2", gpu_sh / "pwin_block.comp", "PREF=1", "C=64", "H=2", "LIN=0", "MODE=0", "SPLIT=2", "FUSE_MERGE=1", "NOUT=96")
    spv("blk_enc3", gpu_sh / "pwin_block.comp", "PREF=1", "C=96", "H=4", "LIN=0", "MODE=0", "SPLIT=2", "FUSE_MERGE=1", "NOUT=128", *x96)
    spv("blk_enc3_t", gpu_sh / "pwin_tok.comp", "C=96", "H=4", "NW=16", "FUSE_MERGE=1", "NOUT=128")
    spv("blk_enc4", gpu_sh / "pwin_block.comp", "PREF=1", "C=128", "H=4", "LIN=0", "MODE=0", "SPLIT=2", "FUSE_MERGE=1", "NOUT=160")
    spv("blk_enc4_t", gpu_sh / "pwin_tok.comp", "C=128", "H=4", "NW=16", "FUSE_MERGE=1", "NOUT=160")
    spv("blk_dec5", gpu_sh / "pwin_tok.comp", "C=160", "H=8", "NW=16")
    spv("blk_dec4", gpu_sh / "pwin_block.comp", "PREF=1", "C=128", "H=4", "LIN=0", "MODE=2", "SPLIT=2", "FUSE_UP=1", "CIN=160")
    spv("blk_dec4_t", gpu_sh / "pwin_tok.comp", "C=128", "H=4", "NW=16", "MODE=2", "FUSE_UP=1", "CIN=160")
    spv("blk_dec3", gpu_sh / "pwin_block.comp", "PREF=1", "C=96", "H=4", "LIN=0", "MODE=2", "SPLIT=2", "FUSE_UP=1", "CIN=128", *x96)
    spv("blk_dec3_t", gpu_sh / "pwin_tok.comp", "C=96", "H=4", "NW=16", "MODE=2", "FUSE_UP=1", "CIN=128")
    spv("blk_dec2", gpu_sh / "pwin_block.comp", "PREF=1", "C=64", "H=2", "LIN=0", "MODE=2", "SPLIT=2", "FUSE_UP=1", "CIN=96")
    spv("blk_dec1", gpu_sh / "pwin_block.comp", "PREF=1", "C=64", "H=2", "LIN=0", "MODE=2", "SPLIT=2", "FUSE_UP=1", "CIN=64")
    spv("blk_dec0", gpu_sh / "pwin_reg.comp", "C=32", "H=2", "MODE=2", "IN32=1", "CIN=64", "FUSE_PDL=1", "TM=1")
    # RDNA4 native E4M3 WMMA twins of inner PaddedWindow blocks (enc1..4, dec4..1)
    spv("blk_enc1_f8", gpu_sh / "pwin_block_f8.comp", "C=64", "H=2", "LIN=1", "MODE=0", "FUSE_MERGE=1", "NOUT=64")
    spv("blk_enc2_f8", gpu_sh / "pwin_block_f8.comp", "C=64", "H=2", "LIN=0", "MODE=0", "FUSE_MERGE=1", "NOUT=96")
    spv("blk_enc3_f8", gpu_sh / "pwin_block_f8.comp", "C=96", "H=4", "LIN=0", "MODE=0", "FUSE_MERGE=1", "NOUT=128")
    spv("blk_enc4_f8", gpu_sh / "pwin_block_f8.comp", "C=128", "H=4", "LIN=0", "MODE=0", "FUSE_MERGE=1", "NOUT=160")
    spv("blk_dec4_f8", gpu_sh / "pwin_block_f8.comp", "C=128", "H=4", "LIN=0", "MODE=2", "FUSE_UP=1", "CIN=160")
    spv("blk_dec3_f8", gpu_sh / "pwin_block_f8.comp", "C=96", "H=4", "LIN=0", "MODE=2", "FUSE_UP=1", "CIN=128")
    spv("blk_dec2_f8", gpu_sh / "pwin_block_f8.comp", "C=64", "H=2", "LIN=0", "MODE=2", "FUSE_UP=1", "CIN=96")
    spv("blk_dec1_f8", gpu_sh / "pwin_block_f8.comp", "C=64", "H=2", "LIN=0", "MODE=2", "FUSE_UP=1", "CIN=64")

    if rdna2:
        spv("blk_enc0_i8", gpu_sh / "pwin_reg.comp", "C=32", "H=2", "MODE=1", "FUSE_MERGE=1", "NOUT=64", "OSR_I8=1")
        spv("blk_dec0_i8", gpu_sh / "pwin_reg.comp", "C=32", "H=2", "MODE=2", "IN32=1", "CIN=64", "FUSE_PDL=1", "OSR_I8=1")
        spv("blk_enc2_i8", gpu_sh / "pwin_block.comp", "PREF=1", "C=64", "H=2", "LIN=0", "MODE=0", "SPLIT=2", "FUSE_MERGE=1", "NOUT=96", "OSR_I8=1")
        spv("blk_dec2_i8", gpu_sh / "pwin_block.comp", "PREF=1", "C=64", "H=2", "LIN=0", "MODE=2", "SPLIT=2", "FUSE_UP=1", "CIN=96", "OSR_I8=1")
        spv("blk_dec1_i8", gpu_sh / "pwin_block.comp", "PREF=1", "C=64", "H=2", "LIN=0", "MODE=2", "SPLIT=2", "FUSE_UP=1", "CIN=64", "OSR_I8=1")

        lane = gpu_sh / "pwin_lane.comp"
        spv("blk_enc0_l", gpu_sh / "pwin_reg_r2.comp", "C=32", "H=2", "MODE=1", "FUSE_MERGE=1", "NOUT=64", "WVM=1")
        spv("blk_dec0_l", gpu_sh / "pwin_reg_r2.comp", "C=32", "H=2", "MODE=2", "IN32=1", "CIN=64", "FUSE_PDL=1", "WVM=1")
        spv("blk_enc1_l", lane, "C=64", "H=2", "G=2", "LIN=1", "MODE=0", "CHN=128", "XR=1", "FUSE_MERGE=1", "NOUT=64", "WVM=1")
        spv("blk_enc2_l", lane, "C=64", "H=2", "G=2", "LIN=0", "MODE=0", "CHN=128", "XR=1", "FUSE_MERGE=1", "NOUT=96")
        spv("blk_enc3_l", lane, "C=96", "H=4", "G=4", "LIN=0", "MODE=0", "CHN=384", "FUSE_MERGE=1", "NOUT=128", "WVM=1")
        spv("blk_enc4_la", lane, "PART=1", "C=128", "H=4", "G=1", "NW=6", "LIN=0", "MODE=0", "CHN=512")
        spv("blk_enc4_lb", lane, "PART=2", "C=128", "H=4", "G=8", "LIN=0", "MODE=0", "CHN=512", "FUSE_MERGE=1", "NOUT=160", "WVM=1")
        spv("blk_dec5_la", lane, "PART=1", "C=160", "H=8", "G=1", "NW=6", "LIN=0", "MODE=0", "CHN=640")
        spv("blk_dec5_lb", lane, "PART=2", "C=160", "H=8", "G=10", "LIN=0", "MODE=0", "CHN=640", "WVM=1")
        spv("blk_dec4_la", lane, "PART=1", "C=128", "H=4", "G=1", "NW=12", "LIN=0", "MODE=2", "CIN=160", "CHN=512")
        spv("blk_dec4_lb", lane, "PART=2", "C=128", "H=4", "G=8", "LIN=0", "MODE=2", "CIN=160", "CHN=512", "WVM=1")
        spv("blk_dec3_l", lane, "C=96", "H=4", "G=4", "LIN=0", "MODE=2", "CIN=128", "CHN=384", "WVM=1")
        spv("blk_dec2_l", lane, "C=64", "H=2", "G=2", "LIN=0", "MODE=2", "CIN=96", "CHN=128", "XR=1")
        spv("blk_dec1_l", lane, "C=64", "H=2", "G=2", "LIN=0", "MODE=2", "CIN=64", "CHN=128", "XR=1", "WVM=1")

    nw_head = 16
    nw_tok = 8 if rdna2 else 16
    nw_tok160 = 10 if rdna2 else 16
    nw_dec4a = 8 if rdna2 else 16
    spv("blk_enc4_a", gpu_sh / "pwin_head.comp", "C=128", "H=4", f"NW={nw_head}")
    spv("blk_enc4_b", gpu_sh / "pwin_tok.comp", "C=128", "H=4", f"NW={nw_tok}", "OBUF=1", "FUSE_MERGE=1", "NOUT=160")
    spv("blk_dec5_a", gpu_sh / "pwin_head.comp", "C=160", "H=8", f"NW={nw_head}")
    spv("blk_dec5_b", gpu_sh / "pwin_tok.comp", "C=160", "H=8", f"NW={nw_tok160}", "OBUF=1")
    spv("blk_dec4_a", gpu_sh / "pwin_head.comp", "C=128", "H=4", f"NW={nw_dec4a}", "MODE=2", "FUSE_UP=1", "CIN=160")
    spv("blk_dec4_b", gpu_sh / "pwin_tok.comp", "C=128", "H=4", f"NW={nw_tok}", "OBUF=1", "MODE=2", "FUSE_UP=1", "CIN=160")

    # Preset K hiluma + views + OPACK + OSR_K_TEX
    spv("hl_input", gpu_sh / "hl_input.comp")
    spv("hl_output", gpu_sh / "hl_output.comp")
    spv("hl_input_mvhi", gpu_sh / "hl_input.comp", "MVHI=1")
    spv("hl_output_mvhi", gpu_sh / "hl_output.comp", "MVHI=1")
    spv("hl_input_ldr", gpu_sh / "hl_input.comp", "LDR=1")
    spv("hl_output_ldr", gpu_sh / "hl_output.comp", "LDR=1")
    spv("hl_input_mvhi_ldr", gpu_sh / "hl_input.comp", "MVHI=1", "LDR=1")
    spv("hl_output_mvhi_ldr", gpu_sh / "hl_output.comp", "MVHI=1", "LDR=1")
    for v in ("", "_mvhi", "_ldr", "_mvhi_ldr"):
        defs = ["VIEWS=1"]
        if "mvhi" in v:
            defs.append("MVHI=1")
        if "ldr" in v:
            defs.append("LDR=1")
        spv(f"hl_input{v}_v", gpu_sh / "hl_input.comp", *defs)
        spv(f"hl_output{v}_v", gpu_sh / "hl_output.comp", *defs)
        if not rdna2:
            spv(f"hl_output{v}_p_v", gpu_sh / "hl_output.comp", *defs, "OPACK=1")
    if not frag_defs:
        for v in ("", "_mvhi", "_ldr", "_mvhi_ldr"):
            defs = ["TEX_HIST=1"]
            if "mvhi" in v:
                defs.append("MVHI=1")
            if "ldr" in v:
                defs.append("LDR=1")
            spv(f"hl_input{v}_tv", gpu_sh / "hl_input.comp", "VIEWS=1", *defs)
            spv(f"hl_output{v}_tv", gpu_sh / "hl_output.comp", "VIEWS=1", *defs)
            spv(f"hl_output{v}_p_tv", gpu_sh / "hl_output.comp", "VIEWS=1", *defs, "OPACK=1")
            spv(f"hl_input{v}_tbv", gpu_sh / "hl_input.comp", *defs)
            spv(f"hl_output{v}_tbv", gpu_sh / "hl_output.comp", *defs)

    spv("osr_vcheck_v", rt_sh / "osr_vcheck_v.comp")
    spv("k_expo", gpu_sh / "k_expo.comp")
    spv("k_expo_v", gpu_sh / "k_expo.comp", "VIEWS=1")
    spv("osr_ingest", rt_sh / "osr_ingest.comp")
    spv("osr_fmtx", rt_sh / "osr_fmtx.comp")
    spv("osr_ingest_v", rt_sh / "osr_ingest.comp", "VIN=1")
    spv("osr_pack", rt_sh / "osr_pack.comp")

    # Presets L and M (RRLite)
    spv("rrl_blk32_1", gpu_sh / "rrl_block_c32.comp", "C=32", "MODE=1", "RRL_PVTRUNC=1")
    spv("rrl_blk64_0", gpu_sh / "rrl_block.comp", "C=64", "MODE=0", "RRL_WPG=1")
    spv("rrl_blk96_0", gpu_sh / "rrl_block.comp", "C=96", "MODE=0", "RRL_WPG=1")
    spv("rrl_blk128_0", gpu_sh / "rrl_block.comp", "C=128", "MODE=0", "RRL_WPG=2")
    spv("rrl_blk96_2", gpu_sh / "rrl_block.comp", "C=96", "MODE=2", "RRL_WPG=1")
    spv("rrl_blk64_2", gpu_sh / "rrl_block.comp", "C=64", "MODE=2", "RRL_WPG=1")
    spv("rrl_blk32_2h", gpu_sh / "rrl_block_c32.comp", "C=32", "MODE=2", "OUTF16=1", "HEADFUSE=1", "UPFUSE=1", "RRL_PVTRUNC=1")

    spv("rrl_blk32_1_f8", gpu_sh / "rrl_block_c32.comp", "C=32", "MODE=1", "RRL_FP8=1", "FP8=1", "RRL_PVTRUNC=1")
    spv("rrl_blk32_2h_f8", gpu_sh / "rrl_block_c32.comp", "C=32", "MODE=2", "OUTF16=1", "HEADFUSE=1", "UPFUSE=1", "RRL_FP8=1", "FP8=1", "RRL_PVTRUNC=1")
    spv("rrl_blk32_1_f8t", gpu_sh / "rrl_block_c32.comp", "C=32", "MODE=1", "RRL_FP8=1", "FP8=1", "RRL_PVTRUNC=1", "RRL_TLAY=1")
    spv("rrl_blk32_2h_f8t", gpu_sh / "rrl_block_c32.comp", "C=32", "MODE=2", "OUTF16=1", "HEADFUSE=1", "UPFUSE=1", "RRL_FP8=1", "FP8=1", "RRL_PVTRUNC=1", "RRL_TLAY=1", "RRL_FAST=1")
    spv("rrl_blk32_1_f8txf", gpu_sh / "rrl_block_c32x.comp", "MODE=1", "RRL_FP8=1", "NW=2", "NOCL=1", "G2=1", "W4=1", "GELU_3S=1")
    spv("rrl_blk32_1_f8txfc", gpu_sh / "rrl_block_c32x.comp", "MODE=1", "RRL_FP8=1", "NW=2", "G2=1", "W4=1", "GELU_3S=1")
    spv("rrl_blk32_1_f8txfe8", gpu_sh / "rrl_block_c32x.comp", "MODE=1", "RRL_FP8=1", "NW=2", "NOCL=1", "G2=1", "W4=1", "FEAT_E8=1", "GELU_3S=1")
    spv("rrl_blk32_1_f8txfce8", gpu_sh / "rrl_block_c32x.comp", "MODE=1", "RRL_FP8=1", "NW=2", "G2=1", "W4=1", "FEAT_E8=1", "GELU_3S=1")
    spv("rrl_blk32_2h_f8txf", gpu_sh / "rrl_block_c32x.comp", "MODE=2", "RRL_WPG=4", "NW=2", "HEADFUSE=1", "RRL_FP8=1", "NOCL=1", "G2=1", "W4=1", "UPH=1", "GELU_3S=1")
    spv("rrl_blk32_2h_f8txfc", gpu_sh / "rrl_block_c32x.comp", "MODE=2", "RRL_WPG=4", "NW=2", "HEADFUSE=1", "RRL_FP8=1", "G2=1", "W4=1", "UPH=1", "GELU_3S=1")
    spv("rrl_fc1_32_64_f8", gpu_sh / "rrl_fc.comp", "FC=1", "KIN=32", "NOUT=64", "FP8=1")
    spv("rrl_fc1_32_64_f8t", gpu_sh / "rrl_fc1_c32.comp")

    spv("rrl_blk64_0f8", gpu_sh / "rrl_block.comp", "C=64", "MODE=0", "RRL_WPG=1", "FP8=1")
    spv("rrl_blk64_2f8", gpu_sh / "rrl_block.comp", "C=64", "MODE=2", "RRL_WPG=1", "FP8=1")
    spv("rrl_blk96_0f8", gpu_sh / "rrl_block.comp", "C=96", "MODE=0", "RRL_WPG=1", "FP8=1")
    spv("rrl_blk96_2f8", gpu_sh / "rrl_block.comp", "C=96", "MODE=2", "RRL_WPG=1", "FP8=1")
    spv("rrl_blk128_0f8", gpu_sh / "rrl_block.comp", "C=128", "MODE=0", "RRL_WPG=4", "FP8=1")

    spv("rrl_blk64_0f8t", gpu_sh / "rrl_block.comp", "C=64", "MODE=0", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1")
    spv("rrl_blk64_2f8t", gpu_sh / "rrl_block.comp", "C=64", "MODE=2", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1")
    spv("rrl_blk96_0f8t", gpu_sh / "rrl_block.comp", "C=96", "MODE=0", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1")
    spv("rrl_blk96_2f8t", gpu_sh / "rrl_block.comp", "C=96", "MODE=2", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1")
    spv("rrl_blk128_0f8t", gpu_sh / "rrl_block.comp", "C=128", "MODE=0", "RRL_WPG=4", "FP8=1", "RRL_TLAY=1")
    spv("rrl_tlay_probe", gpu_sh / "rrl_tlay_probe.comp")

    spv("rrl_blk64_0m32f8t", gpu_sh / "rrl_block.comp", "C=64", "MODE=0", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1", "MFUSE=1", "MKIN=32")
    spv("rrl_blk64_0mf8t", gpu_sh / "rrl_block.comp", "C=64", "MODE=0", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1", "MFUSE=2")
    spv("rrl_blk96_0mf8t", gpu_sh / "rrl_block.comp", "C=96", "MODE=0", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1", "MFUSE=1", "MKIN=64")
    spv("rrl_blk128_0mf8t", gpu_sh / "rrl_block.comp", "C=128", "MODE=0", "RRL_WPG=4", "FP8=1", "RRL_TLAY=1", "MFUSE=1", "MKIN=96")

    spv("rrl_blk64_0f8tx", gpu_sh / "rrl_block.comp", "C=64", "MODE=0", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1", "FAST=1", "FX_K32=1", "FX_RMS=1", "FX_SM=1")
    spv("rrl_blk64_0f8txf", gpu_sh / "rrl_block.comp", "C=64", "MODE=0", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1", "FAST=1", "NW=2", "NOCL=1", "GELU_3S=1")
    spv("rrl_blk64_0f8txfc", gpu_sh / "rrl_block.comp", "C=64", "MODE=0", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1", "FAST=1", "NW=2", "GELU_3S=1")
    spv("rrl_blk64_2f8tx", gpu_sh / "rrl_block.comp", "C=64", "MODE=2", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1", "FAST=1", "FX_K32=1", "FX_RMS=1", "FX_SM=1")
    spv("rrl_blk64_2f8txf", gpu_sh / "rrl_block.comp", "C=64", "MODE=2", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1", "FAST=1", "NW=2", "NOCL=1", "GELU_3S=1")
    spv("rrl_blk64_2f8txfc", gpu_sh / "rrl_block.comp", "C=64", "MODE=2", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1", "FAST=1", "NW=2", "GELU_3S=1")
    spv("rrl_blk64_2f8txfh", gpu_sh / "rrl_block.comp", "C=64", "MODE=2", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1", "FAST=1", "NW=2", "NOCL=1", "HEADM=1", "HEAD_V2=1", "GELU_3S=1")
    spv("rrl_blk64_2f8txfch", gpu_sh / "rrl_block.comp", "C=64", "MODE=2", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1", "FAST=1", "NW=2", "HEADM=1", "HEAD_V2=1", "GELU_3S=1")
    spv("rrl_blk64_2f8txfh_x", gpu_sh / "rrl_block.comp", "C=64", "MODE=2", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1", "FAST=1", "NW=2", "NOCL=1", "HEADM=1", "HMX_K=1", "GELU_3S=1")

    spv("rrl_blk96_0f8tx", gpu_sh / "rrl_block.comp", "C=96", "MODE=0", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1", "FAST=1", "FX_K32=1", "FX_RMS=1", "FX_SM=1")
    spv("rrl_blk96_0f8txf", gpu_sh / "rrl_block.comp", "C=96", "MODE=0", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1", "FAST=1", "NW=2", "NOCL=1", "GELU_3S=1")
    spv("rrl_blk96_0f8txfc", gpu_sh / "rrl_block.comp", "C=96", "MODE=0", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1", "FAST=1", "NW=2", "GELU_3S=1")
    spv("rrl_blk96_2f8tx", gpu_sh / "rrl_block.comp", "C=96", "MODE=2", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1", "FAST=1", "FX_K32=1", "FX_RMS=1", "FX_SM=1")
    spv("rrl_blk96_2f8txf", gpu_sh / "rrl_block.comp", "C=96", "MODE=2", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1", "FAST=1", "NW=2", "NOCL=1", "GELU_3S=1")
    spv("rrl_blk96_2f8txfc", gpu_sh / "rrl_block.comp", "C=96", "MODE=2", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1", "FAST=1", "NW=2", "GELU_3S=1")

    spv("rrl_blk128_0f8tx", gpu_sh / "rrl_block.comp", "C=128", "MODE=0", "RRL_WPG=4", "FP8=1", "RRL_TLAY=1", "FAST=1", "FX_K32=1", "FX_RMS=1", "FX_SM=1")
    spv("rrl_blk128_0f8txf", gpu_sh / "rrl_block.comp", "C=128", "MODE=0", "RRL_WPG=4", "FP8=1", "RRL_TLAY=1", "FAST=1", "NOCL=1", "TLDS=1", "GELU_3S=1")
    spv("rrl_blk128_0f8txfc", gpu_sh / "rrl_block.comp", "C=128", "MODE=0", "RRL_WPG=4", "FP8=1", "RRL_TLAY=1", "FAST=1", "TLDS=1", "GELU_3S=1")

    spv("rrl_blk64_0m32f8tx", gpu_sh / "rrl_block.comp", "C=64", "MODE=0", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1", "MFUSE=1", "MKIN=32", "FAST=1", "FX_K32=1", "FX_RMS=1", "FX_SM=1")
    spv("rrl_blk64_0m32f8txf", gpu_sh / "rrl_block.comp", "C=64", "MODE=0", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1", "MFUSE=1", "MKIN=32", "FAST=1", "NW=2", "NOCL=1", "IN_C32X=1", "GELU_3S=1")
    spv("rrl_blk64_0m32f8txfc", gpu_sh / "rrl_block.comp", "C=64", "MODE=0", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1", "MFUSE=1", "MKIN=32", "FAST=1", "NW=2", "IN_C32X=1", "GELU_3S=1")
    spv("rrl_blk64_0mf8tx", gpu_sh / "rrl_block.comp", "C=64", "MODE=0", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1", "MFUSE=2", "FAST=1", "FX_K32=1", "FX_RMS=1", "FX_SM=1")
    spv("rrl_blk64_0mf8txf", gpu_sh / "rrl_block.comp", "C=64", "MODE=0", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1", "MFUSE=2", "FAST=1", "NW=2", "NOCL=1", "GELU_3S=1")
    spv("rrl_blk64_0mf8txfc", gpu_sh / "rrl_block.comp", "C=64", "MODE=0", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1", "MFUSE=2", "FAST=1", "NW=2", "GELU_3S=1")
    spv("rrl_blk64_0mf8txfe8", gpu_sh / "rrl_block.comp", "C=64", "MODE=0", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1", "MFUSE=2", "FAST=1", "NW=2", "NOCL=1", "FEAT_E8=1", "GELU_3S=1")
    spv("rrl_blk64_0mf8txfce8", gpu_sh / "rrl_block.comp", "C=64", "MODE=0", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1", "MFUSE=2", "FAST=1", "NW=2", "FEAT_E8=1", "GELU_3S=1")
    spv("rrl_blk96_0mf8tx", gpu_sh / "rrl_block.comp", "C=96", "MODE=0", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1", "MFUSE=1", "MKIN=64", "FAST=1", "FX_K32=1", "FX_RMS=1", "FX_SM=1")
    spv("rrl_blk96_0mf8txf", gpu_sh / "rrl_block.comp", "C=96", "MODE=0", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1", "MFUSE=1", "MKIN=64", "FAST=1", "NW=2", "NOCL=1", "GELU_3S=1")
    spv("rrl_blk96_0mf8txfc", gpu_sh / "rrl_block.comp", "C=96", "MODE=0", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1", "MFUSE=1", "MKIN=64", "FAST=1", "NW=2", "GELU_3S=1")
    spv("rrl_blk128_0mf8tx", gpu_sh / "rrl_block.comp", "C=128", "MODE=0", "RRL_WPG=4", "FP8=1", "RRL_TLAY=1", "MFUSE=1", "MKIN=96", "FAST=1", "FX_K32=1", "FX_RMS=1", "FX_SM=1")
    spv("rrl_blk128_0mf8txf", gpu_sh / "rrl_block.comp", "C=128", "MODE=0", "RRL_WPG=4", "FP8=1", "RRL_TLAY=1", "MFUSE=1", "MKIN=96", "FAST=1", "TLDS=1", "GELU_3S=1")

    spv("rrl_fc1_32_64", gpu_sh / "rrl_fc.comp", "FC=1", "KIN=32", "NOUT=64")
    spv("rrl_fc1_64_96", gpu_sh / "rrl_fc.comp", "FC=1", "KIN=64", "NOUT=96")
    spv("rrl_fc1_96_128", gpu_sh / "rrl_fc.comp", "FC=1", "KIN=96", "NOUT=128")
    spv("rrl_fc2_0_64", gpu_sh / "rrl_fc.comp", "FC=2", "KIN=0", "NOUT=64")
    spv("rrl_fc3_128_96", gpu_sh / "rrl_fc.comp", "FC=3", "KIN=128", "NOUT=96")
    spv("rrl_fc3_96_64", gpu_sh / "rrl_fc.comp", "FC=3", "KIN=96", "NOUT=64")
    spv("rrl_fc3_64_32", gpu_sh / "rrl_fc.comp", "FC=3", "KIN=64", "NOUT=32")
    spv("rrl_fc1_64_96f8", gpu_sh / "rrl_fc.comp", "FC=1", "KIN=64", "NOUT=96", "FP8=1")
    spv("rrl_fc1_96_128f8", gpu_sh / "rrl_fc.comp", "FC=1", "KIN=96", "NOUT=128", "FP8=1")
    spv("rrl_fc2_0_64f8", gpu_sh / "rrl_fc.comp", "FC=2", "KIN=0", "NOUT=64", "FP8=1")
    spv("rrl_fc3_128_96f8", gpu_sh / "rrl_fc.comp", "FC=3", "KIN=128", "NOUT=96", "FP8=1")
    spv("rrl_fc3_96_64f8", gpu_sh / "rrl_fc.comp", "FC=3", "KIN=96", "NOUT=64", "FP8=1")
    spv("rrl_fc3_64_32f8", gpu_sh / "rrl_fc.comp", "FC=3", "KIN=64", "NOUT=32", "FP8=1")
    spv("rrl_fc3_128_96f8x", gpu_sh / "rrl_fc.comp", "FC=3", "KIN=128", "NOUT=96", "FP8=1", "FAST=1", "FX_PAIR=1", "FX_PS=2")
    spv("rrl_fc3_96_64f8x", gpu_sh / "rrl_fc.comp", "FC=3", "KIN=96", "NOUT=64", "FP8=1", "FAST=1", "FX_PAIR=1", "FX_PS=2")
    spv("rrl_fc3_64_32f8x", gpu_sh / "rrl_fc.comp", "FC=3", "KIN=64", "NOUT=32", "FP8=1", "FAST=1", "FX_PAIR=1", "FX_PS=2")

    spv("rrl_head0", gpu_sh / "rrl_head.comp", "FOLDED=0")
    spv("rrl_head1", gpu_sh / "rrl_head.comp", "FOLDED=1")
    spv("rrl_head1u", gpu_sh / "rrl_head.comp", "FOLDED=1", "UPFUSE=1")
    spv("rrl_head1ux", gpu_sh / "rrl_head.comp", "FOLDED=1", "UPFUSE=1", "FAST=1")

    for k in ("rrl_expo", "rrl_feat", "rrl_down"):
        spv(k, gpu_sh / f"{k}.comp")

    spv("rrl_feat_ldr", gpu_sh / "rrl_feat.comp", "RRL_LDR=1")
    spv("rrl_feat_b0", gpu_sh / "rrl_feat.comp", "RRL_BL_MODEL=0")
    spv("rrl_feat_ldr_b0", gpu_sh / "rrl_feat.comp", "RRL_LDR=1", "RRL_BL_MODEL=0")
    spv("rrl_featx", gpu_sh / "rrl_feat.comp", "FAST=1")
    spv("rrl_feat_ldrx", gpu_sh / "rrl_feat.comp", "RRL_LDR=1", "FAST=1")
    spv("rrl_feat_b0x", gpu_sh / "rrl_feat.comp", "RRL_BL_MODEL=0", "FAST=1")
    spv("rrl_feat_ldr_b0x", gpu_sh / "rrl_feat.comp", "RRL_LDR=1", "RRL_BL_MODEL=0", "FAST=1")
    spv("rrl_feat_f8x", gpu_sh / "rrl_feat.comp", "FAST=1", "FEAT_E8=1", "RRL_FP8=1")
    spv("rrl_feat_f8_b0x", gpu_sh / "rrl_feat.comp", "RRL_BL_MODEL=0", "FAST=1", "FEAT_E8=1", "RRL_FP8=1")
    spv("rrl_feat_f8x_v", gpu_sh / "rrl_feat.comp", "VIEWS=1", "VIN=1", "FAST=1", "FEAT_E8=1", "RRL_FP8=1")
    spv("rrl_feat_f8_b0x_v", gpu_sh / "rrl_feat.comp", "VIEWS=1", "VIN=1", "RRL_BL_MODEL=0", "FAST=1", "FEAT_E8=1", "RRL_FP8=1")
    spv("rrl_down_ldr", gpu_sh / "rrl_down.comp", "RRL_LDR=1")

    for l in ("", "_ldr"):
        ld = ["RRL_LDR=1"] if l else []
        spv(f"rrl_down{l}_v", gpu_sh / "rrl_down.comp", *ld, "VIEWS=1", "VOUT=1")
        spv(f"rrl_down{l}_i_v", gpu_sh / "rrl_down.comp", *ld, "VIEWS=1", "VIN=1")
        spv(f"rrl_down{l}_io_v", gpu_sh / "rrl_down.comp", *ld, "VIEWS=1", "VIN=1", "VOUT=1")
        spv(f"rrl_down{l}x", gpu_sh / "rrl_down.comp", *ld, "FAST=1")
        spv(f"rrl_down{l}x_v", gpu_sh / "rrl_down.comp", *ld, "VIEWS=1", "VOUT=1", "FAST=1")
        spv(f"rrl_down{l}x_i_v", gpu_sh / "rrl_down.comp", *ld, "VIEWS=1", "VIN=1", "FAST=1")
        spv(f"rrl_down{l}x_io_v", gpu_sh / "rrl_down.comp", *ld, "VIEWS=1", "VIN=1", "VOUT=1", "FAST=1")
        for x in ("", "x"):
            fd = ["FAST=1"] if x else []
            spv(f"rrl_down{l}{x}_op_v", gpu_sh / "rrl_down.comp", *ld, *fd, "VIEWS=1", "OPACK=1")
            spv(f"rrl_down{l}{x}_iop_v", gpu_sh / "rrl_down.comp", *ld, *fd, "VIEWS=1", "VIN=1", "OPACK=1")
        spv(f"rrl_feat{l}_v", gpu_sh / "rrl_feat.comp", *ld, "VIEWS=1", "VIN=1")
        spv(f"rrl_post4{l}_v", gpu_sh / "rrl_post.comp", "TAPS=4", *ld, "VIEWS=1", "VIN=1")
        spv(f"rrl_post3{l}_v", gpu_sh / "rrl_post.comp", "TAPS=3", *ld, "VIEWS=1", "VIN=1")
        spv(f"rrl_feat{l}_b0_v", gpu_sh / "rrl_feat.comp", *ld, "VIEWS=1", "VIN=1", "RRL_BL_MODEL=0")
        spv(f"rrl_feat{l}x_v", gpu_sh / "rrl_feat.comp", *ld, "VIEWS=1", "VIN=1", "FAST=1")
        spv(f"rrl_feat{l}_b0x_v", gpu_sh / "rrl_feat.comp", *ld, "VIEWS=1", "VIN=1", "RRL_BL_MODEL=0", "FAST=1")
        spv(f"rrl_post4{l}_b0_v", gpu_sh / "rrl_post.comp", "TAPS=4", *ld, "VIEWS=1", "VIN=1", "RRL_BL_MODEL=0")
        spv(f"rrl_post3{l}_b0_v", gpu_sh / "rrl_post.comp", "TAPS=3", *ld, "VIEWS=1", "VIN=1", "RRL_BL_MODEL=0")
        for t in (3, 4):
            spv(f"rrl_post{t}{l}x", gpu_sh / "rrl_post.comp", f"TAPS={t}", *ld, "FAST=1")
            spv(f"rrl_post{t}{l}x_v", gpu_sh / "rrl_post.comp", f"TAPS={t}", *ld, "VIEWS=1", "VIN=1", "FAST=1")
            spv(f"rrl_post{t}{l}_b0x", gpu_sh / "rrl_post.comp", f"TAPS={t}", *ld, "RRL_BL_MODEL=0", "FAST=1")
            spv(f"rrl_post{t}{l}_b0x_v", gpu_sh / "rrl_post.comp", f"TAPS={t}", *ld, "VIEWS=1", "VIN=1", "RRL_BL_MODEL=0", "FAST=1")

    spv("rrl_expo_v", gpu_sh / "rrl_expo.comp", "VIEWS=1", "VIN=1")
    spv("rrl_post4", gpu_sh / "rrl_post.comp", "TAPS=4")
    spv("rrl_post3", gpu_sh / "rrl_post.comp", "TAPS=3")
    spv("rrl_post4_ldr", gpu_sh / "rrl_post.comp", "TAPS=4", "RRL_LDR=1")
    spv("rrl_post3_ldr", gpu_sh / "rrl_post.comp", "TAPS=3", "RRL_LDR=1")
    spv("rrl_post4_b0", gpu_sh / "rrl_post.comp", "TAPS=4", "RRL_BL_MODEL=0")
    spv("rrl_post3_b0", gpu_sh / "rrl_post.comp", "TAPS=3", "RRL_BL_MODEL=0")
    spv("rrl_post4_ldr_b0", gpu_sh / "rrl_post.comp", "TAPS=4", "RRL_LDR=1", "RRL_BL_MODEL=0")
    spv("rrl_post3_ldr_b0", gpu_sh / "rrl_post.comp", "TAPS=3", "RRL_LDR=1", "RRL_BL_MODEL=0")

    # OSR_OPTION_HISTORY_TEX (RX 9000 only)
    if not frag_defs:
        spv("rrl_blk32_2h_f8txfp", gpu_sh / "rrl_block_c32x.comp", "MODE=2", "RRL_WPG=4", "NW=2", "HEADFUSE=1", "RRL_FP8=1", "NOCL=1", "G2=1", "W4=1", "UPH=1", "HEAD12=1", "GELU_3S=1")
        spv("rrl_blk64_2f8txfhp", gpu_sh / "rrl_block.comp", "C=64", "MODE=2", "RRL_WPG=1", "FP8=1", "RRL_TLAY=1", "FAST=1", "NW=2", "NOCL=1", "HEADM=1", "HEAD_V2=1", "HEAD12=1", "GELU_3S=1")
        for msfx, mvin in (("_tv", ["VIN=1"]), ("_tbv", [])):
            spv(f"rrl_feat_f8_b0x{msfx}", gpu_sh / "rrl_feat.comp", "VIEWS=1", *mvin, "TEX_HIST=1", "RRL_BL_MODEL=0", "FAST=1", "FEAT_E8=1", "RRL_FP8=1")
            for t in (3, 4):
                spv(f"rrl_post{t}_b0xp{msfx}", gpu_sh / "rrl_post.comp", f"TAPS={t}", "VIEWS=1", *mvin, "TEX_HIST=1", "RRL_BL_MODEL=0", "FAST=1", "HEAD12=1")
            for l in ("", "_ldr"):
                ld = ["RRL_LDR=1"] if l else []
                spv(f"rrl_feat{l}_b0{msfx}", gpu_sh / "rrl_feat.comp", *ld, "VIEWS=1", *mvin, "TEX_HIST=1", "RRL_BL_MODEL=0")
                spv(f"rrl_feat{l}_b0x{msfx}", gpu_sh / "rrl_feat.comp", *ld, "VIEWS=1", *mvin, "TEX_HIST=1", "RRL_BL_MODEL=0", "FAST=1")
                for t in (3, 4):
                    spv(f"rrl_post{t}{l}_b0{msfx}", gpu_sh / "rrl_post.comp", f"TAPS={t}", *ld, "VIEWS=1", *mvin, "TEX_HIST=1", "RRL_BL_MODEL=0")
                    spv(f"rrl_post{t}{l}_b0x{msfx}", gpu_sh / "rrl_post.comp", f"TAPS={t}", *ld, "VIEWS=1", *mvin, "TEX_HIST=1", "RRL_BL_MODEL=0", "FAST=1")

    if gfx11:
        for sx, nc in (("xf", "NOCL=1"), ("xfc", "CL=1")):
            spv(f"rrl_blk64_0mh8t{sx}", gpu_sh / "rrl_block.comp", "C=64", "MODE=0", "RRL_WPG=1", "RRL_H8=1", "RRL_TLAY=1", "MFUSE=2", "FAST=1", "G2=1", nc)
            spv(f"rrl_blk64_0m32h8t{sx}", gpu_sh / "rrl_block.comp", "C=64", "MODE=0", "RRL_WPG=1", "RRL_H8=1", "RRL_TLAY=1", "MFUSE=1", "MKIN=32", "FAST=1", "IN_C32X=1", "G2=1", nc)
            spv(f"rrl_blk96_0mh8t{sx}", gpu_sh / "rrl_block.comp", "C=96", "MODE=0", "RRL_WPG=1", "RRL_H8=1", "RRL_TLAY=1", "MFUSE=1", "MKIN=64", "FAST=1", "G2=1", nc)
            spv(f"rrl_blk128_0h8t{sx}", gpu_sh / "rrl_block.comp", "C=128", "MODE=0", "RRL_WPG=4", "RRL_H8=1", "RRL_TLAY=1", "FAST=1", "G2=1", nc)
            spv(f"rrl_blk96_2h8t{sx}", gpu_sh / "rrl_block.comp", "C=96", "MODE=2", "RRL_WPG=1", "RRL_H8=1", "RRL_TLAY=1", "FAST=1", "G2=1", nc)
            spv(f"rrl_blk64_2h8t{sx}", gpu_sh / "rrl_block.comp", "C=64", "MODE=2", "RRL_WPG=1", "RRL_H8=1", "RRL_TLAY=1", "FAST=1", "G2=1", nc)
            spv(f"rrl_blk64_2h8t{sx}h", gpu_sh / "rrl_block.comp", "C=64", "MODE=2", "RRL_WPG=1", "RRL_H8=1", "RRL_TLAY=1", "FAST=1", "HEADM=1", "G2=1", nc)
            spv(f"rrl_blk32_1_h8t{sx}", gpu_sh / "rrl_block_c32x.comp", "MODE=1", "RRL_H8=1", "NW=2", "G2=1", "H8P=1", nc)
            spv(f"rrl_blk32_2h_h8t{sx}", gpu_sh / "rrl_block_c32x.comp", "MODE=2", "RRL_WPG=4", "NW=2", "HEADFUSE=1", "RRL_H8=1", "G2=1", "UPH=1", "H8P=1", nc)
        spv("rrl_blk128_0mh8txf", gpu_sh / "rrl_block.comp", "C=128", "MODE=0", "RRL_WPG=4", "RRL_H8=1", "RRL_TLAY=1", "MFUSE=1", "MKIN=96", "FAST=1", "G2=1")
        for ki, no in ((128, 96), (96, 64), (64, 32)):
            spv(f"rrl_fc3_{ki}_{no}h8x", gpu_sh / "rrl_fc.comp", "FC=3", f"KIN={ki}", f"NOUT={no}", "RRL_H8=1", "FAST=1", "FX_PS=2")

    return specs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("glslang")
    ap.add_argument("repo_root")
    ap.add_argument("out_dir")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--gfx11", action="store_true", help="Build RX 7000 / RDNA3.5 kernel set")
    grp.add_argument("--rdna2", action="store_true", help="Build RX 6000 / RDNA2 kernel set (Preset K)")
    ap.add_argument("--spirv-opt", default="", help="Path to spirv-opt (required for --rdna2)")
    ap.add_argument("--no-radv", action="store_true", help="Skip Mesa RADV (OSR_ACO=1) subdirectory kernels")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--prune", action="store_true", help="Remove stale .spv files in out_dir not in current spec")
    args = ap.parse_args()

    spirv_opt = args.spirv_opt or shutil.which("spirv-opt") or ""
    if args.rdna2 and not spirv_opt:
        print("FATAL: --rdna2 requires spirv-opt (pass --spirv-opt or install spirv-tools)", file=sys.stderr)
        return 1

    root = Path(args.repo_root).resolve()
    gpu_sh = root / "gpu" / "shaders"
    rt_sh = root / "runtime" / "shaders"
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_radv:
        (out_dir / "radv").mkdir(parents=True, exist_ok=True)
    inc_dir = gpu_sh / "include"
    inc_mtime = max((p.stat().st_mtime for p in inc_dir.glob("*.glsl")), default=0.0)
    spec_mtime = Path(__file__).stat().st_mtime

    specs = collect_specs(gpu_sh, rt_sh, args.gfx11, args.rdna2, not args.no_radv)
    pruned = 0
    if args.prune:
        expected = {rel_out for rel_out, *_ in specs}
        for sub in (out_dir.glob("*.spv"), (out_dir / "radv").glob("*.spv") if (out_dir / "radv").is_dir() else ()):
            for candidate in sub:
                rel = candidate.relative_to(out_dir).as_posix()
                if rel not in expected:
                    candidate.unlink()
                    pruned += 1

    to_build = []
    for rel_out, src, defs, unroll, is_lane in specs:
        out = out_dir / rel_out
        out.parent.mkdir(parents=True, exist_ok=True)
        src_mtime = max(src.stat().st_mtime, inc_mtime, spec_mtime)
        if out.exists() and out.stat().st_mtime >= src_mtime and out.stat().st_size > 0:
            continue
        to_build.append((rel_out, src, defs, out, unroll, is_lane))

    def compile_one(item):
        rel_out, src, defs, out, unroll, is_lane = item
        tmp_out = out.with_name(out.name + ".0") if unroll else out
        cmd = [args.glslang, "-V", "--target-env", "vulkan1.3", f"-I{inc_dir}"]
        for d in defs:
            cmd.append(f"-D{d}")
        cmd.extend(["-o", str(tmp_out), str(src)])
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            tmp_out.unlink(missing_ok=True)
            return f"{rel_out}: {r.stdout}\n{r.stderr}"
        if unroll:
            try:
                mark_spv_loops_unroll(tmp_out)
                passes = UNROLL_PASSES + (LANE_EXTRA_PASSES if is_lane else [])
                opt_cmd = [spirv_opt, "--target-env=vulkan1.3", "--scalar-block-layout", *passes, str(tmp_out), "-o", str(out)]
                ro = subprocess.run(opt_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
                if ro.returncode != 0:
                    return f"{rel_out} (spirv-opt): {ro.stdout}\n{ro.stderr}"
            finally:
                tmp_out.unlink(missing_ok=True)
        return None

    errors = []
    if to_build:
        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
            futs = [ex.submit(compile_one, item) for item in to_build]
            for f in as_completed(futs):
                err = f.result()
                if err:
                    errors.append(err)
    if errors:
        for e in errors[:8]:
            print(e, file=sys.stderr)
        return 1

    if args.rdna2:
        (out_dir / "rdna2.txt").write_text("kernels built for RDNA2 (RX 6000)\n", encoding="utf-8")
    elif args.gfx11:
        (out_dir / "rdna3.txt").write_text("kernels built for RDNA3 (RX 7000) and RDNA 3.5\n", encoding="utf-8")

    tag = "gfx103" if args.rdna2 else ("gfx11" if args.gfx11 else "rdna4")
    prune_note = f", {pruned} stale pruned" if pruned else ""
    print(f"[{tag}] {len(specs)} SPIR-V shaders ready ({len(to_build)} compiled, {len(specs) - len(to_build)} up-to-date{prune_note}) -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
