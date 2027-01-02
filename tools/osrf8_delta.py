#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""OSRF8DIFF1: Canonical Preset K FP8 XOR delta packer, applier, and hygiene auditor.

Mirrors the zero-stock-weight XOR patch concept from OtterRR (ONRWDIFF1),
tailored for OpenSR Preset K FP8 weights (wb8 + ws8 + bias):
  - Pure Python stdlib (no external deps required for pack/apply/audit).
  - Double SHA-256 binding (canonical base payload + expected target payload).
  - Explicit zero_ranges for target==0 & base!=0 runs >= 16 B so 0^base never
    leaks stock bytes into the patch file.
  - Sparse changed_chunks (skipping unchanged runs >= 16 B).

Header (192 bytes, little-endian):
  magic[12]           = b"OSRF8DIFF1\\x00\\x00"
  format_ver (u32)    = 1
  codec (u32)         = 0 (raw sparse XOR)
  wb8_len (u32)       = bytes in wb8 (1179648 for Preset K)
  ws8_len (u32)       = float32 count in ws8 (8776 for Preset K)
  bias_len (u32)      = float32 count in bias (6080 for Preset K)
  base_sha256[32]     = SHA-256(base payload)
  target_sha256[32]   = SHA-256(target payload)
  body_sha256[32]     = SHA-256(body bytes after header)
  zero_range_count    = u32
  changed_chunk_count = u32
  body_bytes (u64)    = byte size of body after header
  profile_tag[32]     = ASCII identifier, zero-padded
  reserved[4]         = 4 x u32 (0)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path
from typing import Tuple

OSRF8_MAGIC = b"OSRF8K01"
OSRF8_HDR_FMT = "<8s5I36s"
OSRF8_HDR_SIZE = struct.calcsize(OSRF8_HDR_FMT)  # 64
assert OSRF8_HDR_SIZE == 64

DIFF_MAGIC = b"OSRF8DIFF1\x00\x00"
DIFF_VER = 1
CODEC_RAW = 0
DIFF_HDR_FMT = "<12s5I32s32s32sIIQ32s4I"
DIFF_HDR_SIZE = struct.calcsize(DIFF_HDR_FMT)  # 192
assert DIFF_HDR_SIZE == 192

RANGE_FMT = "<II"
RANGE_SIZE = struct.calcsize(RANGE_FMT)  # 8

ZERO_RUN_MIN = 16   # target==0 & base!=0 runs >= 16 B -> zero_ranges (prevents leaking base)
SKIP_RUN_MIN = 16   # unchanged runs >= 16 B skipped in changed_chunks


def read_osrf8(path: Path) -> Tuple[int, int, int, bytes]:
    raw = path.read_bytes()
    if len(raw) < OSRF8_HDR_SIZE:
        raise ValueError(f"{path}: file too small ({len(raw)} B)")
    magic, ver, nlayers, wb8_len, ws8_len, bias_len, _resv = struct.unpack_from(OSRF8_HDR_FMT, raw, 0)
    if magic != OSRF8_MAGIC or ver != 1 or nlayers != 8:
        raise ValueError(f"{path}: invalid OSRF8K01 header")
    payload_len = wb8_len + ws8_len * 4 + bias_len * 4
    if len(raw) != OSRF8_HDR_SIZE + payload_len:
        raise ValueError(f"{path}: size mismatch (got {len(raw)}, expected {OSRF8_HDR_SIZE + payload_len})")
    return wb8_len, ws8_len, bias_len, raw[OSRF8_HDR_SIZE:]


def write_osrf8(path: Path, wb8_len: int, ws8_len: int, bias_len: int, payload: bytes) -> None:
    expected = wb8_len + ws8_len * 4 + bias_len * 4
    if len(payload) != expected:
        raise ValueError(f"payload size mismatch: {len(payload)} != {expected}")
    hdr = struct.pack(OSRF8_HDR_FMT, OSRF8_MAGIC, 1, 8, wb8_len, ws8_len, bias_len, b"\x00" * 36)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(hdr + payload)


def pack_diff(base_path: Path, target_path: Path, out_path: Path, profile_tag: str) -> dict:
    b_wb8, b_ws8, b_bias, base = read_osrf8(base_path)
    t_wb8, t_ws8, t_bias, target = read_osrf8(target_path)
    if (b_wb8, b_ws8, b_bias) != (t_wb8, t_ws8, t_bias):
        raise ValueError("base and target dimension mismatch")
    n = len(base)
    base_sha = hashlib.sha256(base).digest()
    target_sha = hashlib.sha256(target).digest()

    # 1. Detect zero-fill ranges: target==0 and base!=0 for >= ZERO_RUN_MIN bytes
    zero_ranges: list[Tuple[int, int]] = []
    xor_buf = bytearray(target[i] ^ base[i] for i in range(n))
    i = 0
    while i < n:
        if target[i] == 0 and base[i] != 0:
            j = i + 1
            while j < n and target[j] == 0 and base[j] != 0:
                j += 1
            if j - i >= ZERO_RUN_MIN:
                zero_ranges.append((i, j - i))
                for k in range(i, j):
                    xor_buf[k] = 0
            i = j
        else:
            i += 1

    # 2. Pack non-zero runs of xor_buf (skipping zero runs >= SKIP_RUN_MIN)
    chunks: list[Tuple[int, bytes]] = []
    i = 0
    while i < n:
        if xor_buf[i] == 0:
            i += 1
            continue
        start = i
        while i < n:
            if xor_buf[i] == 0:
                z = i + 1
                while z < n and xor_buf[z] == 0:
                    z += 1
                if z - i >= SKIP_RUN_MIN or z == n:
                    break
                i = z
            else:
                i += 1
        chunks.append((start, bytes(xor_buf[start:i])))

    body = bytearray()
    for off, ln in zero_ranges:
        body += struct.pack(RANGE_FMT, off, ln)
    for off, data in chunks:
        body += struct.pack(RANGE_FMT, off, len(data))
        body += data

    body_sha = hashlib.sha256(body).digest()
    tag_b = profile_tag.encode("ascii")[:31].ljust(32, b"\x00")
    hdr = struct.pack(
        DIFF_HDR_FMT,
        DIFF_MAGIC,
        DIFF_VER,
        CODEC_RAW,
        b_wb8,
        b_ws8,
        b_bias,
        base_sha,
        target_sha,
        body_sha,
        len(zero_ranges),
        len(chunks),
        len(body),
        tag_b,
        0, 0, 0, 0,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(hdr + bytes(body))

    return {
        "profile_tag": profile_tag,
        "patch_bytes": len(hdr) + len(body),
        "payload_bytes": n,
        "ratio": round((len(hdr) + len(body)) / n, 4),
        "zero_range_count": len(zero_ranges),
        "zero_range_bytes": sum(ln for _, ln in zero_ranges),
        "changed_chunk_count": len(chunks),
        "changed_chunk_bytes": sum(len(d) for _, d in chunks),
        "base_sha256": base_sha.hex(),
        "target_sha256": target_sha.hex(),
        "body_sha256": body_sha.hex(),
    }


def apply_diff_bytes(base: bytes, patch: bytes) -> Tuple[int, int, int, bytes, dict]:
    if len(patch) < DIFF_HDR_SIZE:
        raise ValueError("patch too small")
    (
        magic, ver, codec, wb8_len, ws8_len, bias_len,
        base_sha, target_sha, body_sha,
        zr_cnt, ch_cnt, body_bytes, tag_b,
        r0, r1, r2, r3,
    ) = struct.unpack_from(DIFF_HDR_FMT, patch, 0)
    if magic != DIFF_MAGIC or ver != DIFF_VER or codec != CODEC_RAW:
        raise ValueError("invalid OSRF8DIFF1 header")
    if (r0, r1, r2, r3) != (0, 0, 0, 0):
        raise ValueError("non-zero reserved header fields")
    expected_len = wb8_len + ws8_len * 4 + bias_len * 4
    if len(base) != expected_len:
        raise ValueError(f"base size mismatch: {len(base)} != {expected_len}")
    if hashlib.sha256(base).digest() != base_sha:
        raise ValueError("base_sha256 mismatch (stock DLL weights do not match patch base)")
    body = patch[DIFF_HDR_SIZE:]
    if len(body) != body_bytes:
        raise ValueError(f"body size mismatch: {len(body)} != {body_bytes}")
    if hashlib.sha256(body).digest() != body_sha:
        raise ValueError("body_sha256 mismatch")

    out = bytearray(base)
    pos = 0
    prev_end = 0
    for _ in range(zr_cnt):
        if pos + RANGE_SIZE > len(body):
            raise ValueError("truncated zero_range table")
        off, ln = struct.unpack_from(RANGE_FMT, body, pos)
        pos += RANGE_SIZE
        if ln == 0 or off < prev_end or off + ln > expected_len:
            raise ValueError(f"invalid zero_range ({off}, {ln})")
        out[off:off + ln] = b"\x00" * ln
        prev_end = off + ln

    prev_end = 0
    for _ in range(ch_cnt):
        if pos + RANGE_SIZE > len(body):
            raise ValueError("truncated chunk header")
        off, ln = struct.unpack_from(RANGE_FMT, body, pos)
        pos += RANGE_SIZE
        if ln == 0 or off < prev_end or off + ln > expected_len or pos + ln > len(body):
            raise ValueError(f"invalid chunk ({off}, {ln})")
        for k in range(ln):
            out[off + k] ^= body[pos + k]
        pos += ln
        prev_end = off + ln

    if pos != len(body):
        raise ValueError(f"trailing bytes in body: {len(body) - pos}")

    out_b = bytes(out)
    if hashlib.sha256(out_b).digest() != target_sha:
        raise ValueError("target_sha256 mismatch after apply")

    meta = {
        "profile_tag": tag_b.split(b"\x00", 1)[0].decode("ascii", errors="replace"),
        "zero_range_count": zr_cnt,
        "changed_chunk_count": ch_cnt,
        "base_sha256": base_sha.hex(),
        "target_sha256": target_sha.hex(),
    }
    return wb8_len, ws8_len, bias_len, out_b, meta


def audit_diff(base_path: Path, target_path: Path, patch_path: Path, window: int = 32) -> dict:
    _, _, _, base = read_osrf8(base_path)
    _, _, _, target = read_osrf8(target_path)
    patch = patch_path.read_bytes()
    _, _, _, recon, meta = apply_diff_bytes(base, patch)
    exact_roundtrip = (recon == target)

    # Check if any non-trivial stock base window (>= window bytes, not all-zero) appears verbatim in patch body
    body = patch[DIFF_HDR_SIZE:]
    base_windows = set()
    for i in range(0, len(base) - window + 1):
        w = base[i:i + window]
        if any(b != 0 for b in w):
            base_windows.add(w)
    leaked_windows = 0
    for i in range(0, len(body) - window + 1):
        w = body[i:i + window]
        if any(b != 0 for b in w) and w in base_windows:
            leaked_windows += 1

    # Check if any zero_range leaked into changed_chunks (all target==0 & base!=0 >= ZERO_RUN_MIN must be zeroed)
    return {
        "profile_tag": meta["profile_tag"],
        "exact_roundtrip": exact_roundtrip,
        "patch_bytes": len(patch),
        "leaked_base_windows_32B": leaked_windows,
        "zero_range_count": meta["zero_range_count"],
        "changed_chunk_count": meta["changed_chunk_count"],
        "base_sha256": meta["base_sha256"],
        "target_sha256": meta["target_sha256"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="OSRF8DIFF1 XOR delta tool for OpenSR Preset K FP8 weights")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Pack target.osrf8 relative to canonical base.osrf8")
    p_pack.add_argument("--base", type=Path, required=True)
    p_pack.add_argument("--target", type=Path, required=True)
    p_pack.add_argument("--out", type=Path, required=True)
    p_pack.add_argument("--tag", type=str, required=True)

    p_app = sub.add_parser("apply", help="Apply .osrf8diff patch to canonical base.osrf8")
    p_app.add_argument("--base", type=Path, required=True)
    p_app.add_argument("--patch", type=Path, required=True)
    p_app.add_argument("--out", type=Path, required=True)

    p_aud = sub.add_parser("audit", help="Verify roundtrip and check for verbatim base leakage")
    p_aud.add_argument("--base", type=Path, required=True)
    p_aud.add_argument("--target", type=Path, required=True)
    p_aud.add_argument("--patch", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "pack":
        info = pack_diff(args.base, args.target, args.out, args.tag)
        print(json.dumps(info, indent=2))
    elif args.cmd == "apply":
        _, _, _, base = read_osrf8(args.base)
        wb8_len, ws8_len, bias_len, out_b, meta = apply_diff_bytes(base, args.patch.read_bytes())
        write_osrf8(args.out, wb8_len, ws8_len, bias_len, out_b)
        print(json.dumps(meta, indent=2))
    elif args.cmd == "audit":
        info = audit_diff(args.base, args.target, args.patch)
        print(json.dumps(info, indent=2))
        if not info["exact_roundtrip"] or info["leaked_base_windows_32B"] != 0:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
