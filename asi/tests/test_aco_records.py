#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""CPU-only unit & negative tests for OpenSR ACO capture validation, OSRACO01 packing,
manifest/msgpack consistency, per-kernel policy rules, and osr_ingest sRGB8 bit-exactness."""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import struct
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("records", REPO_ROOT / "asi/build/build_aco_records.py")
records = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(records)


def _sample_info(**overrides):
    base = {
        "rsrc1": 0,
        "rsrc2": (2 << 1),  # 2 user SGPRs, scratch_en=0
        "rsrc3": 0,
        "scratch_bytes": 0,
        "sgprs": 32,
        "vgprs": 16,
        "exec_bytes": 4,
        "workgroup_size": 256,
        "shared_bytes": 0,
        "push_bytes": 16,
        "wave_size": 32,
        "user_sgprs": 2,
        "set0": -1,
        "push": -1,
        "grid": -1,
        "inline": [[0, 0], [1, 1]],
    }
    base.update(overrides)
    return base


class AddressCaptureTests(unittest.TestCase):
    code = struct.pack("<II", 0xBFB00000, 0xBF9F0000)
    report = "ONR_M0 subst=1 writes=0 constdata=0 pc_relative=0\n"

    def check(self, **changes):
        args = dict(
            code=self.code,
            other=self.code,
            exec_size=4,
            info={"vgprs": 24},
            other_info={"vgprs": 24},
            logs=(self.report, self.report),
        )
        args.update(changes)
        return records.adapt_code(**args)

    def test_identical_pair(self):
        out_code, rep = self.check()
        self.assertEqual(out_code, self.code)
        self.assertEqual(rep, {"subst": 1, "writes": 0, "constdata": 0, "pc_relative": 0})

    def test_changed_code(self):
        with self.assertRaises(ValueError):
            self.check(other=b"\0" * 8)

    def test_changed_metadata(self):
        with self.assertRaises(ValueError):
            self.check(other_info={"vgprs": 32})

    def test_missing_or_ambiguous_report(self):
        for log in ("", self.report * 2):
            with self.assertRaises(ValueError):
                self.check(logs=(log, self.report))

    def test_forbidden_body_state(self):
        for field in ("writes", "constdata", "pc_relative"):
            log = self.report.replace(field + "=0", field + "=1")
            with self.assertRaises(ValueError):
                self.check(logs=(log, log))

    def test_changed_substitution_count(self):
        with self.assertRaises(ValueError):
            self.check(logs=(self.report, self.report.replace("subst=1", "subst=2")))

    def test_constant_tail(self):
        with self.assertRaises(ValueError):
            self.check(code=struct.pack("<II", 0xBFB00000, 0))

    def test_unaligned_entry(self):
        with self.assertRaises(ValueError):
            self.check(exec_size=3)


class RecordAndManifestTests(unittest.TestCase):
    code = struct.pack("<II", 0xBFB00000, 0xBF9F0000)

    def test_pack_and_pal_validation(self):
        info = _sample_info()
        records.validate_pal_abi(info, self.code, (16, 16, 1), 32, "bda")
        raw = records.pack(info, self.code, 0x1122334455667788, 0x4E)
        self.assertEqual(raw[:8], b"OSRACO01")
        self.assertEqual(len(raw), 96 + 16 + len(self.code))
        self.assertEqual(struct.unpack_from("<Q", raw, 8)[0], 0x1122334455667788)
        self.assertEqual(struct.unpack_from("<I", raw, 76)[0], 0x4E)
        self.assertEqual(struct.unpack_from("<I", raw, 80)[0], 0)
        self.assertEqual(struct.unpack_from("<I", raw, 84)[0], 32)
        self.assertEqual(raw[88:96], b"\0" * 8)

    def test_pal_validation_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            records.validate_pal_abi(_sample_info(scratch_bytes=16), self.code, (16, 16, 1), 32, "bda")
        with self.assertRaises(ValueError):
            records.validate_pal_abi(_sample_info(wave_size=64, workgroup_size=32), self.code, (32, 1, 1), 64, "bda")
        with self.assertRaises(ValueError):
            records.validate_pal_abi(_sample_info(push_bytes=248), self.code, (16, 16, 1), 32, "bda")
        with self.assertRaises(ValueError):
            # set0 claimed on bda layout
            records.validate_pal_abi(
                _sample_info(rsrc2=(3 << 1), user_sgprs=3, set0=0, inline=[[1, 0], [2, 1]]),
                self.code,
                (16, 16, 1),
                32,
                "bda",
            )

    def test_package_consistency_roundtrip_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as td:
            pkg = Path(td) / "gfx1201"
            pkg.mkdir()
            info = _sample_info(wave_size=64)
            spv_h = 0xAABBCCDDEEFF0011
            key = f"{spv_h:016x}"
            raw = records.pack(info, self.code, spv_h, 0x4E)
            (pkg / f"{key}.osra").write_bytes(raw)
            manifest = {
                "schema": 1,
                "target": "gfx1201",
                "layout_version": records.LAYOUT_VERSION,
                "layout_push_bytes": 256,
                "mesa_commit": records.PINNED_MESA_COMMIT,
                "patch_version": records.PATCH_VERSION,
                "fingerprint": "deadbeef",
                "records": {
                    key: {
                        **info,
                        "spv": "rrl_post3_b0xp_tv.spv",
                        "spv_hash": key,
                        "capture_spv_hash": key,
                        "code_hash": f"{records.fnv(self.code):016x}",
                        "workgroup": [16, 16, 1],
                        "layout": "tex",
                        "record": f"{key}.osra",
                        "record_sha256": hashlib.sha256(raw).hexdigest(),
                    }
                },
                "failures": [],
            }
            m_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
            (pkg / "manifest.json").write_bytes(m_bytes)
            (pkg / "manifest.msgpack").write_bytes(records.msgpack(records._expected_index(manifest, m_bytes)))
            self.assertTrue(records._is_consistent_package(pkg, "gfx1201"))
            self.assertFalse(records._is_consistent_package(pkg, "gfx1200"))

            # Orphan .osra must fail consistency
            orphan = pkg / "0000000000000000.osra"
            orphan.write_bytes(raw)
            self.assertFalse(records._is_consistent_package(pkg, "gfx1201"))
            orphan.unlink()
            self.assertTrue(records._is_consistent_package(pkg, "gfx1201"))

            # Tampered manifest.json invalidates manifest_hash in manifest.msgpack
            (pkg / "manifest.json").write_bytes(m_bytes + b" ")
            self.assertFalse(records._is_consistent_package(pkg, "gfx1201"))
            (pkg / "manifest.json").write_bytes(m_bytes)
            self.assertTrue(records._is_consistent_package(pkg, "gfx1201"))

            # Tampered .osra byte invalidates record_sha256
            bad_raw = bytearray(raw)
            bad_raw[-1] ^= 0xFF
            (pkg / f"{key}.osra").write_bytes(bytes(bad_raw))
            self.assertFalse(records._is_consistent_package(pkg, "gfx1201"))


class PolicyAndIngestTests(unittest.TestCase):
    def test_kernel_layout_classification(self):
        self.assertEqual(records.kernel_layout("osr_pack"), "bda")
        self.assertEqual(records.kernel_layout("osr_ingest"), "bda")
        self.assertEqual(records.kernel_layout("osr_fmtx"), "bda")
        self.assertEqual(records.kernel_layout("rrl_tlay_probe"), "bda")
        self.assertEqual(records.kernel_layout("osr_vcheck_v"), "views")
        self.assertEqual(records.kernel_layout("osr_ingest_v"), "views")
        self.assertEqual(records.kernel_layout("k_expo_v"), "views")
        self.assertEqual(records.kernel_layout("rrl_expo_v"), "views")
        self.assertEqual(records.kernel_layout("rrl_downx_io_v"), "views")
        self.assertEqual(records.kernel_layout("rrl_downx_ot_io_tv"), "tex")
        self.assertEqual(records.kernel_layout("rrl_post3_b0xp_tv"), "tex")
        self.assertEqual(records.kernel_layout("rrl_post3_b0xp_ot_tv"), "tex")
        self.assertEqual(records.kernel_layout("rrl_post4_b0xp_ot_tbv"), "tex")
        self.assertEqual(records.kernel_layout("rrl_feat_f8_b0x_tbv"), "tex")
        self.assertEqual(records.kernel_layout("hl_output_p_tv"), "tex")
        self.assertEqual(records.kernel_layout("hl_output_exp"), "bda")
        self.assertEqual(records.kernel_layout("hl_output_exp_v"), "views")
        self.assertEqual(records.kernel_layout("hl_output_exp_tv"), "tex")
        self.assertEqual(records.kernel_layout("hl_output_exp_p_tv"), "tex")
        self.assertEqual(records.kernel_layout("hl_output_exp_mvhi_ldr_tbv"), "tex")

    def test_preset_m_overrides_preserved(self):
        self.assertEqual(records.default_policy("rrl_blk128_0mf8txf")["b128"], True)
        self.assertEqual(records.default_policy("rrl_blk128_0f8txf")["b128"], False)
        self.assertEqual(records.default_policy("rrl_blk96_2f8txf")["mode"], "cu")
        self.assertEqual(records.default_policy("rrl_post3_b0xp_tv")["wave"], 64)
        self.assertEqual(records.default_policy("rrl_post3_b0xp_tv")["mode"], "cu")
        self.assertEqual(records.default_policy("rrl_post3_b0xp_ot_tv")["wave"], 64)
        self.assertEqual(records.default_policy("rrl_post3_b0xp_ot_tv")["mode"], "cu")
        self.assertEqual(records.default_policy("rrl_downx_ot_io_tv")["wave"], 64)
        self.assertEqual(records.default_policy("rrl_downx_ot_io_tv")["mode"], "cu")
        self.assertEqual(records.default_policy("rrl_expo_v")["wave"], 32)
        self.assertEqual(records.default_policy("rrl_expo_v")["mode"], "cu")

    def test_preset_l_overrides_preserved(self):
        self.assertEqual(records.default_policy("rrl_blk32_1_f8txfe8")["mode"], "cu")
        self.assertEqual(records.default_policy("rrl_blk32_2h_f8txfp")["mode"], "wgp")
        self.assertEqual(records.default_policy("rrl_blk32_2h_f8txfp")["b128"], True)
        self.assertEqual(records.default_policy("rrl_blk64_0m32f8txf")["mode"], "wgp")
        self.assertEqual(records.default_policy("rrl_blk64_2f8txf")["mode"], "cu")
        self.assertEqual(records.default_policy("rrl_post4_b0xp_tv")["wave"], 64)
        self.assertEqual(records.default_policy("rrl_post4_b0xp_tv")["mode"], "cu")
        self.assertEqual(records.default_policy("rrl_post4_b0xp_ot_tv")["wave"], 64)
        self.assertEqual(records.default_policy("rrl_post4_b0xp_ot_tv")["mode"], "cu")
        self.assertEqual(records.default_policy("rrl_post4_ldr_b0x_tbv")["mode"], "cu")

    def test_preset_k_overrides_preserved(self):
        for s in (
            "blk_enc0", "blk_dec0", "blk_dec0_pdl16", "blk_enc1_f8", "blk_enc4_f8", "blk_dec4_f8",
            "blk_dec1_f8", "blk_enc1", "blk_dec4",
        ):
            p = records.default_policy(s)
            self.assertEqual((p["wave"], p["mode"], p["b128"]), (32, "cu", True), s)
        for s in (
            "blk_enc4_a", "blk_enc4_b", "blk_dec5_a", "blk_dec5_b", "blk_dec4_a",
            "blk_dec4_b", "blk_enc3_t", "blk_enc4_t", "blk_dec4_t", "blk_dec3_t", "blk_dec5",
        ):
            p = records.default_policy(s)
            self.assertEqual((p["wave"], p["mode"], p["b128"]), (32, "wgp", True), s)
        for s in ("hl_input_v", "k_expo", "k_expo_v"):
            p = records.default_policy(s)
            self.assertEqual((p["wave"], p["mode"], p["b128"]), (32, "cu", False), s)
        for s in (
            "hl_input_tv", "hl_input_ldr_tbv", "hl_output_tv", "hl_output_p_tv", "hl_output_mvhi_ldr_p_v",
            "hl_output_exp", "hl_output_exp_v", "hl_output_exp_tv", "hl_output_exp_p_tv", "hl_output_exp_mvhi_ldr_tbv",
        ):
            p = records.default_policy(s)
            self.assertEqual((p["wave"], p["mode"], p["b128"]), (64, "cu", False), s)

    def test_osr_ingest_aco_srgb8_bit_exact_all_256(self):
        src = (REPO_ROOT / "runtime/shaders/osr_ingest.comp").read_text(encoding="utf-8")
        m_tab = re.search(r"kSrgb\[128\]\s*=\s*uint\[\]\((.*?)\);", src, re.S)
        self.assertIsNotNone(m_tab)
        words = [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", m_tab.group(1))]
        self.assertEqual(len(words), 128)
        tab = [x for w in words for x in (w & 0xFFFF, (w >> 16) & 0xFFFF)]

        m_aco = re.search(r"#ifdef OSR_ACO(.*?)#else", src, re.S)
        self.assertIsNotNone(m_aco)
        hex_consts = [int(x, 16) for x in re.findall(r"uintBitsToFloat\((0x[0-9a-fA-F]+)u\)", m_aco.group(1))]
        self.assertEqual(len(hex_consts), 13)
        floats = [struct.unpack("<f", struct.pack("<I", h))[0] for h in hex_consts]
        c_lin = floats[0]
        seg0 = floats[1:7]
        seg1 = floats[7:13]

        def f32(x: float) -> float:
            return struct.unpack("<f", struct.pack("<f", x))[0]

        def f16_bits(x: float) -> int:
            return struct.unpack("<H", struct.pack("<e", x))[0]

        for k in range(256):
            if k <= 10:
                v_fma = f32(f32(float(k)) * c_lin)
                v_sep = v_fma
            else:
                x = f32(k / 256.0)
                cs = seg0 if k < 64 else seg1
                a1 = cs[0]
                a2 = cs[0]
                for ci in cs[1:]:
                    a1 = f32(math.fma(a1, x, ci))
                    a2 = f32(f32(a2 * x) + ci)
                v_fma, v_sep = a1, a2
            self.assertEqual(f16_bits(v_fma), tab[k], f"FMA mismatch at k={k}")
            self.assertEqual(f16_bits(v_sep), tab[k], f"mul+add mismatch at k={k}")


if __name__ == "__main__":
    unittest.main()
