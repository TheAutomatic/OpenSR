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

    def test_osr_aco_capture_guards_full_subgroups_vuid_02757(self):
        src = (REPO_ROOT / "asi/build/osr_aco_capture.cpp").read_text(encoding="utf-8")
        self.assertIn("const bool full_subgroups = (wg_x % wave) == 0;", src)
        self.assertIn("full_subgroups ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0u", src)
        manifest_p = REPO_ROOT / "build/asi/stage/opensr-amd/aco/gfx1201/manifest.json"
        cap_dir = REPO_ROOT / "build/asi/aco-capture-gfx1201"
        if manifest_p.is_file() and cap_dir.is_dir():
            m = json.loads(manifest_p.read_text(encoding="utf-8"))
            checked = 0
            for key, entry in m["records"].items():
                log_p = cap_dir / f"{Path(entry['spv']).stem}-{key}-a.log"
                if not log_p.is_file():
                    continue
                txt = log_p.read_text(encoding="utf-8", errors="replace")
                hit = re.search(r"wave=(\d+), wg_x=(\d+), full_subgroups=(\d+)", txt)
                self.assertIsNotNone(hit, f"missing full_subgroups line in {log_p}")
                w, wx, fs = map(int, hit.groups())
                self.assertEqual(wx, entry["workgroup"][0], entry["spv"])
                self.assertEqual(w, entry["wave_size"], entry["spv"])
                self.assertEqual(fs, 1 if (wx % w) == 0 else 0, entry["spv"])
                checked += 1
            self.assertEqual(checked, len(m["records"]))

    def test_rrl_post_dsh_preserves_exact_unorm10_boundary(self):
        src = (REPO_ROOT / "gpu/shaders/rrl_post.comp").read_text(encoding="utf-8")
        self.assertNotIn("0x3d352da5", src.lower())

        def f32(x: float) -> float:
            return struct.unpack("<f", struct.pack("<f", x))[0]

        k030103 = f32(0.3010300099849701)
        k036 = f32(0.36000001430511475)
        inv245 = f32(0.40816324949264526)
        m = f32(0.0338706970)
        enc_val = f32(f32(math.log2(max(f32(math.fma(m, f32(100.0), f32(1.0))), f32(1e-4)))) * f32(k030103 * k036))
        v = f32(enc_val * inv245)
        a = math.floor(min(max(v, 0.0), 1.0) * 16384.0)
        code = int(math.floor((a * 1023.0 + 8192.0) / 16384.0))
        self.assertEqual(code, 96)

    def test_subgroup_coopmat_vuid_08987_and_vkc_full_subgroups(self):
        for rel in ("runtime/src/vkc.cpp", "gpu/src/vk.cpp"):
            src = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("if (wx && (wx % subgroup) == 0)", src, rel)
            self.assertIn("VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT", src, rel)

        def parse_spv_coopmat(path: Path):
            raw = path.read_bytes()
            words = struct.unpack(f"<{len(raw) // 4}I", raw)
            consts = {}
            lit_x = 0
            id_x = 0
            coop_scopes = []
            p = 5
            while p < len(words):
                wc = words[p] >> 16
                op = words[p] & 0xFFFF
                if op == 16 and wc >= 6 and words[p + 2] == 17:
                    lit_x = words[p + 3]
                elif op == 331 and wc >= 6 and words[p + 2] == 38:
                    id_x = words[p + 3]
                elif op == 43 and wc >= 4:
                    consts[words[p + 2]] = words[p + 3]
                elif op == 4456 and wc >= 7:  # OpTypeCooperativeMatrixKHR
                    coop_scopes.append(words[p + 3])
                p += wc
            wg_x = consts[id_x] if id_x else lit_x
            has_subgroup_cm = any(consts.get(sid) == 3 for sid in coop_scopes)
            return wg_x, has_subgroup_cm

        sh_dir = REPO_ROOT / "build/asi/stage/opensr-amd/shaders"
        radv_dir = sh_dir / "radv"
        has_radv = radv_dir.is_dir()
        for target in ("gfx1201", "gfx1200"):
            mp = REPO_ROOT / f"build/asi/stage/opensr-amd/aco/{target}/manifest.json"
            if not (sh_dir.is_dir() and mp.is_file()):
                continue
            m = json.loads(mp.read_text(encoding="utf-8"))
            checked = 0
            by_stem = {}
            for entry in m["records"].values():
                spv_name = Path(entry["spv"]).name
                variants = [sh_dir / spv_name]
                if has_radv:
                    variants.append(radv_dir / spv_name)
                for spv_p in variants:
                    self.assertTrue(spv_p.is_file(), f"missing {spv_p}")
                    wg_x, has_sg_cm = parse_spv_coopmat(spv_p)
                    self.assertEqual(wg_x, entry["workgroup"][0], f"{target} {spv_p}")
                    if has_sg_cm:
                        self.assertEqual(
                            wg_x % entry["wave_size"], 0,
                            f"VUID-08987 violation in {target} {spv_p}: wg_x={wg_x}, wave={entry['wave_size']}",
                        )
                by_stem[Path(spv_name).stem] = entry
                checked += 1
            self.assertEqual(checked, len(m["records"]))
            for stem in ("rrl_head1u", "rrl_head1ux"):
                self.assertIn(stem, by_stem, f"{target} missing {stem}")
                self.assertEqual(by_stem[stem]["workgroup"], [32, 8, 1], f"{target} {stem}")
                self.assertEqual(by_stem[stem]["wave_size"], 32, f"{target} {stem}")


if __name__ == "__main__":
    unittest.main()
