#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""CPU-only unit & negative tests for the RDNA3 (shaders-gfx11) binary SPIR-V
SPV_EXT_float8 / SPV_EXT_shader_float8 zero-leakage guard in asi/build/build_asi.sh."""
import ast
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILD_ASI_SH = REPO_ROOT / "asi/build/build_asi.sh"


def _extract_audit_scripts() -> tuple[str, str]:
    text = BUILD_ASI_SH.read_text(encoding="utf-8")
    blocks = re.findall(r"python3 - .*?<<'PY'\n(.*?)\nPY", text, re.S)
    if len(blocks) < 2:
        raise AssertionError(f"Expected >= 2 embedded Python audit blocks in {BUILD_ASI_SH}, found {len(blocks)}")
    stage_script = next((b for b in blocks if "[stage-audit]" in b), None)
    zip_script = next((b for b in blocks if "zipfile.ZipFile" in b), None)
    if not stage_script or not zip_script:
        raise AssertionError("Could not locate staging and zip audit blocks in asi/build/build_asi.sh")
    return stage_script, zip_script


def _load_scanner_from_script(script: str):
    tree = ast.parse(script)
    keep = []
    for node in tree.body:
        if isinstance(node, ast.Import) and any(a.name == "struct" for a in node.names):
            keep.append(node)
        elif isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(
                t.startswith(("FORBIDDEN_GFX11_", "SPIRV_", "OP_", "CAP_"))
                for t in targets
            ):
                keep.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name == "scan_gfx11_spv_bytes":
            keep.append(node)
    mod = ast.Module(body=keep, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns: dict = {}
    exec(compile(mod, str(BUILD_ASI_SH), "exec"), ns)
    if "scan_gfx11_spv_bytes" not in ns:
        raise AssertionError("scan_gfx11_spv_bytes missing from embedded audit block")
    return ns["scan_gfx11_spv_bytes"]


def _spv_inst(opcode: int, *operands: int) -> bytes:
    wc = 1 + len(operands)
    return struct.pack(f"<{wc}I", (wc << 16) | opcode, *operands)


def _spv_str_words(text: str) -> list[int]:
    raw = text.encode("utf-8") + b"\x00"
    pad = (-len(raw)) % 4
    raw += b"\x00" * pad
    return list(struct.unpack(f"<{len(raw) // 4}I", raw))


def _make_spv(
    *,
    bound: int = 4,
    extensions: tuple[str, ...] = (),
    capabilities: tuple[int, ...] = (1,),  # Shader
    float_widths: tuple[int, ...] = (16, 32),
    extra_tail: bytes = b"",
) -> bytes:
    # Header: magic, version 1.6, generator 0, bound, schema 0
    parts = [struct.pack("<5I", 0x07230203, 0x00010600, 0, bound, 0)]
    for cap in capabilities:
        parts.append(_spv_inst(17, cap))  # OpCapability
    for ext in extensions:
        parts.append(_spv_inst(10, *_spv_str_words(ext)))  # OpExtension
    next_id = 1
    for width in float_widths:
        parts.append(_spv_inst(22, next_id, width))  # OpTypeFloat
        next_id += 1
    if extra_tail:
        parts.append(extra_tail)
    return b"".join(parts)


def _populate_minimal_stage(stage: Path) -> None:
    req_text = [
        "README_OpenSR.txt",
        "OptiScaler/plugins/opensr-amd.asi",
        "opensr-amd/lang/English.txt",
        "opensr-amd/lang/zh-CN.txt",
        "opensr-amd/lang/ja.txt",
        "opensr-amd/lang/ko.txt",
        "opensr-amd/lang/pt-BR.txt",
        "opensr-amd/lang/fonts/README.txt",
        "opensr-amd/lang/fonts/Noto-CJK-LICENSE.txt",
        "opensr-amd/OpenSR_LICENSE.txt",
        "opensr-amd/OpenSR_NOTICE.txt",
        "opensr-amd/OpenSR_MIT-PERMISSION.md",
        "opensr-amd/OpenSR_THIRD_PARTY.md",
        "opensr-amd/shaders-gfx11/rdna3.txt",
    ]
    for rel in req_text:
        p = stage / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"placeholder:{rel}\n", encoding="utf-8")

    compat_p = stage / "opensr-amd/compat.json"
    compat_p.parent.mkdir(parents=True, exist_ok=True)
    compat_p.write_text('{"component": "opensr", "layoutSchema": 1}\n', encoding="utf-8")

    rdna4_names = [
        "osr_pack.spv",
        "hl_output_p_v.spv",
        "rrl_downx_op_v.spv",
        "rrl_post3_b0x_tv.spv",
        "blk_enc0.spv",
        "osr_ingest.spv",
        "hl_input_tv.spv",
        "k_expo_v.spv",
    ]
    for idx, name in enumerate(rdna4_names, start=10):
        spv = _make_spv(bound=idx)
        for sub in ("opensr-amd/shaders", "opensr-amd/shaders/radv"):
            p = stage / sub / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(spv)

    gfx11_files = [
        "opensr-amd/shaders-gfx11/osr_pack.spv",
        "opensr-amd/shaders-gfx11/hl_output_p_v.spv",
        "opensr-amd/shaders-gfx11/rrl_downx_op_v.spv",
        "opensr-amd/shaders-gfx11/radv/blk_enc0.spv",
    ]
    for idx, rel in enumerate(gfx11_files, start=100):
        p = stage / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(_make_spv(bound=idx))


def _find_built_gfx11_dir() -> Path | None:
    env_dir = os.environ.get("OPENSR_GFX11_SPV_DIR")
    if env_dir:
        p = Path(env_dir)
        if p.is_dir() and any(p.rglob("*.spv")):
            return p
    candidates: list[Path] = []
    direct = REPO_ROOT / "shaders-gfx11"
    if direct.is_dir() and any(direct.rglob("*.spv")):
        candidates.append(direct)
    build_root = REPO_ROOT / "build"
    if build_root.is_dir():
        for p in build_root.glob("*/stage/opensr-amd/shaders-gfx11"):
            if p.is_dir() and any(p.rglob("*.spv")):
                candidates.append(p)
    if not candidates:
        return None
    candidates.sort(key=lambda d: d.stat().st_mtime, reverse=True)
    return candidates[0]


class Gfx11BinaryGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stage_script, cls.zip_script = _extract_audit_scripts()
        cls.stage_scan = staticmethod(_load_scanner_from_script(cls.stage_script))
        cls.zip_scan = staticmethod(_load_scanner_from_script(cls.zip_script))

    def _scanners(self):
        return (("stage", self.stage_scan), ("zip", self.zip_scan))

    def test_build_asi_preserves_fp8_mix_check_and_filename_guards(self):
        text = BUILD_ASI_SH.read_text(encoding="utf-8")
        self.assertIn('tools/fp8_mix_check.py "$stage/opensr-amd/shaders"', text)
        self.assertIn('tools/fp8_mix_check.py "$stage/opensr-amd/shaders-gfx11"', text)
        self.assertIn('b"SPV_EXT_float8"', self.stage_script)
        self.assertIn('b"SPV_EXT_shader_float8"', self.stage_script)
        self.assertIn('b"SPV_EXT_float8"', self.zip_script)
        self.assertIn('b"SPV_EXT_shader_float8"', self.zip_script)

    def test_synthetic_clean_spv_passes(self):
        clean = _make_spv(
            extensions=("SPV_KHR_cooperative_matrix", "SPV_KHR_storage_buffer_storage_class"),
            capabilities=(1, 9, 4433),
            float_widths=(16, 32),
        )
        for label, scan in self._scanners():
            self.assertEqual(scan(clean), [], f"{label} scanner rejected clean SPV")

    def test_negative_spv_ext_float8_token_and_opextension_fail(self):
        for ext_name in ("SPV_EXT_float8", "SPV_EXT_shader_float8"):
            poisoned_valid_spv = _make_spv(extensions=(ext_name,))
            poisoned_raw_blob = b"NOT_SPIRV_" + ext_name.encode("ascii") + b"\x00"
            for label, scan in self._scanners():
                hits_valid = scan(poisoned_valid_spv)
                self.assertTrue(hits_valid, f"{label} scanner missed {ext_name} OpExtension")
                self.assertTrue(
                    any(ext_name in h for h in hits_valid),
                    f"{label} scanner did not report {ext_name}: {hits_valid}",
                )
                hits_raw = scan(poisoned_raw_blob)
                self.assertTrue(hits_raw, f"{label} scanner missed raw {ext_name} bytes")
                self.assertTrue(
                    any(ext_name in h for h in hits_raw),
                    f"{label} scanner did not report raw {ext_name}: {hits_raw}",
                )

    def test_negative_float8_capabilities_and_type_fail(self):
        cases = (
            ("Float8EXT capability", _make_spv(capabilities=(1, 4212))),
            ("Float8CooperativeMatrixEXT capability", _make_spv(capabilities=(1, 4213))),
            ("OpTypeFloat width=8", _make_spv(float_widths=(8, 16, 32))),
        )
        for desc, payload in cases:
            for label, scan in self._scanners():
                hits = scan(payload)
                self.assertTrue(hits, f"{label} scanner missed {desc}")

    def test_stage_and_zip_audits_end_to_end_clean_and_negative(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stage = root / "stage"
            zip_path = root / "pkg.zip"
            sha_path = root / "pkg.zip.sha256"
            _populate_minimal_stage(stage)

            r_stage = subprocess.run(
                [sys.executable, "-", str(stage), "0", "1"],
                input=self.stage_script,
                cwd=REPO_ROOT,
                text=True,
                capture_output=True,
            )
            self.assertEqual(r_stage.returncode, 0, r_stage.stdout + r_stage.stderr)
            self.assertIn("0 FP8/SPV_EXT_float8 leaks", r_stage.stdout)

            r_zip = subprocess.run(
                [sys.executable, "-", str(stage), str(zip_path), str(sha_path), "1", "0"],
                input=self.zip_script,
                cwd=REPO_ROOT,
                text=True,
                capture_output=True,
            )
            self.assertEqual(r_zip.returncode, 0, r_zip.stdout + r_zip.stderr)
            self.assertIn("0 FP8/SPV_EXT_float8 leaks", r_zip.stdout)

            # Negative 1: top-level shaders-gfx11 SPV poisoned with SPV_EXT_float8
            top_target = stage / "opensr-amd/shaders-gfx11/osr_pack.spv"
            orig_top = top_target.read_bytes()
            top_target.write_bytes(_make_spv(bound=201, extensions=("SPV_EXT_float8",)))
            r_bad_stage = subprocess.run(
                [sys.executable, "-", str(stage), "0", "1"],
                input=self.stage_script,
                cwd=REPO_ROOT,
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(r_bad_stage.returncode, 0)
            self.assertIn("SPV_EXT_float8", r_bad_stage.stderr)
            r_bad_zip = subprocess.run(
                [sys.executable, "-", str(stage), str(zip_path), str(sha_path), "1", "0"],
                input=self.zip_script,
                cwd=REPO_ROOT,
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(r_bad_zip.returncode, 0)
            self.assertIn("SPV_EXT_float8", r_bad_zip.stderr)
            top_target.write_bytes(orig_top)

            # Negative 2: recursive radv/ SPV poisoned with SPV_EXT_shader_float8
            radv_target = stage / "opensr-amd/shaders-gfx11/radv/blk_enc0.spv"
            orig_radv = radv_target.read_bytes()
            radv_target.write_bytes(_make_spv(bound=202, extensions=("SPV_EXT_shader_float8",)))
            r_bad_stage2 = subprocess.run(
                [sys.executable, "-", str(stage), "0", "1"],
                input=self.stage_script,
                cwd=REPO_ROOT,
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(r_bad_stage2.returncode, 0)
            self.assertIn("SPV_EXT_shader_float8", r_bad_stage2.stderr)
            self.assertIn("radv/blk_enc0.spv", r_bad_stage2.stderr)
            r_bad_zip2 = subprocess.run(
                [sys.executable, "-", str(stage), str(zip_path), str(sha_path), "1", "0"],
                input=self.zip_script,
                cwd=REPO_ROOT,
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(r_bad_zip2.returncode, 0)
            self.assertIn("SPV_EXT_shader_float8", r_bad_zip2.stderr)
            self.assertIn("radv/blk_enc0.spv", r_bad_zip2.stderr)
            radv_target.write_bytes(orig_radv)

            # Negative 3: filename guard still catches f8/tlay names in both audits
            bad_name = stage / "opensr-amd/shaders-gfx11/radv/synthetic_f8.spv"
            bad_name.write_bytes(_make_spv(bound=203))
            r_bad_name_stage = subprocess.run(
                [sys.executable, "-", str(stage), "0", "1"],
                input=self.stage_script,
                cwd=REPO_ROOT,
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(r_bad_name_stage.returncode, 0)
            r_bad_name_zip = subprocess.run(
                [sys.executable, "-", str(stage), str(zip_path), str(sha_path), "1", "0"],
                input=self.zip_script,
                cwd=REPO_ROOT,
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(r_bad_name_zip.returncode, 0)
            bad_name.unlink()

            # Negative 4: forbidden weight / delta artifacts (.osrf8 / .osrf8diff) rejected by both audits
            for rel_bad in ("opensr-amd/quality.osrf8", "opensr-amd/patches/quality.osrf8diff"):
                bad_w = stage / rel_bad
                bad_w.parent.mkdir(parents=True, exist_ok=True)
                bad_w.write_bytes(b"synthetic")
                r_w_stage = subprocess.run(
                    [sys.executable, "-", str(stage), "0", "1"],
                    input=self.stage_script,
                    cwd=REPO_ROOT,
                    text=True,
                    capture_output=True,
                )
                self.assertNotEqual(r_w_stage.returncode, 0, f"stage audit failed to reject {rel_bad}")
                r_w_zip = subprocess.run(
                    [sys.executable, "-", str(stage), str(zip_path), str(sha_path), "1", "0"],
                    input=self.zip_script,
                    cwd=REPO_ROOT,
                    text=True,
                    capture_output=True,
                )
                self.assertNotEqual(r_w_zip.returncode, 0, f"zip audit failed to reject {rel_bad}")
                bad_w.unlink()

    def test_real_shaders_gfx11_zero_float8_leakage_when_present(self):
        gfx11_dir = _find_built_gfx11_dir()
        if gfx11_dir is None:
            self.skipTest("no built shaders-gfx11 directory present")
        spvs = sorted(gfx11_dir.rglob("*.spv"))
        self.assertGreater(len(spvs), 0)
        top = [p for p in spvs if p.parent == gfx11_dir]
        radv = [p for p in spvs if p.parent == gfx11_dir / "radv"]
        self.assertGreater(len(top), 0, "expected top-level shaders-gfx11/*.spv")
        self.assertGreater(len(radv), 0, "expected shaders-gfx11/radv/*.spv")
        leaks = []
        for p in spvs:
            data = p.read_bytes()
            for label, scan in self._scanners():
                hits = scan(data)
                if hits:
                    leaks.append(f"[{label}] {p.relative_to(gfx11_dir).as_posix()}: {hits}")
        self.assertEqual(leaks, [], f"Found FP8/SPV_EXT_float8 leaks in {gfx11_dir}: {leaks[:5]}")

        # Positive control: if sibling RDNA4 FP8 SPV exists, confirm the guard flags it.
        rdna4_fp8 = gfx11_dir.parent / "shaders/rrl_blk64_0f8.spv"
        if rdna4_fp8.is_file():
            fp8_bytes = rdna4_fp8.read_bytes()
            for label, scan in self._scanners():
                hits = scan(fp8_bytes)
                self.assertTrue(hits, f"{label} scanner failed to flag real RDNA4 FP8 SPV {rdna4_fp8}")

    def test_build_shaders_excludes_fp8_head_upfuse_on_gfx11_only(self):
        sys.path.insert(0, str((REPO_ROOT / "asi/build").resolve()))
        try:
            import build_shaders
        finally:
            sys.path.pop(0)
        gpu_sh = REPO_ROOT / "gpu/shaders"
        rt_sh = REPO_ROOT / "runtime/shaders"
        gfx11_names = {rel for rel, *_ in build_shaders.collect_specs(gpu_sh, rt_sh, gfx11=True, build_radv=True)}
        rdna4_names = {rel for rel, *_ in build_shaders.collect_specs(gpu_sh, rt_sh, gfx11=False, build_radv=True)}
        self.assertNotIn("rrl_head1u.spv", gfx11_names)
        self.assertNotIn("rrl_head1ux.spv", gfx11_names)
        self.assertIn("rrl_head1.spv", gfx11_names)
        self.assertIn("rrl_head1u.spv", rdna4_names)
        self.assertIn("rrl_head1ux.spv", rdna4_names)
        self.assertEqual(len(rdna4_names), 742)
        self.assertEqual(len(gfx11_names), 291)
        self.assertFalse(any("_w64" in n for n in gfx11_names))


if __name__ == "__main__":
    unittest.main()
