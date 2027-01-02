#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Builds standalone opensr-amd.asi (OptiScaler Plugin API v3 provider + embedded OpenSR runtime) via MinGW-w64
# and offline Mesa 26.3.3 ACO RDNA4 records (gfx1201 + gfx1200).
# Usage: bash asi/build/build_asi.sh [build_dir]
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."

out=$(realpath -m -- "${1:-build/asi}")
stage="$out/stage"
if [[ "${OPENSR_CLEAN_STAGE:-0}" == "1" ]]; then
    rm -rf -- "$stage"
fi
rm -rf -- "$stage/opensr-amd/shaders/aco" "$stage/opensr-amd/shaders-gfx11/aco"
mkdir -p -- "$out" "$stage/OptiScaler/plugins" "$stage/opensr-amd/shaders" "$stage/opensr-amd/lang/fonts"

jobs=${OPENSR_BUILD_JOBS:-$(nproc 2>/dev/null || echo 4)}
if ! [[ "$jobs" =~ ^[1-9][0-9]*$ ]]; then
    echo "invalid OPENSR_BUILD_JOBS: $jobs" >&2
    exit 1
fi
export OPENSR_BUILD_JOBS="$jobs"

cxx=${OPENSR_MINGW:-x86_64-w64-mingw32-g++}
cc=${OPENSR_MINGW_CC:-x86_64-w64-mingw32-gcc}
objdump=${OPENSR_OBJDUMP:-$(command -v x86_64-w64-mingw32-objdump || command -v objdump)}
objcopy=${OPENSR_OBJCOPY:-$(command -v x86_64-w64-mingw32-objcopy || command -v objcopy)}
strip=${OPENSR_STRIP:-$(command -v x86_64-w64-mingw32-strip || command -v strip)}
glslang=${OPENSR_GLSLANG:-$(command -v glslangValidator || command -v glslang)}

command -v "$cxx" >/dev/null || { echo "missing mingw cross compiler ($cxx)" >&2; exit 1; }
[[ -n "$glslang" ]] || { echo "missing glslangValidator / glslang" >&2; exit 1; }

stamp=${OPENSR_STAMP:-$(git rev-parse --short HEAD 2>/dev/null || echo dev)}

pool_pids=()
pool_failed=0
pool_cleanup() {
    local p
    for p in "${pool_pids[@]}"; do kill "$p" 2>/dev/null || true; done
    wait "${pool_pids[@]}" 2>/dev/null || true
}
trap pool_cleanup INT TERM
pool_reap_one() {
    local rc=0 done_pid=""
    if (( BASH_VERSINFO[0] > 5 || (BASH_VERSINFO[0] == 5 && BASH_VERSINFO[1] >= 1) )); then
        wait -n -p done_pid -- "${pool_pids[@]}" || rc=$?
        local next=() p
        for p in "${pool_pids[@]}"; do [[ "$p" == "$done_pid" ]] || next+=("$p"); done
        pool_pids=(${next[@]+"${next[@]}"})
    else
        wait "${pool_pids[0]}" || rc=$?
        unset 'pool_pids[0]'
        pool_pids=(${pool_pids[@]+"${pool_pids[@]}"})
    fi
    (( rc == 0 )) || pool_failed=1
}
pool_run() {
    (( pool_failed == 0 )) || return 0
    while (( ${#pool_pids[@]} >= jobs )); do
        pool_reap_one
        (( pool_failed == 0 )) || return 0
    done
    "$@" &
    pool_pids+=($!)
}
pool_wait() {
    while (( ${#pool_pids[@]} > 0 )); do pool_reap_one; done
    if (( pool_failed != 0 )); then pool_failed=0; return 1; fi
    return 0
}

build_aco=${OPENSR_BUILD_ACO:-1}
if [[ "$build_aco" != "0" && "$build_aco" != "1" ]]; then
    echo "FATAL: invalid OPENSR_BUILD_ACO='$build_aco' (expected 1 or 0)" >&2
    exit 1
fi

minhook="asi/third_party/minhook"
vk_inc="asi/third_party/vulkan/include"

common_cxx=(-std=c++20 -O2 -fno-strict-aliasing -DNDEBUG
            -DOPENSR_BUILD_STAMP="\"$stamp\""
            -DOPENSR_STATIC -DOPENSR_VK_LAZY
            -I"$vk_inc" -Iruntime/include -Iruntime/src -Iasi/src -Iasi/build -I"$minhook/include")
if [[ "$build_aco" == "1" ]]; then
    common_cxx+=(-DOPENSR_PURE_ACO=1)
fi

echo "[1/4] Compiling OpenSR runtime, ASI plugin, and MinHook (jobs=$jobs)..."
pool_run "$cxx" "${common_cxx[@]}" -c asi/src/osr_asi_main.cpp -o "$out/osr_asi_main.o"
pool_run "$cxx" "${common_cxx[@]}" -c asi/src/osr_opti_plugin.cpp -o "$out/osr_opti_plugin.o"
pool_run "$cxx" "${common_cxx[@]}" -c runtime/src/runtime.cpp -o "$out/rt_runtime.o"
pool_run "$cxx" "${common_cxx[@]}" -c runtime/src/model_k.cpp -o "$out/rt_model_k.o"
pool_run "$cxx" "${common_cxx[@]}" -c runtime/src/model_rrl.cpp -o "$out/rt_model_rrl.o"
pool_run "$cxx" "${common_cxx[@]}" -c runtime/src/d3d12.cpp -o "$out/rt_d3d12.o"
pool_run "$cxx" "${common_cxx[@]}" -DOPENSR_TEST_HOOKS=1 -c runtime/src/d3d12.cpp -o "$out/rt_d3d12_test.o"
pool_run "$cxx" "${common_cxx[@]}" -c runtime/src/vkc.cpp -o "$out/rt_vkc.o"
pool_run "$cxx" "${common_cxx[@]}" -c runtime/src/vkexec.cpp -o "$out/rt_vkexec.o"
pool_run "$cxx" "${common_cxx[@]}" -c runtime/src/vk_host.cpp -o "$out/rt_vk_host.o"
pool_run "$cxx" "${common_cxx[@]}" -c runtime/src/vk_twin.cpp -o "$out/rt_vk_twin.o"
pool_run "$cxx" "${common_cxx[@]}" -c runtime/src/split.cpp -o "$out/rt_split.o"
pool_run "$cxx" "${common_cxx[@]}" -c runtime/src/weights.cpp -o "$out/rt_weights.o"
pool_run "$cxx" "${common_cxx[@]}" -c runtime/src/weights_rrl.cpp -o "$out/rt_weights_rrl.o"
pool_run "$cxx" "${common_cxx[@]}" -c runtime/src/dll_find.cpp -o "$out/rt_dll_find.o"
pool_run "$cc" -O2 -I"$minhook/include" -I"$minhook/src" -c "$minhook/src/hook.c" -o "$out/mh_hook.o"
pool_run "$cc" -O2 -I"$minhook/include" -I"$minhook/src" -c "$minhook/src/trampoline.c" -o "$out/mh_trampoline.o"
pool_run "$cc" -O2 -I"$minhook/include" -I"$minhook/src" -c "$minhook/src/buffer.c" -o "$out/mh_buffer.o"
pool_run "$cc" -O2 -I"$minhook/include" -I"$minhook/src" -c "$minhook/src/hde/hde64.c" -o "$out/mh_hde.o"
if [[ -f asi/test/test_opensr_units.cpp ]]; then
    pool_run "$cxx" "${common_cxx[@]}" -DOPENSR_TEST_HOOKS=1 -c asi/test/test_opensr_units.cpp -o "$out/test_opensr_units.o"
fi
if [[ -f asi/test/test_optiscaler_harness.cpp ]]; then
    pool_run "$cxx" "${common_cxx[@]}" -c asi/test/test_optiscaler_harness.cpp -o "$out/test_optiscaler_harness.o"
fi
if [[ -f asi/test/test_stage_b.cpp ]]; then
    pool_run "$cxx" "${common_cxx[@]}" -c asi/test/test_stage_b.cpp -o "$out/test_stage_b.o"
fi
pool_wait

objs=("$out/osr_asi_main.o" "$out/osr_opti_plugin.o"
      "$out/rt_runtime.o" "$out/rt_model_k.o" "$out/rt_model_rrl.o" "$out/rt_d3d12.o"
      "$out/rt_vkc.o" "$out/rt_vkexec.o" "$out/rt_vk_host.o" "$out/rt_vk_twin.o" "$out/rt_split.o"
      "$out/rt_weights.o" "$out/rt_weights_rrl.o" "$out/rt_dll_find.o"
      "$out/mh_hook.o" "$out/mh_trampoline.o" "$out/mh_buffer.o" "$out/mh_hde.o")

asi_ldflags=(-lole32 -lshell32 -luuid -lbcrypt -lversion -lgdi32 -ladvapi32 -lcfgmgr32 -static -static-libgcc -static-libstdc++)
test_ldflags=(-ld3d12 -ldxgi "${asi_ldflags[@]}")

cat > "$out/opensr.def" << 'EOF'
LIBRARY "opensr-amd.asi"
EXPORTS
    InitializeASI
    OptiPluginInit
    OsrGetApi
EOF

echo "[2/4] Generating Vulkan lazy loader..."
count=$(bash asi/build/vulkan_lazy.sh "$out" "$cxx" -shared "${objs[@]}" "${asi_ldflags[@]}" | grep -o '[0-9]*$')

echo "[3/4] Linking opensr-amd.asi & tests..."
"$cxx" -shared -o "$stage/OptiScaler/plugins/opensr-amd.asi" "$out/opensr.def" \
    "${objs[@]}" "$out/vulkan_lazy_s.o" "$out/vulkan_lazy_c.o" "${asi_ldflags[@]}"
rm -f "$out/opensr-amd.debug"
"$objcopy" --only-keep-debug "$stage/OptiScaler/plugins/opensr-amd.asi" "$out/opensr-amd.debug"
"$strip" --strip-unneeded "$stage/OptiScaler/plugins/opensr-amd.asi"
"$objcopy" --add-gnu-debuglink="$out/opensr-amd.debug" "$stage/OptiScaler/plugins/opensr-amd.asi"

if [[ -f "$out/test_opensr_units.o" ]]; then
    test_objs=("$out/test_opensr_units.o"
               "$out/rt_runtime.o" "$out/rt_model_k.o" "$out/rt_model_rrl.o" "$out/rt_d3d12_test.o"
               "$out/rt_vkc.o" "$out/rt_vkexec.o" "$out/rt_vk_host.o" "$out/rt_vk_twin.o" "$out/rt_split.o"
               "$out/rt_weights.o" "$out/rt_weights_rrl.o" "$out/rt_dll_find.o")
    mkdir -p -- "$out/test_vk_lazy"
    bash asi/build/vulkan_lazy.sh "$out/test_vk_lazy" "$cxx" -std=c++20 -O2 "${test_objs[@]}" "${test_ldflags[@]}" >/dev/null
    "$cxx" -std=c++20 -O2 "${test_objs[@]}" "$out/test_vk_lazy/vulkan_lazy_s.o" "$out/test_vk_lazy/vulkan_lazy_c.o" \
        "${test_ldflags[@]}" -o "$out/test_opensr_units.exe"
fi
if [[ -f "$out/test_optiscaler_harness.o" ]]; then
    "$cxx" -std=c++20 -O2 "$out/test_optiscaler_harness.o" \
        -ld3d12 -ldxgi -lole32 -lshell32 -static -static-libgcc -static-libstdc++ \
        -o "$out/test_optiscaler_harness.exe"
fi
if [[ -f "$out/test_stage_b.o" ]]; then
    sb_objs=("$out/test_stage_b.o"
             "$out/rt_runtime.o" "$out/rt_model_k.o" "$out/rt_model_rrl.o" "$out/rt_d3d12.o"
             "$out/rt_vkc.o" "$out/rt_vkexec.o" "$out/rt_vk_host.o" "$out/rt_vk_twin.o" "$out/rt_split.o"
             "$out/rt_weights.o" "$out/rt_weights_rrl.o" "$out/rt_dll_find.o")
    mkdir -p -- "$out/test_vk_lazy"
    bash asi/build/vulkan_lazy.sh "$out/test_vk_lazy" "$cxx" -std=c++20 -O2 "${sb_objs[@]}" "${test_ldflags[@]}" >/dev/null
    "$cxx" -std=c++20 -O2 "${sb_objs[@]}" "$out/test_vk_lazy/vulkan_lazy_s.o" "$out/test_vk_lazy/vulkan_lazy_c.o" \
        "${test_ldflags[@]}" -o "$out/test_stage_b.exe"
fi

echo "[4/4] Compiling SPIR-V shaders, offline ACO records & staging package..."
python3 asi/build/build_shaders.py "$glslang" . "$stage/opensr-amd/shaders" --jobs "$jobs" --prune
python3 -I tools/fp8_mix_check.py "$stage/opensr-amd/shaders" "$stage/opensr-amd/shaders/radv"
if [[ "${OPENSR_BUILD_GFX11:-1}" == "1" ]]; then
    python3 asi/build/build_shaders.py "$glslang" . "$stage/opensr-amd/shaders-gfx11" --gfx11 --jobs "$jobs" --prune
    python3 -I tools/fp8_mix_check.py "$stage/opensr-amd/shaders-gfx11" "$stage/opensr-amd/shaders-gfx11/radv"
fi

# Offline RDNA4 Pure-ACO capture (Mesa 26.3.3 drm-shim, CPU-only, both gfx1201 and gfx1200).
if [[ "$build_aco" == "1" ]]; then
    bash asi/build/mesa/build_capture_263.sh
    tools=build/aco-tools
    for aco_target in gfx1201 gfx1200; do
        python3 asi/build/build_aco_records.py \
            "$stage/opensr-amd/shaders" \
            --toolchain "$tools/toolchain.json" \
            --capture "$tools/osr_aco_capture" \
            --out "$stage/opensr-amd/aco" \
            --target "$aco_target" \
            --capture-dir "$out/aco-capture-$aco_target" \
            --jobs "$jobs"
    done
else
    rm -rf -- "$stage/opensr-amd/aco"
fi

python3 asi/build/make_lang.py "$stage/opensr-amd/lang/English.txt" asi/src/osr_opti_plugin.cpp
cp -- asi/lang/zh-CN.txt asi/lang/ja.txt asi/lang/ko.txt asi/lang/pt-BR.txt "$stage/opensr-amd/lang/"
cp -- asi/lang/fonts/README.txt asi/lang/fonts/Noto-CJK-LICENSE.txt "$stage/opensr-amd/lang/fonts/"
shopt -s nullglob
local_fonts=(asi/lang/fonts/*.ttf)
shopt -u nullglob
if (( ${#local_fonts[@]} > 0 )); then
    cp -- "${local_fonts[@]}" "$stage/opensr-amd/lang/fonts/"
elif [[ -n "${OPENSR_CJK_FONT_DIR:-}" && -f "${OPENSR_CJK_FONT_DIR}/NotoSansCJKsc-Regular.ttf" ]]; then
    cp -- "${OPENSR_CJK_FONT_DIR}/NotoSansCJKsc-Regular.ttf" "$stage/opensr-amd/lang/fonts/"
fi
cp -- LICENSE "$stage/opensr-amd/OpenSR_LICENSE.txt"
cp -- NOTICE "$stage/opensr-amd/OpenSR_NOTICE.txt"
cp -- MIT-PERMISSION.md "$stage/opensr-amd/OpenSR_MIT-PERMISSION.md"
cp -- THIRD_PARTY.md "$stage/opensr-amd/OpenSR_THIRD_PARTY.md"
cp -- asi/package/README_OpenSR.txt "$stage/README_OpenSR.txt"
if [[ "$build_aco" == "1" ]]; then
    cat > "$stage/opensr-amd/compat.json" <<'EOF'
{
  "component": "opensr",
  "layoutSchema": 2,
  "acoTargets": ["gfx1201", "gfx1200"]
}
EOF
else
    cat > "$stage/opensr-amd/compat.json" <<'EOF'
{
  "component": "opensr",
  "layoutSchema": 1
}
EOF
fi

# Post-stage completeness & integrity audit (RDNA4 + ACO 1:1 coverage + RDNA3 + i18n + legal + release hygiene)
python3 - "$stage" "$build_aco" "${OPENSR_BUILD_GFX11:-1}" <<'PY'
import hashlib, json, pathlib, struct, sys
sys.path.insert(0, str(pathlib.Path("asi/build").resolve()))
import build_aco_records as bar

FORBIDDEN_GFX11_SPV_TOKENS = (b"SPV_EXT_float8", b"SPV_EXT_shader_float8")
SPIRV_MAGIC = 0x07230203
OP_EXTENSION = 10
OP_CAPABILITY = 17
OP_TYPE_FLOAT = 22
CAP_FLOAT8_EXT = 4212
CAP_FLOAT8_COOPMAT_EXT = 4213

def scan_gfx11_spv_bytes(data: bytes) -> list[str]:
    reasons: list[str] = []
    for tok in FORBIDDEN_GFX11_SPV_TOKENS:
        if tok in data:
            reasons.append(f"forbidden extension token {tok.decode('ascii')}")
    if len(data) < 20 or (len(data) % 4) != 0:
        reasons.append(f"invalid SPIR-V byte length ({len(data)})")
        return reasons
    magic = struct.unpack_from("<I", data, 0)[0]
    if magic != SPIRV_MAGIC:
        reasons.append(f"invalid SPIR-V magic (0x{magic:08x})")
        return reasons
    words = struct.unpack(f"<{len(data) // 4}I", data)
    i = 5
    while i < len(words):
        wc = words[i] >> 16
        op = words[i] & 0xFFFF
        if wc == 0 or i + wc > len(words):
            reasons.append(f"truncated SPIR-V instruction at word {i}")
            break
        if op == OP_EXTENSION and wc >= 2:
            raw = struct.pack(f"<{wc - 1}I", *words[i + 1 : i + wc]).split(b"\x00", 1)[0]
            if b"float8" in raw.lower():
                msg = f"OpExtension {raw.decode('utf-8', errors='replace')}"
                if msg not in reasons:
                    reasons.append(msg)
        elif op == OP_CAPABILITY and wc >= 2 and words[i + 1] in (CAP_FLOAT8_EXT, CAP_FLOAT8_COOPMAT_EXT):
            cap_name = "Float8EXT" if words[i + 1] == CAP_FLOAT8_EXT else "Float8CooperativeMatrixEXT"
            msg = f"OpCapability {cap_name} ({words[i + 1]})"
            if msg not in reasons:
                reasons.append(msg)
        elif op == OP_TYPE_FLOAT and wc >= 3 and words[i + 2] == 8:
            msg = "OpTypeFloat width=8"
            if msg not in reasons:
                reasons.append(msg)
        i += wc
    return reasons

stage = pathlib.Path(sys.argv[1])
build_aco = sys.argv[2] == "1"
build_gfx11 = sys.argv[3] == "1"

required = [
    "README_OpenSR.txt",
    "OptiScaler/plugins/opensr-amd.asi",
    "opensr-amd/shaders/osr_pack.spv",
    "opensr-amd/shaders/hl_output_p_v.spv",
    "opensr-amd/shaders/rrl_downx_op_v.spv",
    "opensr-amd/shaders/rrl_post3_b0x_tv.spv",
    "opensr-amd/shaders/radv/blk_enc0.spv",
    "opensr-amd/shaders/radv/osr_ingest.spv",
    "opensr-amd/shaders/radv/hl_input_tv.spv",
    "opensr-amd/shaders/radv/k_expo_v.spv",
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
    "opensr-amd/compat.json",
]
if build_gfx11:
    required += [
        "opensr-amd/shaders-gfx11/rdna3.txt",
        "opensr-amd/shaders-gfx11/osr_pack.spv",
        "opensr-amd/shaders-gfx11/hl_output_p_v.spv",
        "opensr-amd/shaders-gfx11/rrl_downx_op_v.spv",
        "opensr-amd/shaders-gfx11/radv/blk_enc0.spv",
    ]
for rel in required:
    p = stage / rel
    if not p.is_file() or p.stat().st_size == 0:
        raise SystemExit(f"FATAL: missing required staged asset: {p}")

compat_doc = json.loads((stage / "opensr-amd/compat.json").read_text(encoding="utf-8"))
expected_schema = 2 if build_aco else 1
if compat_doc.get("component") != "opensr" or compat_doc.get("layoutSchema") != expected_schema:
    raise SystemExit(f"FATAL: unexpected compat.json metadata: {compat_doc} (expected layoutSchema={expected_schema})")
if build_aco and compat_doc.get("acoTargets") != ["gfx1201", "gfx1200"]:
    raise SystemExit(f"FATAL: unexpected compat.json acoTargets: {compat_doc.get('acoTargets')}")

# Reject forbidden files / leaked test-only env strings
files = sorted(p for p in stage.rglob("*") if p.is_file())
forbidden_tokens = ("nvngx", ".dll", ".exe", ".debug", ".pdb", ".bin", ".lib", ".log", ".tmp", ".bak", ".pyc", ".safetensors", ".onrw", ".osrf8")
bad = [p.relative_to(stage).as_posix() for p in files if any(tok in p.name.lower() for tok in forbidden_tokens)]
if bad:
    raise SystemExit(f"FATAL: forbidden files in stage: {bad}")

asi_bytes = (stage / "OptiScaler/plugins/opensr-amd.asi").read_bytes()
for tok in (b"OSR_ACO_DIR", b"OSR_ACO_TARGET", b"ONR_ACO_DIR", b"ONR_ACO_TARGET"):
    if tok in asi_bytes:
        raise SystemExit(f"FATAL: test-only env hook {tok.decode()} leaked into production opensr-amd.asi")

# RDNA4 shaders & radv/ 1:1 parity
rdna4_dir = stage / "opensr-amd/shaders"
rdna4_spvs = sorted(rdna4_dir.glob("*.spv"))
rdna4_radv = sorted((rdna4_dir / "radv").glob("*.spv"))
if {p.name for p in rdna4_spvs} != {p.name for p in rdna4_radv}:
    raise SystemExit(f"FATAL: RDNA4 shaders/ ({len(rdna4_spvs)}) vs radv/ ({len(rdna4_radv)}) filename mismatch")
spv_hashes = {f"{bar.fnv(p.read_bytes()):016x}": p.name for p in rdna4_spvs}
if len(spv_hashes) != len(rdna4_spvs):
    raise SystemExit("FATAL: duplicate FNV-64 hash among RDNA4 SPVs")

gfx11_spvs = []
if build_gfx11:
    gfx11_dir = stage / "opensr-amd/shaders-gfx11"
    gfx11_spvs = sorted(gfx11_dir.rglob("*.spv"))
    if not gfx11_spvs:
        raise SystemExit(f"FATAL: no RDNA3 SPVs found under {gfx11_dir}")
    bad_gfx11 = [p.relative_to(gfx11_dir).as_posix() for p in gfx11_spvs if "f8" in p.name.lower() or "tlay" in p.name.lower()]
    if bad_gfx11:
        raise SystemExit(f"FATAL: RDNA3 shaders-gfx11/ unexpectedly contains FP8/tlay SPVs: {bad_gfx11[:5]}")
    bad_gfx11_bin = []
    for p in gfx11_spvs:
        hits = scan_gfx11_spv_bytes(p.read_bytes())
        if hits:
            bad_gfx11_bin.append(f"{p.relative_to(gfx11_dir).as_posix()}: {', '.join(hits)}")
    if bad_gfx11_bin:
        raise SystemExit(f"FATAL: RDNA3 shaders-gfx11/ binary FP8/SPV_EXT_float8 leakage in {len(bad_gfx11_bin)} SPV(s): {bad_gfx11_bin[:5]}")

gfx11_note = f", {len(gfx11_spvs)} RDNA3 SPVs (0 FP8/SPV_EXT_float8 leaks)" if build_gfx11 else ""
if build_aco:
    aco_root = stage / "opensr-amd/aco"
    actual_targets = sorted(p.name for p in aco_root.iterdir() if p.is_dir())
    if actual_targets != ["gfx1200", "gfx1201"]:
        raise SystemExit(f"FATAL: unexpected ACO target directories: {actual_targets}")
    for target in ("gfx1201", "gfx1200"):
        tdir = aco_root / target
        if not bar._is_consistent_package(tdir, target):
            raise SystemExit(f"FATAL: inconsistent ACO package in {tdir}")
        m = json.loads((tdir / "manifest.json").read_text(encoding="utf-8"))
        rec_keys = set(m["records"].keys())
        if rec_keys != set(spv_hashes.keys()):
            missing = sorted(set(spv_hashes.keys()) - rec_keys)
            extra = sorted(rec_keys - set(spv_hashes.keys()))
            raise SystemExit(f"FATAL: ACO 1:1 coverage mismatch for {target}: missing={missing[:5]}, extra={extra[:5]}")
        expected_files = {"manifest.json", "manifest.msgpack"} | {f"{k}.osra" for k in spv_hashes}
        actual_files = {p.name for p in tdir.iterdir()}
        if actual_files != expected_files:
            diff = sorted(actual_files ^ expected_files)
            raise SystemExit(f"FATAL: orphan or missing files in {tdir}: {diff[:10]}")
    print(f"[stage-audit] OK: {len(rdna4_spvs)} RDNA4 SPVs <-> 1:1 ACO records (gfx1201 + gfx1200), 0 orphans, 0 missing{gfx11_note}")
else:
    print(f"[stage-audit] OK (OPENSR_BUILD_ACO=0): {len(rdna4_spvs)} RDNA4 SPVs{gfx11_note}")
PY

asi_bin="$stage/OptiScaler/plugins/opensr-amd.asi"
imports_lines=$(LC_ALL=C "$objdump" -p "$asi_bin" | awk '/DLL Name:/ { print $3 }')
imports=${imports_lines//$'\n'/ }
export_count=$(LC_ALL=C "$objdump" -p "$asi_bin" | grep -Ec '[[:space:]](InitializeASI|OptiPluginInit|OsrGetApi)$')
echo "Built $asi_bin ($(stat -c %s "$asi_bin") bytes, $count Vulkan entry points resolved lazily)"
echo "Exports: $export_count  Imports: $imports"
if [[ "$export_count" -ne 3 ]]; then
    echo "FATAL: expected InitializeASI, OptiPluginInit, OsrGetApi exports (found $export_count)" >&2
    exit 1
fi
if [[ -z "$imports_lines" ]]; then
    echo "FATAL: failed to parse PE imports from $asi_bin" >&2
    exit 1
fi
if grep -Eix '(d3d12|d3d12core|dxgi|dxcore|vulkan-1|winevulkan|amdvlk64|OpenSrRuntime)\.dll' <<< "$imports_lines" >&2; then
    echo "FATAL: forbidden static import detected in opensr-amd.asi: $imports" >&2
    exit 1
fi

sign_pe=${OPENSR_SIGN:-auto}
case "$sign_pe" in
    1)
        python3 asi/build/sign_pe.py "$stage"
        ;;
    auto)
        if command -v openssl >/dev/null 2>&1 && command -v osslsigncode >/dev/null 2>&1; then
            python3 asi/build/sign_pe.py "$stage"
        else
            echo "Skipping self-signing (openssl or osslsigncode not found; set OPENSR_SIGN=1 to require it)"
        fi
        ;;
    0)
        echo "Skipping self-signing (OPENSR_SIGN=0)"
        ;;
    *)
        echo "FATAL: invalid OPENSR_SIGN='$sign_pe' (expected auto, 1, or 0)" >&2
        exit 1
        ;;
esac

if [[ "${OPENSR_PACKAGE_ZIP:-0}" == "1" ]]; then
    pkg_name="${OPENSR_PACKAGE_NAME:-}"
    if [[ -z "$pkg_name" ]]; then
        exact_tag=$(git describe --tags --exact-match HEAD 2>/dev/null || true)
        if [[ -z "$exact_tag" && "${GITHUB_REF_TYPE:-}" == "tag" && "${GITHUB_REF_NAME:-}" == v* ]]; then
            exact_tag="$GITHUB_REF_NAME"
        fi
        if [[ "$exact_tag" == v* ]]; then
            pkg_name="OpenSR-${exact_tag}-OptiScaler"
        else
            pkg_name="OpenSR-v0.1.8-preview-${stamp}-OptiScaler"
        fi
    fi
    mkdir -p -- dist
    zip_path="dist/${pkg_name}.zip"
    sha_path="dist/${pkg_name}.zip.sha256"
    python3 - "$stage" "$zip_path" "$sha_path" "${OPENSR_BUILD_GFX11:-1}" "$build_aco" <<'PY'
import hashlib, json, pathlib, struct, sys, zipfile
sys.path.insert(0, str(pathlib.Path("asi/build").resolve()))
import build_aco_records as bar

FORBIDDEN_GFX11_SPV_TOKENS = (b"SPV_EXT_float8", b"SPV_EXT_shader_float8")
SPIRV_MAGIC = 0x07230203
OP_EXTENSION = 10
OP_CAPABILITY = 17
OP_TYPE_FLOAT = 22
CAP_FLOAT8_EXT = 4212
CAP_FLOAT8_COOPMAT_EXT = 4213

def scan_gfx11_spv_bytes(data: bytes) -> list[str]:
    reasons: list[str] = []
    for tok in FORBIDDEN_GFX11_SPV_TOKENS:
        if tok in data:
            reasons.append(f"forbidden extension token {tok.decode('ascii')}")
    if len(data) < 20 or (len(data) % 4) != 0:
        reasons.append(f"invalid SPIR-V byte length ({len(data)})")
        return reasons
    magic = struct.unpack_from("<I", data, 0)[0]
    if magic != SPIRV_MAGIC:
        reasons.append(f"invalid SPIR-V magic (0x{magic:08x})")
        return reasons
    words = struct.unpack(f"<{len(data) // 4}I", data)
    i = 5
    while i < len(words):
        wc = words[i] >> 16
        op = words[i] & 0xFFFF
        if wc == 0 or i + wc > len(words):
            reasons.append(f"truncated SPIR-V instruction at word {i}")
            break
        if op == OP_EXTENSION and wc >= 2:
            raw = struct.pack(f"<{wc - 1}I", *words[i + 1 : i + wc]).split(b"\x00", 1)[0]
            if b"float8" in raw.lower():
                msg = f"OpExtension {raw.decode('utf-8', errors='replace')}"
                if msg not in reasons:
                    reasons.append(msg)
        elif op == OP_CAPABILITY and wc >= 2 and words[i + 1] in (CAP_FLOAT8_EXT, CAP_FLOAT8_COOPMAT_EXT):
            cap_name = "Float8EXT" if words[i + 1] == CAP_FLOAT8_EXT else "Float8CooperativeMatrixEXT"
            msg = f"OpCapability {cap_name} ({words[i + 1]})"
            if msg not in reasons:
                reasons.append(msg)
        elif op == OP_TYPE_FLOAT and wc >= 3 and words[i + 2] == 8:
            msg = "OpTypeFloat width=8"
            if msg not in reasons:
                reasons.append(msg)
        i += wc
    return reasons

stage = pathlib.Path(sys.argv[1])
zip_path = pathlib.Path(sys.argv[2])
sha_path = pathlib.Path(sys.argv[3])
build_gfx11 = sys.argv[4] == "1"
build_aco = sys.argv[5] == "1"

files = sorted(p for p in stage.rglob("*") if p.is_file())
forbidden_tokens = ("nvngx", ".dll", ".exe", ".debug", ".pdb", ".bin", ".lib", ".log", ".tmp", ".bak", ".pyc", ".safetensors", ".onrw", ".osrf8")
bad = [p.relative_to(stage).as_posix() for p in files if any(tok in p.name.lower() for tok in forbidden_tokens)]
if bad:
    raise SystemExit(f"FATAL: forbidden files in stage before zipping: {bad}")

with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
    for p in files:
        zf.write(p, p.relative_to(stage).as_posix())

with zipfile.ZipFile(zip_path, "r") as zf:
    names = zf.namelist()
    top_rdna4 = [n for n in names if n.startswith("opensr-amd/shaders/") and n.count("/") == 2 and n.endswith(".spv")]
    radv_rdna4 = [n for n in names if n.startswith("opensr-amd/shaders/radv/") and n.endswith(".spv")]
    rdna3_spv = [n for n in names if n.startswith("opensr-amd/shaders-gfx11/") and n.endswith(".spv")]
    assert len(top_rdna4) > 0, "no RDNA4 SPVs in package"
    assert len(top_rdna4) == len(radv_rdna4), f"RDNA4 top ({len(top_rdna4)}) != radv ({len(radv_rdna4)})"
    if build_gfx11:
        assert len(rdna3_spv) > 0, "no RDNA3 SPVs in package"
        assert "opensr-amd/shaders-gfx11/rdna3.txt" in names, "missing RDNA3 rdna3.txt"
        bad_gfx11_names = [n for n in rdna3_spv if "f8" in pathlib.PurePosixPath(n).name.lower() or "tlay" in pathlib.PurePosixPath(n).name.lower()]
        if bad_gfx11_names:
            raise SystemExit(f"FATAL: zip RDNA3 shaders-gfx11/ unexpectedly contains FP8/tlay SPVs: {bad_gfx11_names[:5]}")
        bad_gfx11_bin = []
        for n in sorted(rdna3_spv):
            hits = scan_gfx11_spv_bytes(zf.read(n))
            if hits:
                bad_gfx11_bin.append(f"{n}: {', '.join(hits)}")
        if bad_gfx11_bin:
            raise SystemExit(f"FATAL: zip RDNA3 shaders-gfx11/ binary FP8/SPV_EXT_float8 leakage in {len(bad_gfx11_bin)} SPV(s): {bad_gfx11_bin[:5]}")
    assert "opensr-amd/compat.json" in names, "missing opensr-amd/compat.json in package"
    compat_zip = json.loads(zf.read("opensr-amd/compat.json").decode("utf-8"))
    expected_schema = 2 if build_aco else 1
    assert compat_zip.get("component") == "opensr" and compat_zip.get("layoutSchema") == expected_schema, (
        f"zip compat.json mismatch: {compat_zip} (expected layoutSchema={expected_schema})"
    )
    if build_aco:
        assert compat_zip.get("acoTargets") == ["gfx1201", "gfx1200"], f"zip compat.json acoTargets mismatch: {compat_zip}"
    if build_aco:
        spv_hashes = {f"{bar.fnv(zf.read(n)):016x}" for n in top_rdna4}
        for target in ("gfx1201", "gfx1200"):
            pref = f"opensr-amd/aco/{target}/"
            osras = [n for n in names if n.startswith(pref) and n.endswith(".osra")]
            assert f"{pref}manifest.json" in names and f"{pref}manifest.msgpack" in names, f"missing manifest for {target}"
            m = json.loads(zf.read(f"{pref}manifest.json").decode("utf-8"))
            assert m.get("failures") == [], f"ACO failures in {target}"
            assert set(m["records"].keys()) == spv_hashes, f"zip ACO manifest hash mismatch for {target}"
            expected_osras = {f"{pref}{k}.osra" for k in spv_hashes}
            assert set(osras) == expected_osras, f"zip ACO .osra orphan/missing mismatch for {target}"
            others = [n for n in names if n.startswith(pref) and n not in expected_osras and n not in (f"{pref}manifest.json", f"{pref}manifest.msgpack")]
            assert not others, f"unexpected files in {pref}: {others}"

digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
sha_path.write_text(f"{digest}  {zip_path.name}\n", encoding="utf-8")
aco_note = f", ACO={len(top_rdna4)}x2" if build_aco else ""
rdna3_note = f", RDNA3={len(rdna3_spv)} SPVs (0 FP8/SPV_EXT_float8 leaks)" if build_gfx11 else f", RDNA3={len(rdna3_spv)} SPVs"
print(f"Packaged {zip_path} ({zip_path.stat().st_size} bytes, {len(files)} files, RDNA4={len(top_rdna4)} SPVs{aco_note}{rdna3_note})")
print(f"SHA-256: {digest} -> {sha_path}")
PY
fi
