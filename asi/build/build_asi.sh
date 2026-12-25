#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Builds standalone opensr-amd.asi (OptiScaler Plugin API v3 provider + embedded OpenSR runtime) via MinGW-w64.
# Adapted from OpenRR (asi/build/build_asi.sh).
# Usage: bash asi/build/build_asi.sh [build_dir]
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."

out=$(realpath -m -- "${1:-build/asi}")
stage="$out/stage"
if [[ "${OPENSR_CLEAN_STAGE:-0}" == "1" ]]; then
    rm -rf -- "$stage"
fi
mkdir -p -- "$out" "$stage/OptiScaler/plugins" "$stage/opensr-amd/shaders" "$stage/opensr-amd/shaders/aco" "$stage/opensr-amd/lang/fonts"

jobs=${OPENSR_BUILD_JOBS:-$(nproc 2>/dev/null || echo 4)}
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

minhook="asi/third_party/minhook"
vk_inc="asi/third_party/vulkan/include"

common_cxx=(-std=c++20 -O2 -fno-strict-aliasing -DNDEBUG
            -DOPENSR_BUILD_STAMP="\"$stamp\""
            -DOPENSR_STATIC -DOPENSR_VK_LAZY
            -I"$vk_inc" -Iruntime/include -Iruntime/src -Iasi/src -Iasi/build -I"$minhook/include")

echo "[1/4] Compiling OpenSR runtime, ASI plugin, and MinHook (jobs=$jobs)..."
pool_run "$cxx" "${common_cxx[@]}" -c asi/src/osr_asi_main.cpp -o "$out/osr_asi_main.o"
pool_run "$cxx" "${common_cxx[@]}" -c asi/src/osr_opti_plugin.cpp -o "$out/osr_opti_plugin.o"
pool_run "$cxx" "${common_cxx[@]}" -c runtime/src/runtime.cpp -o "$out/rt_runtime.o"
pool_run "$cxx" "${common_cxx[@]}" -c runtime/src/model_k.cpp -o "$out/rt_model_k.o"
pool_run "$cxx" "${common_cxx[@]}" -c runtime/src/model_rrl.cpp -o "$out/rt_model_rrl.o"
pool_run "$cxx" "${common_cxx[@]}" -c runtime/src/d3d12.cpp -o "$out/rt_d3d12.o"
pool_run "$cxx" "${common_cxx[@]}" -c runtime/src/vkc.cpp -o "$out/rt_vkc.o"
pool_run "$cxx" "${common_cxx[@]}" -c runtime/src/vkexec.cpp -o "$out/rt_vkexec.o"
pool_run "$cxx" "${common_cxx[@]}" -c runtime/src/vk_host.cpp -o "$out/rt_vk_host.o"
pool_run "$cxx" "${common_cxx[@]}" -c runtime/src/split.cpp -o "$out/rt_split.o"
pool_run "$cxx" "${common_cxx[@]}" -c runtime/src/weights.cpp -o "$out/rt_weights.o"
pool_run "$cxx" "${common_cxx[@]}" -c runtime/src/weights_rrl.cpp -o "$out/rt_weights_rrl.o"
pool_run "$cxx" "${common_cxx[@]}" -c runtime/src/dll_find.cpp -o "$out/rt_dll_find.o"
pool_run "$cc" -O2 -I"$minhook/include" -I"$minhook/src" -c "$minhook/src/hook.c" -o "$out/mh_hook.o"
pool_run "$cc" -O2 -I"$minhook/include" -I"$minhook/src" -c "$minhook/src/trampoline.c" -o "$out/mh_trampoline.o"
pool_run "$cc" -O2 -I"$minhook/include" -I"$minhook/src" -c "$minhook/src/buffer.c" -o "$out/mh_buffer.o"
pool_run "$cc" -O2 -I"$minhook/include" -I"$minhook/src" -c "$minhook/src/hde/hde64.c" -o "$out/mh_hde.o"
if [[ -f asi/test/test_opensr_units.cpp ]]; then
    pool_run "$cxx" "${common_cxx[@]}" -c asi/test/test_opensr_units.cpp -o "$out/test_opensr_units.o"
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
      "$out/rt_vkc.o" "$out/rt_vkexec.o" "$out/rt_vk_host.o" "$out/rt_split.o"
      "$out/rt_weights.o" "$out/rt_weights_rrl.o" "$out/rt_dll_find.o"
      "$out/mh_hook.o" "$out/mh_trampoline.o" "$out/mh_buffer.o" "$out/mh_hde.o")

ldflags=(-ld3d12 -ldxgi -lole32 -lshell32 -luuid -lbcrypt -lversion -lgdi32 -ladvapi32 -lcfgmgr32 -static -static-libgcc -static-libstdc++)

cat > "$out/opensr.def" << 'EOF'
LIBRARY "opensr-amd.asi"
EXPORTS
    InitializeASI
    OptiPluginInit
    OsrGetApi
EOF

echo "[2/4] Generating Vulkan lazy loader..."
count=$(bash asi/build/vulkan_lazy.sh "$out" "$cxx" -shared "${objs[@]}" "${ldflags[@]}" | grep -o '[0-9]*$')

echo "[3/4] Linking opensr-amd.asi & tests..."
"$cxx" -shared -o "$stage/OptiScaler/plugins/opensr-amd.asi" "$out/opensr.def" \
    "${objs[@]}" "$out/vulkan_lazy_s.o" "$out/vulkan_lazy_c.o" "${ldflags[@]}"
rm -f "$out/opensr-amd.debug"
"$objcopy" --only-keep-debug "$stage/OptiScaler/plugins/opensr-amd.asi" "$out/opensr-amd.debug"
"$strip" --strip-unneeded "$stage/OptiScaler/plugins/opensr-amd.asi"
"$objcopy" --add-gnu-debuglink="$out/opensr-amd.debug" "$stage/OptiScaler/plugins/opensr-amd.asi"

if [[ -f "$out/test_opensr_units.o" ]]; then
    test_objs=("$out/test_opensr_units.o"
               "$out/rt_runtime.o" "$out/rt_model_k.o" "$out/rt_model_rrl.o" "$out/rt_d3d12.o"
               "$out/rt_vkc.o" "$out/rt_vkexec.o" "$out/rt_vk_host.o" "$out/rt_split.o"
               "$out/rt_weights.o" "$out/rt_weights_rrl.o" "$out/rt_dll_find.o")
    mkdir -p -- "$out/test_vk_lazy"
    bash asi/build/vulkan_lazy.sh "$out/test_vk_lazy" "$cxx" -std=c++20 -O2 "${test_objs[@]}" "${ldflags[@]}" >/dev/null
    "$cxx" -std=c++20 -O2 "${test_objs[@]}" "$out/test_vk_lazy/vulkan_lazy_s.o" "$out/test_vk_lazy/vulkan_lazy_c.o" \
        "${ldflags[@]}" -o "$out/test_opensr_units.exe"
fi
if [[ -f "$out/test_optiscaler_harness.o" ]]; then
    "$cxx" -std=c++20 -O2 "$out/test_optiscaler_harness.o" \
        -ld3d12 -ldxgi -lole32 -lshell32 -static -static-libgcc -static-libstdc++ \
        -o "$out/test_optiscaler_harness.exe"
fi
if [[ -f "$out/test_stage_b.o" ]]; then
    sb_objs=("$out/test_stage_b.o"
             "$out/rt_runtime.o" "$out/rt_model_k.o" "$out/rt_model_rrl.o" "$out/rt_d3d12.o"
             "$out/rt_vkc.o" "$out/rt_vkexec.o" "$out/rt_vk_host.o" "$out/rt_split.o"
             "$out/rt_weights.o" "$out/rt_weights_rrl.o" "$out/rt_dll_find.o")
    mkdir -p -- "$out/test_vk_lazy"
    bash asi/build/vulkan_lazy.sh "$out/test_vk_lazy" "$cxx" -std=c++20 -O2 "${sb_objs[@]}" "${ldflags[@]}" >/dev/null
    "$cxx" -std=c++20 -O2 "${sb_objs[@]}" "$out/test_vk_lazy/vulkan_lazy_s.o" "$out/test_vk_lazy/vulkan_lazy_c.o" \
        "${ldflags[@]}" -o "$out/test_stage_b.exe"
fi

echo "[4/4] Compiling SPIR-V shaders & staging self-contained package..."
python3 asi/build/build_shaders.py "$glslang" . "$stage/opensr-amd/shaders" --jobs "$jobs" --prune
python3 -I tools/fp8_mix_check.py "$stage/opensr-amd/shaders" "$stage/opensr-amd/shaders/radv"
mkdir -p -- "$stage/opensr-amd/shaders/aco"
cp -- runtime/aco/aco.txt "$stage/opensr-amd/shaders/aco/aco.txt"
if [[ "${OPENSR_BUILD_GFX11:-1}" == "1" ]]; then
    python3 asi/build/build_shaders.py "$glslang" . "$stage/opensr-amd/shaders-gfx11" --gfx11 --jobs "$jobs" --prune
    python3 -I tools/fp8_mix_check.py "$stage/opensr-amd/shaders-gfx11" "$stage/opensr-amd/shaders-gfx11/radv"
    mkdir -p -- "$stage/opensr-amd/shaders-gfx11/aco"
    cp -- runtime/aco/aco.txt "$stage/opensr-amd/shaders-gfx11/aco/aco.txt"
fi
build_rdna2=${OPENSR_BUILD_RDNA2:-auto}
spirv_opt=${OPENSR_SPIRV_OPT:-$(command -v spirv-opt || true)}
if [[ "$build_rdna2" == "auto" ]]; then
    [[ -n "$spirv_opt" ]] && build_rdna2=1 || build_rdna2=0
fi
if [[ "$build_rdna2" == "1" ]]; then
    [[ -n "$spirv_opt" ]] || { echo "FATAL: OPENSR_BUILD_RDNA2=1 requires spirv-opt" >&2; exit 1; }
    python3 asi/build/build_shaders.py "$glslang" . "$stage/opensr-amd/shaders-gfx103" --rdna2 --spirv-opt "$spirv_opt" --jobs "$jobs" --prune
    python3 -I tools/fp8_mix_check.py "$stage/opensr-amd/shaders-gfx103" "$stage/opensr-amd/shaders-gfx103/radv"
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

# Post-stage completeness checks for RDNA4 + RDNA3 + RDNA2 + RADV + OPACK + i18n + legal assets
for req in \
    "$stage/README_OpenSR.txt" \
    "$stage/opensr-amd/shaders/osr_pack.spv" \
    "$stage/opensr-amd/shaders/hl_output_p_v.spv" \
    "$stage/opensr-amd/shaders/rrl_downx_op_v.spv" \
    "$stage/opensr-amd/shaders/rrl_post3_b0x_tv.spv" \
    "$stage/opensr-amd/shaders/radv/blk_enc0.spv" \
    "$stage/opensr-amd/shaders/aco/aco.txt" \
    "$stage/opensr-amd/lang/English.txt" \
    "$stage/opensr-amd/lang/zh-CN.txt" \
    "$stage/opensr-amd/lang/ja.txt" \
    "$stage/opensr-amd/lang/ko.txt" \
    "$stage/opensr-amd/lang/pt-BR.txt" \
    "$stage/opensr-amd/lang/fonts/README.txt" \
    "$stage/opensr-amd/lang/fonts/Noto-CJK-LICENSE.txt" \
    "$stage/opensr-amd/OpenSR_LICENSE.txt" \
    "$stage/opensr-amd/OpenSR_NOTICE.txt" \
    "$stage/opensr-amd/OpenSR_MIT-PERMISSION.md" \
    "$stage/opensr-amd/OpenSR_THIRD_PARTY.md"; do
    if [[ ! -s "$req" ]]; then
        echo "FATAL: missing required staged asset: $req" >&2
        exit 1
    fi
done
if [[ "${OPENSR_BUILD_GFX11:-1}" == "1" ]]; then
    for req in \
        "$stage/opensr-amd/shaders-gfx11/rdna3.txt" \
        "$stage/opensr-amd/shaders-gfx11/osr_pack.spv" \
        "$stage/opensr-amd/shaders-gfx11/hl_output_p_v.spv" \
        "$stage/opensr-amd/shaders-gfx11/rrl_downx_op_v.spv" \
        "$stage/opensr-amd/shaders-gfx11/radv/blk_enc0.spv" \
        "$stage/opensr-amd/shaders-gfx11/aco/aco.txt"; do
        if [[ ! -s "$req" ]]; then
            echo "FATAL: missing required RDNA3 staged asset: $req" >&2
            exit 1
        fi
    done
fi
if [[ "$build_rdna2" == "1" ]]; then
    for req in \
        "$stage/opensr-amd/shaders-gfx103/rdna2.txt" \
        "$stage/opensr-amd/shaders-gfx103/osr_pack.spv" \
        "$stage/opensr-amd/shaders-gfx103/blk_enc0_l.spv" \
        "$stage/opensr-amd/shaders-gfx103/radv/blk_enc0_l.spv"; do
        if [[ ! -s "$req" ]]; then
            echo "FATAL: missing required RDNA2 staged asset: $req" >&2
            exit 1
        fi
    done
fi

asi_bin="$stage/OptiScaler/plugins/opensr-amd.asi"
imports=$("$objdump" -p "$asi_bin" | grep 'DLL Name' | awk '{print $3}' | tr '\n' ' ')
export_count=$("$objdump" -p "$asi_bin" | grep -Ec '[[:space:]](InitializeASI|OptiPluginInit|OsrGetApi)$')
echo "Built $asi_bin ($(stat -c %s "$asi_bin") bytes, $count Vulkan entry points resolved lazily)"
echo "Exports: $export_count  Imports: $imports"
if [[ "$export_count" -ne 3 ]]; then
    echo "FATAL: expected InitializeASI, OptiPluginInit, OsrGetApi exports (found $export_count)" >&2
    exit 1
fi
if echo "$imports" | grep -iqE '(vulkan-1|OpenSrRuntime)'; then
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
            pkg_name="OpenSR-v0.1.4-${stamp}-OptiScaler"
        fi
    fi
    mkdir -p -- dist
    zip_path="dist/${pkg_name}.zip"
    sha_path="dist/${pkg_name}.zip.sha256"
    python3 - "$stage" "$zip_path" "$sha_path" "${OPENSR_BUILD_GFX11:-1}" <<'PY'
import hashlib, pathlib, sys, zipfile

stage = pathlib.Path(sys.argv[1])
zip_path = pathlib.Path(sys.argv[2])
sha_path = pathlib.Path(sys.argv[3])
build_gfx11 = sys.argv[4] == "1"

files = sorted(p for p in stage.rglob("*") if p.is_file())
forbidden_tokens = ("nvngx", ".dll", ".exe", ".debug", ".pdb", ".bin", ".lib")
bad = [p.relative_to(stage).as_posix() for p in files if any(tok in p.name.lower() for tok in forbidden_tokens)]
if bad:
    raise SystemExit(f"FATAL: forbidden files in stage before zipping: {bad}")

with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
    for p in files:
        zf.write(p, p.relative_to(stage).as_posix())

with zipfile.ZipFile(zip_path, "r") as zf:
    names = zf.namelist()
    rdna4_spv = [n for n in names if n.startswith("opensr-amd/shaders/") and n.endswith(".spv")]
    rdna3_spv = [n for n in names if n.startswith("opensr-amd/shaders-gfx11/") and n.endswith(".spv")]
    assert len(rdna4_spv) > 0, "no RDNA4 SPVs in package"
    if build_gfx11:
        assert len(rdna3_spv) > 0, "no RDNA3 SPVs in package"

digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
sha_path.write_text(f"{digest}  {zip_path.name}\n", encoding="utf-8")
print(f"Packaged {zip_path} ({zip_path.stat().st_size} bytes, {len(files)} files, RDNA4={len(rdna4_spv)} SPVs, RDNA3={len(rdna3_spv)} SPVs)")
print(f"SHA-256: {digest} -> {sha_path}")
PY
fi
