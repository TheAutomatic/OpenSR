#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Mesa 26.3.3-drirc offline ACO capture toolchain for OpenSR (RDNA4 gfx1201 + gfx1200).
# Ported from OtterRR asi/build/mesa/build_capture_263.sh with ONR_ACO_LDS_B128 support.
set -euo pipefail
cd -- "$(dirname -- "$0")/../../.."
repo=$PWD

work=${OPENSR_MESA_263_WORK:-${OPENRR_MESA_263_WORK:-$HOME/work/mesa-26.3.3}}
source=${OPENSR_MESA_263_SOURCE:-${OPENRR_MESA_263_SOURCE:-$work/mesa-26.3.3}}
build=$work/build
mesa_deps=${OPENSR_MESA_DEPS_PREFIX:-${OPENRR_MESA_DEPS_PREFIX:-$HOME/src/mesa-deps}}
tools=$repo/build/aco-tools
drirc_dir=$tools/drirc

resolve_tarball() {
    if [[ -n "${OPENSR_MESA_263_TARBALL:-}" ]]; then
        printf '%s' "$OPENSR_MESA_263_TARBALL"
        return
    fi
    if [[ -n "${OPENRR_MESA_263_TARBALL:-}" ]]; then
        printf '%s' "$OPENRR_MESA_263_TARBALL"
        return
    fi
    local cand
    for cand in \
        "${OPENSR_CI_CACHE_DIR:-$HOME/.cache/opensr-ci}/mesa-26.3.3.tar.xz" \
        "${OPENRR_CI_CACHE_DIR:-$HOME/.cache/openrr-ci}/mesa-26.3.3.tar.xz"; do
        if [[ -f "$cand" ]]; then
            printf '%s' "$cand"
            return
        fi
    done
    printf '%s' "${OPENSR_CI_CACHE_DIR:-$HOME/.cache/opensr-ci}/mesa-26.3.3.tar.xz"
}

tarball=$(resolve_tarball)
# mesa-26.3.3 release tag commit (gitlab.freedesktop.org/mesa/mesa, tag mesa-26.3.3)
pinned_commit=fdf425f62482414d8de33b623f2519819b5cb6a0
expected_tarball_sha256=36d5dd6f96244ceb3ab27e93cd20da63c8c57800151d032955d4d7adc81df025

[[ -d $source ]] || { echo "missing Mesa 26.3.3 source at $source (run asi/build/ci/prepare_ci_deps.sh)" >&2; exit 1; }
[[ -f $tarball ]] || { echo "missing Mesa 26.3.3 tarball at $tarball (run asi/build/ci/prepare_ci_deps.sh)" >&2; exit 1; }

jobs=${OPENSR_BUILD_JOBS:-$(nproc 2>/dev/null || echo 8)}
if ! [[ "$jobs" =~ ^[1-9][0-9]*$ ]]; then
    echo "invalid OPENSR_BUILD_JOBS: $jobs" >&2
    exit 1
fi

tmp_patch=""
cleanup() {
    rm -rf -- "${tmp_patch:-}"
}
trap cleanup EXIT

tarball_sha256=$(sha256sum "$tarball" | awk '{print $1}')
if [[ "$tarball_sha256" != "$expected_tarball_sha256" ]]; then
    echo "FATAL: Mesa 26.3.3 tarball SHA-256 mismatch: $tarball_sha256 != $expected_tarball_sha256" >&2
    exit 1
fi

patched=(
    src/amd/vulkan/radv_shader.c
    src/amd/vulkan/radv_descriptor_set.c
    src/amd/vulkan/nir/radv_nir_lower_cooperative_matrix.c
    src/amd/compiler/aco_assembler.cpp
    src/amd/compiler/aco_insert_waitcnt.cpp
    src/amd/compiler/aco_insert_fp_mode.cpp
    src/amd/compiler/aco_elf.cpp
    src/amd/compiler/aco_scheduler_ilp.cpp
    src/amd/compiler/aco_scheduler.cpp
    src/amd/compiler/aco_live_var_analysis.cpp
    src/amd/compiler/aco_interface.cpp
    src/amd/common/amdgpu_devices.c
    src/amd/common/ac_gpu_info.h
    src/amd/common/ac_gpu_info.c
    src/amd/vulkan/radv_device.c
    src/amd/common/nir/ac_nir.c
    src/amd/common/nir/ac_nir_lower_mem_access_bit_sizes.c
)

patched_source_paths=()
tar_members=()
for f in "${patched[@]}"; do
    patched_source_paths+=("$source/$f")
    tar_members+=("mesa-26.3.3/$f")
done

radv_so=$build/src/amd/vulkan/libvulkan_radeon.so
drm_shim=$build/src/amd/drm-shim/libamdgpu_noop_drm_shim.so
icd_json=$build/src/amd/vulkan/radeon_devenv_icd.x86_64.json
stamp_file=$work/.opensr-patched.sha256

verify_patched_markers() {
    local cmat_src=$source/src/amd/vulkan/nir/radv_nir_lower_cooperative_matrix.c
    grep -q ONR_ACO_SHARED_CMAT "$cmat_src" || { echo "FATAL: ONR_ACO_SHARED_CMAT missing after patching" >&2; exit 1; }
    grep -q elem_bytes "$cmat_src" || { echo "FATAL: elem_bytes missing after patching" >&2; exit 1; }
    grep -q ONR_ACO_CU_MODE "$source/src/amd/vulkan/radv_shader.c" || { echo "FATAL: ONR_ACO_CU_MODE missing after patching" >&2; exit 1; }
    grep -q ONR_ACO_WGP_MODE "$source/src/amd/vulkan/radv_shader.c" || { echo "FATAL: ONR_ACO_WGP_MODE missing after patching" >&2; exit 1; }
    grep -q nir_float_muladd_support_fuse "$source/src/amd/vulkan/radv_shader.c" || { echo "FATAL: nir_float_muladd_support_fuse missing after patching" >&2; exit 1; }
    grep -q ONR_ACO_SAMPLE_WAIT_ZERO "$source/src/amd/compiler/aco_insert_waitcnt.cpp" || { echo "FATAL: ONR_ACO_SAMPLE_WAIT_ZERO missing after patching" >&2; exit 1; }
    grep -q ONR_ACO_STICKY_FP16_OVFL "$source/src/amd/compiler/aco_insert_fp_mode.cpp" || { echo "FATAL: ONR_ACO_STICKY_FP16_OVFL missing after patching" >&2; exit 1; }
    grep -q '"gfx1200"' "$source/src/amd/common/amdgpu_devices.c" || { echo "FATAL: gfx1200 missing in amdgpu_devices.c" >&2; exit 1; }
    grep -q is_gfx1200 "$source/src/amd/compiler/aco_elf.cpp" || { echo "FATAL: is_gfx1200 missing in aco_elf.cpp" >&2; exit 1; }
    grep -q ONR_ACO_LDS_B128 "$source/src/amd/common/nir/ac_nir.c" || { echo "FATAL: ONR_ACO_LDS_B128 missing in ac_nir.c" >&2; exit 1; }
    grep -q ONR_ACO_LDS_B128 "$source/src/amd/common/nir/ac_nir_lower_mem_access_bit_sizes.c" || { echo "FATAL: ONR_ACO_LDS_B128 missing in ac_nir_lower_mem_access_bit_sizes.c" >&2; exit 1; }
    grep -q ONR_ACO_ILP_WINDOW "$source/src/amd/compiler/aco_scheduler_ilp.cpp" || { echo "FATAL: ONR_ACO_ILP_WINDOW missing in aco_scheduler_ilp.cpp" >&2; exit 1; }
    grep -q ONR_ACO_LDS_WINDOW "$source/src/amd/compiler/aco_scheduler.cpp" || { echo "FATAL: ONR_ACO_LDS_WINDOW missing in aco_scheduler.cpp" >&2; exit 1; }
    grep -q ONR_ACO_MIN_WAVES "$source/src/amd/compiler/aco_live_var_analysis.cpp" || { echo "FATAL: ONR_ACO_MIN_WAVES missing in aco_live_var_analysis.cpp" >&2; exit 1; }
    grep -q ONR_ACO_STORE_NT "$source/src/amd/compiler/aco_interface.cpp" || { echo "FATAL: ONR_ACO_STORE_NT missing in aco_interface.cpp" >&2; exit 1; }
    grep -q ONR_ACO_LOAD_TH "$source/src/amd/compiler/aco_interface.cpp" || { echo "FATAL: ONR_ACO_LOAD_TH missing in aco_interface.cpp" >&2; exit 1; }
}

all_mesa_inputs_exist() {
    [[ -e "$build/build.ninja" && -f "$radv_so" && -f "$drm_shim" && -f "$icd_json" ]] || return 1
    local p
    for p in "${patched_source_paths[@]}"; do
        [[ -f "$p" ]] || return 1
    done
    return 0
}

compute_mesa_stamp() {
    {
        printf '%s\n%s\n' "$pinned_commit" "$tarball_sha256"
        sha256sum \
            asi/build/mesa/prepare_capture.py \
            asi/build/mesa/prepare_global_address.py \
            asi/build/mesa/capture.patch \
            asi/build/mesa/global-address.patch \
            asi/build/mesa/w34b_wave3.patch \
            "${patched_source_paths[@]}" \
            "$radv_so" \
            "$drm_shim" \
            "$icd_json"
    } | sha256sum | awk '{print $1}'
}

if [[ -f "$stamp_file" ]] && all_mesa_inputs_exist && [[ "$(compute_mesa_stamp)" == "$(cat "$stamp_file")" ]]; then
    verify_patched_markers
    echo "[mesa-capture] Verified cached patched Mesa build ($stamp_file)"
else
    tmp_patch=$(mktemp -d)
    tar -xJf "$tarball" -C "$tmp_patch" --strip-components=1 "${tar_members[@]}"
    python3 asi/build/mesa/prepare_capture.py "$tmp_patch"
    python3 asi/build/mesa/prepare_global_address.py "$tmp_patch"
    git -C "$tmp_patch" apply "$repo/asi/build/mesa/w34b_wave3.patch"
    any_changed=0
    for f in "${patched[@]}"; do
        if [[ ! -f "$source/$f" ]] || ! cmp -s "$tmp_patch/$f" "$source/$f"; then
            mkdir -p "$(dirname -- "$source/$f")"
            cp -- "$tmp_patch/$f" "$source/$f"
            any_changed=1
        fi
    done
    rm -rf -- "$tmp_patch"
    tmp_patch=""
    verify_patched_markers

    # Reuse an already-built identical local Mesa tree without invoking ninja (keeps read-only safety).
    if (( any_changed == 0 )) && all_mesa_inputs_exist; then
        echo "[mesa-capture] Verified existing local patched Mesa build (0 files modified)"
    else
        export PKG_CONFIG_PATH="$mesa_deps/lib/x86_64-linux-gnu/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
        if [[ ! -e $build/build.ninja ]]; then
            meson setup "$build" "$source" --buildtype=release \
                -Dvulkan-drivers=amd -Dgallium-drivers= -Dtools=drm-shim \
                -Dplatforms= -Dglx=disabled -Dgbm=disabled -Degl=disabled -Dvideo-codecs=
        fi
        ninja -C "$build" -j "$jobs" src/amd/vulkan/libvulkan_radeon.so src/amd/drm-shim/libamdgpu_noop_drm_shim.so
        if [[ ! -f "$icd_json" ]]; then
            ninja -C "$build" -j "$jobs"
        fi
    fi

    compute_mesa_stamp > "$stamp_file.tmp.$$"
    mv -f "$stamp_file.tmp.$$" "$stamp_file"
fi

# drirc: suppress the compute-queue custom-border-color state SGPR (AC_UD_CS_STATE).
mkdir -p "$drirc_dir" "$tools"
printf '%s\n' '<driconf>' '    <device driver="radv">' \
    '        <option name="radv_enable_custom_border_on_compute_queue" value="true"/>' \
    '    </device>' '</driconf>' > "$drirc_dir/radv-custom-border.conf"

aco_capture_bin=$tools/osr_aco_capture
aco_stamp_file=$tools/.osr_aco_capture.sha256
compute_aco_capture_stamp() {
    {
        g++ --version | head -n 1
        sha256sum asi/build/osr_aco_capture.cpp "$aco_capture_bin"
    } | sha256sum | awk '{print $1}'
}

if [[ ! -x "$aco_capture_bin" || ! -f "$aco_stamp_file" ]] || [[ "$(compute_aco_capture_stamp)" != "$(cat "$aco_stamp_file")" ]]; then
    g++ -std=c++20 -O2 -Iasi/third_party/vulkan/include asi/build/osr_aco_capture.cpp -lvulkan -o "$aco_capture_bin.tmp.$$"
    mv -f "$aco_capture_bin.tmp.$$" "$aco_capture_bin"
    compute_aco_capture_stamp > "$aco_stamp_file.tmp.$$"
    mv -f "$aco_stamp_file.tmp.$$" "$aco_stamp_file"
fi

python3 - "$work" "$repo" "$tools" "$tarball_sha256" "$pinned_commit" "$drirc_dir" "$mesa_deps" <<'PY'
import hashlib, json, pathlib, sys
w, r, tools, tarball_sha256, pinned, drirc_dir, mesa_deps = sys.argv[1:8]
w, r, tools, drirc_dir, mesa_deps = map(pathlib.Path, (w, r, tools, drirc_dir, mesa_deps))
version = (w / "mesa-26.3.3/VERSION").read_text().strip()
icd = w / "build/src/amd/vulkan/radeon_devenv_icd.x86_64.json"
cfg = dict(
    mesa_commit=pinned,
    mesa_version=version,
    mesa_release="release-tag-commit",
    patch_version=7,
    pinned_commit=pinned,
    release_tag="mesa-26.3.3",
    tarball_sha256=tarball_sha256,
    icd=str(icd),
    shim=str(w / "build/src/amd/drm-shim/libamdgpu_noop_drm_shim.so"),
    library_path=str(mesa_deps / "lib/x86_64-linux-gnu"),
)
cfg["radv_sha256"] = hashlib.sha256((w / "build/src/amd/vulkan/libvulkan_radeon.so").read_bytes()).hexdigest()
cfg["patch_sha256"] = hashlib.sha256((r / "asi/build/mesa/capture.patch").read_bytes()).hexdigest()
cfg["cmat_address_patch_sha256"] = hashlib.sha256((r / "asi/build/mesa/global-address.patch").read_bytes()).hexdigest()
cfg["wave3_patch_sha256"] = hashlib.sha256((r / "asi/build/mesa/w34b_wave3.patch").read_bytes()).hexdigest()
cfg["cmat_address"] = "bounded-lane-byte-offset-v1-opt-in"
conf = drirc_dir / "radv-custom-border.conf"
cfg["drirc"] = {
    "radv_enable_custom_border_on_compute_queue": True,
    "purpose": "suppress AC_UD_CS_STATE user SGPR on sampler compute kernels (radv_shader_args.c radv_cs_needs_state_sgpr)",
    "conf_dir": str(drirc_dir.resolve()),
    "conf_sha256": hashlib.sha256(conf.read_bytes()).hexdigest(),
    "injection": "DRIRC_CONFIGDIR environment for osr_aco_capture",
}
(tools / "toolchain.json").write_text(json.dumps(cfg, indent=2) + "\n")
PY
echo "toolchain: $tools/toolchain.json"
