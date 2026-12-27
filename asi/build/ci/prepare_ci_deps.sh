#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Bootstraps external build dependencies (Mesa 26.3.3 tarball/source, libdrm_amdgpu >= 2.4.133,
# and optional NotoSansCJKsc-Regular.ttf) for clean GitHub Actions / Linux builds without mutating git sources.
set -euo pipefail
cd -- "$(dirname -- "$0")/../../.."

CI_CACHE_DIR="${OPENSR_CI_CACHE_DIR:-$HOME/.cache/opensr-ci}"
MESA_WORK="${OPENSR_MESA_263_WORK:-${OPENRR_MESA_263_WORK:-$HOME/work/mesa-26.3.3}}"
MESA_SOURCE="${OPENSR_MESA_263_SOURCE:-${OPENRR_MESA_263_SOURCE:-$MESA_WORK/mesa-26.3.3}}"
MESA_TARBALL="${OPENSR_MESA_263_TARBALL:-$CI_CACHE_DIR/mesa-26.3.3.tar.xz}"
MESA_SHA256="36d5dd6f96244ceb3ab27e93cd20da63c8c57800151d032955d4d7adc81df025"

MESA_DEPS_PREFIX="${OPENSR_MESA_DEPS_PREFIX:-${OPENRR_MESA_DEPS_PREFIX:-$HOME/src/mesa-deps}}"
LIBDRM_VER="2.4.134"
LIBDRM_COMMIT="e984d448b8b17aab853369e6c203e53719f46de1"
LIBDRM_SHA256="ac5e74d157830eb8bee44c6a6bf3ad49774ef0dd2a72bdad74a8f20308b52a95"

CJK_SHA256="${OPENSR_CJK_FONT_SHA256:-}"
if [[ -n "${OPENSR_CJK_FONT_URL:-}" && ! "$CJK_SHA256" =~ ^[0-9a-fA-F]{64}$ ]]; then
    echo "FATAL: OPENSR_CJK_FONT_URL requires OPENSR_CJK_FONT_SHA256 (64 hexadecimal characters)" >&2
    exit 1
fi
CJK_SHA256="${CJK_SHA256,,}"

jobs="${OPENSR_BUILD_JOBS:-$(nproc 2>/dev/null || echo 8)}"
if ! [[ "$jobs" =~ ^[1-9][0-9]*$ ]]; then
    echo "invalid OPENSR_BUILD_JOBS: $jobs" >&2
    exit 1
fi

mkdir -p "$CI_CACHE_DIR" "$MESA_WORK"

verify_sha256() {
    local file="$1" expected="$2"
    [[ -f "$file" ]] || return 1
    local got
    got=$(sha256sum "$file" | awk '{print $1}')
    [[ "$got" == "$expected" ]]
}

# 1. Mesa 26.3.3 tarball & source (reuse existing local cache if present and hash-verified)
if ! verify_sha256 "$MESA_TARBALL" "$MESA_SHA256"; then
    if verify_sha256 "$HOME/.cache/openrr-ci/mesa-26.3.3.tar.xz" "$MESA_SHA256"; then
        echo "[ci-deps] Reusing verified local Mesa 26.3.3 tarball from ~/.cache/openrr-ci"
        ln -sf "$HOME/.cache/openrr-ci/mesa-26.3.3.tar.xz" "$MESA_TARBALL"
    else
        echo "[ci-deps] Downloading Mesa 26.3.3 tarball..."
        rm -f "$MESA_TARBALL.tmp"
        if ! curl -fsSL --retry 3 "https://archive.mesa3d.org/mesa-26.3.3.tar.xz" -o "$MESA_TARBALL.tmp"; then
            curl -fsSL --retry 3 "https://gitlab.freedesktop.org/mesa/mesa/-/releases/mesa-26.3.3/downloads/mesa-26.3.3.tar.xz" -o "$MESA_TARBALL.tmp"
        fi
        verify_sha256 "$MESA_TARBALL.tmp" "$MESA_SHA256" || {
            echo "FATAL: Mesa 26.3.3 tarball SHA-256 mismatch" >&2
            exit 1
        }
        mv "$MESA_TARBALL.tmp" "$MESA_TARBALL"
    fi
fi

if [[ ! -f "$MESA_SOURCE/VERSION" ]]; then
    echo "[ci-deps] Extracting Mesa 26.3.3 source to $MESA_SOURCE..."
    rm -rf "$MESA_SOURCE"
    mkdir -p "$MESA_SOURCE"
    tar -xJf "$MESA_TARBALL" -C "$MESA_SOURCE" --strip-components=1
fi

# 2. libdrm_amdgpu >= 2.4.133 under $MESA_DEPS_PREFIX
DRM_TARBALL="$CI_CACHE_DIR/libdrm-$LIBDRM_VER.tar.xz"
if [[ -f "$DRM_TARBALL" ]] && ! verify_sha256 "$DRM_TARBALL" "$LIBDRM_SHA256"; then
    echo "FATAL: Cached libdrm $LIBDRM_VER tarball SHA-256 mismatch" >&2
    exit 1
fi
if [[ ! -f "$MESA_DEPS_PREFIX/lib/x86_64-linux-gnu/pkgconfig/libdrm_amdgpu.pc" ]]; then
    echo "[ci-deps] Building libdrm $LIBDRM_VER into $MESA_DEPS_PREFIX..."
    DRM_WORK="$CI_CACHE_DIR/drm-src"
    DRM_BUILD="$CI_CACHE_DIR/drm-build"
    rm -rf "$DRM_WORK" "$DRM_BUILD"
    mkdir -p "$DRM_WORK"
    rm -f "$DRM_TARBALL.tmp"
    if [[ -f "$DRM_TARBALL" ]] || curl -fsSL --retry 3 "https://dri.freedesktop.org/libdrm/libdrm-$LIBDRM_VER.tar.xz" -o "$DRM_TARBALL.tmp" 2>/dev/null; then
        if [[ -f "$DRM_TARBALL.tmp" ]]; then
            verify_sha256 "$DRM_TARBALL.tmp" "$LIBDRM_SHA256" || {
                echo "FATAL: Downloaded libdrm $LIBDRM_VER tarball SHA-256 mismatch" >&2
                exit 1
            }
            mv "$DRM_TARBALL.tmp" "$DRM_TARBALL"
        fi
        tar -xJf "$DRM_TARBALL" -C "$DRM_WORK" --strip-components=1
    else
        rm -f "$DRM_TARBALL.tmp"
        git init -q "$DRM_WORK"
        git -C "$DRM_WORK" fetch --depth 1 https://gitlab.freedesktop.org/mesa/drm.git "$LIBDRM_COMMIT"
        git -C "$DRM_WORK" checkout -q FETCH_HEAD
    fi
    meson setup "$DRM_BUILD" "$DRM_WORK" \
        --prefix="$MESA_DEPS_PREFIX" \
        --libdir=lib/x86_64-linux-gnu \
        --buildtype=release \
        -Damdgpu=enabled -Dintel=disabled -Dradeon=disabled -Dnouveau=disabled \
        -Dudev=false -Dtests=false -Dcairo-tests=disabled -Dvalgrind=disabled
    ninja -C "$DRM_BUILD" -j "$jobs" install
    rm -rf "$DRM_WORK" "$DRM_BUILD"
fi

# 3. Optional CJK font (when OPENSR_CJK_FONT_URL is configured)
if [[ -n "${OPENSR_CJK_FONT_URL:-}" ]]; then
    FONT_OUT="asi/lang/fonts/NotoSansCJKsc-Regular.ttf"
    FONT_CACHE="$CI_CACHE_DIR/NotoSansCJKsc-Regular-$CJK_SHA256.ttf"
    if ! verify_sha256 "$FONT_CACHE" "$CJK_SHA256"; then
        echo "[ci-deps] Downloading CJK font from OPENSR_CJK_FONT_URL..."
        curl -fsSL --retry 3 "$OPENSR_CJK_FONT_URL" -o "$FONT_CACHE.tmp.$$"
        verify_sha256 "$FONT_CACHE.tmp.$$" "$CJK_SHA256" || {
            rm -f "$FONT_CACHE.tmp.$$"
            echo "FATAL: Downloaded CJK font SHA-256 mismatch" >&2
            exit 1
        }
        mv -f "$FONT_CACHE.tmp.$$" "$FONT_CACHE"
    fi
    mkdir -p "$(dirname -- "$FONT_OUT")"
    cp -- "$FONT_CACHE" "$FONT_OUT"
fi

echo "[ci-deps] Ready: MESA_TARBALL=$MESA_TARBALL MESA_DEPS=$MESA_DEPS_PREFIX"
