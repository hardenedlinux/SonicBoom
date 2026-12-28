#!/usr/bin/env bash

# Locale-independent output: numbers must parse/print identically everywhere.
export LC_ALL=C LANG=C
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
#
# package.sh — build the release packages for one SonicBoom version.
#
# Every release ships one tarball and one Ubuntu .deb per CUDA architecture
# variant, all built from this tree against the pinned MLIR/LLVM installation
# the main build/ already uses (MLIR/LLVM are never rebuilt here):
#
#   variant  CMAKE_CUDA_ARCHITECTURES   tarball suffix   deb package
#   sm86     86-real                    -sm86            sonicboom-sm86
#   sm89     89-real                    -sm89            sonicboom-sm89
#   sm120    120-real                   -sm120           sonicboom-sm120
#   all      86-real;89-real;120-real   -all             sonicboom
#   vulkan   (CUDA off, Vulkan on)      -vulkan          sonicboom-vulkan
#
# Each variant configures into <build-root>/<variant>, builds only the
# `sonicboom` target (no tests, no benchmarks), compiles the five sb-* CLI
# tools against that variant's libsonicboom.so, stages both packages, verifies
# them (RPATH, CUDA arch/PTX when CUDA is enabled, C ABI, package integrity,
# size) and then deletes its build tree, so peak disk usage stays bounded when
# the variants run one after another.
#
# CUDA is not bundled. The .deb Depends on the NVIDIA apt CUDA 13.0 runtime
# packages that provide libsonicboom.so's NEEDED SONAMEs; the tarball documents
# how to install the same packages from NVIDIA's apt repository.
# libsonicboom.so's RUNPATH names NVIDIA's standard install locations
# (/usr/local/cuda-13.0/...) as well as $ORIGIN, so the apt runtime is found
# without registering it in /etc/ld.so.conf.d.
#
# Usage:
#   tools/package.sh --version 0.1.0 --out DIR [--archs "sm86 sm89 sm120 all vulkan"]
#                    [--vulkan] [--jobs N] [--cuda PREFIX] [--build-root DIR]
#                    [--force] [--keep-build]
#
#   --version V     release version (required; must match project(VERSION)).
#                   A pre-release label VERSION-dev (e.g. 0.3.0-dev) is accepted
#                   for snapshot packages; the library itself still reports the
#                   checked-out project(VERSION) and git tag.
#   --out DIR       output directory for the packages (default: ./dist)
#   --archs LIST    space-separated variants to build (default: CUDA all four;
#                   add "vulkan" or pass --vulkan for the Vulkan build)
#   --vulkan        shorthand for --archs vulkan (CUDA off, Vulkan on)
#   --jobs N        parallel build jobs (default: nproc)
#   --cuda PREFIX   CUDA 13.0 toolkit prefix (default: $CUDA13 or
#                   /home/alexon/opt/cuda-13.0)
#   --build-root D  where the per-variant build trees live
#                   (default: /tmp/sb-pkg-build)
#   --force         rebuild even when both packages for a variant exist
#   --reuse-build   restage from an existing complete build tree instead of
#                   rebuilding it (recovery after a staging/verification error)
#   --keep-build    keep the per-variant build tree (default: delete it)
#
# MLIR_DIR/LLVM_DIR are read from build/CMakeCache.txt unless set in the
# environment (pass them to point at a different pinned installation).

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

VERSION=""
OUT="$ROOT/dist"
ARCHS="sm86 sm89 sm120 all"
JOBS="$(nproc)"
CUDA="${CUDA13:-/home/alexon/opt/cuda-13.0}"
BUILD_ROOT="/tmp/sb-pkg-build"
FORCE=0
KEEP_BUILD=0
REUSE_BUILD=0

usage() {
  cat <<'EOF'
Usage: tools/package.sh --version V --out DIR [--archs "sm86 sm89 sm120 all vulkan"]
                        [--vulkan] [--jobs N] [--cuda PREFIX] [--build-root DIR]
                        [--force] [--reuse-build] [--keep-build]
EOF
}

die() { echo "package.sh: error: $*" >&2; exit 1; }
say() { echo "==> $*"; }

while [ $# -gt 0 ]; do
  case "$1" in
    --version)    VERSION="${2:-}"; shift 2 ;;
    --out)        OUT="${2:-}"; shift 2 ;;
    --archs)      ARCHS="${2:-}"; shift 2 ;;
    --vulkan)     ARCHS="vulkan"; shift ;;
    --jobs)       JOBS="${2:-}"; shift 2 ;;
    --cuda)       CUDA="${2:-}"; shift 2 ;;
    --build-root) BUILD_ROOT="${2:-}"; shift 2 ;;
    --force)      FORCE=1; shift ;;
    --keep-build) KEEP_BUILD=1; shift ;;
    --reuse-build) REUSE_BUILD=1; shift ;;
    -h|--help)    usage; exit 0 ;;
    *)            die "unknown argument: $1 (see --help)" ;;
  esac
done

[ -n "$VERSION" ] || die "--version is required"
NEED_CUDA=0
for _v in $ARCHS; do
  [ "$_v" = vulkan ] || NEED_CUDA=1
done
if [ "$NEED_CUDA" -eq 1 ]; then
  [ -x "$CUDA/bin/nvcc" ] || die "no CUDA toolkit at $CUDA (use --cuda PREFIX)"
  nvcc_version="$("$CUDA/bin/nvcc" --version)"
  case "$nvcc_version" in
    *"release 13."*) ;;
    *) die "expected CUDA 13.x at $CUDA" ;;
  esac
fi

PROJECT_VERSION="$(sed -n 's/^  VERSION \([0-9][0-9.]*\)$/\1/p' "$ROOT/CMakeLists.txt" | head -1)"
[ -n "$PROJECT_VERSION" ] || die "cannot read project VERSION from CMakeLists.txt"
if [ "$PROJECT_VERSION" != "$VERSION" ]; then
  case "$VERSION" in
    *-dev)
      _base="${VERSION%-dev}"
      [[ "$_base" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] \
        || die "invalid dev version: $VERSION"
      ;;
    *) die "CMakeLists.txt says $PROJECT_VERSION, asked to package $VERSION" ;;
  esac
fi

# The pinned MLIR/LLVM installation comes from the main build tree.
cache_get() { sed -n "s/^$1:[A-Z]*=//p" "$ROOT/build/CMakeCache.txt" 2>/dev/null | head -1; }
MLIR_DIR="${MLIR_DIR:-$(cache_get MLIR_DIR)}"
LLVM_DIR="${LLVM_DIR:-$(cache_get LLVM_DIR)}"
[ -n "$MLIR_DIR" ] && [ -d "$MLIR_DIR" ] \
  || die "MLIR_DIR not found (build/CMakeCache.txt or environment)"
[ -n "$LLVM_DIR" ] && [ -d "$LLVM_DIR" ] \
  || die "LLVM_DIR not found (build/CMakeCache.txt or environment)"
MLIR_PREFIX="${MLIR_DIR%/lib/cmake/mlir}"
LLVM_INCLUDE="${LLVM_INCLUDE:-$MLIR_PREFIX/include}"

COMMIT="${SONICBOOM_COMMIT:-$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)}"
MLIR_VERSION="${MLIR_VERSION:-$(sed -n 's/^set(PACKAGE_VERSION "\([^"]*\)")/\1/p' \
  "$MLIR_DIR/MLIRConfigVersion.cmake" 2>/dev/null | head -1)}"
[ -n "$MLIR_VERSION" ] || MLIR_VERSION="unknown"

CXX="${CXX:-g++-13}"
command -v "$CXX" >/dev/null || die "$CXX not found"

CUDA_LIB="$CUDA/targets/x86_64-linux/lib"
CUDA_STUB="$CUDA/targets/x86_64-linux/lib/stubs"
CUOBJDUMP="$CUDA/bin/cuobjdump"
[ -x "$CUOBJDUMP" ] || CUOBJDUMP=cuobjdump

mkdir -p "$OUT" "$BUILD_ROOT"
OUT="$(cd "$OUT" && pwd)"
BUILD_ROOT="$(cd "$BUILD_ROOT" && pwd)"

# variant -> "CMAKE_CUDA_ARCHITECTURES|arch label|deb package name"
variant_archs() {
  case "$1" in
    sm86)  echo "86-real" ;;
    sm89)  echo "89-real" ;;
    sm120) echo "120-real" ;;
    all)   echo "86-real;89-real;120-real" ;;
    vulkan) echo "" ;;
    *)     die "unknown variant '$1' (sm86 sm89 sm120 all vulkan)" ;;
  esac
}
variant_label() {
  case "$1" in
    sm86)  echo "sm_86 (Ampere)" ;;
    sm89)  echo "sm_89 (Ada)" ;;
    sm120) echo "sm_120 (Blackwell)" ;;
    all)   echo "sm_86, sm_89, sm_120" ;;
    vulkan) echo "Vulkan (portable)" ;;
  esac
}
variant_elfs() {
  case "$1" in
    sm86)  echo "sm_86" ;;
    sm89)  echo "sm_89" ;;
    sm120) echo "sm_120" ;;
    all)   echo "sm_86 sm_89 sm_120" ;;
    vulkan) echo "" ;;
  esac
}
variant_pkg() {
  case "$1" in
    all) echo "sonicboom" ;;
    *)   echo "sonicboom-$1" ;;
  esac
}

CUDA_PKGS="cuda-cudart-13-0, libcublas-13-0, libcusolver-13-0, libcusparse-13-0, libcufft-13-0"

# ---------------------------------------------------------------------------
# staging

sbom_stage() {
  # $1 = variant, $2 = stage root matching the package layout,
  # $3 = SBOM output directory (inside /share/sonicboom/sbom of the stage).
  local variant="$1" stage_root="$2" out_dir="$3"
  local svariant cuda=0
  if [ "$variant" = vulkan ]; then
    svariant="linux-x86_64-vulkan"
  else
    svariant="linux-x86_64-cuda13-${variant}"
    cuda=1
  fi
  mkdir -p "$out_dir"
  python3 "$ROOT/tools/sbom/generate-sbom.py" \
    --stage-dir "$stage_root" \
    --variant "$svariant" \
    --version "$VERSION" \
    --commit "$COMMIT" \
    --arch x86_64 \
    --mlir-version "$MLIR_VERSION" \
    --with-guile 1 \
    --with-cuda "$cuda" \
    --readelf readelf \
    --out-dir "$out_dir"
  if [ "$variant" = vulkan ]; then
    python3 "$ROOT/tools/sbom/verify-sbom.py" \
      --stage-dir "$stage_root" \
      --sbom-dir "$out_dir" \
      --readelf readelf \
      --require-libre
  else
    python3 "$ROOT/tools/sbom/verify-sbom.py" \
      --stage-dir "$stage_root" \
      --sbom-dir "$out_dir" \
      --readelf readelf
    python3 - "$out_dir" "$VERSION" "$svariant" <<'PY'
import json, sys
out_dir, version, variant = sys.argv[1:4]
spdx_path = "%s/sonicboom-%s-%s.spdx.json" % (out_dir, version, variant)
cdx_path = "%s/sonicboom-%s-%s.cdx.json" % (out_dir, version, variant)
with open(spdx_path, encoding="utf-8") as f:
    spdx = json.load(f)
if not any("LicenseRef-NVIDIA-CUDA-EULA" in (p.get("licenseDeclared") or "")
           for p in spdx.get("packages", [])):
    sys.exit("SBOM CUDA check failed: LicenseRef-NVIDIA-CUDA-EULA not recorded")
with open(cdx_path, encoding="utf-8") as f:
    cdx = json.load(f)
props = {p.get("name"): p.get("value") for p in cdx.get("properties", [])
         if isinstance(p, dict)}
if props.get("sonicboom:libre_stack_verified") != "false":
    sys.exit("SBOM CUDA check failed: libre_stack_verified must be false for CUDA builds")
PY
  fi
}

copy_common() {
  # $1 = destination prefix (tarball root or deb staging root)
  local P="$1"
  install -D -m 0644 "$ROOT/capi/include/sonicboom/capi.h" \
    "$P/include/sonicboom/capi.h"
  install -m 0755 "$ROOT/tools/sb-report.sh" "$P/bin/sb-report.sh"
  # `boom' — the command line; it resolves the prefix's Scheme modules and
  # libsonicboom.so from its own location, so it needs no environment.
  install -m 0755 "$ROOT/bindings/guile/bin/boom" "$P/bin/boom"

  mkdir -p "$P/share/sonicboom/scripts"
  install -m 0644 "$ROOT/tools/run-api-server.scm" \
                  "$ROOT/tools/sonicboom-chat.scm" \
    "$P/share/sonicboom/scripts/"

  mkdir -p "$P/share/guile/site/3.0"
  cp -a "$ROOT/bindings/guile/scheme/sonicboom" "$P/share/guile/site/3.0/"
  # Guile 3.0 compiles the sources on first load; precompiled .go files and
  # editor placeholders must not travel between machines.
  find "$P/share/guile/site/3.0/sonicboom" -name '*.go' -delete
  find "$P/share/guile/site/3.0" -name '.gitkeep' -delete
}

write_install_md() {
  local P="$1" variant="$2"
  if [ "$variant" = vulkan ]; then
    cat > "$P/INSTALL.md" <<EOF
# SonicBoom $VERSION — Vulkan, portable build

This archive is built with the portable Vulkan compute backend enabled and
CUDA disabled. It contains the runtime (\`lib/libsonicboom.so\`), the stable
C ABI header (\`include/sonicboom/capi.h\`), the \`boom\` command line, the
\`sb-tune\`, \`sb-explain\`, \`sb-range\` and \`sb-moss\` tools, the GNU Guile
3.0 binding sources and the documentation.

The Vulkan runtime is **not** bundled. Install the loader from your
distribution and a working Vulkan driver for your GPU (Mesa radv on AMD,
Mesa anv or Intel's driver on Intel, NVIDIA's driver on NVIDIA):

    sudo apt-get install libvulkan1 mesa-vulkan-drivers
    sudo apt-get install libpng16-16 libjpeg-turbo8 libwebp7 guile-3.0

No NVIDIA CUDA libraries are required or linked by this build. Shaders use
the portable GLSL 450 path with dynamic subgroup size; no vendor extension is
required at build time.

## Unpack to /usr/local

    sudo tar -C /usr/local --strip-components=1 \\
         -xzf sonicboom-$VERSION-linux-x86_64-vulkan.tar.gz
    sudo ldconfig

\`/usr/local/lib\` is on the default loader path on Ubuntu, so no
\`LD_LIBRARY_PATH\` is needed. The \`sb-*\` tools locate the library through
their own relative RPATH (\`\$ORIGIN/../lib\`), and \`boom\` resolves both the
library and its Guile modules from its own location.

The archive can be unpacked anywhere, no environment variables required:

    PREFIX=\$HOME/opt/sonicboom
    tar -C "\$PREFIX" --strip-components=1 -xzf sonicboom-$VERSION-linux-x86_64-vulkan.tar.gz
    \$PREFIX/bin/boom version

\`boom\` prepends \`\$PREFIX/lib\` and \`\$PREFIX/share/guile/site/3.0\` to the
child process only. Calling Guile directly (\`guile -c '(use-modules (sonicboom
ffi)) ...'\`) still needs \`GUILE_LOAD_PATH\` and \`LD_LIBRARY_PATH\` set.

## Check the install

    boom version
    boom --help
    sb-explain --help
    guile -c '(use-modules (sonicboom ffi)) (display "ok\\n")'

Model files are not part of this archive. See \`share/doc/sonicboom/README.md\`
and the documentation in this tree for model setup.
EOF
    return
  fi
  cat > "$P/INSTALL.md" <<EOF
# SonicBoom $VERSION — CUDA 13.0, ${variant} build

This archive is built for $(variant_label "$variant"). It contains the runtime
(\`lib/libsonicboom.so\`), the stable C ABI header (\`include/sonicboom/capi.h\`),
the \`boom\` command line, the \`sb-tune\`, \`sb-explain\`, \`sb-numerics\`,
\`sb-range\` and \`sb-moss\` tools,
the GNU Guile 3.0 binding sources and the documentation.

The NVIDIA CUDA 13.0 runtime is **not** bundled. Install the runtime libraries
from NVIDIA's Ubuntu 24.04 apt repository (or the \`cuda_13.0\` runfile):

    wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
    sudo dpkg -i cuda-keyring_1.1-1_all.deb
    sudo apt-get update
    sudo apt-get install cuda-cudart-13-0 libcublas-13-0 libcusolver-13-0 \\
                         libcusparse-13-0 libcufft-13-0

NVIDIA's packages install the runtime under \`/usr/local/cuda-13.0\` without
registering it with the dynamic loader. \`libsonicboom.so\` searches those
standard directories itself (its RUNPATH names
\`/usr/local/cuda-13.0/targets/x86_64-linux/lib\` and
\`/usr/local/cuda-13.0/lib64\`), so a runtime installed there is used with no
extra step. For a runtime installed elsewhere, make it visible once per
machine:

    echo <cuda lib dir> | sudo tee /etc/ld.so.conf.d/zz-cuda-13.0.conf
    sudo ldconfig

or export \`LD_LIBRARY_PATH=<cuda lib dir>\` when running SonicBoom.

A recent NVIDIA driver providing \`libcuda.so.1\` is required as well. Guile
3.0.9 or newer is needed only for the Scheme binding (\`guile-3.0\`).

## Unpack to /usr/local

    sudo tar -C /usr/local --strip-components=1 \\
         -xzf sonicboom-$VERSION-linux-x86_64-cuda13-${variant}.tar.gz
    sudo ldconfig

\`/usr/local/lib\` is on the default loader path on Ubuntu, so no
\`LD_LIBRARY_PATH\` is needed. The \`sb-*\` tools locate the library through
their own relative RPATH (\`\$ORIGIN/../lib\`), and \`boom\` resolves both the
library and its Guile modules from its own location.

The archive can be unpacked anywhere, no environment variables required:

    PREFIX=\$HOME/opt/sonicboom
    tar -C "\$PREFIX" --strip-components=1 -xzf sonicboom-...-${variant}.tar.gz
    \$PREFIX/bin/boom version

\`boom\` prepends \`\$PREFIX/lib\` and \`\$PREFIX/share/guile/site/3.0\` to the
child process only. Calling Guile directly (\`guile -c '(use-modules (sonicboom
ffi)) ...'\`) still needs \`GUILE_LOAD_PATH\` and \`LD_LIBRARY_PATH\` set.

## Check the install

    boom version
    boom --help
    sb-explain --help
    guile -c '(use-modules (sonicboom ffi)) (display "ok\n")'

Model files are not part of this archive. See \`share/doc/sonicboom/README.md\`
and the documentation in this tree for model setup.
EOF
}

# ---------------------------------------------------------------------------
# tool builds

build_tools() {
  # $1 = destination bin directory, $2 = directory holding libsonicboom.so,
  # $3 = "tarball" (add \$ORIGIN/../lib RPATH) or "deb" (no RPATH)
  local bin="$1" libdir="$2" mode="$3"
  local rpath=()
  [ "$mode" = tarball ] && rpath=("-Wl,-rpath,\$ORIGIN/../lib")

  local inc_base="-I$ROOT/core/include -I$ROOT/core/compiler/include -I$ROOT/capi/include"
  # rpath-link lets the linker resolve libsonicboom.so's CUDA NEEDED entries
  # without baking a toolkit path into the tool binaries. A Vulkan-only
  # library has no CUDA NEEDED entries, so the tools are linked without the
  # CUDA toolkit (and the toolkit may not even be present).
  local cuda_link="" moss_rpath=() have_cuda=0
  if readelf -d "$libdir/libsonicboom.so" 2>/dev/null | grep -q 'libcudart'; then
    have_cuda=1
    cuda_link="-L$CUDA_LIB -lcudart -L$CUDA_STUB -lcuda -Wl,-rpath-link,$CUDA_LIB"
    moss_rpath=("-Wl,-rpath-link,$CUDA_LIB")
  fi
  local lib_link="-L$libdir -lsonicboom"
  local cxxflags="-std=c++23 -O2"

  mkdir -p "$bin"

  # sb-tune / sb-explain: planner internals (core/src), published library.
  "$CXX" $cxxflags $inc_base -I"$ROOT/core/src" "$ROOT/tools/sb-tune.cpp" \
    -o "$bin/sb-tune" $lib_link $cuda_link "${rpath[@]}"
  "$CXX" $cxxflags $inc_base -I"$ROOT/core/src" "$ROOT/tools/sb-explain.cpp" \
    -o "$bin/sb-explain" $lib_link $cuda_link "${rpath[@]}"

  # sb-range: also needs the pinned LLVM headers. The published library hides
  # static-archive symbols (--exclude-libs,ALL), so the compiler archive and
  # the pinned MLIR/LLVM archives are linked directly, as the compiler tests
  # do.
  "$CXX" $cxxflags $inc_base -I"$ROOT/core/src" -I"$LLVM_INCLUDE" \
    "$ROOT/tools/sb-range.cpp" -o "$bin/sb-range" \
    $lib_link $cuda_link \
    -Wl,--start-group "$BDIR/core/compiler/libsonicboom_compiler.a" \
    "$MLIR_PREFIX"/lib/libMLIR*.a "$MLIR_PREFIX"/lib/libLLVM*.a \
    -Wl,--end-group -lz -lpthread -ldl -ltinfo "${rpath[@]}"

  # sb-numerics / sb-moss: generated compiler headers from this build tree.
  # sb-numerics is a CUDA kernel oracle (it calls the CUDA runtime directly),
  # so the CUDA-free Vulkan build ships without it.
  local inc_gen="$inc_base -I$BDIR/core/compiler/include"
  if [ "$have_cuda" -eq 1 ]; then
    "$CXX" $cxxflags $inc_gen "$ROOT/tools/sb-numerics.cpp" \
      -o "$bin/sb-numerics" $lib_link $cuda_link "${rpath[@]}"
  fi

  # sb-moss links only the published library; the CUDA DiT is a compile-time
  # option selected from the library actually built here.
  local moss_extra=""
  local symbols
  symbols="$(nm -DC --defined-only "$libdir/libsonicboom.so" 2>/dev/null || true)"
  case "$symbols" in
    *"sonicboom::moss::dit_cuda_available()"*) moss_extra="-DSONICBOOM_TOOL_CUDA=1" ;;
  esac
  "$CXX" $cxxflags $moss_extra $inc_gen "$ROOT/tools/sb-moss.cpp" \
    -o "$bin/sb-moss" $lib_link "${moss_rpath[@]}" "${rpath[@]}"
}

# ---------------------------------------------------------------------------
# verification

rpath_audit() {
  # Fails on any build-tree path left in RPATH/RUNPATH. Non-ELF arguments
  # (shell scripts) carry no dynamic section and are skipped.
  local f r bad=0
  for f in "$@"; do
    [ -f "$f" ] || continue
    readelf -h "$f" >/dev/null 2>&1 || continue
    r="$(readelf -d "$f" | grep -E '\((RPATH|RUNPATH)\)' || true)"
    case "$r" in
      */home/*|*/tmp/*)
        echo "  RPATH LEAK in $f:" >&2
        printf '%s\n' "$r" >&2
        bad=1 ;;
    esac
  done
  return "$bad"
}

verify_variant() {
  local variant="$1" tarball="$2" deb="$3"
  local tmp
  tmp="$(mktemp -d "$BUILD_ROOT/verify.XXXXXX")"
  # shellcheck disable=SC2064
  trap "rm -rf '$tmp'" RETURN

  local tar_root="$tmp/tar"
  local deb_root="$tmp/deb"
  mkdir -p "$tar_root" "$deb_root"
  tar -xzf "$tarball" -C "$tar_root"
  dpkg-deb -x "$deb" "$deb_root"

  local top
  top="$(find "$tar_root" -mindepth 1 -maxdepth 1 -type d | head -1)"
  [ -n "$top" ] || { echo "tarball has no top-level directory" >&2; return 1; }

  # 1. RPATH/RUNPATH: no build-tree paths, in either package.
  rpath_audit "$top/lib/libsonicboom.so" "$top"/bin/sb-* \
    || return 1
  rpath_audit "$deb_root/usr/lib/x86_64-linux-gnu/libsonicboom.so" \
              "$deb_root"/usr/bin/sb-* || return 1

  # 2. CUDA architecture: the requested SM ELFs and no PTX. The Vulkan
  # variant is CUDA-free instead: no CUDA NEEDED entries, and libvulkan is
  # linked.
  local elf_report ptx_report want got
  if [ "$variant" = vulkan ]; then
    local needed
    needed="$(readelf -d "$top/lib/libsonicboom.so" | sed -n 's/.*NEEDED.*\[\(.*\)\].*/\1/p')"
    case "$needed" in
      *libcudart*|*libcuda.so*|*libcublas*|*libcufft*|*libcusolver*|*libcusparse*)
        echo "  Vulkan variant links a CUDA library" >&2
        return 1 ;;
    esac
    case "$needed" in
      *libvulkan.so.1*) ;;
      *) echo "  Vulkan variant does not link libvulkan" >&2; return 1 ;;
    esac
  else
    elf_report="$("$CUOBJDUMP" --list-elf "$top/lib/libsonicboom.so")"
    ptx_report="$("$CUOBJDUMP" --list-ptx "$top/lib/libsonicboom.so" || true)"
    case "$ptx_report" in
      *"PTX file"*)
        echo "  unexpected PTX in $variant library" >&2
        return 1 ;;
    esac
    got="$(printf '%s\n' "$elf_report" | grep -o 'sm_[0-9]*' | sort -u | tr '\n' ' ' || true)"
    got="${got% }"
    want="$(variant_elfs "$variant" | tr ' ' '\n' | sort -u | tr '\n' ' ')"
    want="${want% }"
    if [ "$got" != "$want" ]; then
      echo "  CUDA arch mismatch for $variant: want '$want', got '$got'" >&2
      return 1
    fi
  fi

  # 3. Exported C ABI + version. (Capture first: grep -q under pipefail
  # SIGPIPEs nm on a match and turns the pipeline into a failure.)
  local syms
  syms="$(nm -DC --defined-only "$top/lib/libsonicboom.so" || true)"
  case "$syms" in
    *" T boom_"*) ;;
    *) echo "  no boom_* C ABI symbols exported" >&2; return 1 ;;
  esac
  # (No grep -q here either: an early exit SIGPIPEs strings and, with pipefail,
  # turns a match into a failed pipeline.)
  local check_version="$VERSION"
  case "$VERSION" in
    *-dev) check_version="$PROJECT_VERSION" ;;
  esac
  if [ "$variant" = vulkan ]; then
    # The CUDA build's " sonicboom=<ver>" banner comes from a CUDA tuning
    # kernel; the Vulkan/CUDA-free library carries the git tag instead.
    if ! strings -a "$top/lib/libsonicboom.so" | grep -F "v$check_version" >/dev/null; then
      echo "  build info does not report $check_version" >&2
      return 1
    fi
  elif ! strings -a "$top/lib/libsonicboom.so" | grep -F "sonicboom=$check_version" >/dev/null; then
    echo "  build info does not report $check_version" >&2
    return 1
  fi

  # 4. Package integrity.
  dpkg-deb --info "$deb" >/dev/null
  dpkg-deb --contents "$deb" >/dev/null
  tar -tzf "$tarball" >/dev/null

  # 5. Size limit (GitHub assets).
  local f
  for f in "$tarball" "$deb"; do
    [ "$(stat -c %s "$f")" -lt 2147483648 ] \
      || { echo "  $f exceeds the 2 GiB asset limit" >&2; return 1; }
  done

  echo "  verified: $(basename "$tarball") $(stat -c %s "$tarball") B, $(basename "$deb") $(stat -c %s "$deb") B"
}

# ---------------------------------------------------------------------------

for variant in $ARCHS; do
  archs="$(variant_archs "$variant")"
  pkg="$(variant_pkg "$variant")"
  if [ "$variant" = vulkan ]; then
    tarname="sonicboom-$VERSION-linux-x86_64-vulkan.tar.gz"
  else
    tarname="sonicboom-$VERSION-linux-x86_64-cuda13-$variant.tar.gz"
  fi
  debname="${pkg}_${VERSION}-1_amd64.deb"
  tarball="$OUT/$tarname"
  deb="$OUT/$debname"

  if [ "$FORCE" -eq 0 ] && [ -f "$tarball" ] && [ -f "$deb" ]; then
    say "$variant: $tarname and $debname already exist, skipping (use --force)"
    continue
  fi

  BDIR="$BUILD_ROOT/$variant"
  STAGE="$BUILD_ROOT/stage-$variant"
  rm -rf "$STAGE"
  mkdir -p "$STAGE"

  if [ "$REUSE_BUILD" -eq 1 ] && [ -f "$BDIR/core/libsonicboom.so" ]; then
    say "$variant: reusing the existing build tree in $BDIR"
  else
    rm -rf "$BDIR"
    mkdir -p "$BDIR"

    if [ "$variant" = vulkan ]; then
      say "$variant: configuring (Vulkan backend, CUDA off)"
      cmake -S "$ROOT" -B "$BDIR" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DSONICBOOM_USE_CUDA=OFF \
        -DSONICBOOM_USE_VULKAN=ON \
        -DCMAKE_SKIP_BUILD_RPATH=OFF \
        -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
        -DCMAKE_INSTALL_RPATH='$ORIGIN' \
        -DBUILD_TESTING=OFF \
        -DMLIR_DIR="$MLIR_DIR" \
        -DLLVM_DIR="$LLVM_DIR"
    else
      say "$variant: configuring (CUDA_ARCHITECTURES=$archs)"
      CUDACXX="$CUDA/bin/nvcc" CUDAToolkit_ROOT="$CUDA" \
      cmake -S "$ROOT" -B "$BDIR" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DSONICBOOM_USE_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="$archs" \
        -DCMAKE_CUDA_COMPILER="$CUDA/bin/nvcc" \
        -DCUDAToolkit_ROOT="$CUDA" \
        -DCMAKE_SKIP_BUILD_RPATH=OFF \
        -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
        -DCMAKE_INSTALL_RPATH='$ORIGIN:/usr/local/cuda-13.0/targets/x86_64-linux/lib:/usr/local/cuda-13.0/lib64' \
        -DBUILD_TESTING=OFF \
        -DMLIR_DIR="$MLIR_DIR" \
        -DLLVM_DIR="$LLVM_DIR"
    fi

    say "$variant: building libsonicboom.so (-j$JOBS)"
    cmake --build "$BDIR" --target sonicboom -j "$JOBS"
  fi

  LIB="$BDIR/core/libsonicboom.so"
  [ -f "$LIB" ] || die "$variant: $LIB was not produced"

  # ---- tarball stage -----------------------------------------------------
  if [ "$variant" = vulkan ]; then
    TT="$STAGE/tarball/sonicboom-$VERSION-linux-x86_64-vulkan"
  else
    TT="$STAGE/tarball/sonicboom-$VERSION-linux-x86_64-cuda13-$variant"
  fi
  mkdir -p "$TT/lib" "$TT/bin"
  install -m 0755 "$LIB" "$TT/lib/libsonicboom.so"
  copy_common "$TT"
  build_tools "$TT/bin" "$BDIR/core" tarball
  write_install_md "$TT" "$variant"
  mkdir -p "$TT/share/doc/sonicboom"
  install -m 0644 "$ROOT/README.md" "$ROOT/LICENSE" "$ROOT/NOTICE" \
    "$TT/share/doc/sonicboom/"
  cp -a "$ROOT/LICENSES" "$TT/share/doc/sonicboom/"

  say "$variant: generating and verifying SBOM"
  sbom_stage "$variant" "$TT" "$TT/share/sonicboom/sbom"

  say "$variant: writing $tarname"
  tar -C "$STAGE/tarball" --sort=name --owner=0 --group=0 --numeric-owner \
      -cf - "$(basename "$TT")" | gzip -9n > "$tarball"

  # ---- deb stage ---------------------------------------------------------
  DD="$STAGE/deb"
  mkdir -p "$DD/usr/lib/x86_64-linux-gnu" "$DD/usr/bin" "$DD/DEBIAN"
  install -m 0755 "$LIB" "$DD/usr/lib/x86_64-linux-gnu/libsonicboom.so"
  copy_common "$DD/usr"
  build_tools "$DD/usr/bin" "$BDIR/core" deb
  mkdir -p "$DD/usr/share/doc/$pkg"
  install -m 0644 "$ROOT/README.md" "$ROOT/LICENSE" "$ROOT/NOTICE" \
    "$DD/usr/share/doc/$pkg/"
  cp -a "$ROOT/LICENSES" "$DD/usr/share/doc/$pkg/"

  say "$variant: generating and verifying SBOM (deb)"
  sbom_stage "$variant" "$DD/usr" "$DD/usr/share/sonicboom/sbom"

  deb_size="$(du -sk --exclude=DEBIAN "$DD" | cut -f1)"
  if [ "$variant" = vulkan ]; then
    cat > "$DD/DEBIAN/control" <<EOF
Package: $pkg
Version: $VERSION-1
Architecture: amd64
Maintainer: Nala Ginrut <roy@hardenedlinux.org>
Section: libs
Priority: optional
Installed-Size: $deb_size
Provides: sonicboom, sonicboom-runtime
Conflicts: sonicboom, sonicboom-runtime
Replaces: sonicboom, sonicboom-runtime
Depends: libc6 (>= 2.35), libstdc++6 (>= 13), libgcc-s1, libvulkan1, libpng16-16, libjpeg-turbo8, libwebp7, guile-3.0 (>= 3.0.9)
Recommends: guile-json
Description: Portable Vulkan AI compiler/runtime with a stable C ABI and GNU Guile
 SonicBoom is an optimized AI compiler and runtime with a stable C ABI and
 GNU Guile 3.0 bindings. No Python interpreter is involved in inference.
 This package is the portable Vulkan build (CUDA disabled). A working Vulkan
 1.1+ driver and libvulkan1 are required; no NVIDIA CUDA libraries are linked.
EOF
  else
    cat > "$DD/DEBIAN/control" <<EOF
Package: $pkg
Version: $VERSION-1
Architecture: amd64
Maintainer: Nala Ginrut <roy@hardenedlinux.org>
Section: libs
Priority: optional
Installed-Size: $deb_size
Provides: sonicboom-runtime
Conflicts: sonicboom-runtime
Replaces: sonicboom-runtime
Depends: libc6 (>= 2.35), libstdc++6 (>= 13), libgcc-s1, $CUDA_PKGS
Recommends: guile-3.0 (>= 3.0.9), guile-json
Description: Native C++/CUDA tensor runtime with a stable C ABI and GNU Guile
 SonicBoom is a native C++/CUDA tensor runtime with a stable C ABI and GNU
 Guile 3.0 bindings. No Python interpreter is involved in inference.
 This package is built for $(variant_label "$variant"). The NVIDIA CUDA 13.0 runtime
 libraries are required from NVIDIA's apt repository; CUDA is not bundled.
EOF
  fi

  cat > "$DD/DEBIAN/postinst" <<'EOF'
#!/bin/sh
set -e
if [ "$1" = "configure" ]; then
    if command -v ldconfig >/dev/null 2>&1; then
        ldconfig
    fi
fi
exit 0
EOF
  cat > "$DD/DEBIAN/postrm" <<'EOF'
#!/bin/sh
set -e
if [ "$1" = "remove" ] || [ "$1" = "purge" ]; then
    if command -v ldconfig >/dev/null 2>&1; then
        ldconfig
    fi
fi
exit 0
EOF
  cat > "$DD/DEBIAN/triggers" <<'EOF'
activate-noawait ldconfig
EOF
  chmod 0755 "$DD/DEBIAN/postinst" "$DD/DEBIAN/postrm"
  chmod 0644 "$DD/DEBIAN/triggers" "$DD/DEBIAN/control"

  say "$variant: writing $debname"
  dpkg-deb --root-owner-group --build "$DD" "$deb" >/dev/null

  say "$variant: verifying"
  verify_variant "$variant" "$tarball" "$deb"

  if [ "$KEEP_BUILD" -eq 0 ]; then
    rm -rf "$BDIR" "$STAGE"
  fi
done

say "packages in $OUT:"
ls -l "$OUT"
