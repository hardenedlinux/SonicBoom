#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
#
# Cross-compile the SonicBoom embedded runtime for Android NDK and stage a
# pure-C-ABI Vulkan package with a verified libre SBOM.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

NDK="${ANDROID_NDK_HOME:-/home/alexon/android-ndk-r27c}"
API=28
ABI=arm64-v8a
VERSION=""
OUT=""

usage() {
  cat <<'EOF'
Usage: tools/build-android.sh --version <ver> --out <dir> [options]

Options:
  --ndk <path>      Android NDK root (default: $ANDROID_NDK_HOME or
                    /home/alexon/android-ndk-r27c)
  --api <level>     Android API level (default: 28)
  --abi <abi>       Android ABI (default: arm64-v8a)
  --version <ver>   Package version string (required)
  --out <dir>       Output directory (required)
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --ndk) NDK="$2"; shift 2 ;;
    --ndk=*) NDK="${1#*=}"; shift ;;
    --api) API="$2"; shift 2 ;;
    --api=*) API="${1#*=}"; shift ;;
    --abi) ABI="$2"; shift 2 ;;
    --abi=*) ABI="${1#*=}"; shift ;;
    --version) VERSION="$2"; shift 2 ;;
    --version=*) VERSION="${1#*=}"; shift ;;
    --out) OUT="$2"; shift 2 ;;
    --out=*) OUT="${1#*=}"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "build-android.sh: unknown argument: $1" >&2; usage >&2; exit 1 ;;
  esac
done

[ -n "$VERSION" ] || { echo "build-android.sh: --version is required" >&2; exit 1; }
[ -n "$OUT" ] || { echo "build-android.sh: --out is required" >&2; exit 1; }
[ -d "$NDK" ] || { echo "build-android.sh: NDK not found: $NDK" >&2; exit 1; }

HOST_TAG=linux-x86_64
TOOLCHAIN="$NDK/toolchains/llvm/prebuilt/$HOST_TAG"
[ -x "$TOOLCHAIN/bin/clang" ] || {
  echo "build-android.sh: missing NDK toolchain at $TOOLCHAIN" >&2; exit 1; }
[ -f "$NDK/build/cmake/android.toolchain.cmake" ] || {
  echo "build-android.sh: missing android.toolchain.cmake in $NDK" >&2; exit 1; }

case "$ABI" in
  arm64-v8a) ARCH=aarch64; TRIPLE=aarch64-linux-android ;;
  armeabi-v7a) ARCH=arm; TRIPLE=armv7a-linux-androideabi ;;
  x86_64) ARCH=x86_64; TRIPLE=x86_64-linux-android ;;
  x86) ARCH=x86; TRIPLE=i686-linux-android ;;
  *) echo "build-android.sh: unsupported ABI: $ABI" >&2; exit 1 ;;
esac

CLANG_TARGET="$TOOLCHAIN/bin/${TRIPLE}${API}-clang"
[ -x "$CLANG_TARGET" ] || {
  echo "build-android.sh: missing target compiler $CLANG_TARGET" >&2; exit 1; }
READELF="$TOOLCHAIN/bin/llvm-readelf"
NM="$TOOLCHAIN/bin/llvm-nm"
STRIP="$TOOLCHAIN/bin/llvm-strip"

BUILD_DIR="${SONICBOOM_ANDROID_BUILD_DIR:-$ROOT/build/android-${ABI}}"
mkdir -p "$BUILD_DIR"

cmake -S "$ROOT" -B "$BUILD_DIR" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI="$ABI" \
  -DANDROID_PLATFORM="android-${API}" \
  -DANDROID_STL=c++_static \
  -DCMAKE_BUILD_TYPE=Release \
  -DSONICBOOM_USE_CUDA=OFF \
  -DSONICBOOM_USE_VULKAN=ON \
  -DSONICBOOM_BUILD_GUILE=OFF \
  -DSONICBOOM_EXPORT_CAPI_ONLY=ON \
  -DSONICBOOM_EMBEDDED_RUNTIME=ON \
  -DSONICBOOM_USE_IMAGE_CODECS=OFF

cmake --build "$BUILD_DIR" --target sonicboom -j"$(nproc)"

SO="$BUILD_DIR/core/libsonicboom.so"
[ -f "$SO" ] || { echo "build-android.sh: built library not found: $SO" >&2; exit 1; }

mkdir -p "$OUT"
STAGE_NAME="sonicboom-${VERSION}-android-${ABI}-vulkan"
STAGE="$OUT/$STAGE_NAME"
rm -rf "$STAGE"
mkdir -p "$STAGE/lib" "$STAGE/include/sonicboom" "$STAGE/share/sonicboom/sbom"

cp "$SO" "$STAGE/lib/libsonicboom.so"
"$STRIP" --strip-unneeded "$STAGE/lib/libsonicboom.so"
chmod 0755 "$STAGE/lib/libsonicboom.so"
cp "$ROOT/capi/include/sonicboom/capi.h" "$STAGE/include/sonicboom/capi.h"

# ---- ELF / ABI verification ----
ELFPROG="$READELF"
"$ELFPROG" -h "$STAGE/lib/libsonicboom.so" >/dev/null
HDR="$("$ELFPROG" -h "$STAGE/lib/libsonicboom.so")"
printf '%s\n' "$HDR" | grep -Eq 'Class:[[:space:]]+ELF64' || {
  echo "build-android.sh: staged library is not ELF64" >&2; exit 1; }
if [ "$ABI" = "arm64-v8a" ]; then
  printf '%s\n' "$HDR" | grep -Eq 'Machine:[[:space:]]+AArch64' || {
    echo "build-android.sh: staged library is not AArch64" >&2; exit 1; }
fi

NEEDED="$("$ELFPROG" -d "$STAGE/lib/libsonicboom.so" | \
  sed -n 's/.*(NEEDED).*Shared library: \[\(.*\)\]/\1/p' | sort -u)"
echo "Android $ABI DT_NEEDED:"
echo "$NEEDED" | sed 's/^/  /'
while IFS= read -r lib; do
  [ -n "$lib" ] || continue
  case "$lib" in
    libvulkan.so|libm.so|libdl.so|libc.so|liblog.so) ;;
    *)
      echo "build-android.sh: forbidden DT_NEEDED library: $lib" >&2
      echo "$NEEDED" >&2
      exit 1
      ;;
  esac
done <<< "$NEEDED"

EXPORTS="$("$NM" -D --defined-only "$STAGE/lib/libsonicboom.so" | \
  awk 'NF >= 3 { print $3 }' | sort -u)"
SYM_COUNT="$(printf '%s\n' "$EXPORTS" | grep -c '^boom_' || true)"
TOTAL_COUNT="$(printf '%s\n' "$EXPORTS" | grep -c '.' || true)"
NON_BOOM="$(printf '%s\n' "$EXPORTS" | grep -v '^boom_' || true)"
if [ "$TOTAL_COUNT" -ne 161 ] || [ "$SYM_COUNT" -ne 161 ] || [ -n "$NON_BOOM" ]; then
  echo "build-android.sh: export surface mismatch: total=$TOTAL_COUNT boom_*=$SYM_COUNT" >&2
  [ -n "$NON_BOOM" ] && printf '%s\n' "$NON_BOOM" | head -20 >&2
  exit 1
fi
echo "Android export count: $SYM_COUNT (all boom_*)"

# ---- C11 smoke test (cross-compiled against staged header + library) ----
SMOKE_DIR="$(mktemp -d)"
trap 'rm -rf "$SMOKE_DIR"' EXIT
cat > "$SMOKE_DIR/smoke.c" <<'EOF'
#include <sonicboom/capi.h>
#include <stdio.h>
#include <string.h>

int main(void) {
  const char *info = boom_build_info();
  if (!info || strstr(info, "SonicBoom") == NULL) return 1;
  if (boom_api_version() != BOOM_API_VERSION) return 2;
  puts(info);
  return 0;
}
EOF
"$CLANG_TARGET" -std=c11 -Wall -Wextra -Werror \
  -I"$STAGE/include" "$SMOKE_DIR/smoke.c" \
  -L"$STAGE/lib" -Wl,--no-undefined -lsonicboom \
  -o "$SMOKE_DIR/smoke"
ELFSMOKE="$("$ELFPROG" -h "$SMOKE_DIR/smoke")"
if [ "$ABI" = "arm64-v8a" ]; then
  printf '%s\n' "$ELFSMOKE" | grep -Eq 'Machine:[[:space:]]+AArch64' || {
    echo "build-android.sh: smoke binary is not AArch64" >&2; exit 1; }
fi
echo "C11 smoke: cross-compiled and linked OK"

cat > "$STAGE/README-ANDROID.txt" <<EOF
SonicBoom ${VERSION} (Android ${ABI}, Vulkan runtime)
==================================================

This package contains the SonicBoom embedded runtime built as a pure C ABI
shared library for Android ${ABI} (API level ${API}+, NDK r27c, static libc++).

Contents:
  lib/libsonicboom.so      - pure C ABI (boom_*) Vulkan runtime library
  include/sonicboom/capi.h - public C header
  share/sonicboom/sbom/    - SPDX 2.3 + CycloneDX 1.5 SBOM and summary

Only Android system libraries are runtime dependencies
(libvulkan.so, libm.so, libdl.so, libc.so). The host MLIR/LLVM compiler,
Guile binding, CUDA backend and PNG/JPEG/WebP image codecs are not built;
MLIR-backed C ABI entry points return BOOM_ERR_UNSUPPORTED.
EOF

# ---- SBOM (SPDX 2.3 + CycloneDX 1.5) and libre verification ----
COMMIT="$(git -C "$ROOT" rev-parse HEAD)"
python3 "$ROOT/tools/sbom/generate-sbom.py" \
  --stage-dir "$STAGE" \
  --variant "android-${ABI}-vulkan" \
  --version "$VERSION" \
  --commit "$COMMIT" \
  --arch "$ARCH" \
  --mlir-version none \
  --with-guile 0 \
  --with-cuda 0 \
  --readelf "$READELF" \
  --out-dir "$STAGE/share/sonicboom/sbom"
python3 "$ROOT/tools/sbom/verify-sbom.py" \
  --stage-dir "$STAGE" \
  --sbom-dir "$STAGE/share/sonicboom/sbom" \
  --readelf "$READELF" \
  --require-libre

# ---- Deterministic tarball + SHA256SUMS ----
TARBALL_NAME="${STAGE_NAME}.tar.gz"
tar -C "$OUT" --sort=name --owner=0 --group=0 --numeric-owner \
  -cf - "$STAGE_NAME" | gzip -9n > "$OUT/$TARBALL_NAME"
(
  cd "$OUT"
  sha256sum "$TARBALL_NAME" > SHA256SUMS
)
echo "Tarball: $OUT/$TARBALL_NAME"
cat "$OUT/SHA256SUMS"
echo "Staged library size: $(stat -c '%s' "$STAGE/lib/libsonicboom.so") bytes"
