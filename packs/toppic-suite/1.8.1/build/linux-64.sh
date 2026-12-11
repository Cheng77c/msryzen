#!/usr/bin/env bash
# Offline container build recipe for TopPIC Suite 1.8.1 (Ubuntu 22.04 x86_64, 6 CLI tools, no Qt GUI).
# Executed with --network none; /src, /patches, and /recipe.sh are read-only mounts and /out is writable.
set -euo pipefail

SRC_ARCHIVE="/src/${SRC_FILE:-toppic-suite-v1.8.1.tar.gz}"
XERCES_ARCHIVE="/src/xerces-c-3.2.5.tar.gz"
PATCH_DIR="/patches"
OUT_DIR="/out"
WORK_DIR="/tmp/toppic-build"
STAGE_DIR="/tmp/toppic-stage"

[ -f "$SRC_ARCHIVE" ] || { printf 'ERROR: source archive not found: %s\n' "$SRC_ARCHIVE" >&2; exit 1; }
[ -f "$XERCES_ARCHIVE" ] || { printf 'ERROR: xerces source archive not found: %s\n' "$XERCES_ARCHIVE" >&2; exit 1; }
[ -d "$OUT_DIR" ] || { printf 'ERROR: output directory not mounted: %s\n' "$OUT_DIR" >&2; exit 1; }

# TopPIC CMakeLists.txt invokes clang/clang++; require clang-15 unconditionally and fail fast if absent.
[ -x /usr/bin/clang-15 ] || { printf 'ERROR: required compiler /usr/bin/clang-15 not found\n' >&2; exit 1; }
[ -x /usr/bin/clang++-15 ] || { printf 'ERROR: required compiler /usr/bin/clang++-15 not found\n' >&2; exit 1; }
ln -sf /usr/bin/clang-15 /usr/local/bin/clang
ln -sf /usr/bin/clang++-15 /usr/local/bin/clang++

# Base libraries guaranteed on stock Ubuntu 22.04 and 24.04 (never bundled).
is_base_lib() {
  case "$1" in
    linux-vdso.so.*|ld-linux-x86-64.so.*|\
    libc.so.*|libm.so.*|libdl.so.*|libpthread.so.*|librt.so.*|libresolv.so.*|\
    libstdc++.so.*|libgcc_s.so.*)
      return 0 ;;
    *)
      return 1 ;;
  esac
}

bundle_libs() {
  local bin_dir="$1"
  local lib_dir="$2"
  local rpath_bin="$3"
  mkdir -p "$lib_dir"

  # Iteratively collect transitive shared library dependencies until fixed point.
  local changed=1
  while [ "$changed" -eq 1 ]; do
    changed=0
    for target in "$bin_dir"/* "$lib_dir"/*.so*; do
      [ -f "$target" ] || continue
      [ -L "$target" ] && continue
      file -b "$target" | grep -q ELF || continue
      while IFS= read -r line; do
        local soname path
        soname="$(awk '{print $1}' <<< "$line")"
        path="$(awk '{print $3}' <<< "$line")"
        [ -n "$soname" ] || continue
        is_base_lib "$soname" && continue
        if [ ! -f "$path" ]; then
          printf 'ERROR: unresolved dependency %s for %s (%s)\n' "$soname" "$target" "$line" >&2
          exit 1
        fi
        if [ ! -f "$lib_dir/$soname" ]; then
          cp -L "$path" "$lib_dir/$soname"
          chmod 0755 "$lib_dir/$soname"
          changed=1
        fi
      done < <(LD_LIBRARY_PATH="$lib_dir" ldd "$target" | grep " => ")
    done
  done

  # Set DT_RPATH on executables (--force-rpath prevents external LD_LIBRARY_PATH hijacking).
  for exe in "$bin_dir"/*; do
    [ -f "$exe" ] || continue
    file -b "$exe" | grep -q ELF || continue
    patchelf --force-rpath --set-rpath "$rpath_bin" "$exe"
  done

  # Set DT_RPATH on bundled shared libs (skip prebuilt libonnxruntime which uses only base libs).
  for so in "$lib_dir"/*.so*; do
    [ -f "$so" ] || continue
    [ -L "$so" ] && continue
    case "$(basename "$so")" in
      libonnxruntime.so*) continue ;;
    esac
    file -b "$so" | grep -q ELF || continue
    patchelf --force-rpath --set-rpath '$ORIGIN' "$so"
  done
}

rm -rf "$WORK_DIR" "$STAGE_DIR" /opt/xerces-lean
mkdir -p "$WORK_DIR" "$STAGE_DIR/bin" "$STAGE_DIR/lib/toppic" "$STAGE_DIR/etc/toppic"

# [1/2] Build lean Xerces-C 3.2.5 (no curl, no ICU -> avoids extra transitive libraries).
tar -xzf "$XERCES_ARCHIVE" -C "$WORK_DIR"
XERCES_SRC="$WORK_DIR/xerces-c-3.2.5"
[ -d "$XERCES_SRC" ] || { printf 'ERROR: expected xerces source directory %s\n' "$XERCES_SRC" >&2; exit 1; }
mkdir -p "$WORK_DIR/build-xerces"
cd "$WORK_DIR/build-xerces"
cmake \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=clang-15 \
  -DCMAKE_CXX_COMPILER=clang++-15 \
  -DCMAKE_INSTALL_PREFIX=/opt/xerces-lean \
  -DBUILD_SHARED_LIBS=ON \
  -Dnetwork=OFF \
  -Dtranscoder=gnuiconv \
  -DBUILD_TESTING=OFF \
  "$XERCES_SRC"
make -j"$(nproc)"
make install

# [2/2] Build TopPIC Suite 1.8.1 (6 CLI tools, no Qt GUI) against lean Xerces-C.
tar -xzf "$SRC_ARCHIVE" -C "$WORK_DIR"
SRC_ROOT="$WORK_DIR/toppic-suite-1.8.1"
[ -d "$SRC_ROOT" ] || { printf 'ERROR: expected source directory %s\n' "$SRC_ROOT" >&2; exit 1; }

if [ -d "$PATCH_DIR" ]; then
  for patch_file in "$PATCH_DIR"/*.patch; do
    [ -f "$patch_file" ] || continue
    patch -d "$SRC_ROOT" -p1 < "$patch_file"
  done
fi

mkdir -p "$SRC_ROOT/build"
cd "$SRC_ROOT/build"
cmake \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS="-I/opt/xerces-lean/include" \
  -DCMAKE_EXE_LINKER_FLAGS="-L/opt/xerces-lean/lib -Wl,-rpath,/opt/xerces-lean/lib" \
  ..
make -j"$(nproc)" topfd toppic topindex topmg topdiff topdia

cp -a "$SRC_ROOT/bin/"{topfd,toppic,topindex,topmg,topdiff,topdia} "$STAGE_DIR/bin/"
cp -L "$SRC_ROOT/lib/toppic/libonnxruntime.so.1.14.1" "$STAGE_DIR/lib/toppic/libonnxruntime.so.1.14.1"
chmod 0755 "$STAGE_DIR/lib/toppic/libonnxruntime.so.1.14.1"
cp -a "$SRC_ROOT/resources/." "$STAGE_DIR/etc/toppic/"
cp -a "$SRC_ROOT/LICENSE" "$STAGE_DIR/LICENSE"
strip --strip-unneeded "$STAGE_DIR/bin/"*
cp -L /opt/xerces-lean/lib/libxerces-c-3.2.so "$STAGE_DIR/lib/toppic/libxerces-c-3.2.so"
chmod 0755 "$STAGE_DIR/lib/toppic/libxerces-c-3.2.so"

bundle_libs "$STAGE_DIR/bin" "$STAGE_DIR/lib/toppic" '$ORIGIN/../lib/toppic'

OUT_TAR="$OUT_DIR/toppic-suite-1.8.1-linux-x86_64.tar.gz"
tar --sort=name --mtime='@0' --owner=0 --group=0 --numeric-owner \
  -czf "$OUT_TAR" \
  -C "$STAGE_DIR" .
sha256sum "$OUT_TAR"
