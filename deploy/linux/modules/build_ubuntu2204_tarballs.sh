#!/usr/bin/env bash
# Reproducible Ubuntu 22.04 (glibc 2.35) build script for:
#   1. toppic-suite-1.8.1-ubuntu22.04-x86_64.tar.gz
#   2. percolator-3.08-ubuntu22.04-x86_64.tar.gz
#
# Usage:
#   ./build_ubuntu2204_tarballs.sh [WORK_DIR]
#
# Environment overrides (useful for CI):
#   DOCKER_HOST    - Docker daemon socket (e.g., unix:///run/user/1001/docker.sock)
#   HTTP_PROXY / HTTPS_PROXY - Proxy for downloading source tarballs on the host
#   APT_MIRROR     - Ubuntu mirror inside build container (default: http://mirrors.tuna.tsinghua.edu.cn/ubuntu)
#   CONTAINER_NAME - Name for throwaway build container (default: msryzen-proto-build-u22)
set -euo pipefail

WORK="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
SRC_DIR="$WORK/src"
OUT_DIR="$WORK/out"
APT_MIRROR="${APT_MIRROR:-http://mirrors.tuna.tsinghua.edu.cn/ubuntu}"
CONTAINER_NAME="${CONTAINER_NAME:-msryzen-proto-build-u22}"

TOPPIC_URL="https://github.com/toppic-suite/toppic-suite/archive/refs/tags/v1.8.1.tar.gz"
TOPPIC_FILE="toppic-suite-v1.8.1.tar.gz"
TOPPIC_SHA256="c3e455dab6a25fe6a65a7a8cfa78a2cf432ced4077006d8a0d4003b2a9c96b0f"

PERC_URL="https://github.com/percolator/percolator/archive/refs/tags/rel-3-08.tar.gz"
PERC_FILE="percolator-rel-3-08.tar.gz"
PERC_SHA256="24b67632f11b74104c153715e123906ed71dc62178c2f8df71de82f2240bf6c0"

EIGEN_URL="https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz"
EIGEN_FILE="eigen-3.4.0.tar.gz"
EIGEN_SHA256="8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72"

XERCES_URL="https://archive.apache.org/dist/xerces/c/3/sources/xerces-c-3.2.5.tar.gz"
XERCES_FILE="xerces-c-3.2.5.tar.gz"
XERCES_SHA256="545cfcce6c4e755207bd1f27e319241e50e37c0c27250f11cda116018f1ef0f5"

mkdir -p "$SRC_DIR" "$OUT_DIR"

fetch_verified() {
  local url="$1" file="$2" expected="$3"
  local dest="$SRC_DIR/$file"
  if [ ! -f "$dest" ]; then
    echo "[fetch] Downloading $file ..."
    curl -fsSL -o "${dest}.tmp" "$url"
    mv "${dest}.tmp" "$dest"
  fi
  echo "${expected}  ${dest}" | sha256sum -c -
}

fetch_verified "$TOPPIC_URL" "$TOPPIC_FILE" "$TOPPIC_SHA256"
fetch_verified "$PERC_URL"   "$PERC_FILE"   "$PERC_SHA256"
fetch_verified "$EIGEN_URL"  "$EIGEN_FILE"  "$EIGEN_SHA256"
fetch_verified "$XERCES_URL" "$XERCES_FILE" "$XERCES_SHA256"

BUILD_START=$(date +%s)
docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

docker run --rm -i --name "$CONTAINER_NAME" \
  -v "$SRC_DIR:/src:ro" \
  -v "$OUT_DIR:/out" \
  -e "APT_MIRROR=$APT_MIRROR" \
  ubuntu:22.04 bash -euo pipefail -s <<'INNER_EOF'
export DEBIAN_FRONTEND=noninteractive
sed -i \
  "s|http://archive.ubuntu.com/ubuntu|${APT_MIRROR}|g; s|http://security.ubuntu.com/ubuntu|${APT_MIRROR}|g" \
  /etc/apt/sources.list

T_APT0=$(date +%s)
apt-get update -qq
apt-get install -y -qq --no-install-recommends \
  build-essential cmake clang-15 g++ make patchelf gawk file \
  libboost-chrono-dev libboost-filesystem-dev libboost-iostreams-dev \
  libboost-program-options-dev libboost-serialization-dev libboost-system-dev \
  libboost-thread-dev libsqlite3-dev zlib1g-dev libbz2-dev
T_APT1=$(date +%s)
echo "[timing] apt_install=$((T_APT1 - T_APT0))s"

# TopPIC CMakeLists.txt forces clang/clang++; map them to clang-15
ln -sf /usr/bin/clang-15 /usr/local/bin/clang
ln -sf /usr/bin/clang++-15 /usr/local/bin/clang++
echo "[env] $(clang++ --version | head -n 1)"
echo "[env] $(g++ --version | head -n 1)"
echo "[env] $(ldd --version | head -n 1)"

# Base libraries guaranteed on stock Ubuntu 22.04 & 24.04 (never bundled):
#   glibc + dynamic linker + libstdc++ + libgcc_s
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

  # Iteratively collect transitive dependencies until fixed point
  local changed=1
  while [ "$changed" -eq 1 ]; do
    changed=0
    for target in "$bin_dir"/* "$lib_dir"/*.so*; do
      [ -f "$target" ] || continue
      [ -L "$target" ] && continue
      file -b "$target" | grep -q ELF || continue
      while IFS= read -r line; do
        local soname path
        soname=$(awk '{print $1}' <<< "$line")
        path=$(awk '{print $3}' <<< "$line")
        [ -n "$soname" ] || continue
        is_base_lib "$soname" && continue
        if [ ! -f "$path" ]; then
          echo "ERROR: unresolved dependency $soname for $target ($line)" >&2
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

  # Patch DT_RPATH on executables (--force-rpath so external LD_LIBRARY_PATH cannot hijack)
  for exe in "$bin_dir"/*; do
    [ -f "$exe" ] || continue
    file -b "$exe" | grep -q ELF || continue
    patchelf --force-rpath --set-rpath "$rpath_bin" "$exe"
  done

  # Patch DT_RPATH on bundled shared libs (skip prebuilt libonnxruntime which only needs base libs)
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

# =========================================================================
# 1. Build Percolator 3.08 (rel-3-08)
# =========================================================================
echo "=== [1/3] Building Percolator 3.08 ==="
T_PERC0=$(date +%s)
mkdir -p /tmp/build-perc /tmp/stage-perc
tar -xzf /src/percolator-rel-3-08.tar.gz -C /tmp
tar -xzf /src/eigen-3.4.0.tar.gz -C /tmp
cd /tmp/build-perc
cmake \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=/tmp/stage-perc \
  -DTARGET_ARCH=amd64 \
  -DGOOGLE_TEST=0 \
  -DWITHOUT_GTEST=ON \
  -DXML_SUPPORT=OFF \
  -DFETCHCONTENT_SOURCE_DIR_EIGEN=/tmp/eigen-3.4.0 \
  /tmp/percolator-rel-3-08
make -j"$(nproc)" percolator qvality
make install
cp -a /tmp/percolator-rel-3-08/license.txt /tmp/stage-perc/LICENSE
rm -rf /tmp/stage-perc/share /tmp/stage-perc/include
strip --strip-unneeded /tmp/stage-perc/bin/percolator /tmp/stage-perc/bin/qvality
bundle_libs /tmp/stage-perc/bin /tmp/stage-perc/lib '$ORIGIN/../lib'
T_PERC1=$(date +%s)
echo "[timing] percolator_build=$((T_PERC1 - T_PERC0))s"

echo "--- Percolator staged layout ---"
ls -lh /tmp/stage-perc/bin /tmp/stage-perc/lib
readelf -d /tmp/stage-perc/bin/percolator | grep -E "RPATH|RUNPATH|NEEDED"

tar --sort=name --owner=0 --group=0 --numeric-owner \
  -czf /out/percolator-3.08-ubuntu22.04-x86_64.tar.gz \
  -C /tmp/stage-perc .

# =========================================================================
# 2. Build lean Xerces-C 3.2.5 (no curl, no ICU -> avoids 32 extra libs)
# =========================================================================
echo "=== [2/3] Building lean Xerces-C 3.2.5 ==="
T_XERC0=$(date +%s)
tar -xzf /src/xerces-c-3.2.5.tar.gz -C /tmp
mkdir -p /tmp/build-xerces
cd /tmp/build-xerces
cmake \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=clang-15 \
  -DCMAKE_CXX_COMPILER=clang++-15 \
  -DCMAKE_INSTALL_PREFIX=/opt/xerces-lean \
  -DBUILD_SHARED_LIBS=ON \
  -Dnetwork=OFF \
  -Dtranscoder=gnuiconv \
  -DBUILD_TESTING=OFF \
  /tmp/xerces-c-3.2.5
make -j"$(nproc)"
make install
T_XERC1=$(date +%s)
echo "[timing] xerces_build=$((T_XERC1 - T_XERC0))s"
ldd /opt/xerces-lean/lib/libxerces-c-3.2.so

# =========================================================================
# 3. Build TopPIC Suite 1.8.1 (all 6 CLI tools, no Qt GUI)
# =========================================================================
echo "=== [3/3] Building TopPIC Suite 1.8.1 ==="
T_TOP0=$(date +%s)
tar -xzf /src/toppic-suite-v1.8.1.tar.gz -C /tmp

# Patch: upstream TopPIC 1.8.1 file_util::checkSpace() aborts if exec_dir contains whitespace
# (legacy GUI/shell guard), even though the Linux CLI uses std::filesystem directly without shell
# invocation. Return false on Linux so installation paths containing spaces work.
awk '
  /^bool checkSpace\(const std::string &dir\)\{/ {
    print
    print "#ifdef TOPPIC_LINUX"
    print "  (void)dir;"
    print "  return false;"
    print "#endif"
    next
  }
  { print }
' /tmp/toppic-suite-1.8.1/src/common/util/file_util.cpp > /tmp/file_util.cpp.patched
mv /tmp/file_util.cpp.patched /tmp/toppic-suite-1.8.1/src/common/util/file_util.cpp
echo "--- Patched checkSpace ---"
grep -A 6 "bool checkSpace" /tmp/toppic-suite-1.8.1/src/common/util/file_util.cpp

mkdir -p /tmp/toppic-suite-1.8.1/build /tmp/stage-toppic/bin /tmp/stage-toppic/lib/toppic /tmp/stage-toppic/etc/toppic
cd /tmp/toppic-suite-1.8.1/build
cmake \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS="-I/opt/xerces-lean/include" \
  -DCMAKE_EXE_LINKER_FLAGS="-L/opt/xerces-lean/lib -Wl,-rpath,/opt/xerces-lean/lib" \
  ..
make -j"$(nproc)" topfd toppic topindex topmg topdiff topdia

cp -a /tmp/toppic-suite-1.8.1/bin/{topfd,toppic,topindex,topmg,topdiff,topdia} /tmp/stage-toppic/bin/
cp -a /tmp/toppic-suite-1.8.1/lib/toppic/libonnxruntime.so.1.14.1 /tmp/stage-toppic/lib/toppic/
ln -sf libonnxruntime.so.1.14.1 /tmp/stage-toppic/lib/toppic/libonnxruntime.so
cp -a /tmp/toppic-suite-1.8.1/resources/. /tmp/stage-toppic/etc/toppic/
cp -a /tmp/toppic-suite-1.8.1/LICENSE /tmp/stage-toppic/LICENSE
strip --strip-unneeded /tmp/stage-toppic/bin/*
cp -L /opt/xerces-lean/lib/libxerces-c-3.2.so /tmp/stage-toppic/lib/toppic/libxerces-c-3.2.so
chmod 0755 /tmp/stage-toppic/lib/toppic/libxerces-c-3.2.so
bundle_libs /tmp/stage-toppic/bin /tmp/stage-toppic/lib/toppic '$ORIGIN/../lib/toppic'
T_TOP1=$(date +%s)
echo "[timing] toppic_build=$((T_TOP1 - T_TOP0))s"

echo "--- TopPIC staged layout ---"
ls -lh /tmp/stage-toppic/bin /tmp/stage-toppic/lib/toppic
readelf -d /tmp/stage-toppic/bin/topfd | grep -E "RPATH|RUNPATH|NEEDED"
readelf -d /tmp/stage-toppic/bin/toppic | grep -E "RPATH|RUNPATH|NEEDED"

tar --sort=name --owner=0 --group=0 --numeric-owner \
  -czf /out/toppic-suite-1.8.1-ubuntu22.04-x86_64.tar.gz \
  -C /tmp/stage-toppic .
INNER_EOF

BUILD_END=$(date +%s)
echo "=== Build complete in $((BUILD_END - BUILD_START))s ==="
ls -lh "$OUT_DIR"/*.tar.gz
sha256sum "$OUT_DIR"/*.tar.gz | tee "$OUT_DIR/SHA256SUMS"
