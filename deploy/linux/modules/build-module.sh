#!/usr/bin/env bash
# Unified host entrypoint for building MSRyzen Linux tool modules.
#
# Usage:
#   deploy/linux/modules/build-module.sh <module> [options]
#
# Modules (all default: false; installed on demand or via dependency closure):
#   Native:      toppic | openms | sage | fragpipe-open
#   Wine-backed: wine | raw-converter | informed-proteomics
#   Runtimes:    stats-r | java21 | dotnet8
#
# Options:
#   --out-dir <dir>         Output directory (default: <repo>/dist/linux-modules)
#   --cache-dir <dir>       Host cache dir (micromamba pkgs, wine downloads)
#   --wintools <tar>        Path to wintools.tar (ProteoWizard_Win, InformedProteomics)
#   --toppic-tar <tar>      Path to toppic-suite-1.8.1-ubuntu22.04-x86_64.tar.gz
#   --percolator-tar <tar>  Path to percolator-3.08-ubuntu22.04-x86_64.tar.gz
#   --micromamba <bin>      Path to pinned micromamba 2.10.0 binary (sha256 verified)
#   --build-image <img>     Container image for conda-based modules (default: ubuntu:22.04)
#   --container-name <name> Throwaway container name (default: msryzen-mod-<mod>-<pid>)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY_LINUX="$(cd "$HERE/.." && pwd)"
REPO="$(cd "$DEPLOY_LINUX/../.." && pwd)"

MODULE="${1:-}"
if [ -z "$MODULE" ] || [ "$MODULE" = "-h" ] || [ "$MODULE" = "--help" ]; then
  sed -n '2,20p' "$0"
  exit 0
fi
shift

OUT_DIR="$REPO/dist/linux-modules"
CACHE_DIR=""
WINTOOLS_TAR=""
TOPPIC_TAR=""
PERCOLATOR_TAR=""
MICROMAMBA_BIN="${MICROMAMBA_BIN:-}"
BUILD_IMAGE="${BUILD_IMAGE:-ubuntu:22.04}"
CONTAINER_NAME=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --cache-dir) CACHE_DIR="$2"; shift 2 ;;
    --wintools) WINTOOLS_TAR="$2"; shift 2 ;;
    --toppic-tar) TOPPIC_TAR="$2"; shift 2 ;;
    --percolator-tar) PERCOLATOR_TAR="$2"; shift 2 ;;
    --micromamba) MICROMAMBA_BIN="$2"; shift 2 ;;
    --build-image) BUILD_IMAGE="$2"; shift 2 ;;
    --container-name) CONTAINER_NAME="$2"; shift 2 ;;
    *) echo "ERROR: unknown option: $1" >&2; exit 2 ;;
  esac
done

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
abs_file() {
  [ -f "$1" ] || die "file not found: $1"
  printf '%s/%s' "$(cd "$(dirname "$1")" && pwd)" "$(basename "$1")"
}

mkdir -p "$OUT_DIR"
OUT_ABS="$(cd "$OUT_DIR" && pwd)"

# 1. wine delegates to build-wine-module.sh (no container needed).
if [ "$MODULE" = "wine" ]; then
  WINE_ARGS=(--out-dir "$OUT_ABS")
  if [ -n "$CACHE_DIR" ]; then
    WINE_ARGS+=(--cache-dir "$CACHE_DIR")
  fi
  exec bash "$DEPLOY_LINUX/wine/build-wine-module.sh" "${WINE_ARGS[@]}"
fi

# 2. Pure tarball assembly modules (no conda / container needed).
case "$MODULE" in
  raw-converter|informed-proteomics)
    [ -n "$WINTOOLS_TAR" ] || die "${MODULE} requires --wintools <wintools.tar>"
    WINTOOLS_ABS="$(abs_file "$WINTOOLS_TAR")"
    exec bash "$HERE/inner-build-module.sh" \
      --module "$MODULE" \
      --repo "$REPO" \
      --out "$OUT_ABS" \
      --wintools "$WINTOOLS_ABS" \
      --host-mode
    ;;
  toppic)
    [ -n "$TOPPIC_TAR" ] || die "toppic requires --toppic-tar <toppic-suite-1.8.1-ubuntu22.04-x86_64.tar.gz>"
    TOPPIC_ABS="$(abs_file "$TOPPIC_TAR")"
    exec bash "$HERE/inner-build-module.sh" \
      --module toppic \
      --repo "$REPO" \
      --out "$OUT_ABS" \
      --toppic-tar "$TOPPIC_ABS" \
      --host-mode
    ;;
esac

# 3. Conda-based modules run inside a clean ubuntu:22.04 container from explicit locks.
case "$MODULE" in
  openms|sage|fragpipe-open|stats-r|java21|dotnet8) ;;
  *) die "unsupported module: $MODULE" ;;
esac

if [ "$MODULE" = "fragpipe-open" ]; then
  [ -n "$PERCOLATOR_TAR" ] || die "fragpipe-open requires --percolator-tar <percolator-3.08-ubuntu22.04-x86_64.tar.gz>"
  PERCOLATOR_ABS="$(abs_file "$PERCOLATOR_TAR")"
fi

MICROMAMBA_VERSION="2.10.0"
MICROMAMBA_SHA256="701f39c06f8e6a670a0e186c8479b9e5c0502a2f0cda6cef65d83bdd2875e8bd"
MICROMAMBA_URL="https://micro.mamba.pm/api/micromamba/linux-64/${MICROMAMBA_VERSION}"

CA_BUNDLE=""
for cand in /etc/ssl/certs/ca-certificates.crt /etc/pki/tls/certs/ca-bundle.crt; do
  if [ -r "$cand" ]; then CA_BUNDLE="$cand"; break; fi
done
[ -n "$CA_BUNDLE" ] || die "host CA certificate bundle not found"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

resolve_micromamba() {
  if [ -n "$MICROMAMBA_BIN" ]; then
    [ -x "$MICROMAMBA_BIN" ] || die "MICROMAMBA_BIN not executable: $MICROMAMBA_BIN"
    echo "${MICROMAMBA_SHA256}  ${MICROMAMBA_BIN}" | sha256sum -c --quiet - \
      || die "MICROMAMBA_BIN sha256 mismatch"
    abs_file "$MICROMAMBA_BIN"
    return
  fi
  if [ -n "$CACHE_DIR" ] && [ -x "$CACHE_DIR/micromamba-${MICROMAMBA_VERSION}" ]; then
    if echo "${MICROMAMBA_SHA256}  $CACHE_DIR/micromamba-${MICROMAMBA_VERSION}" | sha256sum -c --quiet - 2>/dev/null; then
      abs_file "$CACHE_DIR/micromamba-${MICROMAMBA_VERSION}"
      return
    fi
  fi
  local dest="$TMP_DIR/micromamba"
  curl -fsSL "$MICROMAMBA_URL" | tar -xj -C "$TMP_DIR" bin/micromamba
  mv "$TMP_DIR/bin/micromamba" "$dest"
  chmod 0755 "$dest"
  echo "${MICROMAMBA_SHA256}  ${dest}" | sha256sum -c --quiet - \
    || die "downloaded micromamba sha256 mismatch"
  if [ -n "$CACHE_DIR" ]; then
    mkdir -p "$CACHE_DIR"
    cp "$dest" "$CACHE_DIR/micromamba-${MICROMAMBA_VERSION}"
    abs_file "$CACHE_DIR/micromamba-${MICROMAMBA_VERSION}"
    return
  fi
  echo "$dest"
}

MM_HOST="$(resolve_micromamba)"
CONTAINER_NAME="${CONTAINER_NAME:-msryzen-mod-${MODULE}-$$}"

DOCKER_ARGS=(
  run --rm
  --name "$CONTAINER_NAME"
  -v "$REPO:/src/repo:ro"
  -v "$MM_HOST:/usr/local/bin/micromamba:ro"
  -v "$CA_BUNDLE:/etc/ssl/certs/ca-certificates.crt:ro"
  -v "$OUT_ABS:/out"
  -e "HOST_UID=$(id -u)"
  -e "HOST_GID=$(id -g)"
)

INNER_ARGS=(--module "$MODULE" --repo /src/repo --out /out)

if [ "$MODULE" = "fragpipe-open" ]; then
  DOCKER_ARGS+=(-v "${PERCOLATOR_ABS}:/in/percolator.tar.gz:ro")
  INNER_ARGS+=(--percolator-tar /in/percolator.tar.gz)
fi

if [ -n "$CACHE_DIR" ]; then
  mkdir -p "$CACHE_DIR"
  CACHE_ABS="$(cd "$CACHE_DIR" && pwd)"
  DOCKER_ARGS+=(-v "$CACHE_ABS:/cache" -e "CACHE_MOUNTED=1")
fi

# Forward proxy env vars; use --network host when proxy points at loopback.
USE_HOST_NET=0
for var in HTTP_PROXY HTTPS_PROXY NO_PROXY http_proxy https_proxy no_proxy; do
  if [ -n "${!var:-}" ]; then
    DOCKER_ARGS+=(-e "${var}=${!var}")
    case "${!var}" in
      *127.0.0.1*|*localhost*) USE_HOST_NET=1 ;;
    esac
  fi
done
if [ "$USE_HOST_NET" -eq 1 ]; then
  DOCKER_ARGS+=(--network host)
fi

printf '==> Building Linux tool module %s (image=%s)\n' "$MODULE" "$BUILD_IMAGE"
docker "${DOCKER_ARGS[@]}" "$BUILD_IMAGE" bash /src/repo/deploy/linux/modules/inner-build-module.sh "${INNER_ARGS[@]}"
