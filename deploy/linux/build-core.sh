#!/usr/bin/env bash
# Build the Linux core runtime payload set inside a throwaway ubuntu:22.04 container.
#
# Produces in OUT_DIR (ready to unpack into runtime-<version>-<digest>/):
#   core.tar.gz, viewer-env.tar.gz, app.tar.gz, chatui.tar.gz, viewer.tar.gz,
#   bundle.json, files.sha256
#
# Environment:
#   BUNDLE_VERSION  Product version recorded in VERSION and bundle.json (default: 0.2.0-beta.1).
#   VIEWER_SRC      Required path to proteo-viewer directory or .tar archive.
#   OUT_DIR         Output directory for payload files (default: <repo>/dist/linux-core).
#   CACHE_DIR       Optional host cache directory (mamba pkgs, pip cache, pnpm store).
#   MICROMAMBA_BIN  Optional path to pinned micromamba 2.10.0 binary (verified by sha256).
#   BUILD_IMAGE     Build container image (default: ubuntu:22.04).
#   CONTAINER_NAME  Throwaway container name (default: msryzen-core-build-<pid>).
#   HTTP_PROXY / HTTPS_PROXY / NO_PROXY  Optional proxy settings forwarded into the container.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HERE="$REPO/deploy/linux"

BUNDLE_VERSION="${BUNDLE_VERSION:-0.2.0-beta.1}"
VIEWER_SRC="${VIEWER_SRC:-}"
OUT_DIR="${OUT_DIR:-$REPO/dist/linux-core}"
CACHE_DIR="${CACHE_DIR:-}"
BUILD_IMAGE="${BUILD_IMAGE:-ubuntu:22.04}"
CONTAINER_NAME="${CONTAINER_NAME:-msryzen-core-build-$$}"

MICROMAMBA_VERSION="2.10.0"
MICROMAMBA_SHA256="701f39c06f8e6a670a0e186c8479b9e5c0502a2f0cda6cef65d83bdd2875e8bd"
MICROMAMBA_URL="https://micro.mamba.pm/api/micromamba/linux-64/${MICROMAMBA_VERSION}"

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

# Refuse dirty git trees so git archive HEAD always matches committed inputs and lock files.
if [ -n "$(git -C "$REPO" status --porcelain)" ]; then
  die "git working tree is dirty in $REPO; commit or stash changes before building"
fi
SOURCE_COMMIT="$(git -C "$REPO" rev-parse HEAD)"

for req in "$HERE/core.lock" "$HERE/viewer.lock" "$HERE/build-tools.lock" "$REPO/requirements.lock"; do
  [ -f "$req" ] || die "missing required lock file: $req"
done

VIEWER_MOUNT=()
if [ -z "$VIEWER_SRC" ]; then
  die "VIEWER_SRC must be set to a proteo-viewer directory or .tar archive"
elif [ -d "$VIEWER_SRC" ]; then
  VIEWER_MOUNT=(-v "$(cd "$VIEWER_SRC" && pwd):/src/viewer:ro" -e "VIEWER_MOUNT_KIND=dir")
elif [ -f "$VIEWER_SRC" ]; then
  VIEWER_ABS="$(cd "$(dirname "$VIEWER_SRC")" && pwd)/$(basename "$VIEWER_SRC")"
  VIEWER_MOUNT=(-v "$VIEWER_ABS:/src/viewer.tar:ro" -e "VIEWER_MOUNT_KIND=tar")
else
  die "viewer source not found: $VIEWER_SRC"
fi

CA_BUNDLE=""
for cand in /etc/ssl/certs/ca-certificates.crt /etc/pki/tls/certs/ca-bundle.crt; do
  if [ -r "$cand" ]; then
    CA_BUNDLE="$cand"
    break
  fi
done
[ -n "$CA_BUNDLE" ] || die "host CA certificate bundle not found"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

resolve_micromamba() {
  local bin="${MICROMAMBA_BIN:-}"
  if [ -n "$bin" ]; then
    [ -x "$bin" ] || die "MICROMAMBA_BIN is not executable: $bin"
    echo "${MICROMAMBA_SHA256}  ${bin}" | sha256sum -c --quiet - \
      || die "MICROMAMBA_BIN sha256 mismatch (expected ${MICROMAMBA_SHA256})"
    echo "$(cd "$(dirname "$bin")" && pwd)/$(basename "$bin")"
    return
  fi
  local dest="$TMP_DIR/micromamba"
  if [ -n "$CACHE_DIR" ] && [ -x "$CACHE_DIR/micromamba-${MICROMAMBA_VERSION}" ]; then
    if echo "${MICROMAMBA_SHA256}  $CACHE_DIR/micromamba-${MICROMAMBA_VERSION}" | sha256sum -c --quiet - 2>/dev/null; then
      echo "$(cd "$CACHE_DIR" && pwd)/micromamba-${MICROMAMBA_VERSION}"
      return
    fi
  fi
  curl -fsSL "$MICROMAMBA_URL" | tar -xj -C "$TMP_DIR" bin/micromamba
  mv "$TMP_DIR/bin/micromamba" "$dest"
  chmod 0755 "$dest"
  echo "${MICROMAMBA_SHA256}  ${dest}" | sha256sum -c --quiet - \
    || die "downloaded micromamba sha256 mismatch"
  if [ -n "$CACHE_DIR" ]; then
    mkdir -p "$CACHE_DIR"
    cp "$dest" "$CACHE_DIR/micromamba-${MICROMAMBA_VERSION}"
    echo "$(cd "$CACHE_DIR" && pwd)/micromamba-${MICROMAMBA_VERSION}"
    return
  fi
  echo "$dest"
}

MM_HOST="$(resolve_micromamba)"

mkdir -p "$OUT_DIR"
OUT_ABS="$(cd "$OUT_DIR" && pwd)"

DOCKER_ARGS=(
  run --rm
  --name "$CONTAINER_NAME"
  -v "$REPO:/src/repo:ro"
  "${VIEWER_MOUNT[@]}"
  -v "$MM_HOST:/usr/local/bin/micromamba:ro"
  -v "$CA_BUNDLE:/etc/ssl/certs/ca-certificates.crt:ro"
  -v "$OUT_ABS:/out"
  -e "BUNDLE_VERSION=$BUNDLE_VERSION"
  -e "SOURCE_COMMIT=$SOURCE_COMMIT"
  -e "HOST_UID=$(id -u)"
  -e "HOST_GID=$(id -g)"
)

if [ -n "$CACHE_DIR" ]; then
  mkdir -p "$CACHE_DIR"
  CACHE_ABS="$(cd "$CACHE_DIR" && pwd)"
  DOCKER_ARGS+=(-v "$CACHE_ABS:/cache" -e "CACHE_MOUNTED=1")
fi

for var in HTTP_PROXY HTTPS_PROXY NO_PROXY http_proxy https_proxy no_proxy; do
  if [ -n "${!var:-}" ]; then
    DOCKER_ARGS+=(-e "${var}=${!var}")
  fi
done

printf '==> Building Linux core payload (version=%s commit=%s image=%s)\n' \
  "$BUNDLE_VERSION" "${SOURCE_COMMIT:0:12}" "$BUILD_IMAGE"

docker "${DOCKER_ARGS[@]}" "$BUILD_IMAGE" bash /src/repo/deploy/linux/inner-build.sh
