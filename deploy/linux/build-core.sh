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
#   PACKS_OFFLINE_DIR Optional pre-built packs-offline/ directory (verified before bundling);
#                     when omitted, built on the host via `python3 -m deploy.packer --preinstall --execute`.
#   PYTHON_BIN      Optional interpreter used to run deploy.packer. It must already provide the
#                   locked requirements (zstandard, pyyaml). Default: a host-side core env created
#                   from core.lock with the pinned micromamba (no solver) plus requirements.lock
#                   installed with --require-hashes; no system Python packages are needed.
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
PACKS_OFFLINE_DIR="${PACKS_OFFLINE_DIR:-}"
PYTHON_BIN="${PYTHON_BIN:-}"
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

# Host-side packer interpreter: locked core env (core.lock, no solver) + requirements.lock with hashes.
create_locked_packer_env() {
  local env_dir="$TMP_DIR/packer-env"
  local root="${CACHE_DIR:+$(mkdir -p "$CACHE_DIR/mamba-root-host" && cd "$CACHE_DIR/mamba-root-host" && pwd)}"
  root="${root:-$TMP_DIR/mamba-root}"
  printf '==> Creating locked host packer environment from core.lock + requirements.lock\n' >&2
  MAMBA_ROOT_PREFIX="$root" "$MM_HOST" create -y --no-rc -p "$env_dir" -f "$HERE/core.lock" >&2 \
    || die "failed to create host packer environment from core.lock"
  git -C "$REPO" show HEAD:requirements.lock > "$TMP_DIR/requirements.lock"
  "$env_dir/bin/python" -I -m pip install --require-hashes --no-deps --no-build-isolation \
    --disable-pip-version-check -r "$TMP_DIR/requirements.lock" >&2 \
    || die "failed to install requirements.lock (--require-hashes) into host packer environment"
  echo "$env_dir/bin/python"
}

if [ -z "$PYTHON_BIN" ]; then
  PYTHON_BIN="$(create_locked_packer_env)"
fi
command -v "$PYTHON_BIN" >/dev/null 2>&1 || die "packer Python interpreter not found or not executable: $PYTHON_BIN"
"$PYTHON_BIN" -I -c 'import zstandard, yaml' >/dev/null 2>&1 \
  || die "packer interpreter $PYTHON_BIN lacks locked dependencies (zstandard, pyyaml); unset PYTHON_BIN to use the locked environment"

if [ -n "$PACKS_OFFLINE_DIR" ]; then
  [ -d "$PACKS_OFFLINE_DIR" ] || die "PACKS_OFFLINE_DIR not found: $PACKS_OFFLINE_DIR"
  PACKS_OFFLINE_HOST="$(cd "$PACKS_OFFLINE_DIR" && pwd)"
else
  PACKS_OFFLINE_HOST="$OUT_ABS/packs-offline"
  mkdir -p "$PACKS_OFFLINE_HOST"
  printf '==> Packing preinstalled offline tool packs on host -> %s\n' "$PACKS_OFFLINE_HOST"
  PYTHONPATH="$REPO" "$PYTHON_BIN" -m deploy.packer \
    --platform linux-64 \
    --packs-dir "$REPO/packs" \
    --preinstall \
    --execute \
    --out "$PACKS_OFFLINE_HOST"
fi

printf '==> Verifying packs-offline directory against preinstall.yml\n'
PYTHONPATH="$REPO" "$PYTHON_BIN" -m deploy.packer \
  --platform linux-64 \
  --packs-dir "$REPO/packs" \
  --preinstall \
  --verify "$PACKS_OFFLINE_HOST"

DOCKER_ARGS=(
  run --rm
  --name "$CONTAINER_NAME"
  -v "$REPO:/src/repo:ro"
  "${VIEWER_MOUNT[@]}"
  -v "$MM_HOST:/usr/local/bin/micromamba:ro"
  -v "$CA_BUNDLE:/etc/ssl/certs/ca-certificates.crt:ro"
  -v "$PACKS_OFFLINE_HOST:/src/packs-offline:ro"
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
