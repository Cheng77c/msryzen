#!/usr/bin/env bash
# Regenerate explicit linux-64 conda lock files (URL + sha256) from *.spec.yml
# using micromamba. No environments are installed; solves via --dry-run --json.
#
# Environment:
#   MICROMAMBA_BIN    Optional path to pinned micromamba binary (checked by sha256).
#   MAMBA_ROOT_PREFIX Optional cache root for repodata.
#   PYTHON_BIN        Python 3.12+ binary for formatting locks (default: python3).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON_BIN:-python3}"

MICROMAMBA_VERSION="2.10.0"
MICROMAMBA_SHA256="701f39c06f8e6a670a0e186c8479b9e5c0502a2f0cda6cef65d83bdd2875e8bd"
MICROMAMBA_URL="https://micro.mamba.pm/api/micromamba/linux-64/${MICROMAMBA_VERSION}"

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

resolve_micromamba() {
  local bin="${MICROMAMBA_BIN:-}"
  if [ -n "$bin" ]; then
    [ -x "$bin" ] || die "MICROMAMBA_BIN is not executable: $bin"
    echo "${MICROMAMBA_SHA256}  ${bin}" | sha256sum -c --quiet - \
      || die "MICROMAMBA_BIN sha256 mismatch (expected ${MICROMAMBA_SHA256} for micromamba ${MICROMAMBA_VERSION})"
    echo "$bin"
    return
  fi
  local tmp_dir="$1"
  local out="$tmp_dir/micromamba"
  curl -fsSL "$MICROMAMBA_URL" | tar -xj -C "$tmp_dir" bin/micromamba
  mv "$tmp_dir/bin/micromamba" "$out"
  chmod 0755 "$out"
  echo "${MICROMAMBA_SHA256}  ${out}" | sha256sum -c --quiet - \
    || die "downloaded micromamba sha256 mismatch (expected ${MICROMAMBA_SHA256})"
  echo "$out"
}

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

MM="$(resolve_micromamba "$TMP_DIR")"
MM_VER="$("$MM" --version)"
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$TMP_DIR/mamba}"
export MAMBA_NO_BANNER=1

lock_one() {
  local name="$1"
  local spec="$HERE/${name}.spec.yml"
  local out="$HERE/${name}.lock"
  [ -f "$spec" ] || die "missing spec: $spec"
  printf '==> Locking %s -> %s (micromamba %s)\n' "${name}.spec.yml" "${name}.lock" "$MM_VER"
  "$MM" create -y --no-rc --dry-run --json \
    --platform linux-64 \
    -c conda-forge --override-channels \
    -p "$TMP_DIR/env-${name}" \
    -f "$spec" \
    | "$PY" "$HERE/payload_tool.py" write-conda-lock \
        --spec "$spec" \
        --out "$out" \
        --generator "micromamba ${MM_VER}"
}

lock_one core
lock_one viewer
lock_one build-tools
printf '==> All lock files updated under %s\n' "$HERE"
