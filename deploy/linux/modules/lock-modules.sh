#!/usr/bin/env bash
# Regenerate explicit linux-64 conda lock files (URL + sha256) for all tool modules
# from deploy/linux/modules/specs/*.spec.yml using pinned micromamba 2.10.0.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY_LINUX="$(cd "$HERE/.." && pwd)"
SPECS_DIR="$HERE/specs"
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
      || die "MICROMAMBA_BIN sha256 mismatch (expected ${MICROMAMBA_SHA256})"
    echo "$bin"
    return
  fi
  local tmp_dir="$1"
  local out="$tmp_dir/micromamba"
  curl -fsSL "$MICROMAMBA_URL" | tar -xj -C "$tmp_dir" bin/micromamba
  mv "$tmp_dir/bin/micromamba" "$out"
  chmod 0755 "$out"
  echo "${MICROMAMBA_SHA256}  ${out}" | sha256sum -c --quiet - \
    || die "downloaded micromamba sha256 mismatch"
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
  local spec="$SPECS_DIR/${name}.spec.yml"
  local out="$SPECS_DIR/${name}.lock"
  [ -f "$spec" ] || die "missing spec: $spec"
  printf '==> Locking %s -> %s (micromamba %s)\n' "${name}.spec.yml" "${name}.lock" "$MM_VER"
  "$MM" create -y --no-rc --dry-run --json \
    --platform linux-64 \
    -p "$TMP_DIR/env-${name}" \
    -f "$spec" \
    | "$PY" "$DEPLOY_LINUX/payload_tool.py" write-conda-lock \
        --spec "$spec" \
        --out "$out" \
        --generator "micromamba ${MM_VER}"
}

if [ "$#" -gt 0 ]; then
  for target in "$@"; do
    lock_one "$target"
  done
else
  for target in openms sage philosopher easypqp stats-r java21 dotnet8; do
    lock_one "$target"
  done
fi
printf '==> Module lock files updated under %s\n' "$SPECS_DIR"
