#!/usr/bin/env bash
# Inner build driver for Linux runtime modules (invoked by build-module.sh).
set -euo pipefail

MODULE=""
REPO=""
OUT=""
HOST_MODE=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --module) MODULE="$2"; shift 2 ;;
    --repo) REPO="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --host-mode) HOST_MODE=1; shift ;;
    *) echo "ERROR: unknown argument: $1" >&2; exit 2 ;;
  esac
done

DEPLOY="$REPO/deploy/linux"
MOD_DIR="$DEPLOY/modules"
SPECS="$MOD_DIR/specs"
LIC_SRC="$MOD_DIR/licenses"
PAYLOAD_TOOL="$DEPLOY/payload_tool.py"
MODULE_TOOL="$MOD_DIR/module_tool.py"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/msryzen-mod-${MODULE}.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

STAGE="$WORK/stage"
mkdir -p "$STAGE/licenses" "$OUT"

export LANG="C.UTF-8"
export LC_ALL="C.UTF-8"
export PYTHONNOUSERSITE="1"

step() { printf '\n==> [%s] %s\n' "$MODULE" "$*"; }

# Conda environment setup (only when not in host-mode).
setup_build_tools() {
  if [ "${CACHE_MOUNTED:-0}" = "1" ]; then
    CACHE="/cache"
  else
    CACHE="$WORK/cache"
  fi
  export HOME="$WORK/build-home"
  export MAMBA_ROOT_PREFIX="$CACHE/mamba"
  export MAMBA_NO_BANNER="1"
  mkdir -p "$HOME" "$WORK/envs" "$MAMBA_ROOT_PREFIX"

  step "Create locked build-tools environment"
  BUILD_TOOLS="$WORK/envs/build-tools"
  micromamba create -y --no-rc -p "$BUILD_TOOLS" -f "$DEPLOY/build-tools.lock"
  BT_PY="$BUILD_TOOLS/bin/python"
  "$BT_PY" -I "$PAYLOAD_TOOL" verify-conda-lock --env-dir "$BUILD_TOOLS" --lock "$DEPLOY/build-tools.lock"
  CONDA_PACK="$BUILD_TOOLS/bin/conda-pack"
  PIGZ="$BUILD_TOOLS/bin/pigz"
}

pack_locked_conda_env() {
  local lock_name="$1"
  local dest_subdir="$2"
  local lock_file="$SPECS/${lock_name}.lock"
  local env_dir="$WORK/envs/${lock_name}"
  local packed="$WORK/${lock_name}.tar.gz"

  step "Create locked conda env ${lock_name} from ${lock_name}.lock"
  micromamba create -y --no-rc -p "$env_dir" -f "$lock_file"
  "$BT_PY" -I "$PAYLOAD_TOOL" verify-conda-lock --env-dir "$env_dir" --lock "$lock_file"

  step "conda-pack ${lock_name} -> ${dest_subdir}/"
  "$CONDA_PACK" -p "$env_dir" -o "$packed" \
    --format tar.gz --compress-level 1 --n-threads 4 \
    --ignore-missing-files --force
  mkdir -p "$STAGE/$dest_subdir"
  tar -xzf "$packed" -C "$STAGE/$dest_subdir"
  rm -f "$packed"
}

finalize_module() {
  local spec_json="$1"
  local py_bin="$2"
  local gzip_cmd="$3"

  step "Compute digest and write manifest.json"
  local digest
  digest="$("$py_bin" "$MODULE_TOOL" write-manifest --stage-dir "$STAGE" --spec "$spec_json")"
  local tarball_name="${MODULE}-${digest}.tar.gz"
  local tarball_path="$OUT/$tarball_name"
  local tmp_tar="$WORK/$tarball_name"

  step "Pack deterministic module tarball $tarball_name"
  tar --sort=name --owner=0 --group=0 --numeric-owner --mtime='@0' -C "$STAGE" -cf - . \
    | $gzip_cmd > "$tmp_tar"
  chmod 0644 "$tmp_tar"
  mv -f "$tmp_tar" "$tarball_path"

  local sha
  sha="$(sha256sum "$tarball_path" | awk '{print $1}')"
  printf '%s  %s\n' "$sha" "$tarball_name" > "$OUT/${tarball_name}.sha256"
  chmod 0644 "$OUT/${tarball_name}.sha256"

  "$py_bin" "$MODULE_TOOL" write-fragment \
    --manifest "$STAGE/manifest.json" \
    --tarball "$tarball_path" \
    --out "$OUT/${MODULE}-module.json"

  if [ "$HOST_MODE" -eq 0 ] && [ -n "${HOST_UID:-}" ] && [ -n "${HOST_GID:-}" ]; then
    chown "${HOST_UID}:${HOST_GID}" "$tarball_path" "$OUT/${tarball_name}.sha256" "$OUT/${MODULE}-module.json"
  fi
  ls -lh "$tarball_path" "$OUT/${MODULE}-module.json"
}

SPEC_JSON="$WORK/module-spec.json"

case "$MODULE" in
  stats-r)
    setup_build_tools
    pack_locked_conda_env "stats-r" "r"
    step "Quote R wrapper path assignments for paths with spaces"
    "$BT_PY" "$MODULE_TOOL" quote-r-wrappers --r-dir "$STAGE/r"
    cp "$LIC_SRC/r-GPL-3.0.txt" "$STAGE/licenses/"
    chmod 0644 "$STAGE/licenses/"*

    cat > "$SPEC_JSON" <<'EOF'
{
  "name": "stats-r",
  "version": "4.3.3+limma-3.58.1",
  "depends": [],
  "default": false,
  "vendor_licenses": [],
  "conda_envs": ["r"],
  "roots": {},
  "env": {},
  "env_paths": {
    "R_HOME": "r/lib/R"
  },
  "runtimes": {
    "rscript": {
      "binary": "r/bin/Rscript",
      "version": "4.3.3+limma-3.58.1",
      "license": "GPL-2.0-or-later",
      "license_file": "licenses/r-GPL-3.0.txt"
    }
  },
  "tools": {}
}
EOF
    finalize_module "$SPEC_JSON" "$BT_PY" "$PIGZ -n -4"
    ;;

  java21)
    setup_build_tools
    pack_locked_conda_env "java21" "java"
    cp "$LIC_SRC/openjdk-GPL-2.0-CE.txt" "$STAGE/licenses/"
    chmod 0644 "$STAGE/licenses/"*

    cat > "$SPEC_JSON" <<'EOF'
{
  "name": "java21",
  "version": "21.0.9",
  "depends": [],
  "default": false,
  "vendor_licenses": [],
  "conda_envs": ["java"],
  "roots": {},
  "env": {},
  "env_paths": {
    "JAVA_HOME": "java"
  },
  "runtimes": {
    "java": {
      "binary": "java/bin/java",
      "version": "21.0.9",
      "license": "GPL-2.0-only WITH Classpath-exception-2.0",
      "license_file": "licenses/openjdk-GPL-2.0-CE.txt"
    }
  },
  "tools": {}
}
EOF
    finalize_module "$SPEC_JSON" "$BT_PY" "$PIGZ -n -4"
    ;;

  dotnet8)
    setup_build_tools
    pack_locked_conda_env "dotnet8" "dotnet"
    cp "$LIC_SRC/dotnet-MIT.txt" "$STAGE/licenses/"
    chmod 0644 "$STAGE/licenses/"*

    cat > "$SPEC_JSON" <<'EOF'
{
  "name": "dotnet8",
  "version": "8.0.34",
  "depends": [],
  "default": false,
  "vendor_licenses": [],
  "conda_envs": ["dotnet"],
  "roots": {},
  "env": {},
  "env_paths": {
    "DOTNET_ROOT": "dotnet/lib/dotnet"
  },
  "runtimes": {
    "dotnet": {
      "binary": "dotnet/lib/dotnet/dotnet",
      "version": "8.0.34",
      "license": "MIT",
      "license_file": "licenses/dotnet-MIT.txt"
    }
  },
  "tools": {}
}
EOF
    finalize_module "$SPEC_JSON" "$BT_PY" "$PIGZ -n -4"
    ;;

  *)
    echo "ERROR: unknown module: $MODULE" >&2
    exit 2
    ;;
esac
