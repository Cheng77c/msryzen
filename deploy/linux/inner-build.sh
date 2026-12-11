#!/usr/bin/env bash
# Container-side build driver executed inside a clean ubuntu:22.04 container
# by deploy/linux/build-core.sh.
set -euo pipefail

REPO="/src/repo"
DEPLOY="$REPO/deploy/linux"
TOOL="$DEPLOY/payload_tool.py"
WORK="/work"
OUT="/out"
META="$WORK/meta"

if [ "${CACHE_MOUNTED:-0}" = "1" ]; then
  CACHE="/cache"
else
  CACHE="$WORK/cache"
fi

# Isolate build environment so host home or user site-packages can never leak in.
export HOME="$WORK/build-home"
export PYTHONNOUSERSITE="1"
export PIP_CONFIG_FILE="/dev/null"
export PIP_DISABLE_PIP_VERSION_CHECK="1"
export PIP_USER="0"
export MAMBA_ROOT_PREFIX="$CACHE/mamba"
export MAMBA_NO_BANNER="1"
export PIP_CACHE_DIR="$CACHE/pip"
export PNPM_STORE_DIR="$CACHE/pnpm-store"
export NEXT_TELEMETRY_DISABLED="1"
export CI="true"
export LANG="C.UTF-8"
export LC_ALL="C.UTF-8"
export TMPDIR="$WORK/tmp"

mkdir -p "$HOME" "$WORK/envs" "$WORK/stage" "$META" "$TMPDIR" "$MAMBA_ROOT_PREFIX" "$PIP_CACHE_DIR" "$PNPM_STORE_DIR"

step() { printf '\n==> %s\n' "$*"; }

# [0] Create locked build-tools environment (no apt-get, no solver).
step "[0] Create locked build-tools environment"
BUILD_TOOLS="$WORK/envs/build-tools"
micromamba create -y --no-rc -p "$BUILD_TOOLS" -f "$DEPLOY/build-tools.lock"
BT_PY="$BUILD_TOOLS/bin/python"
"$BT_PY" -I "$TOOL" verify-conda-lock --env-dir "$BUILD_TOOLS" --lock "$DEPLOY/build-tools.lock"

GIT="$BUILD_TOOLS/bin/git"
UV="$BUILD_TOOLS/bin/uv"
CONDA_PACK="$BUILD_TOOLS/bin/conda-pack"
PIGZ="$BUILD_TOOLS/bin/pigz"
PNPM="$BUILD_TOOLS/bin/pnpm"

git_repo() { "$GIT" -c safe.directory="$REPO" -C "$REPO" "$@"; }

# Verify repository commit matches host pre-flight check.
INNER_COMMIT="$(git_repo rev-parse HEAD)"
if [ "$INNER_COMMIT" != "$SOURCE_COMMIT" ]; then
  printf 'ERROR: HEAD commit mismatch inside container (%s != %s)\n' "$INNER_COMMIT" "$SOURCE_COMMIT" >&2
  exit 1
fi

# [1] Validate and locate viewer source.
step "[1] Validate viewer source"
if [ "${VIEWER_MOUNT_KIND:-dir}" = "tar" ]; then
  VIEWER_DIR="$WORK/viewer-src"
  mkdir -p "$VIEWER_DIR"
  tar -xf /src/viewer.tar -C "$VIEWER_DIR"
else
  VIEWER_DIR="/src/viewer"
fi
SCHEMA_SQL="$("$BT_PY" -I "$TOOL" verify-viewer-source --src "$VIEWER_DIR")"

# [2] Create core conda env strictly from core.lock (no solver).
step "[2] Create core conda environment from core.lock"
CORE_ENV="$WORK/envs/core"
micromamba create -y --no-rc -p "$CORE_ENV" -f "$DEPLOY/core.lock"
"$BT_PY" -I "$TOOL" verify-conda-lock --env-dir "$CORE_ENV" --lock "$DEPLOY/core.lock"
"$BT_PY" -I "$TOOL" snapshot-dists --env-dir "$CORE_ENV" --out "$WORK/core-base-dists.json"

CORE_PY_VER="$("$CORE_ENV/bin/python" -I -c 'import platform; print(platform.python_version())')"
CORE_NODE_VER="$("$CORE_ENV/bin/node" --version | sed 's/^v//')"
CORE_PG_VER="$("$CORE_ENV/bin/postgres" --version | awk '{print $NF}')"
printf 'core runtime versions: python=%s nodejs=%s postgresql=%s\n' "$CORE_PY_VER" "$CORE_NODE_VER" "$CORE_PG_VER"

# [3] Install hashed backend requirements into core without build isolation or user site.
step "[3] Pip install requirements.lock into core"
git_repo show HEAD:requirements.lock > "$WORK/requirements.lock"
"$CORE_ENV/bin/python" -I -m pip install \
  --retries 5 --timeout 60 \
  --require-hashes --no-deps --no-build-isolation \
  --disable-pip-version-check \
  -r "$WORK/requirements.lock"
"$BT_PY" -I "$TOOL" verify-pip-lock \
  --env-dir "$CORE_ENV" \
  --requirements "$WORK/requirements.lock" \
  --base-dists "$WORK/core-base-dists.json"

# [4] Pack core environment.
step "[4] conda-pack core -> core.tar.gz"
"$CONDA_PACK" -p "$CORE_ENV" -o "$OUT/core.tar.gz" \
  --format tar.gz --compress-level 4 --n-threads 8 \
  --ignore-missing-files --force
chmod 0644 "$OUT/core.tar.gz"

# [5] Create viewer-env strictly from viewer.lock + hashed uv export.
step "[5] Create viewer-env from viewer.lock and viewer uv.lock"
VIEWER_ENV="$WORK/envs/viewer-env"
micromamba create -y --no-rc -p "$VIEWER_ENV" -f "$DEPLOY/viewer.lock"
"$BT_PY" -I "$TOOL" verify-conda-lock --env-dir "$VIEWER_ENV" --lock "$DEPLOY/viewer.lock"
"$BT_PY" -I "$TOOL" snapshot-dists --env-dir "$VIEWER_ENV" --out "$WORK/viewer-base-dists.json"

VIEWER_PY_VER="$("$VIEWER_ENV/bin/python" -I -c 'import platform; print(platform.python_version())')"
(cd "$VIEWER_DIR/back" && "$UV" export --frozen --no-dev --format requirements-txt --no-emit-project) \
  > "$WORK/viewer-requirements.lock"
"$VIEWER_ENV/bin/python" -I -m pip install \
  --retries 5 --timeout 60 \
  --require-hashes --no-deps --no-build-isolation --only-binary=:all: \
  --disable-pip-version-check \
  -r "$WORK/viewer-requirements.lock"
"$BT_PY" -I "$TOOL" verify-pip-lock \
  --env-dir "$VIEWER_ENV" \
  --requirements "$WORK/viewer-requirements.lock" \
  --base-dists "$WORK/viewer-base-dists.json"

# [6] Pack viewer-env.
step "[6] conda-pack viewer-env -> viewer-env.tar.gz"
"$CONDA_PACK" -p "$VIEWER_ENV" -o "$OUT/viewer-env.tar.gz" \
  --format tar.gz --compress-level 4 --n-threads 8 \
  --ignore-missing-files --force
chmod 0644 "$OUT/viewer-env.tar.gz"

# [7] Build agent-chat-ui standalone with locked pnpm 10.5.1 and core nodejs 22.
step "[7] Build chatui standalone -> chatui.tar.gz"
CHATUI_SRC="$WORK/chatui-src"
CHATUI_STAGE="$WORK/stage/chatui"
mkdir -p "$CHATUI_SRC" "$CHATUI_STAGE/.next"
git_repo archive HEAD agent-chat-ui topdown_agent/schemas | tar -x -C "$CHATUI_SRC"
PNPM_VER="$(PATH="$CORE_ENV/bin:$BUILD_TOOLS/bin:/usr/bin:/bin" "$PNPM" --version)"
(
  cd "$CHATUI_SRC/agent-chat-ui"
  export PATH="$CORE_ENV/bin:$BUILD_TOOLS/bin:/usr/bin:/bin"
  unset NEXT_PUBLIC_API_URL || true
  "$PNPM" install --frozen-lockfile --config.store-dir="$PNPM_STORE_DIR"
  if ! "$PNPM" --config.store-dir="$PNPM_STORE_DIR" licenses list --prod --json > "$WORK/node-licenses.json"; then
    cat "$WORK/node-licenses.json" >&2 || true
    exit 1
  fi
  NEXT_OUTPUT_STANDALONE=1 NEXT_PUBLIC_ASSISTANT_ID="topdown_agent" "$PNPM" build
)
test -s "$CHATUI_SRC/agent-chat-ui/.next/standalone/server.js"
cp -a "$CHATUI_SRC/agent-chat-ui/.next/standalone/." "$CHATUI_STAGE/"
cp -a "$CHATUI_SRC/agent-chat-ui/.next/static" "$CHATUI_STAGE/.next/static"
if [ -d "$CHATUI_SRC/agent-chat-ui/public" ]; then
  cp -a "$CHATUI_SRC/agent-chat-ui/public" "$CHATUI_STAGE/public"
fi
NEXT_VER="$(PATH="$CORE_ENV/bin:/usr/bin:/bin" node -p "require('$CHATUI_SRC/agent-chat-ui/node_modules/next/package.json').version")"
tar -C "$CHATUI_STAGE" --sort=name --mtime='@0' --owner=0 --group=0 --numeric-owner -cf - . \
  | "$PIGZ" -n -4 > "$OUT/chatui.tar.gz"
chmod 0644 "$OUT/chatui.tar.gz"

# [8] Stage app/ from git archive HEAD + VERSION + generated licenses/ + preinstalled packs-offline/.
step "[8] Stage app + licenses + packs-offline -> app.tar.gz"
APP_STAGE="$WORK/stage/app"
mkdir -p "$APP_STAGE"
git_repo archive HEAD LICENSE NOTICE topdown_agent studio_entry.py langgraph.json templates packs tool_service.toml \
  | tar -x -C "$APP_STAGE"
VERSION_STRING="${BUNDLE_VERSION}+${SOURCE_COMMIT:0:12}"
printf '%s\n' "$VERSION_STRING" > "$APP_STAGE/VERSION"
if [ ! -d /src/packs-offline ]; then
  printf 'ERROR: /src/packs-offline is not mounted; run deploy/linux/build-core.sh on the host\n' >&2
  exit 1
fi
step "[8b] Verify mounted packs-offline against preinstall.yml"
PYTHONPATH="$REPO" "$CORE_ENV/bin/python" -P -m deploy.packer \
  --platform linux-64 \
  --packs-dir "$APP_STAGE/packs" \
  --preinstall \
  --verify /src/packs-offline
mkdir -p "$APP_STAGE/packs-offline"
cp -a /src/packs-offline/. "$APP_STAGE/packs-offline/"
"$BT_PY" -I "$DEPLOY/generate_licenses.py" \
  --repo-root "$REPO" \
  --core-env "$CORE_ENV" \
  --viewer-env "$VIEWER_ENV" \
  --node-licenses-json "$WORK/node-licenses.json" \
  --out-dir "$APP_STAGE/licenses"
tar -C "$APP_STAGE" --sort=name --mtime='@0' --owner=0 --group=0 --numeric-owner -cf - . \
  | "$PIGZ" -n -4 > "$OUT/app.tar.gz"
chmod 0644 "$OUT/app.tar.gz"

# [9] Stage viewer/ matching deploy/windows/bundle/build-bundle.sh viewer_stage.
step "[9] Stage viewer -> viewer.tar.gz"
VIEWER_STAGE="$WORK/stage/viewer"
mkdir -p "$VIEWER_STAGE/back" "$VIEWER_STAGE/front"
tar -C "$VIEWER_DIR/back" --exclude=__pycache__ -cf - app vendor third_party migrations pyproject.toml uv.lock \
  | tar -x -C "$VIEWER_STAGE/back"
if [ -d "$VIEWER_DIR/back/config" ]; then
  cp -a "$VIEWER_DIR/back/config" "$VIEWER_STAGE/back/config"
fi
git_repo show HEAD:deploy/viewer/viewer_spa.py > "$VIEWER_STAGE/back/viewer_spa.py"
cp -a "$VIEWER_DIR/front/dist" "$VIEWER_STAGE/front/dist"
cp "$SCHEMA_SQL" "$VIEWER_STAGE/schema.sql"
tar -C "$VIEWER_STAGE" --sort=name --mtime='@0' --owner=0 --group=0 --numeric-owner -cf - . \
  | "$PIGZ" -n -4 > "$OUT/viewer.tar.gz"
chmod 0644 "$OUT/viewer.tar.gz"

# [10] Unpack all 5 archives into a clean verification tree and emit bundle.json + files.sha256.
step "[10] Assemble manifests and self-verify"
RUNTIME_TREE="$WORK/runtime-tree"
mkdir -p "$RUNTIME_TREE/core" "$RUNTIME_TREE/viewer-env" "$RUNTIME_TREE/app" "$RUNTIME_TREE/chatui" "$RUNTIME_TREE/viewer"
tar -xzf "$OUT/core.tar.gz" -C "$RUNTIME_TREE/core"
tar -xzf "$OUT/viewer-env.tar.gz" -C "$RUNTIME_TREE/viewer-env"
tar -xzf "$OUT/app.tar.gz" -C "$RUNTIME_TREE/app"
tar -xzf "$OUT/chatui.tar.gz" -C "$RUNTIME_TREE/chatui"
tar -xzf "$OUT/viewer.tar.gz" -C "$RUNTIME_TREE/viewer"

"$BT_PY" -I - \
  "$META" "$DEPLOY" "$WORK" "$VIEWER_STAGE" \
  "$CORE_PY_VER" "$CORE_NODE_VER" "$CORE_PG_VER" "$VIEWER_PY_VER" \
  "$VERSION_STRING" "$NEXT_VER" "$PNPM_VER" << 'PY'
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[2])))
from payload_tool import parse_conda_lock, sha256_file, snapshot_site_packages

meta_dir = Path(sys.argv[1])
deploy_dir = Path(sys.argv[2])
work_dir = Path(sys.argv[3])
viewer_stage = Path(sys.argv[4])
core_py, core_node, core_pg, viewer_py, app_ver, next_ver, pnpm_ver = sys.argv[5:12]

core_conda = len(parse_conda_lock((deploy_dir / "core.lock").read_text(encoding="utf-8")))
viewer_conda = len(parse_conda_lock((deploy_dir / "viewer.lock").read_text(encoding="utf-8")))
core_pip = len(snapshot_site_packages(work_dir / "envs" / "core"))
viewer_pip = len(snapshot_site_packages(work_dir / "envs" / "viewer-env"))

records = {
    "core": {
        "python": core_py,
        "nodejs": core_node,
        "postgresql": core_pg,
        "conda_lock_sha256": sha256_file(deploy_dir / "core.lock"),
        "requirements_lock_sha256": sha256_file(work_dir / "requirements.lock"),
        "conda_packages": core_conda,
        "pip_packages": core_pip,
    },
    "viewer-env": {
        "python": viewer_py,
        "conda_lock_sha256": sha256_file(deploy_dir / "viewer.lock"),
        "uv_lock_sha256": sha256_file(viewer_stage / "back" / "uv.lock"),
        "conda_packages": viewer_conda,
        "pip_packages": viewer_pip,
    },
    "app": {
        "version_file": "app/VERSION",
        "version": app_ver,
    },
    "chatui": {
        "entry": "chatui/server.js",
        "next": next_ver,
        "pnpm": pnpm_ver,
        "next_public_api_url": None,
    },
    "viewer": {
        "entry": "viewer/back: python -m uvicorn viewer_spa:app",
        "front_index_sha256": sha256_file(viewer_stage / "front" / "dist" / "index.html"),
        "schema_sql_sha256": sha256_file(viewer_stage / "schema.sql"),
    },
}
for name, data in records.items():
    (meta_dir / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
PY

"$BT_PY" -I "$TOOL" assemble-manifests \
  --runtime-dir "$RUNTIME_TREE" \
  --out-dir "$OUT" \
  --meta-dir "$META" \
  --version "$BUNDLE_VERSION" \
  --source-commit "$SOURCE_COMMIT"

"$BT_PY" -I "$TOOL" verify-files "$RUNTIME_TREE" "$OUT/files.sha256"

chmod 0644 "$OUT/bundle.json" "$OUT/files.sha256"
if [ -n "${HOST_UID:-}" ] && [ -n "${HOST_GID:-}" ]; then
  chown "${HOST_UID}:${HOST_GID}" \
    "$OUT/core.tar.gz" "$OUT/viewer-env.tar.gz" "$OUT/app.tar.gz" \
    "$OUT/chatui.tar.gz" "$OUT/viewer.tar.gz" "$OUT/bundle.json" "$OUT/files.sha256"
fi

step "Build complete"
ls -lh "$OUT/core.tar.gz" "$OUT/viewer-env.tar.gz" "$OUT/app.tar.gz" \
  "$OUT/chatui.tar.gz" "$OUT/viewer.tar.gz" "$OUT/bundle.json" "$OUT/files.sha256"
