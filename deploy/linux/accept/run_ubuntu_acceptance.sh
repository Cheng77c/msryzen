#!/usr/bin/env bash
# Repeatable Linux offline-installer acceptance runner on clean Ubuntu 22.04 / 24.04 containers.
#
# Covers:
#   1. Non-root offline install (install.sh --offline) and preinstalled offline pack import
#   2. Startup, status, doctor, and backend /ok health probe
#   3. Situation-1 offline pack import + tampered-archive fail-closed rejection
#   4. Situation-1 online fetch (plan -> approval -> acquire -> verify -> real run + hash mismatch)
#   5. Situation-4 new tool onboarding (plan -> probe -> scaffold -> lint -> verify -> check -> register -> run)
#   6. Optional small DAG smoke run (when --dag-spec / --slices-dir are provided)
#   7. Install path and workspace containing Chinese characters and spaces
#   8. uninstall --purge-state (abort on 'n', clean removal on 'y')
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

RELEASE_DIR=""
SLICES_DIR=""
DAG_SPEC=""
IMAGES="ubuntu:22.04 ubuntu:24.04"
CONTAINER_PREFIX="msryzen-accept"
LOG_DIR=""
FETCH_SUITE=""
SKIP_ONLINE_FETCH=0
SKIP_CASE4=0
BWRAP_ONLY=0

usage() {
  cat <<'EOF'
Usage: run_ubuntu_acceptance.sh --release-dir <dir> [options]

Options:
  --release-dir <dir>        Directory containing release.json, install.sh, and core archives (required).
  --images "<img1> <img2>"   Space-separated container images (default: "ubuntu:22.04 ubuntu:24.04").
  --slices-dir <dir>         Optional read-only dataset slices directory for DAG smoke execution.
  --dag-spec <json-file>     Optional JSON spec describing DAG smoke steps (see README.md).
  --log-dir <dir>            Optional directory for per-image acceptance logs.
  --fetch-suite <id>         Optional fetch-backed suite id override for online fetch check.
  --skip-online-fetch        Skip situation-1 online fetch download and hash-mismatch checks.
  --skip-case4               Skip situation-4 new tool onboarding check.
  --bwrap-only               Run only bare-OS install/doctor/case-4-fail-closed + bubblewrap case-4 + uninstall checks.
  --container-prefix <name>  Container name prefix (default: msryzen-accept).
  -h, --help                 Show this help message.
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --release-dir) RELEASE_DIR="$2"; shift 2 ;;
    --images) IMAGES="$2"; shift 2 ;;
    --slices-dir) SLICES_DIR="$2"; shift 2 ;;
    --dag-spec) DAG_SPEC="$2"; shift 2 ;;
    --log-dir) LOG_DIR="$2"; shift 2 ;;
    --fetch-suite) FETCH_SUITE="$2"; shift 2 ;;
    --skip-online-fetch) SKIP_ONLINE_FETCH=1; shift ;;
    --skip-case4) SKIP_CASE4=1; shift ;;
    --bwrap-only) BWRAP_ONLY=1; shift ;;
    --container-prefix) CONTAINER_PREFIX="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'ERROR: unknown argument: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done

[ -n "$RELEASE_DIR" ] || { printf 'ERROR: --release-dir is required\n' >&2; exit 2; }
[ -f "$RELEASE_DIR/release.json" ] || { printf 'ERROR: missing %s/release.json\n' "$RELEASE_DIR" >&2; exit 1; }
[ -f "$RELEASE_DIR/install.sh" ] || { printf 'ERROR: missing %s/install.sh\n' "$RELEASE_DIR" >&2; exit 1; }
RELEASE_ABS="$(cd "$RELEASE_DIR" && pwd)"

EXTRA_MOUNTS=()
if [ -n "$SLICES_DIR" ]; then
  [ -d "$SLICES_DIR" ] || { printf 'ERROR: slices dir not found: %s\n' "$SLICES_DIR" >&2; exit 1; }
  EXTRA_MOUNTS+=(-v "$(cd "$SLICES_DIR" && pwd):/slices:ro")
fi
if [ -n "$DAG_SPEC" ]; then
  [ -f "$DAG_SPEC" ] || { printf 'ERROR: dag spec not found: %s\n' "$DAG_SPEC" >&2; exit 1; }
  SPEC_ABS="$(cd "$(dirname "$DAG_SPEC")" && pwd)/$(basename "$DAG_SPEC")"
  EXTRA_MOUNTS+=(-v "$SPEC_ABS:/dag-spec.json:ro")
fi
if [ -n "$LOG_DIR" ]; then
  mkdir -p "$LOG_DIR"
fi

ACTIVE_CONTAINERS=()
cleanup() {
  local cname
  for cname in "${ACTIVE_CONTAINERS[@]:-}"; do
    [ -n "$cname" ] && docker rm -f "$cname" >/dev/null 2>&1 || true
  done
}
trap cleanup EXIT INT TERM

for img in $IMAGES; do
  safe_tag="$(printf '%s' "$img" | tr ':/.' '---')"
  cname="${CONTAINER_PREFIX}-${safe_tag}-$$"
  ACTIVE_CONTAINERS+=("$cname")
  docker rm -f "$cname" >/dev/null 2>&1 || true

  PROXY_ENV=()
  for var in HTTP_PROXY HTTPS_PROXY NO_PROXY http_proxy https_proxy no_proxy; do
    if [ -n "${!var:-}" ]; then
      PROXY_ENV+=(-e "${var}=${!var}")
    fi
  done
  [ -n "$FETCH_SUITE" ] && PROXY_ENV+=(-e "ACCEPT_FETCH_SUITE=$FETCH_SUITE")
  [ "$SKIP_ONLINE_FETCH" = "1" ] && PROXY_ENV+=(-e "ACCEPT_SKIP_ONLINE_FETCH=1")
  [ "$SKIP_CASE4" = "1" ] && PROXY_ENV+=(-e "ACCEPT_SKIP_CASE4=1")
  if [ "$BWRAP_ONLY" = "1" ]; then
    PROXY_ENV+=(-e "ACCEPT_SKIP_DEFAULT_CHECKS=1" -e "ACCEPT_SKIP_CN_SPACE=1")
  fi

  SANDBOX_OPTS=()
  if [ "$SKIP_CASE4" != "1" ]; then
    # Allow user-namespace creation for bubblewrap inside the acceptance container (matches a real Ubuntu host).
    SANDBOX_OPTS+=(--security-opt seccomp=unconfined --security-opt apparmor=unconfined)
  fi

  printf '==> Running Linux acceptance on %s (container=%s)\n' "$img" "$cname"
  cmd=(
    docker run --rm --name "$cname"
    "${SANDBOX_OPTS[@]}"
    -v "$RELEASE_ABS:/release:ro"
    -v "$HERE:/accept:ro"
    "${EXTRA_MOUNTS[@]}"
    "${PROXY_ENV[@]}"
    "$img"
    bash /accept/container_accept.sh "$img"
  )
  if [ -n "$LOG_DIR" ]; then
    "${cmd[@]}" 2>&1 | tee "$LOG_DIR/${safe_tag}.log"
  else
    "${cmd[@]}"
  fi
done
