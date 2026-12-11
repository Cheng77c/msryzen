#!/usr/bin/env bash
# In-container acceptance driver executed inside a clean Ubuntu 22.04 / 24.04 container.
set -euo pipefail

OS_LABEL="${1:-ubuntu}"

printf '=== Linux Acceptance: %s ===\n' "$OS_LABEL"
grep -E '^(NAME|VERSION|PRETTY_NAME)=' /etc/os-release || true

if ! id -u msr >/dev/null 2>&1; then
  useradd -m -s /bin/bash msr
fi

as_msr() {
  local proxy_exports=""
  local var val
  for var in HTTP_PROXY HTTPS_PROXY NO_PROXY http_proxy https_proxy no_proxy ACCEPT_FETCH_SUITE ACCEPT_SKIP_ONLINE_FETCH ACCEPT_SKIP_CASE4 ACCEPT_SKIP_DEFAULT_CHECKS ACCEPT_SKIP_CN_SPACE; do
    val="${!var:-}"
    if [ -n "$val" ]; then
      proxy_exports+="export ${var}=$(printf '%q' "$val"); "
    fi
  done
  su - msr -c "export LANG=C.UTF-8 LC_ALL=C.UTF-8 STUDIO_SANDBOX_PROFILE=desktop; ${proxy_exports}$1"
}

echo "==> [1/6] Clean offline install (default XDG paths) + bwrap preflight check"
HAD_BWRAP=0
command -v bwrap >/dev/null 2>&1 && HAD_BWRAP=1
as_msr '
set -euo pipefail
INSTALL_LOG="$(mktemp)"
trap "rm -f \"$INSTALL_LOG\"" EXIT
bash /release/install.sh --offline /release 2>&1 | tee "$INSTALL_LOG"
if ! command -v bwrap >/dev/null 2>&1; then
  grep -q "bubblewrap" "$INSTALL_LOG"
  grep -q "apparmor_restrict_unprivileged_userns" "$INSTALL_LOG"
fi
~/.local/bin/msryzen --version
'

echo "==> [2/6] Start services, status, and bare-OS doctor (bwrap FAIL + guidance)"
as_msr 'mkdir -p ~/ws-smoke && ~/.local/bin/msryzen start ~/ws-smoke'
as_msr '~/.local/bin/msryzen status'
as_msr '
set -euo pipefail
DOC_LOG="$(mktemp)"
trap "rm -f \"$DOC_LOG\"" EXIT
if command -v bwrap >/dev/null 2>&1; then
  ~/.local/bin/msryzen doctor 2>&1 | tee "$DOC_LOG"
  grep -q "\[PASS\] bwrap:" "$DOC_LOG"
else
  if ~/.local/bin/msryzen doctor 2>&1 | tee "$DOC_LOG"; then
    echo "ERROR: doctor must exit non-zero when bwrap is missing" >&2
    exit 1
  fi
  grep -q "\[FAIL\] bwrap:" "$DOC_LOG"
  grep -q "bubblewrap" "$DOC_LOG"
  grep -q "apt" "$DOC_LOG"
  grep -q "apparmor_restrict_unprivileged_userns" "$DOC_LOG"
  for ok_item in runtime files.sha256 run_dir socket_path ports services; do
    grep -q "\[PASS\] ${ok_item}:" "$DOC_LOG"
  done
fi
'

if [ "${ACCEPT_SKIP_DEFAULT_CHECKS:-0}" != "1" ]; then
  echo "==> [3/6] Probe /ok, verify preinstalled packs, situation-1 offline+online fetch, and DAG smoke"
  as_msr '
  set -euo pipefail
  DATA_DIR="$HOME/.local/share/msryzen"
  STATE_DIR="$HOME/.local/state/msryzen"
  CUR="$(awk -F\" "/\"current\"/{print \$4}" "$DATA_DIR/current.json")"
  RT="$DATA_DIR/$CUR"
  export PYTHONPATH="$RT/app"
  export MSRYZEN_DATA_DIR="$DATA_DIR"
  export STUDIO_STATE_DIR="$STATE_DIR"
  export STUDIO_WORKSPACE="$HOME/ws-smoke"
  ARGS=(default --runtime "$RT" --data-dir "$DATA_DIR" --state-dir "$STATE_DIR" --workspace "$HOME/ws-smoke" --skip-case4)
  [ -d /slices ] && ARGS+=(--slices-dir /slices)
  [ -f /dag-spec.json ] && ARGS+=(--dag-spec /dag-spec.json)
  [ -n "${ACCEPT_FETCH_SUITE:-}" ] && ARGS+=(--fetch-suite "$ACCEPT_FETCH_SUITE")
  [ "${ACCEPT_SKIP_ONLINE_FETCH:-0}" = "1" ] && ARGS+=(--skip-online-fetch)
  "$RT/core/bin/python" /accept/accept_checks.py "${ARGS[@]}"
  '
fi

if [ "${ACCEPT_SKIP_CASE4:-0}" != "1" ]; then
  echo "==> [4/6] Situation-4 fail-closed without bwrap, then install bubblewrap, re-run doctor, and pass case-4"
  if [ "$HAD_BWRAP" = "0" ]; then
    as_msr '
    set -euo pipefail
    DATA_DIR="$HOME/.local/share/msryzen"
    STATE_DIR="$HOME/.local/state/msryzen"
    CUR="$(awk -F\" "/\"current\"/{print \$4}" "$DATA_DIR/current.json")"
    RT="$DATA_DIR/$CUR"
    export PYTHONPATH="$RT/app"
    export MSRYZEN_DATA_DIR="$DATA_DIR"
    export STUDIO_STATE_DIR="$STATE_DIR"
    export STUDIO_WORKSPACE="$HOME/ws-smoke"
    "$RT/core/bin/python" /accept/accept_checks.py case4-no-bwrap --state-dir "$STATE_DIR" --workspace "$HOME/ws-smoke"
    '
  fi
  if ! command -v bwrap >/dev/null 2>&1; then
    apt-get update -qq >/dev/null
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends bubblewrap >/dev/null
  fi
  bwrap --version
  as_msr '
  set -euo pipefail
  DOC_AFTER="$(mktemp)"
  trap "rm -f \"$DOC_AFTER\"" EXIT
  ~/.local/bin/msryzen doctor 2>&1 | tee "$DOC_AFTER"
  grep -q "\[PASS\] bwrap:" "$DOC_AFTER"
  DATA_DIR="$HOME/.local/share/msryzen"
  STATE_DIR="$HOME/.local/state/msryzen"
  CUR="$(awk -F\" "/\"current\"/{print \$4}" "$DATA_DIR/current.json")"
  RT="$DATA_DIR/$CUR"
  export PYTHONPATH="$RT/app"
  export MSRYZEN_DATA_DIR="$DATA_DIR"
  export STUDIO_STATE_DIR="$STATE_DIR"
  export STUDIO_WORKSPACE="$HOME/ws-smoke"
  "$RT/core/bin/python" /accept/accept_checks.py case4 --state-dir "$STATE_DIR" --workspace "$HOME/ws-smoke"
  '
fi

echo "==> [5/6] Stop instance and verify uninstall --purge-state"
as_msr '~/.local/bin/msryzen stop'
as_msr '
set -euo pipefail
if printf "n\n" | ~/.local/bin/msryzen uninstall --purge-state; then
  echo "ERROR: uninstall --purge-state must abort on unconfirmed input" >&2
  exit 1
fi
test -d ~/.local/share/msryzen
test -d ~/.local/state/msryzen
printf "y\n" | ~/.local/bin/msryzen uninstall --purge-state
test ! -e ~/.local/share/msryzen
test ! -e ~/.local/state/msryzen
test ! -e ~/.local/bin/msryzen
'

if [ "${ACCEPT_SKIP_CN_SPACE:-0}" != "1" ]; then
echo "==> [6/6] Chinese + space install path and workspace"
as_msr '
set -euo pipefail
export XDG_DATA_HOME="$HOME/测试 目录/data dir"
export XDG_STATE_HOME="$HOME/测试 目录/state dir"
WS="$HOME/测试 工作区/ws space"
mkdir -p "$WS"
bash /release/install.sh --offline /release
~/.local/bin/msryzen --version
~/.local/bin/msryzen start "$WS"
~/.local/bin/msryzen status
if command -v bwrap >/dev/null 2>&1; then
  ~/.local/bin/msryzen doctor
else
  ~/.local/bin/msryzen doctor || true
fi

DATA_DIR="$XDG_DATA_HOME/msryzen"
STATE_DIR="$XDG_STATE_HOME/msryzen"
CUR="$(awk -F\" "/\"current\"/{print \$4}" "$DATA_DIR/current.json")"
RT="$DATA_DIR/$CUR"
export PYTHONPATH="$RT/app"
export MSRYZEN_DATA_DIR="$DATA_DIR"
export STUDIO_STATE_DIR="$STATE_DIR"
export STUDIO_WORKSPACE="$WS"
ARGS=(cn-space --state-dir "$STATE_DIR" --workspace "$WS")
[ -d /slices ] && ARGS+=(--slices-dir /slices)
[ -f /dag-spec.json ] && ARGS+=(--dag-spec /dag-spec.json)
"$RT/core/bin/python" /accept/accept_checks.py "${ARGS[@]}"

~/.local/bin/msryzen stop
printf "y\n" | ~/.local/bin/msryzen uninstall --purge-state
test ! -e "$DATA_DIR"
test ! -e "$STATE_DIR"
test ! -e ~/.local/bin/msryzen
'
fi

printf '=== PASS: %s ===\n' "$OS_LABEL"
