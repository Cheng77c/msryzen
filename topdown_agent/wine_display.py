"""Display selection for programs started through Wine."""
from __future__ import annotations

import os
import shutil
from typing import Mapping


_WINE_NAMES = frozenset({
    "wine", "wine64", "wine-stable", "wine64-stable", "wine-development",
    "wine.distrib", "wine64.distrib", "wineloader", "wine-preloader",
})

MISSING_DISPLAY_WARNING = "无显示环境，图形界面工具可能失败"
SANDBOX_WAIT_FD = "__topdown_wine_wait_fd__"

SANDBOX_WAIT = r'''import os, signal, sys
fd = int(sys.argv[1])
pid = os.fork()
if pid == 0:
    os.close(fd)
    for name in ("SIGPIPE", "SIGXFZ", "SIGXFSZ"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.SIG_DFL)
    try:
        os.execvp(sys.argv[2], sys.argv[2:])
    except OSError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        os._exit(127)
_, status = os.waitpid(pid, 0)
os.write(fd, str(status).encode("ascii"))
os.close(fd)
if os.WIFSIGNALED(status):
    sig = os.WTERMSIG(status)
    if sig != signal.SIGKILL:
        signal.signal(sig, signal.SIG_DFL)
    os.kill(os.getpid(), sig)
    os._exit(128 + sig)
os._exit(os.WEXITSTATUS(status))'''

_START_DISPLAY = r'''start=$RANDOM
for ((offset=0; offset<32768; offset++)); do
    display=$((100 + (start + offset) % 32768))
    lock="/tmp/.X${display}-lock"
    socket="/tmp/.X11-unix/X${display}"
    [[ -e "$lock" || -S "$socket" ]] && continue
    ready=
    trap 'ready=1' USR1
    (trap '' USR1; exec "$1" ":$display" -nolisten tcp >/dev/null 2>&1) &
    server=$!
    while [[ -z "$ready" ]] && kill -0 "$server" 2>/dev/null; do /bin/sleep 0.05; done
    if [[ -n "$ready" ]] && kill -0 "$server" 2>/dev/null; then
        shift
        export DISPLAY=":$display"
        exec "$@"
    fi
    wait "$server" 2>/dev/null || :
    [[ -e "$lock" || -S "$socket" ]] && continue
    echo 'Xvfb could not start' >&2
    exit 1
done
echo 'No display is available for Xvfb' >&2
exit 1'''


def is_wine(program: str) -> bool:
    return os.path.basename(str(program)).lower() in _WINE_NAMES


def environment(env: Mapping[str, str]) -> tuple[str, str | None]:
    """Return the display source and, when needed, the executable to start it."""
    if env.get("DISPLAY"):
        return "display", None
    launcher = shutil.which("Xvfb", path=env.get("PATH", os.defpath))
    if not launcher:
        launcher = shutil.which("Xvfb", path=os.environ.get("PATH", os.defpath))
    if launcher:
        return "Xvfb", os.path.abspath(launcher)
    return "none", None


def with_display(command: list[str], launcher: str) -> list[str]:
    return ["/bin/bash", "-c", _START_DISPLAY, "wine-display", launcher, *command]


def wrap(command: list[str], env: Mapping[str, str]) -> tuple[list[str], dict[str, str], str]:
    state, launcher = environment(env)
    return (with_display(command, launcher) if launcher else command), dict(env), state
