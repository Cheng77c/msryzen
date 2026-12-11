"""Host bubblewrap (bwrap) and unprivileged user-namespace probe plus shared remediation guidance.

Kept in ``platform_layer`` without importing ``topdown_agent.service.sandbox`` so launcher CLI
commands (including ``msryzen doctor``) can probe bwrap without triggering backend sandbox imports.
"""
from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

BWRAP_PROBE_ARGV: tuple[str, ...] = (
    "--unshare-user",
    "--unshare-net",
    "--clearenv",
    "--ro-bind",
    "/",
    "/",
    "--",
    "/bin/true",
)

BWRAP_INSTALL_CMD = "sudo apt-get update && sudo apt-get install -y bubblewrap"
BWRAP_USERNS_GUIDANCE = (
    "On Ubuntu 24.04 where AppArmor restricts unprivileged user namespaces, allow userns for "
    "/usr/bin/bwrap via an AppArmor profile or run "
    "'sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0' "
    "(and ensure 'kernel.unprivileged_userns_clone=1')."
)
BWRAP_SCOPE_NOTE = "Built-in and preinstalled tool packs do not require bwrap; custom/workspace packs require it."


class RunResult(Protocol):
    returncode: int
    stderr: str


ProbeRunner = Callable[[list[str]], RunResult]


def bwrap_remediation(reason: str = "") -> str:
    """Return actionable Linux remediation guidance for missing bwrap or blocked user namespaces."""
    low = reason.lower()
    if "not installed" in low or not reason:
        return f"Install bubblewrap ({BWRAP_INSTALL_CMD}). {BWRAP_USERNS_GUIDANCE} {BWRAP_SCOPE_NOTE}"
    return f"{BWRAP_USERNS_GUIDANCE} (If bwrap is missing, run '{BWRAP_INSTALL_CMD}'.) {BWRAP_SCOPE_NOTE}"


def _default_run(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        env={},
        cwd="/",
        text=True,
        timeout=5,
        check=False,
    )


def probe_bwrap(
    *,
    which: Callable[[str], str | None] | None = None,
    run_fn: ProbeRunner | None = None,
) -> tuple[bool, str]:
    """Probe whether ``bwrap`` is installed and can create unprivileged user/network namespaces."""
    resolver = which if which is not None else shutil.which
    bwrap_path = resolver("bwrap")
    if not bwrap_path:
        return False, "bubblewrap (bwrap) is not installed"
    runner = run_fn if run_fn is not None else _default_run
    try:
        proc = runner([str(Path(bwrap_path)), *BWRAP_PROBE_ARGV])
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"bubblewrap probe failed: {exc}"
    if proc.returncode == 0:
        return True, "bwrap"
    detail = (proc.stderr or "").strip() or f"exit {proc.returncode}"
    return False, f"bubblewrap cannot create namespace: {detail}"
