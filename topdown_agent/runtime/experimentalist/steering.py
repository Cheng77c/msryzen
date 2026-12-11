"""Non-blocking human steering channel (FR-13).

A human who sees the search heading the wrong way injects a directive
("stop probing num_shift, switch to deconvolution S/N"). It does NOT interrupt the
current cycle — the controller reads pending directives at the next cycle
boundary and surfaces them to the Gap/Design stages, which must address them.

Cross-process by design (like pause/abort): the directive is appended to a
file in the run's output dir, so an external SweepManager / CLI / UI can inject
it while the runner is mid-cycle. This module is the core hook; the UI/agent
that drives it is deferred to the integration phase.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from topdown_agent.runtime import run_io
from topdown_agent.service import beneath_io

_FILE = "steering.jsonl"
_FINISH_FILE = "finish.requested"


def steering_path(output_dir: Path) -> Path:
    return Path(output_dir) / _FILE


def inject_steering(output_dir: Path, directive: str) -> None:
    """Append a human directive (non-blocking; picked up next cycle boundary)."""
    out = Path(output_dir)
    beneath_io.ensure_root_dir(out)
    entry = {"ts": datetime.now(timezone.utc).isoformat(), "directive": directive}
    run_io.append_text(out, _FILE, json.dumps(entry, ensure_ascii=False) + "\n")


def read_steering(output_dir: Path) -> list[str]:
    """All directives injected so far, in order (empty if none)."""
    out = Path(output_dir)
    try:
        text = run_io.read_text_beneath(out, _FILE)
    except FileNotFoundError:
        return []
    out_list: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out_list.append(json.loads(line)["directive"])
        except (json.JSONDecodeError, KeyError):
            continue
    return out_list


def request_finish(output_dir: Path) -> None:
    """Ask the runner to stop exploring after the cycle in flight and conclude.

    A flag file for the same reason as the directives above: the runner is another
    process. It is read at the next cycle boundary; the run then verifies and
    adopts like any run that ended on its own.
    """
    out = Path(output_dir)
    beneath_io.ensure_root_dir(out)
    beneath_io.write_text_atomic(out, _FINISH_FILE, datetime.now(timezone.utc).isoformat(), mkdir_parents=False)


def finish_requested(output_dir: Path) -> bool:
    out = Path(output_dir)
    try:
        beneath_io.stat_beneath(out, _FINISH_FILE)
    except FileNotFoundError:
        return False
    return True


__all__ = ["steering_path", "inject_steering", "read_steering", "request_finish",
           "finish_requested"]
