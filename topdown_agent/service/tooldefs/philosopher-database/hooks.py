"""Hooks of the builtin tool philosopher-database (see tool.yaml `hooks:`)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from topdown_agent.service.hookkit import inspect_fasta_decoys
from topdown_agent.service.models import InputError, ToolProgress


def parse_progress(
    line: str, params: dict[str, Any], status: str, elapsed: float
) -> ToolProgress | None:
    """Philosopher emits structured `level=info msg="..."` lines. Surface key
    milestones (creating workspace, generating target-decoy, writing file).
    """
    del params, status
    # Match the msg= payload between quotes.
    m = re.search(r'level=info msg="([^"]+)"', line)
    if not m:
        return None
    msg = m.group(1)
    # Only emit progress for noteworthy steps to keep the UI uncluttered.
    if not any(needle in msg for needle in (
        "Creating workspace", "Generating the target-decoy", "Creating file", "Done",
    )):
        return None
    return ToolProgress(
        tool="philosopher-database",
        status="running" if "Done" not in msg else "completed",
        message=msg,
        timestamp="",
        elapsed_seconds=elapsed,
        current=None,
        total=None,
        percent=None,
        last_log_line=line.strip()[:200],
    )


def validate_inputs(
    inputs: tuple[Path, ...], params: dict[str, Any]
) -> None:
    if len(inputs) != 1:
        raise InputError(
            f"philosopher-database takes exactly one .fasta input, got {len(inputs)}"
        )
    p = inputs[0]
    if p.suffix.lower() not in (".fasta", ".fa", ".fas"):
        raise InputError(f"philosopher-database input must be .fasta/.fa/.fas, got {p.name}")
    if not p.exists():
        raise InputError(f"target fasta does not exist: {p}")
    summary = inspect_fasta_decoys(p)
    if summary is not None and summary.decoys > 0:
        prefixes = "、".join(summary.prefixes)
        ratio = f"{summary.decoys:,}/{summary.total:,}, {summary.ratio * 100:.1f}%"
        contam = (
            " (note: removing this step also drops add_contam contaminant sequences; handle separately)"
            if params.get("add_contam", True)
            else ""
        )
        raise InputError(
            f"target fasta '{p.name}' already contains decoy sequences "
            f"(prefix {prefixes}, {ratio}); philosopher-database would add duplicate decoys. "
            f"next_step: (1) remove the decoy-generating step and use existing decoys{contam}, "
            "or (2) switch to a target-only FASTA."
        )
