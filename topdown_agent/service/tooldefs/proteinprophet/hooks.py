"""Hooks of the builtin tool proteinprophet (see tool.yaml `hooks:`)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from topdown_agent.service.models import InputError, ToolProgress


def parse_progress(
    line: str, params: dict[str, Any], status: str, elapsed: float
) -> ToolProgress | None:
    del params, status
    m = re.search(r'level=info msg="([^"]+)"', line)
    msg = m.group(1) if m else None
    if not msg or not any(t in msg for t in
                          ("ProteinProphet", "Inference", "Computing", "Writing", "Done")):
        return None
    return ToolProgress(
        tool="proteinprophet", status="completed" if "Done" in msg else "running",
        message=msg, timestamp="", elapsed_seconds=elapsed,
        last_log_line=line.strip()[:200],
    )


def validate_inputs(
    inputs: tuple[Path, ...], params: dict[str, Any]
) -> None:
    del params
    if not inputs:
        raise InputError("proteinprophet requires at least one .pep.xml input")
    for p in inputs:
        ok = (p.name.lower().endswith((".pep.xml", ".pepxml"))
              or "filelist" in p.name.lower())
        if not ok:
            raise InputError(
                f"proteinprophet inputs must be .pep.xml or a filelist, got {p.name}"
            )
