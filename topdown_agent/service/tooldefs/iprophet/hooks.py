"""Hooks of the builtin tool iprophet (see tool.yaml `hooks:`)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from topdown_agent.service import roots, stepplan
from topdown_agent.service.hookkit import philosopher_init_step as _philosopher_init_step
from topdown_agent.service.models import InputError, ToolProgress
from topdown_agent.service.specs import _pepxml_closed
from topdown_agent.service.stepplan import StepPlan


def build_command(
    params: dict[str, Any], inputs: tuple[Path, ...], output_dir: Path
) -> StepPlan:
    """Not declarable: --minProb is written, as a float, only for a positive min_prob; no steps
    piece tests a sign (`opt:` keeps a negative value)."""
    binary = str(params.get("binary_path") or roots.resolve_ref_or_placeholder("fragpipe", "philosopher/philosopher"))
    peps = [p for p in inputs if p.name.lower().endswith((".pep.xml", ".pepxml"))]
    if not peps:
        raise InputError("iprophet requires at least one .pep.xml input")

    argv = [
        binary, "iprophet",
        "--decoy", str(params.get("decoy_prefix", "rev_")),
        "--threads", str(int(v) if (v := params.get("threads")) is not None else 4),
        "--output", str(params.get("output_prefix", "interact.iproph")),
    ]
    min_prob = float(params.get("min_prob", 0.0))
    if min_prob > 0:
        argv += ["--minProb", str(min_prob)]
    for key, flag in (
        ("length", "--length"), ("sharpnse", "--sharpnse"),
        ("no_fpkm", "--nofpkm"), ("no_nrs", "--nonrs"), ("no_nse", "--nonse"),
        ("no_nsi", "--nonsi"), ("no_nsm", "--nonsm"), ("no_nsp", "--nonsp"),
        ("no_nss", "--nonss"),
    ):
        if params.get(key, False):
            argv.append(flag)
    argv += [str(p) for p in peps]
    return StepPlan((_philosopher_init_step(binary, output_dir), stepplan.run(argv)))


def parse_progress(
    line: str, params: dict[str, Any], status: str, elapsed: float
) -> ToolProgress | None:
    del params, status
    m = re.search(r'level=info msg="([^"]+)"', line)
    msg = m.group(1) if m else None
    if not msg or not any(t in msg for t in
                          ("InterProphet", "iProphet", "Computing", "Writing", "Done")):
        return None
    return ToolProgress(
        tool="iprophet", status="completed" if "Done" in msg else "running",
        message=msg, timestamp="", elapsed_seconds=elapsed,
        last_log_line=line.strip()[:200],
    )


def validate_inputs(
    inputs: tuple[Path, ...], params: dict[str, Any]
) -> None:
    del params
    if not inputs:
        raise InputError("iprophet requires at least one .pep.xml input")
    for p in inputs:
        if not p.name.lower().endswith((".pep.xml", ".pepxml")):
            raise InputError(f"iprophet inputs must be .pep.xml, got {p.name}")
        if not p.exists():
            raise InputError(f"pepXML does not exist: {p}")
        if not _pepxml_closed(p):
            raise InputError(
                f"pepXML missing closing tag </msms_pipeline_analysis> "
                f"(empty or truncated input): {p}")
