"""Shared scaffolding for the invariant test family (tests/invariants/README.md).

Two kinds of helper live here, both used by more than one invariant module:

* directory snapshots (``snapshot`` / ``snapshot_diff``): list + size + sha256, a
  symlink recorded by its target string so a link that appears or moves shows;
* a stub-tool factory (``materialise`` / ``stubbed_spec`` / ``run_stubbed``): the
  real ``ToolSpec`` with ONLY the executable swapped for a stand-in. The real
  builder still runs (its side effects on the input tree are what I1 watches), and so
  do the real ``_prepare_inputs`` and ``run_tool_process``.

Nothing here needs a real tool binary, the network, or a database; everything
lives under pytest's ``tmp_path``.
"""
from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import os
from pathlib import Path
from typing import Any, Callable

from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service.models import ToolResult, ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import TOOL_SPECS, ToolSpec

# --------------------------------------------------------------------------- snapshots


def snapshot(root: Path) -> dict[str, tuple[int, str]]:
    """relative path -> (size, sha256). Dirs are (0, "dir"); a symlink is (-1, "->target")
    and is never followed, so a link swapped for a copy (or the reverse) is a change."""
    snap: dict[str, tuple[int, str]] = {}
    for p in sorted(root.rglob("*")):
        rel = str(p.relative_to(root))
        if p.is_symlink():
            snap[rel] = (-1, "->" + os.readlink(p))
        elif p.is_file():
            snap[rel] = (p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest())
        else:
            snap[rel] = (0, "dir")
    return snap


def snapshot_diff(before: dict, after: dict) -> dict[str, list[str]]:
    return {
        "added": sorted(set(after) - set(before)),
        "removed": sorted(set(before) - set(after)),
        "changed": sorted(k for k in before.keys() & after.keys() if before[k] != after[k]),
    }


# --------------------------------------------------------------------------- inputs

FASTA = ">sp|P1|A\nPEPTIDEK\n>rev_sp|P1|A\nKEDITPEP\n"
PSM = ("Spectrum\tPeptide\tPeptideProphet Probability\tProtein\n"
       "x.1.1.2\tPEPTIDEK\t0.9\tsp|P1|A\n")
MZML = '<?xml version="1.0" encoding="utf-8"?>\n<mzML></mzML>\n'
FRAGGER = "database_name = db.fasta\nprecursor_mass_lower = -20\nprecursor_mass_upper = 20\n"
MSALIGN = "BEGIN IONS\nID=0\nSCANS=1\nPRECURSOR_MASS=1000.0\n100.0\t1.0\t1\nEND IONS\n"
PEPXML = ('<?xml version="1.0"?>\n<msms_pipeline_analysis><msms_run_summary '
          'base_name="sample"></msms_run_summary></msms_pipeline_analysis>\n')

# Input shapes a builder needs to get past its own checks. A tool not listed gets one
# file per supported extension. Each name sits in its own directory (upstream nodes
# live in different node directories), a leading "dir/" is kept.
INPUTS: dict[str, list[str]] = {
    "diaumpire": ["sample.mzML"],
    "diann": ["sample.mzML"],
    "easypqp": ["interact-sample.pep.xml", "sample.mzML", "psm.tsv"],
    "ionquant": ["psm.tsv", "sample.mzML"],
    "opair": ["psm.tsv", "sample.mzML"],
    "percolator-to-pepxml": ["target_psms.tsv", "decoy_psms.tsv", "sample.pin",
                             "sample.pepXML", "db.fasta", "sample.mzML"],
    "tmtintegrator": ["psm.tsv"],
    "toppic": ["t/sample_ms2.msalign", "t/sample_ms2.feature", "db.fasta"],
    "ptmprophet": ["interact-sample.pep.xml", "sample.mzML"],
    "abacus": ["e1/psm.tsv", "e2/psm.tsv", "combined.prot.xml"],
    "maxquant": ["sample.raw"],
    "msconvert": ["sample.raw"],
    "mspathfindert": ["sample.pbf", "db.fasta"],
    "pbfgen": ["sample.raw"],
    "promex": ["sample.pbf"],
    "topfd": ["sample.mzML"],
    "percolator": ["sample.pin"],
    "philosopher-database": ["db.fasta"],
    "philosopher-report": ["interact-sample.pep.xml", "db.fasta"],
    "ptmshepherd": ["psm.tsv", "sample.mzML"],
    "freequant": ["psm.tsv", "sample.mzML"],
    "labelquant": ["psm.tsv", "sample.mzML"],
    "msfragger-closed": ["sample.mzML", "db.fasta"],
    "sage": ["sample.mzML", "db.fasta"],
}
PARAMS: dict[str, dict] = {
    "diann": {"fasta_search": True},
    "tmtintegrator": {"annotation_file": "@ann"},
}


def _content(name: str) -> str:
    n = name.lower()
    if n.endswith((".fasta", ".fa", ".fas")):
        return FASTA
    if n.endswith(("psm.tsv", "psms.tsv")):
        return PSM
    if n.endswith(("pep.xml", ".pepxml")):
        return PEPXML
    if n.endswith((".mzml", ".mzxml")):
        return MZML
    if n.endswith(".params"):
        return FRAGGER
    if n.endswith(".msalign"):
        return MSALIGN
    return "x\n"


def default_input_names(tool: str) -> list[str]:
    spec = TOOL_SPECS[tool]
    return INPUTS.get(tool) or [f"sample{e}" for e in (spec.supported_input_extensions or (".mzML",))]


def materialise(root: Path, tool: str, names: list[str] | None = None,
                extra_params: dict | None = None) -> tuple[tuple[Path, ...], dict[str, Any]]:
    """Create ``root/in/<n>/<file>`` for each input name and default params for ``tool``."""
    spec = TOOL_SPECS[tool]
    src = root / "in"
    inputs = []
    for i, name in enumerate(names if names is not None else default_input_names(tool)):
        rel = Path(name)
        d = src / (str(rel.parent) if str(rel.parent) != "." else str(i))
        d.mkdir(parents=True, exist_ok=True)
        p = d / rel.name
        if rel.name.lower().endswith(".d"):
            p.mkdir()
            (p / "analysis.tdf").write_text("x")
        else:
            p.write_text(_content(rel.name))
        # Upstream philosopher steps leave a workspace beside their outputs.
        (d / ".meta").mkdir(exist_ok=True)
        inputs.append(p)
    (src / "db.fasta").write_text(FASTA)
    (src / "ann.txt").write_text("psm.tsv s1\n")
    params = {n: p.default for n, p in spec.param_defs.items() if p.default is not None}
    params.update(binary_path="/bin/sh", run_id="inv")
    for key in ("database_path", "fasta_path", "database", "db_path"):
        if key in spec.param_defs:
            params[key] = str(src / "db.fasta")
    for key, value in {**PARAMS.get(tool, {}), **(extra_params or {})}.items():
        params[key] = str(src / "ann.txt") if value == "@ann" else value
    return tuple(inputs), params


# --------------------------------------------------------------------------- stub tools

#: A stand-in that touches nothing but its own working directory (the node dir).
BENIGN_ARGV = ["/bin/sh", "-c", "echo stub-ran > stub_ran.txt"]

FAST_CONFIG = ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)


@dataclasses.dataclass
class Probe:
    """What the wrapped builder saw: did the REAL builder return an argv, and which."""
    reached: bool = False
    error: str = ""
    argv: list[str] = dataclasses.field(default_factory=list)


def stubbed_spec(real: ToolSpec, stub_argv: Callable[[list[str], dict, tuple[Path, ...], Path], list[str]]
                 | None = None) -> tuple[ToolSpec, Probe]:
    """The real spec with the executable replaced.

    The real ``build_command`` is called first (its side effects, including staging
    copies, are part of what is under test); its argv is shown to ``stub_argv`` which
    returns what actually runs. ``validate_inputs`` is skipped (a fixture is not a
    scientific dataset); staging flags, ``copy_staged_inputs`` etc. stay as shipped.
    """
    probe = Probe()

    def build(params, inputs, output_root):
        try:
            plan = real.build_command(params, inputs, output_root)
            probe.reached = True
            argv = [str(a) for a in plan] if isinstance(plan, list) else []
            probe.argv = argv
        except Exception as exc:  # noqa: BLE001 - recorded, the test asserts on it
            probe.error = f"{type(exc).__name__}: {exc}"
            argv = []
        if stub_argv is None:
            return list(BENIGN_ARGV)
        return stub_argv(argv, params, inputs, output_root)

    return dataclasses.replace(real, build_command=build,
        hooks={**real.hooks, "validate_inputs": lambda *a: None}), probe


def input_specs(paths) -> tuple[InputSpec, ...]:
    return tuple(InputSpec(path=str(p), input_type=InputType.PRIMARY, name=Path(p).name) for p in paths)


async def run_stubbed(spec: ToolSpec, inputs, params: dict, out: Path) -> ToolResult:
    """Real ``run_tool_process`` (staging, subprocess, result bookkeeping)."""
    return await run_tool_process(spec, input_specs(inputs), out, params, FAST_CONFIG)
