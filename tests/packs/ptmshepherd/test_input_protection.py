"""Verify ptmshepherd does not mutate upstream psm.tsv or its parent directory.

The stub mirrors PTMShepherd behavior: writing `<psm>.anno.tmp` beside the psm.tsv
referenced in the `dataset` line and atomically replacing psm.tsv.
"""
from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import os
import sys
from pathlib import Path

import pytest

from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import TOOL_SPECS

# Stub mimics PTMShepherd: read `dataset = <id> <psm> <mzml_dir>` from config, write .anno.tmp, and replace.
# Three write modes: rename (actual behavior), canonical (resolve symlink then write), inplace (in-place overwrite).
_STUB = (
    "import os, sys\n"
    "mode = sys.argv[2]\n"
    "ds = [l for l in open(sys.argv[1]) if l.startswith('dataset')][0].split()\n"
    "psm = ds[3]\n"
    "if mode == 'canonical':\n"
    "    psm = os.path.realpath(psm)\n"
    "body = open(psm).read() + 'ANNOTATED\\n'\n"
    "if mode == 'inplace':\n"
    "    open(psm, 'w').write(body)\n"
    "else:\n"
    "    tmp = psm + '.anno.tmp'\n"
    "    open(tmp, 'w').write(body)\n"
    "    os.replace(tmp, psm)\n"
    "os.makedirs('ptm-shepherd-output', exist_ok=True)\n"
    "open('ptm-shepherd-output/global.profile.tsv', 'w').write('x\\n')\n"
)
MODES = ("rename", "canonical", "inplace")


def _file(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _snapshot(root: Path) -> dict[str, tuple[int, str]]:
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


def _run(tmp_path: Path, mode: str):
    up = tmp_path / "philosopher-report"
    psm = _file(up / "psm.tsv", "Peptide\tDelta Mass\nAAA\t79.97\n")
    raw = _file(tmp_path / "convert" / "s1.mzML", "<mzML/>")
    out = tmp_path / "ptmshepherd"

    def build(p, ins, output_root):
        wrapper_exec.dry_run(TOOL_SPECS["ptmshepherd"], p, ins, output_root)
        return [sys.executable, "-c", _STUB, str(output_root / "ptmshepherd_config.txt"), mode]

    spec = dataclasses.replace(
        TOOL_SPECS["ptmshepherd"],
        build_command=build,
    )
    params = {"binary_path": sys.executable, "run_id": "t"}
    ins = tuple(InputSpec(path=str(p), input_type=InputType.PRIMARY, name=p.name) for p in (psm, raw))
    before = _snapshot(tmp_path)
    res = asyncio.run(run_tool_process(spec, ins, out, params, ToolServiceConfig(
        heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0,
    )))
    return res, up, raw, out, before


@pytest.mark.parametrize("mode", MODES)
def test_upstream_psm_and_dir_are_byte_identical_after_the_run(tmp_path, mode):
    res, up, raw, out, before = _run(tmp_path, mode)
    after = _snapshot(tmp_path)
    for rel, snap in before.items():
        assert after.get(rel) == snap, f"input modified: {rel}"
    assert set(after) - set(before) <= {p for p in after if p.startswith("ptmshepherd")}, (
        f"unexpected files created in input tree: {sorted(set(after) - set(before))}"
    )


@pytest.mark.parametrize("mode", MODES)
def test_annotated_psm_lands_in_a_real_copy_in_the_node_dir(tmp_path, mode):
    res, up, raw, out, _ = _run(tmp_path, mode)
    copy = out / "psm.tsv"
    assert copy.read_text().endswith("ANNOTATED\n")
    assert not copy.is_symlink() and copy.stat().st_nlink == 1
    assert (out / "ptm-shepherd-output" / "global.profile.tsv").exists()
    assert res.status == "completed", res
