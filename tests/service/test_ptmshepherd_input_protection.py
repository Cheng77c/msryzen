"""P0-2c:ptmshepherd 把注释后的 psm.tsv 写回输入目录(PF-17),I1 逐字节不变。

桩工具照真实 PTMShepherd 的写法:在 `dataset` 行给的 psm.tsv 旁边写 `<psm>.anno.tmp`,
再改名覆盖 psm.tsv。先红后绿见 /share/jubao/c2-logs/exec/phase1/p0-2c/{red,green}.txt。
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
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import TOOL_SPECS

# 真实 PTMShepherd:读 config 的 `dataset = <id> <psm> <mzml_dir>`,在 psm 旁写 .anno.tmp 再改名覆盖。
# 三种写法:rename(真实行为)、canonical(先解析软链再写)、inplace(原地改写,会穿过硬链)。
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
        TOOL_SPECS["ptmshepherd"].build_command(p, ins, output_root)
        return [sys.executable, "-c", _STUB, str(output_root / "ptmshepherd_config.txt"), mode]

    spec = dataclasses.replace(TOOL_SPECS["ptmshepherd"], build_command=build,
        hooks={**TOOL_SPECS["ptmshepherd"].hooks, "validate_inputs": lambda *a: None})
    params = {"binary_path": sys.executable, "run_id": "t"}
    ins = tuple(InputSpec(path=str(p), input_type=InputType.PRIMARY, name=p.name) for p in (psm, raw))
    before = _snapshot(tmp_path)
    res = asyncio.run(run_tool_process(spec, ins, out, params, ToolServiceConfig(
        heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)))
    return res, up, raw, out, before


@pytest.mark.parametrize("mode", MODES)
def test_upstream_psm_and_dir_are_byte_identical_after_the_run(tmp_path, mode):
    res, up, raw, out, before = _run(tmp_path, mode)
    after = _snapshot(tmp_path)
    for rel, snap in before.items():
        assert after.get(rel) == snap, f"输入被改动: {rel}"
    assert set(after) - set(before) <= {p for p in after if p.startswith("ptmshepherd")}, \
        f"输入目录多出文件: {sorted(set(after) - set(before))}"


@pytest.mark.parametrize("mode", MODES)
def test_annotated_psm_lands_in_a_real_copy_in_the_node_dir(tmp_path, mode):
    res, up, raw, out, _ = _run(tmp_path, mode)
    copy = out / "psm.tsv"
    assert copy.read_text().endswith("ANNOTATED\n")
    assert not copy.is_symlink() and copy.stat().st_nlink == 1
    assert (out / "ptm-shepherd-output" / "global.profile.tsv").exists()
    assert res.status == "completed", res
