"""P0-2b DIA-Umpire 把产物写进输入目录(PF-5):I1 + 下游 map_over 能拿到产物。

真实 DIA-Umpire SE 2.3.4 在**输入 mzML 所在目录**写 <stem>_Q[123].mgf / .mzML 和一批
.DIAWindowsFS/.ser/_Peak 辅助文件(G0-3 l5 实测)。桩工具照这个写法做:往 argv 里 mzML
的 dirname 写。走真实的暂存与执行路径。
"""
from __future__ import annotations

import asyncio
import dataclasses
import sys
from pathlib import Path

from tests.service.test_input_protection import _file, _inp, _snapshot
from topdown_agent.runtime.sharding import shard_keys
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import TOOL_SPECS

_STUB = r"""
import sys, pathlib
mz = pathlib.Path(sys.argv[1]); d = mz.parent; s = mz.stem
for q in ("Q1", "Q2", "Q3"):
    (d / f"{s}_{q}.mgf").write_text("mgf")
    (d / f"{s}_{q}.mzML").write_text("<mzML/>")
(d / f"{s}.DIAWindowsFS").write_text("x")
(d / f"{s}_params.ser").write_text("x")
(d / f"{s}_Peak").mkdir(exist_ok=True)
"""


def _run(tmp_path: Path):
    up = tmp_path / "convert"
    mz = _file(up / "run1.mzML", "<mzML/>")
    out = tmp_path / "umpire"

    def build(p, ins, output_root):
        argv = TOOL_SPECS["diaumpire"].build_command(p, ins, output_root)
        return [sys.executable, "-c", _STUB, argv[-2]]

    spec = dataclasses.replace(TOOL_SPECS["diaumpire"], build_command=build,
        hooks={**TOOL_SPECS["diaumpire"].hooks, "validate_inputs": lambda *a: None})
    before = _snapshot(up)
    res = asyncio.run(run_tool_process(
        spec, (_inp(mz),), out, {"run_id": "t", "binary_path": sys.executable},
        ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)))
    return up, out, before, _snapshot(up), res


def test_input_directory_is_byte_identical_after_the_run(tmp_path):
    up, out, before, after, res = _run(tmp_path)
    assert res.status == "completed", res.error_message
    assert before == after, f"输入目录多出/改动: {set(after) ^ set(before)}"


def test_products_land_in_the_node_directory_and_are_declared(tmp_path):
    up, out, before, after, res = _run(tmp_path)
    names = {Path(f).name for f in res.output_files}
    assert {"run1_Q1.mzML", "run1_Q2.mzML", "run1_Q3.mzML"} <= names, names
    assert all(Path(f).parent == out for f in res.output_files if f.endswith("_Q1.mzML"))
    assert (out / "run1.DIAWindowsFS").exists()


def test_downstream_map_over_gets_one_shard_per_quality_tier(tmp_path):
    up, out, before, after, res = _run(tmp_path)
    assert shard_keys([Path(f) for f in res.output_files]) == ["run1_Q1", "run1_Q2", "run1_Q3"]


def test_a_renumbered_stage_leaves_the_upstream_file_alone_and_a_rerun_works(tmp_path):
    """FIX-U5: the staged link is replaced by the renumbered copy; the upstream file keeps its bytes."""
    up = tmp_path / "convert"
    mz = up / "run1.mzML"
    mz.parent.mkdir(parents=True)
    mz.write_text('<indexedmzML><mzML><spectrumList count="2">'
                  '<spectrum id="scan=12000" index="0"></spectrum>'
                  '<spectrum id="scan=12001" index="1"></spectrum></spectrumList></mzML></indexedmzML>')
    out = tmp_path / "umpire"

    def build(p, ins, output_root):
        TOOL_SPECS["diaumpire"].build_command(p, ins, output_root)       # renumbers the staged copy
        return [sys.executable, "-c", _STUB, str(ins[0])]

    spec = dataclasses.replace(TOOL_SPECS["diaumpire"], build_command=build,
        hooks={**TOOL_SPECS["diaumpire"].hooks, "validate_inputs": lambda *a: None})
    before = _snapshot(up)
    for _ in range(2):
        res = asyncio.run(run_tool_process(
            spec, (_inp(mz),), out, {"run_id": "t", "binary_path": sys.executable},
            ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)))
        assert res.status == "completed", res
        assert _snapshot(up) == before
        assert "scan=1" in (out / "run1.mzML").read_text() and "scan=12000" not in (out / "run1.mzML").read_text()
