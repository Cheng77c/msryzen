"""DIA-Umpire writes products beside its input mzML: verify input immutability and map_over claiming.

Real DIA-Umpire SE 2.3.4 writes <stem>_Q[123].mgf / .mzML plus .DIAWindowsFS, _params.ser, and _Peak
in the input mzML's directory. A fake Java launcher mimics that behavior through the real staging
and wrapper execution pipeline.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from tests.service.test_input_protection import _file, _inp, _snapshot
from topdown_agent.runtime.sharding import shard_keys
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import TOOL_SPECS

_FAKE_JAVA = f"""#!{sys.executable}
import pathlib, sys
mz = pathlib.Path(sys.argv[-2])
d = mz.parent
s = mz.stem
for q in ("Q1", "Q2", "Q3"):
    (d / f"{{s}}_{{q}}.mgf").write_text("mgf", encoding="utf-8")
    (d / f"{{s}}_{{q}}.mzML").write_text("<mzML/>", encoding="utf-8")
(d / f"{{s}}.DIAWindowsFS").write_text("x", encoding="utf-8")
(d / f"{{s}}_params.ser").write_text("x", encoding="utf-8")
(d / f"{{s}}_Peak").mkdir(exist_ok=True)
"""


def _make_fake_java(tmp_path: Path, monkeypatch) -> Path:
    bin_dir = tmp_path / "fake_bin"
    bin_dir.mkdir(exist_ok=True)
    fake = bin_dir / "fake_java"
    fake.write_text(_FAKE_JAVA, encoding="utf-8")
    fake.chmod(0o755)
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(bin_dir)]))
    return fake


def _run(tmp_path: Path, monkeypatch):
    fake_java = _make_fake_java(tmp_path, monkeypatch)
    up = tmp_path / "convert"
    mz = _file(up / "run1.mzML", "<mzML/>")
    out = tmp_path / "umpire"
    before = _snapshot(up)
    res = asyncio.run(run_tool_process(
        TOOL_SPECS["diaumpire"],
        (_inp(mz),),
        out,
        {
            "run_id": "t",
            "binary_path": str(fake_java),
            "launcher_path": str(fake_java),
            "batmass_jar_path": str(fake_java),
        },
        ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0),
    ))
    return up, out, before, _snapshot(up), res


def test_input_directory_is_byte_identical_after_the_run(tmp_path: Path, monkeypatch) -> None:
    up, out, before, after, res = _run(tmp_path, monkeypatch)
    assert res.status == "completed", res.error_message
    assert before == after, f"input directory changed: {set(after) ^ set(before)}"


def test_products_land_in_the_node_directory_and_are_declared(tmp_path: Path, monkeypatch) -> None:
    up, out, before, after, res = _run(tmp_path, monkeypatch)
    names = {Path(f).name for f in res.output_files}
    assert {"run1_Q1.mzML", "run1_Q2.mzML", "run1_Q3.mzML"} <= names, names
    assert all(Path(f).parent == out for f in res.output_files if f.endswith("_Q1.mzML"))
    assert (out / "run1.DIAWindowsFS").exists()


def test_downstream_map_over_gets_one_shard_per_quality_tier(tmp_path: Path, monkeypatch) -> None:
    up, out, before, after, res = _run(tmp_path, monkeypatch)
    assert shard_keys([Path(f) for f in res.output_files]) == ["run1_Q1", "run1_Q2", "run1_Q3"]


def test_a_renumbered_stage_leaves_the_upstream_file_alone_and_a_rerun_works(tmp_path: Path, monkeypatch) -> None:
    """The staged link is replaced by the renumbered copy; the upstream file keeps its bytes."""
    fake_java = _make_fake_java(tmp_path, monkeypatch)
    up = tmp_path / "convert"
    mz = up / "run1.mzML"
    mz.parent.mkdir(parents=True)
    mz.write_text(
        '<indexedmzML><mzML><spectrumList count="2">'
        '<spectrum id="scan=12000" index="0"></spectrum>'
        '<spectrum id="scan=12001" index="1"></spectrum></spectrumList></mzML></indexedmzML>',
        encoding="utf-8",
    )
    out = tmp_path / "umpire"
    before = _snapshot(up)
    for _ in range(2):
        res = asyncio.run(run_tool_process(
            TOOL_SPECS["diaumpire"],
            (_inp(mz),),
            out,
            {
                "run_id": "t",
                "binary_path": str(fake_java),
                "launcher_path": str(fake_java),
                "batmass_jar_path": str(fake_java),
            },
            ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0),
        ))
        assert res.status == "completed", res
        assert _snapshot(up) == before
        text = (out / "run1.mzML").read_text(encoding="utf-8")
        assert "scan=1" in text and "scan=12000" not in text
