"""P0-2c:MSFragger 把 <fasta>.<n>.pepindex 写在 FASTA 旁边(只读数据下报 Read-only file system)。

桩工具照真实写法:读 fragger.params 的 database_name,在它旁边写 `<db>.1.pepindex`。
先红后绿见 /share/jubao/c2-logs/exec/phase1/p0-2c/{red,green}-msfragger.txt。
"""
from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import sys
from pathlib import Path

from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import TOOL_SPECS

_STUB = (
    "import sys\n"
    "db = [l for l in open(sys.argv[1]) if l.startswith('database_name')][0].split('=', 1)[1].strip()\n"
    "open(db + '.1.pepindex', 'w').write('index')\n"
    "open('s.pepXML', 'w').write('<x/>')\n"
)


def _snapshot(root: Path) -> dict[str, tuple[int, str]]:
    return {str(p.relative_to(root)): (p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest())
            for p in sorted(root.rglob("*")) if p.is_file()}


def _run(tmp_path: Path):
    db = tmp_path / "data" / "target.fasta"
    db.parent.mkdir()
    db.write_text(">sp|P1|X\nMKV\n")
    mz = tmp_path / "data" / "s.mzML"
    mz.write_text("<mzML/>")
    out = tmp_path / "node"

    def build(p, ins, output_root):
        TOOL_SPECS["msfragger-closed"].build_command(p, ins, output_root)
        return [sys.executable, "-c", _STUB, str(output_root / "fragger.params")]

    spec = dataclasses.replace(TOOL_SPECS["msfragger-closed"], build_command=build,
        hooks={**TOOL_SPECS["msfragger-closed"].hooks, "validate_inputs": lambda *a: None})
    params = {"binary_path": "x.jar", "database_path": str(db), "run_id": "t"}
    before = _snapshot(tmp_path / "data")
    asyncio.run(run_tool_process(
        spec, (InputSpec(path=str(mz), input_type=InputType.PRIMARY, name=mz.name),), out, params,
        ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)))
    return tmp_path / "data", before, out


def test_the_fasta_directory_is_untouched_after_the_run(tmp_path):
    data, before, out = _run(tmp_path)
    after = _snapshot(data)
    assert after == before, f"输入目录变了: {set(after) ^ set(before)}"


def test_the_index_lands_beside_a_symlink_in_the_node_dir(tmp_path):
    data, before, out = _run(tmp_path)
    staged = out / "target.fasta"
    assert staged.read_text() == (data / "target.fasta").read_text()
    assert staged.is_symlink() and staged.samefile(data / "target.fasta")
    assert (out / "target.fasta.1.pepindex").exists()
    assert f"database_name = {staged}" in (out / "fragger.params").read_text()
