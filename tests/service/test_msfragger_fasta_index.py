"""P0-2c:MSFragger 把 <fasta>.<n>.pepindex 写在 FASTA 旁边(只读数据下报 Read-only file system)。

桩工具照真实写法:读 fragger.params 的 database_name,在它旁边写 `<db>.1.pepindex`。
先红后绿见 /share/jubao/c2-logs/exec/phase1/p0-2c/{red,green}-msfragger.txt。
"""
from __future__ import annotations

import asyncio
import hashlib
import os
import sys
from pathlib import Path

from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import toolsandbox
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import TOOL_SPECS

_STUB = (
    f"#!{sys.executable}\n"
    "import pathlib, sys\n"
    "pfile = pathlib.Path(sys.argv[sys.argv.index('-jar') + 2])\n"
    "lines = pfile.read_text().splitlines()\n"
    "db = [l for l in lines if l.startswith('database_name = ')][0].split(' = ', 1)[1].strip()\n"
    "db_path = pathlib.Path(db)\n"
    "assert db_path.parent == pfile.parent and not db_path.is_symlink()\n"
    "pathlib.Path(db + '.1.pepindex').write_text('index')\n"
    "(pfile.parent / 's.pepXML').write_text('<x/>')\n"
    "(pfile.parent / 's.pin').write_text('SpecId\\n')\n"
)


def _snapshot(root: Path) -> dict[str, tuple[int, str]]:
    return {str(p.relative_to(root)): (p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest())
            for p in sorted(root.rglob("*")) if p.is_file()}


def _run(tmp_path: Path):
    db = tmp_path / "data" / "target.fasta"
    db.parent.mkdir()
    db.write_text(">sp|P1|X\nMKV\n>rev_sp|P1|X\nVKM\n")
    mz = tmp_path / "data" / "s.mzML"
    mz.write_text("<mzML/>")
    out = tmp_path / "node"
    fake_java = tmp_path / "fake-java.sh"
    fake_java.write_text(_STUB, encoding="utf-8")
    fake_java.chmod(0o755)
    params = {
        "binary_path": "x.jar",
        "launcher_path": str(fake_java),
        "database_path": str(db),
        "ram_gb": 8,
        "run_id": "t",
        "_workspace_root": str(tmp_path),
    }
    before = _snapshot(tmp_path / "data")
    old = os.environ.get(toolsandbox.ENV_DISABLE)
    os.environ[toolsandbox.ENV_DISABLE] = "1"
    try:
        res = asyncio.run(run_tool_process(
            TOOL_SPECS["msfragger-closed"],
            (InputSpec(path=str(mz), input_type=InputType.PRIMARY, name=mz.name),),
            out,
            params,
            ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0),
        ))
    finally:
        if old is None:
            os.environ.pop(toolsandbox.ENV_DISABLE, None)
        else:
            os.environ[toolsandbox.ENV_DISABLE] = old
    assert res.status == "completed", res.error_message
    return tmp_path / "data", before, out


def test_the_fasta_directory_is_untouched_after_the_run(tmp_path):
    data, before, out = _run(tmp_path)
    after = _snapshot(data)
    assert after == before, f"输入目录变了: {set(after) ^ set(before)}"


def test_the_index_lands_beside_a_real_staged_copy_in_the_node_dir(tmp_path):
    data, before, out = _run(tmp_path)
    assert (out / "target.fasta.1.pepindex").exists()
    assert f"database_name = {out / 'target.fasta'}" in (out / "fragger.params").read_text()
    # Platform ME staging removes the temporary copy during post-run cleanup.
    assert not (out / "target.fasta").exists()
