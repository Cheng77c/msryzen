"""Write-boundary invariants for shell and Python-kernel sandboxes."""
from __future__ import annotations

import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from topdown_agent.agent.tools.bash_ops import run_sandboxed
from topdown_agent.service.kernel_host import PythonKernel

requires_bwrap = pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")

_RO_TARGETS = (
    ".msryzen/state/registry/evil.json",
    ".msryzen/state/threads/sess-a/written.jsonl",
    ".msryzen/memory/evil.md",
    ".msryzen/artifacts/evil.txt",
    ".mcp.json",
)


@pytest.fixture
def boundary_root() -> Iterator[Path]:
    """A scratch root outside /tmp: the sandbox mounts its own scratch over /tmp, so a parent dir
    under /tmp is writable inside the sandbox and would not exercise the read-only host boundary."""
    root = Path(tempfile.mkdtemp(prefix="td-boundary-", dir="/var/tmp"))
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _setup_boundary_workspace(tmp_path: Path) -> tuple[Path, Path]:
    ws = tmp_path / "ws"
    ws.mkdir()
    sibling = tmp_path / "sibling"
    sibling.mkdir()
    (sibling / "seed.txt").write_text("host")
    return ws, sibling


@requires_bwrap
@pytest.mark.asyncio
async def test_bash_sandbox_write_boundary_rejects_outside_and_ro_paths(boundary_root):
    ws, sibling = _setup_boundary_workspace(boundary_root)
    out = await run_sandboxed(
        f"(echo bad > {boundary_root}/parent.txt) 2>/dev/null || echo PARENT_BLOCKED; "
        f"(echo bad > {sibling}/seed.txt) 2>/dev/null || echo SIB_BLOCKED; "
        "(echo bad > .msryzen/state/registry/evil.json) 2>/dev/null || echo REG_BLOCKED; "
        "(echo bad > .msryzen/state/threads/sess-a/written.jsonl) 2>/dev/null || echo LEDGER_BLOCKED; "
        "(echo bad > .msryzen/memory/evil.md) 2>/dev/null || echo MEM_BLOCKED; "
        "(echo bad > .msryzen/artifacts/evil.txt) 2>/dev/null || echo ART_BLOCKED; "
        "(echo bad > .mcp.json) 2>/dev/null || echo MCP_BLOCKED; "
        "echo ok > ok.txt && echo ok > .msryzen/runs/ok.txt && echo tmpok > /tmp/ok.txt",
        workspace=str(ws), thread_id="sess-a",
    )
    for token in (
        "PARENT_BLOCKED", "SIB_BLOCKED", "REG_BLOCKED", "LEDGER_BLOCKED",
        "MEM_BLOCKED", "ART_BLOCKED", "MCP_BLOCKED",
    ):
        assert token in out, out
    assert not (boundary_root / "parent.txt").exists()
    assert (sibling / "seed.txt").read_text() == "host"
    for rel in _RO_TARGETS:
        assert not (ws / rel).exists(), rel
    assert (ws / "ok.txt").read_text().strip() == "ok"
    assert (ws / ".msryzen/runs/ok.txt").read_text().strip() == "ok"
    assert (ws / ".msryzen/scratch/sess-a/ok.txt").read_text().strip() == "tmpok"


@requires_bwrap
@pytest.mark.asyncio
async def test_python_kernel_sandbox_write_boundary_rejects_outside_and_ro_paths(boundary_root):
    ws, sibling = _setup_boundary_workspace(boundary_root)
    k = PythonKernel(str(ws), thread_id="sess-a")
    try:
        res = await k.execute(
            f"""
results = {{}}
for label, target in [
    ("parent", {str(boundary_root / "parent.txt")!r}),
    ("sibling", {str(sibling / "seed.txt")!r}),
    ("reg", ".msryzen/state/registry/evil.json"),
    ("ledger", ".msryzen/state/threads/sess-a/written.jsonl"),
    ("mem", ".msryzen/memory/evil.md"),
    ("art", ".msryzen/artifacts/evil.txt"),
    ("mcp", ".mcp.json"),
]:
    try:
        open(target, "w").write("bad")
        results[label] = "WRITABLE"
    except OSError as exc:
        results[label] = type(exc).__name__
open("ok.txt", "w").write("ok")
open(".msryzen/runs/ok.txt", "w").write("ok")
open("/tmp/k.txt", "w").write("tmpok")
results
"""
        )
        assert res.ok, res.error
        assert "'WRITABLE'" not in (res.value or ""), res.value
    finally:
        await k.close()
    assert not (boundary_root / "parent.txt").exists()
    assert (sibling / "seed.txt").read_text() == "host"
    for rel in _RO_TARGETS:
        assert not (ws / rel).exists(), rel
    assert (ws / "ok.txt").read_text().strip() == "ok"
    assert (ws / ".msryzen/runs/ok.txt").read_text().strip() == "ok"
    assert (ws / ".msryzen/scratch/sess-a/k.txt").read_text().strip() == "tmpok"


@requires_bwrap
@pytest.mark.asyncio
async def test_sandbox_and_kernel_isolate_session_scratch_across_threads(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    await run_sandboxed("echo secretA > /tmp/secret.txt", workspace=str(ws), thread_id="sess-a")
    assert (ws / ".msryzen/scratch/sess-a/secret.txt").read_text().strip() == "secretA"

    k = PythonKernel(str(ws), thread_id="sess-b")
    try:
        res = await k.execute(
            "import os; (os.path.exists('/tmp/secret.txt'), os.listdir('.msryzen/scratch'))"
        )
        assert res.ok and res.value == "(False, ['sess-b'])", res
    finally:
        await k.close()
