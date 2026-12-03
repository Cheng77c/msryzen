"""`topdown_agent.service` must import without `topdown_agent.runtime` first.

The reverse import in `runtime/watcher.py` and `runtime/job_manager.py` used to
close a cycle (service -> runner -> topdown_agent.runtime -> job_manager ->
service), so `from topdown_agent.service import sandbox` raised ImportError
unless the caller happened to have imported `topdown_agent.runtime` already.
The bench runner worked around it by loading sandbox.py by file path
(m11-b §5.4 / m11-b-fix §4.2); this test is what makes that unnecessary.

A subprocess, on purpose: inside pytest half the tree is in `sys.modules`
already, which is exactly the accident the cycle hid behind.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", code], cwd=_ROOT, capture_output=True, text=True,
        timeout=120,
    )


def test_service_submodule_imports_without_the_runtime_package() -> None:
    proc = _run("from topdown_agent.service import sandbox; print(sandbox.__name__)")
    assert proc.returncode == 0, proc.stderr
    assert "topdown_agent.service.sandbox" in proc.stdout


def test_the_service_package_itself_imports_first() -> None:
    proc = _run(
        "import topdown_agent.service as s; print(s.ToolService.__name__, s.RunHandle.__name__)"
    )
    assert proc.returncode == 0, proc.stderr
    assert "ToolService RunHandle" in proc.stdout


def test_importing_the_runtime_first_still_works() -> None:
    """The other direction must not have been traded away for the first one."""
    proc = _run(
        "import topdown_agent.runtime as r; import topdown_agent.service as s; "
        "print(r.JobManager.__name__, s.ToolService.__name__)"
    )
    assert proc.returncode == 0, proc.stderr
    assert "JobManager ToolService" in proc.stdout
