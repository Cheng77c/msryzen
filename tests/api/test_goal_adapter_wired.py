"""The api layer must register the adapter provider that agent/goal.py uses."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_importing_api_app_registers_goal_adapter_provider() -> None:
    code = (
        "import topdown_agent.api.app\n"
        "from topdown_agent.agent import goal_controller\n"
        "p = goal_controller._adapter_provider\n"
        "assert p is not None and callable(p), p\n"
    )
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True,
                       text=True, timeout=240)
    assert r.returncode == 0, r.stderr[-2000:]
