"""Verify studio_entry startup adheres to D14 workspace layout (no residue outside .msryzen/)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

_CHILD = """
import topdown_agent.config as config
config.run_preflight = lambda **kw: None
import topdown_agent.runtime.backend_lock as backend_lock
def _stop_after_ws_setup(_state_dir):
    raise RuntimeError("stop-after-ws-setup")
backend_lock.hold_data_dir = _stop_after_ws_setup
try:
    import studio_entry
except RuntimeError as exc:
    if str(exc) != "stop-after-ws-setup":
        raise
"""


def test_studio_entry_build_creates_no_lineage_residue_in_workspace(tmp_path: Path) -> None:
    ws = tmp_path / "client workspace"
    ws.mkdir()
    (ws / "sample.raw").write_bytes(b"raw")
    env = {
        **os.environ,
        "STUDIO_STATE_DIR": str(tmp_path / "state"),
        "STUDIO_WORKSPACE": str(ws),
        "STUDIO_MEMORY_DIR": str(tmp_path / "mem"),
        "HOME": str(tmp_path / "home"),
        "LLM_API_KEY": "not-a-real-key",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    env.pop("STUDIO_DESKTOP_TOKEN", None)
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    entries = sorted(p.name for p in ws.iterdir())
    assert "lineage" not in entries
    assert [name for name in entries if name not in {"sample.raw", ".msryzen"}] == []
