"""Real-bwrap tests: <state_dir>/backups is unreadable inside the sandbox, and nothing legitimate breaks."""
from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

import pytest

from topdown_agent.agent.tools import bash_ops

pytestmark = [
    pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed"),
    pytest.mark.asyncio,
]
_SECRET = "BACKUP_SECRET_PAYLOAD"
# (workspace-relative state dir, human id). "." is workspace == state dir.
# "shared" = state dir is $HOME (never folded into one mask), outside the workspace.
_LAYOUTS = ["state", "sub/state", "absent-sub/state", ".", "shared"]
_WHEN = ["early", "late", "never"]


def _env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rel_state: str) -> tuple[Path, Path]:
    ws, home = tmp_path / "ws", tmp_path / "home"
    home.mkdir()
    ws.mkdir()
    for name in ("STUDIO_THREAD_WORKSPACE_ROOT", "STUDIO_SANDBOX_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    state = home.resolve() if rel_state == "shared" else (ws / rel_state).resolve() if rel_state != "." else ws
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state))
    return ws, state


def _plant(state: Path) -> None:
    (state / "backups").mkdir(parents=True, exist_ok=True)
    (state / "backups" / "dump.txt").write_text(_SECRET, encoding="utf-8")


async def _run(ws: Path, state: Path, when: str, tid: str, precreate: bool) -> str:
    """One sandboxed command; `late` plants backups on the host only after the sandbox is already running."""
    if when == "early":
        _plant(state)
    elif precreate:
        state.mkdir(parents=True, exist_ok=True)
    cmd = (
        "touch started; for i in $(seq 100); do [ -e go ] && break; sleep 0.1; done; "
        f"cat {state}/backups/dump.txt 2>&1; echo END; "
        "mkdir -p analysis && echo customer > analysis/ok.txt && echo WS_WRITE_OK"
    )
    task = asyncio.create_task(bash_ops.run_sandboxed(cmd, workspace=str(ws), thread_id=tid))
    for _ in range(300):
        if (ws / "started").exists():
            break
        await asyncio.sleep(0.1)
    if when == "late":
        _plant(state)
    (ws / "go").write_text("", encoding="utf-8")
    return await task


@pytest.mark.parametrize("precreate", [False, True], ids=["state-absent", "state-exists"])
@pytest.mark.parametrize("when", _WHEN)
@pytest.mark.parametrize("rel_state", _LAYOUTS)
async def test_backups_unreadable_and_workspace_writable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rel_state: str, when: str, precreate: bool,
) -> None:
    ws, state = _env(tmp_path, monkeypatch, rel_state)
    out = await _run(ws, state, when, f"t-{when}", precreate)
    assert "END" in out and "WS_WRITE_OK" in out, out
    assert _SECRET not in out, out
    assert (ws / "analysis/ok.txt").read_text(encoding="utf-8").strip() == "customer"
    if when == "never":  # an existing state dir gets an empty backups mount point; nothing else appears
        assert not (state / "backups").exists() or list((state / "backups").iterdir()) == []
    if rel_state == "absent-sub/state" and when == "never" and not precreate:
        assert not (ws / "absent-sub").exists()


@pytest.mark.parametrize("rel_state", ["state", ".", "shared"])
async def test_backups_symlink_is_not_followed_and_marker_stays_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rel_state: str,
) -> None:
    ws, state = _env(tmp_path, monkeypatch, rel_state)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "marker.txt").write_text(_SECRET, encoding="utf-8")
    state.mkdir(parents=True, exist_ok=True)
    (state / "backups").symlink_to(outside, target_is_directory=True)
    cmd = (
        f"cat {state}/backups/marker.txt 2>&1; echo END; "
        "mkdir -p analysis && echo customer > analysis/ok.txt && echo WS_WRITE_OK"
    )
    out = await bash_ops.run_sandboxed(cmd, workspace=str(ws), thread_id=f"t-link-{rel_state.replace('.', 'ws')}")
    assert "END" in out and "WS_WRITE_OK" in out, out
    assert _SECRET not in out, out
    assert (state / "backups").is_symlink()
    assert sorted(p.name for p in outside.iterdir()) == ["marker.txt"]
    assert (ws / "analysis/ok.txt").read_text(encoding="utf-8").strip() == "customer"
