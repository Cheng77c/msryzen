"""Candidate ranking tests verifying MaxQuant CLI binaries rank above GUI exe."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.launcher.manifest import RestrictedToolSpec
from topdown_agent.launcher.paths import LauncherPaths
from topdown_agent.runtime import tool_discovery_view as tdv
from topdown_agent.runtime.tool_discovery_view import collect_restricted_candidates


def test_collect_restricted_candidates_prefers_maxquant_dll_over_gui_exe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    mq_dir = tmp_path / "mq"
    mq_dir.mkdir()
    gui_exe = mq_dir / "MaxQuant.exe"
    cmd_dll = mq_dir / "MaxQuantCmd.dll"
    gui_exe.write_bytes(b"exe")
    cmd_dll.write_bytes(b"dll")
    gui_exe.chmod(0o755)
    cmd_dll.chmod(0o755)

    specs = {
        "maxquant": RestrictedToolSpec(
            name="maxquant",
            version="2.4",
            acquire="url_or_import",
            accepted_sha256=("a" * 64,),
            requires=("dotnet8",),
            license_url="https://maxquant.org/",
            official_url="https://maxquant.org/",
        )
    }
    monkeypatch.setattr(
        tdv,
        "_raw_restricted_candidates",
        lambda _specs: [
            ("maxquant", str(gui_exe), "2.4"),
            ("maxquant", str(cmd_dll), "2.4"),
        ],
    )
    monkeypatch.setattr(tdv.tool_supply, "is_startable", lambda _p: True)

    paths = LauncherPaths(
        data_dir=tmp_path / "data",
        state_dir=tmp_path / "state",
        run_dir=tmp_path / "run",
        run_dir_from_xdg=False,
        pg_sock_dir=tmp_path / "pg",
        pg_sock_fallback=False,
    )
    rows, _ = collect_restricted_candidates(paths, specs)
    mq_rows = [r for r in rows if r["tool"] == "maxquant"]
    assert len(mq_rows) == 2
    assert Path(mq_rows[0]["path"]) == cmd_dll
