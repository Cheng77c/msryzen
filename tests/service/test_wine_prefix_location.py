"""rvW P2-4: the wine prefix goes through the same location check as a program."""
from __future__ import annotations

import json

import pytest

from topdown_agent.service import toolsandbox


@pytest.mark.skipif(not toolsandbox.available(), reason="bubblewrap not installed")
class TestWinePrefixLocation:
    def _argv(self, tmp_path, **kw):
        out = tmp_path / "out"
        out.mkdir(exist_ok=True)
        return toolsandbox.build_argv(["/usr/bin/python3", "/pack/run.py"], output_root=out,
                                      binary="/usr/bin/python3", wine=True, **kw)

    def test_a_prefix_in_a_hidden_location_is_refused_not_bound(self, tmp_path, monkeypatch):
        area = tmp_path / "hidden"
        (area / "bottle" / "drive_c").mkdir(parents=True)
        (area / "bottle" / "marker.txt").write_text("secret-marker")
        monkeypatch.setenv("STUDIO_SANDBOX_DENY_READ_EXTRA", json.dumps([str(area)]))
        monkeypatch.setenv("WINEPREFIX", str(area / "bottle"))
        with pytest.raises(toolsandbox.ProgramLocationRefused) as exc:
            self._argv(tmp_path)
        assert "wine 前缀位于受保护或过宽的位置" in str(exc.value)
        assert "secret-marker" not in str(exc.value) and str(area) not in str(exc.value)

    def test_a_link_into_a_hidden_location_is_refused_too(self, tmp_path, monkeypatch):
        area = tmp_path / "hidden"
        (area / "bottle").mkdir(parents=True)
        link = tmp_path / "innocent"
        link.symlink_to(area / "bottle")
        monkeypatch.setenv("STUDIO_SANDBOX_DENY_READ_EXTRA", json.dumps([str(area)]))
        monkeypatch.setenv("WINEPREFIX", str(link))
        with pytest.raises(toolsandbox.ProgramLocationRefused):
            self._argv(tmp_path)

    def test_a_prefix_that_is_a_whole_top_level_directory_is_refused(self, tmp_path, monkeypatch):
        monkeypatch.setenv("WINEPREFIX", "/opt")
        with pytest.raises(toolsandbox.ProgramLocationRefused):
            self._argv(tmp_path)

    def test_an_ordinary_prefix_is_still_bound(self, tmp_path, monkeypatch):
        bottle = tmp_path / "bottle"
        (bottle / "drive_c").mkdir(parents=True)
        monkeypatch.setenv("WINEPREFIX", str(bottle))
        monkeypatch.delenv("STUDIO_SANDBOX_DENY_READ_EXTRA", raising=False)
        argv = self._argv(tmp_path)
        assert str(bottle) in [argv[i + 1] for i, a in enumerate(argv) if a == "--ro-bind"]
