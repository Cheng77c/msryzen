from pathlib import Path
import shutil

import pytest

from topdown_agent.tools_doctor import Probe, run_doctor


@pytest.mark.parametrize("display,available,expected", [
    (":42", True, "display"),
    (None, True, "Xvfb"),
    (None, False, "none"),
])
def test_wine_display_is_informational(tmp_path: Path, monkeypatch, display, available, expected):
    binary = tmp_path / "tool.exe"
    binary.write_text("tool")
    if display is None:
        monkeypatch.delenv("DISPLAY", raising=False)
    else:
        monkeypatch.setenv("DISPLAY", display)
    original_which = shutil.which
    monkeypatch.setattr(shutil, "which", lambda cmd, *args, **kw:
                        ("/usr/bin/Xvfb" if available else None)
                        if cmd == "Xvfb" else original_which(cmd, *args, **kw))
    wine = Probe("example", "/tool.exe", ("wine", "{artifact}"))
    plain = Probe("plain", "/tool.exe", ("{artifact}",))
    report = run_doctor(probes=(wine, plain), root=tmp_path, execute=False)
    assert report["ok"] is True
    assert report["summary"] == {"passed": 2, "failed": 0, "total": 2}
    assert report["checks"][0]["display_environment"] == expected
    assert "display_environment" not in report["checks"][1]
