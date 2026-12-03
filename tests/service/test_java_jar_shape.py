"""rvW P2-1: java starts a jar only as `-jar <file>.jar`, launcher or not."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service import toolpacks
from tests.service.test_toolpack_runtime_shape import _pack, _load


def test_a_launcher_java_with_a_jar_binary_is_refused(tmp_path: Path) -> None:
    d = _pack(tmp_path, "/opt/x/tool.jar", extra={"launcher": "java"})
    with pytest.raises(toolpacks.ToolpackError) as exc:
        _load(d)
    assert "const:-jar" in str(exc.value)


def test_java_with_dash_jar_and_a_jar_still_loads(tmp_path: Path) -> None:
    d = _pack(tmp_path, "java", ["binary", "const:-jar", "const:/opt/x/tool.jar", "input:spectra"])
    assert _load(d) is not None
