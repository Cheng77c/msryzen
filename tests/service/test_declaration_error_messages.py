"""Fix 2 tests: actionable DeclarationError diagnostics for `_validate_from` and structured placeholders."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service import declarative


def test_invalid_from_explains_pack_vs_rendered_resources_output_dir() -> None:
    with pytest.raises(declarative.DeclarationError) as exc:
        declarative._validate_from("resource:sub.xml")
    msg = str(exc.value)
    assert "from: resource:sub.xml" in msg
    assert "pack:<rel>" in msg
    assert "output_dir" in msg
    assert "command.config.resources" in msg


def test_render_structured_config_distinguishes_undeclared_from_empty_runtime_value(tmp_path: Path) -> None:
    pack, run = tmp_path / "pack", tmp_path / "run"
    pack.mkdir()
    run.mkdir()
    (pack / "main.xml").write_text('<task dir="{{work_dir}}"><opt>{{opt}}</opt></task>\n', encoding="utf-8")

    # 1) Undeclared placeholder must report `undeclared`, list declared keys, and explain how to add it.
    cfg_undeclared = {
        "filename": "main.xml",
        "format": "xml",
        "template": "main.xml",
        "fields": [{"key": "opt", "from": "param:opt"}],
    }
    with pytest.raises(declarative.DeclarationError) as exc_undeclared:
        declarative.render_config(cfg_undeclared, {}, {"opt": "v"}, run, pack)
    msg_u = str(exc_undeclared.value)
    assert "undeclared" in msg_u.lower()
    assert "{{work_dir}}" in msg_u
    assert "['opt']" in msg_u
    assert "command.config.fields" in msg_u
    assert "has no non-empty scalar runtime value" not in msg_u

    # 2) Declared placeholder with empty/None runtime value reports runtime non-empty scalar issue.
    (pack / "main2.xml").write_text('<task><opt>{{opt}}</opt></task>\n', encoding="utf-8")
    cfg_empty = {
        "filename": "main2.xml",
        "format": "xml",
        "template": "main2.xml",
        "fields": [{"key": "opt", "from": "param:opt"}],
    }
    with pytest.raises(declarative.DeclarationError) as exc_empty:
        declarative.render_config(cfg_empty, {}, {}, run, pack)
    msg_e = str(exc_empty.value)
    assert "{{opt}}" in msg_e
    assert "scalar runtime value" in msg_e
    assert "undeclared" not in msg_e.lower()
