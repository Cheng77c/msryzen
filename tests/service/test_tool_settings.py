"""Global tool settings: which tools are switched off, stored once for everything.

Design (tool management) §2.1: one JSON file under $STUDIO_WORKSPACE, written
under a file lock through a temp file and os.replace, so two switches flipped
at the same time both land and a reader never sees half a file.
"""
from __future__ import annotations


import json
import threading
from pathlib import Path

import pytest

from topdown_agent.service import tool_settings


def test_nothing_is_disabled_before_anything_was_written(tmp_path: Path) -> None:
    assert tool_settings.read_disabled(tmp_path) == frozenset()


def test_non_utf8_tool_settings_reports_a_problem_and_preserves_the_file(tmp_path):
    path = tmp_path / tool_settings.SETTINGS_FILE
    path.write_bytes(b"{\xff}")
    assert tool_settings.read_disabled(tmp_path) == frozenset()
    assert "UnicodeDecodeError" in tool_settings.problem(tmp_path)
    with pytest.raises(tool_settings.SettingsUnreadable, match="UnicodeDecodeError"):
        tool_settings.set_enabled("tool", False, tmp_path)
    assert path.read_bytes() == b"{\xff}"


def test_disable_then_enable_round_trips_through_the_file(tmp_path: Path) -> None:
    tool_settings.set_enabled("msbooster", False, tmp_path)
    data = json.loads((tmp_path / "tool-settings.json").read_text(encoding="utf-8"))
    assert data == {"schema_version": 1, "disabled": ["msbooster"]}
    assert tool_settings.read_disabled(tmp_path) == {"msbooster"}
    tool_settings.set_enabled("msbooster", True, tmp_path)
    assert tool_settings.read_disabled(tmp_path) == frozenset()


def test_the_default_root_is_under_studio_workspace(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    tool_settings.set_enabled("sage", False)
    assert (tmp_path / ".msryzen/state/registry" / "tool-settings.json").is_file()
    assert tool_settings.user_packs_dir() == (tmp_path / ".msryzen/state/registry" / "toolpacks").resolve()


def test_concurrent_writers_lose_nothing(tmp_path: Path) -> None:
    """Acceptance 7: read-modify-write under the lock; no switch is dropped."""
    names = [f"tool-{i}" for i in range(24)]
    start = threading.Barrier(len(names))

    def flip(name: str) -> None:
        start.wait()
        tool_settings.set_enabled(name, False, tmp_path)

    threads = [threading.Thread(target=flip, args=(n,)) for n in names]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert tool_settings.read_disabled(tmp_path) == set(names)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "tool-settings.json", "tool-settings.json.lock"]


def test_the_message_names_the_tool_by_its_label() -> None:
    spec = type("S", (), {"name": "msbooster", "label": "MSBooster"})()
    assert tool_settings.disabled_message(spec) == "工具「MSBooster」已在设置中停用，启用后才能运行"


def test_tool_settings_has_no_duplicate_function_definitions() -> None:
    """Keep one definition per function in tool_settings."""
    import ast
    from collections import Counter
    tree = ast.parse(Path(tool_settings.__file__).read_text(encoding="utf-8"))
    names = Counter(n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))
    assert [n for n, c in names.items() if c > 1] == []


def test_readonly_products_setting_and_trust_tier_removal(tmp_path: Path) -> None:
    assert tool_settings.read_readonly_products(tmp_path) is False
    path = tmp_path / tool_settings.SETTINGS_FILE
    path.write_text(json.dumps({"schema_version": 1, "readonly_products": True}), encoding="utf-8")
    assert tool_settings.read_readonly_products(tmp_path) is True
    assert tool_settings.problem(tmp_path) is None
    path.write_text(json.dumps({"schema_version": 1, "readonly_products": "yes"}), encoding="utf-8")
    assert tool_settings.read_readonly_products(tmp_path) is False
    assert tool_settings.problem(tmp_path) is not None
    for removed in ("StagingSettings", "read_staging", "read_staging_for", "set_degraded"):
        assert not hasattr(tool_settings, removed)


def test_read_readonly_products_for_merges_local_registry_root(tmp_path: Path, monkeypatch) -> None:
    global_ws = tmp_path / "global_ws"
    global_ws.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(global_ws))
    local_root = tmp_path / "local_registry"
    local_root.mkdir()
    (local_root / tool_settings.SETTINGS_FILE).write_text(
        json.dumps({"schema_version": 1, "readonly_products": True}), encoding="utf-8",
    )
    local_spec = type("S", (), {"name": "demo", "registry_root": str(local_root)})()
    global_spec = type("S", (), {"name": "demo", "registry_root": None})()
    assert tool_settings.read_readonly_products_for(local_spec) is True
    assert tool_settings.read_readonly_products_for(global_spec) is False
