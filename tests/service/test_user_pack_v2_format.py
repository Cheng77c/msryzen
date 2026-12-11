"""Tests for pack_schema 1 user and workspace tool packs and legacy format rejection."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

from tests import _trust_doubles
from tests._links import symlink_or_skip
from tests.helpers.user_pack import write_user_pack
from topdown_agent.service import (
    registry,
    tool_catalog,
    tool_settings,
    toolpacks,
    toolsandbox,
    trust,
    user_packs,
)
from topdown_agent.service.service import ToolService

_TRUE = sys.executable if sys.platform == "win32" else "/bin/true"


@pytest.fixture(autouse=True)
def _studio_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    studio = tmp_path / "studio"
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio))
    _trust_doubles.confirm(monkeypatch, tmp_path / "trust", _TRUE)
    return studio


def _write_legacy_pack(root: Path, name: str) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema_version": 2,
        "name": name,
        "version": "1.0",
        "label": name,
        "summary": "legacy pack",
        "family": ["utility"],
        "binary": {"program": _TRUE},
        "supported_input_extensions": [".fasta"],
        "inputs": [{"role": "database", "type": "fasta", "extensions": [".fasta"]}],
        "outputs": [{"pattern": "*_out.fasta", "type": "fasta", "required": True}],
        "params": [{"name": "threads", "type": "int", "default": 1, "core": True, "description": "t"}],
        "run": {
            "kind": "argv",
            "argv": {
                "param_style": "openms",
                "inputs": [{"role": "database", "flag": "-in", "extensions": [".fasta"]}],
                "output": {"flag": "-out", "name": "{stem}_out.fasta"},
            },
        },
    }
    (d / "tool.yaml").write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return d


def test_user_pack_loads_from_suite_version_layout_and_records_pack_dirs(tmp_path: Path) -> None:
    packs_dir = tool_settings.user_packs_dir()
    suite_dir = write_user_pack(packs_dir, "alpha-suite", "1.2.0", tools={"alpha-tool": {}}, binary=_TRUE)

    view = registry.view(None)
    assert "alpha-tool" in view.tools, view.invalid
    spec = view.tools["alpha-tool"]
    assert spec.origin == "user"
    assert spec.pack is not None
    assert spec.pack.suite_dir.resolve() == suite_dir.resolve()
    assert spec.pack.tool_dir.resolve() == (suite_dir / "tools" / "alpha-tool").resolve()
    assert trust.pack_dir_for(spec, None) == spec.pack.suite_dir
    assert tool_catalog._install_dir(spec) == spec.pack.suite_dir


def test_workspace_pack_loads_from_suite_version_layout_and_records_pack_dirs(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    suite_dir = write_user_pack(
        ws / ".msryzen" / "toolpacks", "beta-suite", "0.5", tools={"beta-tool": {}}, binary=_TRUE,
    )

    view = registry.view(ws)
    assert "beta-tool" in view.tools, view.invalid
    spec = view.tools["beta-tool"]
    assert spec.origin == "workspace"
    assert spec.pack is not None
    assert spec.pack.suite_dir.resolve() == suite_dir.resolve()
    assert spec.pack.tool_dir.resolve() == (suite_dir / "tools" / "beta-tool").resolve()
    assert trust.pack_dir_for(spec, ws) == spec.pack.suite_dir


def test_multi_tool_user_suite_loads_all_tools_and_records_distinct_tool_dirs(tmp_path: Path) -> None:
    packs_dir = tool_settings.user_packs_dir()
    suite_dir = write_user_pack(
        packs_dir,
        "multi-suite",
        "2.0",
        tools={"tool-one": {}, "tool-two": {}},
        binary=_TRUE,
    )

    view = registry.view(None)
    assert {"tool-one", "tool-two"} <= set(view.tools), view.invalid
    s1, s2 = view.tools["tool-one"], view.tools["tool-two"]
    assert s1.pack.suite_dir.resolve() == suite_dir.resolve()
    assert s2.pack.suite_dir.resolve() == suite_dir.resolve()
    assert s1.pack.tool_dir.resolve() == (suite_dir / "tools" / "tool-one").resolve()
    assert s2.pack.tool_dir.resolve() == (suite_dir / "tools" / "tool-two").resolve()


def test_legacy_tool_yaml_user_and_workspace_packs_rejected_with_legacy_code(tmp_path: Path) -> None:
    packs_dir = tool_settings.user_packs_dir()
    legacy_user = _write_legacy_pack(packs_dir, "old-user")
    ws = tmp_path / "ws"
    legacy_ws = _write_legacy_pack(ws / ".msryzen" / "toolpacks", "old-ws")

    view = registry.view(ws)
    assert "old-user" not in view.tools and "old-user" in view.invalid
    assert "LEGACY_PACK_FORMAT" in view.invalid["old-user"]
    assert "old-ws" not in view.tools and "old-ws" in view.invalid
    assert "LEGACY_PACK_FORMAT" in view.invalid["old-ws"]

    insp = user_packs.inspect(str(legacy_user), registry.default_locator)
    assert insp.report["ok"] is False
    assert any("LEGACY_PACK_FORMAT" in e for e in insp.errors_en)
    assert any("请按新格式重建" in e for e in insp.report["errors"])

    with pytest.raises(toolpacks.ToolpackError, match="LEGACY_PACK_FORMAT"):
        toolpacks.load_workspace_pack(ws, "old-ws")
    assert legacy_ws.is_dir()


def test_user_pack_colliding_with_builtin_tool_is_rejected(tmp_path: Path) -> None:
    packs_dir = tool_settings.user_packs_dir()
    write_user_pack(packs_dir, "hijack-suite", "1.0", tools={"toppic": {}}, binary=_TRUE)

    view = registry.view(None)
    assert view.tools["toppic"].origin == "builtin"
    assert any("shadow" in msg for msg in view.invalid.values())


def test_symlink_inside_user_pack_pointing_outside_is_rejected(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("SECRET\n", encoding="utf-8")
    packs_dir = tool_settings.user_packs_dir()
    suite_dir = write_user_pack(packs_dir, "link-suite", "1.0", tools={"link-tool": {}}, binary=_TRUE)
    symlink_or_skip(suite_dir / "tools" / "link-tool" / "escape.txt", outside)

    view = registry.view(None)
    assert "link-tool" not in view.tools
    assert any(
        "symlink" in msg.lower() or "symbolic link" in msg.lower()
        for msg in view.invalid.values()
    ), view.invalid


def test_hooks_py_is_rejected_in_user_and_workspace_suite_packs(tmp_path: Path) -> None:
    packs_dir = tool_settings.user_packs_dir()
    write_user_pack(
        packs_dir,
        "hook-user",
        "1.0",
        tools={"hook-user": {}},
        tool_files={"hook-user": {"hooks.py": "x = 1\n"}},
        binary=_TRUE,
    )
    ws = tmp_path / "ws"
    write_user_pack(
        ws / ".msryzen" / "toolpacks",
        "hook-ws",
        "1.0",
        tools={"hook-ws": {}},
        tool_files={"hook-ws": {"scripts/hooks.py": "x = 1\n"}},
        binary=_TRUE,
    )

    view = registry.view(ws)
    assert "hook-user" not in view.tools
    assert "hook-ws" not in view.tools
    assert sum("hooks.py" in msg for msg in view.invalid.values()) >= 2, view.invalid


def test_two_user_packs_declaring_same_tool_are_rejected(tmp_path: Path) -> None:
    packs_dir = tool_settings.user_packs_dir()
    write_user_pack(packs_dir, "suite-a", "1.0", tools={"dup-tool": {}}, binary=_TRUE)
    write_user_pack(packs_dir, "suite-b", "1.0", tools={"dup-tool": {}}, binary=_TRUE)

    view = registry.view(None)
    assert "dup-tool" not in view.tools
    assert any("dup-tool" in k or "dup-tool" in v for k, v in view.invalid.items())


def test_workspace_pack_shadowing_user_pack_preserves_existing_rules(tmp_path: Path) -> None:
    packs_dir = tool_settings.user_packs_dir()
    write_user_pack(packs_dir, "shared-suite", "1.0", tools={"shared-tool": {}}, binary=_TRUE)
    ws = tmp_path / "ws"
    write_user_pack(ws / ".msryzen" / "toolpacks", "shared-suite", "1.1", tools={"shared-tool": {}}, binary=_TRUE)

    view_default = registry.view(ws)
    assert view_default.tools["shared-tool"].origin == "user"
    assert any("shadow" in msg for msg in view_default.invalid.values())

    view_draft = registry.view(ws, draft_tools=["shared-tool"])
    assert view_draft.tools["shared-tool"].origin == "workspace"
    assert view_draft.tools["shared-tool"].version == "1.1"


def test_remove_user_pack_deletes_only_suite_dir_without_escaping(tmp_path: Path) -> None:
    packs_dir = tool_settings.user_packs_dir()
    suite_a = write_user_pack(packs_dir, "rem-suite", "1.0", tools={"rem-tool": {}}, binary=_TRUE)
    sibling = write_user_pack(packs_dir, "keep-suite", "1.0", tools={"keep-tool": {}}, binary=_TRUE)

    user_packs.remove("rem-tool")
    assert not suite_a.exists()
    assert not (packs_dir / "rem-suite").exists()
    assert sibling.is_dir()
    assert "keep-tool" in registry.view(None).tools


def test_toolsandbox_mount_allowlist_requires_registered_suite_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    packs_dir = tool_settings.user_packs_dir()
    suite_dir = write_user_pack(
        packs_dir,
        "sb-suite",
        "1.0",
        tools={"sb-tool": {"binary": {"program": "bin/tool"}}},
        tool_files={"sb-tool": {"bin/tool": "#!/bin/sh\necho ok\n"}},
    )
    exe = suite_dir / "tools" / "sb-tool" / "bin" / "tool"
    exe.chmod(0o755)
    out = tmp_path / "out"
    out.mkdir()

    # Registered suite root is allowed.
    toolsandbox.check_program(str(exe), pack_root=suite_dir)

    # Toolpacks root, suite parent dir, and unregistered subdir are all refused.
    unregistered = packs_dir / "unregistered" / "1.0"
    unregistered.mkdir(parents=True)
    for bad_root in (packs_dir, suite_dir.parent, unregistered):
        with pytest.raises(toolsandbox.ProgramLocationRefused):
            toolsandbox.check_program(str(exe), pack_root=bad_root)


def test_service_resolve_tool_finds_user_and_workspace_suite_packs(tmp_path: Path) -> None:
    packs_dir = tool_settings.user_packs_dir()
    suite_dir = write_user_pack(packs_dir, "svc-suite", "1.0", tools={"svc-tool": {}}, binary=_TRUE)
    svc = ToolService()
    resolved = svc._resolve_tool("svc-tool")
    assert resolved.spec.origin == "user"
    assert resolved.spec.pack is not None
    assert resolved.spec.pack.suite_dir.resolve() == suite_dir.resolve()


def test_inspect_and_install_reject_legacy_dir_and_remove_deletes_whole_legacy_dir(tmp_path: Path) -> None:
    packs_dir = tool_settings.user_packs_dir()
    legacy_dir = _write_legacy_pack(packs_dir, "sort-table")
    stale_ver = legacy_dir / "1.0"
    stale_ver.mkdir()
    (stale_ver / "note.txt").write_text("stale\n", encoding="utf-8")
    keep_suite = write_user_pack(packs_dir, "keep-suite", "1.0", tools={"keep-tool": {}}, binary=_TRUE)

    ws = tmp_path / "ws"
    new_draft = write_user_pack(
        ws / ".msryzen" / "toolpacks", "sort-table", "1.0", tools={"sort-table": {}}, binary=_TRUE,
    )

    insp = user_packs.inspect(str(new_draft), registry.default_locator, allow_replace=True)
    assert insp.report["ok"] is False
    assert insp.conflict is None
    assert any("LEGACY_PACK_FORMAT" in e for e in insp.errors_en), insp.errors_en
    assert any("LEGACY_PACK_FORMAT" in e for e in insp.report["errors"]), insp.report["errors"]

    with pytest.raises(toolpacks.ToolpackError, match="LEGACY_PACK_FORMAT"):
        user_packs.install(str(new_draft), "sort-table", replace=True)
    assert (legacy_dir / "tool.yaml").is_file()

    # Nested workspace draft inside a legacy workspace draft dir is also rejected.
    ws_legacy = _write_legacy_pack(ws / ".msryzen" / "toolpacks", "old-draft")
    nested_ver = write_user_pack(
        ws / ".msryzen" / "toolpacks", "old-draft", "1.0", tools={"old-draft": {}}, binary=_TRUE,
    )
    assert (ws_legacy / "tool.yaml").is_file()
    nested_insp = user_packs.inspect(str(nested_ver), registry.default_locator)
    assert nested_insp.report["ok"] is False
    assert any("LEGACY_PACK_FORMAT" in e for e in nested_insp.errors_en), nested_insp.errors_en

    # Deleting the legacy pack removes the entire legacy directory (including stale subdirs).
    user_packs.remove("sort-table")
    assert not legacy_dir.exists()
    assert keep_suite.is_dir()


def test_remove_deletes_only_invalid_suite_when_valid_suite_shares_tool_name(tmp_path: Path) -> None:
    packs_dir = tool_settings.user_packs_dir()
    valid_a = write_user_pack(packs_dir, "suite-a", "1.0", tools={"shared-foo": {}}, binary=_TRUE)
    broken_b = write_user_pack(packs_dir, "suite-b", "1.0", tools={"shared-foo": {}}, binary=_TRUE)
    (broken_b / "tools" / "shared-foo" / "meta.yml").write_text("id: shared-foo\nbogus: [\n", encoding="utf-8")

    view = registry.view(None)
    assert "shared-foo" in view.tools
    assert view.tools["shared-foo"].pack.suite_dir.resolve() == valid_a.resolve()
    assert "shared-foo" in view.invalid
    assert Path(view.invalid_roots["shared-foo"]).resolve() == broken_b.resolve()

    user_packs.remove("shared-foo")
    assert not broken_b.exists()
    assert not (packs_dir / "suite-b").exists()
    assert valid_a.is_dir()
    assert "shared-foo" in registry.view(None).tools


def test_remove_uses_registry_path_and_version_granularity_without_name_fallback(tmp_path: Path) -> None:
    packs_dir = tool_settings.user_packs_dir()
    v1 = write_user_pack(packs_dir, "multi-ver", "1.0", tools={"tool-v1": {}}, binary=_TRUE)
    v2 = write_user_pack(packs_dir, "multi-ver", "2.0", tools={"tool-v2": {}}, binary=_TRUE)

    # Unrecorded suite name must not fall back to packs/<name> and wipe multiple versions.
    with pytest.raises(FileNotFoundError):
        user_packs.remove("multi-ver")
    assert v1.is_dir() and v2.is_dir()

    # Deleting v1 deletes only version dir 1.0, leaving 2.0 and suite parent intact.
    user_packs.remove("tool-v1")
    assert not v1.exists()
    assert v2.is_dir()
    assert "tool-v2" in registry.view(None).tools

    # Deleting the last remaining version deletes 2.0 and prunes empty suite dir.
    user_packs.remove("tool-v2")
    assert not v2.exists()
    assert not (packs_dir / "multi-ver").exists()


def test_remove_rejects_dotdot_and_symlink_boundaries_without_deleting(tmp_path: Path) -> None:
    packs_dir = tool_settings.user_packs_dir()
    packs_dir.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "keep.txt"
    sentinel.write_text("SAFE\n", encoding="utf-8")

    # 1. Suite/version ids with '..' are refused.
    for bad_name in ("../outside", "suite/..", "..", "a..b"):
        with pytest.raises((FileNotFoundError, ValueError)):
            user_packs.remove(bad_name)
    with pytest.raises(ValueError):
        user_packs.remove("outside", target_dir=packs_dir / ".." / "outside")
    assert sentinel.is_file()

    # 2. packs/<suite> symlink is refused and neither target nor symlink is deleted.
    sym_suite = packs_dir / "sym-suite"
    symlink_or_skip(sym_suite, outside)
    with pytest.raises((FileNotFoundError, ValueError)):
        user_packs.remove("sym-suite")
    with pytest.raises(ValueError):
        user_packs.remove("sym-suite", target_dir=sym_suite)
    assert sentinel.is_file() and sym_suite.is_symlink()

    # 3. packs/<suite>/<version> symlink is refused and nothing is deleted.
    real_suite = packs_dir / "real-suite"
    real_suite.mkdir()
    sym_ver = real_suite / "1.0"
    symlink_or_skip(sym_ver, outside)
    with pytest.raises((FileNotFoundError, ValueError)):
        user_packs.remove("real-suite/1.0")
    with pytest.raises(ValueError):
        user_packs.remove("real-suite/1.0", target_dir=sym_ver)
    assert sentinel.is_file() and sym_ver.is_symlink()


def test_pack_dir_helpers_do_not_fallback_by_name(tmp_path: Path) -> None:
    import dataclasses

    from topdown_agent.service.specs import TOOL_SPECS

    packs_dir = tool_settings.user_packs_dir()
    write_user_pack(packs_dir, "no-fallback", "1.0", tools={"no-fallback": {}}, binary=_TRUE)
    ws = tmp_path / "ws"
    write_user_pack(ws / ".msryzen" / "toolpacks", "no-fallback", "1.0", tools={"no-fallback": {}}, binary=_TRUE)

    base = next(iter(TOOL_SPECS.values()))
    user_no_pack = dataclasses.replace(base, name="no-fallback", origin="user", pack=None)
    ws_no_pack = dataclasses.replace(base, name="no-fallback", origin="workspace", pack=None)

    assert trust.pack_dir_for(user_no_pack, None) is None
    assert trust.pack_dir_for(ws_no_pack, ws) is None
    assert tool_catalog._install_dir(user_no_pack) is None
    assert not hasattr(toolpacks, "find_removable_pack_dir")
    assert not hasattr(toolpacks, "workspace_pack_dir")


def test_model_visible_pack_copy_replaces_tool_yaml_with_suite_and_meta() -> None:
    import subprocess

    from topdown_agent.agent.tools import file_ops, find_tools, toolpack_check
    from topdown_agent.service import pack_check

    assert "tool.yaml" not in file_ops._NEXT_DRAFT_DIR
    assert "suite.yml" in file_ops._NEXT_DRAFT_DIR and "meta.yml" in file_ops._NEXT_DRAFT_DIR
    assert "tool.yaml" not in find_tools._DRAFT_NOTE
    assert "tool.yaml" not in find_tools._DRAFT_MESSAGE
    assert "suite.yml" in find_tools._DRAFT_NOTE and "meta.yml" in find_tools._DRAFT_NOTE
    for rule in toolpack_check._PROBE_WARNING_RULES:
        assert "tool.yaml" not in rule[4], rule
        assert "meta.yml" in rule[4], rule
    guidance = pack_check._input_slot_param_guidance("db", "db.fasta", "looks like a file path")
    assert "tool.yaml" not in guidance and "meta.yml" in guidance

    skill_md = (
        Path(__file__).resolve().parents[2]
        / "topdown_agent" / "skills" / "tool-integration" / "SKILL.md"
    ).read_text(encoding="utf-8")
    assert "tool.yaml" not in skill_md

    scaffold = (
        Path(__file__).resolve().parents[2]
        / "topdown_agent" / "skills" / "tool-integration" / "scripts" / "scaffold_manifest.py"
    )
    proc = subprocess.run([sys.executable, str(scaffold), "--help"], capture_output=True, text=True, check=True)
    assert "tool.yaml" not in proc.stdout
    assert "suite.yml" in proc.stdout and "meta.yml" in proc.stdout
