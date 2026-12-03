"""A thread sees the global registry plus its own workspace packs."""
from __future__ import annotations


import sys
from pathlib import Path

import pytest
import yaml

from tests import _trust_doubles
from topdown_agent.service import registry, tool_settings
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS
from tests.service._toolyaml import write_tool_yaml

# A program that exists here. Windows has no /bin/true; the tests only need *a*
# real binary, and the interpreter running them is one.
_TRUE = sys.executable if sys.platform == "win32" else "/bin/true"

PACK = {
    "schema_version": 1,
    "name": "ws-demo",
    "version": "1.0",
    "default_binary": _TRUE,
    "supported_input_extensions": [".fasta"],
    "expected_output_patterns": ["*_out.fasta"],
    "params": [{"name": "threads", "type": "int", "default": 1, "primary": True,
                "description": "threads"}],
    "command": {
        "param_style": "openms",
        "inputs": [{"role": "database", "flag": "-in", "extensions": [".fasta"]}],
        "output": {"flag": "-out", "name": "{stem}_out.fasta"},
    },
}


@pytest.fixture(autouse=True)
def _confirmed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The pack's program exists and is confirmed, as on a user's Windows machine
    (§5.1 rule 1; tests/_trust_doubles.py). The matrix itself stays on there."""
    _trust_doubles.confirm(monkeypatch, tmp_path / "trust-records", _TRUE)


def _pack(ws: Path, data: dict | None = None) -> None:
    d = ws / ".msryzen" / "toolpacks" / "ws-demo"
    d.mkdir(parents=True, exist_ok=True)
    write_tool_yaml(d, yaml.safe_dump(data or PACK, sort_keys=False))


def test_without_a_workspace_it_is_the_global_registry() -> None:
    v = registry.view(None)
    assert set(v.tools) == set(TOOL_SPECS) and v.invalid == {}


def test_a_workspace_pack_joins_the_view_and_nothing_else(tmp_path: Path) -> None:
    _pack(tmp_path)
    v = registry.view(tmp_path)
    assert v.tools["ws-demo"].origin == "workspace"
    assert "ws-demo" not in TOOL_SPECS


def test_a_malformed_pack_is_reported_not_dropped(tmp_path: Path) -> None:
    _pack(tmp_path, {**PACK, "bogus": 1})
    v = registry.view(tmp_path)
    assert "ws-demo" not in v.tools
    assert "unknown keys" in v.invalid["ws-demo"]


def test_availability_asks_the_locator(tmp_path: Path) -> None:
    _pack(tmp_path)
    spec = registry.view(tmp_path).tools["ws-demo"]
    assert registry.availability(spec, lambda s: (_TRUE, None)).available
    assert not registry.availability(spec, lambda s: (str(tmp_path / "gone"), None)).available


def test_the_revision_changes_when_a_pack_appears(tmp_path: Path) -> None:
    before = registry.revision(registry.view(tmp_path))
    _pack(tmp_path)
    assert registry.revision(registry.view(tmp_path)) != before


def test_the_service_locator_applies_toml_overrides() -> None:
    svc = ToolService(ToolServiceConfig(binaries={
        "sage": ToolBinaryConfig(binary="/x/sage", launcher=None, version=None)}))
    assert svc.locate(TOOL_SPECS["sage"]) == ("/x/sage", None)
    assert svc.config is svc._config


# ── Tool management: user packs and the disabled set (tool management §2.2) ──

USER_PACK = {**PACK, "name": "user-demo"}


def _user_pack(root: Path, data: dict | None = None, name: str = "user-demo",
               files: dict[str, str] | None = None) -> Path:
    d = root / ".msryzen/state/registry" / "toolpacks" / name
    d.mkdir(parents=True, exist_ok=True)
    write_tool_yaml(d, yaml.safe_dump(data or USER_PACK, sort_keys=False))
    for rel, text in (files or {}).items():
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_text(text)
    return d


def test_disabling_moves_a_tool_out_of_tools_and_changes_the_revision(
        tmp_path: Path, monkeypatch) -> None:
    """Acceptance 1."""
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    before = registry.view(None)
    assert "msbooster" in before.tools and before.disabled == {}
    tool_settings.set_enabled("msbooster", False)
    after = registry.view(None)
    assert "msbooster" not in after.tools
    assert after.disabled["msbooster"] is TOOL_SPECS["msbooster"]
    assert registry.revision(after) != registry.revision(before)


def test_a_disabled_name_no_tool_carries_is_ignored(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    tool_settings.set_enabled("long-gone", False)
    v = registry.view(None)
    assert v.disabled == {} and "long-gone" not in v.invalid


def test_a_user_pack_joins_every_view_as_origin_user(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    before = registry.revision(registry.view(None))
    _user_pack(tmp_path)
    assert registry.view(None).tools["user-demo"].origin == "user"
    assert registry.view(tmp_path / "ws").tools["user-demo"].origin == "user"
    assert registry.revision(registry.view(None)) != before
    tool_settings.set_enabled("user-demo", False)
    assert registry.view(None).disabled["user-demo"].origin == "user"


def test_a_user_pack_follows_the_workspace_pack_rules(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    _user_pack(tmp_path, {**PACK, "name": "toppic"}, name="toppic")
    _user_pack(tmp_path, files={"hooks.py": "raise SystemExit"})
    _user_pack(tmp_path, {**PACK, "name": "loose-py"}, name="loose-py",
               files={"helper.py": "x = 1"})
    v = registry.view(None)
    assert v.tools["toppic"] is TOOL_SPECS["toppic"]
    assert "shadow" in v.invalid["toppic"]
    assert "user-demo" not in v.tools and "hooks.py" in v.invalid["user-demo"]
    assert "scripts/" in v.invalid["loose-py"]


def test_a_half_copied_pack_is_not_scanned(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    _user_pack(tmp_path, name="user-demo.tmp-1a2b3c4d")
    v = registry.view(None)
    assert not any(".tmp-" in n for n in [*v.tools, *v.invalid])


def test_a_draft_that_crashes_the_loader_is_reported_not_raised(tmp_path: Path) -> None:
    """一份写坏的草稿只能让它自己进 `invalid`，不能把整个视图炸掉。

    真模型 e2e（`c2-logs/d120-catalog-first/e2e/FINDINGS.md` §F）：agent 集成 FileInfo
    时把 `param_flags` 写成了列表，加载器抛裸 `ValueError`（不是 `ToolpackError`），
    `_scan` 接不住 ⇒ `registry.view` 抛出 ⇒ 每轮都调它的 `discover` 节点让整次 run
    崩掉、线程卡在 `next=['discover']`。草稿是 agent 写的不可信输入，加载它时的任何
    异常都是「这份包坏了」，不是「服务坏了」。
    """
    bad = {**PACK, "command": {**PACK["command"],
                               "param_flags": [{"flag": "-t", "param": "threads", "type": "int"}]}}
    _pack(tmp_path, bad)
    v = registry.view(tmp_path)                      # 不许抛
    assert "ws-demo" not in v.tools
    assert "ws-demo" in v.invalid and v.invalid["ws-demo"], v.invalid


def test_param_flags_written_as_a_list_says_what_shape_it_wants(tmp_path: Path) -> None:
    """报出来的原因要让写草稿的 agent 知道怎么改，而不是一句
    `dictionary update sequence element #0 has length 3`（真模型 e2e 里它读到的就是这句）。"""
    bad = {**PACK, "command": {**PACK["command"],
                               "param_flags": [{"flag": "-t", "param": "threads", "type": "int"}]}}
    _pack(tmp_path, bad)
    why = registry.view(tmp_path).invalid.get("ws-demo", "")
    assert "param_flags" in why and "threads: -t" in why, why
