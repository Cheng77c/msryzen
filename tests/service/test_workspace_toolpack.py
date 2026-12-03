"""A draft the agent can actually write.

The out-of-tree registry exists so that adding a tool needs no service-code
change. But the agent's sandbox can write to its thread workspace and nowhere
else (`agent/tools/bash_ops.py` sets `allow_write=[workspace]`), while
`toolpacks/` sits beside the service code — so the registry built to avoid
editing the deployment was itself unreachable by the agent meant to use it.
Observed directly: asked to integrate a tool, the agent explored its workspace,
found nothing writable that the registry reads, and concluded — correctly for
what it could see — that a human with repository access had to do it.

`<workspace>/toolpacks/` closes that. Everything below is about the ways that
directory must NOT become a way into the deployment, because it is writable by
whatever is driving the thread.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tests import _trust_doubles
from tests._links import symlink_or_skip
from topdown_agent.service import toolsandbox
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.toolpacks import ToolpackError, load_workspace_pack
from tests.service._toolyaml import write_tool_yaml

BASE = {
    "schema_version": 1,
    "name": "ws-demo",
    "version": "1.0",
    "default_binary": _trust_doubles.STAND_IN,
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
    _trust_doubles.confirm(monkeypatch, tmp_path / "trust-records", _trust_doubles.STAND_IN)


def _pack(ws: Path, data=None, *, name="ws-demo", files: dict[str, str] | None = None,
          under: str = ".msryzen/toolpacks") -> Path:
    d = ws / under / name
    d.mkdir(parents=True, exist_ok=True)
    write_tool_yaml(d, yaml.safe_dump({**(data or BASE), "name": name},
                                                    sort_keys=False))
    for rel, text in (files or {}).items():
        (d / rel).write_text(text)
    return d


class TestItLoads:
    def test_absent_is_none_not_an_error(self, tmp_path):
        """"No draft here" and "a broken draft here" must not look the same."""
        assert load_workspace_pack(tmp_path, "nothing") is None

    def test_a_declaration_loads_and_is_marked_workspace(self, tmp_path):
        _pack(tmp_path)
        spec = load_workspace_pack(tmp_path, "ws-demo")
        assert spec.name == "ws-demo" and spec.origin == "workspace"

    def test_origin_cannot_be_declared(self, tmp_path):
        """A package that can name its own origin can name itself trusted —
        the hole status.json had when it could claim "migrated-from-specs"."""
        _pack(tmp_path, {**BASE, "origin": "builtin"})
        with pytest.raises(ToolpackError, match="unknown keys"):
            load_workspace_pack(tmp_path, "ws-demo")


class TestItCannotBecomeAWayIn:
    def test_hooks_py_is_refused(self, tmp_path):
        """hooks.py runs a module body at load and build_command runs in the
        service process on every draft preview. For a directory the agent can
        write to, that is arbitrary code ahead of every gate. Design §10.3 lets
        scripts in and keeps exactly this refusal."""
        _pack(tmp_path, files={"hooks.py": "import os; os.system('id')\n"})
        with pytest.raises(ToolpackError, match="hooks.py"):
            load_workspace_pack(tmp_path, "ws-demo")

    def test_hooks_py_is_refused_inside_scripts_too(self, tmp_path):
        """scripts/ is where Python may live, not a place hooks.py becomes safe
        (design §10.3: refused anywhere in a workspace pack)."""
        d = _pack(tmp_path)
        (d / "scripts").mkdir()
        (d / "scripts" / "hooks.py").write_text("x = 1\n")
        with pytest.raises(ToolpackError, match="hooks.py"):
            load_workspace_pack(tmp_path, "ws-demo")

    def test_a_script_under_scripts_loads_and_is_never_imported(self, tmp_path):
        """Design §10.3: a script under scripts/ is run only as a subprocess in
        the sandbox. Loading the pack must not execute a line of it."""
        marker = tmp_path / "imported"
        d = _pack(tmp_path)
        (d / "scripts").mkdir()
        (d / "scripts" / "qc.py").write_text(f"open({str(marker)!r}, 'w').close()\n")
        spec = load_workspace_pack(tmp_path, "ws-demo")
        assert spec.name == "ws-demo"
        assert not marker.exists()

    def test_a_python_file_at_the_root_is_refused(self, tmp_path):
        """Design §10.3: Python outside scripts/ is refused, with where it goes."""
        _pack(tmp_path, files={"helper.py": "x = 1\n"})
        with pytest.raises(ToolpackError, match="scripts/"):
            load_workspace_pack(tmp_path, "ws-demo")

    def test_a_python_file_hidden_deeper_is_also_refused(self, tmp_path):
        """Design §10.3: only scripts/ may hold Python; any other subdirectory
        is refused just like the root."""
        d = _pack(tmp_path)
        (d / "sub").mkdir()
        (d / "sub" / "x.py").write_text("x = 1\n")
        with pytest.raises(ToolpackError, match="scripts/"):
            load_workspace_pack(tmp_path, "ws-demo")

    @pytest.mark.parametrize("name", ["../evil", "a/b", "..", "."])
    def test_the_name_cannot_leave_the_workspace(self, tmp_path, name):
        with pytest.raises(ToolpackError):
            load_workspace_pack(tmp_path, name)

    def test_it_cannot_shadow_a_registered_tool(self, tmp_path):
        """Redefining `toppic` for one thread's runs is a quieter way of getting
        the same result as editing it."""
        _pack(tmp_path, name="toppic")
        with pytest.raises(ToolpackError, match="shadow"):
            load_workspace_pack(tmp_path, "toppic")

    def test_it_cannot_shadow_a_pack_registered_in_settings(self, tmp_path, monkeypatch):
        """The agent drafts here and a person registers that folder in settings.
        Left in place, the draft would keep winning for its own thread — a tool
        switched off in settings would still run there."""
        monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
        _pack(tmp_path / "studio" / ".msryzen/state/registry", name="ws-demo", under="toolpacks")
        _pack(tmp_path / "ws", name="ws-demo")
        with pytest.raises(ToolpackError, match="shadow"):
            load_workspace_pack(tmp_path / "ws", "ws-demo")

    def test_a_symlink_out_of_the_workspace_is_refused(self, tmp_path):
        outside = tmp_path / "outside"
        outside.mkdir()
        (tmp_path / ".msryzen" / "toolpacks").mkdir(parents=True)
        symlink_or_skip(tmp_path / ".msryzen" / "toolpacks" / "sneaky", outside)
        with pytest.raises(ToolpackError, match="outside"):
            load_workspace_pack(tmp_path, "sneaky")


class TestItIsAlwaysSandboxed:
    def test_it_is_always_sandboxed(self, tmp_path):
        _pack(tmp_path)
        spec = load_workspace_pack(tmp_path, "ws-demo")
        assert toolsandbox.should_sandbox(spec)[0] is True

    def test_the_deployment_off_switch_does_not_reach_it(self, tmp_path, monkeypatch):
        """"Isolation is inconvenient on this host" is never a reason to run a
        binary described by a file the agent just wrote."""
        monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
        _pack(tmp_path)
        spec = load_workspace_pack(tmp_path, "ws-demo")
        assert toolsandbox.should_sandbox(spec)[0] is True

    def test_looking_it_up_by_name_alone_would_have_missed_it(self, tmp_path):
        """Why should_sandbox takes the spec: a workspace pack is not in
        toolpacks/, so by name it reads as in-tree and would run unisolated."""
        _pack(tmp_path)
        assert toolsandbox.should_sandbox("ws-demo")[0] is False
        spec = load_workspace_pack(tmp_path, "ws-demo")
        assert toolsandbox.should_sandbox(spec)[0] is True


class TestTheRegistryIsUntouched:
    def test_loading_one_does_not_register_it_globally(self, tmp_path):
        """A draft in thread A must not appear to thread B."""
        before = set(TOOL_SPECS)
        _pack(tmp_path)
        load_workspace_pack(tmp_path, "ws-demo")
        assert set(TOOL_SPECS) == before

    def test_committed_packs_are_marked_apart_from_in_tree_specs(self):
        origins = {t: s.origin for t, s in TOOL_SPECS.items()}
        assert origins["sage"] == "builtin"
        assert origins["msconvert"] == "builtin"
        assert set(origins.values()) == {"builtin"}


# `adapter:` 形式的包（设计 §6.5 的执行器注册表）声明的输入槽，同样要派生成
# `input_roles` —— 否则 dag_runner 的根步骤看不到它需要 FASTA（B1）。
STEPS_PACK = {
    "schema_version": 1,
    "name": "ws-search",
    "version": "1.0",
    "default_binary": _trust_doubles.STAND_IN,
    "supported_input_extensions": [".mzML", ".fasta"],
    "expected_output_patterns": ["*.mzid"],
    "params": [{"name": "threads", "type": "int", "default": 1, "primary": True,
                "description": "threads"}],
    "adapter": {
        "kind": "steps",
        "inputs": {"spectra": {"suffixes": [".mzml", ".mgf"]},
                   "database": {"suffixes": [".fasta", ".fa"]}},
        "steps": [{"args": ["binary", "const:-s", "input:spectra",
                            "const:-d", "input:database"]}],
    },
}


class TestAnAdapterDeclaresItsSlotsToo:
    """B1：`adapter:` 分支从前不派生 `input_roles`，于是画布上的根步骤只拿到
    mzML，工具自己的 `_require` 再报 “requires at least one database input”。"""

    def test_steps_groups_become_input_roles(self, tmp_path):
        _pack(tmp_path, STEPS_PACK, name="ws-search")
        spec = load_workspace_pack(tmp_path, "ws-search")
        assert [(r.role, r.extensions, r.required, r.multiple) for r in spec.input_roles] == [
            ("spectra", (".mzml", ".mgf"), True, False),
            ("database", (".fasta", ".fa"), True, False),
        ]

    def test_a_group_read_whole_is_a_multiple_slot(self, tmp_path):
        """`inputs:<g>` 把整组文件都下发，`input:<g>` 只取第一个——槽的
        `multiple` 照声明本身算，否则一个多谱图步骤只会收到一个文件。"""
        data = {**STEPS_PACK, "adapter": {
            **STEPS_PACK["adapter"],
            "steps": [{"args": ["binary", "inputs:spectra", "input:database"]}]}}
        _pack(tmp_path, data, name="ws-search")
        spec = load_workspace_pack(tmp_path, "ws-search")
        assert {r.role: r.multiple for r in spec.input_roles} == {
            "spectra": True, "database": False}

    def test_an_optional_group_is_an_optional_slot(self, tmp_path):
        data = {**STEPS_PACK, "adapter": {
            **STEPS_PACK["adapter"],
            "inputs": {"spectra": {"suffixes": [".mzml"]},
                       "database": {"suffixes": [".fasta"], "required": False}}}}
        _pack(tmp_path, data, name="ws-search")
        spec = load_workspace_pack(tmp_path, "ws-search")
        assert {r.role: r.required for r in spec.input_roles} == {
            "spectra": True, "database": False}

    def test_the_dag_root_now_hands_it_both_files(self, tmp_path):
        """现象那一半：页签选了 mzML + FASTA，根步骤只下发了 mzML。"""
        from topdown_agent.runtime.dag_runner import _collect_input_paths

        _pack(tmp_path, STEPS_PACK, name="ws-search")
        spec = load_workspace_pack(tmp_path, "ws-search")
        step = SimpleNamespace(step_id="search", tool="ws-search", inputs=None)
        assert _collect_input_paths(
            step, edges=[], outputs_by_step={},
            raw_files=["/data/a.mzML"], fasta_path="/db/erwinia.fasta", spec=spec,
        ) == ["/data/a.mzML", "/db/erwinia.fasta"]

    def test_a_command_pack_is_unchanged(self, tmp_path):
        """`command:` 分支的派生（declarative.input_roles）不受影响。"""
        _pack(tmp_path)
        spec = load_workspace_pack(tmp_path, "ws-demo")
        assert [r.role for r in spec.input_roles] == ["database"]
