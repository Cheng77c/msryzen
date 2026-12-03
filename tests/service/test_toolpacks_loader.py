"""Tool loader — tool.yaml -> ToolSpec mapping and its validation gates (tooldefs.load).

Everything here loads a copy on tmp_path, so the synthetic fixture never enters
the global TOOL_SPECS. Broken declarations are built on tmp_path by
mutating the fixture, which keeps each failure mode a one-liner instead of a
directory tree.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from topdown_agent.service import registry as _registry
from topdown_agent.service import toolpacks as _toolpacks
from topdown_agent.service import user_packs as _user_packs
from topdown_agent.service.models import MultiParentPolicy
from topdown_agent.service.toolpacks import ToolpackError

from tests.service._toolyaml import load_pack

FIXTURES = Path(__file__).parent / "_toolpack_fixtures"
DEMO = FIXTURES / "demotool"


def _clone(tmp_path: Path, mutate=None, *, name: str = "demotool") -> Path:
    """Copy the fixture pack to tmp_path, optionally editing its tool.yaml first."""
    dst = tmp_path / name
    shutil.copytree(DEMO, dst)
    return _edit_tool_yaml(dst, mutate) if mutate is not None else dst


class TestHappyPath:
    def test_scalar_fields_map_across(self, tmp_path: Path):
        name, spec, _ = load_pack(_clone(tmp_path))
        assert name == "demotool"
        assert spec.name == "demotool"
        assert spec.version == "9.9.9"
        assert spec.default_binary == "/opt/demo/demotool"
        assert spec.tty_output is True
        assert spec.multi_parent is MultiParentPolicy.OPTIONAL

    def test_sequences_become_tuples(self, tmp_path: Path):
        _, spec, _ = load_pack(_clone(tmp_path))
        assert spec.supported_input_extensions == (".mzML", ".RAW")
        assert spec.expected_output_patterns == ("*.out", "nested/*.tsv")
        assert spec.staged_input_indexes == (0,)

    def test_extension_case_is_preserved(self, tmp_path: Path):
        # `.mzML` vs `.mzml` is load-bearing: supported_input_extensions is
        # matched literally, and lowercasing it would strand real inputs.
        _, spec, _ = load_pack(_clone(tmp_path))
        assert ".mzML" in spec.supported_input_extensions
        assert ".RAW" in spec.supported_input_extensions

    def test_param_order_is_manifest_order(self, tmp_path: Path):
        # build_json_schema walks param_defs.items(); a mapping in YAML would
        # also silently swallow duplicate names.
        _, spec, _ = load_pack(_clone(tmp_path))
        assert list(spec.param_defs) == [
            "threads", "mode", "level", "fragment_types",
            "tolerance", "database", "label", "extra_cmdline",
        ]

    def test_str_list_default_becomes_a_tuple(self, tmp_path: Path):
        _, spec, _ = load_pack(_clone(tmp_path))
        assert spec.param_defs["fragment_types"].default == ("b", "y")

    def test_explicit_empty_string_default_survives(self, tmp_path: Path):
        # Collapsing "" to None drops `"default": ""` from the generated JSON
        # Schema and turns both drift tests red.
        _, spec, _ = load_pack(_clone(tmp_path))
        assert spec.param_defs["extra_cmdline"].default == ""

    def test_absent_default_key_stays_none(self, tmp_path: Path):
        _, spec, _ = load_pack(_clone(tmp_path))
        assert spec.param_defs["label"].default is None

    def test_integer_bounds_are_not_coerced_to_float(self, tmp_path: Path):
        _, spec, _ = load_pack(_clone(tmp_path))
        threads = spec.param_defs["threads"]
        assert threads.min_value == 1 and isinstance(threads.min_value, int)
        assert threads.max_value == 64 and isinstance(threads.max_value, int)

    def test_exclusive_min_and_float_bound(self, tmp_path: Path):
        _, spec, _ = load_pack(_clone(tmp_path))
        tol = spec.param_defs["tolerance"]
        assert tol.exclusive_min is True
        assert tol.min_value == 0.0

    def test_enum_values_tuple_keeps_ints(self, tmp_path: Path):
        _, spec, _ = load_pack(_clone(tmp_path))
        assert spec.param_defs["mode"].enum_values == ("fast", "thorough")
        assert spec.param_defs["level"].enum_values == (1, 2, 3)

    def test_core_params_are_the_primary_names_in_order(self, tmp_path: Path):
        _, _, core = load_pack(_clone(tmp_path))
        assert core == ("threads", "mode", "database")

    def test_core_lands_on_paramdef_primary(self, tmp_path: Path):
        # One construction: the declaration's `core` is ParamDef.primary, no table rewrites it.
        _, spec, _ = load_pack(_clone(tmp_path))
        assert spec.param_defs["threads"].primary is True
        assert spec.param_defs["level"].primary is False

    def test_callbacks_come_from_the_run_declaration(self, tmp_path: Path):
        _, spec, _ = load_pack(_clone(tmp_path))
        for cb in ("build_command", "parse_progress", "validate_inputs"):
            assert callable(spec.build_command if cb == "build_command" else spec.hook(cb))
        assert spec.build_command.__module__.startswith("topdown_agent.service.executors.")

    def test_build_command_actually_runs(self, tmp_path: Path):
        _, spec, _ = load_pack(_clone(tmp_path))
        (tmp_path / "in.mzML").write_text("<mzML/>")
        cmd = spec.build_command(
            {"binary_path": "/opt/demo/demotool", "threads": 8, "database": "db.fasta"},
            (tmp_path / "in.mzML",),
            tmp_path,
        )
        assert cmd[0] == "/opt/demo/demotool"
        assert cmd[cmd.index("-threads") + 1] == "8"
        assert cmd[cmd.index("-i") + 1] == str(tmp_path / "in.mzML")


class TestUnknownArtifactTypeNamesCandidates:
    """The 45 valid type ids live in a schema file no agent reads.

    Measured: a pack drafted `type: txt`, was told only that `txt` is unknown,
    tried `text`, was refused again, and finally read a registered tool's
    declaration to copy a legal value out of it. The pattern's own extension
    narrows 45 candidates to a handful, so the refusal can say which.
    """

    @staticmethod
    def _pack(tmp_path: Path, otype: str, pattern: str = "*_out.fasta") -> Path:
        return _clone(tmp_path, lambda m: m.update(
            outputs=[{"pattern": pattern, "type": otype, "required": True}]))

    def test_the_refusal_lists_types_that_match_the_extension(self, tmp_path: Path):
        d = self._pack(tmp_path, "nosuchtype")
        with pytest.raises(ToolpackError, match="fasta.target_decoy"):
            load_pack(d)

    def test_it_says_which_extensions_each_candidate_covers(self, tmp_path: Path):
        """A bare id list would still leave `.fa` vs `.fasta` to guess at."""
        d = self._pack(tmp_path, "nosuchtype")
        with pytest.raises(ToolpackError, match=r"fasta \(\.fasta/\.fa/\.fas\)"):
            load_pack(d)

    def test_an_extension_no_type_covers_falls_back_to_the_whole_list(self, tmp_path: Path):
        """Narrowing to nothing would be worse than not narrowing: a long right
        answer beats a short wrong one."""
        d = self._pack(tmp_path, "nosuchtype", pattern="*.weird")
        with pytest.raises(ToolpackError, match="No type covers that extension"):
            load_pack(d)

    def test_a_legal_type_still_loads(self, tmp_path: Path):
        _, spec, _ = load_pack(self._pack(tmp_path, "fasta"))
        assert spec.outputs[0].type == "fasta"


class TestSlotsAreReachable:
    """`command.inputs` slots must be visible in `supported_input_extensions`.

    The two lists answer different questions and nothing compared them. A
    registered Comet declared spectra at the top and a `database` slot taking
    `.fasta`; the preflight offers inputs by the top-level list, so the FASTA
    could never reach that slot — the run died at submit with "needs input(s)
    for ['database']" while every check before it had passed.
    """

    def test_a_slot_no_top_level_extension_covers_is_refused(self, tmp_path: Path):
        d = _clone(tmp_path, lambda m: m.update(
            supported_input_extensions=[".mzML"],
            inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"]},
                    {"role": "database", "type": "fasta", "extensions": [".fasta", ".fa"]}],
            run={"kind": "argv", "argv": {
                "param_style": "gnu",
                "inputs": [{"role": "spectra", "extensions": [".mzML"]},
                           {"role": "database", "extensions": [".fasta", ".fa"]}],
                "output": {"name": "{stem}.out"}}}))
        with pytest.raises(ToolpackError, match="could never be filled"):
            load_pack(d)

    def test_one_shared_extension_is_enough(self, tmp_path: Path):
        """Not a subset test: `toolpacks/decoy-database` lists only `.fasta` at
        the top while its slot also takes `.fa/.fas`, and says so on purpose.
        A subset rule would reject a pack that ships and works today."""
        d = _clone(tmp_path, lambda m: m.update(
            supported_input_extensions=[".fasta"],
            inputs=[{"role": "database", "type": "fasta", "extensions": [".fasta", ".fa", ".fas"]}],
            run={"kind": "argv", "argv": {
                "param_style": "gnu",
                "inputs": [{"role": "database", "extensions": [".fasta", ".fa", ".fas"]}],
                "output": {"name": "{stem}.out"}}}))
        _, spec, _ = load_pack(d)
        assert spec.name == "demotool"

    def test_a_pack_without_a_command_block_is_not_dragged_in(self, tmp_path: Path):
        """hooks.py and `adapter:` packs declare their inputs elsewhere; the
        check must not fire on a manifest that has no `command.inputs`."""
        d = _clone(tmp_path, lambda m: m.update(supported_input_extensions=[".mzML"]))
        _, spec, _ = load_pack(d)
        assert spec.supported_input_extensions == (".mzML",)


class TestDefaultBinaryResolution:
    """`default_binary` names either a program the pack ships or one on PATH.

    Registration copies the pack into the registry and then deletes the
    workspace draft, so an absolute path into that draft dies with it:
    measured with Comet, the tool registered, reported `available: true`
    while the draft still existed, and every conversation afterwards got
    "找不到程序 …". A relative name resolved nowhere either, so a pack had no
    way at all to name the program it ships (D105).
    """

    @staticmethod
    def _pack(tmp_path: Path, value: str, *, ships: str | None = None,
              mode: int = 0o755) -> Path:
        d = _clone(tmp_path, lambda m: m["binary"].update(program=value))
        if ships is not None:
            f = d / ships
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("#!/bin/sh\nexit 0\n")
            f.chmod(mode)
        return d

    def test_a_bare_name_uses_the_file_the_pack_ships(self, tmp_path: Path):
        d = self._pack(tmp_path, "demo-exe", ships="demo-exe")
        _, spec, _ = load_pack(d)
        assert spec.default_binary == str((d / "demo-exe").resolve())

    def test_a_bare_name_the_pack_does_not_ship_stays_a_path_lookup(self, tmp_path: Path):
        # `java` and `easypqp` are declared exactly like this and must keep
        # resolving through PATH; rewriting them to a pack path breaks both.
        d = self._pack(tmp_path, "java")
        _, spec, _ = load_pack(d)
        assert spec.default_binary == "java"

    def test_an_absolute_path_is_used_as_written(self, tmp_path: Path):
        d = self._pack(tmp_path, "/opt/demo/demotool")
        _, spec, _ = load_pack(d)
        assert spec.default_binary == "/opt/demo/demotool"

    def test_an_explicit_relative_path_resolves_inside_the_pack(self, tmp_path: Path):
        d = self._pack(tmp_path, "bin/demo-exe", ships="bin/demo-exe")
        _, spec, _ = load_pack(d)
        assert spec.default_binary == str((d / "bin" / "demo-exe").resolve())

    def test_an_explicit_relative_path_that_is_missing_is_refused(self, tmp_path: Path):
        # Never a PATH fallback here: `bin/demo-exe` says "in this pack", so a
        # typo has to fail rather than quietly start some other program.
        d = self._pack(tmp_path, "bin/demo-exe")
        with pytest.raises(ToolpackError, match="inside the toolpack"):
            load_pack(d)

    def test_a_relative_path_may_not_leave_the_pack(self, tmp_path: Path):
        d = self._pack(tmp_path, "../escape")
        escape = tmp_path / "escape"
        escape.write_text("#!/bin/sh\nexit 0\n")
        escape.chmod(0o755)
        with pytest.raises(ToolpackError, match="inside the toolpack"):
            load_pack(d)

    def test_a_shipped_file_that_is_not_executable_fails_loudly(self, tmp_path: Path):
        # Falling through to PATH would run a DIFFERENT program from the file
        # sitting in the pack under exactly that name.
        d = self._pack(tmp_path, "demo-exe", ships="demo-exe", mode=0o644)
        with pytest.raises(ToolpackError, match="not executable"):
            load_pack(d)

    def test_a_bare_name_symlink_escaping_the_pack_is_refused(self, tmp_path: Path):
        outside = tmp_path / "outside-exe"
        outside.write_text("#!/bin/sh\nexit 0\n")
        outside.chmod(0o755)
        d = self._pack(tmp_path, "demo-exe")
        (d / "demo-exe").symlink_to(outside)
        with pytest.raises(ToolpackError, match="inside the toolpack"):
            load_pack(d)

    def test_a_bare_name_broken_symlink_escaping_the_pack_is_refused(self, tmp_path: Path):
        d = self._pack(tmp_path, "demo-exe")
        (d / "demo-exe").symlink_to(tmp_path / "missing-outside")
        with pytest.raises(ToolpackError, match="inside the toolpack"):
            load_pack(d)

    def test_a_bare_name_symlink_staying_inside_the_pack_is_resolved(self, tmp_path: Path):
        d = self._pack(tmp_path, "demo-exe", ships="bin/real-exe")
        (d / "demo-exe").symlink_to(d / "bin" / "real-exe")
        _, spec, _ = load_pack(d)
        assert spec.default_binary == str((d / "bin" / "real-exe").resolve())

    @pytest.mark.parametrize("bad_value", [
        "bin/../bin/demo-exe",
        "/opt/demo/../other/demo-exe",
        "/tmp/pack/sub/link/../../other/evil",
    ])
    def test_default_binary_with_dotdot_component_is_refused(self, tmp_path: Path, bad_value: str):
        d = self._pack(tmp_path, bad_value, ships="bin/demo-exe")
        with pytest.raises(ToolpackError, match=r"\.\."):
            load_pack(d)


def _edit_tool_yaml(d: Path, edit) -> Path:
    f = d / "tool.yaml"
    data = yaml.safe_load(f.read_text())
    edit(data)
    f.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    return d


class TestValidationGates:
    def test_wrong_schema_version(self, tmp_path: Path):
        d = _edit_tool_yaml(_clone(tmp_path), lambda m: m.update(schema_version=1))
        with pytest.raises(ToolpackError, match="schema_version"):
            load_pack(d)

    def test_name_must_match_directory(self, tmp_path: Path):
        d = _clone(tmp_path, lambda m: m.update(name="other"))
        with pytest.raises(ToolpackError, match="does not match directory name"):
            load_pack(d)

    def test_name_charset_is_enforced(self, tmp_path: Path):
        d = _clone(tmp_path, lambda m: m.update(name="Demo_Tool"), name="Demo_Tool")
        with pytest.raises(ToolpackError, match="does not match"):
            load_pack(d)

    def test_unknown_top_level_key(self, tmp_path: Path):
        d = _clone(tmp_path, lambda m: m.update(launcher_typo="wine"))
        with pytest.raises(ToolpackError, match="launcher_typo"):
            load_pack(d)

    def test_a_callable_field_may_not_be_declared_in_yaml(self, tmp_path: Path):
        """YAML cannot express a function, so no callable field has a key: a hook is
        the only way to supply one, and only a builtin tool has hooks."""
        d = _clone(tmp_path, lambda m: m.update(verify_run="scripts/check.py"))
        with pytest.raises(ToolpackError, match="verify_run"):
            load_pack(d)

    def test_unknown_param_key(self, tmp_path: Path):
        d = _clone(tmp_path, lambda m: m["params"][0].update(primaryy=True))
        with pytest.raises(ToolpackError, match="primaryy"):
            load_pack(d)

    def test_missing_required_key(self, tmp_path: Path):
        d = _edit_tool_yaml(_clone(tmp_path), lambda m: m.pop("binary"))
        with pytest.raises(ToolpackError, match="binary"):
            load_pack(d)

    def test_bad_param_type(self, tmp_path: Path):
        d = _clone(tmp_path, lambda m: m["params"][0].update(type="integer"))
        with pytest.raises(ToolpackError, match="integer"):
            load_pack(d)

    def test_enum_without_values(self, tmp_path: Path):
        d = _clone(tmp_path, lambda m: m["params"][1].pop("enum_values"))
        with pytest.raises(ToolpackError, match="requires enum_values"):
            load_pack(d)

    def test_duplicate_param_names(self, tmp_path: Path):
        d = _clone(tmp_path, lambda m: m["params"].append(dict(m["params"][0])))
        with pytest.raises(ToolpackError, match="duplicate param names"):
            load_pack(d)

    def test_extension_without_leading_dot(self, tmp_path: Path):
        d = _clone(tmp_path, lambda m: m.update(supported_input_extensions=["mzML"]))
        with pytest.raises(ToolpackError, match="mzML"):
            load_pack(d)

    def test_empty_outputs(self, tmp_path: Path):
        d = _edit_tool_yaml(_clone(tmp_path), lambda m: m.update(outputs=[]))
        with pytest.raises(ToolpackError, match="outputs"):
            load_pack(d)

    def test_no_core_params(self, tmp_path: Path):
        def strip(m):
            for p in m["params"]:
                p.pop("core", None)
                p.pop("required", None)
        d = _clone(tmp_path, strip)
        with pytest.raises(ToolpackError, match="at least one param must be core"):
            load_pack(d)

    def test_escape_hatch_may_not_be_core(self, tmp_path: Path):
        d = _clone(tmp_path, lambda m: m["params"][-1].update(core=True))
        with pytest.raises(ToolpackError, match="escape-hatch params may not be core"):
            load_pack(d)

    def test_required_param_must_be_core(self, tmp_path: Path):
        d = _clone(tmp_path, lambda m: m["params"][5].pop("core"))
        with pytest.raises(ToolpackError, match="required params must also be core"):
            load_pack(d)

    def test_too_many_core_params(self, tmp_path: Path):
        def bloat(m):
            for i in range(30):
                m["params"].append({"name": f"p{i}", "type": "str", "core": True, "description": "x"})
        d = _clone(tmp_path, bloat)
        with pytest.raises(ToolpackError, match="exceed the 25"):
            load_pack(d)

    def test_missing_declaration(self, tmp_path: Path):
        d = _clone(tmp_path)
        (d / "tool.yaml").unlink()
        with pytest.raises(ToolpackError, match="no tool.yaml"):
            load_pack(d)

    def test_a_pack_with_hooks_is_refused(self, tmp_path: Path):
        d = _clone(tmp_path)
        (d / "hooks.py").write_text("def build_command(*a):\n    return []\n")
        with pytest.raises(ToolpackError, match="must not contain hooks.py"):
            load_pack(d)

    def test_invalid_yaml(self, tmp_path: Path):
        d = _clone(tmp_path)
        (d / "tool.yaml").write_text("name: [unclosed\n")
        with pytest.raises(ToolpackError, match="invalid YAML"):
            load_pack(d)

    def test_error_message_names_the_declaration(self, tmp_path: Path):
        d = _edit_tool_yaml(_clone(tmp_path), lambda m: m.update(schema_version=99))
        with pytest.raises(ToolpackError) as exc:
            load_pack(d)
        assert str(d / "tool.yaml") in str(exc.value)


# ── tool.yaml (schema_version 2): one loader for builtin, user and workspace ──
#
# Attack list L2b §2 K1–K6. A copy of a shipped declaration is mutated on tmp_path
# and loaded through tooldefs.load, the loader every origin goes through.

from topdown_agent.service import tooldefs
from topdown_agent.service.specs import TOOL_SPECS


def _tool_copy(tmp_path: Path, mutate=None, *, source: str = "decoy-database",
               name: str | None = None) -> Path:
    dst = tmp_path / (name or source)
    shutil.copytree(tooldefs.BUILTIN_DIR / source, dst, ignore=shutil.ignore_patterns("__pycache__"))
    if mutate is not None or name is not None:
        f = dst / "tool.yaml"
        data = yaml.safe_load(f.read_text())
        if name is not None:
            data["name"] = name
        if mutate is not None:
            mutate(data)
        f.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    return dst


def _param(data: dict, name: str) -> dict:
    return next(p for p in data["params"] if p["name"] == name)


class TestToolYamlAttacks:
    def test_k1_a_yaml_boolean_where_a_string_is_declared_is_refused(self, tmp_path: Path):
        """`labile_search_mode: off` reads as False in YAML 1.1: a type error, not a False."""
        f = _tool_copy(tmp_path, name="k1") / "tool.yaml"
        f.write_text(f.read_text().replace("default: prefix\n", "default: off\n", 1))
        with pytest.raises(ToolpackError, match=r"decoy_string_position.*default"):
            tooldefs.load(f.parent, origin="workspace", strict=False)

    def test_k1_enum_values_of_the_wrong_type_are_refused(self, tmp_path: Path):
        d = _tool_copy(tmp_path, lambda data: _param(data, "method").update(enum_values=["reverse", True]),
                       name="k1-enum")
        with pytest.raises(ToolpackError, match=r"method.*enum_values"):
            tooldefs.load(d, origin="workspace", strict=False)

    def test_k1_quoted_off_stays_a_string(self, tmp_path: Path):
        d = _tool_copy(tmp_path, lambda data: _param(data, "decoy_string").update(default="off"),
                       name="k1-quoted")
        assert "'off'" in (d / "tool.yaml").read_text()
        assert tooldefs.load(d, origin="workspace", strict=False).param_defs["decoy_string"].default == "off"

    def test_k2_a_broken_builtin_declaration_fails_startup_naming_file_and_field(
            self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        root = tmp_path / "tooldefs"
        _tool_copy(root, lambda data: _param(data, "threads").update(type="integer"))
        monkeypatch.setattr(tooldefs, "BUILTIN_DIR", root)
        with pytest.raises(ToolpackError) as e:
            tooldefs.load_builtin()
        assert str(root / "decoy-database" / "tool.yaml") in str(e.value)
        assert "params.10.type" in str(e.value)

    def test_k3_a_workspace_tool_with_hooks_is_refused(self, tmp_path: Path):
        d = _tool_copy(tmp_path, name="k3-hooks")
        (d / "hooks.py").write_text("def build_command(*a):\n    return ['true']\n")
        with pytest.raises(ToolpackError, match="must not contain hooks.py"):
            tooldefs.load(d, origin="workspace", strict=False)

    def test_k3_a_link_to_a_builtin_hooks_file_is_refused(self, tmp_path: Path):
        d = _tool_copy(tmp_path, name="k3-link")
        (d / "hooks.py").symlink_to(tooldefs.BUILTIN_DIR / "topfd" / "hooks.py")
        for origin in ("user", "workspace"):
            with pytest.raises(ToolpackError, match="must not contain hooks.py"):
                tooldefs.load(d, origin=origin, strict=False)

    def test_k3_builtin_hooks_are_imported_only_from_the_package(self, tmp_path: Path):
        d = _tool_copy(tmp_path, source="topfd")
        with pytest.raises(ToolpackError, match="imported only from"):
            tooldefs.load(d, origin="builtin", strict=True)

    def test_k4_a_user_pack_may_not_take_a_builtin_name(self, tmp_path: Path):
        from topdown_agent.service.toolpacks import load_user_pack
        packs = tmp_path / "packs"
        shutil.copytree(DEMO, packs / "topfd")
        with pytest.raises(ToolpackError, match="would shadow the registered tool"):
            load_user_pack(packs, "topfd")

    def test_k5_a_declaration_may_not_name_its_own_origin(self, tmp_path: Path):
        for key in ("origin", "registry_root", "invocation"):
            d = _tool_copy(tmp_path, lambda data, k=key: data.update({k: "builtin"}), name=f"k5-{key}")
            with pytest.raises(ToolpackError, match=key):
                tooldefs.load(d, origin="user", strict=False)

    def test_k6_more_than_25_core_params_fails_for_a_builtin_tool(self, tmp_path: Path):
        def many(data: dict) -> None:
            data["params"] += [{"name": f"p{i}", "type": "int", "default": 1, "core": True,
                                "description": "x"} for i in range(26)]
        d = _tool_copy(tmp_path, many)
        with pytest.raises(ToolpackError, match="25"):
            tooldefs.load(d, origin="builtin", strict=True)

    def test_k6_a_required_param_outside_core_fails(self, tmp_path: Path):
        d = _tool_copy(tmp_path, lambda data: _param(data, "seed").update(required=True))
        with pytest.raises(ToolpackError, match="required params must also be core"):
            tooldefs.load(d, origin="builtin", strict=True)

    def test_k6_an_escape_hatch_may_not_be_core(self, tmp_path: Path):
        d = _tool_copy(tmp_path, source="topfd", name="k6-hatch")
        f = d / "tool.yaml"
        data = yaml.safe_load(f.read_text())
        _param(data, "extra_cmdline")["core"] = True
        data["run"] = {"kind": "argv", "argv": {"param_style": "gnu", "inputs": [
            {"role": "spectra", "extensions": [".mzML"]}], "output": {"name": "x.txt"}}}
        data.pop("hooks")
        (d / "hooks.py").unlink()
        f.write_text(yaml.safe_dump(data, sort_keys=False))
        with pytest.raises(ToolpackError, match="escape-hatch"):
            tooldefs.load(d, origin="user", strict=False)

    def test_k6_no_core_param_fails(self, tmp_path: Path):
        def none(data: dict) -> None:
            for p in data["params"]:
                p.pop("core", None)
        with pytest.raises(ToolpackError, match="at least one"):
            tooldefs.load(_tool_copy(tmp_path, none, name="k6-none"), origin="workspace", strict=False)

    def test_every_builtin_tool_loads_strictly(self):
        assert set(tooldefs.load_builtin()) == set(TOOL_SPECS)
        assert {s.origin for s in TOOL_SPECS.values()} == {"builtin"}

    def test_expected_outputs_have_one_source(self, tmp_path: Path):
        """L11 in the new format: a declaration cannot state expected patterns beside outputs."""
        d = _tool_copy(tmp_path, lambda data: data.update(expected_output_patterns=["*"]), name="l11")
        with pytest.raises(ToolpackError, match="expected_output_patterns"):
            tooldefs.load(d, origin="workspace", strict=False)
        spec = TOOL_SPECS["decoy-database"]
        assert spec.expected_output_patterns == tuple(o.pattern for o in spec.outputs)

    def test_checks_and_facts_have_one_place_each(self, tmp_path: Path):
        """run.argv describes the command line; checks live in success.checks, facts in facts."""
        for key in ("contract", "config", "kind"):
            d = _tool_copy(tmp_path, lambda data, k=key: data["run"]["argv"].update({k: {}}),
                           name=f"one-place-{key}")
            with pytest.raises(ToolpackError, match=f"run.argv.{key}"):
                tooldefs.load(d, origin="workspace", strict=False)


# ── review P1: malformed fields, and one rule set for strict load and the draft checks ──

_STEPS = Path(__file__).resolve().parents[1] / "data" / "toolpack_trial_gate" / "trial-steps-engine"
_ROUND7 = Path(__file__).parent / "_pack_ref_fixtures" / "msgfplus_round7"

_MALFORMED = [
    ("facts", lambda m: m.update(facts={"a": 1}), "facts"),
    ("inputs", lambda m: m["run"]["argv"].update(inputs={}), "run.argv.inputs"),
    ("param_flags", lambda m: m["run"]["argv"].update(param_flags=[]), "run.argv.param_flags"),
]


def _copy(tmp_path: Path, src: Path, mutate=None, *, name: str | None = None) -> Path:
    d = tmp_path / "ws" / ".msryzen" / "toolpacks" / (name or src.name)
    shutil.copytree(src, d)
    return _edit_tool_yaml(d, mutate) if mutate is not None else d


def _inspect_errors(d: Path) -> tuple[bool, list[str]]:
    found = _user_packs.inspect(str(d), _registry.default_locator)
    return found.report["ok"], list(found.errors_en)


class TestMalformedFieldsAreReported:
    """K2: a field of the wrong shape is a ToolpackError naming the file and the field."""

    @pytest.mark.parametrize("case,mutate,field", _MALFORMED, ids=[c[0] for c in _MALFORMED])
    def test_strict_load(self, tmp_path: Path, case, mutate, field):
        d = _clone(tmp_path, mutate)
        with pytest.raises(ToolpackError) as exc:
            tooldefs.load(d, origin="workspace", strict=True)
        assert str(d / "tool.yaml") in str(exc.value) and f"`{field}" in str(exc.value), exc.value

    @pytest.mark.parametrize("case,mutate,field", _MALFORMED, ids=[c[0] for c in _MALFORMED])
    def test_draft_check(self, tmp_path: Path, case, mutate, field):
        d = _clone(tmp_path, mutate)
        errors, _ = _toolpacks.validate_draft_pack(d)
        assert any(f"`{field}" in e and "tool.yaml" in e for e in errors), errors

    @pytest.mark.parametrize("case,mutate,field", _MALFORMED, ids=[c[0] for c in _MALFORMED])
    def test_inspect(self, tmp_path: Path, case, mutate, field):
        ok, errors = _inspect_errors(_clone(tmp_path, mutate))
        assert not ok and any(f"`{field}" in e for e in errors), errors


class TestOneRuleSet:
    """§4.2 / P5: strict load, the draft check and registration apply the same rules."""

    @pytest.mark.parametrize("origin", ["workspace", "user"])
    def test_at_most_one_escape_hatch(self, tmp_path: Path, origin):
        d = _clone(tmp_path, lambda m: m["params"].append(
            {"name": "extra_params", "type": "str", "default": "", "description": "second hatch"}))
        with pytest.raises(ToolpackError, match="not declared in escape_hatch"):
            tooldefs.load(d, origin=origin, strict=True)

    def test_a_dangling_param_fails_strict_load_and_registration(self, tmp_path: Path):
        d = _copy(tmp_path, _STEPS, lambda m: m["params"].append(
            {"name": "unused", "type": "int", "default": 1, "description": "never referenced"}))
        with pytest.raises(ToolpackError, match="unused"):
            tooldefs.load(d, origin="workspace", strict=True)
        ok, errors = _inspect_errors(d)
        assert not ok and any("unused" in e for e in errors), errors

    def test_the_carrier_checks_are_part_of_strict_load(self, tmp_path: Path):
        d = _copy(tmp_path, _ROUND7, name="msgfplus")
        with pytest.raises(ToolpackError, match="pack:"):
            tooldefs.load(d, origin="workspace", strict=True)

    def test_a_steps_pack_s_facts_are_checked(self, tmp_path: Path):
        bad = {"psm": {"output_type": "tsv", "q_column": "q", "bogus": 1}}   # a key the fact does not take
        d = _copy(tmp_path, _STEPS, lambda m: m.update(facts=bad))
        with pytest.raises(ToolpackError, match="bogus"):
            tooldefs.load(d, origin="workspace", strict=True)

    @pytest.mark.parametrize("bad_launcher", ["../wine", "bin/../bin/wine", "/opt/wine/../bin/wine"])
    def test_launcher_with_dotdot_component_is_refused(self, tmp_path: Path, bad_launcher: str):
        d = _clone(tmp_path, lambda m: m["binary"].update({"launcher": bad_launcher}))
        with pytest.raises(ToolpackError, match=r"\.\."):
            tooldefs.load(d, origin="workspace", strict=False)
        errors, _ = _toolpacks.validate_draft_pack(d)
        assert any(".." in e for e in errors), errors
