"""Pack builder contracts, validation gates, and security attacks (packs.load_suite / builder.py)."""
from __future__ import annotations

import copy
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.helpers.tool_dirs import tool_decl, tool_dir
from tests.helpers.user_pack import default_suite_doc, write_user_pack
from topdown_agent.service import checks, packs
from topdown_agent.service import registry as _registry
from topdown_agent.service import toolpacks as _toolpacks
from topdown_agent.service import user_packs as _user_packs
from topdown_agent.service.models import MultiParentPolicy
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.toolpacks import ToolpackError


def _demo_meta(tool_id: str = "demotool") -> dict[str, Any]:
    """Synthetic pack meta exercising every field-mapping corner without entering TOOL_SPECS."""
    return {
        "id": tool_id,
        "label": tool_id,
        "summary": "",
        "family": [],
        "binary": {"program": "/opt/demo/demotool"},
        "supported_input_extensions": [".mzML", ".RAW"],
        "dag": {"multi_parent": "optional"},
        "resources": {
            "progress": {"tty": True},
            "staging": {"staged_input_indexes": [0]},
        },
        "inputs": [{"role": "spectra", "type": "mzml", "extensions": [".mzML", ".RAW"]}],
        "outputs": [{"pattern": "*.out"}, {"pattern": "nested/*.tsv"}],
        "params": [
            {"name": "threads", "type": "int", "default": 4, "min": 1, "max": 64, "core": True, "description": "t"},
            {"name": "mode", "type": "enum", "default": "fast", "enum_values": ["fast", "thorough"], "core": True,
             "description": "mode"},
            {"name": "level", "type": "int", "enum_values": [1, 2, 3], "description": "int enum"},
            {"name": "fragment_types", "type": "str_list", "default": ["b", "y"], "description": "list default"},
            {"name": "tolerance", "type": "float", "default": 0.02, "min": 0.0, "exclusive_min": True,
             "description": "exclusive min"},
            {"name": "database", "type": "str", "required": True, "core": True, "description": "required param"},
            {"name": "label", "type": "str", "description": "no default"},
            {"name": "extra_cmdline", "type": "str", "default": "", "description": "explicit empty string"},
        ],
        "run": {
            "kind": "argv",
            "argv": {
                "param_style": "gnu",
                "inputs": [{"role": "spectra", "flag": "-i", "extensions": [".mzML", ".RAW"], "required": True}],
                "output": {"flag": "-o", "name": "{stem}.out"},
            },
        },
        "extra": {"param": "extra_cmdline", "style": "argv"},
    }


def _steps_meta(tool_id: str = "demo-steps") -> dict[str, Any]:
    return {
        "id": tool_id,
        "label": tool_id,
        "summary": "Synthetic steps pack",
        "family": ["convert"],
        "binary": {"program": "python3"},
        "supported_input_extensions": [".mzML"],
        "inputs": [{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
        "outputs": [{"pattern": "*.tsv", "type": "tsv", "required": True}],
        "params": [{"name": "threads", "type": "int", "default": 1, "core": True, "description": "t"}],
        "run": {
            "kind": "steps",
            "steps": {
                "inputs": {"spectra": {"suffixes": [".mzML"], "required": True}},
                "steps": [{"args": ["binary", "flag:-t=int:threads", "input:spectra"]}],
            },
        },
    }


def _write_demo_suite(
    root: Path,
    mutate: Callable[[dict[str, Any]], Any] | None = None,
    *,
    name: str = "demotool",
    version: str = "9.9.9",
    suite_id: str | None = None,
    dir_name: str | None = None,
    base: dict[str, Any] | None = None,
) -> Path:
    meta = copy.deepcopy(base) if base is not None else _demo_meta(name)
    if mutate is not None:
        mutate(meta)
    sid = suite_id or (dir_name or name)
    suite_dir = root / sid / version
    tdir = suite_dir / "tools" / (dir_name or name)
    tdir.mkdir(parents=True, exist_ok=True)
    (suite_dir / "suite.yml").write_text(
        yaml.safe_dump(default_suite_doc(sid, version), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    (tdir / "meta.yml").write_text(yaml.safe_dump(meta, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return suite_dir


def _load_one(
    suite_dir: Path,
    *,
    origin: packs.Origin = "user",
    strict: bool = False,
) -> tuple[str, Any, tuple[str, ...]]:
    loaded = packs.load_suite(suite_dir, origin=origin, strict=strict, platform="linux-64")
    spec = next(iter(loaded.values()))
    return spec.name, spec, tuple(n for n, p in spec.param_defs.items() if p.primary)


def _builtin_copy(
    tmp_path: Path,
    mutate: Callable[[dict[str, Any]], Any] | None = None,
    *,
    source: str = "decoy-database",
    name: str | None = None,
    suite_root: Path | None = None,
) -> Path:
    tool_id = name or source
    root = suite_root if suite_root is not None else (tmp_path / "packs")
    suite_dir = root / tool_id / "1.0.0"
    tdir = suite_dir / "tools" / tool_id
    shutil.copytree(tool_dir(source), tdir, ignore=shutil.ignore_patterns("__pycache__"))
    (suite_dir / "suite.yml").write_text(
        yaml.safe_dump(default_suite_doc(tool_id, "1.0.0"), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    data = tool_decl(source)
    assert data is not None
    data = copy.deepcopy(data)
    data["id"] = tool_id
    if mutate is not None:
        mutate(data)
    (tdir / "meta.yml").write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return suite_dir


def _param(data: dict[str, Any], name: str) -> dict[str, Any]:
    return next(p for p in data["params"] if p["name"] == name)


class TestHappyPath:
    def test_scalar_fields_map_across(self, tmp_path: Path) -> None:
        name, spec, _ = _load_one(_write_demo_suite(tmp_path))
        assert name == "demotool"
        assert spec.name == "demotool"
        assert spec.version == "9.9.9"
        assert spec.default_binary == "/opt/demo/demotool"
        assert spec.tty_output is True
        assert spec.multi_parent is MultiParentPolicy.OPTIONAL

    def test_sequences_become_tuples(self, tmp_path: Path) -> None:
        _, spec, _ = _load_one(_write_demo_suite(tmp_path))
        assert spec.supported_input_extensions == (".mzML", ".RAW")
        assert spec.expected_output_patterns == ("*.out", "nested/*.tsv")
        assert spec.staged_input_indexes == (0,)

    def test_extension_case_is_preserved(self, tmp_path: Path) -> None:
        _, spec, _ = _load_one(_write_demo_suite(tmp_path))
        assert ".mzML" in spec.supported_input_extensions
        assert ".RAW" in spec.supported_input_extensions

    def test_param_order_is_manifest_order(self, tmp_path: Path) -> None:
        _, spec, _ = _load_one(_write_demo_suite(tmp_path))
        assert list(spec.param_defs) == [
            "threads", "mode", "level", "fragment_types",
            "tolerance", "database", "label", "extra_cmdline",
        ]

    def test_str_list_default_becomes_a_tuple(self, tmp_path: Path) -> None:
        _, spec, _ = _load_one(_write_demo_suite(tmp_path))
        assert spec.param_defs["fragment_types"].default == ("b", "y")

    def test_explicit_empty_string_default_survives(self, tmp_path: Path) -> None:
        _, spec, _ = _load_one(_write_demo_suite(tmp_path))
        assert spec.param_defs["extra_cmdline"].default == ""

    def test_absent_default_key_stays_none(self, tmp_path: Path) -> None:
        _, spec, _ = _load_one(_write_demo_suite(tmp_path))
        assert spec.param_defs["label"].default is None

    def test_integer_bounds_are_not_coerced_to_float(self, tmp_path: Path) -> None:
        _, spec, _ = _load_one(_write_demo_suite(tmp_path))
        threads = spec.param_defs["threads"]
        assert threads.min_value == 1 and isinstance(threads.min_value, int)
        assert threads.max_value == 64 and isinstance(threads.max_value, int)

    def test_exclusive_min_and_float_bound(self, tmp_path: Path) -> None:
        _, spec, _ = _load_one(_write_demo_suite(tmp_path))
        tol = spec.param_defs["tolerance"]
        assert tol.exclusive_min is True
        assert tol.min_value == 0.0

    def test_enum_values_tuple_keeps_ints(self, tmp_path: Path) -> None:
        _, spec, _ = _load_one(_write_demo_suite(tmp_path))
        assert spec.param_defs["mode"].enum_values == ("fast", "thorough")
        assert spec.param_defs["level"].enum_values == (1, 2, 3)

    def test_core_params_are_the_primary_names_in_order(self, tmp_path: Path) -> None:
        _, _, core = _load_one(_write_demo_suite(tmp_path))
        assert core == ("threads", "mode", "database")

    def test_core_lands_on_paramdef_primary(self, tmp_path: Path) -> None:
        _, spec, _ = _load_one(_write_demo_suite(tmp_path))
        assert spec.param_defs["threads"].primary is True
        assert spec.param_defs["level"].primary is False

    def test_callbacks_come_from_the_run_declaration(self, tmp_path: Path) -> None:
        _, spec, _ = _load_one(_write_demo_suite(tmp_path))
        assert callable(spec.build_command)
        assert not hasattr(spec, "hooks")
        assert spec.build_command.__module__.startswith("topdown_agent.service.executors.")
        assert checks.parse_progress(spec, "progress line", {}, "", 1.0) is not None

    def test_build_command_actually_runs(self, tmp_path: Path) -> None:
        _, spec, _ = _load_one(_write_demo_suite(tmp_path))
        (tmp_path / "in.mzML").write_text("<mzML/>", encoding="utf-8")
        cmd = spec.build_command(
            {"binary_path": "/opt/demo/demotool", "threads": 8, "database": "db.fasta"},
            (tmp_path / "in.mzML",),
            tmp_path,
        )
        assert cmd[0] == "/opt/demo/demotool"
        assert cmd[cmd.index("-threads") + 1] == "8"
        assert cmd[cmd.index("-i") + 1] == str(tmp_path / "in.mzML")


class TestUnknownArtifactTypeNamesCandidates:
    @staticmethod
    def _pack(tmp_path: Path, otype: str, pattern: str = "*_out.fasta") -> Path:
        return _write_demo_suite(
            tmp_path,
            lambda m: m.update(outputs=[{"pattern": pattern, "type": otype, "required": True}]),
        )

    def test_the_refusal_lists_types_that_match_the_extension(self, tmp_path: Path) -> None:
        with pytest.raises(ToolpackError, match="fasta.target_decoy"):
            _load_one(self._pack(tmp_path, "nosuchtype"))

    def test_it_says_which_extensions_each_candidate_covers(self, tmp_path: Path) -> None:
        with pytest.raises(ToolpackError, match=r"fasta \(\.fasta/\.fa/\.fas\)"):
            _load_one(self._pack(tmp_path, "nosuchtype"))

    def test_an_extension_no_type_covers_falls_back_to_the_whole_list(self, tmp_path: Path) -> None:
        with pytest.raises(ToolpackError, match="No type covers that extension"):
            _load_one(self._pack(tmp_path, "nosuchtype", pattern="*.weird"))

    def test_a_legal_type_still_loads(self, tmp_path: Path) -> None:
        _, spec, _ = _load_one(self._pack(tmp_path, "fasta"))
        assert spec.outputs[0].type == "fasta"


class TestSlotsAreReachable:
    def test_a_slot_no_top_level_extension_covers_is_refused(self, tmp_path: Path) -> None:
        suite_dir = _write_demo_suite(
            tmp_path,
            lambda m: m.update(
                supported_input_extensions=[".mzML"],
                inputs=[
                    {"role": "spectra", "type": "mzml", "extensions": [".mzML"]},
                    {"role": "database", "type": "fasta", "extensions": [".fasta", ".fa"]},
                ],
                run={
                    "kind": "argv",
                    "argv": {
                        "param_style": "gnu",
                        "inputs": [
                            {"role": "spectra", "extensions": [".mzML"]},
                            {"role": "database", "extensions": [".fasta", ".fa"]},
                        ],
                        "output": {"name": "{stem}.out"},
                    },
                },
            ),
        )
        with pytest.raises(ToolpackError, match="could never be filled"):
            _load_one(suite_dir)

    def test_one_shared_extension_is_enough(self, tmp_path: Path) -> None:
        suite_dir = _write_demo_suite(
            tmp_path,
            lambda m: m.update(
                supported_input_extensions=[".fasta"],
                inputs=[{"role": "database", "type": "fasta", "extensions": [".fasta", ".fa", ".fas"]}],
                run={
                    "kind": "argv",
                    "argv": {
                        "param_style": "gnu",
                        "inputs": [{"role": "database", "extensions": [".fasta", ".fa", ".fas"]}],
                        "output": {"name": "{stem}.out"},
                    },
                },
            ),
        )
        _, spec, _ = _load_one(suite_dir)
        assert spec.name == "demotool"

    def test_a_pack_without_a_command_block_is_not_dragged_in(self, tmp_path: Path) -> None:
        suite_dir = _write_demo_suite(tmp_path, name="demo-steps", base=_steps_meta("demo-steps"))
        _, spec, _ = _load_one(suite_dir)
        assert spec.supported_input_extensions == (".mzML",)


class TestDefaultBinaryResolution:
    @staticmethod
    def _pack(tmp_path: Path, value: str, *, ships: str | None = None, mode: int = 0o755) -> tuple[Path, Path]:
        suite_dir = _write_demo_suite(tmp_path, lambda m: m["binary"].update(program=value))
        tdir = suite_dir / "tools" / "demotool"
        if ships is not None:
            f = tdir / ships
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            f.chmod(mode)
        return suite_dir, tdir

    def test_a_bare_name_uses_the_file_the_pack_ships(self, tmp_path: Path) -> None:
        suite_dir, tdir = self._pack(tmp_path, "demo-exe", ships="demo-exe")
        _, spec, _ = _load_one(suite_dir)
        assert spec.default_binary == str((tdir / "demo-exe").resolve())

    def test_a_bare_name_the_pack_does_not_ship_stays_a_path_lookup(self, tmp_path: Path) -> None:
        suite_dir, _ = self._pack(tmp_path, "java")
        _, spec, _ = _load_one(suite_dir)
        assert spec.default_binary == "java"

    def test_an_absolute_path_is_used_as_written(self, tmp_path: Path) -> None:
        suite_dir, _ = self._pack(tmp_path, "/opt/demo/demotool")
        _, spec, _ = _load_one(suite_dir)
        assert spec.default_binary == "/opt/demo/demotool"

    def test_an_explicit_relative_path_resolves_inside_the_pack(self, tmp_path: Path) -> None:
        suite_dir, tdir = self._pack(tmp_path, "bin/demo-exe", ships="bin/demo-exe")
        _, spec, _ = _load_one(suite_dir)
        assert spec.default_binary == str((tdir / "bin" / "demo-exe").resolve())

    def test_an_explicit_relative_path_that_is_missing_is_refused(self, tmp_path: Path) -> None:
        suite_dir, _ = self._pack(tmp_path, "bin/demo-exe")
        with pytest.raises(ToolpackError, match="inside the toolpack"):
            _load_one(suite_dir)

    def test_a_relative_path_may_not_leave_the_pack(self, tmp_path: Path) -> None:
        suite_dir, tdir = self._pack(tmp_path, "../escape")
        escape = tdir.parent / "escape"
        escape.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        escape.chmod(0o755)
        with pytest.raises(ToolpackError, match="inside the toolpack"):
            _load_one(suite_dir)

    def test_a_shipped_file_that_is_not_executable_fails_loudly(self, tmp_path: Path) -> None:
        suite_dir, _ = self._pack(tmp_path, "demo-exe", ships="demo-exe", mode=0o644)
        with pytest.raises(ToolpackError, match="not executable"):
            _load_one(suite_dir)

    def test_a_bare_name_symlink_escaping_the_pack_is_refused(self, tmp_path: Path) -> None:
        outside = tmp_path / "outside-exe"
        outside.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        outside.chmod(0o755)
        suite_dir, tdir = self._pack(tmp_path, "demo-exe")
        (tdir / "demo-exe").symlink_to(outside)
        with pytest.raises(ToolpackError, match="inside the toolpack"):
            _load_one(suite_dir)

    def test_a_bare_name_broken_symlink_escaping_the_pack_is_refused(self, tmp_path: Path) -> None:
        suite_dir, tdir = self._pack(tmp_path, "demo-exe")
        (tdir / "demo-exe").symlink_to(tmp_path / "missing-outside")
        with pytest.raises(ToolpackError, match="inside the toolpack"):
            _load_one(suite_dir)

    def test_a_bare_name_symlink_staying_inside_the_pack_is_resolved(self, tmp_path: Path) -> None:
        suite_dir, tdir = self._pack(tmp_path, "demo-exe", ships="bin/real-exe")
        (tdir / "demo-exe").symlink_to(tdir / "bin" / "real-exe")
        _, spec, _ = _load_one(suite_dir)
        assert spec.default_binary == str((tdir / "bin" / "real-exe").resolve())

    @pytest.mark.parametrize(
        "bad_value",
        [
            "bin/../bin/demo-exe",
            "/opt/demo/../other/demo-exe",
            "/tmp/pack/sub/link/../../other/evil",
        ],
    )
    def test_default_binary_with_dotdot_component_is_refused(self, tmp_path: Path, bad_value: str) -> None:
        suite_dir, _ = self._pack(tmp_path, bad_value, ships="bin/demo-exe")
        with pytest.raises(ToolpackError, match=r"\.\."):
            _load_one(suite_dir)


class TestValidationGates:
    def test_id_must_match_directory(self, tmp_path: Path) -> None:
        suite_dir = _write_demo_suite(tmp_path, lambda m: m.update(id="other"))
        with pytest.raises(ToolpackError, match="does not match directory name"):
            _load_one(suite_dir)

    def test_id_charset_is_enforced(self, tmp_path: Path) -> None:
        suite_dir = _write_demo_suite(
            tmp_path, lambda m: m.update(id="Demo_Tool"), suite_id="demo-suite", dir_name="Demo_Tool",
        )
        with pytest.raises(ToolpackError, match="does not match"):
            _load_one(suite_dir)

    def test_unknown_top_level_key(self, tmp_path: Path) -> None:
        suite_dir = _write_demo_suite(tmp_path, lambda m: m.update(launcher_typo="wine"))
        with pytest.raises(ToolpackError, match="launcher_typo"):
            _load_one(suite_dir)

    def test_a_callable_field_may_not_be_declared_in_yaml(self, tmp_path: Path) -> None:
        suite_dir = _write_demo_suite(tmp_path, lambda m: m.update(verify_run="scripts/check.py"))
        with pytest.raises(ToolpackError, match="verify_run"):
            _load_one(suite_dir)

    def test_unknown_param_key(self, tmp_path: Path) -> None:
        suite_dir = _write_demo_suite(tmp_path, lambda m: m["params"][0].update(primaryy=True))
        with pytest.raises(ToolpackError, match="primaryy"):
            _load_one(suite_dir)

    def test_missing_required_key(self, tmp_path: Path) -> None:
        suite_dir = _write_demo_suite(tmp_path, lambda m: m.pop("binary"))
        with pytest.raises(ToolpackError, match="binary"):
            _load_one(suite_dir)

    def test_bad_param_type(self, tmp_path: Path) -> None:
        suite_dir = _write_demo_suite(tmp_path, lambda m: m["params"][0].update(type="integer"))
        with pytest.raises(ToolpackError, match="integer"):
            _load_one(suite_dir)

    def test_enum_without_values(self, tmp_path: Path) -> None:
        suite_dir = _write_demo_suite(tmp_path, lambda m: m["params"][1].pop("enum_values"))
        with pytest.raises(ToolpackError, match="requires enum_values"):
            _load_one(suite_dir)

    def test_duplicate_param_names(self, tmp_path: Path) -> None:
        suite_dir = _write_demo_suite(tmp_path, lambda m: m["params"].append(dict(m["params"][0])))
        with pytest.raises(ToolpackError, match="duplicate param names"):
            _load_one(suite_dir)

    def test_extension_without_leading_dot(self, tmp_path: Path) -> None:
        suite_dir = _write_demo_suite(tmp_path, lambda m: m.update(supported_input_extensions=["mzML"]))
        with pytest.raises(ToolpackError, match="mzML"):
            _load_one(suite_dir)

    def test_empty_outputs(self, tmp_path: Path) -> None:
        suite_dir = _write_demo_suite(tmp_path, lambda m: m.update(outputs=[]))
        with pytest.raises(ToolpackError, match="outputs"):
            _load_one(suite_dir)

    def test_no_core_params(self, tmp_path: Path) -> None:
        def strip(m: dict[str, Any]) -> None:
            for p in m["params"]:
                p.pop("core", None)
                p.pop("required", None)

        with pytest.raises(ToolpackError, match="at least one param must be core"):
            _load_one(_write_demo_suite(tmp_path, strip))

    def test_escape_hatch_may_not_be_core(self, tmp_path: Path) -> None:
        suite_dir = _write_demo_suite(tmp_path, lambda m: m["params"][-1].update(core=True))
        with pytest.raises(ToolpackError, match="escape-hatch params may not be core"):
            _load_one(suite_dir)

    def test_required_param_must_be_core(self, tmp_path: Path) -> None:
        suite_dir = _write_demo_suite(tmp_path, lambda m: m["params"][5].pop("core"))
        with pytest.raises(ToolpackError, match="required params must also be core"):
            _load_one(suite_dir)

    def test_too_many_core_params(self, tmp_path: Path) -> None:
        def bloat(m: dict[str, Any]) -> None:
            for i in range(30):
                m["params"].append({"name": f"p{i}", "type": "str", "core": True, "description": "x"})

        with pytest.raises(ToolpackError, match="exceed the 25"):
            _load_one(_write_demo_suite(tmp_path, bloat))

    def test_missing_suite_declaration(self, tmp_path: Path) -> None:
        suite_dir = _write_demo_suite(tmp_path)
        (suite_dir / "suite.yml").unlink()
        with pytest.raises(ToolpackError, match="no suite.yml"):
            _load_one(suite_dir)

    def test_invalid_yaml(self, tmp_path: Path) -> None:
        suite_dir = _write_demo_suite(tmp_path)
        (suite_dir / "tools" / "demotool" / "meta.yml").write_text("id: [unclosed\n", encoding="utf-8")
        with pytest.raises(ToolpackError, match="invalid YAML"):
            _load_one(suite_dir)

    def test_error_message_names_the_declaration(self, tmp_path: Path) -> None:
        suite_dir = _write_demo_suite(tmp_path, lambda m: m.update(unknown_field_xyz=99))
        with pytest.raises(ToolpackError) as exc:
            _load_one(suite_dir)
        assert str(suite_dir / "tools" / "demotool" / "meta.yml") in str(exc.value)


class TestPackSecurityAttacks:
    def test_k1_a_yaml_boolean_where_a_string_is_declared_is_refused(self, tmp_path: Path) -> None:
        suite_dir = _builtin_copy(tmp_path, name="k1")
        meta_path = suite_dir / "tools" / "k1" / "meta.yml"
        meta_path.write_text(
            meta_path.read_text(encoding="utf-8").replace("default: prefix\n", "default: off\n", 1),
            encoding="utf-8",
        )
        with pytest.raises(ToolpackError, match=r"decoy_string_position.*default"):
            packs.load_suite(suite_dir, origin="workspace", strict=False)

    def test_k1_enum_values_of_the_wrong_type_are_refused(self, tmp_path: Path) -> None:
        suite_dir = _builtin_copy(
            tmp_path,
            lambda data: _param(data, "method").update(values=["reverse", True]),
            name="k1-enum",
        )
        with pytest.raises(ToolpackError, match=r"values.*True"):
            packs.load_suite(suite_dir, origin="workspace", strict=False)
        suite_str = _builtin_copy(
            tmp_path,
            lambda data: _param(data, "decoy_string").update(enum_values=["DECOY_", 7]),
            name="k1-enum-str",
        )
        with pytest.raises(ToolpackError, match=r"decoy_string.*enum_values"):
            packs.load_suite(suite_str, origin="workspace", strict=False)

    def test_k1_quoted_off_stays_a_string(self, tmp_path: Path) -> None:
        suite_dir = _builtin_copy(
            tmp_path,
            lambda data: _param(data, "decoy_string").update(default="off"),
            name="k1-quoted",
        )
        assert "'off'" in (suite_dir / "tools" / "k1-quoted" / "meta.yml").read_text(encoding="utf-8")
        spec = packs.load_suite(suite_dir, origin="workspace", strict=False)["k1-quoted"]
        assert spec.param_defs["decoy_string"].default == "off"

    def test_k2_a_broken_builtin_declaration_fails_startup_naming_file_and_field(self, tmp_path: Path) -> None:
        root = tmp_path / "packs"
        _builtin_copy(tmp_path, lambda data: _param(data, "threads").update(type="integer"), suite_root=root)
        with pytest.raises(ToolpackError) as exc:
            packs.load_builtin(root, platform="linux-64")
        assert str(root / "decoy-database" / "1.0.0" / "tools" / "decoy-database" / "meta.yml") in str(exc.value)
        assert "params.10.type" in str(exc.value)

    def test_k4_a_user_pack_may_not_take_a_builtin_name(self, tmp_path: Path) -> None:
        user_packs_dir = tmp_path / "packs"
        write_user_pack(user_packs_dir, "topfd", "1.0")
        with pytest.raises(ToolpackError, match="would shadow the registered tool"):
            _toolpacks.load_user_pack(user_packs_dir, "topfd")

    def test_k5_a_declaration_may_not_name_its_own_origin(self, tmp_path: Path) -> None:
        for key in ("origin", "registry_root", "invocation"):
            suite_dir = _builtin_copy(tmp_path, lambda data, k=key: data.update({k: "builtin"}), name=f"k5-{key}")
            with pytest.raises(ToolpackError, match=key):
                packs.load_suite(suite_dir, origin="user", strict=False)

    def test_k6_more_than_25_core_params_fails_for_a_builtin_tool(self, tmp_path: Path) -> None:
        def many(data: dict[str, Any]) -> None:
            data["params"] += [
                {"name": f"p{i}", "type": "int", "default": 1, "core": True, "description": "x"}
                for i in range(26)
            ]

        suite_dir = _builtin_copy(tmp_path, many)
        with pytest.raises(ToolpackError, match="25"):
            packs.load_suite(suite_dir, origin="builtin", strict=True)

    def test_k6_a_required_param_outside_core_fails(self, tmp_path: Path) -> None:
        suite_dir = _builtin_copy(tmp_path, lambda data: _param(data, "seed").update(required=True))
        with pytest.raises(ToolpackError, match="required params must also be core"):
            packs.load_suite(suite_dir, origin="builtin", strict=True)

    def test_k6_an_escape_hatch_may_not_be_core(self, tmp_path: Path) -> None:
        def make_hatch_core(data: dict[str, Any]) -> None:
            data["params"].append({
                "name": "extra_cmdline", "type": "str", "default": "", "core": True, "description": "extra",
            })
            data["extra"] = {"param": "extra_cmdline", "style": "argv"}

        suite_dir = _builtin_copy(tmp_path, make_hatch_core, name="k6-hatch")
        with pytest.raises(ToolpackError, match="escape-hatch params may not be core"):
            packs.load_suite(suite_dir, origin="user", strict=False)

    def test_k6_no_core_param_fails(self, tmp_path: Path) -> None:
        def none(data: dict[str, Any]) -> None:
            for p in data["params"]:
                p.pop("core", None)

        suite_dir = _builtin_copy(tmp_path, none, name="k6-none")
        with pytest.raises(ToolpackError, match="at least one"):
            packs.load_suite(suite_dir, origin="workspace", strict=False)

    def test_every_builtin_tool_loads_strictly(self) -> None:
        packed = set(packs.load_builtin())
        assert packed == set(TOOL_SPECS)
        assert {s.origin for s in TOOL_SPECS.values()} == {"builtin"}

    def test_expected_outputs_have_one_source(self, tmp_path: Path) -> None:
        suite_dir = _builtin_copy(tmp_path, lambda data: data.update(expected_output_patterns=["*"]), name="l11")
        with pytest.raises(ToolpackError, match="expected_output_patterns"):
            packs.load_suite(suite_dir, origin="workspace", strict=False)
        spec = TOOL_SPECS["decoy-database"]
        assert spec.expected_output_patterns == tuple(o.pattern for o in spec.outputs)

    def test_checks_and_facts_have_one_place_each(self, tmp_path: Path) -> None:
        for key in ("contract", "config", "kind"):
            suite_dir = _builtin_copy(
                tmp_path,
                lambda data, k=key: data["run"]["argv"].update({k: {}}),
                name=f"one-place-{key}",
            )
            with pytest.raises(ToolpackError, match=f"run.argv.{key}"):
                packs.load_suite(suite_dir, origin="workspace", strict=False)


_MALFORMED: list[tuple[str, Callable[[dict[str, Any]], Any], str]] = [
    ("facts", lambda m: m.update(facts={"a": 1}), "facts"),
    ("inputs", lambda m: m["run"]["argv"].update(inputs={}), "run.argv.inputs"),
    ("param_flags", lambda m: m["run"]["argv"].update(param_flags=[]), "run.argv.param_flags"),
]


def _ws_suite(
    tmp_path: Path,
    mutate: Callable[[dict[str, Any]], Any] | None = None,
    *,
    name: str = "demotool",
    base: dict[str, Any] | None = None,
) -> Path:
    return _write_demo_suite(tmp_path / "ws" / ".msryzen" / "toolpacks", mutate, name=name, base=base)


def _inspect_errors(d: Path) -> tuple[bool, list[str]]:
    found = _user_packs.inspect(str(d), _registry.default_locator)
    return found.report["ok"], list(found.errors_en)


class TestMalformedFieldsAreReported:
    @pytest.mark.parametrize(("case", "mutate", "field"), _MALFORMED, ids=[c[0] for c in _MALFORMED])
    def test_strict_load(self, tmp_path: Path, case: str, mutate: Callable[[dict[str, Any]], Any], field: str) -> None:
        del case
        suite_dir = _write_demo_suite(tmp_path, mutate)
        with pytest.raises(ToolpackError) as exc:
            packs.load_suite(suite_dir, origin="workspace", strict=True)
        assert str(suite_dir / "tools" / "demotool" / "meta.yml") in str(exc.value)
        assert f"`{field}" in str(exc.value), exc.value

    @pytest.mark.parametrize(("case", "mutate", "field"), _MALFORMED, ids=[c[0] for c in _MALFORMED])
    def test_draft_check(self, tmp_path: Path, case: str, mutate: Callable[[dict[str, Any]], Any], field: str) -> None:
        del case
        errors, _ = _toolpacks.validate_draft_pack(_ws_suite(tmp_path, mutate))
        assert any(f"{field}" in e and "meta.yml" in e for e in errors), errors

    @pytest.mark.parametrize(("case", "mutate", "field"), _MALFORMED, ids=[c[0] for c in _MALFORMED])
    def test_inspect(self, tmp_path: Path, case: str, mutate: Callable[[dict[str, Any]], Any], field: str) -> None:
        del case
        ok, errors = _inspect_errors(_ws_suite(tmp_path, mutate))
        assert not ok and any(f"{field}" in e for e in errors), errors


class TestOneRuleSet:
    @pytest.mark.parametrize("origin", ["workspace", "user"])
    def test_at_most_one_escape_hatch(self, tmp_path: Path, origin: packs.Origin) -> None:
        suite_dir = _write_demo_suite(
            tmp_path,
            lambda m: m["params"].append({"name": "extra_params", "type": "str", "default": "", "description": "x"}),
        )
        with pytest.raises(ToolpackError, match="not declared in escape_hatch"):
            packs.load_suite(suite_dir, origin=origin, strict=True)

    def test_a_dangling_param_fails_strict_load_and_registration(self, tmp_path: Path) -> None:
        def add_unused(m: dict[str, Any]) -> None:
            m["params"].append({"name": "unused", "type": "int", "default": 1, "description": "never referenced"})

        suite_dir = _ws_suite(tmp_path, add_unused, name="demo-steps", base=_steps_meta("demo-steps"))
        with pytest.raises(ToolpackError, match="unused"):
            packs.load_suite(suite_dir, origin="workspace", strict=True)
        ok, errors = _inspect_errors(suite_dir)
        assert not ok and any("unused" in e for e in errors), errors

    def test_the_carrier_checks_are_part_of_strict_load(self, tmp_path: Path) -> None:
        suite_dir = _ws_suite(tmp_path, name="carrier-demo", base=_steps_meta("carrier-demo"))
        meta_path = suite_dir / "tools" / "carrier-demo" / "meta.yml"
        meta = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
        meta["binary"]["program"] = "java"
        meta["run"]["steps"]["steps"][0]["args"] = [
            "binary",
            "const:-jar",
            f"const:{suite_dir / 'tools' / 'carrier-demo' / 'bin' / 'tool.jar'}",
            "flag:-t=int:threads",
            "input:spectra",
        ]
        meta_path.write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
        with pytest.raises(ToolpackError, match="pack:"):
            packs.load_suite(suite_dir, origin="workspace", strict=True)

    def test_a_steps_pack_s_facts_are_checked(self, tmp_path: Path) -> None:
        bad = {"psm": {"output_type": "tsv", "q_column": "q", "bogus": 1}}
        suite_dir = _ws_suite(
            tmp_path,
            lambda m: m.update(facts=bad),
            name="steps-facts",
            base=_steps_meta("steps-facts"),
        )
        with pytest.raises(ToolpackError, match="bogus"):
            packs.load_suite(suite_dir, origin="workspace", strict=True)

    @pytest.mark.parametrize("bad_launcher", ["../wine", "bin/../bin/wine", "/opt/wine/../bin/wine"])
    def test_launcher_with_dotdot_component_is_refused(self, tmp_path: Path, bad_launcher: str) -> None:
        suite_dir = _ws_suite(tmp_path, lambda m: m["binary"].update(launcher=bad_launcher))
        with pytest.raises(ToolpackError, match=r"\.\."):
            packs.load_suite(suite_dir, origin="workspace", strict=False)
        errors, _ = _toolpacks.validate_draft_pack(suite_dir)
        assert any(".." in e for e in errors), errors
