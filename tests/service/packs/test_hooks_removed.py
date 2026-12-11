"""Fail-closed rejection tests for the removed Python hooks mechanism (P4 close-out, D11)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from topdown_agent.agent.tools import _shared
from topdown_agent.service import checks, executors, packs, specs, toolpacks
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.models import InputError
from topdown_agent.service.packs import schema as pack_schema
from topdown_agent.service.toolpacks import ToolpackError

REPO_ROOT = Path(__file__).resolve().parents[3]
SKILL_SCHEMA_PATH = REPO_ROOT / "topdown_agent" / "skills" / "tool-integration" / "schema.json"
LINT_PACK_PATH = REPO_ROOT / "topdown_agent" / "skills" / "tool-integration" / "scripts" / "lint_pack.py"


def _suite_doc(suite_id: str = "demo-suite", version: str = "1.0.0") -> dict[str, Any]:
    return {
        "pack_schema": 1,
        "id": suite_id,
        "version": version,
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {"linux-64": {"source": "link"}, "win-64": {"source": "link"}},
        "requires_types": ["_formats>=1"],
    }


def _meta_doc(tool_id: str = "demo-tool", *, run: dict[str, Any] | None = None,
              extra: dict[str, Any] | None = None) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "id": tool_id,
        "label": "Demo Tool",
        "summary": "Synthetic tool for hooks-removal checks",
        "family": ["convert"],
        "binary": {"program": "demo-bin"},
        "supported_input_extensions": [".mzML"],
        "inputs": [{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
        "outputs": [{"pattern": "{stem}.out", "type": "file", "required": True}],
        "params": [{"name": "threads", "type": "int", "default": 1, "core": True, "min": 1, "description": "t"}],
        "run": run if run is not None else {
            "form": "command",
            "kind": "argv",
            "argv": {
                "param_style": "gnu",
                "inputs": [{"role": "spectra", "extensions": [".mzML"], "required": True}],
                "output": {"name": "{stem}.out"},
            },
        },
    }
    if extra:
        doc.update(extra)
    return doc


def _write_pack(root: Path, suite_id: str, tool_id: str, meta: dict[str, Any]) -> Path:
    suite_dir = root / suite_id / "1.0.0"
    tool_dir = suite_dir / "tools" / tool_id
    tool_dir.mkdir(parents=True, exist_ok=True)
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(_suite_doc(suite_id), sort_keys=False), encoding="utf-8")
    (tool_dir / "meta.yml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    return suite_dir


def test_pack_schemas_omit_hooks() -> None:
    meta_schema = pack_schema.meta_json_schema()
    pub_schema = pack_schema.published_meta_json_schema()
    skill_schema = json.loads(SKILL_SCHEMA_PATH.read_text(encoding="utf-8"))

    assert "hooks" not in meta_schema["properties"]
    assert "hooks" not in pub_schema["properties"]
    assert "hooks" not in skill_schema["meta"]["properties"]

    assert "hooks" not in meta_schema["properties"]["run"]["properties"]["kind"]["enum"]
    assert "hooks" not in meta_schema["properties"]["run"]["properties"]["form"]["enum"]
    assert "hooks" not in skill_schema["meta"]["properties"]["run"]["properties"]["kind"]["enum"]

    assert "pin_hooks" not in meta_schema["properties"]["golden"]["properties"]
    assert skill_schema["meta"] == pub_schema


@pytest.mark.parametrize("origin", ["builtin", "user", "workspace"])
@pytest.mark.parametrize(
    "bad_run",
    [
        {"form": "hooks"},
        {"form": "command", "kind": "hooks"},
        {"form": "wrapper", "kind": "hooks", "script": "scripts/run.py"},
    ],
)
def test_meta_problems_rejects_hooks_run_form_and_kind_with_migration_hint(
    origin: str, bad_run: dict[str, Any],
) -> None:
    problems = pack_schema.meta_problems(_meta_doc(run=bad_run), origin=origin)
    assert any("hooks" in p and ("wrapper" in p or "steps" in p or "migrate" in p) for p in problems), problems


@pytest.mark.parametrize("origin", ["builtin", "user", "workspace"])
@pytest.mark.parametrize("hooks_val", [["validate_inputs"], []])
def test_meta_problems_rejects_hooks_field_for_all_origins_with_migration_hint(
    origin: str, hooks_val: list[str],
) -> None:
    problems = pack_schema.meta_problems(_meta_doc(extra={"hooks": hooks_val}), origin=origin)
    assert any("hooks" in p and ("input_rules" in p or "run:" in p or "checks" in p) for p in problems), problems


@pytest.mark.parametrize("origin", ["builtin", "user", "workspace"])
@pytest.mark.parametrize("kind", ["file", "symlink", "broken_symlink"])
def test_load_suite_rejects_hooks_py_for_all_origins_with_migration_hint(
    tmp_path: Path, origin: str, kind: str,
) -> None:
    suite_dir = _write_pack(tmp_path, "hooks-suite", "demo-tool", _meta_doc())
    hooks_file = suite_dir / "tools" / "demo-tool" / "hooks.py"
    if kind == "file":
        hooks_file.write_text("def validate_inputs(*a): return None\n", encoding="utf-8")
    elif kind == "symlink":
        target = tmp_path / "target.py"
        target.write_text("def validate_inputs(*a): return None\n", encoding="utf-8")
        hooks_file.symlink_to(target)
    else:
        hooks_file.symlink_to(tmp_path / "missing.py")

    with pytest.raises(ToolpackError) as exc:
        packs.load_suite(suite_dir, origin=origin, strict=True, platform="linux-64", packs_root=tmp_path)
    msg = str(exc.value)
    assert "hooks.py" in msg
    assert any(hint in msg for hint in ("run:", "wrapper", "input_rules", "checks")), msg


@pytest.mark.parametrize("origin", ["builtin", "user", "workspace"])
def test_load_suite_rejects_hooks_form_and_hooks_field_end_to_end(tmp_path: Path, origin: str) -> None:
    s1 = _write_pack(tmp_path / "form", "form-suite", "demo-tool", _meta_doc(run={"form": "hooks"}))
    with pytest.raises(ToolpackError, match=r"hooks.*(?:command|steps|wrapper|migrate)"):
        packs.load_suite(s1, origin=origin, strict=True, platform="linux-64", packs_root=tmp_path / "form")

    s2 = _write_pack(tmp_path / "field", "field-suite", "demo-tool", _meta_doc(extra={"hooks": ["build_command"]}))
    with pytest.raises(ToolpackError, match=r"hooks.*(?:input_rules|checks|run:|wrapper)"):
        packs.load_suite(s2, origin=origin, strict=True, platform="linux-64", packs_root=tmp_path / "field")


def test_lint_pack_rejects_hooks_form_and_field_with_migration_hint(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("test_lint_pack_hooks", LINT_PACK_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    suite_dir = _write_pack(tmp_path, "lint-hooks", "demo-tool", _meta_doc(run={"form": "hooks"}))
    errors, _warnings, _digest = mod.lint_pack(suite_dir, max_bytes=1024 * 1024)
    assert any("hooks" in e["message"] and "run" in e["next_step"] for e in errors), errors


def test_key_parameters_receipt_uses_report_params_and_l4_only() -> None:
    spec = specs.TOOL_SPECS["msfragger-closed"]
    assert not hasattr(spec, "key_parameters")
    out = _shared._recorded_key_parameters(
        spec,
        {"enzyme_name": "trypsin", "precursor_tolerance_ppm": 20.0},
        facts={"precursor_window": "-20 to +20 ppm"},
    )
    assert out["enzyme_name"] == "trypsin"
    assert out["precursor_window"] == "-20 to +20 ppm"
    assert "precursor_tolerance_ppm" not in out


def test_no_builtin_pack_ships_hooks_py_or_hook_fields() -> None:
    packs_root = REPO_ROOT / "packs"
    assert list(packs_root.rglob("hooks.py")) == []
    for name, spec in specs.TOOL_SPECS.items():
        for removed in ("hooks", "hook", "observe_modifications", "preflight", "key_parameters"):
            assert not hasattr(spec, removed), f"{name} still exposes {removed}"
        assert spec.pack is not None
        meta = spec.pack.meta
        assert "hooks" not in meta, f"{name} declares hooks"
        assert (meta.get("run") or {}).get("kind") != "hooks", f"{name} declares run.kind=hooks"
        assert (meta.get("run") or {}).get("form") != "hooks", f"{name} declares run.form=hooks"
        assert "pin_hooks" not in (meta.get("golden") or {}), f"{name} declares golden.pin_hooks"


def _load_lint_pack() -> Any:
    spec = importlib.util.spec_from_file_location("test_lint_pack_hooks_r1", LINT_PACK_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("origin", ["builtin", "user", "workspace"])
def test_meta_modifications_evidence_hook_rejected_fail_closed_for_all_origins(
    tmp_path: Path, origin: str,
) -> None:
    meta_hook = _meta_doc(extra={"modifications": {"params": ["threads"], "evidence": "hook"}})
    problems = pack_schema.meta_problems(meta_hook, origin=origin)
    assert any(
        "evidence" in p and "hook" in p and ("checks/" in p or "none" in p or "modifications_log" in p)
        for p in problems
    ), problems

    suite_dir = _write_pack(tmp_path / origin, "mod-ev-suite", "demo-tool", meta_hook)
    with pytest.raises(ToolpackError, match=r"evidence.*hook"):
        packs.load_suite(
            suite_dir, origin=origin, strict=True, platform="linux-64", packs_root=tmp_path / origin,
        )

    meta_l4 = _meta_doc(extra={"modifications": {"params": ["threads"], "evidence": "checks/mods_loaded.yml"}})
    suite_l4 = _write_pack(tmp_path / f"{origin}-l4", "mod-ev-l4", "demo-tool", meta_l4)
    spec_l4 = packs.load_suite(
        suite_l4, origin=origin, strict=True, platform="linux-64", packs_root=tmp_path / f"{origin}-l4",
    )["demo-tool"]
    assert spec_l4.modifications is not None and spec_l4.modifications.evidence == "none"


def test_meta_modifications_evidence_schema_only_allows_none_or_checks_yaml() -> None:
    for good in ("none", "checks/mods_loaded.yml"):
        meta = _meta_doc(extra={"modifications": {"params": ["threads"], "evidence": good}})
        assert pack_schema.meta_problems(meta, origin="builtin") == [], good
    for bad in ("hook", "arbitrary", "checks/../escape.yml", "checks/bad.py"):
        meta = _meta_doc(extra={"modifications": {"params": ["threads"], "evidence": bad}})
        errs = pack_schema.meta_problems(meta, origin="builtin")
        assert any("evidence" in e for e in errs), (bad, errs)


def test_lint_pack_rejects_modifications_evidence_hook(tmp_path: Path) -> None:
    mod = _load_lint_pack()
    meta = _meta_doc(extra={"modifications": {"params": ["threads"], "evidence": "hook"}})
    suite_dir = _write_pack(tmp_path, "lint-mod-ev", "demo-tool", meta)
    errors, _warnings, _digest = mod.lint_pack(suite_dir, max_bytes=1024 * 1024)
    assert any("evidence" in e["message"] and "hook" in e["message"] for e in errors), errors
    assert any(
        "checks/" in e["next_step"] or "none" in e["next_step"] for e in errors if "evidence" in e["field"]
    ), errors


@pytest.mark.parametrize("kind", ["file", "symlink"])
def test_lint_pack_rejects_tool_hooks_py_with_migration_hint(tmp_path: Path, kind: str) -> None:
    mod = _load_lint_pack()
    suite_dir = _write_pack(tmp_path, "lint-hooks-py", "demo-tool", _meta_doc())
    hooks_file = suite_dir / "tools" / "demo-tool" / "hooks.py"
    if kind == "file":
        hooks_file.write_text("def build_command(*a): return []\n", encoding="utf-8")
    else:
        hooks_file.symlink_to(tmp_path / "missing.py")
    errors, _warnings, _digest = mod.lint_pack(suite_dir, max_bytes=1024 * 1024)
    assert any("hooks.py" in e["message"] and "run:" in e["next_step"] for e in errors), errors


def test_pack_steps_validate_inputs_preserves_step_group_matchers(tmp_path: Path) -> None:
    meta = _meta_doc(
        "demo-steps",
        run={
            "kind": "steps",
            "steps": {
                "inputs": {
                    "ranked": {
                        "suffixes": [".tsv"],
                        "name_contains": ["target"],
                        "match_all": True,
                        "exclude_names": ["skip_target.tsv"],
                        "required": True,
                    },
                    "manifest": {
                        "names": ["manifest.txt"],
                        "required": True,
                    },
                },
                "steps": [{"args": ["binary", "nonempty:-t=num:threads", "input:ranked", "input:manifest"]}],
            },
        },
        extra={
            "supported_input_extensions": [".tsv", ".txt"],
            "inputs": [
                {"role": "ranked", "type": "tsv", "extensions": [".tsv"]},
                {"role": "manifest", "type": "file", "extensions": [".txt"]},
            ],
        },
    )
    suite_dir = _write_pack(tmp_path, "demo-steps", "demo-steps", meta)
    spec = packs.load_suite(suite_dir, origin="workspace", strict=True, platform="linux-64")["demo-steps"]

    good_ranked = tmp_path / "run_target.tsv"
    good_ranked.write_text("col\n1\n", encoding="utf-8")
    good_manifest = tmp_path / "manifest.txt"
    good_manifest.write_text("m\n", encoding="utf-8")
    wrong_tsv = tmp_path / "decoy.tsv"
    wrong_tsv.write_text("col\n1\n", encoding="utf-8")
    excluded_tsv = tmp_path / "skip_target.tsv"
    excluded_tsv.write_text("col\n1\n", encoding="utf-8")
    wrong_txt = tmp_path / "other.txt"
    wrong_txt.write_text("m\n", encoding="utf-8")

    checks.validate_inputs(spec, (good_ranked, good_manifest), {})
    with pytest.raises(InputError, match="requires at least one ranked"):
        checks.validate_inputs(spec, (wrong_tsv, good_manifest), {})
    with pytest.raises(InputError, match="requires at least one ranked"):
        checks.validate_inputs(spec, (excluded_tsv, good_manifest), {})
    with pytest.raises(InputError, match="requires at least one manifest"):
        checks.validate_inputs(spec, (good_ranked, wrong_txt), {})


def test_callbacks_constant_and_legacy_executor_callbacks_are_removed(tmp_path: Path) -> None:
    assert not hasattr(toolpacks, "CALLBACKS")
    assert not hasattr(wrapper_exec, "_validate_wrapper_inputs")
    argv_cb = executors.build_callbacks(
        "argv", tmp_path, "demo",
        {"inputs": [{"role": "spectra", "extensions": [".mzML"]}], "output": {"name": "{stem}.out"}},
    )
    assert set(argv_cb) == {"build_command"}
    steps_cb = executors.build_callbacks(
        "steps", None, "demo",
        {"kind": "steps", "inputs": {"a": {"suffixes": [".tsv"]}}, "steps": [{"args": ["binary"]}]},
    )
    assert set(steps_cb) == {"build_command"}
    tool_dir = tmp_path / "wrap"
    (tool_dir / "scripts").mkdir(parents=True)
    (tool_dir / "scripts" / "run.py").write_text("print('ok')\n", encoding="utf-8")
    wrap_cb = executors.build_callbacks(
        "wrapper", tmp_path, "demo",
        {"tool_dir": tool_dir, "run": {"form": "wrapper", "script": "scripts/run.py"}},
    )
    assert set(wrap_cb) == {"build_command"}
