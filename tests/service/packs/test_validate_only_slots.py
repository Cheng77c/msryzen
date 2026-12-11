"""Red and contract tests for validation-only input slots (inputs[].validate_only)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.service.packs.test_input_rules import load_synth, unwrap_body
from topdown_agent.service import checks, input_rules, input_rules_checks, tool_catalog
from topdown_agent.service.executors import script as wrapper_script
from topdown_agent.service.executors import script_support
from topdown_agent.service.input_rules_checks import declared_required_groups
from topdown_agent.service.models import InputError, ParamError
from topdown_agent.service.packs import param_rules
from topdown_agent.service.packs import schema as pack_schema
from topdown_agent.service.toolpacks import ToolpackError

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SKILL_SCHEMA_PATH = _REPO_ROOT / "topdown_agent" / "skills" / "tool-integration" / "schema.json"


def _spec_export(spec: Any) -> dict[str, Any]:
    golden_dir = str(_REPO_ROOT / "scripts" / "golden")
    if golden_dir not in sys.path:
        sys.path.insert(0, golden_dir)
    import _sections  # type: ignore[import-not-found]  # reason: golden harness script outside package

    return _sections._export(spec)


def _base_inputs() -> list[dict[str, Any]]:
    return [
        {
            "role": "spectra",
            "type": "mzml",
            "extensions": [".mzML"],
            "multiple": True,
            "exists": {"mode": "path", "message": "input does not exist: {path}"},
        },
        {
            "role": "library",
            "type": "speclib_tsv",
            "extensions": [],
            "match_extensions": [".tsv"],
            "name_contains": ["library"],
            "match_all": True,
            "required": False,
            "exists": {"mode": "path", "message": "input does not exist: {path}"},
        },
    ]


def test_validate_only_schema_accepted_in_all_schemas() -> None:
    """packs/schema.py and tool-integration/schema.json declare validate_only."""
    meta_props = pack_schema.meta_json_schema()["properties"]["inputs"]["items"]["properties"]
    pub_props = pack_schema.published_meta_json_schema()["properties"]["inputs"]["items"]["properties"]
    skill_schema = json.loads(_SKILL_SCHEMA_PATH.read_text(encoding="utf-8"))
    skill_props = skill_schema["meta"]["properties"]["inputs"]["items"]["properties"]

    for props in (meta_props, pub_props, skill_props):
        assert "validate_only" in props
        assert props["validate_only"]["type"] == "boolean"


@pytest.mark.parametrize(
    ("extra_slot_fields", "match_text"),
    [
        ({"stage_as": "in.fasta"}, r"validate_only slot.*stage_as"),
        ({"stage": "copy"}, r"unknown keys.*\['stage'\]"),
        ({"place": "copy"}, r"validate_only slot.*place"),
        ({"copy_reason": "modifies_inputs"}, r"validate_only slot.*copy_reason"),
        ({"as": "param:fasta_path"}, r"validate_only slot.*'as'"),
        ({"as_param": "param:fasta_path"}, r"validate_only slot.*as_param"),
        ({"required_when": {"when": {"fasta_search": True}}}, r"validate_only slot.*required_when"),
        ({"from": "workflow"}, r"validate_only slot.*'from'"),
        ({"derive": {"name": "db"}}, r"validate_only slot.*derive"),
        ({"refined_only": "needs decoy"}, r"validate_only slot.*refined_only"),
        ({"reject_types": ["fasta"]}, r"validate_only slot.*reject_types"),
        ({"where": {"source": "workflow.raw"}}, r"validate_only slot.*where"),
        ({"type": "fasta"}, r"validate_only slot.*'type'"),
        ({"multiple": True}, r"validate_only slot.*multiple"),
        ({"requires_param": {"param": "fasta_search", "in": [True]}}, r"validate_only slot.*requires_param"),
        ({"checks": ["fasta.header"]}, r"validate_only slot.*checks"),
        ({"distinct_parents": {"exact": 1}}, r"validate_only slot.*distinct_parents"),
        ({"sibling_dir": ".meta"}, r"validate_only slot.*sibling_dir"),
        ({"unique_basenames": True}, r"validate_only slot.*unique_basenames"),
    ],
)
def test_validate_only_rejects_build_staging_wiring_fields_at_load_time(
    tmp_path: Path,
    extra_slot_fields: dict[str, Any],
    match_text: str,
) -> None:
    """D11 fail-closed: validate_only slots reject fields that affect build, staging, or DAG wiring."""
    slot: dict[str, Any] = {
        "role": "fasta",
        "validate_only": True,
        "extensions": [".fasta", ".fas", ".fa"],
        "required": False,
        **extra_slot_fields,
    }
    with pytest.raises(ToolpackError, match=match_text):
        load_synth(
            tmp_path / "bad-vo",
            tool_id="demo-vo-bad",
            inputs=[*_base_inputs(), slot],
            params=[
                {"name": "fasta_search", "type": "bool", "default": False, "core": True},
                {"name": "fasta_path", "type": "str", "default": ""},
            ],
        )


def test_validate_only_rejects_empty_matcher_and_duplicate_role(tmp_path: Path) -> None:
    """validate_only slot without any matcher or colliding with an existing role fails closed."""
    with pytest.raises(ToolpackError, match=r"validate_only.*matcher"):
        load_synth(
            tmp_path / "no-matcher",
            tool_id="demo-vo-nomatch",
            inputs=[*_base_inputs(), {"role": "fasta", "validate_only": True, "required": False}],
        )

    with pytest.raises(ToolpackError, match=r"duplicate.*library"):
        load_synth(
            tmp_path / "dup-role",
            tool_id="demo-vo-dup",
            inputs=[
                *_base_inputs(),
                {"role": "library", "validate_only": True, "extensions": [".fasta"], "required": False},
            ],
        )


def test_validate_only_rejected_in_graph_rules_and_mount_siblings(tmp_path: Path) -> None:
    """graph_requires.input_binding and run.mount_siblings cannot reference a validate_only slot."""
    vo_slot = {"role": "fasta", "validate_only": True, "extensions": [".fasta"], "required": False}
    with pytest.raises(ToolpackError, match=r"input_binding\.role.*fasta"):
        load_synth(
            tmp_path / "graph-ref",
            tool_id="demo-vo-graph",
            inputs=[*_base_inputs(), vo_slot],
            extra={
                "graph_requires": [
                    {
                        "code": "BAD_REF",
                        "input_binding": {"role": "fasta", "required": True},
                        "message": "bad ref",
                    },
                ],
            },
        )

    with pytest.raises(ToolpackError, match=r"mount_siblings.*fasta"):
        load_synth(
            tmp_path / "mount-ref",
            tool_id="demo-vo-mount",
            inputs=[*_base_inputs(), vo_slot],
            extra={
                "run": {
                    "form": "wrapper",
                    "script": "run.py",
                    "mount_siblings": {"fasta": ["meta.txt"]},
                },
            },
        )


def test_validate_only_projection_is_byte_identical_in_specs_and_describe(tmp_path: Path) -> None:
    """ToolSpec.inputs, specs.json export, and tool_catalog.describe are byte-identical with validate_only."""
    params = [
        {"name": "library_path", "type": "str", "default": "", "core": True},
        {"name": "fasta_search", "type": "bool", "default": False, "core": True},
        {"name": "fasta_path", "type": "str", "default": ""},
    ]
    spec_plain = load_synth(
        tmp_path / "plain",
        tool_id="demo-proj",
        inputs=_base_inputs(),
        supported_exts=[".mzML"],
        params=params,
    )
    spec_with_vo = load_synth(
        tmp_path / "with-vo",
        tool_id="demo-proj",
        inputs=[
            {**_base_inputs()[0], "validate_only": False},
            _base_inputs()[1],
            {
                "role": "fasta",
                "validate_only": True,
                "extensions": [".fasta", ".fas", ".fa"],
                "required": False,
                "exists": {"mode": "path", "message": "input does not exist: {path}"},
            },
        ],
        supported_exts=[".mzML"],
        params=params,
    )

    assert spec_with_vo.inputs == spec_plain.inputs
    assert [s.role for s in spec_with_vo.inputs] == ["spectra", "library"]
    assert declared_required_groups(spec_with_vo) == declared_required_groups(spec_plain)

    plain_export = json.dumps(_spec_export(spec_plain), sort_keys=True, ensure_ascii=False)
    vo_export = json.dumps(_spec_export(spec_with_vo), sort_keys=True, ensure_ascii=False)
    assert vo_export == plain_export

    def _locate(_spec: Any) -> tuple[str, None]:
        return ("/opt/bin/demo", None)

    plain_desc = json.dumps(tool_catalog.describe(spec_plain, _locate), sort_keys=True, ensure_ascii=False)
    vo_desc = json.dumps(tool_catalog.describe(spec_with_vo, _locate), sort_keys=True, ensure_ascii=False)
    assert vo_desc == plain_desc


def _runtime_vo_spec(tmp_path: Path) -> Any:
    return load_synth(
        tmp_path / "runtime",
        tool_id="demo-vo-rt",
        inputs=[
            *_base_inputs(),
            {
                "role": "fasta",
                "validate_only": True,
                "extensions": [".fasta", ".fas", ".fa"],
                "required": False,
                "exists": {"mode": "path", "message": "input does not exist: {path}"},
            },
        ],
        supported_exts=[".mzML"],
        params=[
            {"name": "library_path", "type": "str", "default": "", "core": True},
            {"name": "fasta_search", "type": "bool", "default": False, "core": True},
            {"name": "fasta_path", "type": "str", "default": ""},
        ],
        extra={
            "input_rules": {
                "reject_unmatched": {"message": "demo inputs must be .mzML, library*.tsv or .fasta (got {name})"},
            },
            "param_rules": {
                "requires": [
                    {
                        "params": ["library_path"],
                        "when": {"fasta_search": False},
                        "satisfied_by_input": "library",
                        "at": "submit",
                        "code": "MISSING_LIBRARY",
                        "message": "library_path param is required",
                    },
                    {
                        "params": ["fasta_path"],
                        "when": {"fasta_search": True, "library_path": {"non_blank": False}},
                        "satisfied_by_input": ["library", "fasta"],
                        "at": "submit",
                        "code": "MISSING_FASTA",
                        "message": "fasta_search=true requires fasta_path (or a .fasta input)",
                    },
                ],
            },
        },
    )


def test_validate_only_slot_participates_in_input_rules_and_param_rules(tmp_path: Path) -> None:
    """input_rules binds validate_only slots, accepts them in reject_unmatched, and passes them to param_rules."""
    spec = _runtime_vo_spec(tmp_path)

    mz = tmp_path / "a.mzML"
    mz.write_text("<mzML/>", encoding="utf-8")
    fa = tmp_path / "db.fasta"
    fa.write_text(">P1\nACDE\n", encoding="utf-8")
    notes = tmp_path / "notes.txt"
    notes.write_text("x\n", encoding="utf-8")
    ghost_fa = tmp_path / "ghost.fasta"

    bound = input_rules.bind_inputs(spec, (mz, fa))
    assert bound["fasta"] == (fa,)

    # Positional FASTA passes reject_unmatched and satisfies fasta_search=True.
    checks.validate_inputs(spec, (mz, fa), {"fasta_search": True})

    # Foreign file is rejected BEFORE param_rules.requires raises ParamError.
    with pytest.raises(InputError) as exc_foreign:
        checks.validate_inputs(spec, (mz, notes), {})
    assert unwrap_body(str(exc_foreign.value), "demo-vo-rt") == (
        "demo inputs must be .mzML, library*.tsv or .fasta (got notes.txt)"
    )

    # Missing positional FASTA fails existence check on the validate_only slot.
    with pytest.raises(InputError) as exc_missing:
        checks.validate_inputs(spec, (mz, ghost_fa), {"fasta_search": True})
    assert unwrap_body(str(exc_missing.value), "demo-vo-rt") == f"input does not exist: {ghost_fa}"

    # Without FASTA or fasta_path, param_rules raises ParamError.
    with pytest.raises(ParamError) as exc_no_fa:
        checks.validate_inputs(spec, (mz,), {"fasta_search": True})
    assert unwrap_body(str(exc_no_fa.value), "demo-vo-rt") == (
        "fasta_search=true requires fasta_path (or a .fasta input)"
    )

    # Params-only preflight without bound inputs (run_inputs=None) does not falsely reject satisfied_by_input.
    assert checks.evaluate_param_rules(spec, {"fasta_search": True}, step="demo-vo-rt", submitting=True) == []


def test_wrapper_context_and_mounts_exclude_validate_only_slots(tmp_path: Path) -> None:
    """Wrapper --context JSON inputs and sibling mounts never expose validate_only slots."""
    pack_root = tmp_path / "wrap-vo"
    tdir = pack_root / "input-rules-suite" / "1.0.0" / "tools" / "demo-wrap-vo"
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / "run.py").write_text("import sys\n", encoding="utf-8")
    spec = load_synth(
        pack_root,
        tool_id="demo-wrap-vo",
        inputs=[
            {"role": "spectra", "type": "mzml", "extensions": [".mzML"], "multiple": True},
            {"role": "fasta", "validate_only": True, "extensions": [".fasta"], "required": False},
        ],
        supported_exts=[".mzML"],
        extra={
            "run": {"form": "wrapper", "script": "run.py"},
            "input_rules": {"reject_unmatched": {"message": "bad: {name}"}},
        },
    )

    mz = tmp_path / "a.mzML"
    mz.write_text("<mzML/>", encoding="utf-8")
    fa = tmp_path / "db.fasta"
    fa.write_text(">P1\nACDE\n", encoding="utf-8")
    (tmp_path / "db.idx").write_text("idx\n", encoding="utf-8")
    out = tmp_path / "out"

    bound = script_support.bind_wrapper_inputs(spec, (mz, fa))
    assert list(bound) == ["spectra"]
    assert "fasta" not in bound

    sibs = script_support.wrapper_siblings_by_role(
        spec, (("fasta", ("db.idx",)),), (mz, fa), out, lambda p: p,
    )
    assert sibs == {}

    decl = wrapper_script.validate_wrapper(
        spec.pack.suite_dir, spec.pack.tool_dir, spec.name, spec.pack.meta["run"],
    )
    argv = wrapper_script.render_wrapper_command(decl, spec, {}, (mz, fa), out)
    ctx_path = Path(argv[argv.index("--context") + 1])
    payload = json.loads(ctx_path.read_text(encoding="utf-8"))
    assert list(payload["inputs"]) == ["spectra"]
    assert "fasta" not in payload["inputs"]


def test_explicit_validate_only_false_does_not_activate_input_rules(tmp_path: Path) -> None:
    """validate_only: false is not a runtime rule key and preserves required_groups and executor callbacks."""
    assert "validate_only" not in input_rules_checks.SLOT_RULE_KEYS
    assert not input_rules_checks.slot_has_runtime_rules(
        {"role": "spectra", "extensions": [".mzML"], "validate_only": False},
    )
    assert input_rules_checks.slot_has_runtime_rules(
        {"role": "fasta", "extensions": [".fasta"], "validate_only": True},
    )

    spec = load_synth(
        tmp_path / "vo-false",
        tool_id="demo-vo-false",
        inputs=[
            {"role": "spectra", "type": "mzml", "extensions": [".mzML"], "required": False, "validate_only": False},
            {"role": "spectra_mzxml", "type": "mzxml", "extensions": [".mzXML"], "required": False},
        ],
        supported_exts=[".mzML", ".mzXML"],
        extra={"required_groups": ["spectra"]},
    )
    assert not input_rules.has_input_rules(spec)
    assert declared_required_groups(spec) == ("spectra",)
    # Executor validate_inputs callback still runs and rejects missing spectra.
    with pytest.raises(InputError):
        checks.validate_inputs(spec, (), {})


def test_default_when_input_head_rejects_validate_only_slot(tmp_path: Path) -> None:
    """default_when.input_head cannot reference a validate_only slot at load time or runtime."""
    with pytest.raises(ToolpackError, match=r"input_head\.role.*validate_only.*fasta"):
        load_synth(
            tmp_path / "dw-vo-bad",
            tool_id="demo-dw-vo",
            inputs=[
                {"role": "spectra", "type": "mzml", "extensions": [".mzML"]},
                {"role": "fasta", "validate_only": True, "extensions": [".fasta"], "required": False},
            ],
            supported_exts=[".mzML"],
            params=[
                {
                    "name": "auto_flag",
                    "type": "bool",
                    "default": False,
                    "core": True,
                    "default_when": {
                        "input_head": {"role": "fasta", "contains": ">P1"},
                        "value": True,
                    },
                },
            ],
        )

    spec = load_synth(
        tmp_path / "dw-vo-rt",
        tool_id="demo-dw-vo-rt",
        inputs=[
            {"role": "spectra", "type": "mzml", "extensions": [".mzML"]},
            {"role": "fasta", "validate_only": True, "extensions": [".fasta"], "required": False},
        ],
        supported_exts=[".mzML"],
    )
    fa = tmp_path / "db.fasta"
    fa.write_text(">P1\nACDE\n", encoding="utf-8")
    assert not param_rules._input_head_matches(spec, {"role": "fasta", "contains": ">P1"}, (fa,))


def test_validate_only_author_docs_and_schema_description() -> None:
    """schema.json, tool-integration skill cards, and 05-tool-packs.md document validate_only vs config_only."""
    skill_schema = json.loads(_SKILL_SCHEMA_PATH.read_text(encoding="utf-8"))
    desc = skill_schema["meta"]["properties"]["inputs"]["items"]["properties"]["validate_only"]["description"]
    assert "reject_unmatched" in desc and "stage_as" in desc and "place" in desc

    skill_md = (_REPO_ROOT / "topdown_agent" / "skills" / "tool-integration" / "SKILL.md").read_text(encoding="utf-8")
    subagent_md = (
        _REPO_ROOT / "topdown_agent" / "skills" / "tool-integration" / "SUBAGENT.md"
    ).read_text(encoding="utf-8")
    design_md = (_REPO_ROOT / "docs" / "design" / "05-tool-packs.md").read_text(encoding="utf-8")

    for text in (skill_md, subagent_md, design_md):
        assert "validate_only" in text and "config_only" in text
