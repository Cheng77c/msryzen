"""Unit tests for Card B declarative input_rules extensions (B1-B8)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.service.packs.test_input_rules import load_synth, unwrap_body
from topdown_agent.service import binding, checks
from topdown_agent.service.models import InputError, ParamError
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.toolpacks import ToolpackError

# ── B1: required_groups prohibition & input_rules.groups ─────────────────────


@pytest.mark.parametrize(
    ("inputs_cfg", "extra_cfg"),
    [
        (
            [
                {"role": "spectra", "type": "pbf", "extensions": [".pbf"], "required": False},
                {"role": "spectra_mzml", "type": "mzml", "extensions": [".mzML"], "required": False},
            ],
            {"input_rules": {"reject_unmatched": True}, "required_groups": ["spectra"]},
        ),
        (
            [
                {"role": "spectra", "type": "pbf", "extensions": [".pbf"], "required": False, "exists": "path"},
                {"role": "spectra_mzml", "type": "mzml", "extensions": [".mzML"], "required": False},
            ],
            {"required_groups": ["spectra"]},
        ),
    ],
)
def test_required_groups_rejected_when_pack_has_input_rules(
    tmp_path: Path,
    inputs_cfg: list[dict[str, Any]],
    extra_cfg: dict[str, Any],
) -> None:
    """Packs declaring input_rules or slot-level rules cannot also declare legacy required_groups."""
    with pytest.raises(ToolpackError, match="required_groups"):
        load_synth(tmp_path, tool_id="demo-rg-ban", inputs=inputs_cfg, extra=extra_cfg)


def test_groups_by_group_name_and_roles_list(tmp_path: Path) -> None:
    """input_rules.groups counts inputs across multi-format slots via group name or explicit roles."""
    spec = load_synth(
        tmp_path / "pack-grp",
        tool_id="demo-groups",
        inputs=[
            {"role": "spectra", "type": "pbf", "extensions": [".pbf"], "required": False, "exists": "none"},
            {"role": "spectra_mzml", "type": "mzml", "extensions": [".mzML"], "required": False, "exists": "none"},
            {"role": "spectra_raw", "type": "raw", "extensions": [".raw"], "required": False, "exists": "none"},
            {"role": "database", "type": "fasta", "extensions": [".fasta"], "required": False, "exists": "none"},
        ],
        extra={
            "input_rules": {
                "groups": [
                    {
                        "group": "spectra",
                        "count": {"min": 1, "max": 2},
                        "message": "need 1-2 spectra across formats, got {count} ({all_names})",
                    },
                    {
                        "roles": ["database"],
                        "count": {"exact": 1},
                        "message": "need exactly one fasta, got {count}",
                    },
                ],
            },
        },
    )
    pbf = tmp_path / "a.pbf"
    mz = tmp_path / "b.mzML"
    raw = tmp_path / "c.raw"
    fa = tmp_path / "db.fasta"

    checks.validate_inputs(spec, (mz, fa), {})
    checks.validate_inputs(spec, (pbf, raw, fa), {})

    with pytest.raises(InputError) as exc_missing:
        checks.validate_inputs(spec, (fa,), {})
    assert unwrap_body(str(exc_missing.value), "demo-groups") == "need 1-2 spectra across formats, got 0 (['db.fasta'])"

    with pytest.raises(InputError) as exc_too_many:
        checks.validate_inputs(spec, (pbf, mz, raw, fa), {})
    assert "got 3" in unwrap_body(str(exc_too_many.value), "demo-groups")

    with pytest.raises(InputError) as exc_no_db:
        checks.validate_inputs(spec, (mz,), {})
    assert unwrap_body(str(exc_no_db.value), "demo-groups") == "need exactly one fasta, got 0"


def test_groups_conditional_when_predicate(tmp_path: Path) -> None:
    """input_rules.groups honors optional when conditions on effective parameters."""
    spec = load_synth(
        tmp_path / "pack-grp-when",
        tool_id="demo-grp-when",
        inputs=[
            {"role": "spectra", "type": "mzml", "extensions": [".mzML"], "required": False, "exists": "none"},
            {"role": "spectra_mzxml", "type": "mzxml", "extensions": [".mzXML"], "required": False, "exists": "none"},
            {"role": "psms", "type": "file", "extensions": [".tsv"], "required": False, "exists": "none"},
        ],
        params=[
            {"name": "mode", "type": "enum", "enum_values": ["psm", "library"], "default": "psm", "core": True},
        ],
        extra={
            "input_rules": {
                "groups": [
                    {
                        "group": "spectra",
                        "when": {"mode": "psm"},
                        "count": {"min": 1},
                        "message": "psm mode requires at least one spectrum",
                    },
                ],
            },
        },
    )
    psm = tmp_path / "psm.tsv"
    mz = tmp_path / "run.mzML"

    checks.validate_inputs(spec, (psm,), {"mode": "library"})
    checks.validate_inputs(spec, (psm, mz), {"mode": "psm"})
    with pytest.raises(InputError) as exc_info:
        checks.validate_inputs(spec, (psm,), {"mode": "psm"})
    assert unwrap_body(str(exc_info.value), "demo-grp-when") == "psm mode requires at least one spectrum"


@pytest.mark.parametrize(
    ("group_entry", "match"),
    [
        ({"group": "spectra", "roles": ["spectra"], "count": {"min": 1}}, "group"),
        ({"count": {"min": 1}}, "groups"),
        ({"group": "spectra", "count": {"min": 1}, "unknown_key": True}, "unknown_key"),
        ({"roles": ["ghost_role"], "count": {"min": 1}}, "ghost_role"),
        ({"group": "ghost_group", "count": {"min": 1}}, "ghost_group"),
        ({"group": "spectra", "when": {"ghost_param": True}, "count": {"min": 1}}, "ghost_param"),
        ({"group": "spectra", "count": {"min": 1}, "message": "bad {ghost_ph}"}, "ghost_ph"),
    ],
)
def test_groups_invalid_declarations_rejected_at_load_time(
    tmp_path: Path,
    group_entry: dict[str, Any],
    match: str,
) -> None:
    """Invalid input_rules.groups declarations fail closed at pack load time."""
    with pytest.raises(ToolpackError, match=match):
        load_synth(
            tmp_path,
            tool_id="demo-grp-bad",
            inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "required": False}],
            extra={"input_rules": {"groups": [group_entry]}},
        )


def test_promex_uses_input_rules_groups_and_preserves_binding() -> None:
    """promex declares required spectra via input_rules.groups without legacy required_groups."""
    from dataclasses import dataclass, field

    spec = TOOL_SPECS["promex"]
    assert spec.pack is not None
    assert "required_groups" not in spec.pack.meta
    groups = spec.pack.meta.get("input_rules", {}).get("groups")
    assert isinstance(groups, list) and any(g.get("group") == "spectra" for g in groups)

    @dataclass
    class _Step:
        step_id: str
        tool: str
        params: dict[str, Any] = field(default_factory=dict)
        inputs: tuple[Any, ...] = ()

    @dataclass
    class _Tpl:
        steps: list[_Step]
        edges: list[Any]

    step = _Step("features", "promex")
    tpl = _Tpl([step], [])
    res = binding.resolve(tpl, step, {}, {"raw": [], "fasta": [], "annotation": []}, TOOL_SPECS)
    assert [(m["role"], m["code"]) for m in res.missing] == [("spectra", "MISSING_INPUT")]


# ── B2: count.missing_message, {missing_roles}, {count_<role>} ───────────────


def test_count_missing_message_and_dynamic_placeholders(tmp_path: Path) -> None:
    """count.missing_message triggers on n==0 with {missing_roles}; message triggers otherwise with {count_<role>}."""
    spec = load_synth(
        tmp_path / "pack-b2",
        tool_id="demo-b2",
        inputs=[
            {
                "role": "psms",
                "type": "pepxml",
                "extensions": [".pep.xml", ".pepxml"],
                "exists": "none",
                "count": {
                    "exact": 1,
                    "missing_message": "requires {missing_roles}, got {all_names}",
                    "message": "expected 1 each, got psms={count_psms} spectra={count_spectra}",
                },
            },
            {
                "role": "database",
                "type": "fasta",
                "extensions": [".fasta"],
                "exists": "none",
                "count": {"min": 1, "missing_message": "requires {missing_roles}, got {all_names}"},
            },
            {
                "role": "spectra",
                "type": "mzml",
                "extensions": [".mzML", ".mzXML"],
                "exists": "none",
                "count": {
                    "exact": 1,
                    "missing_message": "requires {missing_roles}, got {all_names}",
                    "message": "expected 1 each, got psms={count_psms} spectra={count_spectra}",
                },
            },
        ],
    )
    p1, p2 = tmp_path / "a.pep.xml", tmp_path / "b.pep.xml"
    fa = tmp_path / "db.fasta"
    m1, m2 = tmp_path / "a.mzML", tmp_path / "b.mzML"

    checks.validate_inputs(spec, (p1, fa, m1), {})

    with pytest.raises(InputError) as exc_none:
        checks.validate_inputs(spec, (), {})
    assert unwrap_body(str(exc_none.value), "demo-b2") == "requires ['psms', 'database', 'spectra'], got []"

    with pytest.raises(InputError) as exc_partial:
        checks.validate_inputs(spec, (fa,), {})
    assert unwrap_body(str(exc_partial.value), "demo-b2") == "requires ['psms', 'spectra'], got ['db.fasta']"

    with pytest.raises(InputError) as exc_two_pep:
        checks.validate_inputs(spec, (p1, p2, fa, m1), {})
    assert unwrap_body(str(exc_two_pep.value), "demo-b2") == "expected 1 each, got psms=2 spectra=1"

    with pytest.raises(InputError) as exc_two_mz:
        checks.validate_inputs(spec, (p1, fa, m1, m2), {})
    assert unwrap_body(str(exc_two_mz.value), "demo-b2") == "expected 1 each, got psms=1 spectra=2"


def test_count_unknown_role_placeholder_rejected_at_load_time(tmp_path: Path) -> None:
    """count templates referencing {count_<undeclared>} fail closed at load time."""
    with pytest.raises(ToolpackError, match="count_ghost"):
        load_synth(
            tmp_path / "pack-b2-bad",
            tool_id="demo-b2-bad",
            inputs=[
                {
                    "role": "spectra",
                    "type": "mzml",
                    "extensions": [".mzML"],
                    "count": {"exact": 1, "message": "got {count_ghost}"},
                },
            ],
        )


# ── B3: aggregated collect mode ──────────────────────────────────────────────


def test_collect_mode_aggregates_existence_and_reject_unmatched_in_input_order(tmp_path: Path) -> None:
    """input_rules.collect checks existence on all inputs plus reject_unmatched in input order."""
    spec = load_synth(
        tmp_path / "pack-b3",
        tool_id="demo-collect",
        inputs=[
            {"role": "spectra", "type": "mzml", "extensions": [".mzML"], "required": False},
            {"role": "spectra_mzxml", "type": "mzxml", "extensions": [".mzXML"], "required": False},
        ],
        extra={
            "input_rules": {
                "count": {"exact": 1, "message": "need exactly one input"},
                "collect": {"join": "; ", "message": "{tool} input validation failed: {errors}"},
                "reject_unmatched": {"message": "only .mzML/.mzXML accepted"},
            },
        },
    )
    missing_raw = tmp_path / "missing.raw"
    with pytest.raises(InputError) as exc_both:
        checks.validate_inputs(spec, (missing_raw,), {})
    msg = str(exc_both.value)
    assert msg.count("step 'demo-collect' [") == 1
    assert unwrap_body(msg, "demo-collect") == (
        f"demo-collect input validation failed: {missing_raw} does not exist; only .mzML/.mzXML accepted"
    )

    existing_raw = tmp_path / "ok.raw"
    existing_raw.write_bytes(b"raw")
    with pytest.raises(InputError) as exc_ext:
        checks.validate_inputs(spec, (existing_raw,), {})
    assert unwrap_body(str(exc_ext.value), "demo-collect") == (
        "demo-collect input validation failed: only .mzML/.mzXML accepted"
    )

    good_mz = tmp_path / "good.mzML"
    good_mz.write_text("<mzML/>", encoding="utf-8")
    checks.validate_inputs(spec, (good_mz,), {})

    with pytest.raises(InputError) as exc_count:
        checks.validate_inputs(spec, (), {})
    assert unwrap_body(str(exc_count.value), "demo-collect") == "need exactly one input"


def test_collect_boolean_shorthand_and_invalid_load_time(tmp_path: Path) -> None:
    """collect: true uses default join/message; invalid collect keys or templates fail closed."""
    spec = load_synth(
        tmp_path / "pack-b3-bool",
        tool_id="demo-collect-bool",
        inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "required": False}],
        extra={"input_rules": {"collect": True, "reject_unmatched": {"message": "bad ext {suffix_lower}"}}},
    )
    bad = tmp_path / "ghost.RAW"
    with pytest.raises(InputError) as exc_info:
        checks.validate_inputs(spec, (bad,), {})
    assert unwrap_body(str(exc_info.value), "demo-collect-bool") == (
        f"demo-collect-bool input validation failed: {bad} does not exist; bad ext .raw"
    )

    with pytest.raises(ToolpackError, match="bogus_collect_key"):
        load_synth(
            tmp_path / "pack-b3-badkey",
            tool_id="demo-collect-badkey",
            inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
            extra={"input_rules": {"collect": {"bogus_collect_key": 1}}},
        )

    with pytest.raises(ToolpackError, match="ghost_ph"):
        load_synth(
            tmp_path / "pack-b3-badtmpl",
            tool_id="demo-collect-badtmpl",
            inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
            extra={"input_rules": {"collect": {"message": "bad {ghost_ph}"}}},
        )


def test_collect_include_checks_empty_runs_checks_and_missing_wrong_kind_short_circuit(tmp_path: Path) -> None:
    """collect.include_checks aggregates slot checks; missing/wrong_kind short-circuit per file, 0-byte still checks."""
    spec = load_synth(
        tmp_path / "pack-b3-checks",
        tool_id="demo-collect-checks",
        inputs=[
            {
                "role": "spectra_mzml",
                "type": "mzml",
                "extensions": [".mzML"],
                "required": False,
                "exists": "file",
                "checks": [{"id": "xml.header", "message": "XML header missing"}],
            },
            {
                "role": "spectra_mzxml",
                "type": "mzxml",
                "extensions": [".mzXML"],
                "required": False,
                "exists": "file",
                "checks": [{"id": "xml.header", "message": "XML header missing"}],
            },
        ],
        extra={
            "input_rules": {
                "collect": {"include_checks": True},
                "exists": "none",
                "reject_unmatched": {"message": "unsupported extension: {suffix_lower}"},
            },
        },
    )
    empty_mzml = tmp_path / "empty.mzML"
    empty_mzml.write_bytes(b"")
    with pytest.raises(InputError) as exc_empty:
        checks.validate_inputs(spec, (empty_mzml,), {})
    assert str(exc_empty.value) == (
        f"step 'demo-collect-checks' [inputs.collect]: "
        f"demo-collect-checks input validation failed: {empty_mzml} is empty; XML header missing"
    )

    missing_mzml = tmp_path / "missing.mzML"
    dir_mzml = tmp_path / "as_dir.mzML"
    dir_mzml.mkdir()
    bad_xml = tmp_path / "bad.mzXML"
    bad_xml.write_text("not xml\n", encoding="utf-8")
    bad_ext = tmp_path / "bad.mgf"
    bad_ext.write_text("BEGIN IONS\n", encoding="utf-8")
    with pytest.raises(InputError) as exc_multi:
        checks.validate_inputs(spec, (missing_mzml, dir_mzml, empty_mzml, bad_xml, bad_ext), {})
    assert str(exc_multi.value) == (
        "step 'demo-collect-checks' [inputs.collect]: demo-collect-checks input validation failed: "
        f"{missing_mzml} does not exist; {dir_mzml} is not a file; "
        f"{empty_mzml} is empty; XML header missing; XML header missing; unsupported extension: .mgf"
    )

    good_mzml = tmp_path / "good.mzML"
    good_mzml.write_text('<?xml version="1.0"?><mzML/>', encoding="utf-8")
    checks.validate_inputs(spec, (good_mzml,), {})


def test_collect_include_checks_default_false_and_schema_rejects_non_bool(tmp_path: Path) -> None:
    """Default collect omits slot checks from aggregation; non-bool include_checks fails closed at load time."""
    spec = load_synth(
        tmp_path / "pack-b3-default",
        tool_id="demo-collect-default",
        inputs=[
            {
                "role": "spectra_mzml",
                "type": "mzml",
                "extensions": [".mzML"],
                "required": False,
                "exists": "file",
                "checks": [{"id": "xml.header", "message": "XML header missing"}],
            },
        ],
        extra={"input_rules": {"collect": {"include_checks": False}}},
    )
    bad_xml = tmp_path / "bad.mzML"
    bad_xml.write_text("not xml\n", encoding="utf-8")
    with pytest.raises(InputError) as exc_info:
        checks.validate_inputs(spec, (bad_xml,), {})
    assert str(exc_info.value) == "step 'demo-collect-default' [xml.header]: XML header missing"

    with pytest.raises(ToolpackError, match="include_checks"):
        load_synth(
            tmp_path / "pack-b3-bad-inc",
            tool_id="demo-collect-bad-inc",
            inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
            extra={"input_rules": {"collect": {"include_checks": "yes"}}},
        )


# ── B4: reject_unmatched after_slots, cases, {suffix_lower} ──────────────────


def test_reject_unmatched_after_slots_cases_and_suffix_lower(tmp_path: Path) -> None:
    """reject_unmatched supports after_slots, conditional missing_input cases, and {suffix_lower}."""
    spec = load_synth(
        tmp_path / "pack-b4",
        tool_id="demo-b4",
        inputs=[
            {"role": "spectra", "type": "pbf", "extensions": [".pbf"], "required": False, "exists": "path"},
            {"role": "spectra_mzml", "type": "mzml", "extensions": [".mzML"], "required": False, "exists": "path"},
            {
                "role": "database",
                "type": "fasta",
                "extensions": [".fasta"],
                "required": False,
                "exists": "path",
                "checks": ["fasta.header"],
            },
            {"role": "feature", "type": "ms1ft", "extensions": [".ms1ft"], "required": False, "exists": "path"},
        ],
        extra={
            "input_rules": {
                "reject_unmatched": {
                    "after_slots": True,
                    "cases": [
                        {"when": {"missing_input": "spectra"}, "message": "bad spec ext: {suffix_lower}"},
                        {"when": {"missing_input": "database"}, "message": "bad fasta ext: {suffix_lower}"},
                        {"when": {"missing_input": "feature"}, "message": "bad feature ext: {suffix_lower}"},
                    ],
                    "message": "unexpected input: {suffix_lower}",
                },
            },
        },
    )
    pbf = tmp_path / "a.pbf"
    pbf.write_bytes(b"pbf")
    fa = tmp_path / "db.fasta"
    fa.write_text(">P1\nACDE\n", encoding="utf-8")
    bad_fa = tmp_path / "broken.fasta"
    bad_fa.write_text("NOT_A_FASTA\n", encoding="utf-8")
    mgf = tmp_path / "x.MGF"
    mgf.write_text("BEGIN\n", encoding="utf-8")
    txt = tmp_path / "y.TXT"
    txt.write_text("hi\n", encoding="utf-8")
    jsn = tmp_path / "z.JSON"
    jsn.write_text("{}\n", encoding="utf-8")

    with pytest.raises(InputError) as exc_spec:
        checks.validate_inputs(spec, (mgf, fa), {})
    assert unwrap_body(str(exc_spec.value), "demo-b4") == "bad spec ext: .mgf"

    with pytest.raises(InputError) as exc_fa:
        checks.validate_inputs(spec, (pbf, txt), {})
    assert unwrap_body(str(exc_fa.value), "demo-b4") == "bad fasta ext: .txt"

    with pytest.raises(InputError) as exc_feat:
        checks.validate_inputs(spec, (pbf, fa, jsn), {})
    assert unwrap_body(str(exc_feat.value), "demo-b4") == "bad feature ext: .json"

    # after_slots: true ensures database's fasta.header runs before reject_unmatched.
    with pytest.raises(InputError, match="does not look like FASTA"):
        checks.validate_inputs(spec, (pbf, bad_fa, jsn), {})


@pytest.mark.parametrize(
    ("reject_cfg", "match"),
    [
        ({"after_slots": True, "unknown_flag": 1}, "unknown_flag"),
        ({"cases": [{"when": {"missing_input": "ghost_role"}, "message": "bad"}]}, "ghost_role"),
        ({"cases": [{"when": {"missing_input": "spectra"}, "message": "bad {ghost_ph}"}]}, "ghost_ph"),
    ],
)
def test_reject_unmatched_invalid_cases_rejected_at_load_time(
    tmp_path: Path,
    reject_cfg: dict[str, Any],
    match: str,
) -> None:
    """Invalid reject_unmatched keys, unknown missing_input targets, and bad templates fail closed."""
    with pytest.raises(ToolpackError, match=match):
        load_synth(
            tmp_path,
            tool_id="demo-b4-bad",
            inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "required": False}],
            extra={"input_rules": {"reject_unmatched": reject_cfg}},
        )


# ── B5: match_extensions (validation-only, never emitted to legacy specs) ────


def test_match_extensions_used_for_validation_without_leaking_to_spec(tmp_path: Path) -> None:
    """match_extensions widens bind_inputs and reject_unmatched while keeping ToolSpec.inputs unchanged."""
    from topdown_agent.service import input_rules

    spec = load_synth(
        tmp_path / "pack-b5",
        tool_id="demo-b5",
        inputs=[
            {
                "role": "database",
                "type": "fasta",
                "extensions": [".fasta"],
                "match_extensions": [".fa", ".fas"],
                "exists": "none",
            },
            {
                "role": "library",
                "type": "file",
                "extensions": [],
                "match_extensions": [".tsv"],
                "name_contains": ["library"],
                "match_all": True,
                "required": False,
                "exists": "none",
            },
        ],
        extra={"input_rules": {"reject_unmatched": {"message": "rejected: {name}"}}},
    )
    by_role = {slot.role: slot for slot in spec.inputs}
    assert by_role["database"].extensions == (".fasta",)
    assert by_role["library"].extensions == ()

    fa, fas, fasta = tmp_path / "db.fa", tmp_path / "db.fas", tmp_path / "db.fasta"
    lib, notes, txt = tmp_path / "my_library.tsv", tmp_path / "notes.tsv", tmp_path / "bad.txt"

    bound = input_rules.bind_inputs(spec, (fa, lib))
    assert bound == {"database": (fa,), "library": (lib,)}
    checks.validate_inputs(spec, (fa, lib), {})
    checks.validate_inputs(spec, (fas,), {})
    checks.validate_inputs(spec, (fasta,), {})

    with pytest.raises(InputError) as exc_notes:
        checks.validate_inputs(spec, (fasta, notes), {})
    assert unwrap_body(str(exc_notes.value), "demo-b5") == "rejected: notes.tsv"

    with pytest.raises(InputError) as exc_txt:
        checks.validate_inputs(spec, (txt,), {})
    assert unwrap_body(str(exc_txt.value), "demo-b5") == "rejected: bad.txt"


@pytest.mark.parametrize("bad_exts", [[], [""]])
def test_match_extensions_rejects_empty_list_or_string(tmp_path: Path, bad_exts: list[str]) -> None:
    """match_extensions rejects empty lists and empty strings at load time."""
    with pytest.raises(ToolpackError, match="match_extensions"):
        load_synth(
            tmp_path,
            tool_id="demo-b5-bad",
            inputs=[{"role": "database", "type": "fasta", "extensions": [".fasta"], "match_extensions": bad_exts}],
        )


# ── B6: checks[].when, {files} aggregation, mzml.ion_mobility ────────────────


def test_slot_check_when_condition_selects_message(tmp_path: Path) -> None:
    """inputs[].checks[] honors optional when predicates on effective parameters."""
    spec = load_synth(
        tmp_path / "pack-b6-when",
        tool_id="demo-b6-when",
        inputs=[
            {
                "role": "database",
                "type": "fasta",
                "extensions": [".fasta"],
                "checks": [
                    {
                        "id": "fasta.no_decoys",
                        "when": {"add_contam": True},
                        "message": "decoys in {name} (contam note)",
                    },
                    {
                        "id": "fasta.no_decoys",
                        "when": {"add_contam": False},
                        "message": "decoys in {name} (plain)",
                    },
                ],
            },
        ],
        params=[{"name": "add_contam", "type": "bool", "default": True, "core": True}],
    )
    decoy = tmp_path / "decoy.fasta"
    decoy.write_text(">sp|P1\nACDE\n>rev_sp|P1\nEDCA\n", encoding="utf-8")
    clean = tmp_path / "clean.fasta"
    clean.write_text(">sp|P1\nACDE\n", encoding="utf-8")

    checks.validate_inputs(spec, (clean,), {})
    with pytest.raises(InputError) as exc_true:
        checks.validate_inputs(spec, (decoy,), {})
    assert unwrap_body(str(exc_true.value), "demo-b6-when") == "decoys in decoy.fasta (contam note)"

    with pytest.raises(InputError) as exc_false:
        checks.validate_inputs(spec, (decoy,), {"add_contam": False})
    assert unwrap_body(str(exc_false.value), "demo-b6-when") == "decoys in decoy.fasta (plain)"


def test_slot_check_mzml_ion_mobility_and_files_truncation(tmp_path: Path) -> None:
    """mzml.ion_mobility aggregates failing mzML basenames into a truncated {files} list."""
    from topdown_agent.service import input_rules

    assert "mzml.ion_mobility" in input_rules.CONTENT_CHECKS
    spec = load_synth(
        tmp_path / "pack-b6-im",
        tool_id="demo-b6-im",
        inputs=[
            {
                "role": "spectra",
                "type": "mzml",
                "extensions": [".mzML", ".mzXML"],
                "multiple": True,
                "checks": [
                    {
                        "id": "mzml.ion_mobility",
                        "when": {"ionmobility": True},
                        "message": "no ion mobility in: {files}",
                    },
                ],
            },
        ],
        params=[{"name": "ionmobility", "type": "bool", "default": False, "core": True}],
    )
    plain_xml = '<mzML><spectrum index="0"><cvParam name="ms level" value="1"/></spectrum></mzML>'
    im_xml = '<mzML><spectrum index="0"><cvParam name="inverse reduced ion mobility" value="1.0"/></spectrum></mzML>'

    im_file = tmp_path / "with_im.mzML"
    im_file.write_text(im_xml, encoding="utf-8")
    mzxml = tmp_path / "plain.mzXML"
    mzxml.write_text("<mzXML/>", encoding="utf-8")
    no_spec = tmp_path / "header_only.mzML"
    no_spec.write_text("<mzML/>", encoding="utf-8")

    plain_files = []
    for idx in range(7):
        f = tmp_path / f"f{idx}.mzML"
        f.write_text(plain_xml, encoding="utf-8")
        plain_files.append(f)

    # Disabled when ionmobility=False; passes with IM, non-mzML, or header-only mzML when True.
    checks.validate_inputs(spec, (plain_files[0], plain_files[1]), {"ionmobility": False})
    checks.validate_inputs(spec, (im_file, mzxml, no_spec), {"ionmobility": True})

    with pytest.raises(InputError) as exc_two:
        checks.validate_inputs(spec, (plain_files[0], im_file, plain_files[1]), {"ionmobility": True})
    assert unwrap_body(str(exc_two.value), "demo-b6-im") == "no ion mobility in: f0.mzML, f1.mzML"

    with pytest.raises(InputError) as exc_many:
        checks.validate_inputs(spec, tuple(plain_files), {"ionmobility": True})
    assert unwrap_body(str(exc_many.value), "demo-b6-im") == (
        "no ion mobility in: f0.mzML, f1.mzML, f2.mzML, f3.mzML, f4.mzML and 2 more"
    )


def test_slot_check_when_undeclared_param_rejected_at_load_time(tmp_path: Path) -> None:
    """inputs[].checks[].when referencing an undeclared param fails closed at load time."""
    with pytest.raises(ToolpackError, match="ghost_param"):
        load_synth(
            tmp_path / "pack-b6-bad",
            tool_id="demo-b6-bad",
            inputs=[
                {
                    "role": "database",
                    "type": "fasta",
                    "extensions": [".fasta"],
                    "checks": [{"id": "fasta.header", "when": {"ghost_param": True}}],
                },
            ],
        )


def test_slot_check_when_on_non_content_check_rejected_at_load_time(tmp_path: Path) -> None:
    """A when on a check the content registry does not evaluate fails closed instead of being ignored."""
    with pytest.raises(ToolpackError, match="only content checks"):
        load_synth(
            tmp_path,
            tool_id="demo-b6-legacy",
            inputs=[
                {
                    "role": "spectra",
                    "type": "mzml",
                    "extensions": [".mzML"],
                    "checks": [{"id": "mzml.integrity", "when": {"threads": 1}}],
                },
            ],
        )


# ── B7: path_params and top-level exists ─────────────────────────────────────


def _path_param_spec(tmp_path: Path, **rule: Any) -> Any:
    entry = {"param": "annotation", "mode": "file", "base": "workspace", **rule}
    return load_synth(
        tmp_path / "pack-b7",
        tool_id="demo-b7",
        inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "exists": "none"}],
        params=[
            {"name": "annotation", "type": "str", "default": "", "core": True},
            {"name": "isobaric", "type": "bool", "default": False, "core": True},
        ],
        extra={"input_rules": {"path_params": [entry]}},
    )


def test_path_params_resolve_relative_values_against_workspace(tmp_path: Path) -> None:
    """A workspace-based path param resolves relative values under _workspace_root and keeps custom wording."""
    spec = _path_param_spec(
        tmp_path,
        when={"isobaric": True},
        error_type="input",
        message="annotation does not exist: {path} (value {value})",
    )
    ws = tmp_path / "ws"
    (ws / "meta").mkdir(parents=True)
    (ws / "meta" / "annot.txt").write_text("a b\n", encoding="utf-8")
    spectra = (tmp_path / "a.mzML",)
    base = {"isobaric": True, "_workspace_root": str(ws)}

    checks.validate_inputs(spec, spectra, {**base, "annotation": "meta/annot.txt"})
    checks.validate_inputs(spec, spectra, {**base, "annotation": str(ws / "meta" / "annot.txt")})
    checks.validate_inputs(spec, spectra, {"isobaric": False, "annotation": "nope.txt"})
    checks.validate_inputs(spec, spectra, {**base, "annotation": ""})

    with pytest.raises(InputError) as exc_rel:
        checks.validate_inputs(spec, spectra, {**base, "annotation": "meta/missing.txt"})
    assert unwrap_body(str(exc_rel.value), "demo-b7") == (
        f"annotation does not exist: {ws / 'meta' / 'missing.txt'} (value meta/missing.txt)"
    )

    absent = ws / "absent.txt"
    with pytest.raises(InputError) as exc_abs:
        checks.validate_inputs(spec, spectra, {**base, "annotation": str(absent)})
    assert unwrap_body(str(exc_abs.value), "demo-b7") == f"annotation does not exist: {absent} (value {absent})"

    with pytest.raises(InputError) as exc_dir:
        checks.validate_inputs(spec, spectra, {**base, "annotation": "meta"})
    assert "annotation does not exist" in str(exc_dir.value)


def test_path_params_default_to_param_error_with_detail(tmp_path: Path) -> None:
    """Without error_type or message a path param refusal is a ParamError carrying the existence detail."""
    spec = _path_param_spec(tmp_path, base="absolute", mode="dir")
    target = tmp_path / "plain.txt"
    target.write_text("x", encoding="utf-8")
    with pytest.raises(ParamError) as exc_info:
        checks.validate_inputs(spec, (tmp_path / "a.mzML",), {"annotation": str(target)})
    assert unwrap_body(str(exc_info.value), "demo-b7") == f"annotation: {target} is not a directory"


@pytest.mark.parametrize(
    ("rule", "needle"),
    [
        ({"param": "ghost"}, "ghost"),
        ({"param": "annotation", "when": {"ghost_flag": True}}, "ghost_flag"),
        ({"param": "annotation", "message": "bad {unknown_field}"}, "unknown_field"),
        ({"param": "annotation", "mode": "symlink"}, "symlink"),
    ],
)
def test_path_params_invalid_declarations_rejected_at_load_time(
    tmp_path: Path, rule: dict[str, Any], needle: str,
) -> None:
    """path_params entries referencing undeclared params or bad templates fail closed at load time."""
    with pytest.raises(ToolpackError, match=needle):
        load_synth(
            tmp_path,
            tool_id="demo-b7-bad",
            inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
            params=[{"name": "annotation", "type": "str", "default": "", "core": True}],
            extra={"input_rules": {"path_params": [rule]}},
        )


def test_top_level_exists_checks_every_input_in_order(tmp_path: Path) -> None:
    """input_rules.exists applies to every input that its slot does not override, in input order."""
    spec = load_synth(
        tmp_path / "pack-b7-exists",
        tool_id="demo-b7-exists",
        inputs=[
            {"role": "spectra", "type": "mzml", "extensions": [".mzML"], "multiple": True},
            {"role": "psm", "type": "tsv", "extensions": [".tsv"], "exists": "none", "required": False},
        ],
        extra={"input_rules": {"exists": {"mode": "file", "message": "input does not exist: {path}"}}},
    )
    good = tmp_path / "good.mzML"
    good.write_text("<mzML/>", encoding="utf-8")
    ghost_mz, ghost_tsv = tmp_path / "ghost.mzML", tmp_path / "ghost.tsv"

    checks.validate_inputs(spec, (good, ghost_tsv), {})
    with pytest.raises(InputError) as exc_info:
        checks.validate_inputs(spec, (good, ghost_mz), {})
    assert unwrap_body(str(exc_info.value), "demo-b7-exists") == f"input does not exist: {ghost_mz}"


# ── B8: sibling_files and per-param ptm_params wording ───────────────────────


def _sibling_spec(tmp_path: Path) -> Any:
    return load_synth(
        tmp_path / "pack-b8",
        tool_id="demo-b8",
        inputs=[
            {"role": "spectra", "type": "msalign", "extensions": [".msalign"]},
            {"role": "feature", "type": "feature", "extensions": [".feature"], "required": False},
        ],
        params=[{"name": "skip_feature", "type": "bool", "default": False, "core": True}],
        extra={
            "input_rules": {
                "sibling_files": [
                    {
                        "from_role": "spectra",
                        "suffix": ".feature",
                        "or_role": "feature",
                        "when": {"skip_feature": False},
                        "unless_head_contains": "#generated-by-other",
                        "message": "feature file expected next to {from_name}: {path}",
                    },
                ],
            },
        },
    )


def test_sibling_files_require_derived_sibling_unless_satisfied(tmp_path: Path) -> None:
    """sibling_files demands <stem><suffix> beside each from_role input unless or_role, when or head marker waive it."""
    spec = _sibling_spec(tmp_path)
    ms = tmp_path / "run_ms2.msalign"
    ms.write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")
    sibling = tmp_path / "run_ms2.feature"

    with pytest.raises(InputError) as exc_info:
        checks.validate_inputs(spec, (ms,), {})
    assert unwrap_body(str(exc_info.value), "demo-b8") == f"feature file expected next to run_ms2.msalign: {sibling}"

    checks.validate_inputs(spec, (ms,), {"skip_feature": True})
    explicit = tmp_path / "other.feature"
    explicit.write_text("x", encoding="utf-8")
    checks.validate_inputs(spec, (ms, explicit), {})

    marked = tmp_path / "marked.msalign"
    marked.write_text("#generated-by-other msalign\nBEGIN IONS\nEND IONS\n", encoding="utf-8")
    checks.validate_inputs(spec, (marked,), {})

    sibling.write_text("x", encoding="utf-8")
    checks.validate_inputs(spec, (ms,), {})


@pytest.mark.parametrize(
    ("entry", "needle"),
    [
        ({"from_role": "ghost", "suffix": ".feature"}, "ghost"),
        ({"from_role": "spectra", "suffix": ".feature", "or_role": "phantom"}, "phantom"),
        ({"from_role": "spectra", "suffix": "/../x"}, "suffix"),
        ({"from_role": "spectra", "suffix": ".f", "when": {"ghost_flag": True}}, "ghost_flag"),
        ({"from_role": "spectra", "suffix": ".f", "message": "{nope}"}, "nope"),
    ],
)
def test_sibling_files_invalid_declarations_rejected_at_load_time(
    tmp_path: Path, entry: dict[str, Any], needle: str,
) -> None:
    """sibling_files entries naming undeclared roles/params, unsafe suffixes or bad templates fail closed."""
    with pytest.raises(ToolpackError, match=needle):
        load_synth(
            tmp_path,
            tool_id="demo-b8-bad",
            inputs=[{"role": "spectra", "type": "msalign", "extensions": [".msalign"]}],
            extra={"input_rules": {"sibling_files": [entry]}},
        )


def test_ptm_params_list_applies_per_param_wording(tmp_path: Path) -> None:
    """ptm_params as a list gives each parameter group its own missing and format wording."""
    spec = load_synth(
        tmp_path / "pack-b8-ptm",
        tool_id="demo-b8-ptm",
        inputs=[{"role": "spectra", "type": "msalign", "extensions": [".msalign"], "exists": "none"}],
        params=[
            {"name": "fixed_mod", "type": "str", "default": "", "core": True, "named_values": ["C57"]},
            {"name": "var_mod", "type": "str", "default": "", "core": True},
        ],
        extra={
            "input_rules": {
                "ptm_params": [
                    {"params": ["fixed_mod"], "missing_message": "fixed_mod must be C57 or a file, got {value}"},
                    {
                        "params": ["var_mod"],
                        "missing_message": "{param} not found: {value}",
                        "message": "{param}: {detail}",
                    },
                ],
            },
        },
    )
    spectra = (tmp_path / "a.msalign",)
    checks.validate_inputs(spec, spectra, {"fixed_mod": "C57"})

    with pytest.raises(ParamError) as exc_fixed:
        checks.validate_inputs(spec, spectra, {"fixed_mod": "none"})
    assert unwrap_body(str(exc_fixed.value), "demo-b8-ptm") == "fixed_mod must be C57 or a file, got none"

    with pytest.raises(ParamError) as exc_var:
        checks.validate_inputs(spec, spectra, {"var_mod": "gone.txt"})
    assert unwrap_body(str(exc_var.value), "demo-b8-ptm") == "var_mod not found: gone.txt"

    bad = tmp_path / "bad_mod.txt"
    bad.write_text("not,a,ptm\n", encoding="utf-8")
    with pytest.raises(ParamError) as exc_fmt:
        checks.validate_inputs(spec, spectra, {"var_mod": str(bad)})
    assert unwrap_body(str(exc_fmt.value), "demo-b8-ptm").startswith("var_mod: ")
