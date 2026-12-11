"""Unit tests for MA + MC declarative input_rules vocabulary (B1, B2/MC, B3, B4, B9)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.service.packs.test_input_rules import load_synth, unwrap_body
from topdown_agent.service import checks, input_rules, input_rules_checks
from topdown_agent.service.models import InputError
from topdown_agent.service.toolpacks import ToolpackError

# ── B1: validation-only name/suffix selectors on slots & groups[] ────────────


def test_b1_slot_match_selectors_validate_without_leaking_to_spec(tmp_path: Path) -> None:
    """Slot names / name_contains / case_sensitive stay out of ToolSpec.inputs."""
    spec = load_synth(
        tmp_path / "pack-b1-slot",
        tool_id="demo-b1-slot",
        inputs=[
            {"role": "spectra", "type": "mzml", "extensions": [".mzML"], "required": False, "exists": "none"},
            {
                "role": "library",
                "type": "tsv",
                "extensions": [],
                "match_extensions": [".tsv"],
                "name_contains": ["library"],
                "match_all": True,
                "required": False,
                "exists": "none",
            },
            {
                "role": "exact_tsv",
                "type": "tsv",
                "extensions": [".tsv"],
                "names": ["anchor.tsv"],
                "case_sensitive": True,
                "match_all": True,
                "required": False,
                "exists": "none",
            },
        ],
        extra={
            "input_rules": {
                "count": {"min": 1, "message": "demo-b1-slot requires at least one input"},
                "reject_unmatched": {
                    "message": "demo-b1-slot inputs must be .mzML, library*.tsv or anchor.tsv (got {name})",
                },
            },
        },
    )

    by_role = {slot.role: slot for slot in spec.inputs}
    assert by_role["library"].extensions == ()
    assert by_role["exact_tsv"].extensions == (".tsv",)
    for slot in spec.inputs:
        assert not hasattr(slot, "names")
        assert not hasattr(slot, "name_contains")
        assert not hasattr(slot, "case_sensitive")

    mz = tmp_path / "s1.mzML"
    lib = tmp_path / "My_Library_v1.tsv"
    anchor = tmp_path / "anchor.tsv"
    wrong_case_ext = tmp_path / "anchor.TSV"
    other_tsv = tmp_path / "psm.tsv"

    bound = input_rules.bind_inputs(spec, (mz, lib, anchor))
    assert bound["spectra"] == (mz,)
    assert bound["library"] == (lib,)
    assert bound["exact_tsv"] == (anchor,)
    checks.validate_inputs(spec, (mz, lib, anchor), {})

    with pytest.raises(InputError) as exc_other:
        checks.validate_inputs(spec, (mz, other_tsv), {})
    assert unwrap_body(str(exc_other.value), "demo-b1-slot") == (
        "demo-b1-slot inputs must be .mzML, library*.tsv or anchor.tsv (got psm.tsv)"
    )

    with pytest.raises(InputError) as exc_case:
        checks.validate_inputs(spec, (mz, wrong_case_ext), {})
    assert unwrap_body(str(exc_case.value), "demo-b1-slot") == (
        "demo-b1-slot inputs must be .mzML, library*.tsv or anchor.tsv (got anchor.TSV)"
    )


def test_b1_group_selectors_narrow_shared_slot_without_changing_binding(tmp_path: Path) -> None:
    """groups[] selectors (names, name_contains, case_sensitive, exclude_names) narrow counts."""
    spec = load_synth(
        tmp_path / "pack-b1-group",
        tool_id="demo-b1-group",
        inputs=[
            {"role": "tables", "type": "tsv", "extensions": [".tsv"], "multiple": True, "exists": "none"},
            {"role": "spectra", "type": "mzml", "extensions": [".mzML"], "multiple": True, "exists": "none"},
        ],
        extra={
            "input_rules": {
                "groups": [
                    {
                        "id": "psm",
                        "roles": ["tables"],
                        "names": ["psm.tsv"],
                        "count": {"min": 1},
                        "message": "demo-b1-group requires psm.tsv + at least one mzML",
                    },
                    {
                        "id": "target",
                        "roles": ["tables"],
                        "name_contains": ["target_psms"],
                        "match_extensions": [".tsv"],
                        "case_sensitive": True,
                        "count": {"min": 1},
                        "message": "missing lowercase target_psms .tsv in {all_names}",
                    },
                    {
                        "id": "perrun",
                        "roles": ["tables"],
                        "exclude_names": ["psm.tsv", "peptide.tsv"],
                        "count": {"min": 1},
                        "message": "missing non-report tsv",
                    },
                    {
                        "roles": ["spectra"],
                        "count": {"min": 1},
                        "message": "demo-b1-group requires psm.tsv + at least one mzML",
                    },
                ],
            },
        },
    )
    mz = tmp_path / "a.mzML"
    psm = tmp_path / "psm.tsv"
    pep = tmp_path / "peptide.tsv"
    target_ok = tmp_path / "r1_target_psms.tsv"
    target_bad_case = tmp_path / "r1_target_psms.TSV"

    # Binding still delivers all .tsv files into the shared slot.
    bound = input_rules.bind_inputs(spec, (mz, psm, pep, target_ok))
    assert bound["tables"] == (psm, pep, target_ok)
    checks.validate_inputs(spec, (mz, psm, pep, target_ok), {})

    # peptide.tsv alone does not satisfy names: ["psm.tsv"].
    with pytest.raises(InputError) as exc_no_psm:
        checks.validate_inputs(spec, (mz, pep, target_ok), {})
    assert unwrap_body(str(exc_no_psm.value), "demo-b1-group") == (
        "demo-b1-group requires psm.tsv + at least one mzML"
    )

    # Uppercase .TSV fails case_sensitive: true on the target group.
    with pytest.raises(InputError) as exc_case:
        checks.validate_inputs(spec, (mz, psm, target_bad_case), {})
    assert unwrap_body(str(exc_case.value), "demo-b1-group") == (
        "missing lowercase target_psms .tsv in ['a.mzML', 'psm.tsv', 'r1_target_psms.TSV']"
    )


@pytest.mark.parametrize(
    ("inputs_cfg", "extra_cfg", "match_text"),
    [
        (
            [{"role": "tables", "type": "tsv", "extensions": [".tsv"], "names": []}],
            {},
            "names",
        ),
        (
            [{"role": "tables", "type": "tsv", "extensions": [".tsv"], "names": [""]}],
            {},
            "names",
        ),
        (
            [{"role": "tables", "type": "tsv", "extensions": [".tsv"], "name_contains": [""]}],
            {},
            "name_contains",
        ),
        (
            [{"role": "tables", "type": "tsv", "extensions": [".tsv"], "exclude_names": [""]}],
            {},
            "exclude_names",
        ),
        (
            [{"role": "tables", "type": "tsv", "extensions": [".tsv"], "match_names": ["psm.tsv"]}],
            {},
            "match_names",
        ),
        (
            [{"role": "tables", "type": "tsv", "extensions": [".tsv"], "match_name_contains": ["psm"]}],
            {},
            "match_name_contains",
        ),
        (
            [{"role": "tables", "type": "tsv", "extensions": [".tsv"], "case_sensitive_suffix": True}],
            {},
            "case_sensitive_suffix",
        ),
        (
            [{"role": "tables", "type": "tsv", "extensions": [".tsv"]}],
            {
                "input_rules": {
                    "groups": [
                        {
                            "roles": ["tables"],
                            "names": [""],
                            "count": {"min": 1},
                        },
                    ],
                },
            },
            "names",
        ),
        (
            [{"role": "tables", "type": "tsv", "extensions": [".tsv"]}],
            {
                "input_rules": {
                    "groups": [
                        {
                            "roles": ["tables"],
                            "match_names": ["psm.tsv"],
                            "count": {"min": 1},
                        },
                    ],
                },
            },
            "match_names",
        ),
        (
            [{"role": "tables", "type": "tsv", "extensions": [".tsv"]}],
            {
                "input_rules": {
                    "groups": [
                        {
                            "roles": ["tables"],
                            "case_sensitive": True,
                            "count": {"min": 1},
                        },
                    ],
                },
            },
            "case_sensitive",
        ),
    ],
)
def test_b1_red_invalid_selector_declarations_fail_closed(
    tmp_path: Path,
    inputs_cfg: list[dict[str, Any]],
    extra_cfg: dict[str, Any],
    match_text: str,
) -> None:
    """Invalid B1 selector declarations are rejected at pack load time (T-5 red test)."""
    with pytest.raises(ToolpackError, match=match_text):
        load_synth(tmp_path, tool_id="demo-b1-bad", inputs=inputs_cfg, extra=extra_cfg)


# ── B3: per-input first-failure order (generalizing after_slots) ─────────────


def test_b3_per_input_order_interleaves_unmatched_exists_and_checks(tmp_path: Path) -> None:
    """order: per_input reports the first failing input across reject_unmatched, exists, and content checks."""
    spec = load_synth(
        tmp_path / "pack-b3",
        tool_id="demo-b3",
        inputs=[
            {
                "role": "psms",
                "type": "pepxml",
                "extensions": [".pep.xml"],
                "required": False,
                "multiple": True,
                "exists": {"mode": "path", "message": "pepXML does not exist: {path}"},
                "allow_empty": True,
                "checks": [
                    {
                        "id": "pepxml.closed",
                        "message": (
                            "pepXML missing closing tag </msms_pipeline_analysis> "
                            "(empty or truncated input): {path}"
                        ),
                    },
                ],
            },
        ],
        extra={
            "input_rules": {
                "order": "per_input",
                "count": {"min": 1, "message": "demo-b3 requires at least one .pep.xml input"},
                "reject_unmatched": {"message": "demo-b3 inputs must be .pep.xml, got {name}"},
            },
        },
    )

    good = tmp_path / "good.pep.xml"
    good.write_text("<msms_pipeline_analysis></msms_pipeline_analysis>\n", encoding="utf-8")
    unclosed = tmp_path / "unclosed.pep.xml"
    unclosed.write_text("<msms_pipeline_analysis>\n", encoding="utf-8")
    missing = tmp_path / "missing.pep.xml"
    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("hi\n", encoding="utf-8")

    checks.validate_inputs(spec, (good,), {})

    # Empty input hits top-level count before per-input loop.
    with pytest.raises(InputError) as exc_empty:
        checks.validate_inputs(spec, (), {})
    assert unwrap_body(str(exc_empty.value), "demo-b3") == "demo-b3 requires at least one .pep.xml input"

    # Unmatched first → reject_unmatched wins over later missing/unclosed files.
    with pytest.raises(InputError) as exc_unmatched_first:
        checks.validate_inputs(spec, (bad_ext, missing, unclosed), {})
    assert unwrap_body(str(exc_unmatched_first.value), "demo-b3") == "demo-b3 inputs must be .pep.xml, got notes.txt"

    # Missing first → exists wins over later unmatched/unclosed files.
    with pytest.raises(InputError) as exc_missing_first:
        checks.validate_inputs(spec, (missing, bad_ext, unclosed), {})
    assert unwrap_body(str(exc_missing_first.value), "demo-b3") == f"pepXML does not exist: {missing}"

    # Unclosed first → content check wins over later missing/unmatched files.
    with pytest.raises(InputError) as exc_unclosed_first:
        checks.validate_inputs(spec, (unclosed, missing, bad_ext), {})
    assert unwrap_body(str(exc_unclosed_first.value), "demo-b3") == (
        f"pepXML missing closing tag </msms_pipeline_analysis> (empty or truncated input): {unclosed}"
    )

    # Good first, bad second → reports second input's refusal.
    with pytest.raises(InputError) as exc_second:
        checks.validate_inputs(spec, (good, bad_ext), {})
    assert unwrap_body(str(exc_second.value), "demo-b3") == "demo-b3 inputs must be .pep.xml, got notes.txt"


def test_b3_per_input_generalizes_after_slots_for_required_slot(tmp_path: Path) -> None:
    """In per_input order, reject_unmatched runs before slot cardinality; matched-only missing slot still fails."""
    spec = load_synth(
        tmp_path / "pack-b3-after",
        tool_id="demo-b3-after",
        inputs=[
            {
                "role": "psms",
                "type": "pepxml",
                "extensions": [".pep.xml"],
                "count": {"min": 1, "message": "need >=1 pepxml, got {count}"},
                "exists": {"mode": "path", "message": "missing pepxml: {name}"},
            },
            {
                "role": "spectra",
                "type": "mzml",
                "extensions": [".mzML"],
                "required": False,
                "exists": {"mode": "path", "message": "missing mzml: {name}"},
            },
        ],
        extra={
            "input_rules": {
                "order": "per_input",
                "reject_unmatched": {"message": "extra must be mzML, got {name}"},
            },
        },
    )
    good = tmp_path / "a.pep.xml"
    good.write_text("<x/>", encoding="utf-8")
    good_mz = tmp_path / "a.mzML"
    good_mz.write_text("<mzML/>", encoding="utf-8")
    extra = tmp_path / "notes.txt"
    extra.write_text("x", encoding="utf-8")
    missing_mz = tmp_path / "gone.mzML"

    # Unmatched file reports reject_unmatched in input order before slot cardinality.
    with pytest.raises(InputError) as exc_unmatched:
        checks.validate_inputs(spec, (extra,), {})
    assert unwrap_body(str(exc_unmatched.value), "demo-b3-after") == "extra must be mzML, got notes.txt"

    # Matched-only inputs missing the required psms slot still report slot cardinality.
    with pytest.raises(InputError) as exc_no_psm:
        checks.validate_inputs(spec, (good_mz,), {})
    assert unwrap_body(str(exc_no_psm.value), "demo-b3-after") == "need >=1 pepxml, got 0"

    # When psms is present, per-input order decides between missing mzml and unmatched extra.
    with pytest.raises(InputError) as exc_extra_first:
        checks.validate_inputs(spec, (good, extra, missing_mz), {})
    assert unwrap_body(str(exc_extra_first.value), "demo-b3-after") == "extra must be mzML, got notes.txt"

    with pytest.raises(InputError) as exc_missing_first:
        checks.validate_inputs(spec, (good, missing_mz, extra), {})
    assert unwrap_body(str(exc_missing_first.value), "demo-b3-after") == "missing mzml: gone.mzML"


def test_b3_default_by_slot_preserves_existing_order(tmp_path: Path) -> None:
    """Packs not opting into order: per_input keep existing by_slot evaluation order."""
    spec = load_synth(
        tmp_path / "pack-b3-default",
        tool_id="demo-b3-default",
        inputs=[
            {
                "role": "spectra",
                "type": "mzml",
                "extensions": [".mzML"],
                "required": False,
                "exists": {"mode": "path", "message": "missing: {name}"},
            },
        ],
        extra={
            "input_rules": {
                "count": {"min": 1, "message": "need input"},
                "reject_unmatched": {"message": "bad ext: {name}"},
            },
        },
    )
    missing = tmp_path / "missing.mzML"
    bad_ext = tmp_path / "bad.txt"
    bad_ext.write_text("x", encoding="utf-8")

    # In default by_slot order, top-level reject_unmatched still runs before slot exists.
    with pytest.raises(InputError) as exc_info:
        checks.validate_inputs(spec, (missing, bad_ext), {})
    assert unwrap_body(str(exc_info.value), "demo-b3-default") == "bad ext: bad.txt"


@pytest.mark.parametrize(
    ("extra_rules", "match_text"),
    [
        ({"order": "per_input", "collect": True}, "collect"),
        ({"order": "per_input", "reject_unmatched": {"after_slots": True, "message": "bad {name}"}}, "after_slots"),
        ({"order": "invalid_mode"}, "order"),
    ],
)
def test_b3_red_conflicting_or_unknown_order_fails_closed(
    tmp_path: Path,
    extra_rules: dict[str, Any],
    match_text: str,
) -> None:
    """Conflicting order/collect/after_slots or unknown order values fail at load time (T-5 red test)."""
    with pytest.raises(ToolpackError, match=match_text):
        load_synth(
            tmp_path,
            tool_id="demo-b3-bad",
            inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "required": False}],
            extra={"input_rules": {"count": {"min": 1}, **extra_rules}},
        )


# ── B4: exists separate messages for missing vs wrong kind ───────────────────


def test_b4_exists_missing_vs_wrong_kind_messages(tmp_path: Path) -> None:
    """exists distinguishes missing_message from wrong_kind_message (and falls back to message on empty)."""
    spec = load_synth(
        tmp_path / "pack-b4",
        tool_id="demo-b4",
        inputs=[
            {
                "role": "spectra",
                "type": "bruker_d",
                "extensions": [".d"],
                "required": False,
                "exists": {
                    "mode": "dir",
                    "missing_message": ".d directory does not exist: {path}",
                    "wrong_kind_message": ".d must be a directory (native format), got {path}",
                    "message": ".d directory problem: {detail}",
                },
                "allow_empty": False,
            },
        ],
        extra={
            "input_rules": {
                "order": "per_input",
                "count": {"exact": 1, "message": "demo-b4 takes exactly 1 .d input, got {count}"},
                "reject_unmatched": {"message": "demo-b4 input must be .d directory, got {name}"},
            },
        },
    )

    ghost = tmp_path / "ghost.d"
    file_d = tmp_path / "x.d"
    file_d.write_text("not a dir", encoding="utf-8")
    empty_d = tmp_path / "empty.d"
    empty_d.mkdir()
    good_d = tmp_path / "good.d"
    good_d.mkdir()
    (good_d / "analysis.tdf").write_bytes(b"data")

    checks.validate_inputs(spec, (good_d,), {})

    with pytest.raises(InputError) as exc_missing:
        checks.validate_inputs(spec, (ghost,), {})
    assert unwrap_body(str(exc_missing.value), "demo-b4") == f".d directory does not exist: {ghost}"

    with pytest.raises(InputError) as exc_file:
        checks.validate_inputs(spec, (file_d,), {})
    assert unwrap_body(str(exc_file.value), "demo-b4") == f".d must be a directory (native format), got {file_d}"

    with pytest.raises(InputError) as exc_empty:
        checks.validate_inputs(spec, (empty_d,), {})
    assert unwrap_body(str(exc_empty.value), "demo-b4") == f".d directory problem: {empty_d} is empty"


def test_b4_top_level_exists_file_missing_vs_wrong_kind(tmp_path: Path) -> None:
    """Top-level input_rules.exists also dispatches missing_message vs wrong_kind_message for mode: file."""
    spec = load_synth(
        tmp_path / "pack-b4-top",
        tool_id="demo-b4-top",
        inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "allow_empty": True}],
        extra={
            "input_rules": {
                "exists": {
                    "mode": "file",
                    "missing_message": "missing file: {path}",
                    "wrong_kind_message": "expected regular file, got dir: {path}",
                },
            },
        },
    )
    missing = tmp_path / "gone.mzML"
    as_dir = tmp_path / "folder.mzML"
    as_dir.mkdir()

    with pytest.raises(InputError) as exc_missing:
        checks.validate_inputs(spec, (missing,), {})
    assert unwrap_body(str(exc_missing.value), "demo-b4-top") == f"missing file: {missing}"

    with pytest.raises(InputError) as exc_dir:
        checks.validate_inputs(spec, (as_dir,), {})
    assert unwrap_body(str(exc_dir.value), "demo-b4-top") == f"expected regular file, got dir: {as_dir}"


@pytest.mark.parametrize(
    ("exists_cfg", "match_text"),
    [
        ({"mode": "dir", "missing_message": "bad {bogus}"}, "bogus"),
        ({"mode": "dir", "wrong_kind_message": "bad {bogus}"}, "bogus"),
        ({"mode": "path", "wrong_kind_message": "never fires"}, "wrong_kind_message"),
        ({"mode": "none", "missing_message": "never fires"}, "missing_message"),
    ],
)
def test_b4_red_invalid_exists_messages_fail_closed(
    tmp_path: Path,
    exists_cfg: dict[str, Any],
    match_text: str,
) -> None:
    """Invalid exists missing_message/wrong_kind_message declarations fail at load time (T-5 red test)."""
    with pytest.raises(ToolpackError, match=match_text):
        load_synth(
            tmp_path,
            tool_id="demo-b4-bad",
            inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "exists": exists_cfg}],
        )


# ── B9: label, {missing_labels}, {received} placeholders ─────────────────────


def test_b9_group_label_and_missing_labels_placeholder(tmp_path: Path) -> None:
    """groups[].label populates {missing_labels} in declaration order without duplicating grouped slots."""
    msg = "demo-b9 requires {missing_labels} among inputs, got {all_names}"
    spec = load_synth(
        tmp_path / "pack-b9-labels",
        tool_id="demo-b9",
        inputs=[
            {"role": "tables", "type": "tsv", "extensions": [".tsv"], "multiple": True, "exists": "none"},
            {"role": "pin", "type": "pin", "extensions": [".pin"], "exists": "none"},
            {"role": "pepxml", "type": "pepxml", "extensions": [".pepXML"], "exists": "none"},
            {
                "role": "spectra",
                "type": "mzml",
                "extensions": [".mzML"],
                "match_extensions": [".mzXML"],
                "exists": "none",
            },
        ],
        extra={
            "input_rules": {
                "groups": [
                    {"roles": ["pin"], "label": ".pin (from search)", "count": {"min": 1}, "message": msg},
                    {"roles": ["pepxml"], "label": ".pepXML (from search)", "count": {"min": 1}, "message": msg},
                    {"roles": ["spectra"], "label": ".mzML (spectra)", "count": {"min": 1}, "message": msg},
                    {
                        "id": "target",
                        "roles": ["tables"],
                        "label": "target_psms.tsv (from rescore)",
                        "name_contains": ["target_psms"],
                        "match_extensions": [".tsv"],
                        "case_sensitive": True,
                        "count": {"min": 1},
                        "message": msg,
                    },
                    {
                        "id": "decoy",
                        "roles": ["tables"],
                        "label": "decoy_psms.tsv (from rescore)",
                        "name_contains": ["decoy_psms"],
                        "match_extensions": [".tsv"],
                        "case_sensitive": True,
                        "count": {"min": 1},
                        "message": msg,
                    },
                ],
            },
        },
    )

    pin = tmp_path / "r1.pin"
    pep = tmp_path / "r1.pepXML"
    mz = tmp_path / "r1.mzML"
    tgt = tmp_path / "target_psms.tsv"
    tgt_bad = tmp_path / "target_psms.TSV"
    dec = tmp_path / "decoy_psms.tsv"

    checks.validate_inputs(spec, (pin, pep, mz, tgt, dec), {})

    with pytest.raises(InputError) as exc_none:
        checks.validate_inputs(spec, (), {})
    assert unwrap_body(str(exc_none.value), "demo-b9") == (
        "demo-b9 requires ['.pin (from search)', '.pepXML (from search)', '.mzML (spectra)', "
        "'target_psms.tsv (from rescore)', 'decoy_psms.tsv (from rescore)'] among inputs, got []"
    )

    with pytest.raises(InputError) as exc_target_case:
        checks.validate_inputs(spec, (pin, pep, mz, dec, tgt_bad), {})
    assert unwrap_body(str(exc_target_case.value), "demo-b9") == (
        "demo-b9 requires ['target_psms.tsv (from rescore)'] among inputs, "
        "got ['r1.pin', 'r1.pepXML', 'r1.mzML', 'decoy_psms.tsv', 'target_psms.TSV']"
    )


def test_b9_missing_labels_skips_inactive_when_group(tmp_path: Path) -> None:
    """Conditional groups whose when predicate is false do not appear in {missing_labels}."""
    spec = load_synth(
        tmp_path / "pack-b9-when",
        tool_id="demo-b9-when",
        inputs=[
            {"role": "pepxml", "type": "pepxml", "extensions": [".pep.xml"], "required": False, "exists": "none"},
            {"role": "spectra", "type": "mzml", "extensions": [".mzML"], "required": False, "exists": "none"},
        ],
        params=[{"name": "from_psm", "type": "bool", "default": False, "core": True}],
        extra={
            "input_rules": {
                "groups": [
                    {
                        "roles": ["pepxml"],
                        "label": "interact.pep.xml",
                        "when": {"from_psm": False},
                        "count": {"min": 1},
                        "message": "missing {missing_labels} ({label})",
                    },
                    {
                        "roles": ["spectra"],
                        "label": "mzML spectra",
                        "count": {"min": 1},
                        "message": "missing {missing_labels} ({label})",
                    },
                ],
            },
        },
    )
    with pytest.raises(InputError) as exc_off:
        checks.validate_inputs(spec, (), {"from_psm": False})
    assert unwrap_body(str(exc_off.value), "demo-b9-when") == (
        "missing ['interact.pep.xml', 'mzML spectra'] (interact.pep.xml)"
    )

    with pytest.raises(InputError) as exc_on:
        checks.validate_inputs(spec, (), {"from_psm": True})
    assert unwrap_body(str(exc_on.value), "demo-b9-when") == "missing ['mzML spectra'] (mzML spectra)"


def test_b9_received_and_single_label_placeholders(tmp_path: Path) -> None:
    """{received} formats each input with its matched slot role (or unknown) and {label} names the rule."""
    spec = load_synth(
        tmp_path / "pack-b9-recv",
        tool_id="demo-b9-recv",
        inputs=[
            {
                "role": "spectra",
                "label": ".msalign input",
                "type": "msalign",
                "extensions": [".msalign"],
                "required": False,
                "exists": "none",
                "count": {"exact": 1, "message": "demo-b9-recv requires exactly one {label}; received: {received}"},
            },
            {
                "role": "database",
                "label": "FASTA input",
                "type": "fasta",
                "extensions": [".fasta", ".fa"],
                "match_extensions": [".fas"],
                "required": False,
                "exists": "none",
                "count": {"exact": 1, "message": "demo-b9-recv requires exactly one {label}; received: {received}"},
            },
            {
                "role": "feature",
                "type": "feature",
                "extensions": [".feature"],
                "required": False,
                "exists": "none",
                "count": {"max": 1, "message": "demo-b9-recv accepts at most one .feature input; received: {received}"},
            },
        ],
        extra={
            "input_rules": {
                "count": {
                    "min": 2,
                    "max": 3,
                    "message": "demo-b9-recv requires 2 or 3 inputs (msalign, fasta[, feature]); received: {received}",
                },
            },
        },
    )

    # Slot label does not leak into ToolSpec.inputs.
    for slot in spec.inputs:
        assert not hasattr(slot, "label")

    ms = tmp_path / "st_ms2.msalign"
    fa = tmp_path / "db.fasta"
    feat = tmp_path / "st_ms2.feature"
    extra = tmp_path / "extra.txt"

    checks.validate_inputs(spec, (ms, fa), {})
    checks.validate_inputs(spec, (ms, fa, feat), {})

    with pytest.raises(InputError) as exc_one:
        checks.validate_inputs(spec, (ms,), {})
    assert unwrap_body(str(exc_one.value), "demo-b9-recv") == (
        f"demo-b9-recv requires 2 or 3 inputs (msalign, fasta[, feature]); received: [{ms} (role=spectra)]"
    )

    with pytest.raises(InputError) as exc_no_fa:
        checks.validate_inputs(spec, (ms, feat), {})
    assert unwrap_body(str(exc_no_fa.value), "demo-b9-recv") == (
        f"demo-b9-recv requires exactly one FASTA input; received: [{ms} (role=spectra), {feat} (role=feature)]"
    )

    with pytest.raises(InputError) as exc_four:
        checks.validate_inputs(spec, (ms, fa, feat, extra), {})
    assert unwrap_body(str(exc_four.value), "demo-b9-recv") == (
        f"demo-b9-recv requires 2 or 3 inputs (msalign, fasta[, feature]); "
        f"received: [{ms} (role=spectra), {fa} (role=database), {feat} (role=feature), {extra} (role=unknown)]"
    )


def test_b9_received_truncates_large_batch(tmp_path: Path) -> None:
    """Large batches truncate {received} like few_names (first 5 + 'and N more')."""
    spec = load_synth(
        tmp_path / "pack-b9-recv-cap",
        tool_id="demo-b9-cap",
        inputs=[
            {"role": "spectra", "type": "msalign", "extensions": [".msalign"], "required": False, "exists": "none"},
        ],
        extra={
            "input_rules": {
                "count": {"min": 1, "max": 2, "message": "too many; received: {received}"},
            },
        },
    )
    many = tuple(tmp_path / f"r{i}.msalign" for i in range(8))
    with pytest.raises(InputError) as exc_many:
        checks.validate_inputs(spec, many, {})
    first_five = ", ".join(f"{p} (role=spectra)" for p in many[:5])
    assert unwrap_body(str(exc_many.value), "demo-b9-cap") == f"too many; received: [{first_five} and 3 more]"


@pytest.mark.parametrize(
    ("extra_cfg", "match_text"),
    [
        (
            {
                "input_rules": {
                    "groups": [{"roles": ["spectra"], "label": "", "count": {"min": 1}}],
                },
            },
            "label",
        ),
        (
            {
                "input_rules": {
                    "count": {"min": 1, "message": "bad {received!r}"},
                },
            },
            "conversion flag",
        ),
        (
            {
                "input_rules": {
                    "count": {"min": 1, "message": "bad {missing_label}"},
                },
            },
            "missing_label",
        ),
    ],
)
def test_b9_red_invalid_label_or_placeholder_fails_closed(
    tmp_path: Path,
    extra_cfg: dict[str, Any],
    match_text: str,
) -> None:
    """Empty labels and malformed/unknown B9 placeholders fail at load time (T-5 red test)."""
    with pytest.raises(ToolpackError, match=match_text):
        load_synth(
            tmp_path,
            tool_id="demo-b9-bad",
            inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "required": False}],
            extra=extra_cfg,
        )


# ── MC / B2: head.contains_any {markers, max_bytes} content check ────────────


def test_mc_head_contains_any_bounded_and_binary_safe(tmp_path: Path) -> None:
    """head.contains_any passes on any marker within max_bytes, fails past bound, and handles binary files safely."""
    spec = load_synth(
        tmp_path / "pack-mc",
        tool_id="demo-mc",
        inputs=[
            {
                "role": "cfg",
                "type": "file",
                "extensions": [".params"],
                "exists": {"mode": "file", "message": "input does not exist: {path}"},
                "checks": [
                    {
                        "id": "head.contains_any",
                        "markers": [
                            "database_name",
                            "precursor_mass_",
                            "fragment_mass_tolerance",
                            "search_enzyme",
                        ],
                        "max_bytes": 64,
                        "message": (
                            "'{name}' does not look like a search params file "
                            "(no database_name/precursor_mass_ keys); wire search params, not another .params file."
                        ),
                    },
                ],
            },
        ],
    )

    good = tmp_path / "search.params"
    good.write_text("# header\nprecursor_mass_lower = -20\n", encoding="utf-8")
    checks.validate_inputs(spec, (good,), {})

    other = tmp_path / "other.params"
    other.write_text("unrelated_key = 42\n", encoding="utf-8")
    with pytest.raises(InputError) as exc_other:
        checks.validate_inputs(spec, (other,), {})
    assert unwrap_body(str(exc_other.value), "demo-mc") == (
        "'other.params' does not look like a search params file "
        "(no database_name/precursor_mass_ keys); wire search params, not another .params file."
    )

    # Bounded: marker past max_bytes (64) is not read and fails cleanly.
    past_bound = tmp_path / "late.params"
    past_bound.write_bytes(b"#" * 128 + b"\ndatabase_name = foo.fasta\n")
    with pytest.raises(InputError) as exc_late:
        checks.validate_inputs(spec, (past_bound,), {})
    assert "'late.params' does not look like a search params file" in str(exc_late.value)

    # Binary-safe: NUL and invalid UTF-8 bytes without marker fail cleanly with InputError.
    bin_bad = tmp_path / "binary.params"
    bin_bad.write_bytes(b"\x00\xff\xfe\x80\x81\x90\x00not_matching")
    with pytest.raises(InputError) as exc_bin:
        checks.validate_inputs(spec, (bin_bad,), {})
    assert "'binary.params' does not look like a search params file" in str(exc_bin.value)

    # Binary-safe: invalid UTF-8 bytes followed by a valid marker within max_bytes pass without UnicodeDecodeError.
    bin_ok = tmp_path / "binary_ok.params"
    bin_ok.write_bytes(b"\x00\xff\xfe\x80search_enzyme = trypsin\x00\xff")
    checks.validate_inputs(spec, (bin_ok,), {})


def test_mc_head_contains_any_respects_when_and_markers_placeholder(tmp_path: Path) -> None:
    """head.contains_any supports checks[].when and exposes {files} and {markers} placeholders."""
    spec = load_synth(
        tmp_path / "pack-mc-when",
        tool_id="demo-mc-when",
        inputs=[
            {
                "role": "cfg",
                "type": "file",
                "extensions": [".params"],
                "multiple": True,
                "exists": "file",
                "checks": [
                    {
                        "id": "head.contains_any",
                        "when": {"strict": True},
                        "markers": ["alpha_key", "beta_key"],
                        "message": "bad files {files}; expected one of [{markers}]",
                    },
                ],
            },
        ],
        params=[{"name": "strict", "type": "bool", "default": True, "core": True}],
    )
    bad1 = tmp_path / "a.params"
    bad2 = tmp_path / "b.params"
    bad1.write_text("none\n", encoding="utf-8")
    bad2.write_text("still none\n", encoding="utf-8")

    checks.validate_inputs(spec, (bad1, bad2), {"strict": False})
    with pytest.raises(InputError) as exc_info:
        checks.validate_inputs(spec, (bad1, bad2), {"strict": True})
    assert unwrap_body(str(exc_info.value), "demo-mc-when") == (
        "bad files a.params, b.params; expected one of [alpha_key, beta_key]"
    )


@pytest.mark.parametrize(
    ("check_entry", "match_text"),
    [
        ("head.contains_any", "markers"),
        ({"id": "head.contains_any"}, "markers"),
        ({"id": "head.contains_any", "markers": []}, "markers"),
        ({"id": "head.contains_any", "markers": [""]}, "markers"),
        ({"id": "head.contains_any", "markers": ["ok"], "max_bytes": 0}, "max_bytes"),
        (
            {
                "id": "head.contains_any",
                "markers": ["ok"],
                "max_bytes": getattr(input_rules_checks, "HEAD_CONTAINS_MAX_BYTES", 1 << 20) + 1,
            },
            "max_bytes",
        ),
        ({"id": "fasta.header", "markers": [">"]}, "markers"),
    ],
)
def test_mc_red_invalid_head_contains_any_fails_closed(
    tmp_path: Path,
    check_entry: Any,
    match_text: str,
) -> None:
    """Invalid head.contains_any declarations fail at load time (T-5 red test)."""
    with pytest.raises(ToolpackError, match=match_text):
        load_synth(
            tmp_path,
            tool_id="demo-mc-bad",
            inputs=[{"role": "cfg", "type": "file", "extensions": [".params"], "checks": [check_entry]}],
        )
