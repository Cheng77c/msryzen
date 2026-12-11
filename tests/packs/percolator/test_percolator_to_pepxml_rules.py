"""Declarative progress, input_rules, and graph_requires preflight contracts for percolator-to-pepxml."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from topdown_agent.service import checks, roots
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.templates.loader import validate
from topdown_agent.templates.semantic_preflight import preflight_template


def _tpl(steps: list[dict[str, Any]], edges: list[tuple[str, str]]) -> Any:
    return validate(
        {
            "id": "p2p-preflight-test",
            "label": "Percolator to pepXML preflight test",
            "description": "Tests declarative graph_requires on percolator-to-pepxml",
            "steps": steps,
            "edges": [{"from": src, "to": dst} for src, dst in edges],
        },
        origin="user",
        specs=TOOL_SPECS,
    )


def test_percolator_to_pepxml_progress_and_preflight_are_declarative() -> None:
    pack = TOOL_SPECS["percolator-to-pepxml"].pack
    assert pack is not None
    hooks = list(pack.meta.get("hooks") or ())
    assert "parse_progress" not in hooks
    assert "preflight" not in hooks


def test_percolator_to_pepxml_declarative_progress_emits_utc_timestamp_and_truncates() -> None:
    spec = TOOL_SPECS["percolator-to-pepxml"]
    assert checks.parse_progress(spec, "", {}, "", 12.5) is None
    assert checks.parse_progress(spec, "   \t  ", {}, "", 12.5) is None

    short = checks.parse_progress(spec, "Wrote interact-r1.pep.xml", {}, "", 12.5)
    assert short is not None
    assert short.tool == "percolator-to-pepxml"
    assert short.status == "running"
    assert short.message == "Wrote interact-r1.pep.xml"
    assert short.last_log_line == "Wrote interact-r1.pep.xml"
    assert short.timestamp.endswith(("+00:00", "Z")) and "T" in short.timestamp

    long_line = "x" * 260
    truncated = checks.parse_progress(spec, long_line, {}, "", 12.5)
    assert truncated is not None
    assert truncated.message == "x" * 120
    assert truncated.last_log_line == "x" * 200


def test_percolator_to_pepxml_graph_requires_emits_ancestor_errors_with_wrapped_messages() -> None:
    missing_both = _tpl(
        [
            {"step_id": "rescore", "tool": "percolator"},
            {"step_id": "p2p", "tool": "percolator-to-pepxml"},
        ],
        [("rescore", "p2p")],
    )
    report = preflight_template(missing_both, specs=TOOL_SPECS)
    by_code = {issue.code: issue for issue in report.errors}
    assert by_code["MISSING_SEARCH_ANCESTOR"].field == "steps.p2p"
    assert by_code["MISSING_SEARCH_ANCESTOR"].message == (
        "step 'p2p' [MISSING_SEARCH_ANCESTOR]: percolator-to-pepxml requires an upstream msfragger step"
    )
    assert by_code["MISSING_SPECTRA_ANCESTOR"].field == "steps.p2p"
    assert by_code["MISSING_SPECTRA_ANCESTOR"].message == (
        "step 'p2p' [MISSING_SPECTRA_ANCESTOR]: percolator-to-pepxml requires an upstream spectra producer"
    )

    missing_spectra = _tpl(
        [
            {"step_id": "search", "tool": "msfragger-closed"},
            {"step_id": "rescore", "tool": "percolator"},
            {"step_id": "p2p", "tool": "percolator-to-pepxml"},
        ],
        [("search", "rescore"), ("rescore", "p2p")],
    )
    codes = {issue.code for issue in preflight_template(missing_spectra, specs=TOOL_SPECS).errors}
    assert "MISSING_SEARCH_ANCESTOR" not in codes
    assert "MISSING_SPECTRA_ANCESTOR" in codes

    complete = _tpl(
        [
            {"step_id": "convert", "tool": "msconvert"},
            {"step_id": "search", "tool": "msfragger-closed"},
            {"step_id": "rescore", "tool": "percolator"},
            {"step_id": "p2p", "tool": "percolator-to-pepxml"},
        ],
        [("convert", "search"), ("search", "rescore"), ("rescore", "p2p")],
    )
    complete_codes = {issue.code for issue in preflight_template(complete, specs=TOOL_SPECS).errors}
    assert "MISSING_SEARCH_ANCESTOR" not in complete_codes
    assert "MISSING_SPECTRA_ANCESTOR" not in complete_codes


def _touch(root: Path, names: tuple[str, ...], *, skip: set[str] = frozenset()) -> tuple[Path, ...]:
    paths: list[Path] = []
    for name in names:
        p = root / name
        if name not in skip:
            p.write_text("x\n", encoding="utf-8")
        paths.append(p)
    return tuple(paths)


def test_percolator_to_pepxml_is_fully_declarative_without_hooks() -> None:
    pack = TOOL_SPECS["percolator-to-pepxml"].pack
    assert pack is not None
    assert not pack.meta.get("hooks")
    assert not (pack.tool_dir / "hooks.py").exists()
    assert pack.meta["run"]["form"] == "steps"
    assert pack.meta["run"]["kind"] == "steps"
    assert isinstance(pack.meta.get("input_rules"), dict)


def test_percolator_to_pepxml_jar_path_empty_and_none_fall_back_to_root_ref(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(roots, "configured_roots", lambda r=None: dict(r or {"fragpipe": "/opt/fp"}))
    inputs = _touch(tmp_path, ("r1.pin", "r1.pepXML", "r1.mzML", "target_psms.tsv", "decoy_psms.tsv"))
    out = tmp_path / "out"
    out.mkdir()
    expected_jar = str(Path("/opt/fp") / "fragpipe/fragpipe.jar")
    for overrides in ({"jar_path": ""}, {"jar_path": None}, {}):
        cmd = TOOL_SPECS["percolator-to-pepxml"].build_command(overrides, inputs, out)
        assert cmd[:3] == ["java", "-cp", expected_jar]


@pytest.mark.parametrize(
    ("names", "skip", "rule", "body"),
    [
        (
            (),
            set(),
            "inputs.groups.pin",
            "percolator-to-pepxml requires ['.pin (from msfragger)', '.pepXML (from msfragger)', "
            "'.mzML (lcmsPath, from msconvert)', 'target_psms.tsv (from percolator)', "
            "'decoy_psms.tsv (from percolator)'] among inputs, got []",
        ),
        (
            ("r1.pepXML", "r1.mzML", "target_psms.tsv", "decoy_psms.tsv"),
            set(),
            "inputs.groups.pin",
            "percolator-to-pepxml requires ['.pin (from msfragger)'] among inputs, "
            "got ['r1.pepXML', 'r1.mzML', 'target_psms.tsv', 'decoy_psms.tsv']",
        ),
        (
            ("r1.pin", "r1.mzML", "target_psms.tsv", "decoy_psms.tsv"),
            set(),
            "inputs.groups.pepxml",
            "percolator-to-pepxml requires ['.pepXML (from msfragger)'] among inputs, "
            "got ['r1.pin', 'r1.mzML', 'target_psms.tsv', 'decoy_psms.tsv']",
        ),
        (
            ("r1.pin", "r1.pepXML", "target_psms.tsv", "decoy_psms.tsv"),
            set(),
            "inputs.groups.spectra",
            "percolator-to-pepxml requires ['.mzML (lcmsPath, from msconvert)'] among inputs, "
            "got ['r1.pin', 'r1.pepXML', 'target_psms.tsv', 'decoy_psms.tsv']",
        ),
        (
            ("r1.pin", "r1.pepXML", "r1.mzML", "decoy_psms.tsv"),
            set(),
            "target_psms",
            "percolator-to-pepxml requires ['target_psms.tsv (from percolator)'] among inputs, "
            "got ['r1.pin', 'r1.pepXML', 'r1.mzML', 'decoy_psms.tsv']",
        ),
        (
            ("r1.pin", "r1.pepXML", "r1.mzML", "target_psms.tsv"),
            set(),
            "decoy_psms",
            "percolator-to-pepxml requires ['decoy_psms.tsv (from percolator)'] among inputs, "
            "got ['r1.pin', 'r1.pepXML', 'r1.mzML', 'target_psms.tsv']",
        ),
        (
            ("r1.pin", "r1.mzML", "target_psms.tsv", "decoy_psms.tsv", "interact-r1.pep.xml"),
            set(),
            "inputs.groups.pepxml",
            "percolator-to-pepxml requires ['.pepXML (from msfragger)'] among inputs, "
            "got ['r1.pin', 'r1.mzML', 'target_psms.tsv', 'decoy_psms.tsv', 'interact-r1.pep.xml']",
        ),
        (
            ("r1.pin", "r1.pepXML", "r1.mzML", "decoy_psms.tsv", "target_psms.TSV"),
            set(),
            "target_psms",
            "percolator-to-pepxml requires ['target_psms.tsv (from percolator)'] among inputs, "
            "got ['r1.pin', 'r1.pepXML', 'r1.mzML', 'decoy_psms.tsv', 'target_psms.TSV']",
        ),
        (
            ("r1.pin", "r1.pepXML", "r1.mzML", "target_psms.tsv", "decoy_psms.tsv"),
            {"decoy_psms.tsv"},
            "inputs.percolator_psms.exists",
            "input does not exist: <T>/decoy_psms.tsv",
        ),
    ],
)
def test_percolator_to_pepxml_declarative_input_refusals(
    tmp_path: Path,
    names: tuple[str, ...],
    skip: set[str],
    rule: str,
    body: str,
) -> None:
    inputs = _touch(tmp_path, names, skip=skip)
    with pytest.raises(InputError) as exc:
        checks.validate_inputs(TOOL_SPECS["percolator-to-pepxml"], inputs, {})
    assert str(exc.value).replace(str(tmp_path), "<T>") == f"step 'percolator-to-pepxml' [{rule}]: {body}"


@pytest.mark.parametrize(
    "names",
    [
        ("r1.pin", "r1.pepXML", "r1.mzML", "target_psms.tsv", "decoy_psms.tsv"),
        (
            "r1_rank2_x.pin", "r1_rank2_x.pepXML", "r1.mzXML",
            "r1_percolator_target_psms.tsv", "r1_percolator_decoy_psms.tsv",
        ),
        ("R1.PIN", "R1.PEPXML", "R1.MZML", "target_psms.tsv", "decoy_psms.tsv"),
        ("other.pin", "psm.tsv", "r1.pin", "r1.pepXML", "r1.mzML", "target_psms.tsv", "decoy_psms.tsv", "other.pepXML"),
    ],
)
def test_percolator_to_pepxml_declarative_input_accepts_valid_bundles(
    tmp_path: Path,
    names: tuple[str, ...],
) -> None:
    inputs = _touch(tmp_path, names)
    checks.validate_inputs(TOOL_SPECS["percolator-to-pepxml"], inputs, {})
