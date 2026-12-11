"""MaxQuant pack: declarative progress, param_rules, input_rules, wrapper, and advisory L4 facts.

Progress comes from ``resources.progress.patterns``, parameter-coherence and
file/instrument refusals come from ``param_rules`` and ``input_rules``
(verbatim bodies under the ``step '<id>' [<code>]:`` prefix, design 12 #29),
staging + mqpar rendering live in the wrapper ``scripts/run.py``, and the
staging receipt fact comes from the advisory L4 script ``checks/staging_facts.py``.
Every refusal the former hook raised is asserted here with its exact text, and
so is the order in which they come.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from topdown_agent.service import checks, facts, specs
from topdown_agent.service.models import InputError

_SPEC = specs.TOOL_SPECS["maxquant"]
_REPORTERS = "FAIMS-Reporter-MS2, FAIMS-Reporter-MS3, Reporter MS2, Reporter MS3"


def _inputs(tmp_path: Path) -> tuple[tuple[Path, ...], str]:
    raw = tmp_path / "s1.raw"
    raw.write_bytes(b"RAW\x00thermo")
    fasta = tmp_path / "p.fasta"
    fasta.write_text(">P1\nPEPTIDEK\n", encoding="utf-8")
    return (raw,), str(fasta)


def test_no_hooks_remain_and_declarative_surfaces_are_wired() -> None:
    assert not _SPEC.pack.meta.get("hooks")
    assert not (_SPEC.pack.tool_dir / "hooks.py").exists()
    assert _SPEC.pack.meta["run"] == {"form": "wrapper", "script": "scripts/run.py"}
    assert _SPEC.pack.meta.get("checks") == [
        {"id": "maxquant_staging", "kind": "script", "script": "checks/staging_facts.py", "advisory": True},
    ]
    assert _SPEC.pack.meta.get("input_rules")
    assert not _SPEC.pack.meta.get("validate")


@pytest.mark.parametrize(("line", "percent", "status"), [
    ("Testing fasta file(s) /w/p.fasta", 5.0, "running"),
    ("Feature detection (1/2)", 25.0, "running"),
    ("feature DETECTION, mixed case", 25.0, "running"),
    ("Calculating peak properties", 40.0, "running"),
    ("Andromeda search 12 of 30", 55.0, "running"),
    ("Matching between runs", 75.0, "running"),
    ("Label-free quantification", 85.0, "running"),
    ("Finish writing tables", 98.0, "completed"),
])
def test_progress_milestones_come_from_declared_patterns(line: str, percent: float, status: str) -> None:
    got = checks.parse_progress(_SPEC, "  " + line + "  ", {}, "", 12.5)
    assert got is not None
    assert (got.tool, got.percent, got.status) == ("maxquant", percent, status)
    assert (got.message, got.last_log_line, got.elapsed_seconds) == (line, line, 12.5)
    assert got.timestamp  # declared patterns stamp UTC time (12 #28); the hook left it empty


def test_progress_truncates_message_and_log_line_like_the_hook() -> None:
    line = "Andromeda search " + "z" * 240
    got = checks.parse_progress(_SPEC, line, {}, "", 1.0)
    assert got is not None and got.message == line[:120] and got.last_log_line == line[:200]


@pytest.mark.parametrize("line", ["MaxQuant version 2.8.1.0", "Writing tables", "", "Thread count: 8"])
def test_progress_ignores_other_lines(line: str) -> None:
    assert checks.parse_progress(_SPEC, line, {}, "", 1.0) is None


_PARAM_REFUSALS = [
    ({"lcms_run_type": "NotARealMode"}, "UNKNOWN_RUN_TYPE",
     "MaxQuant: unknown lcms_run_type 'NotARealMode'; expected one of Standard, Reporter MS2, Reporter MS3, "
     "NeuCode, BoxCar, TIMS-DDA, MaxDIA, TIMS-MaxDIA, BoxCar MaxDIA, Diagonal DIA, FAIMS, FAIMS-Reporter-MS2, "
     "FAIMS-Reporter-MS3"),
    ({"lcms_run_type": "Reporter MS2", "isobaric_labels": "TMT99plex"}, "UNKNOWN_ISOBARIC_LABELS",
     "MaxQuant: unknown isobaric_labels 'TMT99plex'; expected one of TMT2plex, TMT6plex, TMT8plex, TMT10plex, "
     "TMT11plex, TMTpro16plex, TMTpro18plex, TMTpro32plex, TMTpro35plex, iTRAQ4plex, iTRAQ8plex, iodoTMT6plex"),
    ({"lcms_run_type": "Reporter MS2"}, "REPORTER_WITHOUT_PLEX",
     "MaxQuant: lcms_run_type 'Reporter MS2' is an isobaric-labelling mode but isobaric_labels is empty — "
     "set the plex (e.g. TMT10plex), otherwise MaxQuant runs with zero reporter channels and quantifies nothing"),
    ({"isobaric_labels": "TMT10plex"}, "PLEX_WITHOUT_REPORTER",
     f"MaxQuant: isobaric_labels='TMT10plex' needs a reporter run type (one of {_REPORTERS}), got 'Standard'"),
    ({"lcms_run_type": "FAIMS", "isobaric_labels": "iTRAQ4plex"}, "PLEX_WITHOUT_REPORTER",
     f"MaxQuant: isobaric_labels='iTRAQ4plex' needs a reporter run type (one of {_REPORTERS}), got 'FAIMS'"),
    ({"ms_instrument": "Orbitrap9000"}, "UNKNOWN_MS_INSTRUMENT",
     "MaxQuant: unknown ms_instrument 'Orbitrap9000'; expected one of ThermoOrbitrap, BrukerTOF, SciexTOF, "
     "AgilentTOF, BrukerTIMS, ThermoAstral, WatersTOF"),
    ({"lcms_run_type": "MaxDIA", "dia_library_type": 1}, "DIA_LIBRARY_MISSING",
     "MaxQuant: dia_library_type selects an external library but none of "
     "dia_library_paths / dia_evidence_paths / dia_msms_paths is set"),
    ({"multiplicity": 2}, "SILAC_WITHOUT_LABELS",
     "MaxQuant: multiplicity>1 declares a SILAC experiment but label_mods is empty — "
     "the extra channels would carry no labels"),
    ({"multiplicity": 3, "label_mods": "  "}, "SILAC_WITHOUT_LABELS",
     "MaxQuant: multiplicity>1 declares a SILAC experiment but label_mods is empty — "
     "the extra channels would carry no labels"),
    ({"multiplicity": 3, "label_mods": "|Arg6"}, "SILAC_CHANNEL_MISMATCH",
     "MaxQuant: label_mods describes 2 channel(s) but multiplicity is 3; they must agree "
     "(light channel is usually empty, e.g. '|Arg6;Lys4' for multiplicity=2)"),
    ({"multiplicity": 1, "label_mods": "|Arg6"}, "SILAC_CHANNEL_MISMATCH",
     "MaxQuant: label_mods describes 2 channel(s) but multiplicity is 1; they must agree "
     "(light channel is usually empty, e.g. '|Arg6;Lys4' for multiplicity=2)"),
]


@pytest.mark.parametrize(("params", "code", "body"), _PARAM_REFUSALS, ids=[r[1] + str(i) for i, r in
                                                                           enumerate(_PARAM_REFUSALS)])
def test_param_coherence_refusals_are_declared_rules(tmp_path: Path, params: dict, code: str, body: str) -> None:
    inputs, fasta = _inputs(tmp_path)
    with pytest.raises(InputError) as exc:
        checks.validate_inputs(_SPEC, inputs, {"fasta_path": fasta, **params})
    assert type(exc.value) is InputError
    assert str(exc.value) == f"step 'maxquant' [{code}]: {body}"


def test_input_rules_precede_param_rules_for_tims_run_types(tmp_path: Path) -> None:
    """Declarative input_rules run before param_rules: .raw+TIMS-MaxDIA rejects instrument mismatch first."""
    inputs, fasta = _inputs(tmp_path)
    params = {"fasta_path": fasta, "lcms_run_type": "TIMS-MaxDIA", "dia_library_type": 2, "dia_library_paths": []}
    with pytest.raises(InputError) as exc:
        checks.validate_inputs(_SPEC, inputs, params)
    assert str(exc.value) == (
        "step 'maxquant' [inputs.spectra.requires_param.ms_instrument]: "
        "MaxQuant: s1.raw is a .raw file but the run resolves to ms_instrument=BrukerTIMS; "
        "set ms_instrument to one of ThermoAstral, ThermoOrbitrap"
    )

    bruker = tmp_path / "c.d"
    bruker.mkdir()
    with pytest.raises(InputError) as exc_dia:
        checks.validate_inputs(_SPEC, (bruker,), params)
    assert str(exc_dia.value) == (
        "step 'maxquant' [DIA_LIBRARY_MISSING]: "
        "MaxQuant: dia_library_type selects an external library but none of "
        "dia_library_paths / dia_evidence_paths / dia_msms_paths is set"
    )


@pytest.mark.parametrize("params", [
    {"lcms_run_type": "Reporter MS3", "isobaric_labels": "TMTpro18plex"},
    {"lcms_run_type": "MaxDIA", "dia_library_type": 1, "dia_library_paths": ["/lib/library.txt"]},
    {"lcms_run_type": "Standard", "dia_library_type": 1},
    {"multiplicity": 2, "label_mods": "|Arg6;Lys4"},
    {"multiplicity": 1, "label_mods": ""},
    {"label_mods": "Arg6"},
    {"ms_instrument": "ThermoAstral"},
])
def test_coherent_params_pass(tmp_path: Path, params: dict) -> None:
    inputs, fasta = _inputs(tmp_path)
    checks.validate_inputs(_SPEC, inputs, {"fasta_path": fasta, **params})


@pytest.mark.parametrize("fasta", ["", "   "])
def test_blank_fasta_is_a_declared_submit_rule(tmp_path: Path, fasta: str) -> None:
    inputs, _ = _inputs(tmp_path)
    with pytest.raises(InputError) as exc:
        checks.validate_inputs(_SPEC, inputs, {"fasta_path": fasta})
    assert str(exc.value) == "step 'maxquant' [FASTA_MISSING]: MaxQuant fasta_path missing or not found: ''"


def test_missing_fasta_file_is_a_declared_path_param_input_error(tmp_path: Path) -> None:
    inputs, _ = _inputs(tmp_path)
    ghost = tmp_path / "ghost.fasta"
    with pytest.raises(InputError) as exc:
        checks.validate_inputs(_SPEC, inputs, {"fasta_path": f" {ghost} "})
    assert type(exc.value) is InputError
    assert str(exc.value) == (
        f"step 'maxquant' [path_params.fasta_path]: MaxQuant fasta_path missing or not found: '{ghost}'"
    )


_ORDER_CASES = [
    # The hook checked run type, plex, reporter coherence, instrument, DIA library, then SILAC, in this order.
    ({"lcms_run_type": "NotARealMode", "isobaric_labels": "TMT10plex"}, "UNKNOWN_RUN_TYPE"),
    ({"isobaric_labels": "TMT99plex"}, "UNKNOWN_ISOBARIC_LABELS"),
    ({"isobaric_labels": "TMT10plex", "ms_instrument": "Orbitrap9000"}, "PLEX_WITHOUT_REPORTER"),
    ({"lcms_run_type": "MaxDIA", "dia_library_type": 1, "isobaric_labels": "TMT10plex"}, "PLEX_WITHOUT_REPORTER"),
    ({"lcms_run_type": "NotARealMode", "multiplicity": 2}, "UNKNOWN_RUN_TYPE"),
    ({"ms_instrument": "Orbitrap9000", "multiplicity": 3, "label_mods": "|Arg6"}, "UNKNOWN_MS_INSTRUMENT"),
    ({"lcms_run_type": "MaxDIA", "dia_library_type": 2, "multiplicity": 2}, "DIA_LIBRARY_MISSING"),
    ({"multiplicity": 2, "lcms_run_type": "Reporter MS2"}, "REPORTER_WITHOUT_PLEX"),
]


@pytest.mark.parametrize(("params", "code"), _ORDER_CASES)
def test_refusals_come_in_the_hook_order(tmp_path: Path, params: dict, code: str) -> None:
    inputs, fasta = _inputs(tmp_path)
    with pytest.raises(InputError) as exc:
        checks.validate_inputs(_SPEC, inputs, {"fasta_path": fasta, **params})
    assert str(exc.value).startswith(f"step 'maxquant' [{code}]: ")


def test_spectra_presence_and_format_checks_are_declared_with_verbatim_bodies(tmp_path: Path) -> None:
    (raw,), fasta = _inputs(tmp_path)
    notes = tmp_path / "notes.txt"
    notes.write_text("x", encoding="utf-8")
    cases = [
        ((), {}, "step 'maxquant' [inputs.groups.spectra]: MaxQuant requires at least one .raw/.d/.mzML input"),
        ((notes,), {}, "step 'maxquant' [inputs.groups.spectra]: MaxQuant requires at least one .raw/.d/.mzML input"),
        ((raw,), {"ms_instrument": "BrukerTOF"},
         "step 'maxquant' [inputs.spectra.requires_param.ms_instrument]: "
         "MaxQuant: s1.raw is a .raw file but the run resolves to ms_instrument=BrukerTOF; "
         "set ms_instrument to one of ThermoAstral, ThermoOrbitrap"),
        ((raw,), {"lcms_run_type": "TIMS-DDA"},
         "step 'maxquant' [inputs.spectra.requires_param.ms_instrument]: "
         "MaxQuant: s1.raw is a .raw file but the run resolves to ms_instrument=BrukerTIMS; "
         "set ms_instrument to one of ThermoAstral, ThermoOrbitrap"),
    ]
    d_dir = tmp_path / "c.d"
    d_dir.mkdir()
    cases.append(((d_dir,), {},
                  "step 'maxquant' [inputs.spectra_bruker_d.requires_param.ms_instrument]: "
                  "MaxQuant: c.d is a .d file but the run resolves to ms_instrument=ThermoOrbitrap; set "
                  "ms_instrument to one of BrukerTIMS, BrukerTOF (or pick a TIMS run type, which selects "
                  "BrukerTIMS itself)"))
    for inputs, params, message in cases:
        with pytest.raises(InputError) as exc:
            checks.validate_inputs(_SPEC, inputs, {"fasta_path": fasta, **params})
        assert type(exc.value) is InputError
        assert str(exc.value) == message
    checks.validate_inputs(_SPEC, (d_dir,), {"fasta_path": fasta, "lcms_run_type": "TIMS-DDA"})


def _facts(out: Path) -> dict:
    log = out / "maxquant_stdout.log"
    log.write_text("Finish writing tables\n", encoding="utf-8")
    return facts.compute_facts(_SPEC, output_files=(), input_paths=(), params={}, log_file=log)


def test_staging_receipt_fact_names_every_dropped_count(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "maxquant_staging_notes.json").write_text(json.dumps({"a.mzML": 3, "b.mzML": 1}), encoding="utf-8")
    got = _facts(out)["maxquant_staging"]
    assert got == {
        "dropped_leading_ms2": {"a.mzML": 3, "b.mzML": 1},
        "message": (
            "Dropped 3 MS2 spectra located before the first MS1 in a.mzML; 1 MS2 spectra located before the "
            "first MS1 in b.mzML from the copy given to MaxQuant (MaxQuant fails on them); the original files "
            "are unchanged. In MaxQuant's output the scan number of a later spectrum is the original spectrum "
            "index minus the dropped count (native ids are unchanged)."
        ),
    }


@pytest.mark.parametrize("notes", [None, "{}", "not json"])
def test_no_staging_fact_without_notes(tmp_path: Path, notes: str | None) -> None:
    out = tmp_path / "out"
    out.mkdir()
    if notes is not None:
        (out / "maxquant_staging_notes.json").write_text(notes, encoding="utf-8")
    assert "maxquant_staging" not in _facts(out)
