"""Declarative input rules replace the pbfgen and mspathfindert hooks.

Every refusal the deleted ``validate_inputs`` hooks raised keeps its message body
verbatim; only the ``step '<id>' [<rule>]:`` prefix and the InputError class are new.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service import checks
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS

SUITE_DIR = Path(__file__).resolve().parents[3] / "packs" / "informed-proteomics" / "1.1.7867"


def _file(path: Path, body: bytes = b"data") -> Path:
    path.write_bytes(body)
    return path


def _refusal(tool: str, inputs: tuple[Path, ...]) -> str:
    with pytest.raises(InputError) as exc_info:
        checks.validate_inputs(TOOL_SPECS[tool], inputs, {})
    return str(exc_info.value)


@pytest.mark.parametrize("tool_id", ("pbfgen", "mspathfindert"))
def test_hooks_file_and_declaration_are_gone(tool_id: str) -> None:
    assert not (SUITE_DIR / "tools" / tool_id / "hooks.py").exists()
    spec = TOOL_SPECS[tool_id]
    assert spec.pack is not None
    assert not spec.pack.meta.get("hooks")


def test_suite_shared_helper_module_is_gone() -> None:
    assert not (SUITE_DIR / "shared.py").exists()


# ── pbfgen ───────────────────────────────────────────────────────────────


def test_pbfgen_no_inputs_refused_with_count_message() -> None:
    assert _refusal("pbfgen", ()) == "step 'pbfgen' [inputs.count]: pbfgen requires exactly one input file"


def test_pbfgen_two_inputs_refused_with_count_message(tmp_path: Path) -> None:
    a, b = _file(tmp_path / "a.raw"), _file(tmp_path / "b.raw")
    assert _refusal("pbfgen", (a, b)) == "step 'pbfgen' [inputs.count]: pbfgen requires exactly one input file"


@pytest.mark.parametrize(
    ("name", "setup", "detail"),
    [
        ("a.raw", "missing", "{p} does not exist"),
        ("a.raw", "empty", "{p} is empty"),
        ("a.mzML", "dir", "{p} is not a file"),
        ("a.mzXML", "file", "unsupported extension: .mzxml"),
        ("a.MGF", "file", "unsupported extension: .mgf"),
        ("a.d", "dir", "{p} is not a file; unsupported extension: .d"),
        ("a.mgf", "missing", "{p} does not exist; unsupported extension: .mgf"),
    ],
)
def test_pbfgen_single_input_refusals_keep_hook_bodies(
    tmp_path: Path, name: str, setup: str, detail: str,
) -> None:
    p = tmp_path / name
    if setup == "empty":
        p.write_bytes(b"")
    elif setup == "dir":
        p.mkdir()
    elif setup == "file":
        p.write_bytes(b"x")
    body = "pbfgen input validation failed: " + detail.format(p=p)
    assert _refusal("pbfgen", (p,)) == f"step 'pbfgen' [inputs.collect]: {body}"


@pytest.mark.parametrize("name", ("a.raw", "B.RAW", "a.mzML", "b.MZML"))
def test_pbfgen_accepts_raw_and_mzml_any_case(tmp_path: Path, name: str) -> None:
    checks.validate_inputs(TOOL_SPECS["pbfgen"], (_file(tmp_path / name),), {})


# ── mspathfindert ────────────────────────────────────────────────────────

_MSP = "step 'mspathfindert'"
_COUNT = "mspathfindert requires 2 or 3 inputs (spec, fasta[, ms1ft])"


@pytest.fixture
def bundle(tmp_path: Path) -> tuple[Path, Path, Path]:
    return (
        _file(tmp_path / "a.pbf"),
        _file(tmp_path / "db.fasta", b">P1\nMPEPTIDE\n"),
        _file(tmp_path / "a.ms1ft", b"MonoMass\n3000.0\n"),
    )


@pytest.mark.parametrize("n", (0, 1, 4))
def test_mspathfindert_wrong_count_refused(tmp_path: Path, bundle: tuple[Path, Path, Path], n: int) -> None:
    extra = _file(tmp_path / "b.ms1ft")
    inputs = (*bundle, extra)[:n]
    assert _refusal("mspathfindert", inputs) == f"{_MSP} [inputs.count]: {_COUNT}"


@pytest.mark.parametrize(
    ("setup", "role", "detail"),
    [
        ("missing", "spectra", "{p} does not exist"),
        ("empty", "spectra", "{p} is empty"),
        ("dir", "spectra", "{p} is not a file"),
    ],
)
def test_mspathfindert_spectrum_existence_refusals(
    tmp_path: Path, bundle: tuple[Path, Path, Path], setup: str, role: str, detail: str,
) -> None:
    spec = tmp_path / "s.pbf"
    if setup == "empty":
        spec.write_bytes(b"")
    elif setup == "dir":
        spec.mkdir()
    body = "mspathfindert input validation failed: " + detail.format(p=spec)
    assert _refusal("mspathfindert", (spec, bundle[1])) == f"{_MSP} [inputs.{role}.exists]: {body}"


@pytest.mark.parametrize(("name", "role"), [("s.mzML", "spectra_mzml"), ("s.RAW", "spectra_raw")])
def test_mspathfindert_mzml_and_raw_spectra_get_the_same_existence_body(
    tmp_path: Path, bundle: tuple[Path, Path, Path], name: str, role: str,
) -> None:
    spec = tmp_path / name
    body = f"mspathfindert input validation failed: {spec} does not exist"
    assert _refusal("mspathfindert", (spec, bundle[1])) == f"{_MSP} [inputs.{role}.exists]: {body}"


@pytest.mark.parametrize("name", ("a.mgf", "a.MGF", "a.txt"))
def test_mspathfindert_unsupported_spectrum_extension(
    tmp_path: Path, bundle: tuple[Path, Path, Path], name: str,
) -> None:
    bad = _file(tmp_path / name)
    suffix = bad.suffix.lower()
    body = f"mspathfindert input validation failed: unsupported extension: {suffix}"
    assert _refusal("mspathfindert", (bad, bundle[1])) == f"{_MSP} [inputs.reject_unmatched]: {body}"


def test_mspathfindert_missing_spectrum_with_bad_extension_reports_extension_only(
    tmp_path: Path, bundle: tuple[Path, Path, Path],
) -> None:
    bad = tmp_path / "gone.mgf"
    body = "mspathfindert input validation failed: unsupported extension: .mgf"
    assert _refusal("mspathfindert", (bad, bundle[1])) == f"{_MSP} [inputs.reject_unmatched]: {body}"


@pytest.mark.parametrize(
    ("setup", "detail"),
    [("missing", "{p} does not exist"), ("empty", "{p} is empty"), ("dir", "{p} is not a file")],
)
def test_mspathfindert_fasta_existence_refusals(
    tmp_path: Path, bundle: tuple[Path, Path, Path], setup: str, detail: str,
) -> None:
    fasta = tmp_path / "other.fasta"
    if setup == "empty":
        fasta.write_bytes(b"")
    elif setup == "dir":
        fasta.mkdir()
    body = "FASTA input validation failed: " + detail.format(p=fasta)
    assert _refusal("mspathfindert", (bundle[0], fasta)) == f"{_MSP} [inputs.database.exists]: {body}"


@pytest.mark.parametrize("name", ("db.txt", "db.TSV"))
def test_mspathfindert_fasta_wrong_extension(tmp_path: Path, bundle: tuple[Path, Path, Path], name: str) -> None:
    bad = _file(tmp_path / name, b">P1\nM\n")
    body = f"FASTA input must be .fasta/.fa/.fas, got {name}"
    assert _refusal("mspathfindert", (bundle[0], bad)) == f"{_MSP} [inputs.reject_unmatched]: {body}"


def test_mspathfindert_fasta_without_header(tmp_path: Path, bundle: tuple[Path, Path, Path]) -> None:
    bad = _file(tmp_path / "plain.fasta", b"MPEPTIDE\n")
    body = "FASTA input does not look like FASTA: plain.fasta"
    assert _refusal("mspathfindert", (bundle[0], bad)) == f"{_MSP} [fasta.header]: {body}"


@pytest.mark.parametrize(
    ("setup", "detail"),
    [("missing", "{p} does not exist"), ("empty", "{p} is empty"), ("dir", "{p} is not a file")],
)
def test_mspathfindert_feature_existence_refusals(
    tmp_path: Path, bundle: tuple[Path, Path, Path], setup: str, detail: str,
) -> None:
    feat = tmp_path / "f.ms1ft"
    if setup == "empty":
        feat.write_bytes(b"")
    elif setup == "dir":
        feat.mkdir()
    body = "mspathfindert input validation failed: " + detail.format(p=feat)
    assert _refusal("mspathfindert", (*bundle[:2], feat)) == f"{_MSP} [inputs.feature.exists]: {body}"


@pytest.mark.parametrize("name", ("f.tsv", "f.JSON"))
def test_mspathfindert_feature_wrong_extension(tmp_path: Path, bundle: tuple[Path, Path, Path], name: str) -> None:
    bad = _file(tmp_path / name)
    suffix = bad.suffix.lower()
    body = f"mspathfindert input validation failed: feature file must be .ms1ft/.csv/.msalign (got {suffix})"
    assert _refusal("mspathfindert", (*bundle[:2], bad)) == f"{_MSP} [inputs.reject_unmatched]: {body}"


@pytest.mark.parametrize("name", ("f.ms1ft", "f.csv", "f.MSALIGN"))
def test_mspathfindert_feature_csv_and_msalign_still_accepted(
    tmp_path: Path, bundle: tuple[Path, Path, Path], name: str,
) -> None:
    checks.validate_inputs(TOOL_SPECS["mspathfindert"], (*bundle[:2], _file(tmp_path / name)), {})


def test_mspathfindert_feature_csv_is_not_advertised_as_an_input_extension() -> None:
    by_role = {slot.role: slot for slot in TOOL_SPECS["mspathfindert"].inputs}
    assert by_role["feature"].extensions == (".ms1ft",)


@pytest.mark.parametrize(
    ("names", "body"),
    [
        (("a.pbf", "b.pbf", "db.fasta"),
         "mspathfindert input validation failed: expected one spectrum file (.pbf/.mzML/.raw), "
         "got ['a.pbf', 'b.pbf']"),
        (("a.pbf", "db.fasta", "db2.fa"),
         "mspathfindert input validation failed: expected one FASTA database, got ['db.fasta', 'db2.fa']"),
        (("a.pbf", "a.ms1ft", "b.csv"),
         "mspathfindert input validation failed: expected at most one feature file, got ['a.ms1ft', 'b.csv']"),
    ],
)
def test_mspathfindert_duplicate_roles_are_refused(tmp_path: Path, names: tuple[str, ...], body: str) -> None:
    inputs = tuple(_file(tmp_path / n, b">P\nM\n") for n in names)
    group = {"spectrum": "spectra", "FASTA": "database", "feature": "feature"}
    rule = next(f"inputs.groups.{g}" for word, g in group.items() if word in body)
    assert _refusal("mspathfindert", inputs) == f"{_MSP} [{rule}]: {body}"


def test_mspathfindert_without_database_is_refused(tmp_path: Path, bundle: tuple[Path, Path, Path]) -> None:
    body = (
        "mspathfindert input validation failed: no FASTA database (.fasta/.fa/.fas) "
        "among ['a.pbf', 'a.ms1ft']"
    )
    assert _refusal("mspathfindert", (bundle[0], bundle[2])) == f"{_MSP} [inputs.groups.database]: {body}"


def test_mspathfindert_binds_by_type_not_position(tmp_path: Path, bundle: tuple[Path, Path, Path]) -> None:
    checks.validate_inputs(TOOL_SPECS["mspathfindert"], (bundle[1], bundle[2], bundle[0]), {})


def test_mspathfindert_without_spectrum_names_the_inputs(tmp_path: Path) -> None:
    a = _file(tmp_path / "db.fasta", b">P\nM\n")
    b = _file(tmp_path / "a.ms1ft")
    body = "mspathfindert input validation failed: no spectrum file (.pbf/.mzML/.raw) among ['db.fasta', 'a.ms1ft']"
    assert _refusal("mspathfindert", (a, b)) == f"{_MSP} [inputs.groups.spectra]: {body}"


# ── promex: suffix lowercased as the old hook did ────────────────────────


def test_promex_unsupported_extension_is_lowercased(tmp_path: Path) -> None:
    bad = _file(tmp_path / "a.MGF")
    body = "promex input validation failed: unsupported extension: .mgf"
    assert _refusal("promex", (bad,)) == f"step 'promex' [inputs.reject_unmatched]: {body}"
