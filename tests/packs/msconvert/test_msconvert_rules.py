"""Exact-message input validation tests for msconvert through checks.validate_inputs."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service import checks, input_rules_checks
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS

SPEC = TOOL_SPECS["msconvert"]
COLLECT = "step 'msconvert' [inputs.collect]: msconvert input validation failed: "
XML_BODY = '<?xml version="1.0"?><mzML/>'


def _refusal(tmp_path: Path, inputs: tuple[Path, ...]) -> str:
    with pytest.raises(InputError) as exc:
        checks.validate_inputs(SPEC, inputs, {})
    return str(exc.value).replace(str(tmp_path), "<T>")


def test_no_inputs_refused(tmp_path: Path) -> None:
    assert _refusal(tmp_path, ()) == (
        "step 'msconvert' [inputs.count]: msconvert input validation failed: "
        "msconvert requires at least one input"
    )


@pytest.mark.parametrize(("name", "create"), [
    ("a.mgf", True),
    ("missing.mgf", False),
    ("UPPER.MGF", True),
])
def test_unsupported_extension_refused(tmp_path: Path, name: str, create: bool) -> None:
    target = tmp_path / name
    if create:
        target.write_text("BEGIN IONS\n", encoding="utf-8")
    assert _refusal(tmp_path, (target,)) == COLLECT + "unsupported extension: .mgf"


def test_mzml_missing_refused(tmp_path: Path) -> None:
    assert _refusal(tmp_path, (tmp_path / "missing.mzML",)) == (
        COLLECT + "<T>/missing.mzML does not exist"
    )


def test_mzml_directory_refused(tmp_path: Path) -> None:
    target = tmp_path / "a.mzML"
    target.mkdir()
    assert _refusal(tmp_path, (target,)) == COLLECT + "<T>/a.mzML is not a file"


@pytest.mark.parametrize(("name", "kind", "expected"), [
    ("a.raw", "empty", "<T>/a.raw is empty"),
    ("a.raw", "missing", "<T>/a.raw does not exist"),
    ("a.raw", "dir", "<T>/a.raw is not a file"),
    ("a.wiff", "empty", "<T>/a.wiff is empty"),
    ("a.wiff", "missing", "<T>/a.wiff does not exist"),
])
def test_vendor_file_existence_refused(
    tmp_path: Path, name: str, kind: str, expected: str,
) -> None:
    target = tmp_path / name
    if kind == "empty":
        target.write_bytes(b"")
    elif kind == "dir":
        target.mkdir()
    assert _refusal(tmp_path, (target,)) == COLLECT + expected


@pytest.mark.parametrize(("kind", "expected"), [
    ("missing", "<T>/a.d does not exist"),
    ("file", "<T>/a.d is not a directory"),
    ("empty_dir", "<T>/a.d is empty"),
])
def test_bruker_d_directory_refused(tmp_path: Path, kind: str, expected: str) -> None:
    target = tmp_path / "a.d"
    if kind == "file":
        target.write_bytes(b"x")
    elif kind == "empty_dir":
        target.mkdir()
    assert _refusal(tmp_path, (target,)) == COLLECT + expected


def test_duplicate_basename_refused(tmp_path: Path) -> None:
    p = tmp_path / "p" / "x.mzML"
    q = tmp_path / "q" / "x.mzML"
    p.parent.mkdir()
    q.parent.mkdir()
    p.write_text(XML_BODY, encoding="utf-8")
    q.write_text(XML_BODY, encoding="utf-8")
    assert _refusal(tmp_path, (p, q)) == (
        "step 'msconvert' [inputs.unique_basenames]: "
        "msconvert input validation failed: input files must have unique basenames"
    )


@pytest.mark.parametrize("name", ["a.mzML", "a.mzXML"])
def test_empty_xml_input_aggregates_empty_and_missing_header(tmp_path: Path, name: str) -> None:
    target = tmp_path / name
    target.write_text("", encoding="utf-8")
    assert _refusal(tmp_path, (target,)) == (
        COLLECT + f"<T>/{name} is empty; XML header missing"
    )


@pytest.mark.parametrize("name", ["a.mzML", "a.mzXML"])
def test_xml_input_without_header_refused(tmp_path: Path, name: str) -> None:
    target = tmp_path / name
    target.write_text("not xml at all\n", encoding="utf-8")
    assert _refusal(tmp_path, (target,)) == COLLECT + "XML header missing"


def test_mixed_multi_input_aggregates_and_short_circuits_missing(tmp_path: Path) -> None:
    missing = tmp_path / "missing.mzML"
    empty = tmp_path / "empty.mzML"
    empty.write_bytes(b"")
    bad_xml = tmp_path / "bad.mzXML"
    bad_xml.write_text("not xml\n", encoding="utf-8")
    bad_ext = tmp_path / "bad.mgf"
    bad_ext.write_text("BEGIN IONS\n", encoding="utf-8")
    assert _refusal(tmp_path, (missing, empty, bad_xml, bad_ext)) == (
        COLLECT
        + "<T>/missing.mzML does not exist; <T>/empty.mzML is empty; "
        + "XML header missing; XML header missing; unsupported extension: .mgf"
    )


def test_valid_inputs_accepted(tmp_path: Path) -> None:
    raw = tmp_path / "s1.raw"
    raw.write_bytes(b"RAW")
    wiff = tmp_path / "s2.wiff"
    wiff.write_bytes(b"WIFF")
    bruker = tmp_path / "s3.d"
    bruker.mkdir()
    (bruker / "analysis.tdf").write_bytes(b"tdf")
    mzml = tmp_path / "Run1.MZML"
    mzml.write_text(XML_BODY, encoding="utf-8")
    mzxml = tmp_path / "s4.mzXML"
    mzxml.write_text(XML_BODY, encoding="utf-8")
    checks.validate_inputs(SPEC, (raw, wiff, bruker, mzml, mzxml), {})


def test_spectra_group_required_and_open_formats_keep_place_path() -> None:
    assert input_rules_checks.declared_required_groups(SPEC) == ("spectra",)
    assert SPEC.pack is not None
    assert "required_groups" not in SPEC.pack.meta
    places = {slot["role"]: slot.get("place") for slot in SPEC.pack.meta["inputs"]}
    assert places["spectra_mzml"] == "path"
    assert places["spectra_mzxml"] == "path"
