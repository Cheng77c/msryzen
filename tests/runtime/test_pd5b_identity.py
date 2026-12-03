"""PD-5 B: the step identity (M2) carries the library each step really used, so a
chain's result is never handed to a chain on another library, and a library whose
content changed is not reused."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.runtime import identity as ident
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service.specs import TOOL_SPECS


def _inputs(*paths: Path) -> list[InputSpec]:
    return [InputSpec(path=str(p), input_type=InputType.EXTERNAL if p.suffix == ".fasta"
                      else InputType.PRIMARY, name=p.stem) for p in paths]


def _files(tmp_path: Path) -> dict[str, Path]:
    out = {}
    for name, text in (("a.pepXML", "<x/>"), ("full.fasta", ">p\nAAAA\n"), ("half.fasta", ">p\nCCCC\n")):
        out[name] = tmp_path / name
        out[name].write_text(text)
    return out


@pytest.fixture(autouse=True)
def _programs(installed_programs) -> None:
    installed_programs("peptideprophet", "msfragger-closed")


def _key(tool: str, params: dict, *paths: Path):
    doc = ident.build_identity(TOOL_SPECS[tool], params, _inputs(*paths))
    return doc["key"]


def test_validators_on_two_libraries_have_two_identities(tmp_path) -> None:
    f = _files(tmp_path)
    full = _key("peptideprophet", {}, f["a.pepXML"], f["full.fasta"])
    half = _key("peptideprophet", {}, f["a.pepXML"], f["half.fasta"])
    assert full and half and full != half
    assert full == _key("peptideprophet", {}, f["a.pepXML"], f["full.fasta"])   # ⑰ same library: same key


def test_a_library_whose_content_changed_is_a_new_identity(tmp_path) -> None:
    f = _files(tmp_path)
    before = _key("peptideprophet", {}, f["a.pepXML"], f["full.fasta"])
    f["full.fasta"].write_text(">p\nAAAAGG\n")
    assert _key("peptideprophet", {}, f["a.pepXML"], f["full.fasta"]) != before


def test_searches_on_two_libraries_have_two_identities_and_follow_content(tmp_path) -> None:
    f = _files(tmp_path)
    mz = tmp_path / "a.mzML"
    mz.write_text("<mzML/>")
    full = _key("msfragger-closed", {"database_path": str(f["full.fasta"])}, mz)
    half = _key("msfragger-closed", {"database_path": str(f["half.fasta"])}, mz)
    assert full and half and full != half
    f["full.fasta"].write_text(">p\nAAAAGG\n")
    assert _key("msfragger-closed", {"database_path": str(f["full.fasta"])}, mz) != full
