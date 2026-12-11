"""Per-suite tests split from tests/runtime/test_samples_aggregate_fix1.py."""
from __future__ import annotations

import hashlib

import pytest

from tests.runtime.test_samples_aggregate import (  # noqa: F401  reason: pytest fixtures and helpers imported by name
    FASTA,
    PLEXES,
    TH,
    TMT,
    Rig,
    _files,
    _row,
    _set,
    store,
)
from tests.runtime.test_samples_aggregate_fix1 import ISO
from topdown_agent.runtime import sample_derive as sd
from topdown_agent.runtime.identity import build_identity, effective_params
from topdown_agent.service import checks
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS


def _identity(entries):
    return build_identity(TOOL_SPECS["ionquant"], {"perform_isoquant": True, "annotation_by_group": entries}, [])

def _text_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]

def test_changing_an_annotation_file_in_place_changes_the_identity(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("ch1\tx\n")
    one = _identity([f"g1={f}"])
    f.write_text("ch1\ty\n")
    two = _identity([f"g1={f}"])
    assert one["key"] and two["key"] and one["key"] != two["key"]
    assert any(i["role"] == ["param", "annotation_by_group"] and i["ref"] == str(f) for i in two["inputs"])

def test_an_empty_annotation_by_group_is_not_part_of_the_identity():
    """so every IonQuant result cached before the parameter existed stays reusable"""
    assert "annotation_by_group" not in effective_params(TOOL_SPECS["ionquant"], {"perform_isoquant": True})
    assert "annotation_by_group" not in effective_params(TOOL_SPECS["ionquant"], {"annotation_by_group": []})
    assert "annotation_by_group" in effective_params(TOOL_SPECS["ionquant"], {"annotation_by_group": ["g=/x"]})

def test_a_derived_annotation_is_named_after_its_content(tmp_path):
    d = sd.derive("ionquant", {"perform_isoquant": True}, _set(TMT, PLEXES), tmp_path)
    for path, text in d.files.items():
        assert path.parent == tmp_path and path.name == f"{_text_hash(text)}.txt"

def test_the_same_manifest_derives_the_same_parameters_and_another_one_does_not(tmp_path):
    a = sd.derive("ionquant", {"perform_isoquant": True}, _set(TMT, PLEXES), tmp_path)
    b = sd.derive("ionquant", {"perform_isoquant": True}, _set(TMT, PLEXES), tmp_path)
    renamed = {k: dict(v, samples={**v["samples"], "ch1": f"other_{k}"}) for k, v in PLEXES.items()}
    c = sd.derive("ionquant", {"perform_isoquant": True}, _set(TMT, renamed), tmp_path)
    assert a.params == b.params and a.params != c.params

def test_writing_is_atomic_and_repairs_a_damaged_file(tmp_path):
    d = sd.derive("ionquant", {"perform_isoquant": True}, _set(TMT, PLEXES), tmp_path / "c")
    sd.write_files(d.files)
    (path, text), *_ = d.files.items()
    assert path.read_text() == text and [p.name for p in path.parent.iterdir() if p.suffix != ".txt"] == []
    path.write_text("damaged")                      # same name, wrong content
    sd.write_files(d.files)
    assert path.read_text() == text

def test_rule_annotation_by_group_present_even_empty_is_the_users(tmp_path):
    for mine in ([], ["g=/x.txt"]):
        assert sd.derive("ionquant", {**ISO, "annotation_by_group": mine}, _set(TMT, PLEXES), tmp_path).params == {}

def test_rule_a_set_annotation_file_beats_the_manifest_for_ionquant(tmp_path):
    assert sd.derive("ionquant", {**ISO, "annotation_file": "/my.txt"}, _set(TMT, PLEXES), tmp_path).params == {}
    assert "annotation_by_group" in sd.derive(
        "ionquant", {**ISO, "annotation_file": ""}, _set(TMT, PLEXES), tmp_path
    ).params

def test_rule_custom_report_groups_stop_ionquant_naming_groups_after_the_manifest(tmp_path):
    d = sd.derive("ionquant", ISO, _set(TMT, PLEXES), tmp_path, custom_groups=True)
    assert d.params == {} and d.files == {}

def test_an_explicit_annotation_by_group_is_checked_for_names_repeated_across_files(tmp_path):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("ch1\tctl\n")
    b.write_text("ch1\tctl\n")
    mz, psm1, psm2 = tmp_path / "x.mzML", tmp_path / "g1" / "psm.tsv", tmp_path / "g2" / "psm.tsv"
    mz.write_text("<mzML/>")
    for p in (psm1, psm2):
        p.parent.mkdir()
        p.write_text("Peptide\n")
    params = {n: pd.default for n, pd in TOOL_SPECS["ionquant"].param_defs.items() if pd.default is not None}
    params.update(ISO, annotation_by_group=[f"g1={a}", f"g2={b}"], _workspace_root=str(tmp_path))
    with pytest.raises(InputError, match="ctl"):
        checks.validate_inputs(TOOL_SPECS["ionquant"], (mz, psm1, psm2), params)
