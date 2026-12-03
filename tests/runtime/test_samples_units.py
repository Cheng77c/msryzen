"""P3-A2: the pieces around the pairing — attribution rules, the loader's reserved word, the
preflight and path budget of a run with a manifest, and what a tab with a manifest never gets."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.runtime.samples import (AMBIGUOUS, OWNED, SHARED, SampleSet, attribute,
                                           input_stems, split_products)
from topdown_agent.templates.loader import TemplateValidationError
from topdown_agent.templates.loader import validate as validate_template
from topdown_agent.templates.semantic_preflight import preflight_template
from tests.helpers.state import make_job_store


def stems(*keys: str) -> dict:
    return {k: frozenset({k}) for k in keys}


# ── attribution: the boundary, the modifier, the refusal ─────────────────────

@pytest.mark.parametrize("name,owner", [
    ("A1.pin", "A1"), ("A10.pin", "A10"), ("interact-A1.pep.xml", "A1"), ("interact-A10.pepXML", "A10"),
    ("A1_percolator_target.pin", "A1"), ("HeLa.rep2.pin", "HeLa.rep2"), ("a1.pin", "A1"),
])
def test_a_product_belongs_to_the_longest_stem_at_a_boundary(name: str, owner: str) -> None:
    assert attribute(name, stems("A1", "A10", "HeLa.rep1", "HeLa.rep2")) == (OWNED, owner)


def test_a_file_no_stem_claims_is_shared_and_two_samples_with_one_stem_are_refused() -> None:
    assert attribute("db.fasta", stems("A1")) == (SHARED, None)
    assert attribute("A11.pin", stems("A1")) == (SHARED, None)          # A1 does not claim A11
    both = {"x": frozenset({"a_x", "b_x"})}
    assert attribute("x.pin", both) == (AMBIGUOUS, None)
    taken, unclear = split_products(["x.pin", "db.fasta"], both, "a_x")
    assert taken == ["db.fasta"] and unclear == ["x.pin"]


def test_inputs_are_owned_exactly_where_known_and_by_name_otherwise(tmp_path: Path) -> None:
    ss = SampleSet.build(["N07", "A1"], [str(tmp_path / "sampleN07.raw"), str(tmp_path / "A1.raw")])
    # the converter's product of N07 is named after the file, not the key: the owner is known
    got = input_stems([str(tmp_path / "out" / "sampleN07.mzML"), str(tmp_path / "A1.raw"), "/x/db.fasta"],
                      ss, {str(tmp_path / "out" / "sampleN07.mzML"): "N07"})
    assert got == {"sampleN07": frozenset({"N07"}), "A1": frozenset({"A1"})}


def test_the_manifest_file_is_found_whatever_the_spelling(tmp_path: Path) -> None:
    ss = SampleSet.build(["S"], [str(tmp_path / "d" / "S.raw")])
    assert ss.key_of_file(str(tmp_path / "d" / ".." / "d" / "S.raw")) == "S"
    assert ss.key_of_file(str(tmp_path / "other.raw")) is None


# ── loader ───────────────────────────────────────────────────────────────────

def _tpl(steps: list[dict], edges: list[dict] | None = None):
    return validate_template({"id": "t", "label": "t", "description": "d", "steps": steps,
                              "edges": edges or [], "schema_version": 1}, origin="user")


def test_map_over_samples_loads_and_the_word_is_reserved_as_a_step_id() -> None:
    t = _tpl([{"step_id": "c", "tool": "msconvert", "map_over": "samples"}])
    assert t.steps[0].map_over == "samples"
    with pytest.raises(TemplateValidationError, match="RESERVED_STEP_ID"):
        _tpl([{"step_id": "samples", "tool": "msconvert"}])


# ── preflight ────────────────────────────────────────────────────────────────

def _codes(r) -> list[str]:
    return [e.code for e in r.errors]


def test_a_manifest_run_has_no_first_dot_clash_and_a_sample_step_needs_a_manifest() -> None:
    t = _tpl([{"step_id": "c", "tool": "msconvert", "map_over": "samples"}])
    raws = ["/d/HeLa.rep1.mzML", "/d/HeLa.rep2.mzML", "/d/HeLa.rep3.mzML"]
    with_m = preflight_template(t, raw_paths=raws, submitting=True, has_samples=True)
    assert "SHARD_KEY_CLASH" not in _codes(with_m) and "SAMPLES_REQUIRED" not in _codes(with_m)
    without = preflight_template(t, raw_paths=raws, submitting=True)
    assert "SAMPLES_REQUIRED" in _codes(without)
    draft = preflight_template(t, raw_paths=raws, submitting=False)
    assert "SAMPLES_REQUIRED" not in _codes(draft) and "SAMPLES_REQUIRED" in [w.code for w in draft.warnings]


def test_two_files_with_one_name_clash_only_for_a_step_that_reads_them_all() -> None:
    raws = ["/a/x.mzML", "/b/x.mzML"]
    sharded = _tpl([{"step_id": "c", "tool": "msconvert", "map_over": "samples"}])
    assert "INPUT_NAME_CLASH" not in _codes(preflight_template(sharded, raw_paths=raws, submitting=True, has_samples=True))
    one_shot = _tpl([{"step_id": "s", "tool": "msfragger-closed"}])
    assert "INPUT_NAME_CLASH" in _codes(preflight_template(one_shot, raw_paths=raws, submitting=True, has_samples=True))
    # no manifest: the old rule, unchanged
    assert "INPUT_NAME_CLASH" in _codes(preflight_template(sharded, raw_paths=raws, submitting=True))


# ── path budget ──────────────────────────────────────────────────────────────

def test_the_path_budget_counts_the_sample_keys_not_the_first_dot() -> None:
    # Sample keys derived from file names preserve the full stem across Wine shard dirs
    from topdown_agent.service.specs import TOOL_SPECS
    from topdown_agent.service.submit_guard import plan_wine_steps
    t = _tpl([{"step_id": "c", "tool": "msconvert", "map_over": "samples"}])
    key = "HeLa.replicate_one_with_a_very_long_name"
    old = plan_wine_steps(t, TOOL_SPECS, "/w", [f"/d/{key}.mzML", "/d/HeLa.b.mzML"])
    new = plan_wine_steps(t, TOOL_SPECS, "/w", [f"/d/{key}.mzML", "/d/HeLa.b.mzML"], sample_keys=[key, "HeLa.b"])
    assert [s.step_dir for s in old] == [s.step_dir for s in new]


# ── a tab with a manifest never gets raw_paths written to it ─────────────────

@pytest.mark.asyncio
async def test_raw_paths_are_not_written_to_a_tab_that_has_a_manifest(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    try:
        tab = {"tab_id": "t1", "panel": "bottom-up", "steps": [], "edges": []}
        doc = {"schema_version": 3, "active_tab_id": "t1", "tabs": [
            {**tab, "samples": {"manifest_id": "sm-1", "version": 1, "excluded": []}},
            {**tab, "tab_id": "t2"}]}
        await store.save_graph_doc("th", doc, base_version=0)
        assert await store.update_graph_tab("th", "bottom-up", "t1", {"raw_paths": ["/x.raw"], "fasta_path": "/db.fasta"})
        assert await store.update_graph_tab("th", "bottom-up", "t2", {"raw_paths": ["/x.raw"]})
        got = {t["tab_id"]: t for t in (await store.get_graph_doc("th"))["tabs"]}
        assert "raw_paths" not in got["t1"] and got["t1"]["fasta_path"] == "/db.fasta"
        assert got["t2"]["raw_paths"] == ["/x.raw"]               # a tab with no manifest: as before
    finally:
        await store.close()
