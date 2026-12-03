"""ptm_lookup(op='protocol') returns cost tiers: a narrow first-run tier and the full configuration,
each with a relative compute estimate. The table stays materializable."""
from __future__ import annotations

import json

import pytest

from tests.agent.test_lookup_ptm import _get_tool, _make_minimal_adapter  # noqa: F401
from topdown_agent.runtime import ptm_loader as pl
from topdown_agent.runtime.ptm_format import parse_modifications

SCENARIOS = ("bacteria_archaea_standard", "eukaryote_standard", "histone", "phospho",
             "antibody_biopharma", "disease_state")


@pytest.fixture(autouse=True)
def _reset_cache() -> None:
    pl.reset_cache_for_tests()
    yield
    pl.reset_cache_for_tests()


async def _suggest(**kw) -> dict:
    tool = _get_tool(_make_minimal_adapter(), "ptm_lookup")
    return json.loads(await tool.coroutine(op="protocol", **kw))


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", SCENARIOS)
async def test_every_scenario_has_a_narrow_and_a_full_tier(scenario) -> None:
    env = await _suggest(scenario=scenario)
    data = env["data"]
    tiers = {t["tier"]: t for t in data["cost_tiers"]}
    assert set(tiers) >= {"narrow", "full"}
    assert data["recommended_tier"] == "narrow"
    narrow, full = tiers["narrow"], tiers["full"]
    assert narrow["relative_cost_band"] == "基准" and "relative_cost" not in narrow
    assert narrow["variable_ptm_num"] <= full["variable_ptm_num"]
    assert narrow["num_shift"] <= full["num_shift"]
    assert set(narrow["variable_ptm_ids"]) <= set(full["variable_ptm_ids"])
    assert all(t["estimated"] is True and t["cost_note"] for t in tiers.values())
    # the full tier is the existing configuration, unchanged
    assert full["num_shift"] == data["num_shift"] and full["variable_ptm_ids"] == data["variable_ptm_ids"]
    # each tier's table is a valid five-field table
    for t in tiers.values():
        if t["variable_ptm_file_content"]:
            assert parse_modifications(t["variable_ptm_file_content"]) == t["variable_modifications"]


@pytest.mark.asyncio
async def test_a_large_scenario_is_orders_of_magnitude_costlier_in_full() -> None:
    data = (await _suggest(scenario="histone"))["data"]
    tiers = {t["tier"]: t for t in data["cost_tiers"]}
    assert tiers["full"]["relative_cost_band"] == "≥100 倍"
    assert "上界" in tiers["full"]["cost_note"] and "非实测" in tiers["full"]["cost_note"]
    assert not any(ch.isdigit() for ch in tiers["full"]["relative_cost_band"].replace("1–10", "").replace("10–100", "").replace("100", ""))
    assert "estimate" in data["cost_basis"].lower() and "not measured" in data["cost_basis"].lower()


@pytest.mark.asyncio
async def test_materializing_defaults_to_the_narrow_tier_and_full_on_request(tmp_path, file_workspace) -> None:
    adapter = _make_minimal_adapter()
    config = await file_workspace(adapter, workspace=tmp_path)
    tool = _get_tool(adapter, "ptm_lookup")
    narrow = json.loads(await tool.ainvoke({"op": "protocol", "scenario": "histone", "output_path": "n.txt"}, config))
    full = json.loads(
        await tool.ainvoke({"op": "protocol", "scenario": "histone", "output_path": "f.txt", "tier": "full"}, config)
    )
    assert narrow["data"]["materialized_tier"] == "narrow" and full["data"]["materialized_tier"] == "full"
    n_rows = narrow["data"]["validation"]["rows"]
    assert n_rows < full["data"]["validation"]["rows"]
    assert narrow["data"]["workflow_params"]["variable_ptm_num"] < full["data"]["workflow_params"]["variable_ptm_num"]
    assert (tmp_path / "n.txt").read_text() != (tmp_path / "f.txt").read_text()


@pytest.mark.asyncio
async def test_unknown_tier_is_refused() -> None:
    env = await _suggest(scenario="histone", tier="huge")
    assert env["ok"] is False and env["error_code"] == "INVALID_TIER"


def _ids(env, tier):
    return next(t for t in env["data"]["cost_tiers"] if t["tier"] == tier)


@pytest.mark.asyncio
async def test_histone_narrow_keeps_the_acetyl_methyl_ladder_and_r_methyl() -> None:
    narrow = _ids(await _suggest(scenario="histone"), "narrow")
    ids = set(narrow["variable_ptm_ids"])
    # +42.011 (acetyl) vs +42.047 (trimethyl) can only be told apart with the whole K ladder listed
    assert {"acetyl_K", "methyl_K", "dimethyl_K", "trimethyl_K", "methyl_R", "dimethyl_R"} <= ids
    assert narrow["omitted_modifications"] == ["ubiquitin_GG"]
    assert "ubiquitin_GG" in narrow["cost_note"]
    assert narrow["rationale_cn"]


@pytest.mark.asyncio
async def test_antibody_narrow_keeps_deamidation_and_disease_names_what_it_omits() -> None:
    assert "deamidation" in _ids(await _suggest(scenario="antibody_biopharma"), "narrow")["variable_ptm_ids"]
    narrow = _ids(await _suggest(scenario="disease_state"), "narrow")
    assert narrow["omitted_modifications"] == ["ubiquitin_GG", "glycation_hex"]


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", SCENARIOS)
async def test_every_scenario_states_its_narrow_set_and_basis(scenario) -> None:
    spec = pl.load_dictionary()["scenarios"][scenario]
    assert spec["narrow_ptm_ids"] and spec["narrow_rationale_cn"]
    assert 1 <= spec["narrow_variable_ptm_num"] <= spec["variable_ptm_num"]
    assert spec["narrow_num_shift"] <= spec["num_shift"]
    narrow = _ids(await _suggest(scenario=scenario), "narrow")
    assert narrow["variable_ptm_ids"] == spec["narrow_ptm_ids"]
    assert narrow["variable_ptm_num"] == spec["narrow_variable_ptm_num"]


@pytest.mark.asyncio
async def test_top_level_fields_are_labelled_with_their_tier() -> None:
    env = await _suggest(scenario="histone")
    assert env["data"]["top_level_fields_tier"] == "full"
    assert "full tier" in env["message"] and "1e+" not in env["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["histone", "disease_state"])
async def test_narrow_rationale_cites_the_dictionary_caveats_not_the_skill_card(scenario) -> None:
    rationale = _ids(await _suggest(scenario=scenario), "narrow")["rationale_cn"]
    assert "卡内注明" not in rationale
    assert "caveats" in rationale
