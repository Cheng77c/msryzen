"""R1-AGENT9 (DEC-115): edit_workflow judges the batch by its end state; unknown extra_params keys warn.

Shapes from G3-AGENT's second round (24 runs): 3x propose_samples and set_map_over 'samples' in one
batch (two never retried and ended red), 1x set_map_over before set_samples, 3x bind_input role
'input', 2x a non-ASCII experiment name, and 'psm_fdr = 0.05' accepted silently in extra_params.
"""
from __future__ import annotations

import pytest

from tests.agent.test_edit_workflow import _edit, _tab, adapter  # noqa: F401  (fixture)
from tests.agent.test_edit_workflow_map_over_samples import CHAIN, KEYS, SET, _manifest
from tests.runtime.test_samples_pairing import _files

ROWS = [{"sample_key": k, "file": f"数据/{k}.mzML"} for k in KEYS]
PROPOSE = {"op": "propose_samples", "name": "cohort", "rows": ROWS}


# ── 1. the sample list and the fan-out axis: the end state of the batch decides ──────────────────

@pytest.mark.asyncio
async def test_a_list_proposed_in_the_same_batch_before_the_axis_is_accepted(adapter) -> None:  # noqa: F811
    env = await _edit(adapter, [*CHAIN, PROPOSE, SET])
    assert env["ok"] is True, env
    tab = await _tab(adapter, env["data"]["tab_id"])
    assert next(s for s in tab["steps"] if s["step_id"] == "rescore")["map_over"] == "samples"
    entry = next(a for a in env["data"]["applied"] if a["op"] == "set_map_over")
    assert "set_samples" in entry["note"] and "确认" in entry["note"], entry
    prop = next(a for a in env["data"]["applied"] if a["op"] == "propose_samples")
    assert prop["status"] == "proposed" and prop["manifest_id"], prop


@pytest.mark.asyncio
async def test_the_axis_before_the_proposal_in_the_same_batch_is_accepted_too(adapter) -> None:  # noqa: F811
    env = await _edit(adapter, [*CHAIN, SET, PROPOSE])
    assert env["ok"] is True, env


@pytest.mark.asyncio
async def test_the_axis_before_set_samples_in_the_same_batch_is_accepted(adapter, tmp_path) -> None:  # noqa: F811
    f = _files(tmp_path, {f"{k}.raw": k for k in KEYS})
    rec = await _manifest(adapter, {k: f[f"{k}.raw"] for k in KEYS}, confirm=True)
    use = {"op": "set_samples", "manifest_id": rec["manifest_id"], "version": rec["version"]}
    env = await _edit(adapter, [*CHAIN, SET, use])
    assert env["ok"] is True, env
    tab = await _tab(adapter, env["data"]["tab_id"])
    assert tab["samples"]["manifest_id"] == rec["manifest_id"]
    assert next(s for s in tab["steps"] if s["step_id"] == "rescore")["map_over"] == "samples"


@pytest.mark.asyncio
async def test_a_batch_whose_end_state_has_the_axis_but_no_list_is_refused_and_says_how_to_fix(adapter) -> None:  # noqa: F811
    env = await _edit(adapter, CHAIN)
    tab_id = env["data"]["tab_id"]
    before = await _tab(adapter, tab_id)
    env = await _edit(adapter, [SET], tab_id)
    assert env["ok"] is False and env["error_code"] == "INVALID_OP", env
    assert env["data"]["reason"] == "SAMPLES_REQUIRED" and env["data"]["op_index"] == 0, env
    assert "这一批" in env["message"] and "propose_samples" in env["message"] and "set_samples" in env["message"]
    assert await _tab(adapter, tab_id) == before


@pytest.mark.asyncio
async def test_an_axis_set_and_cleared_in_one_batch_needs_no_list(adapter) -> None:  # noqa: F811
    env = await _edit(adapter, [*CHAIN, SET, {**SET, "map_over": None}])
    assert env["ok"] is True, env


@pytest.mark.asyncio
async def test_the_run_still_waits_for_a_confirmed_list(adapter) -> None:  # noqa: F811
    env = await _edit(adapter, [*CHAIN, PROPOSE, SET])
    warned = [w for w in env["data"]["preflight"]["warnings"] if w.get("code") == "SAMPLES_REQUIRED"]
    assert warned, env["data"]["preflight"]
    tab = await _tab(adapter, env["data"]["tab_id"])
    assert not tab.get("samples")          # nothing bound for the user: the run gate is unchanged


# ── 2. bind_input role 'input' ────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_role_input_on_a_one_slot_tool_binds_that_slot(adapter) -> None:  # noqa: F811
    env = await _edit(adapter, [{"op": "add_step", "step_id": "d", "tool": "flashdeconv"},
                                {"op": "bind_input", "step_id": "d", "role": "input", "source": "workflow.raw"}])
    assert env["ok"] is True, env
    entry = env["data"]["applied"][-1]
    assert entry["role"] == "spectra", entry
    tab = await _tab(adapter, env["data"]["tab_id"])
    assert tab["steps"][0]["inputs"] == {"spectra": {"from": "workflow.raw"}}


@pytest.mark.asyncio
async def test_role_input_on_a_many_slot_tool_is_refused_and_lists_the_roles(adapter) -> None:  # noqa: F811
    env = await _edit(adapter, [{"op": "add_step", "step_id": "c", "tool": "msconvert"},
                                {"op": "bind_input", "step_id": "c", "role": "input", "source": "workflow.raw"}])
    assert env["ok"] is False and env["data"]["field"] == "role", env
    for role in ("spectra", "spectra_mzml", "spectra_mzxml"):
        assert role in env["message"], env["message"]


@pytest.mark.asyncio
async def test_another_wrong_role_on_a_one_slot_tool_is_still_refused(adapter) -> None:  # noqa: F811
    env = await _edit(adapter, [{"op": "add_step", "step_id": "d", "tool": "flashdeconv"},
                                {"op": "bind_input", "step_id": "d", "role": "banana", "source": "workflow.raw"}])
    assert env["ok"] is False and "spectra" in env["message"], env


# ── 3. experiment names ───────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_the_experiment_refusal_names_the_characters_and_gives_a_valid_example(adapter) -> None:  # noqa: F811
    from topdown_agent.runtime import sample_manifest as sm
    env = await _edit(adapter, [{"op": "propose_samples", "name": "n", "rows": [
        {"sample_key": "A1", "file": "数据/A1.mzML", "experiment": "对照组"}]}])
    assert env["ok"] is False, env
    msg = env["message"]
    assert "只能含英文字母、数字" in msg and "示例" in msg and "condition" in msg, msg
    example = msg.split("示例：", 1)[1].split("）")[0].split("、")[0]
    assert not sm._bad_name(example, ascii_only=True), example     # the example itself passes
    assert msg.count("示例") == 1, msg


# ── 4. extra_params: keys the tool does not declare ──────────────────────────────────────────────

def _warns(env: dict) -> list[dict]:
    return [w for a in env["data"]["applied"] for w in a.get("warnings", [])
            if w.get("code") == "EXTRA_PARAM_UNKNOWN"]


@pytest.mark.asyncio
async def test_an_undeclared_extra_params_key_warns_and_is_still_applied(adapter) -> None:  # noqa: F811
    env = await _edit(adapter, [{"op": "add_step", "step_id": "s", "tool": "msfragger-closed",
                                 "params": {"extra_params": "psm_fdr = 0.05"}}])
    assert env["ok"] is True, env                                     # not blocked
    (w,) = _warns(env)
    assert w["key"] == "psm_fdr" and "可能不会生效" in w["message"] and "msfragger-closed" in w["message"], w
    tab = await _tab(adapter, env["data"]["tab_id"])
    assert tab["steps"][0]["params"]["extra_params"] == "psm_fdr = 0.05"   # kept as written


@pytest.mark.asyncio
async def test_set_params_warns_too_and_lists_similar_declared_parameters(adapter) -> None:  # noqa: F811
    env = await _edit(adapter, [{"op": "add_step", "step_id": "s", "tool": "msfragger-closed"}])
    env = await _edit(adapter, [{"op": "set_params", "step_id": "s",
                                 "params": {"extra_params": "fragment_tolerance = 20;precursor_true_tolerance = 10"}}],
                      env["data"]["tab_id"])
    assert env["ok"] is True, env
    (w,) = _warns(env)                                                # the alias key is known: no warning
    assert w["key"] == "fragment_tolerance" and "fragment_tolerance_ppm" in w["similar"], w


@pytest.mark.asyncio
async def test_known_keys_and_other_tools_extra_params_do_not_warn(adapter) -> None:  # noqa: F811
    env = await _edit(adapter, [
        {"op": "add_step", "step_id": "s", "tool": "msfragger-closed",
         "params": {"extra_params": "precursor_true_tolerance = 10; digest_mass_range = 500 5000; isotope_error = 0/1"}},
        {"op": "add_step", "step_id": "m", "tool": "msconvert", "params": {"output_format": "mzXML"}}])
    assert env["ok"] is True and _warns(env) == [], env


# ── fix1: extra_params checked against the tool's own file template ──────────────────────────────

def _undeclared_template_key() -> str:
    from topdown_agent.runtime import extra_keys
    from topdown_agent.service.specs import TOOL_SPECS
    spec = TOOL_SPECS["msfragger-closed"]
    key = next(k for k in sorted(extra_keys.file_keys(spec))
               if k not in spec.param_defs and not extra_keys.target(spec, k) and not extra_keys.is_conflict(spec, k))
    return key


@pytest.mark.asyncio
async def test_a_key_the_template_has_but_no_parameter_declares_does_not_warn(adapter) -> None:  # noqa: F811
    key = _undeclared_template_key()
    env = await _edit(adapter, [{"op": "add_step", "step_id": "s", "tool": "msfragger-closed",
                                 "params": {"extra_params": f"{key} = 1"}}])
    assert env["ok"] is True and _warns(env) == [], (key, env)


@pytest.mark.asyncio
async def test_a_key_the_template_lacks_warns_that_it_has_no_effect(adapter) -> None:  # noqa: F811
    env = await _edit(adapter, [{"op": "add_step", "step_id": "s", "tool": "msfragger-closed",
                                 "params": {"extra_params": "psm_fdr = 0.05"}}])
    (w,) = _warns(env)
    assert w["key"] == "psm_fdr" and w["checked"] is True and "可能不会生效" in w["message"], w


@pytest.mark.asyncio
async def test_a_tool_without_a_template_says_it_cannot_check_and_does_not_claim_no_effect(adapter) -> None:  # noqa: F811
    env = await _edit(adapter, [{"op": "add_step", "step_id": "b", "tool": "msbooster",
                                 "params": {"extra_params": "someKeyNobodyKnows = 1"}}])
    assert env["ok"] is True, env
    (w,) = _warns(env)
    assert w["checked"] is False and "无法核对" in w["message"] and "不会生效" not in w["message"], w


# ── fix1: bind_input role 'input' on a many-slot tool, decided by the files' kind ────────────────

MIXED = {"op": "propose_samples", "name": "m", "files": ["数据/Ctrl_1.mzML", "数据/Ctrl_2.mzML", "数据/Trt_1.d"]}
MZML = {"op": "propose_samples", "name": "m", "files": ["数据/a.mzML", "数据/b.MZML"]}
ADD = {"op": "add_step", "step_id": "convert_mzxml", "tool": "msconvert", "params": {"output_format": "mzXML"}}
BIND = {"op": "bind_input", "step_id": "convert_mzxml", "role": "input", "source": "workflow.raw"}


@pytest.mark.asyncio
async def test_role_input_binds_the_one_slot_the_files_of_the_batch_fit(adapter) -> None:  # noqa: F811
    env = await _edit(adapter, [ADD, BIND, MZML])
    assert env["ok"] is True, env
    assert next(a for a in env["data"]["applied"] if a["op"] == "bind_input")["role"] == "spectra_mzml"


@pytest.mark.asyncio
async def test_role_input_with_mixed_formats_is_refused_naming_the_slots_the_files_need(adapter) -> None:  # noqa: F811
    # dp-mixed-format r1/r2: two .mzML and one .d under msconvert
    env = await _edit(adapter, [ADD, BIND, MIXED])
    assert env["ok"] is False and env["data"]["field"] == "role", env
    msg = env["message"]
    assert "spectra_mzml (.mzML)" in msg and "spectra_bruker_d (.d)" in msg, msg
    assert "need: spectra_mzml, spectra_bruker_d" in msg, msg


@pytest.mark.asyncio
async def test_role_input_binds_by_the_files_of_the_referenced_list(adapter, tmp_path) -> None:  # noqa: F811
    f = _files(tmp_path, {f"{k}.raw": k for k in KEYS})
    rec = await _manifest(adapter, {k: f[f"{k}.raw"] for k in KEYS}, confirm=True)
    env = await _edit(adapter, [ADD, {"op": "set_samples", "manifest_id": rec["manifest_id"],
                                      "version": rec["version"]}, BIND])
    assert env["ok"] is True, env
    assert next(a for a in env["data"]["applied"] if a["op"] == "bind_input")["role"] == "spectra"


@pytest.mark.asyncio
async def test_role_input_with_no_file_known_is_refused_and_lists_slots_with_extensions(adapter) -> None:  # noqa: F811
    env = await _edit(adapter, [ADD, BIND])
    assert env["ok"] is False and "spectra_wiff (.wiff)" in env["message"], env


@pytest.mark.asyncio
async def test_role_input_with_a_file_no_slot_takes_is_refused(adapter) -> None:  # noqa: F811
    env = await _edit(adapter, [ADD, BIND, {"op": "propose_samples", "name": "m", "files": ["数据/a.txt"]}])
    assert env["ok"] is False, env


# ── fix2: review FABLE-1 ──────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("tool", ["msfragger-closed", "msconvert"])
async def test_role_input_from_a_fasta_source_is_not_bound_by_the_spectra_files(adapter, tool) -> None:  # noqa: F811
    # PROBE-A / PROBE-B: spectra files in the batch must not pick a slot for a fasta
    env = await _edit(adapter, [{"op": "add_step", "step_id": "s", "tool": tool}, MZML,
                                {"op": "bind_input", "step_id": "s", "role": "input", "source": "workflow.fasta"}])
    assert env["ok"] is False and env["data"]["field"] == "role", env
    assert "need:" not in env["message"], env["message"]


@pytest.mark.asyncio
async def test_a_commented_out_template_key_and_a_4_4_key_do_not_warn(adapter) -> None:  # noqa: F811
    env = await _edit(adapter, [{"op": "add_step", "step_id": "s", "tool": "msfragger-closed",
                                 "params": {"extra_params": "variable_mod_10 = 15.99 M 1; add_topN_complementary = 3"}}])
    assert env["ok"] is True and _warns(env) == [], env


@pytest.mark.asyncio
async def test_the_warning_says_may_not_and_does_not_assert(adapter) -> None:  # noqa: F811
    env = await _edit(adapter, [{"op": "add_step", "step_id": "s", "tool": "msfragger-closed",
                                 "params": {"extra_params": "psm_fdr = 0.05"}}])
    (w,) = _warns(env)
    assert "可能不会生效" in w["message"] and "写在这里不会生效" not in w["message"], w


@pytest.mark.asyncio
async def test_unchecked_keys_get_no_misleading_suggestion(adapter) -> None:  # noqa: F811
    keys = "calibrateNCE = 1; minIntensity = 5; ditherPercent = 0.1"
    env = await _edit(adapter, [{"op": "add_step", "step_id": "b", "tool": "msbooster",
                                 "params": {"extra_params": keys}}])
    ws = _warns(env)
    assert {w["key"] for w in ws} == {"calibrateNCE", "minIntensity", "ditherPercent"}, ws
    for w in ws:
        assert w["similar"] == [] and "ppm_tolerance" not in w["message"], w
        assert "别的步骤" not in w["message"] and "无法核对" in w["message"], w


def test_an_extension_that_fits_several_slots_decides_nothing() -> None:
    from types import SimpleNamespace as NS
    from topdown_agent.agent.tools.edit_workflow import _slots_for_files
    two = [NS(role="a", extensions=(".mzML",)), NS(role="b", extensions=(".mzML", ".d"))]
    assert _slots_for_files(two, ["x.mzML"]) == []
    assert _slots_for_files(two, ["x.d"]) == ["b"]
