from __future__ import annotations

import pytest

from topdown_agent.service import runner
from topdown_agent.service.execution import engine
from topdown_agent.service.models import ToolResult, ToolServiceConfig
from topdown_agent.service.specs import TOOL_SPECS


@pytest.mark.asyncio
@pytest.mark.parametrize("with_file,stages", [
    (False, "Zero unexpected shift search - finished.\n"),
    (True, "Variable modifications BEGIN\nNeutral 12.5 K\nVariable modifications END\n"
           "Variable PTM search - started.\nVariable PTM search - finished.\n"),
    (True, ""),
])
async def test_run_record_distinguishes_requested_loaded_and_observed(tmp_path, monkeypatch, with_file, stages):
    params = {"variable_ptm_num": 2}
    if with_file:
        mod = tmp_path / "mods.txt"
        mod.write_text("Neutral,12.5,K,any,-1\n")
        params["variable_ptm_file_name"] = str(mod)
    log = tmp_path / "toppic_stdout.log"
    log.write_text(stages)

    async def inner(spec, inputs, out, params, config, execution, **kwargs):
        return ToolResult(tool=spec.name, run_id="neutral", status="completed", exit_code=0,
                          output_dir=str(out), output_files=(), params_used=params,
                          log_file=str(log), started_at="", finished_at="", duration_seconds=0.0)

    monkeypatch.setattr(engine, "run_step", inner)
    result = await runner.run_tool_process(TOOL_SPECS["toppic"], (), tmp_path, params, ToolServiceConfig())
    record = result.metadata["execution"].get("modifications")
    assert record is not None
    active = "Variable PTM search - started." in stages
    assert record["variable_search_executed"] is active
    assert bool(record["loaded_variable_modifications"]) is active
    assert ("variable_ptm" in record["observed_search_stages"]) is active
    assert bool(record["configured_variable_modifications"]) is with_file


def test_local_characterization_uses_the_engine_stage_name(tmp_path):
    from topdown_agent.service.modification_contract import modification_configuration, observe_modifications
    mod = tmp_path / "mods.txt"
    mod.write_text("Neutral,12.5,K,any,-1\n")
    log = tmp_path / "engine.log"
    log.write_text("Localization modifications BEGIN\nNeutral 12.5 K\nLocalization modifications END\n"
                   "PTM characterization - started.\nPTM characterization - finished.\n")
    record = observe_modifications(modification_configuration(TOOL_SPECS["toppic"], {"mod_file_name": str(mod)}), log)
    assert "local_ptm_characterization" in record["observed_search_stages"]
    assert record["loaded_local_modifications"] == record["configured_local_modifications"]
    assert record["load_verification"] == "engine_parameter_log"


@pytest.mark.parametrize("fixed,name,mass", [
    ("C57", "Carbamidomethylation", "57.0215"),
    ("C58", "Carboxymethylation", "58.0055"),
])
def test_builtin_fixed_mass_uses_official_log_precision(tmp_path, fixed, name, mass):
    from topdown_agent.service.modification_contract import modification_configuration, observe_modifications
    log = tmp_path / "engine.log"
    log.write_text(f"Fixed modifications BEGIN\n{name} {mass} C\nFixed modifications END\n")
    record = observe_modifications(modification_configuration(TOOL_SPECS["toppic"], {"fixed_mod": fixed}), log)
    assert record["loaded_fixed_modifications"] == record["configured_fixed_modifications"]
    assert record["load_verification"] == "engine_parameter_log"
