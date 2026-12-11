"""Empty optional sources appear in the editor's preflight before a run starts."""
from tests.agent.test_edit_workflow import _edit, _tab, adapter  # noqa: F401


async def test_empty_optional_source_returns_preflight_details(adapter):
    result = await _edit(adapter, [
        {"op": "add_step", "step_id": "upstream", "tool": "flashdeconv"},
        {"op": "add_step", "step_id": "convert", "tool": "msconvert"},
        {"op": "connect", "from": "upstream", "to": "convert"},
        {"op": "bind_input", "step_id": "convert", "role": "spectra_bruker_d",
         "source": "upstream.d"},
    ])
    assert result["ok"], result
    assert not result["data"]["ready_to_run"]
    preflight = result["data"]["preflight"]
    assert not preflight["valid"]
    error = next(e for e in preflight["errors"] if e["code"] == "EMPTY_INPUT_BINDING")
    assert error["field"] == "steps.convert.inputs.spectra_bruker_d"
    assert "upstream.d" in error["message"] and "bruker_d" in error["message"]
    assert "split" in error["message"] and "sample_keys" in error["message"]
    missing = next(m for m in preflight["missing"] if m["code"] == "EMPTY_INPUT_BINDING")
    assert missing["role"] == "spectra_bruker_d"
    tab = await _tab(adapter, result["data"]["tab_id"])
    assert tab["steps"][1]["inputs"]["spectra_bruker_d"] == {"from": "upstream.d"}
