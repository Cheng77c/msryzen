"""Declarative progress parsing and raw-bypass graph preflight contracts for DIA-NN."""
from __future__ import annotations

from datetime import datetime

from topdown_agent.service import checks
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.templates.loader import validate
from topdown_agent.templates.semantic_preflight import preflight_template


def test_parse_progress_emits_utc_timestamp_and_completed_status() -> None:
    spec = TOOL_SPECS["diann"]
    long_loading = "  [0:10] Loading spectral library " + ("y" * 220) + "  "
    running = checks.parse_progress(spec, long_loading, {}, "", 12.5)
    assert running is not None
    assert running.tool == "diann"
    assert running.status == "running"
    assert running.message == long_loading.strip()[:120]
    assert running.last_log_line == long_loading.strip()[:200]
    assert running.elapsed_seconds == 12.5
    assert running.timestamp
    assert datetime.fromisoformat(running.timestamp).tzinfo is not None

    done = checks.parse_progress(spec, "[2:12] Done", {}, "", 12.5)
    assert done is not None
    assert done.status == "completed"
    assert done.message == "[2:12] Done"
    assert done.timestamp
    assert datetime.fromisoformat(done.timestamp).tzinfo is not None

    assert checks.parse_progress(spec, "[0:01] DIA-NN 1.8.2 beta 8", {}, "", 12.5) is None


def test_preflight_requires_workflow_raw_after_spectral_library_builder() -> None:
    bad_template = validate(
        {
            "id": "diann-no-raw-bypass",
            "label": "DIA-NN no raw bypass",
            "description": "Missing workflow.raw binding after spectral library builder",
            "steps": [
                {"step_id": "library", "tool": "easypqp"},
                {"step_id": "quant", "tool": "diann"},
            ],
            "edges": [{"from": "library", "to": "quant"}],
        },
        origin="user",
    )
    issues = [i for i in preflight_template(bad_template).errors if i.code == "DIANN_RAW_BYPASS_REQUIRED"]
    assert len(issues) == 1
    assert issues[0].field == "steps.quant.inputs"
    assert issues[0].message == (
        "step 'quant' [DIANN_RAW_BYPASS_REQUIRED]: "
        "DIA-NN after EasyPQP must bind spectra from workflow.raw"
    )

    good_template = validate(
        {
            "id": "diann-with-raw-bypass",
            "label": "DIA-NN with raw bypass",
            "description": "Explicit workflow.raw binding after spectral library builder",
            "steps": [
                {"step_id": "library", "tool": "easypqp"},
                {"step_id": "quant", "tool": "diann", "inputs": {"spectra": {"from": "workflow.raw"}}},
            ],
            "edges": [{"from": "library", "to": "quant"}],
        },
        origin="user",
    )
    good_codes = {i.code for i in preflight_template(good_template).errors}
    assert "DIANN_RAW_BYPASS_REQUIRED" not in good_codes
