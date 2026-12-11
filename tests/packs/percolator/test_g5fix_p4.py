"""Per-suite tests split from tests/agent/test_g5fix_p4.py."""
from __future__ import annotations

import json

import pytest

from tests.agent.test_g5fix_p4 import LOG_FALLBACK, LOG_FINE, _perc_facts
from tests.agent.test_r1_prod_refusal_and_edit import (  # noqa: F401  reason: pytest fixture imported by name
    CFG,
    _call,
    adapter,
)


def test_percolator_training_fallback_is_a_fact(tmp_path) -> None:
    f = _perc_facts(tmp_path, LOG_FALLBACK)["percolator"]
    assert f["training_fallback"] is True
    assert (
        "trainFDR" in f["reason"]
        and "default weights" in f["reason"]
        and f["positives"] == 105
        and f["negatives"] == 16
    ), f

def test_a_normal_percolator_log_has_no_fallback_fact(tmp_path) -> None:
    assert "percolator" not in _perc_facts(tmp_path, LOG_FINE)

@pytest.mark.asyncio
async def test_the_finish_note_tells_the_fallback(tmp_path) -> None:
    from types import SimpleNamespace

    from topdown_agent.agent.tools._shared import input_changes_note

    d = tmp_path / "p"
    (d / ".run").mkdir(parents=True)
    (d / ".run" / "facts.json").write_text(json.dumps(_perc_facts(tmp_path, LOG_FALLBACK)))
    node = SimpleNamespace(node_id="p", tool="percolator", status="COMPLETED", output_dir=str(d),
                           parent_node_ids=[])
    note = await input_changes_note([node])
    assert "default weights" in note and "trainFDR" in note and "105 positive" in note, note

@pytest.mark.asyncio
async def test_the_runner_puts_the_log_fact_into_the_run_record(tmp_path) -> None:
    from dataclasses import replace

    from topdown_agent.runtime.models import InputSpec, InputType
    from topdown_agent.service.models import ToolServiceConfig
    from topdown_agent.service.runner import run_tool_process
    from topdown_agent.service.specs import TOOL_SPECS

    pin = tmp_path / "in.pin"
    pin.write_text("SpecId\n", encoding="utf-8")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    spec = replace(TOOL_SPECS["percolator"], expected_output_patterns=(),
                   build_command=lambda params, inputs, out: [
                       "python3", "-c", f"print({LOG_FALLBACK!r})\n"
                       "for n in ('target_psms.tsv', 'decoy_psms.tsv', 'psm_level_target.tsv', "
                       "'psm_level_decoy.tsv'): open(n, 'w').write('PSMId\\tq-value\\n')"])
    result = await run_tool_process(
        spec,
        (InputSpec(path=str(pin), input_type=InputType.PRIMARY, name="pin"),),
        out_dir,
        {"binary_path": "/usr/bin/python3"},
        ToolServiceConfig(),
    )
    assert result.status == "completed", (result.error_code, result.error_message)
    assert result.metadata["execution"]["facts"]["percolator"]["training_fallback"] is True
