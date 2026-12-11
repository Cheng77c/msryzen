"""Per-suite tests split from tests/agent/test_g5fix9_lt_guidance.py."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from tests.agent.test_g5fix_p4 import LOG_FALLBACK, _perc_facts


def _node(tmp_path, name: str, tool: str, facts: dict) -> SimpleNamespace:
    d = tmp_path / name
    (d / ".run").mkdir(parents=True)
    (d / ".run" / "facts.json").write_text(json.dumps(facts))
    return SimpleNamespace(node_id=name, tool=tool, status="COMPLETED", output_dir=str(d),
                           parent_node_ids=[])


@pytest.mark.asyncio
async def test_percolator_fallback_receipt_carries_the_small_sample_hint(tmp_path) -> None:
    from topdown_agent.agent.tools._shared import input_changes_note

    note = await input_changes_note([_node(tmp_path, "p", "percolator", _perc_facts(tmp_path, LOG_FALLBACK))])
    assert "small" in note and "does not depend on training" in note, note
