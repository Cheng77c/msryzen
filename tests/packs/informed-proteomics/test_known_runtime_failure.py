"""Per-suite tests split from tests/service/test_known_runtime_failure.py."""
from __future__ import annotations

from tests.service.test_known_runtime_failure import PROMEX_LOG
from topdown_agent.service.claiming import known_runtime_failure
from topdown_agent.service.specs import TOOL_SPECS


def test_the_wine_mono_mapping_assertion_is_explained() -> None:
    note = known_runtime_failure(TOOL_SPECS["promex"], PROMEX_LOG)
    assert note and "runtime limit" in note and "FLASHDeconv" in note
