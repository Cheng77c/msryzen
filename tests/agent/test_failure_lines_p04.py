"""P0-4 §1.7: the agent's failure digest carries the tool's own words."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime.models import NodeFact
from topdown_agent.runtime.store import JobStore
from topdown_agent.service import failure_words


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> JobStore:  # type: ignore[misc]
    s = await make_job_store(tmp_path)
    yield s
    await s.close()


@pytest.mark.asyncio
async def test_the_digest_line_has_the_tool_words_not_only_the_first_sentence(
    store: JobStore, tmp_path: Path,
) -> None:
    from topdown_agent.agent.adapter import AgentAdapter
    await seed_thread(store, "t1")
    await store.ensure_lineage_root("r1", "/f.raw", thread_id="t1")
    words = "java.lang.IllegalArgumentException: No matching mzml/mgf file for header_only.pin"
    await store.insert_node(NodeFact(
        node_id="n1", root_id="r1", parent_node_id=None, job_group_id=None, tool="msbooster",
        status="FAILED", error_code="NON_ZERO_EXIT", inputs=[], output_dir=str(tmp_path),
        error_message=f"msbooster failed with exit code 1 | {failure_words.MARKER}{words}"))
    jm = MagicMock()
    jm._store = store
    lines = await AgentAdapter(jm, MagicMock(), tmp_path / "ws")._unresolved_node_failure_lines("t1")
    assert len(lines) == 1
    assert "msbooster failed with exit code 1" in lines[0]
    assert words in lines[0]
