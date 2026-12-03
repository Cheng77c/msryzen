"""Tests for the OQ-4 panel_type helpers (P5)."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime.panel_type import (
    default, is_valid, normalize,
)


# ── OQ-2: panel_type ─────────────────────────────────────────────────────────


class TestPanelType:
    def test_default_is_top_down(self) -> None:
        assert default() == "top-down"

    def test_normalize_valid(self) -> None:
        assert normalize("top-down") == "top-down"
        assert normalize("bottom-up") == "bottom-up"

    def test_normalize_invalid_falls_back(self) -> None:
        assert normalize(None) == "top-down"
        assert normalize("") == "top-down"
        assert normalize("middle") == "top-down"
        assert normalize("Bottom-Up") == "top-down"  # case-sensitive on purpose

    def test_is_valid(self) -> None:
        assert is_valid("top-down")
        assert is_valid("bottom-up")
        assert not is_valid(None)
        assert not is_valid("topdown")


# ── one-shot failure does NOT stash a recovery snapshot ─────────────────────


class TestOneshotNoRecovery:
    @pytest.mark.asyncio
    async def test_failed_oneshot_leaves_no_recovery_snapshot(
        self, tmp_path: Path,
    ) -> None:
        """A failed one-shot DAG must not mirror itself back to the canvas.
        Regression for the removed OQ-4 recovery-tab feature: the draft
        snapshot is left untouched (no recovery tab, no recovery field)."""
        from unittest.mock import AsyncMock, MagicMock
        from topdown_agent.agent.adapter import AgentAdapter
        from topdown_agent.runtime.dag_runner import StepRun, WorkflowRef

        store = await make_job_store(tmp_path)
        await seed_thread(store, "t-recovery")
        try:
            jm = MagicMock()
            jm._store = store
            svc = MagicMock()
            svc.locate = lambda spec: ("/bin/true", None)   # the product asks ToolService.locate (tool_status)
            adapter = AgentAdapter(jm, svc, tmp_path / "ws")
            raw = tmp_path / "x.raw"
            raw.write_bytes(b"raw")      # a root input that exists: a run on a missing file is refused (P0-7)

            async def fake_submit_workflow(*args, **kwargs):
                return WorkflowRef(
                    job_group_id="gid", template_id="oneshot-xxx",
                    output_dir=str(tmp_path), head_node_id=None, tail_node_id=None,
                    steps=[StepRun(
                        step_id="bad", tool="msconvert", node_id="n1",
                        status="FAILED", output_dir="/out", error="boom",
                    )],
                    failed_at="bad",
                )

            import topdown_agent.runtime.dag_runner as dr
            original = dr.submit_workflow
            dr.submit_workflow = fake_submit_workflow  # type: ignore[assignment]

            adapter._alloc_output_dir = AsyncMock(return_value=str(tmp_path))  # type: ignore[assignment]

            try:
                _pre_ref, task = await adapter.submit_dag_oneshot(
                    steps=[{"step_id": "bad", "tool": "msconvert"}],
                    edges=[], raw_paths=[str(raw)], fasta_path=None,
                    overrides=None, idempotency_key=None,
                    thread_id="t-recovery", panel="bottom-up",
                )
                await task
            finally:
                dr.submit_workflow = original  # type: ignore[assignment]

            # No recovery snapshot is stashed — the failure leaves the canvas alone.
            snap = await store.get_draft_dag_snapshot("t-recovery", "bottom-up")
            assert snap is None
        finally:
            await store.close()
            from topdown_agent.runtime import state_db
            await state_db.aclose_stores()      # submit_dag_oneshot opened the process-wide thread store
