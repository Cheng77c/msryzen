"""POST /drafts — multi-parent body shape (parent_node_ids / parent_versions).

Spec: docs/design/dag-upgrade.md §2.5
"""
from __future__ import annotations


from pathlib import Path

import pytest

from tests.api.conftest import portal_run
from tests.helpers.state import seed_thread
from topdown_agent.runtime.models import NodeFact, _utcnow
from topdown_agent.service.models import ToolResult


def _seed_two_completed_parents(store, lineage_root: str = "ds-mp") -> None:
    async def _go():
        await seed_thread(store, "t1")
        await store.ensure_lineage_root(lineage_root, "/data/x.raw", thread_id="t1")
        for nid in ("pa", "pb"):
            node = NodeFact(
                node_id=nid, root_id=lineage_root, parent_node_id=None,
                job_group_id=None, tool="msconvert", params={}, status="PENDING",
            )
            await store.insert_node(node)
            await store.update_node_running(nid, f"r-{nid}")
            await store.finalize_node(
                nid,
                ToolResult(
                    tool="msconvert", run_id=f"r-{nid}", status="completed",
                    output_dir=f"/out/{nid}", output_files=(),
                    params_used={}, exit_code=0,
                    started_at=_utcnow(), finished_at=_utcnow(), duration_seconds=0.1,
                ),
            )
    portal_run(_go)


def test_legacy_single_parent_body_still_works(api_client) -> None:
    from topdown_agent.api import deps as _deps
    _seed_two_completed_parents(_deps.get_job_store(), lineage_root="ds-leg")
    r = api_client.post(
        "/drafts",
        json={"parent_node_id": "pa", "tool": "topfd", "params": {}},
    )
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["parent_node_id"] == "pa"


def test_multi_parent_list_body(api_client) -> None:
    from topdown_agent.api import deps as _deps
    _seed_two_completed_parents(_deps.get_job_store(), lineage_root="ds-mp-1")
    r = api_client.post(
        "/drafts",
        json={
            "parent_node_ids": ["pa", "pb"],
            "tool": "toppic",
            "params": {},
        },
    )
    assert r.status_code == 201, r.text


def test_400_when_neither_parent_field_supplied(api_client) -> None:
    r = api_client.post("/drafts", json={"tool": "topfd"})
    assert r.status_code == 400
    assert "parent_node_id" in r.json()["error"]


def test_400_on_bad_parent_node_ids_type(api_client) -> None:
    r = api_client.post(
        "/drafts",
        json={"parent_node_ids": "not-a-list", "tool": "topfd"},
    )
    assert r.status_code == 400
    assert "list of strings" in r.json()["error"]


def test_400_on_bad_parent_versions_type(api_client) -> None:
    r = api_client.post(
        "/drafts",
        json={
            "parent_node_ids": ["pa"],
            "parent_versions": ["1"],
            "tool": "topfd",
        },
    )
    assert r.status_code == 400
    assert "list of integers" in r.json()["error"]
