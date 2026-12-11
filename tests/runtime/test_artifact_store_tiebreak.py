"""Tests verifying ArtifactStore.list_for_thread breaks timestamp ties newest-first."""
from __future__ import annotations

import hashlib
from pathlib import Path

from topdown_agent.db.bootstrap import open_state
from topdown_agent.runtime import artifact_store as mod
from topdown_agent.runtime.artifact_store import ArtifactStore
from topdown_agent.runtime.store import JobStore
from topdown_agent.runtime.thread_store import ThreadStore


async def test_list_for_thread_breaks_equal_timestamps_newest_first(tmp_path: Path, monkeypatch) -> None:
    """When inserts share an identical created_at tick, rowid DESC keeps newest first."""
    db = await open_state(tmp_path / "state")
    try:
        ws = tmp_path / "ws"
        ws.mkdir()
        job_store = JobStore(db)
        await ThreadStore(db).set_workspace("t-tie", str(ws))

        store = ArtifactStore(job_store)
        monkeypatch.setattr(mod, "_utcnow", lambda: "2026-12-06T00:00:00.000000Z")

        # IDs are intentionally out of alphabetical order to verify rowid DESC beats artifact_id.
        ordered = [("art_z", "first.html"), ("art_a", "second.html"), ("art_m", "third.html")]
        for art_id, name in ordered:
            p = ws / name
            p.write_text(name, encoding="utf-8")
            raw = p.read_bytes()
            await store.register(
                thread_id="t-tie",
                artifact_id=art_id,
                title=name,
                kind="html",
                mime="text/html",
                path=p,
                sha256=hashlib.sha256(raw).hexdigest(),
                bytes=len(raw),
            )

        listed, total = await store.list_for_thread("t-tie", limit=20)
        assert total == 3
        assert [r.title for r in listed] == ["third.html", "second.html", "first.html"]
    finally:
        await db.close()
