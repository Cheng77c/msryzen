"""Sample manifest and version writes."""
from __future__ import annotations

from typing import Any

from topdown_agent.common.jsonio import dumps
from topdown_agent.db.connection import WriteTx
from topdown_agent.repos.threads import register_workspace_root
from topdown_agent.runtime.models import _utcnow as utcnow

CONFIRMED = "confirmed"
PROPOSED = "proposed"


async def insert_manifest(db: WriteTx, manifest_id: str, project_key: str, name: str) -> None:
    """Register the project root and insert the named manifest on the same handle."""
    project_root = await register_workspace_root(db, project_key)
    await db.execute(
        "INSERT INTO sample_manifests (manifest_id, project_root_id, name, created_at) VALUES (?, ?, ?, ?)",
        (manifest_id, project_root, name, utcnow()),
    )


async def insert_version(db: WriteTx, manifest_id: str, version: int, *, origin: str, rows: list[dict],
                          plexes: dict, chash: str, base_version: int | None, actor: str,
                          note: str | None) -> dict[str, Any]:
    """Insert a proposed or confirmed version and return its write receipt."""
    now = utcnow()
    status = PROPOSED if origin == "agent" else CONFIRMED
    await db.execute(
        "INSERT INTO sample_manifest_versions (manifest_id, version, status, origin, rows_json, "
        "plexes_json, content_hash, base_version, created_at, confirmed_at, decided_by, note) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (manifest_id, version, status, origin,
         dumps(rows), dumps(plexes), chash,
         base_version, now, now if status == CONFIRMED else None,
         actor if status == CONFIRMED else None, note))
    return {"manifest_id": manifest_id, "version": version, "status": status, "origin": origin,
            "content_hash": chash, "created_at": now, "created": True}


async def decide(
    db: WriteTx, manifest_id: str, version: int, status: str, confirmed_at: str | None, actor: str,
) -> None:
    """Apply the caller's validated decision only while the version is proposed."""
    await db.execute(
        "UPDATE sample_manifest_versions SET status = ?, confirmed_at = ?, decided_by = ? "
        "WHERE manifest_id = ? AND version = ? AND status = 'proposed'",
        (status, confirmed_at, actor, manifest_id, version),
    )
