"""Approval cards for register_toolpack: acquire, link, register, remove, reopen.

Each card shows, untruncated, where the program or pack comes from, where it goes and
its sha256 (D8-5). Building a card never opens a connection or runs the program; a
request that would be refused is answered here, without a card.
"""
from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from topdown_agent.agent.tools._shared import error_envelope, exception_to_error
from topdown_agent.agent.tools.toolpack_onboard import RegisterToolpackSchema
from topdown_agent.service import bounded_walk, pack_verification, toolpacks

Card = tuple[dict[str, Any] | None, dict[str, Any] | None]


@dataclass(frozen=True, slots=True)
class CardMeta:
    """Identity and lifetime of the card being built."""

    approval_id: str
    created_at: str
    expires_at: str
    scope: str


def _display(name: str, version: str) -> dict[str, Any]:
    """The fields the current card body renders; empty for operations without a draft."""
    return {"name": name, "label": name, "version": version, "family": [], "params_count": 0, "inputs": [],
            "outputs": [], "has_example": False, "available": True, "availability_verified": False,
            "availability_reasons": []}


async def _acquire_card(adapter: Any, a: RegisterToolpackSchema, cfg: dict[str, Any]) -> dict[str, Any]:
    from topdown_agent.agent.tools.toolpack_acquire import prepare_acquire

    work = await prepare_acquire(adapter, cfg, a)
    if isinstance(work, dict):
        return work
    dest = work.tools_root / work.suite_id / work.version
    return {**_display(work.suite_id, work.version), "operation": "acquire", "source": work.source,
            "source_url": None if work.archive_path else work.url, "source_path": work.archive_path,
            "path": str(dest), "target_path": str(dest), "sha256": work.sha256, "needs_network": not work.archive_path
            and work.source == "fetch", "license_url": work.terms_url, "instructions": work.instructions}


async def _link_card(adapter: Any, a: RegisterToolpackSchema, cfg: dict[str, Any]) -> dict[str, Any]:
    from topdown_agent.agent.tools.toolpack_actions import prepare_link

    t = await prepare_link(adapter, cfg, a)
    if isinstance(t, dict):
        return t
    return {**_display(t.pack.suite_id, t.pack.version), "operation": "link", "source": "program",
            "source_url": None, "source_path": str(t.program.path), "path": str(t.program.path),
            "target_path": str(t.program.path), "sha256": t.program.sha256, "needs_network": False,
            "tools": [s.name for s in t.specs]}


async def _remove_card(adapter: Any, a: RegisterToolpackSchema, cfg: dict[str, Any]) -> dict[str, Any]:
    from topdown_agent.agent.tools.toolpack_actions import check_remove_target

    t = await check_remove_target(adapter, cfg, a)
    if isinstance(t, dict):
        return t
    return {**_display(t.suite_id, t.version), "operation": "remove", "source": "user_pack", "source_url": None,
            "source_path": None, "path": str(t.installed_dir), "target_path": str(t.installed_dir),
            "acquired_path": str(t.acquired_dir) if t.acquired_dir is not None else None,
            "sha256": t.sha256, "needs_network": False, "tools": list(t.tool_names)}


def _inputs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # A pack often lists `.mzML` and `.mzml` both; the card shows each once.
    return [{"role": i["role"], "extensions": list(dict.fromkeys(e.lower() for e in i["extensions"]))}
            for i in rows]


async def _reopen_card(adapter: Any, a: RegisterToolpackSchema, cfg: dict[str, Any]) -> dict[str, Any]:
    from topdown_agent.agent.tools.toolpack import check_reopen

    checked = await check_reopen(adapter, cfg, a.path)
    if isinstance(checked, dict):
        return checked
    inst, _dest, rel, _name, _root, meta = checked
    return {"name": meta["name"], "label": meta["label"], "version": meta["version"],
            "family": list(meta["family"]), "params_count": meta["params_count"], "inputs": _inputs(meta["inputs"]),
            "outputs": list(meta["outputs"]), "has_example": meta["has_example"], "available": True,
            "availability_verified": False, "availability_reasons": [], "path": rel, "operation": "reopen",
            "source": "user_pack", "source_path": str(inst), "target_path": rel,
            "sha256": await bounded_walk.to_thread(pack_verification.digest_tree, inst), "needs_network": False}


def _suite_digest(draft: Path) -> str | None:
    """Digest of the version folder that registration installs (the one trial runs are matched by)."""
    return pack_verification.digest_tree(toolpacks.resolve_suite_dir(draft)[0] or draft)


async def _register_card(adapter: Any, a: RegisterToolpackSchema, cfg: dict[str, Any]) -> dict[str, Any]:
    from topdown_agent.agent.tools.toolpack import check_draft

    checked = await check_draft(adapter, cfg, a.path, replace=a.replace)
    if isinstance(checked, dict):
        return checked
    draft, rel, found = checked
    r = found.report
    card = {
        "name": r["name"], "label": r["label"], "version": r["version"], "family": list(r["family"]),
        "params_count": r["params_count"], "inputs": _inputs(r["inputs"]),
        "outputs": [o["pattern"] for o in r["outputs"]], "has_example": r["has_example"],
        "available": r["availability"]["available"],
        # A pack whose dependencies could not be confirmed is "cannot tell", not "missing" (D116).
        "availability_verified": r["availability"].get("verified", True),
        "availability_reasons": list(r["availability"].get("reasons", ())),
        "path": rel, "operation": "register", "source": "workspace_draft", "source_path": str(draft),
        "sha256": await bounded_walk.to_thread(_suite_digest, draft), "needs_network": False,
    }
    return {**card, "replace": True} if a.replace else card


_BUILDERS: dict[str, Callable[[Any, RegisterToolpackSchema, dict[str, Any]], Awaitable[dict[str, Any]]]] = {
    "acquire": _acquire_card, "link": _link_card, "remove": _remove_card, "reopen": _reopen_card,
    "register": _register_card,
}


async def build_toolpack_card(adapter: Any, tc_args: dict[str, Any], thread_id: str, meta: CardMeta) -> Card:
    """(card, None) to show the user, or (None, refusal) when there is nothing to approve."""
    try:
        args = RegisterToolpackSchema.model_validate(tc_args)
    except ValidationError as exc:
        return None, json.loads(exception_to_error(exc, "register_toolpack", tc_args))
    if args.action == "reopen" and args.replace:
        return None, error_envelope("INVALID_ARGS", "replace=true cannot be combined with action='reopen'.",
                                    "Drop replace, or use action='register'.", field="replace")
    builder = _BUILDERS.get(args.action)
    if builder is None:
        return None, error_envelope("INVALID_ARGS", f"action={args.action!r} needs no approval.",
                                    "Call it directly.", field="action")
    try:
        pack = await builder(adapter, args, {"configurable": {"thread_id": thread_id}})
    except Exception as exc:  # noqa: BLE001 — a card that cannot be built must not crash the gate
        return None, json.loads(exception_to_error(exc, "register_toolpack", tc_args))
    if pack.get("ok") is False:
        return None, pack
    return {"approval_id": meta.approval_id, "action": "register_toolpack", "tool_names": ["register_toolpack"],
            "rationale": "", "toolpack": {**pack, "scope": meta.scope}, "run_fp": card_fingerprint(pack),
            "created_at": meta.created_at, "expires_at": meta.expires_at}, None


def card_fingerprint(pack: dict[str, Any]) -> dict[str, str]:
    """What the user approves: the sha256 and the place the card names (re-checked when the call runs)."""
    return {"toolpack_sha256": str(pack.get("sha256") or ""),
            "toolpack_target": str(pack.get("target_path") or pack.get("path") or "")}


def _approval_expected() -> tuple[bool, dict[str, str] | None]:
    from topdown_agent.agent.approval import EXPECTED_RUN_FPS
    from topdown_agent.service.sandbox import HUMAN_APPROVED_EXECUTION

    expected = EXPECTED_RUN_FPS.get()
    return expected is not None or HUMAN_APPROVED_EXECUTION.get(), expected


def stale_against_approval(now: dict[str, str]) -> dict[str, Any] | None:
    """None when the call may run; APPROVAL_STALE when it no longer acts on what the user approved.

    A call that came through an approval card carries the card's fingerprint (the tools node sets it);
    an approved call without one, or one whose sha256 or place changed since, fails closed.
    """
    gated, expected = _approval_expected()
    if not gated or expected == now:
        return None
    return error_envelope(
        "APPROVAL_STALE", "What this operation would act on changed after the user approved it, so nothing was "
        "done.", "Issue the same register_toolpack call again; the user will be shown it as it is now.",
        data={"approved": expected, "now": now})


async def recheck_approved(adapter: Any, config: Any, args: RegisterToolpackSchema) -> dict[str, Any] | None:
    """Rebuild the card fields of an approved link/register/remove/reopen and compare them (fail closed)."""
    builder = _BUILDERS.get(args.action)
    if builder is None or not _approval_expected()[0]:
        return None
    pack = await builder(adapter, args, dict(config or {}))
    return pack if pack.get("ok") is False else stale_against_approval(card_fingerprint(pack))
