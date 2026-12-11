"""Readiness predicate and pre-registration check action for draft tool packs (L5S §2.4)."""
from __future__ import annotations

import asyncio
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig

from topdown_agent import path_bounds, platform_layer
from topdown_agent.agent.tools import toolpack_probe
from topdown_agent.agent.tools._shared import _make_envelope, error_envelope, own_message
from topdown_agent.service import (
    bounded_walk,
    pack_verification,
    tool_catalog,
    tool_settings,
    toolpacks,
    user_packs,
)
from topdown_agent.workspace import layout


@dataclass(frozen=True, slots=True)
class StaticDraft:
    """Validated workspace draft context shared across ``check`` and ``_register``."""

    ws: Any
    draft: Path
    rel: str
    found: user_packs.Inspection
    root: Path | None


@dataclass(frozen=True, slots=True)
class ReadinessResult:
    """Shared registration verdict used by both ``register_toolpack(action='check')`` and ``_register``."""

    ready: bool
    missing: tuple[str, ...]
    refusal: dict[str, Any] | None = None
    trial_matched: bool = False
    draft_digest: str | None = None
    trial_evidence: dict[str, Any] | None = None


def _format_digest(digest: str | None) -> str:
    if not digest:
        return ""
    return digest if digest.startswith("sha256:") else f"sha256:{digest}"


_PROBE_WARNING_RULES = (
    (
        "example_new_files",
        "WRITES_BESIDE_INPUTS",
        "staging.copy_reason",
        "Tool created new file(s) beside inputs during smoke run: {preview}",
        "Declare staging.copy_reason as writes_beside_inputs, modifies_inputs, "
        "or resolves_links in <suite>/<version>/tools/<tool>/meta.yml.",
    ),
    (
        "example_modified_files",
        "MODIFIES_INPUTS",
        "inputs[].copy_reason",
        "Tool modified input file(s) during smoke run: {preview}",
        "Declare copy_reason: modifies_inputs (with place: copy) on that input slot in "
        "<suite>/<version>/tools/<tool>/meta.yml.",
    ),
)
_PROBE_KEYS = frozenset(rule[0] for rule in _PROBE_WARNING_RULES)


def _example_warnings(facts: dict[str, Any] | None) -> list[dict[str, str]]:
    warnings: list[dict[str, str]] = []
    for fact_key, code, field, msg_tmpl, next_step in _PROBE_WARNING_RULES:
        raw = (facts or {}).get(fact_key)
        if not isinstance(raw, list):
            continue
        items = [str(item) for item in raw if item]
        if items:
            warnings.append({
                "code": code,
                "field": field,
                "message": msg_tmpl.format(preview=", ".join(items[:5])),
                "next_step": next_step,
            })
    return warnings


def _strip_example_probe_facts(facts: Any) -> Any:
    if not isinstance(facts, dict):
        return facts
    return {k: v for k, v in facts.items() if k not in _PROBE_KEYS}


def _smoke_record_count(facts: dict[str, Any] | None) -> int:
    summary = (facts or {}).get("output_summary")
    if isinstance(summary, dict) and summary.get("total_records") is not None:
        return int(summary["total_records"] or 0)
    products = (facts or {}).get("products")
    if isinstance(products, list):
        return sum(
            int(p.get("data_rows") or 0)
            for p in products
            if isinstance(p, dict) and p.get("data_rows") is not None
        )
    return 0


def reopen_suite_dest(workspace_root: Path | str, installed: Path) -> tuple[Path, Path, str]:
    """Compute and validate ``.msryzen/toolpacks/<suite_id>/<version>`` for reopening *installed*."""
    from topdown_agent.agent.tools import toolpack
    from topdown_agent.service.packs import user_scan

    suite_id, suite_ver = installed.parent.name, installed.name
    if not user_scan._is_safe_pack_component(suite_id) or not user_scan._is_safe_pack_component(suite_ver):
        raise toolpack.DraftPathError(f"installed pack {suite_id!r}/{suite_ver!r} has invalid suite/version components")
    root_real = Path(os.path.realpath(workspace_root))
    tp_dir = root_real / toolpacks.WORKSPACE_SUBDIR
    suite_dest = tp_dir / suite_id
    dest = suite_dest / suite_ver
    for cand in (root_real, tp_dir, suite_dest, dest):
        if path_bounds.is_link_or_junction(cand):
            raise toolpack.DraftPathError(f"{cand} goes through a symbolic link; use a real workspace folder instead")
    if tp_dir.exists() and os.path.realpath(tp_dir) != str(tp_dir):
        raise toolpack.DraftPathError(f"{tp_dir} goes through a symbolic link; use a real workspace folder instead")
    if not path_bounds.is_within(root_real, dest):
        raise toolpack.DraftPathError(f"{dest} is outside this conversation's workspace")
    return suite_dest, dest, f"{toolpacks.WORKSPACE_SUBDIR}/{suite_id}/{suite_ver}"


def existing_suite_draft(suite_dest: Path, dest: Path, rel: str) -> str | None:
    """Return workspace-relative path of an existing draft conflicting with reopening *dest*, or None."""
    if dest.exists() or path_bounds.is_link_or_junction(dest):
        return rel
    if not (suite_dest.exists() or path_bounds.is_link_or_junction(suite_dest)):
        return None
    suite_rel = f"{toolpacks.WORKSPACE_SUBDIR}/{suite_dest.name}"
    if path_bounds.is_link_or_junction(suite_dest) or not suite_dest.is_dir():
        return suite_rel
    children = sorted(os.listdir(suite_dest))
    if not children:
        return None
    first = suite_dest / children[0]
    if len(children) == 1 and first.is_dir() and not path_bounds.is_link_or_junction(first):
        return f"{suite_rel}/{children[0]}"
    return suite_rel


def _ensure_real_dir_component(parent: Path, name: str) -> Path:
    from topdown_agent.agent.tools import toolpack

    cand = parent / name
    if os.path.lexists(cand):
        if path_bounds.is_link_or_junction(cand):
            raise toolpack.DraftPathError(f"{cand.name} goes through a symbolic link; use a real workspace folder.")
        if not cand.is_dir():
            raise toolpack.DraftPathError(f"{cand.name} is not a directory inside this conversation's workspace.")
        return cand
    cand.mkdir()
    return cand


def _allocate_check_dir(ws_root: Path, pack_name: str) -> Path:
    from topdown_agent.agent.tools import toolpack

    if not pack_name or "/" in pack_name or "\\" in pack_name or pack_name in (".", "..") or "\x00" in pack_name:
        raise toolpack.DraftPathError("pack name is not a valid directory component")
    root_real = Path(os.path.realpath(ws_root))
    cur = root_real
    levels: list[Path] = []
    for comp in (*Path(layout.INTEGRATIONS_DIR).parts, pack_name):
        cur = _ensure_real_dir_component(cur, comp)
        levels.append(cur)
    idx = 1
    while os.path.lexists(cur / f"check-{idx}"):
        idx += 1
    check_dir = cur / f"check-{idx}"
    check_dir.mkdir(exist_ok=False)
    levels.append(check_dir)
    if any(path_bounds.is_link_or_junction(p) or not p.is_dir() for p in levels):
        raise toolpack.DraftPathError("check record directory goes through a symbolic link")
    real_check = os.path.realpath(check_dir)
    if real_check != str(check_dir) or not path_bounds.is_within(root_real, real_check):
        raise toolpack.DraftPathError("check record directory resolves outside this conversation's workspace")
    return check_dir


async def registration_readiness(
    adapter: Any,
    config: RunnableConfig | None,
    static: StaticDraft,
    *,
    replace: bool = False,
    smoke_ok: bool | None = None,
) -> ReadinessResult:
    """Evaluate shared readiness rules so ``check`` and ``_register`` never disagree."""
    from topdown_agent.agent.tools import toolpack

    if static.found.report.get("has_example"):
        digest = await bounded_walk.to_thread(pack_verification.digest_tree, static.draft)
        return ReadinessResult(
            ready=(smoke_ok is not False), missing=(), trial_matched=False, draft_digest=digest,
        )
    if static.found.spec is None:
        return ReadinessResult(ready=False, missing=("example",))

    thread_id = str(((config or {}).get("configurable") or {}).get("thread_id") or "")
    resolver = getattr(adapter, "_resolver", None)
    data_roots = await resolver.data_roots(thread_id) if thread_id and resolver is not None else []
    usable = await bounded_walk.to_thread(toolpack._usable_workspace_inputs, static.ws, static.found.spec, data_roots)
    if not usable:
        return ReadinessResult(ready=True, missing=("example",), trial_matched=False)

    current_digest, trial = await toolpack._find_matching_draft_trial(adapter, config, static.draft, static.found)
    if trial is not None:
        return ReadinessResult(
            ready=True,
            missing=("example",),
            trial_matched=True,
            draft_digest=current_digest,
            trial_evidence=trial,
        )

    u_tools, _, _ = await bounded_walk.to_thread(
        toolpacks.scan_packs_root, tool_settings.user_packs_dir(static.root), origin="user",
    )
    installed_spec = u_tools.get(static.found.spec.name)
    installed_pack = installed_spec is not None and toolpacks.pack_suite_dir(installed_spec) is not None
    is_disabled = static.found.spec.name in tool_settings.read_disabled(static.root)
    refusal = toolpack._trial_gate_refusal(
        static.found.spec.name,
        static.rel,
        current_digest,
        replace_mode=(replace and installed_pack),
        is_disabled=is_disabled,
    )
    return ReadinessResult(
        ready=False,
        missing=("example", "trial_run"),
        refusal=refusal,
        trial_matched=False,
        draft_digest=current_digest,
    )


async def _run_startup_step(
    found: user_packs.Inspection,
    draft: Path,
    locator: Any,
) -> dict[str, Any]:
    probe = await asyncio.to_thread(user_packs.startup_probe, found.spec, str(draft), locator)
    tail = str(probe.get("output") or "")[-1500:]
    warnings: list[dict[str, str]] = []
    if probe.get("ok") is False:
        warnings.append({
            "code": "TOOLPACK_START_FAILED",
            "field": "binary.program",
            "message": (
                f"Start-up check failed in the tool sandbox (exit {probe.get('exit_code')}); "
                "registration proceeds as unverified until fixed."
            ),
            "next_step": (
                "Fix the binary, runtime, or missing libraries using data.startup.output_tail, "
                "or add example/example.yaml and re-run check."
            ),
        })
    return {
        "ran": bool(probe.get("ran")),
        "ok": probe.get("ok"),
        "exit_code": probe.get("exit_code"),
        "output_tail": tail,
        "warnings": warnings,
        **({"reason": str(probe["reason"])} if probe.get("reason") else {}),
    }


def _example_failure_envelope(
    check_dir: Path,
    smoke_res: Any,
    rel: str,
    rec_rel: str,
    warnings: Sequence[dict[str, str]] = (),
) -> dict[str, Any]:
    from topdown_agent.agent.tools import toolpack
    from topdown_agent.platform_layer import bwrap_probe

    smoke_raw: dict[str, Any] = {
        "ran": True,
        "ok": bool(smoke_res.ok),
        "reasons": list(smoke_res.reasons),
        "facts": _strip_example_probe_facts(smoke_res.facts),
    }
    msg = "The pack's example run failed, so nothing was registered and the draft was kept."
    next_step = (
        f"Inspect data.smoke.reasons or read {rec_rel.rstrip('/')}/.run/execution.json via read_file, "
        "fix the draft, then retry register_toolpack(action='check', ...)."
    )
    if any(w.get("code") == "MODIFIES_INPUTS" for w in warnings):
        next_step += " Declare copy_reason: modifies_inputs on the modified input slot and retry check."
    if not (check_dir / ".run").is_dir() and smoke_res.reasons:
        msg = (
            f"The pack's example run failed ({smoke_res.reasons[0]}), "
            "so nothing was registered and the draft was kept."
        )
        next_step = "Inspect data.smoke.reasons and fix the pack before retrying check."
    sandbox_reason = next(
        (str(r) for r in smoke_res.reasons if "SANDBOX_UNAVAILABLE" in str(r) or "bubblewrap" in str(r).lower()),
        None,
    )
    if sandbox_reason is not None:
        if platform_layer.IS_WINDOWS:
            next_step = (
                "Tool sandbox isolation is unavailable on Windows, so workspace/user packs cannot run "
                "example smoke checks unsandboxed here. Keep the draft for review or run check on a Linux host."
            )
        else:
            next_step = f"{bwrap_probe.bwrap_remediation(sandbox_reason)} Then retry check."
    return error_envelope(
        "EXAMPLE_RUN_FAILED",
        msg,
        next_step,
        data={
            "smoke": toolpack._smoke_for_agent(smoke_raw),
            "warnings": list(warnings),
            "draft_path": rel,
            "record_dir": rec_rel,
        },
    )


async def _run_example_step(
    adapter: Any,
    ws_real: Path,
    found: user_packs.Inspection,
    draft: Path,
    rel: str,
) -> tuple[dict[str, Any], bool | None, dict[str, Any] | None]:
    from topdown_agent.agent.tools import toolpack

    svc = getattr(adapter, "_svc", None)
    if svc is None or found.spec is None:
        return {"present": True, "ran": False, "ok": None, "records": 0, "warnings": [], "record_dir": None}, None, None
    try:
        check_dir = await asyncio.to_thread(_allocate_check_dir, ws_real, found.spec.name)
    except toolpack.DraftPathError as exc:
        err = error_envelope(
            "PATH_OUT_OF_SCOPE",
            own_message(exc),
            "Remove any symbolic link along .msryzen/integrations/<name> inside the workspace and retry check.",
            field="path",
        )
        return {"present": True, "ran": False, "ok": None, "records": 0, "warnings": [], "record_dir": None}, None, err
    rec_rel = f"{layout.INTEGRATIONS_DIR}/{found.spec.name}/{check_dir.name}/"
    smoke_res = await user_packs.smoke(found.spec, str(draft), svc, record_dir=check_dir)
    if smoke_res.ok is not None:
        await bounded_walk.to_thread(
            toolpack_probe.record_smoke_trial, ws_real, check_dir, smoke_ok=bool(smoke_res.ok),
        )
    warnings = _example_warnings(smoke_res.facts)
    example = {
        "present": True,
        "ran": smoke_res.ok is not None,
        "ok": smoke_res.ok,
        "records": _smoke_record_count(smoke_res.facts),
        "warnings": warnings,
        "record_dir": rec_rel,
    }
    if smoke_res.ok is False:
        return example, False, _example_failure_envelope(check_dir, smoke_res, rel, rec_rel, warnings)
    return example, smoke_res.ok, None


def _build_check_receipt(
    name: str,
    rel: str,
    static_avail: dict[str, Any],
    checks: tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
    readiness: ReadinessResult,
    *,
    lint_warnings: Sequence[dict[str, str]] = (),
) -> dict[str, Any]:
    runtime, startup, example = checks
    if example["record_dir"] and readiness.ready:
        next_step = (
            "Review data.example (ok, records, warnings) and call submit_result(status='ready_to_register') "
            "(or fix any warnings and re-run register_toolpack(action='check', path=...))."
        )
    elif example["record_dir"]:
        next_step = (
            "Inspect data.example and data.missing, fix the draft, "
            "and re-run register_toolpack(action='check')."
        )
    else:
        next_step = "prepare a minimal example under example/example.yaml (bundled sample, workspace data, or ask user)"
    if readiness.ready and startup.get("ok") is False:
        msg = (
            f"Check passed with warning for '{name}' ({rel}); "
            f"start-up check failed (exit {startup.get('exit_code')}), ready_to_register=True."
        )
    elif readiness.ready:
        msg = f"Check passed for '{name}' ({rel}); ready_to_register=True."
    elif startup.get("ok") is False:
        msg = (
            f"Check incomplete for '{name}' ({rel}); missing {', '.join(readiness.missing)} "
            "(start-up check also failed)."
        )
    else:
        msg = f"Check incomplete for '{name}' ({rel}); missing {', '.join(readiness.missing)}."
    receipt = _make_envelope(
        ok=True,
        kind="toolpack_checked",
        message=msg,
        data={
            "name": name,
            "static": {"warnings": list(lint_warnings)},
            "availability": {
                "available": bool(static_avail.get("available")),
                "verified": bool(static_avail.get("verified", True)),
                "reasons": list(static_avail.get("reasons") or ()),
            },
            "runtime": runtime,
            "startup": startup,
            "example": example,
            "trial": {"matched": readiness.trial_matched, "draft_digest": _format_digest(readiness.draft_digest)},
            "ready_to_register": readiness.ready,
            "missing": list(readiness.missing),
        },
    )
    receipt["next"] = next_step
    return receipt


def _lint_error_envelope(lint_res: toolpack_probe.DraftLintResult, rel: str) -> dict[str, Any]:
    first = lint_res.errors[0]
    return error_envelope(
        first["code"],
        f"{len(lint_res.errors)} lint error(s); first: {first['message']}",
        first["next_step"],
        field=first["field"],
        data={
            "errors": list(lint_res.errors),
            "warnings": list(lint_res.warnings),
            "draft_path": rel,
            "probe_text_check": lint_res.probe_text_check,
        },
    )


async def check_toolpack(
    adapter: Any,
    config: RunnableConfig | None,
    path: str,
    *,
    replace: bool = False,
) -> dict[str, Any]:
    """Inspect, lint, and dry-run a workspace draft without installing or deleting it (L5S §2.4)."""
    from topdown_agent.agent.tools import toolpack

    static = await toolpack._inspect_static_draft(adapter, config, path, replace=replace)
    if isinstance(static, dict):
        return static
    ws_real = Path(static.ws.root).resolve()
    suite_dir, _, _ = await bounded_walk.to_thread(toolpacks.resolve_suite_dir, static.draft)
    lint_warnings: list[dict[str, str]] = []
    if suite_dir is not None:
        lint_res = await bounded_walk.to_thread(toolpack_probe.lint_draft_pack, ws_real, suite_dir)
        if lint_res.errors:
            return _lint_error_envelope(lint_res, static.rel)
        lint_warnings = list(lint_res.warnings)
    avail = dict(static.found.report.get("availability") or {})
    runtime = await bounded_walk.to_thread(tool_catalog.runtime_of, static.found.spec)
    startup: dict[str, Any] = {"ran": False, "ok": None, "exit_code": None, "output_tail": "", "warnings": []}
    example: dict[str, Any] = {
        "present": False, "ran": False, "ok": None, "records": 0, "warnings": [], "record_dir": None,
    }
    smoke_ok: bool | None = None
    if not static.found.report.get("has_example"):
        startup = await _run_startup_step(static.found, static.draft, toolpack._locator(adapter))
    else:
        example, smoke_ok, err = await _run_example_step(
            adapter, ws_real, static.found, static.draft, static.rel,
        )
        if err is not None:
            return err

    readiness = await registration_readiness(
        adapter, config, static, replace=replace, smoke_ok=smoke_ok,
    )
    return _build_check_receipt(
        static.found.spec.name, static.rel, avail, (runtime, startup, example), readiness,
        lint_warnings=lint_warnings,
    )


def approval_args_match(
    pending: dict[str, Any],
    original_args: dict[str, Any],
    merged_args: dict[str, Any],
) -> bool:
    """Verify approved register_toolpack arguments still match the pending card and action."""
    from pydantic import ValidationError

    from topdown_agent.agent.tools.toolpack_onboard import RegisterToolpackSchema

    if merged_args != original_args:
        return False
    try:
        parsed_orig = RegisterToolpackSchema.model_validate(original_args)
        parsed_merged = RegisterToolpackSchema.model_validate(merged_args)
    except ValidationError:
        return False
    if "toolpack" not in pending:
        return parsed_orig.action == "check" and parsed_merged.action == "check"
    pending_tp = pending.get("toolpack") or {}
    expected_action = pending_tp.get("operation") or "register"
    expected_replace = bool(pending_tp.get("replace", False))
    return (
        parsed_orig.action == expected_action
        and parsed_orig.replace == expected_replace
        and parsed_merged.action == expected_action
        and parsed_merged.replace == expected_replace
    )
