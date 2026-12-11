"""Outer entrypoint for running a tool process and recording run provenance."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from topdown_agent.config import settings
from topdown_agent.runtime import env_fingerprint, run_records
from topdown_agent.runtime.models import InputSpec

from . import (
    beneath_io,
    bounded_walk,
    input_integrity,
    staging,
    tool_settings,
    tool_supply,
    toolsandbox_host,
    toolsandbox_mounts,
)
from .execution import engine
from .execution.context import _inventory_thread
from .models import ToolProgress, ToolResult, ToolServiceConfig
from .observation import collect as _collect_observation
from .specs import ToolSpec

_ORIG_WRITE_MANIFEST = run_records.write_manifest


def _clear_stale_results_beneath(
    output_dir: str | Path, keep_run_id: str, workspace_root: str | Path | None = None,
) -> None:
    if toolsandbox_mounts.is_link_or_junction(str(output_dir)):
        raise toolsandbox_mounts.ProgramLocationRefused("output directory refused: symlink or invalid path")
    out_real = os.path.realpath(str(output_dir))
    try:
        with beneath_io.anchor_scope(workspace_root):
            rfd = beneath_io.open_dir(out_real, run_records.RUN_SUBDIR)
    except FileNotFoundError:
        return
    except beneath_io.BeneathPathError as exc:
        raise toolsandbox_mounts.ProgramLocationRefused("output target refused: symlink in .run") from exc
    keep_name = run_records.result_record_path(out_real, keep_run_id).name
    try:
        with beneath_io.scandir_fd(rfd) as it:
            entries = list(it)
        for entry in entries:
            if not (entry.name.startswith("result-") and entry.name.endswith(".json")):
                continue
            if entry.name == keep_name:
                continue
            if entry.is_symlink():
                raise toolsandbox_mounts.ProgramLocationRefused("output target refused: symlink in .run")
            beneath_io.drop_child(rfd, entry.name)
    finally:
        os.close(rfd)


def _write_node_env_safe(
    output_dir: str | Path,
    workspace_root: str | Path | None,
    spec: ToolSpec,
    binary: str | None,
    config: ToolServiceConfig,
) -> None:
    try:
        workspace = str(workspace_root) if workspace_root else str(settings.studio_workspace())
        app_root = str(Path(env_fingerprint.__file__).resolve().parents[2])
        red = env_fingerprint.Redactor.from_env(workspace=workspace, app_root=app_root)
        bundled = tool_supply.is_bundled(spec.name, spec.name in config.binaries, config.bundled_tools)
        source = "bundled" if bundled else ("configured" if spec.name in config.binaries else "installed")
        info = env_fingerprint.tool_identity(spec.name, spec.version, binary, source, red)
        doc = env_fingerprint.node_document(output_dir, info, red, workspace)
        toolsandbox_mounts.write_host_run_json(
            output_dir, env_fingerprint.ENV_FILE, doc, workspace_root=workspace_root,
        )
    except Exception:  # noqa: BLE001 — initialization mirror must never fail a run
        logging.getLogger(__name__).warning("env fingerprint worker failed", exc_info=True)


def _start_node_env_safe(spec: ToolSpec, params: dict[str, Any], output_dir: str | Path,
                         config: ToolServiceConfig) -> None:
    try:
        binary = str(params.get("binary_path") or "") or None
        t = threading.Thread(
            target=_write_node_env_safe,
            args=(output_dir, params.get("_workspace_root"), spec, binary, config),
            name="env-fingerprint",
            daemon=True,
        )
        t.start()
    except Exception:  # noqa: BLE001 — initialization mirror must never fail a run
        logging.getLogger(__name__).warning("env fingerprint thread not started", exc_info=True)


def _write_result_record_safe(
    output_dir: str | Path,
    run_id: str,
    result: dict[str, Any],
    receipt_token: str | None,
    workspace_root: str | Path | None,
) -> bool:
    name = run_records.result_record_path(output_dir, run_id).name
    try:
        doc: dict[str, Any] = {
            "schema": run_records.RESULT_SCHEMA,
            "run_id": run_id,
            "written_at": datetime.now(UTC).isoformat(),
            "result": result,
        }
        if receipt_token:
            doc["receipt"] = run_records._receipt_mac(receipt_token, json.loads(json.dumps(doc, default=str)))
        toolsandbox_mounts.write_host_run_json(
            output_dir, name, doc, workspace_root=workspace_root, indent=None,
        )
        return True
    except (OSError, TypeError, ValueError, toolsandbox_mounts.ProgramLocationRefused):
        logging.getLogger(__name__).exception("result record not written: %s/.run/%s", output_dir, name)
        return False


def _write_run_manifest(output_dir: str, run_id: str, binary: str, inputs: list[str],
                        outputs: list[dict[str, Any]], workspace_root: str | Path | None = None) -> None:
    """The run's file manifest (P2-M2). Never fails the run. Sync."""
    from topdown_agent.runtime.identity import build_manifest
    try:
        kept = [o for o in outputs if run_records.RUN_SUBDIR not in Path(o.get("path") or "").parts]
        manifest_doc = build_manifest(run_id, binary, inputs, kept)
        if run_records.write_manifest is not _ORIG_WRITE_MANIFEST:
            beneath_io.call_with_anchor(
                workspace_root, run_records.write_manifest, output_dir, run_id, manifest_doc,
            )
        else:
            toolsandbox_mounts.write_host_run_json(
                output_dir, run_records.manifest_name(run_id), manifest_doc, workspace_root=workspace_root,
            )
    except Exception:  # noqa: BLE001 — a mirror never fails the run
        logging.getLogger(__name__).warning("run manifest not written for %s", output_dir, exc_info=True)


def _guard_run_record_targets(output_dir: str | Path, run_id: str, workspace_root: str | Path | None) -> None:
    rdir = run_records.run_dir(output_dir)
    toolsandbox_mounts.check_host_dir_nofollow(
        rdir, output_root=output_dir, workspace_root=workspace_root, check_entries=True,
    )
    for fname in (run_records.result_record_path(output_dir, run_id), rdir / run_records.manifest_name(run_id)):
        toolsandbox_mounts.validate_host_output_write(
            fname, output_root=output_dir, workspace_root=workspace_root,
        )


async def _persist_run_records(
    final: ToolResult,
    params: dict[str, Any],
    execution: dict[str, Any],
    observation: dict[str, Any],
    receipt_token: str | None,
) -> ToolResult:
    run_id = str(params.get("run_id") or "")
    ws_root = params.get("_workspace_root")
    try:
        await _inventory_thread(_guard_run_record_targets, final.output_dir, run_id, ws_root)
    except toolsandbox_mounts.ProgramLocationRefused as exc:
        return replace(final, status="failed", error_code="TOOL_LOCATION_REFUSED",
                       error_message=str(exc), output_files=())
    await asyncio.to_thread(
        _write_result_record_safe, final.output_dir, run_id, _result_to_dict(final), receipt_token, ws_root,
    )
    await asyncio.to_thread(
        _write_run_manifest, final.output_dir, run_id, execution["binary"],
        execution["inputs"], observation.get("outputs") or [], ws_root,
    )
    return final


def _result_to_dict(result: ToolResult) -> dict[str, Any]:
    from dataclasses import asdict
    return asdict(result)


async def _judge_inputs(spec: ToolSpec, result: ToolResult, src_before: dict[str, Any],
                       execution: dict[str, Any], output_dir: str | Path) -> ToolResult:
    """The before/after comparison's verdict on a finished run (DESIGN §3.3).

    A rewritten or unconfirmable input fails the run (a cancelled run stays cancelled; the
    record still says what changed, so the marks in the store follow either way).
    """
    try:
        findings = await _inventory_thread(
            lambda: input_integrity.compare(src_before, own_dir=output_dir))
    except Exception as exc:  # noqa: BLE001 — a comparison that broke confirms nothing
        findings = [{"path": p, "before": b, "status": "unconfirmed", "origin": "user", "node_dir": None,
                     "error": f"比对出错：{exc}"} for p, b in src_before.items() if b is not None]
    copies = list(execution.get("staged_copies_changed") or ())
    modified = [f for f in findings if f["status"] == "modified"]
    report: dict[str, Any] = {
        "compare": "changed" if findings else "ok",
        "changed": modified, "unconfirmed": [f for f in findings if f["status"] == "unconfirmed"],
        "copies_changed": copies,
    }
    code, message = input_integrity.verdict(findings, spec.name)
    metadata = {**result.metadata, "input_integrity": report}
    if code is None or result.status == "cancelled":
        return replace(result, metadata=metadata)
    if result.status == "failed" and result.error_message:
        message += f" | 工具本身的结果：{result.error_message}"
    return replace(result, status="failed", error_code=code, error_message=message,
                   output_files=(), metadata=metadata)


def _collect_facts_and_l4(
    spec: ToolSpec,
    result: ToolResult,
    input_specs: tuple[InputSpec, ...],
    params: dict[str, Any],
    log_file: Path,
    run_id: str,
) -> tuple[dict[str, Any], Any]:
    from .facts import compute_facts
    from .result_checks import l4

    has_l4 = l4.has_l4_checks(spec)
    eff_params = (
        dict(result.params_used)
        if isinstance(result.params_used, dict)
        else {k: v for k, v in params.items() if k not in {"binary_path", "run_id"} and not k.startswith("_")}
    )
    ws_raw = params.get("_workspace_root")
    with toolsandbox_host.host_read_scope(output_root=result.output_dir, workspace_root=ws_raw):
        l4_outcome = l4.current_l4_outcome()
        if l4_outcome is None and has_l4:
            l4_outcome = l4.run_l4_checks(
                l4.L4Input(
                    spec=spec,
                    output_root=Path(result.output_dir),
                    output_files=result.output_files,
                    log_file=log_file,
                    params=eff_params,
                    workspace_root=Path(ws_raw) if ws_raw else None,
                ),
            )
        cached = (
            l4.current_computed_facts(output_files=result.output_files, run_id=run_id or None)
            if result.status == "completed" else None
        )
        if cached is not None:
            return cached, l4_outcome
        with l4.precomputed_l4_scope(l4_outcome):
            facts_doc = compute_facts(
                spec,
                output_files=result.output_files,
                input_paths=tuple(s.path for s in input_specs),
                params=eff_params,
                run_id=run_id or None,
                log_file=log_file if has_l4 else None,
            )
    return facts_doc, l4_outcome


async def _collect_execution_artifacts(
    spec: ToolSpec,
    result: ToolResult,
    input_specs: tuple[InputSpec, ...],
    params: dict[str, Any],
    execution: dict[str, Any],
    run_id: str,
) -> dict[str, Any]:
    from .modification_contract import observe_modifications
    from .result_checks import status as rc_status

    log_file = Path(result.log_file) if result.log_file else Path(result.output_dir) / f"{spec.name}_stdout.log"
    output_blocked = result.error_code == "TOOL_LOCATION_REFUSED" or bool(execution.get("output_unreadable"))
    if output_blocked:
        why = "refused:output_unreadable" if execution.get("output_unreadable") else "refused:location_refused"
        observation = {
            "schema": 1, "status": result.status, "exit_code": result.exit_code,
            "elapsed_seconds": result.duration_seconds, "outputs": [], "unregistered_outputs": [],
            "unregistered_status": "skipped", "collection_status": why,
        }
    else:
        observation = await _inventory_thread(
            _collect_observation, tool=spec.name, status=result.status, exit_code=result.exit_code,
            elapsed_seconds=result.duration_seconds, output_files=result.output_files,
            output_root=Path(result.output_dir), log_file=log_file, runtime_params=dict(params),
            tool_version=spec.version,
        )
    execution["params_effective"] = dict(result.params_used)
    if not output_blocked:
        execution["modifications"] = await asyncio.to_thread(
            observe_modifications, execution.get("modifications"), log_file, spec,
        )
    execution["observation"] = observation
    if run_id:
        execution["manifest"] = f"{run_records.RUN_SUBDIR}/{run_records.manifest_name(run_id)}"
    if output_blocked or result.status != "completed":
        execution.pop("verification", None)
    if output_blocked:
        execution["facts"] = {"schema": 2, "facts_status": "skipped:output_refused"}
    else:
        facts_doc, l4_outcome = await asyncio.to_thread(
            _collect_facts_and_l4, spec, result, input_specs, params, log_file, run_id,
        )
        execution["facts"] = facts_doc
        if l4_outcome is not None and l4_outcome.results:
            execution["l4_checks"] = rc_status.serialize_l4_results(l4_outcome.results)
            if result.status == "completed" and isinstance(execution.get("verification"), dict):
                execution["verification"] = rc_status.apply_l4_to_verification(
                    execution["verification"], l4_outcome.results,
                )
    return observation


async def _snapshot_workspace_draft(spec: ToolSpec, params: dict[str, Any]) -> tuple[Path | None, str | None]:
    from . import pack_verification, toolpacks

    ws_root_param = params.get("_workspace_root") if spec.origin == "workspace" else None
    if not ws_root_param:
        return None, None
    candidate_draft = toolpacks.pack_suite_dir(spec)
    if candidate_draft is None or not candidate_draft.is_dir():
        return None, None
    return candidate_draft, await _inventory_thread(pack_verification.digest_tree, candidate_draft)


async def _prepare_pre_step(
    cfg: engine.RunConfig, params: dict[str, Any], execution: dict[str, Any], run_id: str,
) -> tuple[bool, Any, Path | None, str | None, ToolResult | None]:
    from .modification_contract import modification_configuration

    try:
        if (out_err := await engine._refuse_invalid_output(
                cfg.spec, cfg.output_root, params, cfg.extra_ro, execution=execution)) is not None:
            return False, None, None, None, out_err
        execution["modifications"] = await asyncio.to_thread(
            modification_configuration, cfg.spec, params, workspace=cfg.output_root)
        if run_id:
            await asyncio.to_thread(
                _clear_stale_results_beneath, cfg.output_root, run_id, params.get("_workspace_root"))
        _start_node_env_safe(cfg.spec, params, cfg.output_root, cfg.config)
        readonly_products = await asyncio.to_thread(tool_settings.read_readonly_products_for, cfg.spec)
        src_before = await _inventory_thread(
            lambda: input_integrity.snapshot([str(Path(s.path)) for s in cfg.input_specs], own_dir=cfg.output_root))
        await _inventory_thread(input_integrity.release_products, cfg.output_root)
        draft_dir, draft_digest_before = await _snapshot_workspace_draft(cfg.spec, params)
        return readonly_products, src_before, draft_dir, draft_digest_before, None
    except asyncio.CancelledError:
        return False, None, None, None, await engine._cancel_before_launch(cfg, None, params, execution)


@bounded_walk.inventory_session
async def run_tool_process(
    spec: ToolSpec,
    input_specs: tuple[InputSpec, ...],
    output_dir: str | Path,
    params: dict[str, Any],
    config: ToolServiceConfig,
    *,
    cancel_requested: asyncio.Event | None = None,
    on_progress: Callable[[ToolProgress], Awaitable[None]] | None = None,
    extra_ro: tuple[str, ...] = (),
    on_identity: Callable[[dict[str, Any]], None] | None = None,
    receipt: tuple[str, asyncio.Event] | None = None,
) -> ToolResult:
    """Run the tool, then attach the execution record (design §10.1).

    Collected after the inner run returns, so it covers every exit path, runs
    after staged inputs were removed, and never counts toward the measured
    duration. `observation.collect` never raises, and neither does
    `compute_facts` (the result facts of §10.2).
    """
    from . import pack_verification
    from .result_checks import l4
    # The program and the inputs as given: argv only shows the staged copies,
    # which the runner removes (provenance, design §10.5).
    run_id = str(params.get("run_id") or "")
    execution: dict[str, Any] = {
        "binary": str(params.get("binary_path") or ""),
        "inputs": [str(s.path) for s in input_specs],
        "tool_origin": spec.origin,
        "run_id": run_id,
    }
    pre_cfg = engine.RunConfig(
        spec=spec, input_specs=input_specs, output_root=Path(output_dir),
        config=config, extra_ro=extra_ro, on_progress=on_progress,
    )
    readonly_products, src_before, draft_dir, draft_digest_before, early = await _prepare_pre_step(
        pre_cfg, params, execution, run_id,
    )
    if early is not None:
        return early
    # X9: ``receipt`` is (token, gate). The token is committed to the registration row
    # before the gate opens and no program starts before then; the result record
    # carries an HMAC under it, which a tool in .run/ cannot make.
    receipt_token, receipt_gate = receipt if receipt is not None else (None, None)
    with l4.l4_carry_scope():
        with (beneath_io.anchor_scope(params.get("_workspace_root")),
              staging.run_scope(output_dir, [s.path for s in input_specs], run_id, execution)):
            result = await engine.run_step(
                spec, input_specs, output_dir, params, config, execution,
                cancel_requested=cancel_requested, on_progress=on_progress,
                extra_ro=extra_ro, on_identity=on_identity, receipt_gate=receipt_gate,
                src_before=src_before,
            )
        if draft_dir is not None and draft_digest_before is not None:
            draft_digest_after = await _inventory_thread(pack_verification.digest_tree, draft_dir)
            if draft_digest_after == draft_digest_before:
                execution["draft_digest"] = draft_digest_before
            else:
                execution["draft_digest"] = None
                execution["draft_modified_during_run"] = True
        result = await _judge_inputs(spec, result, src_before, execution, output_dir)
        if result.status == "completed" and readonly_products:
            # Products stay read-only until the session is deleted.
            execution["readonly"] = await _inventory_thread(
                input_integrity.harden_products, output_dir, result.output_files, run_id)
        observation = await _collect_execution_artifacts(spec, result, input_specs, params, execution, run_id)
    final = replace(result, metadata={**result.metadata, "execution": execution})
    # The whole plan has run and the verdict, facts and analysis are all in:
    # this is the evidence that the run finished (DEC-012c §1, DEC-012d §13).
    # Written before the result goes to the job manager.
    if run_id:
        return await _persist_run_records(final, params, execution, observation, receipt_token)
    return final
