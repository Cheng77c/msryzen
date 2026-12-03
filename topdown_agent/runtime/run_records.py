"""Run records as files under ``<node_dir>/.run/`` (design §10.1, C9).

The agent inspects a run with bash — ``cat``/``grep`` on these files — instead of
a dedicated query tool:

- ``status.json``    — the node's state, refreshed on each runner heartbeat
  while it runs and rewritten once it reaches a terminal state;
- ``execution.json`` — the execution record (argv, effective params,
  observation) the runner attached to the result;
- ``facts.json``     — result facts, when the execution record carries them;
- ``<group_dir>/.run/run.json`` — a workflow's steps and where each one ran.

The database stays the source of truth. These are mirrors: every writer here
is sync (call through ``asyncio.to_thread``) and swallows its own failure,
because a mirror that cannot be written must never fail the run it describes.
"""
from __future__ import annotations

import hmac
import json
import logging
import os
import stat
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from topdown_agent.common import atomic, jsonio
from topdown_agent.service import beneath_io

logger = logging.getLogger(__name__)

RUN_SUBDIR = ".run"


def run_dir(node_dir: str | Path) -> Path:
    return Path(node_dir) / RUN_SUBDIR


def _split_run_path(path: str | Path) -> tuple[Path, str]:
    p = Path(path)
    parts = p.parts
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] == RUN_SUBDIR and idx < len(parts) - 1:
            root = Path(*parts[:idx]) if idx > 0 else Path(".")
            return root, "/".join(parts[idx:])
    return (p.parent if str(p.parent) else Path(".")), p.name


def write_json_atomic(path: str | Path, obj: Any, *, workspace_root: str | Path | None = None) -> None:
    """Publish a complete run mirror, logging any write failure."""
    try:
        text = jsonio.dumps(obj, indent=2, default=str)
        with beneath_io.anchor_scope(workspace_root):
            root, rel = _split_run_path(path)
            if not os.path.lexists(root):
                beneath_io.ensure_root_dir(root)
            beneath_io.write_text_atomic(root, rel, text, mode=0o600, mkdir_parents=True, sync=True)
    except (atomic.StateFileWriteError, OSError, TypeError, ValueError, beneath_io.BeneathPathError) as exc:
        # isolation point: the database is authoritative for live run state.
        logger.exception("run record not written: %s (%s)", path, exc)


def write_execution(node_dir: str | Path, execution: dict[str, Any],
                    *, workspace_root: str | Path | None = None) -> None:
    write_json_atomic(run_dir(node_dir) / "execution.json", execution, workspace_root=workspace_root)


def write_facts(node_dir: str | Path, facts: dict[str, Any], *, workspace_root: str | Path | None = None) -> None:
    write_json_atomic(run_dir(node_dir) / "facts.json", facts, workspace_root=workspace_root)


def write_status(node_dir: str | Path, status: dict[str, Any], *, workspace_root: str | Path | None = None) -> None:
    write_json_atomic(
        run_dir(node_dir) / "status.json",
        {**status, "updated_at": datetime.now(timezone.utc).isoformat()},
        workspace_root=workspace_root,
    )


def write_run_manifest(group_dir: str | Path, manifest: dict[str, Any],
                       *, workspace_root: str | Path | None = None) -> None:
    write_json_atomic(run_dir(group_dir) / "run.json", manifest, workspace_root=workspace_root)


def settle_manifest_step(group_dir: str | Path, job_group_id: str,
                         entry: dict[str, Any], superseded: frozenset[str] | set[str] = frozenset(),
                         *, workspace_root: str | Path | None = None) -> None:
    """Record a step that finished after its workflow's runner was gone (a
    restart), the way the runner settles one: it takes the step's own entry or
    its template step's PENDING slot, else goes after that step's other shards.
    Only in this group's own run.json, never over another node's entry."""
    rel = f"{RUN_SUBDIR}/run.json"
    path = run_dir(group_dir) / "run.json"
    with beneath_io.anchor_scope(workspace_root):
        try:
            manifest = json.loads(beneath_io.read_text(group_dir, rel))
        except (OSError, ValueError, beneath_io.BeneathPathError):
            return
        if manifest.get("job_group_id") != job_group_id:
            return
        steps = manifest.setdefault("steps", [])
        own = next((i for i, e in enumerate(steps) if e.get("node_id") == entry["node_id"]), None)
        if own is not None:
            # Only the RUNNING placeholder written when the step was submitted is
            # replaced; an entry the runner settled stays, with what a decision added
            # to it (``excluded``).
            if steps[own].get("status") == "RUNNING":
                placeholder = {k: v for k, v in steps[own].items() if k != "note"}
                steps[own] = {**placeholder, **entry}
                write_json_atomic(path, manifest)
            return
        label = entry["step_id"]
        base = label.split("[", 1)[0]
        # an entry of the same label that points at a node a later pass replaced is the one this entry
        # takes over (the second pass died before it wrote its own)
        old = next((i for i, e in enumerate(steps)
                    if e.get("step_id") == label and e.get("node_id") in superseded), None)
        if old is not None:
            steps[old] = entry
            write_json_atomic(path, manifest)
            return
        slot = next((i for i, e in enumerate(steps)
                     if not e.get("node_id") and (
                         e.get("step_id") == label
                         or (e.get("step_id") == base and e.get("status") == "PENDING"))),
                    None)
        if slot is not None:
            steps[slot] = entry
        else:
            same = [i for i, e in enumerate(steps)
                    if str(e.get("step_id", "")).split("[", 1)[0] == base]
            if not same:
                return
            steps.insert(same[-1] + 1, entry)
        write_json_atomic(path, manifest)


def reused_steps(group_dir: str | Path, *, workspace_root: str | Path | None = None) -> dict[str, str]:
    """``{step label: node id}`` for the steps a workflow reused from an
    earlier identical run — recorded only in its run.json, since the run
    submitted nothing for them. Empty when the manifest is missing."""
    try:
        with beneath_io.anchor_scope(workspace_root):
            manifest = json.loads(beneath_io.read_text(group_dir, f"{RUN_SUBDIR}/run.json"))
    except (OSError, ValueError, beneath_io.BeneathPathError):
        return {}
    return {e["step_id"]: e["node_id"] for e in manifest.get("steps", ())
            if e.get("reused") and e.get("node_id") and e.get("step_id")}


def running_status(progress: Any, started_at: str) -> dict[str, Any]:
    """The status.json body for a heartbeat (`progress` is a ToolProgress)."""
    return {
        "status": "RUNNING",
        "tool": progress.tool,
        "started_at": started_at,
        "elapsed_seconds": progress.elapsed_seconds,
        "message": progress.message,
        "last_log_line": progress.last_log_line,
    }


def write_final_records(node_dir: str | Path, execution: dict[str, Any] | None,
                        status: dict[str, Any], *, workspace_root: str | Path | None = None) -> None:
    """A finished node's execution.json, facts.json (when the record carries
    facts) and terminal status.json. A missing node directory is left missing:
    a mirror does not create the thing it mirrors."""
    with beneath_io.anchor_scope(workspace_root):
        try:
            with beneath_io.open_root(node_dir):
                pass
        except (OSError, beneath_io.BeneathPathError):
            return
        if execution is not None:
            write_execution(node_dir, execution)
            if execution.get("facts"):
                write_facts(node_dir, execution["facts"])
        write_status(node_dir, status)


# ── Outputs record (P0-4, DEC-014 §1) ─────────────────────────────────────────
#
# What the run produced, as the verdict saw it: every file a declared pattern
# matched, split into the ones this run wrote ("outputs") and the ones an earlier
# run left in the reused directory ("stale"). Beside the result record, named by
# the same execution run id; earlier runs' records stay as history.

OUTPUTS_SCHEMA = 1


def outputs_record_path(node_dir: str | Path, run_id: str) -> Path:
    return run_dir(node_dir) / f"outputs-{run_id}.json"


def write_outputs_record(node_dir: str | Path, run_id: str, *, outputs: list[dict[str, Any]],
                         stale: list[dict[str, Any]], baseline_entries: int,
                         empty_required: list[str]) -> str:
    """Write ``outputs-<run_id>.json``; returns its path relative to the node
    directory (``.run/outputs-<run_id>.json``). Atomic; a failed write is logged
    and swallowed like the other mirrors."""
    path = outputs_record_path(node_dir, run_id)
    write_json_atomic(path, {
        "schema": OUTPUTS_SCHEMA, "run_id": run_id,
        "written_at": datetime.now(timezone.utc).isoformat(),
        # How many files and directories the directory held before the run
        # started — the snapshot "fresh" is measured against.
        "baseline_entries": baseline_entries,
        "outputs": outputs, "stale": stale, "empty_required": empty_required,
    })
    return f"{RUN_SUBDIR}/{path.name}"


# ── Run manifest (P2-M2, G2-6) ────────────────────────────────────────────────
#
# What a run read and produced with the sha256 of each, taken when the run
# closed. The RO-Crate and the step identity read it; neither hashes a file
# later. Named by the execution run id; a run that has none is "not collected".

def manifest_name(run_id: str) -> str:
    return f"manifest-{run_id}.json"


def write_manifest(node_dir: str | Path, run_id: str, manifest: dict[str, Any],
                   *, workspace_root: str | Path | None = None) -> str:
    """Write ``manifest-<run_id>.json``; returns its path relative to the node directory."""
    write_json_atomic(run_dir(node_dir) / manifest_name(run_id), manifest, workspace_root=workspace_root)
    return f"{RUN_SUBDIR}/{manifest_name(run_id)}"


def read_manifest(node_dir: str | Path, rel: str | None,
                  *, workspace_root: str | Path | None = None) -> dict[str, Any] | None:
    """The manifest a run recorded (``execution["manifest"]``), or None when the
    run recorded none or it cannot be read."""
    if not rel:
        return None
    try:
        with beneath_io.anchor_scope(workspace_root):
            doc = json.loads(beneath_io.read_text(node_dir, rel))
    except (OSError, ValueError, beneath_io.BeneathPathError):
        return None
    return doc if isinstance(doc, dict) else None


# ── Result record (P0-3b, DEC-012c §1) ────────────────────────────────────────
#
# The proof that a run *finished*: the runner writes it once it has walked the
# whole plan and reached its complete verdict (judge, verify_run, facts and
# analysis included), and before it hands the result to the job manager. After
# a restart a node with no live supervised process is closed out from this file
# or, if there is none, as LOST — never from "the outputs look complete".
# Unlike the mirrors above it is evidence, so it is fsynced and its name carries
# the execution run id: only the record of *this* run can ever be found.

RESULT_SCHEMA = 1
_RESULT_PREFIX = "result-"


def result_record_path(node_dir: str | Path, run_id: str) -> Path:
    return run_dir(node_dir) / f"{_RESULT_PREFIX}{run_id}.json"


def _receipt_mac(token: str, doc: dict[str, Any]) -> str:
    """HMAC-SHA256 under ``token`` of the whole record (schema, run id, time, result),
    canonicalised after a JSON round trip: changing any field, or copying a receipt
    onto a different result, no longer matches."""
    canon = json.dumps(doc, sort_keys=True, ensure_ascii=True, separators=(",", ":"), default=str)
    return hmac.new(token.encode(), canon.encode(), "sha256").hexdigest()


def _assert_regular_or_missing_entry(dir_fd: int, name: str) -> None:
    try:
        st = beneath_io.stat_entry(dir_fd, name, follow=False)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode) or stat.S_ISDIR(st.st_mode):
        raise beneath_io.BeneathPathError(f"refusing symlink or dir result record: {name}")


def _write_result_body(node_dir: str | Path, name: str, body: bytes) -> None:
    beneath_io.ensure_root_dir(node_dir)
    rfd = beneath_io.open_dir(node_dir, RUN_SUBDIR, mkdir_parents=True)
    try:
        _assert_regular_or_missing_entry(rfd, name)
        with atomic.atomic_write(name, mode=0o600, dst_dir_fd=rfd) as f:
            f.write(body)
    finally:
        os.close(rfd)


def write_result_record(node_dir: str | Path, run_id: str, result: dict[str, Any],
                        receipt_token: str | None = None,
                        *, workspace_root: str | Path | None = None) -> bool:
    """Atomically write ``result-<run_id>.json`` (temp file, fsync, rename,
    fsync of the directory). Returns False, after logging, when it could not be
    written: the live path still finishes the node, and a restart then says LOST.

    ``receipt_token``: a secret the backend persisted in the run's registration row
    before the tool started and never gives the tool. The tool can write into
    ``.run/``, so the record carries ``receipt`` = HMAC(token, the record) and only
    a record whose receipt checks counts as the runner's (X9)."""
    name = f"{_RESULT_PREFIX}{run_id}.json"
    path = run_dir(node_dir) / name
    try:
        if len(beneath_io.split_rel(name)) != 1:
            raise beneath_io.BeneathPathError(f"unsafe result filename: {name}")
        doc = {"schema": RESULT_SCHEMA, "run_id": run_id,
               "written_at": datetime.now(timezone.utc).isoformat(), "result": result}
        if receipt_token:
            doc["receipt"] = _receipt_mac(receipt_token, json.loads(json.dumps(doc, default=str)))
        body = jsonio.dumps(doc, indent=None, default=str).encode("utf-8")
        beneath_io.call_with_anchor(workspace_root, _write_result_body, node_dir, name, body)
        return True
    except (OSError, TypeError, ValueError, beneath_io.BeneathPathError) as exc:
        # isolation point: a missing recovery receipt must let the live runner finish.
        logger.exception("result record not written: %s (%s)", path, exc)
        return False


def read_result_record(node_dir: str | Path, run_id: str | None,
                       receipt_token: str | None = None,
                       *, workspace_root: str | Path | None = None) -> tuple[str, dict[str, Any] | None, str]:
    """``(state, result dict, why)`` for the run's record: state is ``"ok"``,
    ``"missing"`` or ``"corrupt"`` (empty file, bad JSON, wrong run id or shape —
    a full /share volume has produced zero-byte files). Only the file named by
    this exact run id is looked at; there is no globbing (DEC-012d §7). When the
    registration row holds a ``receipt_token`` the record must carry a receipt that
    is the HMAC of its own content, else it is ``"corrupt"`` (a tool wrote or
    changed it, X9); a row without one is a run from before receipts."""
    if not run_id:
        return "missing", None, "no execution run id recorded"
    name = f"{_RESULT_PREFIX}{run_id}.json"
    try:
        if len(beneath_io.split_rel(name)) != 1:
            raise beneath_io.BeneathPathError(f"unsafe result filename: {name}")
        with beneath_io.anchor_scope(workspace_root):
            raw = beneath_io.read_text(node_dir, f"{RUN_SUBDIR}/{name}")
    except FileNotFoundError:
        return "missing", None, f"{name} does not exist"
    except UnicodeDecodeError as exc:
        return "corrupt", None, f"{name} is not valid UTF-8: {exc}"
    except (OSError, beneath_io.BeneathPathError) as exc:
        return "corrupt", None, f"{name} unreadable: {exc}"
    try:
        doc = json.loads(raw)
        result = doc["result"]
        if doc.get("schema") != RESULT_SCHEMA or doc.get("run_id") != run_id:
            raise ValueError("schema or run id mismatch")
        if receipt_token:
            body = {k: v for k, v in doc.items() if k != "receipt"}
            if not (isinstance(doc.get("receipt"), str)
                    and hmac.compare_digest(doc["receipt"], _receipt_mac(receipt_token, body))):
                raise ValueError("receipt missing or wrong")
        if result.get("status") not in ("completed", "failed", "cancelled"):
            raise ValueError(f"bad status {result.get('status')!r}")
        for key in ("tool", "output_dir", "started_at", "finished_at"):
            if key not in result:
                raise ValueError(f"missing {key}")
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        return "corrupt", None, f"{name} is damaged ({len(raw)} bytes): {exc}"
    return "ok", result, ""


def _drop_stale_entry(rfd: int, name: str) -> None:
    try:
        beneath_io.drop_entry(rfd, name)
    except (OSError, beneath_io.BeneathPathError):
        pass


def _clear_stale_in_run_dir(node_dir: str | Path, keep_name: str,
                            workspace_root: str | Path | None = None) -> None:
    rfd = beneath_io.call_with_anchor(workspace_root, beneath_io.open_dir, node_dir, RUN_SUBDIR)
    try:
        for entry in beneath_io.listdir(rfd):
            if entry.name.startswith(_RESULT_PREFIX) and entry.name.endswith(".json") and entry.name != keep_name:
                _drop_stale_entry(rfd, entry.name)
    finally:
        os.close(rfd)


def clear_stale_results(node_dir: str | Path, keep_run_id: str,
                        *, workspace_root: str | Path | None = None) -> None:
    """Before a run starts: drop the result records of earlier runs in this
    (reused) node directory, so none can be taken for this run's."""
    try:
        _clear_stale_in_run_dir(node_dir, f"{_RESULT_PREFIX}{keep_run_id}.json", workspace_root)
    except (OSError, beneath_io.BeneathPathError):
        pass
