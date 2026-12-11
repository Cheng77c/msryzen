"""Sandboxed replay execution and artifact evidence verification helpers."""
from __future__ import annotations

import asyncio
import contextlib
import csv
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

from topdown_agent.path_bounds import is_within
from topdown_agent.platform_layer import fd as fd_helpers
from topdown_agent.runtime import run_table
from topdown_agent.service import staging, toolsandbox

REPLAY_TIMEOUT_S = 300.0
REPLAY_REL_TOL = 1e-9
APPEARS_IN_MAX_BYTES = 16 * 1024 * 1024
HASH_MAX_BYTES = 256 * 1024 * 1024
MAX_EVIDENCE_PER_REQ = 8
MAX_EVIDENCE_TOTAL = 64
MIN_GAP_ATTEMPTS = 2
MTIME_COARSE_SLACK_S = 0.02
CHECK_TO_EVIDENCE_KIND = {"run": "run", "artifact": "file", "replay": "replay", "judgment": "judgment"}
DEGRADED_CODES = frozenset({"no_provenance", "replay_unavailable"})

_BOOTSTRAP = (
    "import os,runpy,sys;fd=int(sys.argv[1]);os.write(fd,b'1');os.close(fd);"
    "sys.argv=sys.argv[2:];runpy.run_path(sys.argv[0],run_name='__main__')"
)


@dataclass(frozen=True, slots=True)
class FailureRecord:
    """Single structured verification failure reason."""
    req_id: str | None
    code: str
    detail: str
    evidence_idx: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"req_id": self.req_id, "code": self.code, "detail": self.detail}
        return out if self.evidence_idx is None else {**out, "evidence_idx": self.evidence_idx}

    def line(self) -> str:
        return f"{f'{self.req_id} ' if self.req_id else ''}{self.code}: {self.detail}"


@dataclass(frozen=True, slots=True)
class ItemOutcome:
    """Verification outcome for a single evidence item."""
    ok: bool
    failures: tuple[FailureRecord, ...] = ()
    degraded_codes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ReplayResult:
    """Outcome of executing and checking a single ``replay`` evidence item."""
    ok: bool
    code: str | None = None
    detail: str = ""
    degraded_code: str | None = None
    output_hashes: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class FileVerifyEnv:
    """Workspace context needed to verify a ``file`` evidence item."""
    workspace: Path
    created_ts: float
    signatures: Mapping[str, Any]
    written_paths: set[Path]
    run_covers_file: Callable[[str, Path, float], bool]
    all_run_ids: tuple[str, ...]
    replay_by_ref: Mapping[str, ReplayResult]
    replay_by_global: Mapping[int, ReplayResult]
    hash_max_bytes: int = HASH_MAX_BYTES


@dataclass(frozen=True, slots=True)
class PrecheckEnv:
    """Shared database, workspace, and claim-slot context for synchronous item precheck."""
    conn: Any
    workspace: Path
    thread_id: str
    signatures: dict[str, dict[str, Any]]
    slot_kinds: Mapping[str, str] = field(default_factory=dict)
    goal_created_ts: float | None = None


@dataclass(frozen=True, slots=True)
class ParsedGapAttempt:
    """Structured interpretation of one entry in ``gap.attempts``."""
    is_run_ref: bool
    run_id: str
    raw_snippet: str


_SLOT_REF_RE = re.compile(r"\A[^#\s]+#(?:0|[1-9]\d*)\Z")
_GAP_RUN_ID_RE = re.compile(r"([^\s()（）]+)")
_NON_JUDGMENT_EVIDENCE_KINDS = frozenset({"run", "file", "replay", "gap"})
_JUDGMENT_REF_EXAMPLE = (
    '{"id": "R2", "outcome": "met", "evidence": [{"kind": "judgment", "text": "...", "refs": ["R1#0"]}]}'
)


def resolve_workspace_path(workspace: Path, raw: Any) -> tuple[Path | None, str | None]:
    """Resolve a claim path against ``workspace``; reject traversal or symlink escapes."""
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        return None, "missing_path"
    candidate = Path(raw.strip())
    joined = candidate if candidate.is_absolute() else workspace / candidate
    if not is_within(workspace, joined):
        return None, "path_outside_workspace"
    return joined.resolve(), None


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of ``path`` using streaming 1 MiB reads."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def sig_key(workspace: Path, resolved: Path) -> str:
    """Canonical relative signature key for a resolved path inside ``workspace``."""
    ws_real = workspace.resolve()
    return resolved.relative_to(ws_real).as_posix() if is_within(ws_real, resolved) else str(resolved)


def compute_file_signature(path: Path, *, hash_max_bytes: int = HASH_MAX_BYTES) -> dict[str, Any]:
    """Compute TOCTOU freeze signature: sha256 up to ``hash_max_bytes``, else stat tuple."""
    st = path.stat()
    if st.st_size <= hash_max_bytes:
        return {"kind": "sha256", "size": int(st.st_size), "sha256": sha256_file(path)}
    return {"kind": "stat", "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns), "inode": int(st.st_ino)}


def parse_kv_output(stdout: str) -> dict[str, str]:
    """Parse ``KEY=VALUE`` lines from replay stdout (later duplicate keys win)."""
    parsed: dict[str, str] = {}
    for line in stdout.splitlines():
        if "=" in (stripped := line.strip()):
            key, value = stripped.split("=", 1)
            if (clean_key := key.strip()) and not any(ch.isspace() for ch in clean_key):
                parsed[clean_key] = value.strip()
    return parsed


def _as_finite_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float, str)):
        try:
            num = float(value.strip() if isinstance(value, str) else value)
        except ValueError:
            return None
        return num if math.isfinite(num) else None
    return None


def compare_expect(
    expect: Mapping[str, Any], parsed: Mapping[str, str], *, rel_tol: float = REPLAY_REL_TOL,
) -> tuple[bool, str, list[tuple[Any, str]]]:
    """Compare expected key/value assertions against parsed stdout values."""
    matched_pairs: list[tuple[Any, str]] = []
    for key, expected in expect.items():
        if key not in parsed:
            return False, f"replay output missing key {key}", []
        got, exp_num, got_num = parsed[key], _as_finite_float(expected), _as_finite_float(parsed[key])
        if exp_num is not None and got_num is not None:
            if not math.isclose(got_num, exp_num, rel_tol=rel_tol, abs_tol=0.0):
                return False, f"key {key} expected {expected!r}, got {got!r}", []
        elif got != str(expected):
            return False, f"key {key} expected {str(expected)!r}, got {got!r}", []
        matched_pairs.append((expected, got))
    return True, "", matched_pairs


def check_appears_in(
    workspace: Path, appears_in: str, matched_pairs: Sequence[tuple[Any, str]],
) -> tuple[str | None, str]:
    """Verify every expected/replayed value appears inside a bounded UTF-8 text artifact."""
    resolved, path_err = resolve_workspace_path(workspace, appears_in)
    if path_err is not None or resolved is None:
        return path_err or "path_outside_workspace", f"appears_in path outside workspace: {appears_in}"
    if not resolved.exists() or not resolved.is_file():
        return "value_not_in_artifact", f"appears_in artifact missing: {appears_in}"
    if resolved.stat().st_size > APPEARS_IN_MAX_BYTES:
        return "value_not_in_artifact", f"appears_in artifact exceeds size limit: {appears_in}"
    if b"\x00" in (raw_bytes := resolved.read_bytes()):
        return "value_not_in_artifact", f"appears_in artifact is binary: {appears_in}"
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return "value_not_in_artifact", f"appears_in artifact is not UTF-8 text: {appears_in}"
    for expected, got in matched_pairs:
        exp_s, got_s = str(expected), str(got)
        if (not exp_s and not got_s) or (got_s not in text and exp_s not in text):
            return "value_not_in_artifact", f"value {got_s!r} not found in {appears_in}"
    return None, ""


def _stage_inputs(workspace: Path, out_dir: Path, input_paths: Sequence[Path]) -> None:
    ws_real = workspace.resolve()
    for src in input_paths:
        if is_within(ws_real, src) and (rel := src.relative_to(ws_real)).parts:
            dst = out_dir / rel
            if not dst.exists() and not dst.is_symlink():
                dst.parent.mkdir(parents=True, exist_ok=True)
                staging.symlink_input(src, dst)


def _collect_output_hashes(out_dir: Path) -> dict[str, str]:
    return {
        entry.relative_to(out_dir).as_posix(): sha256_file(entry)
        for entry in sorted(out_dir.rglob("*"))
        if not entry.is_symlink() and entry.is_file() and entry.stat().st_size <= HASH_MAX_BYTES
    }


def _open_started_pipe() -> tuple[int, int]:
    r_fd, w_fd = os.pipe()
    if w_fd <= 9:  # reserve fd 9 for seccomp.SECCOMP_FD in child /bin/sh exec wrapper
        dup_w = fd_helpers.dup_fd_above(w_fd, 10)
        os.close(w_fd)
        w_fd = dup_w
    return r_fd, w_fd


def _close_fd(fd: int) -> None:
    if fd >= 0:
        with contextlib.suppress(OSError):
            os.close(fd)


def _drain_started_pipe(r_fd: int) -> bool:
    try:
        os.set_blocking(r_fd, False)
        return b"1" in os.read(r_fd, 64)
    except (BlockingIOError, OSError):
        return False


def _validate_replay_inputs(
    workspace: Path, item: Mapping[str, Any], grounded_inputs: set[Path],
) -> tuple[Path, tuple[Path, ...], dict[str, Any]] | ReplayResult:
    def fail(code: str, detail: str) -> ReplayResult:
        return ReplayResult(ok=False, code=code, detail=detail)

    script_path, script_err = resolve_workspace_path(workspace, item.get("script"))
    if script_err is not None or script_path is None:
        return fail(script_err or "missing_path", "invalid replay script path")
    if not script_path.exists() or not script_path.is_file():
        return fail("missing_path", f"replay script missing: {item.get('script')}")
    raw_inputs = item.get("inputs")
    if not isinstance(raw_inputs, Sequence) or isinstance(raw_inputs, (str, bytes)) or not raw_inputs:
        return fail("replay_not_grounded", "replay inputs must be a non-empty list")
    grounded_resolved, input_paths = {p.resolve() for p in grounded_inputs}, []
    for raw_inp in raw_inputs:
        inp_path, inp_err = resolve_workspace_path(workspace, raw_inp)
        if inp_err is not None or inp_path is None:
            return fail(inp_err or "replay_not_grounded", f"invalid input: {raw_inp}")
        if not inp_path.exists() or not inp_path.is_file() or inp_path not in grounded_resolved:
            return fail("replay_not_grounded", f"ungrounded replay input: {raw_inp}")
        input_paths.append(inp_path)
    if not isinstance(expect := item.get("expect"), Mapping) or not expect:
        return fail("replay_mismatch", "replay expect must be a non-empty object")
    return script_path, tuple(input_paths), dict(expect)


def _run_sandboxed_process(
    workspace: Path, script_path: Path, input_paths: tuple[Path, ...], args: Sequence[str], timeout_s: float,
) -> tuple[int, str, str, bool, dict[str, str]]:
    with tempfile.TemporaryDirectory(prefix="goal_replay_") as tmp_dir:
        out_dir = Path(tmp_dir)
        _stage_inputs(workspace, out_dir, input_paths)
        r_fd, w_fd = _open_started_pipe()
        try:
            cmd = [sys.executable, "-B", "-c", _BOOTSTRAP, str(w_fd), str(script_path), *args]
            argv = toolsandbox.build_argv(
                cmd, output_root=out_dir, workspace_root=workspace, inputs=(script_path, *input_paths),
                binary=sys.executable, allow_network=False,
            )
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, check=False,
                                  encoding="utf-8", errors="replace", cwd=str(out_dir), pass_fds=(w_fd,))
            _close_fd(w_fd)
            w_fd = -1
            started = _drain_started_pipe(r_fd)
        finally:
            _close_fd(w_fd)
            _close_fd(r_fd)
        hashes = _collect_output_hashes(out_dir) if proc.returncode == 0 and started else {}
        return proc.returncode, proc.stdout, proc.stderr, started, hashes


def _unavailable_result(detail: str) -> ReplayResult:
    return ReplayResult(ok=False, code="replay_unavailable", degraded_code="replay_unavailable", detail=detail)


def _tail_detail(prefix: str, stderr: str, stdout: str) -> str:
    text, src = (stderr.strip(), "") if stderr.strip() or not stdout.strip() else (stdout.strip(), " (stdout)")
    return f"{prefix}{src}: {'…' + text[-200:] if len(text) > 200 else text}"


def _missing_key_detail(detail: str, kv: Mapping[str, str], stdout: str) -> str:
    if not detail.startswith("replay output missing key"):
        return detail
    m = f"{detail}; " + (f"parsed keys: {', '.join(k[:40] for k in [*kv][:10])}" if kv else "no KEY=VALUE lines parsed")
    return _tail_detail(m, "", stdout) if stdout.strip() else m


async def execute_replay(
    workspace: Path, item: Mapping[str, Any], grounded_inputs: set[Path],
    *, timeout_s: float = REPLAY_TIMEOUT_S, rel_tol: float = REPLAY_REL_TOL,
) -> ReplayResult:
    """Validate and run one ``replay`` item strictly inside toolsandbox isolation."""
    validated = _validate_replay_inputs(workspace, item, grounded_inputs)
    if isinstance(validated, ReplayResult):
        return validated
    script_path, input_paths, expect = validated
    raw_args = item.get("args")
    args = ([str(a) for a in raw_args]
            if isinstance(raw_args, Sequence) and not isinstance(raw_args, (str, bytes)) else [])
    if toolsandbox.disabled() or not toolsandbox.available():
        return _unavailable_result("replay sandbox is disabled or bwrap is missing")
    try:
        rc, stdout, stderr, started, out_hashes = await asyncio.to_thread(
            _run_sandboxed_process, workspace, script_path, input_paths, args, timeout_s)
    except subprocess.TimeoutExpired:
        return ReplayResult(ok=False, code="replay_timeout", detail=f"replay timed out after {timeout_s}s")
    except (toolsandbox.SandboxUnavailable, toolsandbox.ProgramLocationRefused, OSError) as exc:
        return _unavailable_result(f"replay sandbox unavailable: {exc}")
    if rc != 0:
        msg = _tail_detail("replay sandbox failed to start" if not started else f"replay exited {rc}", stderr, stdout)
        return _unavailable_result(msg) if not started else ReplayResult(ok=False, code="replay_failed", detail=msg)
    ok, mismatch_detail, pairs = compare_expect(expect, parsed := parse_kv_output(stdout), rel_tol=rel_tol)
    if not ok:
        err_msg = _missing_key_detail(mismatch_detail, parsed, stdout)
        return ReplayResult(ok=False, code="replay_mismatch", detail=err_msg)
    if appears_in := item.get("appears_in"):
        art_code, art_detail = check_appears_in(workspace, str(appears_in), pairs)
        if art_code is not None:
            return ReplayResult(ok=False, code=art_code, detail=art_detail)
    return ReplayResult(ok=True, output_hashes=out_hashes)


def check_file_schema(resolved: Path, structure: Any) -> str | None:
    """Validate ``structure`` (`tsv`, `csv`, or `json` format, `min_rows`, `columns`)."""
    if not isinstance(structure, Mapping):
        return "structure must be a mapping"
    fmt, min_rows = str(structure.get("format") or "").lower(), int(structure.get("min_rows") or 0)
    raw_cols = structure.get("columns") or []
    is_seq = isinstance(raw_cols, Sequence) and not isinstance(raw_cols, (str, bytes))
    req_cols = [str(c) for c in raw_cols] if is_seq else []
    try:
        text = resolved.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return f"cannot read UTF-8 text: {exc}"
    if fmt == "json":
        return _check_json_schema(text, min_rows, req_cols)
    if fmt in ("tsv", "csv"):
        return _check_delim_schema(text, "\t" if fmt == "tsv" else ",", min_rows, req_cols)
    return f"unsupported structure format: {fmt!r}"


def _check_json_schema(text: str, min_rows: int, req_cols: list[str]) -> str | None:
    try:
        data = json.loads(text)
    except ValueError as exc:
        return f"invalid json: {exc}"
    if not isinstance(data, (Mapping, list)):
        return "json root must be object or array"
    rows: list[Any] = [data] if isinstance(data, Mapping) else data
    if len(rows) < min_rows:
        return f"row count {len(rows)} < min_rows {min_rows}"
    if req_cols and any(not isinstance(r, Mapping) or not set(req_cols).issubset(r.keys()) for r in rows):
        return f"missing required columns {req_cols}"
    return None


def _check_delim_schema(text: str, delim: str, min_rows: int, req_cols: list[str]) -> str | None:
    rows = [r for r in csv.reader(io.StringIO(text), delimiter=delim) if any(cell.strip() for cell in r)]
    if not rows:
        return "table has no header row"
    header, data_count = [h.strip() for h in rows[0]], max(0, len(rows) - 1)
    if data_count < min_rows:
        return f"row count {data_count} < min_rows {min_rows}"
    if req_cols and not set(req_cols).issubset(header):
        return f"missing required columns {req_cols} in {header}"
    return None


def _match_replay_output(env: FileVerifyEnv, produced_by: str, resolved: Path, st_size: int) -> tuple[bool, str | None]:
    if produced_by:
        key = produced_by[7:] if produced_by.startswith("replay:") else produced_by
        rp = env.replay_by_ref.get(produced_by) or env.replay_by_ref.get(key)
        if rp is None and key.isdigit():
            rp = env.replay_by_global.get(int(key))
        if rp is None:
            return False, "not_from_run"
        if rp.degraded_code or not rp.ok or st_size > HASH_MAX_BYTES:
            return False, rp.degraded_code or "no_provenance"
        matched = sha256_file(resolved) in rp.output_hashes.values()
        return matched, (None if matched else "no_provenance")
    if st_size > HASH_MAX_BYTES:
        return False, None
    digest = sha256_file(resolved)
    return (any(rp.ok and digest in rp.output_hashes.values() for rp in env.replay_by_global.values()), None)


def _verify_file_provenance(
    env: FileVerifyEnv, item: Mapping[str, Any], resolved: Path, st: os.stat_result,
) -> tuple[bool, str | None, str]:
    produced_by, p = str(item.get("produced_by") or "").strip(), item.get("path")
    if produced_by.startswith("run:"):
        rid = produced_by[4:]
        ok = env.run_covers_file(rid, resolved, st.st_mtime)
        return (True, None, "") if ok else (False, "not_from_run", f"{p} was not produced by run {rid}")
    if produced_by.startswith("replay:"):
        ok, err_code = _match_replay_output(env, produced_by, resolved, st.st_size)
        return ok, err_code, f"{p} does not match {produced_by}"
    if (resolved in env.written_paths
            or any(env.run_covers_file(rid, resolved, st.st_mtime) for rid in env.all_run_ids)
            or _match_replay_output(env, "", resolved, st.st_size)[0]):
        return True, None, ""
    return False, "no_provenance", f"{p} has no traceable provenance"


def _verify_file_content(
    env: FileVerifyEnv, resolved: Path, raw: str, item: Mapping[str, Any], req_id: str, idx: int,
) -> ItemOutcome | None:
    def fail(code: str, msg: str) -> ItemOutcome:
        return ItemOutcome(False, (FailureRecord(req_id, code, msg, idx),))
    saved = env.signatures.get(f"{req_id}#{idx}")
    if not isinstance(saved, Mapping) or "kind" not in saved:
        return fail("changed_after_claim", f"{raw} lacks a frozen claim signature")
    saved_rel, expected_sig = saved.get("rel"), {k: v for k, v in saved.items() if k != "rel"}
    current = compute_file_signature(resolved, hash_max_bytes=env.hash_max_bytes)
    if (saved_rel is not None and saved_rel != sig_key(env.workspace, resolved)) or current != expected_sig:
        return fail("changed_after_claim", f"{raw} was modified after claim")
    struct = item.get("structure")
    if struct is not None and (schema_err := check_file_schema(resolved, struct)) is not None:
        return fail("schema_invalid", f"{raw} failed structure check: {schema_err}")
    return None


def verify_file_item(env: FileVerifyEnv, req_id: str, idx: int, item: Mapping[str, Any]) -> ItemOutcome:
    """Verify existence, workspace containment, recency, signature, schema, and provenance of one file."""
    def fail(code: str, msg: str, *, deg: tuple[str, ...] = ()) -> ItemOutcome:
        return ItemOutcome(False, (FailureRecord(req_id, code, msg, idx),), degraded_codes=deg)

    raw = str(item.get("path") or "")
    resolved, path_err = resolve_workspace_path(env.workspace, raw)
    if path_err is not None or resolved is None:
        return fail(path_err or "path_outside_workspace", f"{raw} is outside workspace")
    if not resolved.exists() or not resolved.is_file():
        return fail("missing_path", f"{raw} does not exist")
    st = resolved.stat()
    if st.st_size < 1:
        return fail("empty", f"{raw} is empty")
    if st.st_mtime < env.created_ts - MTIME_COARSE_SLACK_S:
        return fail("stale_goal", f"{raw} predates the current goal")
    if (content_fail := _verify_file_content(env, resolved, raw, item, req_id, idx)) is not None:
        return content_fail
    prov_ok, prov_code, prov_detail = _verify_file_provenance(env, item, resolved, st)
    if not prov_ok:
        code = prov_code or "no_provenance"
        return fail(code, prov_detail, deg=(code,) if code in DEGRADED_CODES else ())
    return ItemOutcome(ok=True)


_EVIDENCE_EXAMPLES = {
    "run": '{"kind": "run", "run_id": "..."}', "file": '{"kind": "file", "path": "results/out.tsv"}',
    "replay": '{"kind": "replay", "script": "scripts/check.py", "inputs": ["data/in.tsv"], "expect": {"MEAN": "42.5"}}',
    "judgment": '{"kind": "judgment", "text": "...", "refs": ["<req_id>#<idx>"]}',
    "gap": (
        '{"kind": "gap", "attempts": ["run:<run_id> (note)", '
        '{"run_id": "<run_id>", "note": "or 1 operator-cancelled run"}], "why": "..."}'
    ),
}


def make_precheck_error(
    code: str, message: str, *, field: str = "requirements", hint: str = "", req_id: str | None = None, ev: str = "run",
) -> dict[str, Any]:
    """Build a C1-shaped synchronous claim validation error dictionary."""
    outcome, item_ex = ("gap" if ev == "gap" else "met"), _EVIDENCE_EXAMPLES.get(ev, _EVIDENCE_EXAMPLES["run"])
    return {
        "code": code, "message": message, "field": field, "hint": hint or message, "req_id": req_id,
        "example": f'{{"id": "R1", "outcome": "{outcome}", "evidence": [{item_ex}]}}',
    }


def validate_kind_match(req_row: Mapping[str, Any], outcome: str, ev_list: Sequence[Any]) -> str | None:
    """Ensure claimed evidence kinds match the requirement check kind and declared outcome."""
    if not ev_list:
        return "requirement_uncovered"
    kinds = [str(ev.get("kind") or "") for ev in ev_list if isinstance(ev, Mapping)]
    if len(kinds) != len(ev_list):
        return "evidence_kind_mismatch"
    if outcome == "gap":
        return None if "gap" in kinds else "evidence_kind_mismatch"
    expected = CHECK_TO_EVIDENCE_KIND[str(req_row["check_kind"])]
    return "evidence_kind_mismatch" if ("gap" in kinds or expected not in kinds) else None


def validate_claim_entries(
    raw_reqs: Sequence[Any], req_by_id: Mapping[str, Mapping[str, Any]], errors: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], set[str], int]:
    """Normalize requirement claim entries and validate limits and kind matching."""
    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    total_ev, err = 0, make_precheck_error
    for entry in raw_reqs:
        if not isinstance(entry, Mapping):
            errors.append(err("evidence_kind_mismatch", "Requirement entry must be an object."))
            continue
        req_id = str(entry.get("id") or "").strip()
        if req_id not in req_by_id:
            errors.append(err("unknown_requirement", f"Unknown requirement id: {req_id!r}.", req_id=req_id or None))
            continue
        if req_id in seen_ids:
            errors.append(err("duplicate_requirement", f"Duplicate requirement id: {req_id}.", req_id=req_id))
            continue
        seen_ids.add(req_id)
        outcome = str(entry.get("outcome") or "")
        if outcome not in ("met", "gap"):
            errors.append(err("evidence_kind_mismatch", f"Invalid outcome {outcome!r}.", req_id=req_id))
            continue
        ev_raw = entry.get("evidence")
        ev_list = list(ev_raw) if isinstance(ev_raw, Sequence) and not isinstance(ev_raw, (str, bytes)) else []
        total_ev += len(ev_list)
        if len(ev_list) > MAX_EVIDENCE_PER_REQ:
            errors.append(err("evidence_limit_exceeded", f"{req_id} exceeds {MAX_EVIDENCE_PER_REQ} evidence items.",
                              req_id=req_id))
        kind_err = validate_kind_match(req_by_id[req_id], outcome, ev_list)
        if kind_err is not None:
            want = "gap" if outcome == "gap" else CHECK_TO_EVIDENCE_KIND[str(req_by_id[req_id]["check_kind"])]
            msg = f"{req_id} evidence incompatible with check_kind/outcome; need kind='{want}' (artifact -> file)."
            errors.append(err(kind_err, msg, req_id=req_id, ev=want))
        normalized.append({"id": req_id, "outcome": outcome, "evidence": ev_list})
    return normalized, seen_ids, total_ev


COMPUTE_RUN_KINDS = frozenset({"workflow", "conversion", "autosearch"})


async def precheck_single_item(env: PrecheckEnv, req_slot: str, item: Any) -> list[dict[str, Any]]:
    """Run synchronous precheck validation on one claimed evidence item."""
    req_id = req_slot.split("#", 1)[0]
    sig_slot = req_slot if "#" in req_slot else f"{req_slot}#0"
    if not isinstance(item, Mapping):
        return [make_precheck_error("evidence_kind_mismatch", "Evidence item must be an object.", req_id=req_id)]
    kind = str(item.get("kind") or "")
    if kind == "file":
        return _precheck_file_item(env.workspace, req_id, item, env.signatures, sig_slot=sig_slot)
    if kind == "run":
        return await _precheck_run_item(env.conn, env.thread_id, req_id, item)
    if kind == "replay":
        return _precheck_replay_item(env.workspace, req_id, item)
    if kind == "judgment":
        return _precheck_judgment_item(req_id, item, env.slot_kinds)
    if kind == "gap":
        return await _precheck_gap_item(env.conn, env.thread_id, req_id, item, goal_created_ts=env.goal_created_ts)
    use = " Use kind='file' with 'path'." if kind == "artifact" else ""
    msg, ev_k = f"Unsupported evidence kind: {kind!r}.{use}", ("file" if use else "run")
    return [make_precheck_error("evidence_kind_mismatch", msg, req_id=req_id, ev=ev_k)]


def _precheck_file_item(
    workspace: Path, req_id: str, item: Mapping[str, Any], signatures: dict[str, dict[str, Any]],
    *, sig_slot: str | None = None,
) -> list[dict[str, Any]]:
    raw, err = item.get("path"), partial(make_precheck_error, field="path", req_id=req_id)
    resolved, path_err = resolve_workspace_path(workspace, raw)
    if path_err is not None or resolved is None:
        return [err(path_err or "path_outside_workspace", f"File outside workspace: {raw}")]
    if not resolved.exists() or not resolved.is_file():
        return [err("missing_path", f"File does not exist: {raw}")]
    signatures[sig_slot or f"{req_id}#0"] = {**compute_file_signature(resolved), "rel": sig_key(workspace, resolved)}
    return []


async def _precheck_run_item(conn: Any, thread_id: str, req_id: str, item: Mapping[str, Any]) -> list[dict[str, Any]]:
    run_id, err = str(item.get("run_id") or ""), partial(make_precheck_error, field="run_id", req_id=req_id)
    if (row := await run_table.get_run(conn, run_id=run_id)) is None:
        return [err("run_unknown", f"Unknown run: {run_id}")]
    if str(row["thread_id"]) != thread_id:
        return [err("run_foreign", f"Run {run_id} belongs to another thread.")]
    if str(row["kind"] or "") not in COMPUTE_RUN_KINDS:
        return [err("not_compute_run", f"Run {run_id} is {row['kind']!r}, not a compute run.")]
    if str(row["state"]) not in run_table.FINAL_STATES:
        return [err("run_not_terminal", f"Run {run_id} is still {row['state']}.")]
    return []


def _precheck_replay_item(workspace: Path, req_id: str, item: Mapping[str, Any]) -> list[dict[str, Any]]:
    err, errs = partial(make_precheck_error, req_id=req_id, ev="replay"), []
    script, script_err = resolve_workspace_path(workspace, item.get("script"))
    if script_err is not None or script is None or not script.is_file():
        errs.append(err(script_err or "missing_path", field="script",
                        message="Replay evidence needs 'script' (not 'path'): an existing workspace-relative file."))
    inputs = item.get("inputs")
    if not isinstance(inputs, Sequence) or isinstance(inputs, (str, bytes)) or not inputs:
        errs.append(err("replay_not_grounded", "Replay 'inputs' must be a non-empty list of files.", field="inputs"))
    else:
        for raw_in in inputs:
            p, ec = resolve_workspace_path(workspace, raw_in)
            if ec is not None or p is None or not p.is_file():
                errs.append(err(ec or "missing_path", f"Replay input missing: {raw_in}", field="inputs"))
    if not isinstance(item.get("expect"), Mapping) or not item["expect"]:
        errs.append(err("replay_mismatch", "Replay 'expect' must be a non-empty mapping.", field="expect"))
    if item.get("appears_in"):
        art, art_err = resolve_workspace_path(workspace, item.get("appears_in"))
        if art_err is not None or art is None or not art.is_file():
            errs.append(err(art_err or "missing_path", "Replay appears_in artifact missing.", field="appears_in"))
    return errs


def _judgment_ref_error(req_id: str, reason: str, avail: str, *, code: str = "judgment_ref_failed") -> dict[str, Any]:
    hint = f"Cite non-judgment slot keys '<req_id>#<idx>' (0-based) from this claim. Available slots: {avail}."
    msg = f"{reason} Format: '<req_id>#<idx>' (0-based). Available non-judgment slots: {avail}."
    return {**make_precheck_error(code, msg, field="refs", hint=hint, req_id=req_id), "example": _JUDGMENT_REF_EXAMPLE}


def _precheck_judgment_item(
    req_id: str, item: Mapping[str, Any], slot_kinds: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    if not str(item.get("text") or "").strip():
        return [make_precheck_error("judgment_unreferenced", "Judgment text must be non-empty.",
                                    field="text", req_id=req_id)]
    slots = slot_kinds or {}
    avail = ", ".join(s for s, k in slots.items() if k in _NON_JUDGMENT_EVIDENCE_KINDS) or "(none in this claim)"
    refs = item.get("refs")
    if not isinstance(refs, Sequence) or isinstance(refs, (str, bytes)) or not refs:
        return [_judgment_ref_error(
            req_id, "Judgment must cite a non-empty list of evidence refs.", avail, code="judgment_unreferenced")]
    errs: list[dict[str, Any]] = []
    for ref in refs:
        if not isinstance(ref, str) or not _SLOT_REF_RE.fullmatch(ref):
            errs.append(_judgment_ref_error(req_id, f"Invalid judgment ref {ref!r}.", avail))
        elif ref not in slots:
            errs.append(_judgment_ref_error(req_id, f"Judgment ref {ref!r} does not exist in this claim.", avail))
        elif slots[ref] not in _NON_JUDGMENT_EVIDENCE_KINDS:
            errs.append(_judgment_ref_error(req_id, f"Judgment ref {ref!r} points to {slots[ref]!r}.", avail))
    return errs


def parse_ts(value: Any) -> float | None:
    """Parse an ISO-8601 timestamp or finite epoch number into UTC epoch seconds."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value) if math.isfinite(float(value)) else None
    text = str(value or "").strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(f"{text[:-1]}+00:00" if text.endswith("Z") else text)
    except ValueError:
        return None
    return (dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)).timestamp()


def parse_gap_attempt(raw: Any) -> ParsedGapAttempt:
    """Parse one ``gap.attempts`` entry (annotated ``run:...``, object, or plain note)."""
    if isinstance(raw, Mapping):
        snippet = json.dumps(dict(raw), ensure_ascii=False, default=str)[:160]
        raw_id = raw.get("run_id")
        if not isinstance(raw_id, str):
            return ParsedGapAttempt(True, "", snippet)
        rid_s = raw_id.strip()
        m = _GAP_RUN_ID_RE.match(rid_s[4:] if rid_s.startswith("run:") else rid_s)
        return ParsedGapAttempt(True, m.group(1) if m else "", snippet)
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped.startswith("run:"):
            return ParsedGapAttempt(False, "", stripped[:160])
        m = _GAP_RUN_ID_RE.match(stripped[4:])
        return ParsedGapAttempt(True, m.group(1) if m else "", stripped[:160])
    return ParsedGapAttempt(True, "", repr(raw)[:160])


def is_operator_cancelled_run(
    row: Mapping[str, Any], *, thread_id: str, submitted_after_ts: float | None = None,
) -> bool:
    """Return True for a thread compute run ended via user/operator cancel API after goal creation."""
    if str(row["thread_id"]) != thread_id or str(row["kind"] or "") not in COMPUTE_RUN_KINDS:
        return False
    if str(row["state"]) != run_table.CANCELLED or str(row["end_reason"] or "") != run_table.USER_CANCELLED:
        return False
    if submitted_after_ts is None:
        return True
    return (parse_ts(row["submitted_at"]) or 0.0) >= submitted_after_ts - MTIME_COARSE_SLACK_S


async def resolve_gap_attempt_row(
    conn: Any, thread_id: str, parsed: ParsedGapAttempt, *, cached_row: Mapping[str, Any] | None = None,
) -> tuple[Mapping[str, Any] | None, tuple[str, str] | None]:
    """Validate and fetch the ``runs`` row for a parsed gap attempt reference."""
    if parsed.run_id and (row := cached_row or await run_table.get_run(conn, run_id=parsed.run_id)) is not None:
        if str(row["thread_id"]) != thread_id:
            return None, ("run_foreign", f"Gap attempt {parsed.run_id} belongs to another thread.")
        if str(row["kind"] or "") not in COMPUTE_RUN_KINDS:
            return None, ("not_compute_run", f"Gap attempt {parsed.run_id} is {row['kind']!r}, not a compute run.")
        return row, None
    target = f"run {parsed.run_id!r} in " if parsed.run_id else ""
    msg = (f"Unknown gap attempt ({target}raw: {parsed.raw_snippet!r}). Use 'run:<run_id>' "
           "(or {'run_id': '<run_id>', 'note': '...'}) with run_id from job_ref.id or runs list.")
    return None, ("run_unknown", msg)


async def _precheck_gap_item(
    conn: Any, thread_id: str, req_id: str, item: Mapping[str, Any], *, goal_created_ts: float | None = None,
) -> list[dict[str, Any]]:
    err = partial(make_precheck_error, req_id=req_id, ev="gap")
    if not str(item.get("why") or "").strip():
        return [err("gap_attempts_insufficient", "Gap evidence requires non-empty 'why'.", field="why")]
    attempts = item.get("attempts")
    if not isinstance(attempts, Sequence) or isinstance(attempts, (str, bytes)) or not attempts:
        return [err("gap_attempts_insufficient", "Gap evidence requires >=1 operator-cancelled or >=2 compute runs.",
                    field="attempts")]
    errs, valid_rows = [], []
    for raw_att in attempts:
        if not (parsed := parse_gap_attempt(raw_att)).is_run_ref:
            continue
        row, att_err = await resolve_gap_attempt_row(conn, thread_id, parsed)
        if att_err is not None:
            errs.append(err(att_err[0], att_err[1], field="attempts"))
        elif row is not None:
            valid_rows.append(row)
    has_uc = any(
        is_operator_cancelled_run(r, thread_id=thread_id, submitted_after_ts=goal_created_ts) for r in valid_rows
    )
    if not errs and not has_uc and len(valid_rows) < MIN_GAP_ATTEMPTS:
        errs.append(err("gap_attempts_insufficient", "Gap evidence requires at least 2 compute run attempts "
                        "(or 1 cancelled by user/operator).", field="attempts"))
    return errs


def parse_json(raw: Any, fallback: Any) -> Any:
    """Safely parse JSON matching ``type(fallback)``; return ``fallback`` on failure."""
    if raw is None or raw == "" or isinstance(raw, type(fallback)):
        return fallback if raw is None or raw == "" else raw
    try:
        parsed = json.loads(str(raw))
    except ValueError:
        return fallback
    return parsed if isinstance(parsed, type(fallback)) else fallback


def _has_input_modified_mark(error_code: Any, metadata_json: Any) -> bool:
    if str(error_code or "").startswith("INPUT_MODIFIED"):
        return True
    meta = parse_json(metadata_json, {})
    inv, stale, integrity = meta.get("invalidated"), meta.get("stale_reasons"), meta.get("input_integrity")
    if isinstance(inv, Mapping) and str(inv.get("reason") or "").startswith("INPUT_MODIFIED"):
        return True
    if isinstance(stale, list) and any(
        isinstance(e, Mapping) and str(e.get("code") or "").startswith("INPUT_MODIFIED") for e in stale
    ):
        return True
    return isinstance(integrity, Mapping) and bool(integrity.get("changed"))


async def collect_run_facts(conn: Any, run_row: Mapping[str, Any]) -> tuple[bool, set[Path], set[Path]]:
    """Collect input-modification flag, output dirs, and declared output files for a run."""
    run_id, jg = str(run_row["run_id"]), run_row["job_group_id"]
    changed = _has_input_modified_mark(run_row["error_code"], run_row["metadata_json"])
    sql_nodes = ("SELECT n.node_id, n.error_code, n.metadata_json, n.output_rel, r.abs_path AS out_root "
                 "FROM nodes n LEFT JOIN roots r ON r.root_id = n.output_root_id "
                 "WHERE (n.run_id = ? OR (? IS NOT NULL AND n.job_group_id = ?)) AND n.status != 'DATASET'")
    async with conn.execute(sql_nodes, (run_id, jg, jg)) as cur:
        node_rows = await cur.fetchall()
    node_ids = [str(n["node_id"]) for n in node_rows]
    changed = changed or any(_has_input_modified_mark(n["error_code"], n["metadata_json"]) for n in node_rows)
    out_dirs = {(Path(str(n["out_root"])) / str(n["output_rel"])).resolve()
                for n in node_rows if n["out_root"] and n["output_rel"] is not None}
    out_files: set[Path] = set()
    if node_ids:
        ph = ", ".join("?" for _ in node_ids)
        sql_out = (f"SELECT r.abs_path, o.output_rel FROM node_outputs o "
                   f"JOIN roots r ON r.root_id = o.output_root_id WHERE o.node_id IN ({ph})")
        async with conn.execute(sql_out, tuple(node_ids)) as cur:
            out_files.update((Path(str(r["abs_path"])) / str(r["output_rel"])).resolve() for r in await cur.fetchall())
    return changed, out_dirs, out_files
