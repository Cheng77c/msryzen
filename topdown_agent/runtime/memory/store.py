"""Unified long-term memory storage for user and workspace scopes (L11)."""
from __future__ import annotations

import logging
import math
import os
import re
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml

from topdown_agent.common.atomic import write_text_atomic
from topdown_agent.common.timeutil import utcnow
from topdown_agent.path_bounds import PathBoundsError, check_ident, is_link_or_junction, is_within, is_within_nofollow
from topdown_agent.runtime import memory_paths, safety_scan, secret_scan
from topdown_agent.runtime.memory import boundary
from topdown_agent.runtime.memory.memory_lock import memory_lock
from topdown_agent.workspace import layout

_log = logging.getLogger(__name__)

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,47}\.md$")
VALID_SCOPES = frozenset({"user", "workspace"})
_VALID_AUTHORS = frozenset({"agent", "user"})

USER_TOTAL_MAX_CHARS = 2_000
ENTRY_BODY_MAX_CHARS = 4_000
DESCRIPTION_MAX_CHARS = 120
WORKSPACE_MAX_FILES = 100
WORKSPACE_INDEX_MAX_LINES = 30
WORKSPACE_INDEX_MAX_CHARS = 3_000
STALE_DAYS = 90
MAX_EVIDENCE_REFS = 5
EVIDENCE_MAX_CHARS = 2_000
VALID_EVIDENCE_KINDS = frozenset({"workflow_node", "autosearch"})
EVIDENCE_INVALID_TAG = "[证据失效]"

STALE_NOTICE = "以下为记忆，可能过时；与当前数据冲突时以当前数据为准。"

_FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|\Z)(.*)\Z", re.S)


class MemoryStoreError(Exception):
    """Structured error carrying an uppercase L11 error code and next step."""

    def __init__(self, code: str, message: str, next_step: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.next_step = next_step


@dataclass(frozen=True)
class EvidenceRef:
    """Verified run-backed provenance attached to a workspace memory entry."""

    kind: str
    run_id: str
    tool: str
    metric_id: str | None = None
    metric_value: int | float | None = None
    constraint: dict[str, Any] | None = None
    input_fingerprint: str | None = None
    captured_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe dictionary for tool receipts and HTTP responses."""
        con = dict(self.constraint) if isinstance(self.constraint, Mapping) else None
        return {
            "kind": self.kind, "run_id": self.run_id, "tool": self.tool,
            "metric_id": self.metric_id, "metric_value": self.metric_value,
            "constraint": con, "input_fingerprint": self.input_fingerprint, "captured_at": self.captured_at,
        }

    def to_yaml_dict(self) -> dict[str, Any]:
        """Serialize to a compact frontmatter mapping preserving explicit null constraints."""
        con = dict(self.constraint) if isinstance(self.constraint, Mapping) else None
        out: dict[str, Any] = {"kind": self.kind, "run_id": self.run_id, "tool": self.tool, "constraint": con}
        for key, val in (
            ("metric_id", self.metric_id), ("metric_value", self.metric_value),
            ("input_fingerprint", self.input_fingerprint), ("captured_at", self.captured_at),
        ):
            if val is not None:
                out[key] = val
        return out


@dataclass(frozen=True)
class WriteOrigin:
    """Server-stamped author, thread, and evidence provenance for a memory write."""

    written_by: str = "agent"
    source_thread: str | None = None
    evidence: tuple[EvidenceRef, ...] = ()


@dataclass(frozen=True)
class MemoryEntry:
    """Parsed memory file record shared by tool, injection, and settings API."""

    scope: str
    name: str
    description: str
    created_at: str
    updated_at: str
    updated_ts: float
    written_by: str
    source_thread: str | None
    body: str
    size_bytes: int
    stale: bool
    evidence: tuple[EvidenceRef, ...] = ()


def memory_dir(scope: str, workspace_root: str | Path | None = None) -> Path:
    """Return the root directory for ``scope`` without creating it."""
    if scope not in VALID_SCOPES:
        raise MemoryStoreError(
            "MEMORY_BAD_SCOPE",
            f"Invalid memory scope {scope!r}.",
            "Use scope='user' or scope='workspace'.",
        )
    if scope == "user":
        return memory_paths.memory_root()
    if not workspace_root:
        raise MemoryStoreError(
            "NO_WORKSPACE",
            "No workspace is selected for workspace memory.",
            "Select a workspace or use scope='user' for cross-workspace preferences.",
        )
    return Path(workspace_root) / layout.MEMORY_DIR


def _root_segments(
    scope: str,
    workspace_root: str | Path | None,
) -> tuple[Path | None, tuple[str, ...]]:
    if scope == "workspace":
        return Path(str(workspace_root)), Path(layout.MEMORY_DIR).parts
    return memory_paths.user_memory_base()


def _checked_memory_root(scope: str, workspace_root: str | Path | None = None) -> Path:
    root = memory_dir(scope, workspace_root)
    base, parts = _root_segments(scope, workspace_root)
    escaped = base is not None and not is_within_nofollow(base, root)
    symlink_seg = is_link_or_junction(root)
    if base is not None and not symlink_seg:
        cur = base
        for part in parts:
            cur = cur / part
            if is_link_or_junction(cur):
                symlink_seg = True
                break
    if symlink_seg or escaped:
        raise MemoryStoreError(
            "MEMORY_BAD_NAME",
            f"{scope.capitalize()} memory path traverses a symlink or escapes its root.",
            "Remove symlinks along the memory directory path before accessing memory.",
        )
    return root


def resolve(
    scope: str,
    name: str,
    workspace_root: str | Path | None = None,
) -> Path:
    """Validate scope and filename and verify containment within the memory root."""
    root = _checked_memory_root(scope, workspace_root)
    if not isinstance(name, str) or not NAME_RE.fullmatch(name):
        raise MemoryStoreError(
            "MEMORY_BAD_NAME",
            f"Invalid memory filename {name!r}; expected lowercase slug matching {NAME_RE.pattern}.",
            "Choose a lowercase hyphenated filename ending in '.md' (e.g. 'fdr-preference.md').",
        )
    candidate = root / name
    if os.path.lexists(candidate) and candidate.is_symlink():
        raise MemoryStoreError(
            "MEMORY_BAD_NAME",
            f"Memory target '{name}' is a symlink, which is not allowed.",
            "Choose a regular non-symlink filename inside the memory directory.",
        )
    if not is_within(root, candidate) or (root.exists() and not is_within_nofollow(root, candidate)):
        raise MemoryStoreError(
            "MEMORY_BAD_NAME",
            f"Resolved path for '{name}' escapes the {scope} memory root.",
            "Use a simple filename without path separators or symlinks.",
        )
    return candidate


def _coerce_iso(raw: Any) -> str | None:
    if isinstance(raw, datetime):
        dt = raw if raw.tzinfo is not None else raw.replace(tzinfo=UTC)
        return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    if isinstance(raw, date):
        return datetime(raw.year, raw.month, raw.day, tzinfo=UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def _parse_utc(raw: str | None) -> datetime | None:
    if not raw:
        return None
    text = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def _split_frontmatter(raw_text: str) -> tuple[dict[str, Any], str] | None:
    match = _FRONTMATTER_RE.match(raw_text)
    if match is None:
        return None
    try:
        meta = yaml.safe_load(match.group(1))
    except yaml.YAMLError:
        return None
    if not isinstance(meta, dict):
        return None
    return meta, match.group(2)


def _validate_parsed_meta(meta: dict[str, Any], body: str, path_name: str) -> tuple[str, str, str, str] | None:
    desc = meta.get("description")
    bad_desc = not isinstance(desc, str) or not desc.strip() or "\n" in desc or "\r" in desc
    if bad_desc or len(desc) > DESCRIPTION_MAX_CHARS:
        _log.warning("Skipping memory file %s: invalid description", path_name)
        return None
    if len(body) > ENTRY_BODY_MAX_CHARS:
        _log.warning("Skipping oversized memory file %s (%d chars)", path_name, len(body))
        return None
    created_at = _coerce_iso(meta.get("created_at"))
    updated_at = _coerce_iso(meta.get("updated_at"))
    written_by = meta.get("written_by")
    if not created_at or not updated_at or written_by not in _VALID_AUTHORS:
        _log.warning("Skipping memory file %s: invalid metadata fields", path_name)
        return None
    return desc.strip(), created_at, updated_at, written_by


def _parse_one_evidence(raw: Any) -> EvidenceRef | None:
    if not isinstance(raw, Mapping):
        return None
    kind, tool = raw.get("kind"), raw.get("tool")
    if kind not in VALID_EVIDENCE_KINDS or not isinstance(tool, str) or not tool.strip():
        return None
    try:
        run_id = check_ident(raw.get("run_id"), "run_id")
    except PathBoundsError:
        return None
    mid, mval, con, fp, raw_cap = (
        raw.get("metric_id"), raw.get("metric_value"), raw.get("constraint"),
        raw.get("input_fingerprint"), raw.get("captured_at"),
    )
    cap = _coerce_iso(raw_cap) if raw_cap is not None else None
    bad = (
        (mid is not None and (not isinstance(mid, str) or not mid.strip()))
        or (
            mval is not None
            and (not isinstance(mval, (int, float)) or isinstance(mval, bool) or not math.isfinite(mval))
        )
        or (con is not None and not isinstance(con, Mapping))
        or (fp is not None and (not isinstance(fp, str) or not fp.strip()))
        or (raw_cap is not None and cap is None)
    )
    if bad:
        return None
    return EvidenceRef(
        kind=kind, run_id=run_id, tool=tool.strip(),
        metric_id=mid.strip() if isinstance(mid, str) else None, metric_value=mval,
        constraint=dict(con) if isinstance(con, Mapping) else None,
        input_fingerprint=fp.strip() if isinstance(fp, str) else None, captured_at=cap,
    )


def _parse_evidence(raw: Any, scope: str, path_name: str) -> tuple[EvidenceRef, ...] | None:
    if raw is None:
        return ()
    if scope == "user" or not isinstance(raw, list) or len(raw) > MAX_EVIDENCE_REFS:
        _log.warning("Skipping memory file %s: invalid evidence block", path_name)
        return None
    parsed = [_parse_one_evidence(item) for item in raw]
    if any(item is None for item in parsed):
        _log.warning("Skipping memory file %s: malformed evidence item", path_name)
        return None
    return tuple(item for item in parsed if item is not None)


def _scan_text_guards(text: str) -> None:
    if secret_scan.contains_secret(text) is not None:
        raise MemoryStoreError(
            "MEMORY_SENSITIVE", "Refused to store memory containing secret, key, token, or private-key content.",
            "Remove credentials, API keys, bearer tokens, or private keys and retry.",
        )
    if safety_scan.scan(text) is not None:
        raise MemoryStoreError(
            "MEMORY_UNSAFE", "Refused to store memory matching prompt-injection or instruction-override patterns.",
            "Rephrase as neutral factual preference or project note without override phrases.",
        )


def _validate_write_evidence(scope: str, refs: Sequence[EvidenceRef], now_iso: str) -> tuple[EvidenceRef, ...]:
    if not refs:
        return ()
    if scope == "user":
        raise MemoryStoreError(
            "MEMORY_BAD_EVIDENCE", "User-scope memory cannot carry run evidence.",
            "Store run-backed conclusions in scope='workspace' instead.",
        )
    if len(refs) > MAX_EVIDENCE_REFS:
        raise MemoryStoreError(
            "MEMORY_BAD_EVIDENCE", f"At most {MAX_EVIDENCE_REFS} evidence references are allowed.",
            f"Reduce evidence references to <= {MAX_EVIDENCE_REFS}.",
        )
    if any(not isinstance(r, EvidenceRef) or _parse_one_evidence(r.to_dict()) is None for r in refs):
        raise MemoryStoreError(
            "MEMORY_BAD_EVIDENCE", "Evidence reference failed structural validation.",
            "Provide valid workflow_node or autosearch references with safe run_id identifiers.",
        )
    stamped = tuple(replace(ref, captured_at=ref.captured_at or now_iso) for ref in refs)
    ev_yaml = yaml.safe_dump(
        [ref.to_yaml_dict() for ref in stamped],
        sort_keys=False, allow_unicode=True, default_flow_style=False, width=1000,
    )
    if len(ev_yaml) > EVIDENCE_MAX_CHARS:
        raise MemoryStoreError(
            "MEMORY_FULL", f"Serialized memory evidence ({len(ev_yaml)} chars) exceeds {EVIDENCE_MAX_CHARS} chars.",
            "Reduce evidence references or metadata size and retry.",
        )
    _scan_text_guards(ev_yaml)
    return stamped


def _parse_entry(
    path: Path,
    *,
    scope: str,
    now: datetime | None = None,
) -> MemoryEntry | None:
    """Parse and validate an on-disk memory file; log warning and return None if invalid."""
    if os.path.lexists(path) and path.is_symlink():
        _log.warning("Skipping symlink memory file %s", path.name)
        return None
    try:
        raw_bytes = path.read_bytes()
        raw_text = raw_bytes.decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        _log.warning("Skipping unreadable memory file %s: %s", path.name, exc)
        return None
    parsed = _split_frontmatter(raw_text)
    if parsed is None:
        _log.warning("Skipping memory file %s: missing or invalid YAML frontmatter", path.name)
        return None
    meta, body = parsed
    checked = _validate_parsed_meta(meta, body, path.name)
    if checked is None:
        return None
    evidence = _parse_evidence(meta.get("evidence"), scope, path.name)
    if evidence is None:
        return None
    desc, created_at, updated_at, written_by = checked
    ref_now = now or datetime.now(UTC)
    updated_dt = _parse_utc(updated_at)
    if updated_dt is None:
        _log.warning("Skipping memory file %s: unparseable updated_at", path.name)
        return None
    source_thread = meta.get("source_thread")
    if written_by != "agent" or not isinstance(source_thread, str) or not source_thread.strip():
        source_thread = None
    stale = (ref_now - updated_dt) > timedelta(days=STALE_DAYS)
    return MemoryEntry(
        scope=scope, name=path.name, description=desc.strip(),
        created_at=created_at, updated_at=updated_at, updated_ts=updated_dt.timestamp(),
        written_by=written_by, source_thread=source_thread, body=body,
        size_bytes=len(raw_bytes), stale=stale, evidence=evidence,
    )


def _validate_description(description: Any) -> str:
    if not isinstance(description, str) or not description.strip():
        raise MemoryStoreError(
            "MEMORY_BAD_DESCRIPTION",
            "Description must be a non-empty single-line string.",
            f"Provide a one-line description of at most {DESCRIPTION_MAX_CHARS} characters.",
        )
    cleaned = description.strip()
    if "\n" in cleaned or "\r" in cleaned or len(cleaned) > DESCRIPTION_MAX_CHARS:
        raise MemoryStoreError(
            "MEMORY_BAD_DESCRIPTION",
            f"Description must be one line and at most {DESCRIPTION_MAX_CHARS} characters.",
            f"Shorten description to <= {DESCRIPTION_MAX_CHARS} characters on one line.",
        )
    return cleaned


def _validate_body_and_guards(description: str, body: Any) -> str:
    if not isinstance(body, str) or not body.strip():
        raise MemoryStoreError(
            "MEMORY_EMPTY",
            "Memory body cannot be empty.",
            "Provide non-empty markdown content for the memory entry.",
        )
    if len(body) > ENTRY_BODY_MAX_CHARS:
        raise MemoryStoreError(
            "MEMORY_FULL",
            f"Memory body ({len(body)} chars) exceeds {ENTRY_BODY_MAX_CHARS} characters.",
            "Summarize or split the note so each entry stays under 4,000 characters.",
        )
    combined = f"{description}\n{body}"
    _scan_text_guards(combined)
    if boundary.is_dev_infra_content(combined):
        raise MemoryStoreError(
            "MEMORY_INFRA",
            "Refused to store dev/ops/build/infrastructure content in memory.",
            "Only store user/lab preferences (scope='user') or scientific project notes (scope='workspace').",
        )
    return body


def _format_user_entry(name: str, description: str, body: str) -> str:
    return f"### {name} — {description}\n{body.strip()}"


def _existing_user_blocks(root: Path, *, exclude_name: str | None = None) -> list[str]:
    if not root.exists():
        return []
    blocks: list[str] = []
    for child in root.iterdir():
        if not child.is_file() or child.name == exclude_name or not NAME_RE.fullmatch(child.name):
            continue
        entry = _parse_entry(child, scope="user")
        if entry is not None:
            blocks.append(_format_user_entry(entry.name, entry.description, entry.body))
    return blocks


def _check_quotas(
    root: Path,
    scope: str,
    name: str,
    description: str,
    body: str,
    *,
    creating: bool,
) -> None:
    if scope == "user":
        exclude_name = None if creating else name
        blocks = _existing_user_blocks(root, exclude_name=exclude_name)
        blocks.append(_format_user_entry(name, description, body))
        projected = sum(len(b) for b in blocks) + 2 * max(0, len(blocks) - 1)
        if projected > USER_TOTAL_MAX_CHARS:
            raise MemoryStoreError(
                "MEMORY_FULL",
                f"User memory total ({projected} chars) exceeds {USER_TOTAL_MAX_CHARS} characters.",
                "Consolidate or delete existing user memories before adding more.",
            )
    elif creating and root.exists():
        count = sum(1 for p in root.iterdir() if p.is_file() and p.suffix == ".md")
        if count >= WORKSPACE_MAX_FILES:
            raise MemoryStoreError(
                "MEMORY_FULL",
                f"Workspace memory limit ({WORKSPACE_MAX_FILES} files) reached.",
                "Update or delete an existing workspace memory entry before creating a new one.",
            )


def _serialize(
    description: str,
    body: str,
    *,
    created_at: str,
    updated_at: str,
    origin: WriteOrigin,
    evidence: tuple[EvidenceRef, ...] = (),
) -> str:
    author = origin.written_by if origin.written_by in _VALID_AUTHORS else "agent"
    meta: dict[str, Any] = {
        "description": description,
        "created_at": created_at,
        "updated_at": updated_at,
        "written_by": author,
    }
    if author == "agent" and origin.source_thread:
        meta["source_thread"] = origin.source_thread
    if evidence:
        meta["evidence"] = [ref.to_yaml_dict() for ref in evidence]
    header = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True, default_flow_style=False, width=1000).strip()
    return f"---\n{header}\n---\n{body}"


def list_memories(
    scope: str,
    workspace_root: str | Path | None = None,
    *,
    now: datetime | None = None,
) -> list[MemoryEntry]:
    """List valid memories in ``scope``, sorted newest ``updated_at`` first."""
    root = _checked_memory_root(scope, workspace_root)
    if not root.exists():
        return []
    entries: list[MemoryEntry] = []
    for child in sorted(root.iterdir()):
        if not child.is_file() or child.suffix != ".md":
            continue
        if not NAME_RE.fullmatch(child.name):
            _log.warning("Skipping memory file with invalid filename %s", child.name)
            continue
        if not is_within(root, child) or not is_within_nofollow(root, child):
            _log.warning("Skipping path-escaping memory file %s", child.name)
            continue
        entry = _parse_entry(child, scope=scope, now=now)
        if entry is not None:
            entries.append(entry)
    entries.sort(key=lambda e: (e.updated_at, e.name), reverse=True)
    return entries


def read(
    scope: str,
    name: str,
    workspace_root: str | Path | None = None,
    *,
    now: datetime | None = None,
) -> MemoryEntry:
    """Read one memory entry by scope and exact filename."""
    target = resolve(scope, name, workspace_root)
    if not target.exists():
        raise MemoryStoreError(
            "MEMORY_NOT_FOUND",
            f"Memory '{name}' does not exist in {scope} scope.",
            "Call memory(op='view', scope=...) without name to list available entries.",
        )
    entry = _parse_entry(target, scope=scope, now=now)
    if entry is None:
        raise MemoryStoreError(
            "MEMORY_INVALID",
            f"Memory '{name}' has invalid frontmatter or exceeds content limits.",
            "Inspect or remove the corrupted file from settings.",
        )
    return entry


def create(
    scope: str,
    name: str,
    description: str,
    body: str,
    *,
    workspace_root: str | Path | None = None,
    origin: WriteOrigin | None = None,
) -> MemoryEntry:
    """Create a new memory entry after running path, length, secret, safety, and evidence guards."""
    src = origin or WriteOrigin()
    clean_desc = _validate_description(description)
    clean_body = _validate_body_and_guards(clean_desc, body)
    pre_evidence = _validate_write_evidence(scope, src.evidence, utcnow())
    target = resolve(scope, name, workspace_root)
    target.parent.mkdir(parents=True, exist_ok=True)
    with memory_lock(target):
        if os.path.lexists(target):
            raise MemoryStoreError(
                "MEMORY_EXISTS",
                f"Memory '{name}' already exists in {scope} scope.",
                "Use memory(op='str_replace', ...) to update it or pick a new name.",
            )
        _check_quotas(target.parent, scope, name, clean_desc, clean_body, creating=True)
        now_iso = utcnow()
        stamped_evidence = tuple(replace(ref, captured_at=ref.captured_at or now_iso) for ref in pre_evidence)
        payload = _serialize(
            clean_desc, clean_body, created_at=now_iso, updated_at=now_iso,
            origin=src, evidence=stamped_evidence,
        )
        write_text_atomic(target, payload)
    return read(scope, name, workspace_root)


def str_replace(
    scope: str,
    name: str,
    old: str,
    new: str,
    *,
    workspace_root: str | Path | None = None,
    origin: WriteOrigin | None = None,
) -> MemoryEntry:
    """Replace an exact unique substring in an existing memory body."""
    if not isinstance(old, str) or not old or not isinstance(new, str):
        raise MemoryStoreError(
            "EDIT_NO_UNIQUE_MATCH",
            "'old' must be a non-empty string and 'new' must be a string.",
            "Call memory(op='view', ...) first to inspect the exact text.",
        )
    src = origin or WriteOrigin()
    target = resolve(scope, name, workspace_root)
    if not target.parent.exists():
        raise MemoryStoreError(
            "MEMORY_NOT_FOUND",
            f"Memory '{name}' does not exist in {scope} scope.",
            "Use memory(op='create', ...) to create it first.",
        )
    with memory_lock(target):
        if not target.exists():
            raise MemoryStoreError(
                "MEMORY_NOT_FOUND",
                f"Memory '{name}' does not exist in {scope} scope.",
                "Use memory(op='create', ...) to create it first.",
            )
        existing = read(scope, name, workspace_root)
        matches = existing.body.count(old)
        if matches != 1:
            raise MemoryStoreError(
                "EDIT_NO_UNIQUE_MATCH",
                f"Expected 1 match for 'old' in '{name}', found {matches}.",
                "Call memory(op='view', ...) and pass a uniquely matching snippet.",
            )
        updated_body = existing.body.replace(old, new, 1)
        _validate_body_and_guards(existing.description, updated_body)
        _check_quotas(target.parent, scope, name, existing.description, updated_body, creating=False)
        now_iso = utcnow()
        payload = _serialize(
            existing.description, updated_body, created_at=existing.created_at,
            updated_at=now_iso, origin=src, evidence=existing.evidence,
        )
        write_text_atomic(target, payload)
    return read(scope, name, workspace_root)


def update(
    scope: str,
    name: str,
    description: str,
    body: str,
    *,
    expected_updated_at: str,
    workspace_root: str | Path | None = None,
) -> MemoryEntry:
    """Replace an existing memory entry after verifying its optimistic-lock timestamp."""
    if not isinstance(expected_updated_at, str) or not expected_updated_at.strip():
        raise MemoryStoreError(
            "MEMORY_CONFLICT",
            "Missing expected updated_at timestamp for concurrent-edit check.",
            "Reload the memory entry and retry with its current updated_at.",
        )
    clean_desc = _validate_description(description)
    clean_body = _validate_body_and_guards(clean_desc, body)
    target = resolve(scope, name, workspace_root)
    if not target.parent.exists():
        raise MemoryStoreError(
            "MEMORY_NOT_FOUND",
            f"Memory '{name}' does not exist in {scope} scope.",
            "Refresh the memory list to confirm the entry still exists.",
        )
    with memory_lock(target):
        if not target.exists():
            raise MemoryStoreError(
                "MEMORY_NOT_FOUND",
                f"Memory '{name}' does not exist in {scope} scope.",
                "Refresh the memory list to confirm the entry still exists.",
            )
        existing = read(scope, name, workspace_root)
        if existing.updated_at != expected_updated_at:
            raise MemoryStoreError(
                "MEMORY_CONFLICT",
                f"Memory '{name}' was modified since {expected_updated_at}.",
                "Reload the latest version before applying your edit.",
            )
        _check_quotas(target.parent, scope, name, clean_desc, clean_body, creating=False)
        payload = _serialize(
            clean_desc, clean_body, created_at=existing.created_at, updated_at=utcnow(),
            origin=WriteOrigin(written_by="user", source_thread=None), evidence=existing.evidence,
        )
        write_text_atomic(target, payload)
    return read(scope, name, workspace_root)


def delete(
    scope: str,
    name: str,
    *,
    workspace_root: str | Path | None = None,
) -> None:
    """Permanently delete a memory file from ``scope``."""
    target = resolve(scope, name, workspace_root)
    if not target.parent.exists():
        raise MemoryStoreError(
            "MEMORY_NOT_FOUND",
            f"Memory '{name}' does not exist in {scope} scope.",
            "Nothing to delete; verify the scope and filename.",
        )
    with memory_lock(target):
        if not target.exists():
            raise MemoryStoreError(
                "MEMORY_NOT_FOUND",
                f"Memory '{name}' does not exist in {scope} scope.",
                "Nothing to delete; verify the scope and filename.",
            )
        target.unlink()


def render_preferences_block() -> str | None:
    """Render user-scope memories for prompt injection, respecting read-side caps."""
    try:
        entries = list_memories("user")
    except MemoryStoreError as exc:
        _log.warning("Skipping user memory injection: %s", exc.message)
        return None
    if not entries:
        return None
    parts: list[str] = []
    used_chars = 0
    for entry in entries:
        rendered = _format_user_entry(entry.name, entry.description, entry.body)
        added = len(rendered) + (2 if parts else 0)
        if used_chars + added > USER_TOTAL_MAX_CHARS:
            _log.warning("Truncating user memory injection at %s (2000-char limit exceeded)", entry.name)
            break
        parts.append(rendered)
        used_chars += added
    if not parts:
        return None
    return (
        f"## 用户偏好与长期记忆（{STALE_NOTICE}）\n\n"
        + "\n\n".join(parts)
    )


def read_index(
    workspace_root: str | Path | None,
    *,
    now: datetime | None = None,
    invalid_names: AbstractSet[str] = frozenset(),
) -> str | None:
    """Render bounded, non-stale workspace memory index sorted by updated_at."""
    if not workspace_root:
        return None
    try:
        entries = [e for e in list_memories("workspace", workspace_root, now=now) if not e.stale]
    except MemoryStoreError as exc:
        _log.warning("Skipping workspace memory index: %s", exc.message)
        return None
    if not entries:
        return None
    lines: list[str] = []
    used_chars = 0
    for entry in entries[:WORKSPACE_INDEX_MAX_LINES]:
        suffix = f" {EVIDENCE_INVALID_TAG}" if entry.name in invalid_names else ""
        line = f"- {entry.name}: {entry.description} ({entry.updated_at[:10]}){suffix}"
        added = len(line) + (1 if lines else 0)
        if used_chars + added > WORKSPACE_INDEX_MAX_CHARS:
            break
        lines.append(line)
        used_chars += added
    return "\n".join(lines) if lines else None


__all__ = [
    "DESCRIPTION_MAX_CHARS",
    "ENTRY_BODY_MAX_CHARS",
    "EVIDENCE_INVALID_TAG",
    "EvidenceRef",
    "MAX_EVIDENCE_REFS",
    "MemoryEntry",
    "MemoryStoreError",
    "NAME_RE",
    "STALE_DAYS",
    "STALE_NOTICE",
    "USER_TOTAL_MAX_CHARS",
    "VALID_EVIDENCE_KINDS",
    "VALID_SCOPES",
    "WORKSPACE_INDEX_MAX_CHARS",
    "WORKSPACE_INDEX_MAX_LINES",
    "WORKSPACE_MAX_FILES",
    "WriteOrigin",
    "create",
    "delete",
    "list_memories",
    "memory_dir",
    "read",
    "read_index",
    "render_preferences_block",
    "resolve",
    "str_replace",
    "update",
]
