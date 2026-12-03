"""Assemble the values written once for each completed agent segment."""

import re
import subprocess
from collections import Counter, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from threading import Lock
from typing import Protocol, TypedDict

from topdown_agent.common.jsonio import dumps
from topdown_agent.common.timeutil import isoformat_z
from topdown_agent.obs.usage import Usage

_REPO = Path(__file__).resolve().parents[2]
_APP_VERSIONS: dict[Path, str | None] = {}
_APP_VERSION_LOCK = Lock()
_MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@-]*(?:/[A-Za-z0-9][A-Za-z0-9_.:@-]*)*")
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@-]*")
_TOOL_NAME = re.compile(r"[A-Za-z0-9_-]+")
_ERROR_CODE = re.compile(r"[A-Z][A-Z0-9_]*")

SegmentRow = Mapping[str, str | int | None]


def _normalized_tool_name(tool: str) -> str:
    return tool if _TOOL_NAME.fullmatch(tool) else "invalid_tool_name"


def _normalized_error_code(error_code: object) -> str | None:
    return error_code if isinstance(error_code, str) and _ERROR_CODE.fullmatch(error_code) else None


def call_fingerprint(tool: str, args: Mapping[str, object], *, ok: bool, error_code: object = None) -> str:
    """Compute a stable SHA-256 fingerprint of a normalized tool invocation and outcome."""
    name = _normalized_tool_name(tool)
    code = _normalized_error_code(error_code)
    return sha256(dumps((name, args, ok, code), sort_keys=True, default=str).encode()).hexdigest()


@dataclass(slots=True)
class SegmentCounters:
    """Mutable per-segment metrics. Input tokens include reads and writes from the prompt cache."""

    request_model: str | None = None
    response_models: list[str] = field(default_factory=list)
    provider: str | None = None
    llm_calls: int = 0
    first_event_s: float | None = None
    max_gap_s: float | None = None
    tool_calls: int = 0
    tool_calls_by_name: dict[str, int] = field(default_factory=dict)
    tool_errors: int = 0
    error_kinds: dict[str, int] = field(default_factory=dict)
    max_repeat_call: int = 0
    repeat_fingerprint: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cache_supported: int | None = None
    approvals_requested: int = 0
    anomaly_flags: list[str] = field(default_factory=list)
    _repeats: Counter[str] = field(default_factory=Counter, repr=False)
    recent_fingerprints: deque[str] = field(default_factory=lambda: deque(maxlen=12), repr=False)
    last_progress_at: datetime | None = field(default=None, repr=False)
    stage3_compactions: int = field(default=0, repr=False)

    def repeat_counts(self) -> Mapping[str, int]:
        """Return per-fingerprint invocation counts observed in this segment."""
        return self._repeats

    def add_model_response(self, request: object, response: object, provider: object, usage: Usage) -> None:
        """Accumulate one result's model identifiers and cache-inclusive usage."""
        if self.request_model is None and isinstance(request, str) and _MODEL_NAME.fullmatch(request):
            self.request_model = request
        if self.provider is None and isinstance(provider, str) and _IDENTIFIER.fullmatch(provider):
            self.provider = provider
        if isinstance(response, str) and _MODEL_NAME.fullmatch(response):
            self.response_models.append(response)
        tokens = max(0, int(usage.input_tokens))
        reads = max(0, int(usage.cache_read_tokens))
        writes = max(0, int(usage.cache_write_tokens))
        cache = reads + writes
        self.input_tokens += tokens if tokens >= cache else tokens + cache
        self.output_tokens += max(0, int(usage.output_tokens))
        self.cache_read_tokens += reads
        self.cache_write_tokens += writes
        supported = 1 if usage.cache_supported is True else 0
        self.cache_supported = (
            supported if self.cache_supported is None else (int(bool(self.cache_supported)) & supported)
        )

    def add_tool_receipt(
        self, tool: str, args: Mapping[str, object], *, ok: bool, error_code: object, failed: bool,
    ) -> None:
        """Count a receipt and retain only a digest of the normalized invocation."""
        name = _normalized_tool_name(tool)
        code = _normalized_error_code(error_code)
        self.tool_calls += 1
        self.tool_calls_by_name[name] = self.tool_calls_by_name.get(name, 0) + 1
        if failed:
            self.tool_errors += 1
            if code:
                self.error_kinds[code] = self.error_kinds.get(code, 0) + 1
        fingerprint = call_fingerprint(tool, args, ok=ok, error_code=error_code)
        self._repeats[fingerprint] += 1
        self.recent_fingerprints.append(fingerprint)
        if self._repeats[fingerprint] > self.max_repeat_call:
            self.max_repeat_call = self._repeats[fingerprint]
            self.repeat_fingerprint = fingerprint


class SegmentLike(Protocol):
    """Read-only view of the segment registry entry needed for row assembly."""

    @property
    def run_id(self) -> str: ...
    @property
    def request_id(self) -> str: ...
    @property
    def thread_id(self) -> str: ...
    @property
    def kind(self) -> str: ...
    @property
    def mode(self) -> str: ...
    @property
    def started_at(self) -> datetime: ...
    @property
    def counters(self) -> SegmentCounters: ...


class MemoryOperation(TypedDict):
    """The identifiers of a memory write recorded with the segment."""

    op: str
    scope: str
    name: str


@dataclass(frozen=True, slots=True)
class SegmentOutcome:
    """Exit and segment facts resolved by the request scope before closing."""

    exit: str
    exit_code: str | None = None
    checks_fired: Sequence[str] = ()
    waiting_run_ids: Sequence[str] = ()
    submitted_run_ids: Sequence[str] = ()
    subagent_task_ids: Sequence[str] = ()
    memory_ops: Sequence[MemoryOperation] = ()


def _checkout_version(repo: Path) -> str | None:
    try:
        done = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() or None


def app_version(repo: Path | None = None) -> str | None:
    """Return the checkout's Git commit, or None when Git cannot identify it.

    The implicit checkout is pinned for the process so segment writers share
    one lookup. An explicit path queries that checkout's current HEAD.
    """
    if repo is not None:
        return _checkout_version(repo)
    with _APP_VERSION_LOCK:
        if _REPO not in _APP_VERSIONS:
            _APP_VERSIONS[_REPO] = _checkout_version(_REPO)
        return _APP_VERSIONS[_REPO]


def build_row(seg: SegmentLike, outcome: SegmentOutcome, *, ended_at: datetime | None = None) -> SegmentRow:
    """Build the column mapping accepted by the segment repository.

    Supply a segment with an aware start time and outcome identifiers from the
    schema. The end time defaults to now. The repository assigns the sequence.
    The first version lookup can block on Git. Async callers should run this
    function in a worker thread. Naive start or end times raise ValueError.
    """
    end = datetime.now(UTC) if ended_at is None else ended_at
    start = seg.started_at
    started_at, ended_at_text = isoformat_z(start), isoformat_z(end)
    elapsed = end.astimezone(UTC) - start.astimezone(UTC)
    counters = seg.counters
    return {
        "run_id": seg.run_id,
        "request_id": seg.request_id,
        "thread_id": seg.thread_id,
        "segment_kind": seg.kind,
        "segment_mode": seg.mode,
        "started_at": started_at,
        "ended_at": ended_at_text,
        "duration_ms": max(0, elapsed // timedelta(milliseconds=1)),
        "exit": outcome.exit,
        "exit_code": outcome.exit_code,
        "checks_fired_json": dumps(list(outcome.checks_fired)),
        "memory_ops_json": dumps([
            {"op": op["op"], "scope": op["scope"], "name": op["name"]} for op in outcome.memory_ops
        ]),
        "waiting_run_ids_json": dumps(list(outcome.waiting_run_ids)),
        "submitted_run_ids_json": dumps(list(outcome.submitted_run_ids)),
        "subagent_task_ids_json": dumps(list(outcome.subagent_task_ids)),
        "request_model": counters.request_model,
        "response_models_json": dumps(list(dict.fromkeys(counters.response_models))),
        "provider": counters.provider,
        "llm_calls": counters.llm_calls,
        "tool_calls": counters.tool_calls,
        "tool_calls_by_name_json": dumps(counters.tool_calls_by_name),
        "tool_errors": counters.tool_errors,
        "error_kinds_json": dumps(counters.error_kinds),
        "max_repeat_call": counters.max_repeat_call,
        "repeat_fingerprint": counters.repeat_fingerprint,
        "input_tokens": counters.input_tokens,
        "output_tokens": counters.output_tokens,
        "cache_read_tokens": counters.cache_read_tokens,
        "cache_write_tokens": counters.cache_write_tokens,
        "cache_supported": None if counters.cache_supported is None else int(bool(counters.cache_supported)),
        "approvals_requested": counters.approvals_requested,
        "anomaly_flags_json": dumps(counters.anomaly_flags),
        "app_version": app_version() or "unknown",
    }
