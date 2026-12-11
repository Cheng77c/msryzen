"""Shared execution configuration, mutable run state, and small runtime helpers."""
from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from topdown_agent.platform_layer import proc
from topdown_agent.runtime.models import InputSpec

from .. import bounded_walk, claiming
from ..models import ToolProgress, ToolServiceConfig
from ..specs import ToolSpec

_RUN_STEP_KW = frozenset({
    "cancel_requested",
    "on_progress",
    "extra_ro",
    "on_identity",
    "receipt_gate",
    "src_before",
})


def _noop_cleanup() -> None:
    return None


async def _inventory_thread(function, /, *args, **kwargs):
    return await bounded_walk.to_thread(function, *args, inventory_isolation=True, **kwargs)


def _utcnow() -> str:
    return datetime.now(UTC).isoformat()


async def _emit_progress(
    callback: Callable[[ToolProgress], Awaitable[None]] | None,
    progress: ToolProgress,
) -> None:
    if callback is not None:
        await callback(progress)


def _publish_identity(on_identity: Callable[[dict[str, Any]], None] | None, handle: Any) -> None:
    """Hand the started process's identity (``handle.identity``) to the
    job manager, which records it so a restart can tell whose process is whose.
    A handle without one (no supervisor yet) publishes nothing."""
    identity = getattr(handle, "identity", None)
    if on_identity is not None and identity:
        with suppress(Exception):
            on_identity(dict(identity))


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Immutable inputs and callbacks for one ``engine.run_step`` invocation."""

    spec: ToolSpec
    input_specs: tuple[InputSpec, ...]
    output_root: Path
    config: ToolServiceConfig
    cancel_requested: asyncio.Event | None = None
    on_progress: Callable[[ToolProgress], Awaitable[None]] | None = None
    extra_ro: tuple[str, ...] = ()
    on_identity: Callable[[dict[str, Any]], None] | None = None
    receipt_gate: asyncio.Event | None = None
    src_before: dict[str, Any] | None = None

    @classmethod
    def from_kwargs(
        cls,
        spec: ToolSpec,
        input_specs: tuple[InputSpec, ...],
        output_root: Path,
        config: ToolServiceConfig,
        kw: dict[str, Any],
    ) -> RunConfig:
        """Validate and unpack optional ``run_step`` keyword arguments."""
        unexpected = set(kw) - _RUN_STEP_KW
        if unexpected:
            bad = ", ".join(sorted(unexpected))
            raise TypeError(f"run_step() got unexpected keyword argument(s): {bad}")
        return cls(
            spec=spec,
            input_specs=input_specs,
            output_root=output_root,
            config=config,
            cancel_requested=kw.get("cancel_requested"),
            on_progress=kw.get("on_progress"),
            extra_ro=kw.get("extra_ro", ()),
            on_identity=kw.get("on_identity"),
            receipt_gate=kw.get("receipt_gate"),
            src_before=kw.get("src_before"),
        )


@dataclass(slots=True)
class RunContext:
    """Mutable per-run state threaded across the execution stage modules."""

    cfg: RunConfig
    runtime_params: dict[str, Any]
    execution: dict[str, Any]
    started_at: str
    started_monotonic: float
    started_wall: float
    log_file: Path
    prepared_inputs: tuple[Path, ...] = ()
    staged_inputs: Any = None
    staged_param_overrides: dict[str, Any] = field(default_factory=dict)
    claimed_outputs: set[Path] = field(default_factory=set)
    before: claiming.Snapshot = field(default_factory=dict)
    snapped: bool = False
    alt: tuple[str, ...] = ()
    alt_before: dict[str, str] = field(default_factory=dict)
    plan: Any = None
    shown_steps: list[Any] = field(default_factory=list)
    main_steps: list[int] = field(default_factory=list)
    jvm_decision: Any = None
    jvm_steps: set[int] = field(default_factory=set)
    jvm_leases: list[Any] = field(default_factory=list)
    deferred_heap_configs: tuple[tuple[str, str], ...] = ()
    limits: Any = None
    want_sandbox: bool = False
    bridged: bool = False
    declared_wine: bool = False
    env: dict[str, str] = field(default_factory=dict)
    display_warnings: list[str] = field(default_factory=list)
    log_fh: Any = None
    log_tail: deque[str] = field(default_factory=lambda: deque(maxlen=200))
    last_progress: ToolProgress | None = None
    last_emit: float = 0.0
    last_flush: float = 0.0
    output_cut: bool = False
    handle: proc.ProcessHandle | None = None
    reader: Any = None
    stderr_tail: bytes = b""
    stream_tasks: tuple[asyncio.Task[Any], ...] = ()
    pty_cleanup: Callable[[], None] = _noop_cleanup
    last_program: str | None = None
    return_code: int | None = 0
    interrupted: tuple[int, int] | None = None

    def fresh_file(self, path: str) -> bool:
        """Whether ``path`` was freshly written or modified since the pre-run snapshot."""
        return self.snapped and claiming.is_fresh(self.before, self.cfg.output_root, path)

    def close_step(self) -> None:
        """Close the active step transport and clear the handle."""
        self.pty_cleanup()
        self.pty_cleanup = _noop_cleanup
        self.handle = None

    @classmethod
    def open_run(cls, cfg: RunConfig, params: dict[str, Any], execution: dict[str, Any]) -> RunContext:
        """Create the initial ``RunContext`` for a validated ``RunConfig``."""
        import time

        runtime_params = dict(params)
        runtime_params["binary_path"] = params["binary_path"]
        started_at = _utcnow()
        return cls(
            cfg=cfg,
            runtime_params=runtime_params,
            execution=execution,
            started_at=started_at,
            started_monotonic=time.monotonic(),
            started_wall=time.time(),
            log_file=cfg.output_root / f"{cfg.spec.name}_stdout.log",
        )

    def mark_started(self, initial_env: dict[str, str], log_fh: Any) -> ToolProgress:
        """Initialize live progress timers, tool environment, and open log handle."""
        import time

        self.last_progress = ToolProgress(
            tool=self.cfg.spec.name,
            status="running",
            message=f"{self.cfg.spec.name} started",
            timestamp=self.started_at,
            elapsed_seconds=0.0,
            last_log_line=None,
        )
        self.last_emit = self.last_flush = time.monotonic()
        self.env = initial_env
        self.log_fh = log_fh
        return self.last_progress
