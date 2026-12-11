"""Whole-machine resource sampler for the Pipeline Observatory header panel.

A singleton background asyncio task samples CPU / memory / disk / swap once
per second and pushes snapshots into a ring buffer. The /system/resources
endpoint reads from this buffer.

Levels (green / yellow / red) are computed at response time, not stored, so
threshold tweaks via config reload take effect immediately.
"""
from __future__ import annotations

import asyncio
import logging
import os
import shutil
from collections import deque
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Literal, Optional

import psutil

logger = logging.getLogger(__name__)

Level = Literal["green", "yellow", "red"]

# Color thresholds — see spec.
_CPU_YELLOW, _CPU_RED = 70.0, 90.0
_MEM_YELLOW, _MEM_RED = 70.0, 90.0
_DISK_YELLOW, _DISK_RED = 80.0, 95.0

# Generic runtimes/launchers and non-executable payloads are never matched as tool processes.
_GENERIC_LAUNCHERS = frozenset({
    "java", "python", "python3", "dotnet", "mono", "wine", "wine64", "bash", "sh", "cmd",
})
_NON_PROCESS_SUFFIXES = (".jar", ".dll", ".py", ".sh", ".bat", ".cmd", ".ps1")


def _spec_process_stems(spec: Any) -> Iterator[str]:
    """Yield lowercased, `.exe`-stripped executable basenames declared by a tool spec."""
    candidates: list[str] = []
    prog = getattr(spec, "binary_program", None)
    if isinstance(prog, str) and prog:
        candidates.append(prog)
    under = getattr(spec, "binary_under", None)
    if isinstance(under, (tuple, list)) and len(under) >= 2 and isinstance(under[1], str):
        candidates.append(under[1])
    default_bin = getattr(spec, "default_binary", None)
    if isinstance(default_bin, str) and default_bin:
        candidates.append(default_bin)
    for raw in candidates:
        leaf = raw.replace("\\", "/").rsplit("/", 1)[-1].lower()
        if not leaf or leaf.endswith(_NON_PROCESS_SUFFIXES):
            continue
        stem = _normalize_tool_name(leaf)
        if stem and stem not in _GENERIC_LAUNCHERS:
            yield stem


def _agent_tool_process_names(specs: Mapping[str, Any] | None = None) -> frozenset[str]:
    """Lowercased executable stems of registered tools for OS process matching."""
    if specs is None:
        from topdown_agent.service.specs import TOOL_SPECS

        specs = TOOL_SPECS
    return frozenset(stem for spec in specs.values() for stem in _spec_process_stems(spec))


@dataclass(frozen=True, slots=True)
class Snapshot:
    sampled_at: datetime
    cpu_percent: float
    mem_percent: float
    mem_used_gb: float
    mem_total_gb: float
    disk_used_percent: Optional[float]
    disk_free_gb: Optional[float]
    disk_total_gb: Optional[float]
    swap_used_bytes: int


def _level(value: float, yellow: float, red: float) -> Level:
    if value >= red:
        return "red"
    if value >= yellow:
        return "yellow"
    return "green"


class ResourceMonitor:
    def __init__(
        self,
        *,
        output_dir: str | os.PathLike[str],
        sample_interval_seconds: float = 1.0,
        history_length: int = 60,
    ) -> None:
        self._output_dir = Path(output_dir)
        self._interval = float(sample_interval_seconds)
        self._buffer: deque[Snapshot] = deque(maxlen=history_length)
        self._task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()
        # Prime psutil's CPU sampler so the first sample is non-zero.
        psutil.cpu_percent(interval=None)

    @property
    def output_dir(self) -> Path:
        return self._output_dir

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop = asyncio.Event()
        self._task = asyncio.create_task(self._run(), name="resource-monitor")

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=2.0)
            except asyncio.TimeoutError:
                self._task.cancel()
            self._task = None

    async def _run(self) -> None:
        try:
            while not self._stop.is_set():
                try:
                    snap = await asyncio.to_thread(self._sample)
                    self._buffer.append(snap)
                except Exception:
                    logger.exception("resource_monitor: sample failed; skipping tick")
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=self._interval)
                except asyncio.TimeoutError:
                    continue
        except asyncio.CancelledError:
            pass

    def _sample(self) -> Snapshot:
        cpu = psutil.cpu_percent(interval=None)
        vmem = psutil.virtual_memory()
        try:
            swap_used = int(psutil.swap_memory().used)
        except RuntimeError:
            # Windows under a normal user's token (winpc, desk-WLINK): psutil reads
            # the swap percent from a performance counter that token cannot open
            # ("PdhAddEnglishCounterW failed"), and every tick used to fail on it.
            swap_used = 0

        disk_used_pct: Optional[float] = None
        disk_free_gb: Optional[float] = None
        disk_total_gb: Optional[float] = None
        try:
            usage = shutil.disk_usage(self._output_dir)
            disk_total_gb = usage.total / 1024**3
            disk_free_gb = usage.free / 1024**3
            disk_used_pct = 0.0 if usage.total == 0 else (usage.used / usage.total) * 100.0
        except (FileNotFoundError, PermissionError, OSError):
            # Path missing — leave disk fields None; endpoint surfaces as null.
            pass

        return Snapshot(
            sampled_at=datetime.now(timezone.utc),
            cpu_percent=float(cpu),
            mem_percent=float(vmem.percent),
            mem_used_gb=vmem.used / 1024**3,
            mem_total_gb=vmem.total / 1024**3,
            disk_used_percent=disk_used_pct,
            disk_free_gb=disk_free_gb,
            disk_total_gb=disk_total_gb,
            swap_used_bytes=swap_used,
        )

    # ── Read API ──────────────────────────────────────────────────────────

    def history(self) -> list[Snapshot]:
        return list(self._buffer)

    def latest(self) -> Snapshot | None:
        return self._buffer[-1] if self._buffer else None


# ── Module-level singleton ────────────────────────────────────────────────

_monitor: ResourceMonitor | None = None


def configure(
    *,
    output_dir: str | os.PathLike[str],
    sample_interval_seconds: float = 1.0,
    history_length: int = 60,
) -> ResourceMonitor:
    """Create the process-wide monitor. Call once during app startup."""
    global _monitor
    if _monitor is not None:
        return _monitor
    _monitor = ResourceMonitor(
        output_dir=output_dir,
        sample_interval_seconds=sample_interval_seconds,
        history_length=history_length,
    )
    return _monitor


def get_monitor() -> ResourceMonitor | None:
    return _monitor


async def shutdown() -> None:
    global _monitor
    if _monitor is not None:
        await _monitor.stop()
        _monitor = None


# ── Process enumeration (used by API layer) ───────────────────────────────


def list_agent_processes(*, specs: Mapping[str, Any] | None = None) -> list[dict]:
    """Whole-machine scan for processes matching registered tool binary names.

    v1 doesn't plumb node_id through; the field is included for forward
    compatibility but always null. tool name comes from the matched binary.
    """
    tool_names = _agent_tool_process_names(specs)
    found: list[dict] = []
    for proc in psutil.process_iter(attrs=["pid", "name", "cpu_percent", "memory_info"]):
        try:
            name = proc.info.get("name") or ""
            normalized = _normalize_tool_name(name)
            if normalized not in tool_names:
                continue
            mi = proc.info.get("memory_info")
            mem_mb = (mi.rss / 1024**2) if mi else 0.0
            found.append({
                "tool": normalized,
                "node_id": None,
                "pid": int(proc.info["pid"]),
                "cpu_percent": float(proc.info.get("cpu_percent") or 0.0),
                "mem_mb": float(mem_mb),
            })
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return found


def list_top_processes(limit: int = 5) -> list[dict]:
    """Top N system processes ranked by cpu% + (mem% scaled)."""
    rows: list[tuple[float, dict]] = []
    total_mem = psutil.virtual_memory().total or 1
    for proc in psutil.process_iter(attrs=["pid", "name", "cpu_percent", "memory_info"]):
        try:
            mi = proc.info.get("memory_info")
            rss = mi.rss if mi else 0
            cpu = float(proc.info.get("cpu_percent") or 0.0)
            mem_pct = (rss / total_mem) * 100.0
            score = cpu + mem_pct * 2.0  # weight mem a bit more, OOM is fatal
            rows.append((score, {
                "pid": int(proc.info["pid"]),
                "name": proc.info.get("name") or "",
                "cpu_percent": cpu,
                "mem_mb": rss / 1024**2,
            }))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    rows.sort(key=lambda r: r[0], reverse=True)
    return [r[1] for r in rows[:limit]]


def _normalize_tool_name(raw: str) -> str:
    base = raw.lower()
    if base.endswith(".exe"):
        base = base[:-4]
    return base


# ── Level helpers (re-exported for endpoint) ──────────────────────────────


def cpu_level(percent: float) -> Level:
    return _level(percent, _CPU_YELLOW, _CPU_RED)


def mem_level(percent: float) -> Level:
    return _level(percent, _MEM_YELLOW, _MEM_RED)


def disk_level(used_percent: float) -> Level:
    return _level(used_percent, _DISK_YELLOW, _DISK_RED)


def history_field(snapshots: Iterable[Snapshot], attr: str) -> list[float | None]:
    return [getattr(s, attr) for s in snapshots]
