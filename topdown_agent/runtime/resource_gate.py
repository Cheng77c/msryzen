"""Admission of tool runs, shared by every workflow of this process.

Each run holds CPU shares for as long as it runs — the threads it was told to
use — and the shares held never exceed the host's cores. A new run also waits
while memory is short. Without it every submission started at once: on a
32-core host one case ran 8 heavy tools of 32 threads each (4x oversubscribed)
and deconvolution runs, at 70–97 GB apiece, were killed by the kernel for memory.
With it, a step's runs go side by side as far as the host allows
instead of one after another.
"""
from __future__ import annotations

import asyncio
import collections
import logging
import math
import os
import pathlib
import time
from collections.abc import AsyncIterator, Iterable, Mapping
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import psutil

from topdown_agent.service import limits as _limits
from topdown_agent.service.limits import _usable_mem_bytes

if TYPE_CHECKING:
    from topdown_agent.service.jvm_heap import JvmHeapPlan

logger = logging.getLogger(__name__)

#: Parameter names tools use for their thread count (e.g. threads, maxthreads).
from topdown_agent.runtime.identity import THREAD_PARAMS as _THREAD_PARAMS


def _available_mem_bytes() -> int:
    """Memory still free to this process: the host's available memory, or, in
    a capped container, its cap minus what it uses — whichever is smaller.
    /proc/meminfo reports the host's figure inside a container without lxcfs."""
    available = psutil.virtual_memory().available
    for limit_file, usage_file in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        ("/sys/fs/cgroup/memory/memory.limit_in_bytes",
         "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ):
        with suppress(OSError, ValueError):
            raw = pathlib.Path(limit_file).read_text(encoding="utf-8").strip()
            if raw == "max":
                continue
            limit = int(raw)
            if 0 < limit < psutil.virtual_memory().total:
                used = int(pathlib.Path(usage_file).read_text(encoding="utf-8").strip())
                available = min(available, max(0, limit - used))
    return available


def cpu_shares(spec: Any, params: Mapping[str, Any], total: int,
               default_threads: int | None = None) -> int:
    """The threads a run of ``spec`` with ``params`` will use: its thread
    parameter (0 or less meaning "all cores"), else that parameter's default,
    else ``default_threads`` (or 1) — clamped to [1, total]."""
    defs = getattr(spec, "param_defs", None) or {}
    for name in _THREAD_PARAMS:
        value = params.get(name)
        if value is None and name in defs:
            value = getattr(defs[name], "default", None)
            if value is None and name == "threads":
                value = default_threads
        if value is None or isinstance(value, bool):
            continue
        try:
            n = int(value)
        except (TypeError, ValueError):
            continue
        return total if n <= 0 else max(1, min(n, total))
    return 1


class _Ticket:
    """One request in the queue."""
    __slots__ = ("label", "session", "need", "queued_at", "head_since", "last_logged")

    def __init__(self, label: str, need: int, now: float, session: str = "") -> None:
        self.label = label
        self.session = session
        self.need = need
        self.queued_at = now
        self.head_since: float | None = None
        self.last_logged: float | None = None


@dataclass(frozen=True, slots=True)
class JvmHeapLease:
    """Host pre-lease for a declarative JVM heap (in MiB), backed by ``service.limits.HeapLease``."""

    tool: str
    wanted_mb: int
    planned_mb: int
    granted_mb: int
    min_mb: int
    env_var: str
    clamped_to_host: bool
    clamped_to_available: bool
    _inner: Any
    max_planned_mb: int | None = None
    granted_max_mb: int | None = None

    def release(self) -> None:
        """Release the underlying host JVM heap lease."""
        self._inner.release()


def _jvm_decision_from_plan(plan: JvmHeapPlan) -> tuple[int, _limits.HeapDecision]:
    reserve_mb = max(plan.planned_mb, plan.max_planned_mb) if plan.max_planned_mb is not None else plan.planned_mb
    planned_gb = max(1, math.ceil(reserve_mb / 1024.0))
    min_gb = max(1, math.ceil(plan.min_mb / 1024.0))
    if plan.min_mb > plan.ceiling_mb:
        raise _limits._refusal(plan.tool, min_gb, plan.ceiling_mb * 1024**2, 0)
    requested_gb = math.ceil(plan.requested_mb / 1024.0) if plan.requested_mb is not None else None
    wanted_gb = math.ceil(plan.wanted_mb / 1024.0) if plan.wanted_mb != plan.planned_mb else None
    return planned_gb, _limits.HeapDecision(plan.tool, planned_gb, min_gb, requested_gb, wanted_gb)


def _wrap_jvm_lease(plan: JvmHeapPlan, planned_gb: int, granted_gb: int, inner: Any) -> JvmHeapLease:
    clamped_avail = granted_gb < planned_gb
    if plan.max_planned_mb is not None:
        granted_max_mb: int | None = granted_gb * 1024 if clamped_avail else plan.max_planned_mb
        granted_mb = min(plan.planned_mb, granted_max_mb)
    else:
        granted_max_mb = None
        granted_mb = granted_gb * 1024 if clamped_avail else plan.planned_mb
    if plan.clamped_to_host or clamped_avail:
        logger.info(
            "JVM heap pre-lease for %s: wanted=%d MiB planned=%d MiB granted=%d MiB "
            "(host_clamped=%s avail_clamped=%s env=%s)",
            plan.tool, plan.wanted_mb, plan.planned_mb, granted_mb,
            plan.clamped_to_host, clamped_avail, plan.env_var,
        )
    return JvmHeapLease(
        tool=plan.tool,
        wanted_mb=plan.wanted_mb,
        planned_mb=plan.planned_mb,
        granted_mb=granted_mb,
        min_mb=plan.min_mb,
        env_var=plan.env_var,
        clamped_to_host=plan.clamped_to_host,
        clamped_to_available=clamped_avail,
        _inner=inner,
        max_planned_mb=plan.max_planned_mb,
        granted_max_mb=granted_max_mb,
    )


class ResourceGate:
    #: A request at the head of the queue this long (seconds) is logged, then
    #: again once per interval.
    wait_log_after = 60.0

    def __init__(self, cpus: int | None = None, *, min_free_fraction: float = 0.2,
                 poll_seconds: float = 2.0) -> None:
        self.total = int(cpus or os.environ.get("STUDIO_CPU_SHARES") or os.cpu_count() or 1)
        self.min_free_fraction = min_free_fraction
        self.poll_seconds = poll_seconds
        self.used = 0
        self._clock = time.monotonic
        # Waiting runs, one first-come-first-served queue per session, and the
        # rotation: the sessions that have waiters, the next to be served first.
        # A session's batch of runs must not keep the others waiting behind it
        # (DEC-377), so after a run of one session goes, the next goes to the
        # next session in the rotation. Runs of no session share one queue ("").
        self._sessions: dict[str, collections.deque[_Ticket]] = {}
        self._rotation: collections.deque[str] = collections.deque()
        self._last_session: str | None = None
        self._holders: list[dict[str, Any]] = []

    def _memory_ok(self) -> bool:
        return _available_mem_bytes() >= _usable_mem_bytes() * self.min_free_fraction

    def _admit(self, need: int) -> int:
        """Shares to take for the request at the head of the queue, or 0 if it
        must wait. Decides and counts nothing else, and has no await: what is
        taken is worked out in the same stretch as the check.

        One run always goes: a host short of memory for other reasons must not
        stall every workflow forever. A request for every core (``need`` ==
        total) cannot wait for the gate to empty — a few small runs would hold
        it back, and everything queued behind it, for hours — so it goes once
        half the cores are free and takes whatever is free then. It never takes
        the last share: a request for every core that found the gate empty took
        all of it, and a one-thread run submitted after it waited for hours
        although the machine had a spare core to give. The last share stays
        free for the smallest runs, at most one thread over the cores in all."""
        if self.used == 0:
            return max(1, self.total - 1) if need >= self.total else need
        free = self.total - self.used
        if need >= self.total:
            # Not while another all-cores run is in: two of them would start
            # twice the cores' worth of threads.
            if any(h["all_cores"] for h in self._holders):
                return 0
            return free if free >= -(-self.total // 2) and self._memory_ok() else 0
        return need if need <= free and self._memory_ok() else 0

    @property
    def _queue(self) -> list[_Ticket]:
        """Waiting runs in the order sessions are served, each session's in
        submission order."""
        return [t for key in self._rotation for t in self._sessions[key]]

    def _enqueue(self, ticket: _Ticket) -> None:
        key = ticket.session
        if key not in self._sessions:
            self._sessions[key] = collections.deque()
            # A new session joins at the end of the round: behind the sessions
            # already waiting, but ahead of the one served last.
            if self._rotation and self._rotation[-1] == self._last_session:
                self._rotation.insert(len(self._rotation) - 1, key)
            else:
                self._rotation.append(key)
        self._sessions[key].append(ticket)

    def _dequeue(self, ticket: _Ticket, *, admitted: bool = False) -> None:
        queue = self._sessions.get(ticket.session)
        if queue is None or ticket not in queue:
            return
        queue.remove(ticket)
        if not queue:
            del self._sessions[ticket.session]
            self._rotation.remove(ticket.session)
        if admitted:
            self._last_session = ticket.session
            if ticket.session in self._sessions:   # more of its runs wait: to the end of the round
                self._rotation.remove(ticket.session)
                self._rotation.append(ticket.session)

    def _next_ticket(self) -> _Ticket | None:
        """The run whose turn it is: the first waiting run of the session at the
        front of the rotation. It stays the one until it goes or leaves, so a
        large request is not passed over by whatever is submitted after it."""
        return self._sessions[self._rotation[0]][0] if self._rotation else None

    def queue_note(self, group_ids: Iterable[str]) -> str:
        """One sentence saying why runs of these job groups wait for CPU and who holds
        it (job groups and their steps, no thread ids); empty when none of them waits."""
        groups = set(group_ids)
        now = self._clock()
        mine = [t for t in self._queue if t.label.split("/", 1)[0] in groups]
        if not mine:
            return ""
        waited = max(now - t.queued_at for t in mine)
        held = [h["label"] for h in self._holders if h["label"]]
        ahead = min(self._rotation.index(t.session) for t in mine)
        who = ", ".join(
            "job group " + lab.split("/", 1)[0] + (f" (step {lab.split('/', 1)[1]})" if "/" in lab else "")
            for lab in held[:3])
        if len(held) > 3:
            who += f" and {len(held) - 3} more"
        turn = f" {ahead} other session(s) queued ahead of it." if ahead else ""
        return (f"Queued for CPU: {len(mine)} step(s) of this run wait for CPU held by "
                f"{who or 'other runs'}; waited {waited:.0f} s so far.{turn} This is not a failure: "
                f"it starts by itself when room frees, so do not submit it again.")

    def admits_now(self, shares: int) -> bool:
        """Whether ``acquire(shares)`` would go through without waiting."""
        return not self._rotation and self._admit(max(1, min(int(shares), self.total))) > 0

    def _log_head_wait(self, ticket: _Ticket) -> None:
        now = self._clock()
        if ticket.head_since is None:
            ticket.head_since = now
        if now - ticket.head_since < self.wait_log_after:
            return
        if ticket.last_logged is not None and now - ticket.last_logged < 60.0:
            return
        ticket.last_logged = now
        logger.warning(
            "resource gate: %s has waited %.0fs at the head of the queue: need=%d used=%d "
            "total=%d memory_ok=%s sessions_waiting=%d holders=%s", ticket.label,
            now - ticket.head_since, ticket.need, self.used, self.total, self._memory_ok(),
            len(self._rotation),
            [(h["label"], h["taken"]) for h in self._holders])

    async def acquire(self, shares: int, label: str = "", session: str = "") -> int:
        """Wait for this run's turn and room for ``shares``, then take them;
        returns what was taken (an all-cores request may get fewer), for
        ``release``. Polls rather than waits on a condition, so one gate serves
        any event loop."""
        need = max(1, min(int(shares), self.total))
        ticket = _Ticket(label, need, self._clock(), session or "")
        self._enqueue(ticket)
        try:
            while True:
                if self._next_ticket() is ticket:
                    taken = self._admit(need)
                    if taken:
                        self._dequeue(ticket, admitted=True)
                        self.used += taken
                        self._holders.append({"label": label, "taken": taken,
                                              "all_cores": need >= self.total,
                                              "since": datetime.now(timezone.utc).isoformat()})
                        return taken
                    self._log_head_wait(ticket)
                await asyncio.sleep(self.poll_seconds)
        finally:
            self._dequeue(ticket)

    def release(self, taken: int, label: str = "") -> None:
        for i, h in enumerate(self._holders):
            if h["taken"] == taken and h["label"] == label:
                del self._holders[i]
                break
        if self.used - taken < 0:
            logger.error("resource gate: release of %d (%s) with only %d held: "
                         "released twice or never taken; count kept at 0",
                         taken, label or "-", self.used)
            self.used = 0
        else:
            self.used -= taken

    def snapshot(self) -> dict[str, Any]:
        now = self._clock()
        return {
            "total": self.total,
            "used": self.used,
            "queue": [{"label": t.label, "need": t.need,
                       "waited_s": round(now - t.queued_at, 1)} for t in self._queue],
            "holders": [{k: v for k, v in h.items() if k != "all_cores"}
                        for h in self._holders],
        }

    @asynccontextmanager
    async def hold(self, shares: int, label: str = "", session: str = "") -> AsyncIterator[None]:
        taken = await self.acquire(shares, label, session)
        try:
            yield
        finally:
            self.release(taken, label)

    async def lease_jvm_heap(
        self,
        plan: JvmHeapPlan,
        *,
        cancel_requested: asyncio.Event | None = None,
    ) -> JvmHeapLease | None:
        """Acquire a host JVM heap pre-lease, waiting when active JVM jobs hold memory.

        Returns ``None`` if cancelled while waiting; raises ``InsufficientMemoryError``
        when memory is insufficient even after active leases release.
        """
        planned_gb, decision = _jvm_decision_from_plan(plan)
        while True:
            try:
                granted_gb, inner = await _limits.lease_heap_async(decision)
                return _wrap_jvm_lease(plan, planned_gb, granted_gb, inner)
            except _limits.HeapsHeld as exc:
                logger.info(
                    "%s waits for a running JVM job to release its heap lease: %s",
                    plan.tool, exc,
                )
                if not await _limits.wait_for_heap_release(exc.releases, cancel_requested):
                    return None


GATE = ResourceGate()
