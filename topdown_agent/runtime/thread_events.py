"""In-process monotonic event bus for thread activity notifications."""
from __future__ import annotations

import asyncio
import threading
import weakref
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, field, replace
from typing import Literal, get_args

Topic = Literal["request", "jobs", "wake", "goal"]

_VALID_TOPICS: frozenset[str] = frozenset(get_args(Topic))
_MAX_QUEUE_SIZE = 256
MAX_SUBSCRIBERS = 64


class SubscriberLimitError(RuntimeError):
    """Raised when concurrent thread_events subscribers reach MAX_SUBSCRIBERS."""


@dataclass(frozen=True)
class Event:
    """Versioned change notification emitted after a persistence transaction commits."""

    version: int
    thread_id: str
    topic: Topic
    gap: bool = False


@dataclass(eq=False)
class _SubscriberState:
    # Identity equality/hashing lets active subscriber states live in a set.
    queue: deque[Event] = field(default_factory=deque)
    gap_pending: bool = False
    closed: bool = False
    loop: asyncio.AbstractEventLoop | None = None
    wakeup: asyncio.Event | None = None


# RLock prevents self-deadlock if cyclic GC invokes a subscription finalizer
# on the same thread while publish() or __anext__() holds the lock.
_LOCK = threading.RLock()
_version = 0
_subscribers: set[_SubscriberState] = set()


def _close_state_locked(state: _SubscriberState) -> None:
    state.closed = True
    state.queue.clear()
    _subscribers.discard(state)


def _notify_subscriber_locked(state: _SubscriberState) -> None:
    loop = state.loop
    wakeup = state.wakeup
    if loop is None or wakeup is None:
        return
    if loop.is_closed():
        _close_state_locked(state)
        return
    try:
        loop.call_soon_threadsafe(wakeup.set)
    except RuntimeError:
        # Loop closed concurrently between is_closed() and call_soon_threadsafe().
        _close_state_locked(state)


def _close_state(state: _SubscriberState) -> None:
    with _LOCK:
        if state.closed:
            return
        _close_state_locked(state)
        _notify_subscriber_locked(state)


def _pop_event_locked(state: _SubscriberState) -> Event:
    event = state.queue.popleft()
    if not state.gap_pending:
        return event
    state.gap_pending = False
    return replace(event, gap=True)


def _ensure_waiter_locked(state: _SubscriberState) -> asyncio.Event:
    loop = asyncio.get_running_loop()
    if state.loop is not loop or state.wakeup is None:
        state.loop = loop
        state.wakeup = asyncio.Event()
    return state.wakeup


def _enqueue_locked(state: _SubscriberState, event: Event) -> None:
    if state.closed:
        return
    if len(state.queue) >= _MAX_QUEUE_SIZE:
        state.queue.popleft()
        state.gap_pending = True
    state.queue.append(event)
    _notify_subscriber_locked(state)


class _Subscription(AsyncIterator[Event]):
    def __init__(self, state: _SubscriberState) -> None:
        self._state = state
        # Do not bind self in finalizer args so abandoned iterators collect promptly.
        self._finalizer = weakref.finalize(self, _close_state, state)

    def __aiter__(self) -> AsyncIterator[Event]:
        return self

    async def __anext__(self) -> Event:
        while True:
            with _LOCK:
                if self._state.queue:
                    return _pop_event_locked(self._state)
                if self._state.closed:
                    raise StopAsyncIteration
                wakeup = _ensure_waiter_locked(self._state)
                wakeup.clear()
            await wakeup.wait()

    async def aclose(self) -> None:
        """Unsubscribe immediately and wake any task awaiting the next event."""
        _close_state(self._state)
        self._finalizer.detach()


def publish(thread_id: str, topic: Topic) -> int:
    """Publish a thread change event and return the new monotonic bus version.

    Args:
        thread_id: Identifier of the thread whose persisted state changed.
        topic: Registered event topic (``request``, ``jobs``, ``wake``, or ``goal``).

    Returns:
        The new strictly increasing bus version.

    Raises:
        ValueError: If ``topic`` is not one of the registered topic literals.
    """
    if not isinstance(topic, str) or topic not in _VALID_TOPICS:
        raise ValueError(f"Unknown event topic: {topic!r}")
    with _LOCK:
        global _version
        _version += 1
        event = Event(version=_version, thread_id=thread_id, topic=topic)
        for sub in list(_subscribers):
            _enqueue_locked(sub, event)
        return _version


def subscribe() -> AsyncIterator[Event]:
    """Register a new subscriber with a 256-event bounded queue and iterate events.

    Returns:
        An ``AsyncIterator[Event]`` yielding events published after subscription.
        If the subscriber falls behind by more than 256 events, the oldest buffered
        event is dropped and the next delivered event carries ``gap=True``.

    Raises:
        SubscriberLimitError: If active subscriber count already reached ``MAX_SUBSCRIBERS``.
    """
    with _LOCK:
        if len(_subscribers) >= MAX_SUBSCRIBERS:
            raise SubscriberLimitError(f"Maximum subscribers ({MAX_SUBSCRIBERS}) reached")
        state = _SubscriberState()
        _subscribers.add(state)
    return _Subscription(state)


def current_version() -> int:
    """Return the latest published event version (0 before any event is published)."""
    with _LOCK:
        return _version
