"""Turn-level lifecycle hooks seam.

Three cross-cutting concern kinds. The first two match what the reason
node already does:

* **Injector** (``on_turn_start``): ``async (ctx) -> str | None``. Runs before
  prompt assembly; non-empty returns are appended to the prompt's volatile
  tail (prefix-cache friendly). Used for one-shot context injection.
* **Observer** (``on_turn_end``): ``async (ctx) -> None``. Fire-and-forget after
  the model responds. The contextvars trace-isolation + strong-ref retention +
  error guarding live HERE, once — not copy-pasted per side effect.
* **Gate** (``register_gate`` / ``dispatch_gate``): ``async (GateContext) ->
  GateOutcome``. The third kind, added for user hooks (M6 §4.4). Unlike the two
  above it is **awaited** and it may **block**, so it is the one kind whose
  failure modes can change what the agent does — see ``user_hooks`` for the
  rules that keep that from becoming a way to widen permissions.

Adding a new event later = add a register/dispatch pair; the loop only ever
passes a :class:`HookContext`, so its signature never changes.
"""
from __future__ import annotations

from topdown_agent.runtime.task_lifecycle import track

import asyncio
import contextvars
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig

_log = logging.getLogger(__name__)

# Event labels — used for documentation/logging. Adding an event means adding a
# new register_*/dispatch_* pair below, not threading a string through a bus.
ON_TURN_START = "on_turn_start"
ON_TURN_END = "on_turn_end"

# Directly constructed contexts keep using bg_model; the graph supplies the
# auxiliary title model explicitly, including None when it is unavailable.
_TITLE_MODEL_UNSET = object()


@dataclass(frozen=True)
class HookContext:
    """Everything a hook handler might need. The loop fills this and dispatches;
    it does not know what handlers do with it."""

    thread_id: str
    state: Any  # AgentState
    messages: list[BaseMessage]
    config: RunnableConfig
    adapter: Any  # AgentAdapter
    ai_response: AIMessage | None  # None during on_turn_start
    bg_model: BaseChatModel | None  # cheap model for side-channel LLM calls
    # True on the LAST reason iteration of a user turn (the AI replied without
    # tool calls, so the graph is about to END). Lets once-per-user-turn
    # observers (e.g. the memory-extraction counter) avoid being inflated by the
    # N reason↔tools iterations a multi-step task makes. Defaults True so a
    # directly-constructed context (tests, ad-hoc) still fires those observers.
    is_turn_final: bool = True
    title_model: Any = _TITLE_MODEL_UNSET


# ── Gate events (user hooks, M6 §4.1) ────────────────────────────────────────
# Five, and the list is closed on purpose: every name here has a real place in
# the graph to fire from. `SessionEnd` is absent because LangGraph has no
# session-end event to hang it on, and a fake one fires at the wrong moment.
SESSION_START = "SessionStart"
USER_PROMPT_SUBMIT = "UserPromptSubmit"
PRE_TOOL_USE = "PreToolUse"
POST_TOOL_USE = "PostToolUse"
STOP = "Stop"

#: In dispatch order within one turn.
GATE_EVENTS: tuple[str, ...] = (
    SESSION_START, USER_PROMPT_SUBMIT, PRE_TOOL_USE, POST_TOOL_USE, STOP,
)

#: The events a `matcher` means anything for — it is matched against tool_name.
TOOL_EVENTS: frozenset[str] = frozenset({PRE_TOOL_USE, POST_TOOL_USE})

#: Where a block actually stops something. `SessionStart` is not here: there is
#: nothing in flight yet to refuse, and Claude Code treats its exit code 2 the
#: same way (stderr shown, nothing blocked).
BLOCKING_EVENTS: frozenset[str] = frozenset(
    {USER_PROMPT_SUBMIT, PRE_TOOL_USE, POST_TOOL_USE, STOP}
)

#: The events whose `additionalContext` has somewhere to go — the volatile tail
#: of the *next* prompt. Anywhere else the field is dropped, loudly.
CONTEXT_EVENTS: frozenset[str] = frozenset({SESSION_START, USER_PROMPT_SUBMIT})


@dataclass(frozen=True)
class GateContext:
    """What a blocking hook is told about the thing it may refuse.

    Field names follow Codex's `PreToolUseCommandInput` so a hook script written
    for either of the two products needs no rewrite here.
    """

    event: str
    thread_id: str
    session_id: str = ""
    #: The thread's workspace — the hook's cwd, and the only directory it may
    #: write. Empty when the thread has no workspace yet; hooks do not run then.
    cwd: str = ""
    permission_mode: str = "auto"
    # PreToolUse / PostToolUse
    tool_name: str | None = None
    tool_input: dict[str, Any] | None = None
    tool_use_id: str | None = None
    #: PostToolUse only — what the tool actually returned.
    tool_response: str | None = None
    #: UserPromptSubmit only.
    prompt: str = ""
    #: Stop only. True when this turn is already running *because* a Stop hook
    #: blocked once. A hook that blocks unconditionally would otherwise loop for
    #: ever; both Codex and Claude Code hand the hook this same flag.
    stop_hook_active: bool = False


@dataclass(frozen=True)
class GateOutcome:
    """What the gate chain decided. The default is "nothing happened"."""

    block: bool = False
    reason: str = ""
    #: Merged into the next prompt's volatile tail (SessionStart / UserPromptSubmit).
    additional_context: str | None = None
    #: A line for the user, not for the model.
    system_message: str | None = None


Injector = Callable[[HookContext], Awaitable[str | None]]
Observer = Callable[[HookContext], Awaitable[None]]
Gate = Callable[[GateContext], Awaitable[GateOutcome]]

_injectors: list[Injector] = []
_observers: list[Observer] = []
_gates: dict[str, list[Gate]] = {}

# Strong refs so fire-and-forget tasks are not GC'd mid-flight.
_bg_tasks: set[asyncio.Task[None]] = set()

_builtin_registered = False
_user_registered = False


def register_injector(fn: Injector) -> Injector:
    _injectors.append(fn)
    return fn


def register_observer(fn: Observer) -> Observer:
    _observers.append(fn)
    return fn


def register_gate(event: str, fn: Gate) -> Gate:
    """Register a blocking handler for one of :data:`GATE_EVENTS`."""
    if event not in GATE_EVENTS:
        raise ValueError(f"unknown gate event {event!r}")
    _gates.setdefault(event, []).append(fn)
    return fn


async def dispatch_gate(event: str, ctx: GateContext) -> GateOutcome:
    """Run every gate for *event*, in registration order, and await them.

    The opposite of :func:`dispatch_turn_end` in all three of its properties,
    and each one is load-bearing:

    * **awaited**, because the caller has to know the answer before it acts;
    * **short-circuiting** — the first block wins and the rest do not run, so
      one refusal cannot be reversed by a later handler;
    * **error-guarded the same way** — a gate that raises is logged and skipped.
      Not failing closed here is a deliberate choice with a cost: it means a
      broken hook lets the action through. M6's ruling puts user hooks at
      "optional extra check", never "the thing that guarantees X cannot happen";
      anything that must not happen belongs in the permission engine, which is
      not best-effort.
    """
    merged_context: list[str] = []
    merged_message: list[str] = []
    for fn in _gates.get(event, ()):
        try:
            outcome = await fn(ctx)
        except Exception as exc:  # noqa: BLE001 — a hook may not break the turn
            _log.warning("[%s] gate %s failed: %s",
                         event, getattr(fn, "__name__", fn), exc)
            continue
        if outcome is None:
            continue
        if outcome.additional_context:
            merged_context.append(outcome.additional_context)
        if outcome.system_message:
            merged_message.append(outcome.system_message)
        if outcome.block:
            return GateOutcome(
                block=True, reason=outcome.reason,
                additional_context="\n\n".join(merged_context) or None,
                system_message="\n".join(merged_message) or None,
            )
    return GateOutcome(
        additional_context="\n\n".join(merged_context) or None,
        system_message="\n".join(merged_message) or None,
    )


async def gather_injections(ctx: HookContext) -> list[str]:
    """Run every injector; return their non-empty blocks in registration order.
    A failing injector is logged and skipped — one crash never blocks others."""
    blocks: list[str] = []
    for inj in _injectors:
        try:
            block = await inj(ctx)
        except Exception as exc:  # noqa: BLE001 — best-effort side channel
            _log.warning(
                "[%s] injector %s failed: %s",
                ON_TURN_START, getattr(inj, "__name__", inj), exc,
            )
            continue
        if block:
            blocks.append(block)
    return blocks


async def _guarded(obs: Observer, ctx: HookContext) -> None:
    try:
        await obs(ctx)
    except Exception as exc:  # noqa: BLE001 — best-effort side channel
        _log.warning(
            "[%s] observer %s failed: %s",
            ON_TURN_END, getattr(obs, "__name__", obs), exc,
        )


def dispatch_turn_end(ctx: HookContext) -> None:
    """Fire every observer as an isolated fire-and-forget task.

    Each task runs in a *fresh* contextvars Context so the side channel's
    LangChain run-id / callbacks do not leak into the parent reason turn's
    trace (which would distort the parent's measured wall time)."""
    for obs in _observers:
        _schedule_observer(obs, ctx)


def _schedule_observer(obs: Observer, ctx: HookContext) -> None:
    task = track(asyncio.get_event_loop().create_task(
        _guarded(obs, ctx), context=contextvars.Context(),
    ))
    _bg_tasks.add(task)
    task.add_done_callback(_bg_tasks.discard)


def dispatch_title(ctx: HookContext) -> None:
    """Schedule only the registered conversation-title observer."""
    from .thread_title import thread_title_observe

    if thread_title_observe in _observers:
        _schedule_observer(thread_title_observe, ctx)


def setup_builtin_hooks() -> None:
    """Register the built-in handlers exactly once. Called from build_agent_graph.

    Explicit registration (not import-side-effect auto-registration) keeps the
    wiring greppable and debuggable."""
    global _builtin_registered
    if _builtin_registered:
        return
    from .annotate import analyze_annotate
    from .thread_title import thread_title_observe

    register_observer(analyze_annotate)
    register_observer(thread_title_observe)
    _builtin_registered = True


def setup_user_hooks() -> None:
    """Register the user-hook gates (one per event) exactly once.

    Separate from :func:`setup_builtin_hooks` because the two have opposite
    trust: the built-ins are this repository's code, the gates run whatever a
    person put in the registry's `hooks.json`. Imported lazily so nothing in
    the agent package pays for the loader when no hooks file exists.
    """
    global _user_registered
    if _user_registered:
        return
    from .user_hooks import make_gate

    for event in GATE_EVENTS:
        register_gate(event, make_gate(event))
    _user_registered = True


def reset_hooks_for_tests() -> None:
    """Clear all registries, pending bg-task refs, and the builtin-registered flag. Test-only."""
    global _builtin_registered, _user_registered
    _injectors.clear()
    _observers.clear()
    _gates.clear()
    _bg_tasks.clear()
    _builtin_registered = False
    _user_registered = False
