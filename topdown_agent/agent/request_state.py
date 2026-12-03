"""Request and segment states and the changes made at segment boundaries."""

from dataclasses import dataclass
from enum import StrEnum

from topdown_agent.obs.segment_row import SegmentOutcome


class SegmentKind(StrEnum):
    """Origins of a LangGraph run."""

    USER = "user"
    WAKE = "wake"
    APPROVAL_RESUME = "approval_resume"
    GOAL_CONTINUE = "goal_continue"
    GOAL_CLOSING = "goal_closing"
    OTHER = "other"


class SegmentExit(StrEnum):
    """Exit recorded once for a completed run."""

    REPLY_DONE = "reply_done"
    WAITING_BACKGROUND = "waiting_background"
    WAITING_APPROVAL = "waiting_approval"
    WAITING_USER = "waiting_user"
    LIMIT = "limit"
    STOPPED = "stopped"
    ERROR = "error"


class RequestState(StrEnum):
    """Durable state of a request across its segments."""

    WORKING = "working"
    WAITING_APPROVAL = "waiting_approval"
    WAITING_BACKGROUND = "waiting_background"
    WAITING_USER = "waiting_user"
    DONE = "done"
    STOPPED = "stopped"
    ERROR = "error"
    SUPERSEDED = "superseded"


class ExitCode(StrEnum):
    """Platform reasons that can be recorded without message text."""

    USER_HOOK_BLOCKED = "USER_HOOK_BLOCKED"
    RECURSION_LIMIT = "RECURSION_LIMIT"
    STEP_BUDGET = "STEP_BUDGET"
    GOAL_TURN_CALLS = "GOAL_TURN_CALLS"
    GOAL_TOKENS = "GOAL_TOKENS"
    TURN_ROUND_LIMIT = "TURN_ROUND_LIMIT"
    GOAL_REPEAT = "GOAL_REPEAT"
    USER_STOP = "USER_STOP"
    GOAL_END = "GOAL_END"
    ESCALATED = "ESCALATED"
    BACKEND_SHUTDOWN = "BACKEND_SHUTDOWN"
    INTERNAL_CANCEL = "INTERNAL_CANCEL"
    EXIT_UNSET = "EXIT_UNSET"
    SEGMENT_LOST = "SEGMENT_LOST"


_END_STATE = {
    SegmentExit.REPLY_DONE: RequestState.DONE,
    SegmentExit.WAITING_APPROVAL: RequestState.WAITING_APPROVAL,
    SegmentExit.WAITING_BACKGROUND: RequestState.WAITING_BACKGROUND,
    SegmentExit.WAITING_USER: RequestState.WAITING_USER,
    SegmentExit.LIMIT: RequestState.WAITING_USER,
    SegmentExit.STOPPED: RequestState.STOPPED,
    SegmentExit.ERROR: RequestState.ERROR,
}
_ENDED = {RequestState.DONE, RequestState.ERROR, RequestState.STOPPED, RequestState.SUPERSEDED}
_GOAL_SOURCES = {RequestState.DONE, RequestState.WAITING_BACKGROUND, RequestState.ERROR}
_WAKE_SOURCES = _GOAL_SOURCES | {RequestState.STOPPED, RequestState.WAITING_USER}
STOPPABLE_STATES = {
    RequestState.WORKING, RequestState.WAITING_BACKGROUND, RequestState.WAITING_APPROVAL,
    RequestState.WAITING_USER, RequestState.STOPPED,
}
_CLEAR_SEGMENT = {
    "current_run_id": None,
    "current_segment_kind": None,
    "current_segment_started_at": None,
}


class IllegalRequestTransition(ValueError):
    """The event is invalid for the request's current state."""


@dataclass(frozen=True, slots=True)
class RequestSnapshot:
    state: RequestState
    stopped_at: str | None = None
    ended_at: str | None = None
    last_exit: SegmentExit | None = None
    last_exit_code: str | None = None


@dataclass(frozen=True, slots=True)
class OpenSegment:
    run_id: str
    kind: SegmentKind
    started_at: str
    goal_active: bool = False
    goal_closing: bool = False


@dataclass(frozen=True, slots=True)
class OpenRequest:
    segment: OpenSegment
    thread_id: str
    opened_by: str
    user_message_id: str | None = None


@dataclass(frozen=True, slots=True)
class SegmentEnded:
    outcome: SegmentOutcome
    ended_at: str


@dataclass(frozen=True, slots=True)
class UserStop:
    at: str
    exit_code: str | None = None


@dataclass(frozen=True, slots=True)
class Supersede:
    at: str


@dataclass(frozen=True, slots=True)
class ReconcileLost:
    at: str


type RequestEvent = OpenRequest | OpenSegment | SegmentEnded | UserStop | Supersede | ReconcileLost


def _open_segment(event: OpenSegment) -> dict[str, str | None]:
    return {
        "state": RequestState.WORKING,
        "current_run_id": event.run_id,
        "current_segment_kind": event.kind,
        "current_segment_started_at": event.started_at,
        "ended_at": None,
        "stopped_at": None,
    }


def _can_open_request(segment: OpenSegment) -> bool:
    if segment.kind == SegmentKind.APPROVAL_RESUME:
        return False
    if segment.kind == SegmentKind.GOAL_CONTINUE:
        return segment.goal_active
    if segment.kind == SegmentKind.GOAL_CLOSING:
        return segment.goal_closing
    return True


_CLOSING_BLOCKED = frozenset({
    RequestState.STOPPED,
    RequestState.WORKING,
    RequestState.WAITING_APPROVAL,
    RequestState.SUPERSEDED,
})


def _can_open(request: RequestSnapshot, event: OpenSegment) -> bool:
    match event.kind:
        case SegmentKind.WAKE:
            return request.state in _WAKE_SOURCES
        case SegmentKind.APPROVAL_RESUME:
            return request.state == RequestState.WAITING_APPROVAL
        case SegmentKind.GOAL_CONTINUE:
            if request.state in {RequestState.STOPPED, RequestState.WAITING_USER}:
                return event.goal_active
            return event.goal_active and request.state in _GOAL_SOURCES
        case SegmentKind.GOAL_CLOSING:
            if request.state in _CLOSING_BLOCKED:
                return False
            return event.goal_closing
        case SegmentKind.USER:
            return request.state not in {RequestState.WORKING, RequestState.SUPERSEDED, RequestState.STOPPED}
        case SegmentKind.OTHER:
            # Replays and unclassified input may not restart stopped requests or answer approvals.
            return request.state not in {
                RequestState.WORKING,
                RequestState.SUPERSEDED,
                RequestState.STOPPED,
                RequestState.WAITING_APPROVAL,
            }
    return False


def close_segment(state: str, outcome: SegmentOutcome, ended_at: str) -> dict[str, str | None]:
    """Return the request changes for the segment's recorded exit."""
    _ = state
    next_state = _END_STATE[SegmentExit(outcome.exit)]
    return {
        **_CLEAR_SEGMENT,
        "state": next_state,
        "last_exit": outcome.exit,
        "last_exit_code": outcome.exit_code,
        "stopped_at": ended_at if next_state == RequestState.STOPPED else None,
        "ended_at": ended_at if next_state in _ENDED else None,
    }


def _end_segment(request: RequestSnapshot, event: SegmentEnded) -> dict[str, str | None]:
    if request.state == RequestState.STOPPED:
        return {}
    if request.state != RequestState.WORKING:
        raise IllegalRequestTransition(f"Cannot end a segment from {request.state}")
    return close_segment(request.state, event.outcome, event.ended_at)


def transition(request: RequestSnapshot | None, event: RequestEvent) -> dict[str, str | None]:
    """Return the column changes for an event, or reject the transition."""
    match event:
        case OpenRequest(segment=segment) if request is None:
            if _can_open_request(segment):
                return _open_segment(segment)
        case OpenSegment() if request is not None:
            if _can_open(request, event):
                return _open_segment(event)
        case SegmentEnded() if request is not None:
            return _end_segment(request, event)
        case UserStop(at=at, exit_code=exit_code) if request is not None and request.state in STOPPABLE_STATES:
            updates: dict[str, str | None] = {
                **_CLEAR_SEGMENT, "state": RequestState.STOPPED, "stopped_at": at, "ended_at": at,
            }
            if exit_code is not None:
                updates.update({"last_exit": SegmentExit.STOPPED, "last_exit_code": exit_code})
            return updates
        case Supersede(at=at) if request is not None and request.state != RequestState.SUPERSEDED:
            return {**_CLEAR_SEGMENT, "state": RequestState.SUPERSEDED, "stopped_at": None, "ended_at": at}
        case ReconcileLost(at=at) if request is not None and request.state == RequestState.WORKING:
            return close_segment(request.state, SegmentOutcome(SegmentExit.ERROR, ExitCode.SEGMENT_LOST), at)
    state = request.state if request is not None else "no request"
    action = f"open {event.kind}" if isinstance(event, OpenSegment) else type(event).__name__
    raise IllegalRequestTransition(f"Cannot apply {action} from {state}")
