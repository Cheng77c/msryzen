"""The receipt of a run refused only because a tool it needs cannot run here.

The way out depends on why the program is not there: detection that has not finished calls
for waiting, a program nobody located for pointing at it (or widening the scan) before
installing anything; other reasons keep the general advice.
"""
from __future__ import annotations

from typing import Any

from topdown_agent.agent.tools._shared import error_envelope, own_message
from topdown_agent.service.pack_check import DETECTION_PENDING, PROGRAM_NOT_LOCATED
from topdown_agent.service.tool_status import MISSING

_NEXT_DETECTION_PENDING = (
    "Tell the user nothing was started because detection of the programs on this machine has not finished yet; "
    "the program may well be present. Call run_workflow again once detection has finished.")
_NEXT_PROGRAM_NOT_LOCATED = (
    "Tell the user the named program was not found on this machine and nothing was started; ask them to set its "
    "path in settings, or add its folder to the scan locations and re-detect, to install it only if it is not "
    "installed, or to choose another available tool. Call run_workflow again only after that.")
_NEXT_TOOL_UNAVAILABLE = (
    "Tell the user the named program is not available on this machine and nothing was started; ask them to install it "
    "or set its path in settings, or to choose another available tool. Call run_workflow again only after that.")
#: Unavailability reasons (a tool's reason code, else its state) whose way out is locating the program.
_LOCATE_FIRST = frozenset({PROGRAM_NOT_LOCATED, MISSING})


def tool_unavailable_envelope(exc: Exception) -> dict[str, Any] | None:
    """TOOL_UNAVAILABLE when unavailable tools are all that stopped the run, else None.

    Reads ``codes`` and ``unavailable_reasons`` that a plan's or a draft's refusal carries.
    """
    if set(getattr(exc, "codes", ())) != {"TOOL_UNAVAILABLE"}:
        return None
    reasons = set(getattr(exc, "unavailable_reasons", ()))
    next_step = _NEXT_TOOL_UNAVAILABLE
    if reasons == {DETECTION_PENDING}:
        next_step = _NEXT_DETECTION_PENDING
    elif reasons and reasons <= _LOCATE_FIRST:
        next_step = _NEXT_PROGRAM_NOT_LOCATED
    return error_envelope("TOOL_UNAVAILABLE", own_message(exc), next_step, data=getattr(exc, "refusal", None))
