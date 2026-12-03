"""Hooks of the builtin tool promex (see tool.yaml `hooks:`).

build_command is not declarable: path flags are single `-i=<path>` words (a bare name once the
input is staged into the output directory), booleans are `-Flag:true|false` and the launcher
precedes the binary; no steps piece spells any of these.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from topdown_agent.service.hookkit import ip_validate_spec_input as _ip_validate_spec_input
from topdown_agent.service.models import FieldError
from topdown_agent.service.specs import _build_promex_command

# ── ProMex ────────────────────────────────────────────────────────────────

def validate_inputs(inputs: tuple[Path, ...], params: dict[str, Any]) -> None:
    del params
    if len(inputs) != 1:
        raise ValueError("promex requires exactly one input file")
    errors: list[FieldError] = []
    _ip_validate_spec_input(inputs[0], "input_files[0]", errors)
    if errors:
        raise ValueError("promex input validation failed: " + "; ".join(e.message for e in errors))


#: ProMex's command line is the helper MSPathFinderT also runs as its first step.
build_command = _build_promex_command
