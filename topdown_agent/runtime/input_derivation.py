"""Backend port of the frontend's per-tool InputSpec derivation.

The canvas wires a child node's inputs in TypeScript
(``agent-chat-ui/.../lib/input-derivation.ts``): given a parent node's
output files and the child's tool, it picks which output becomes the
PRIMARY input, which parent outputs are auxiliary EXTERNAL inputs (e.g.
a paired ``_ms2.feature``), and which EXTERNAL inputs the user must supply
(e.g. a FASTA database).

That logic only existed in the frontend, so the agent's ``create_draft``
(which passes ``input_specs=[]``) produced drafts that could never run on
their own — only the user, via the dialog, could wire them. This module
ports the same rules to Python so the agent can build runnable chains:
``submit_from_draft`` derives PRIMARY/parent-EXTERNAL inputs from the
parent's *actual* outputs at run time, while truly-external files (FASTA)
ride along on the node as EXTERNAL specs supplied by the caller.

Keep this in lockstep with ``input-derivation.ts`` — the pick rules must
match so a chain built by the agent runs identically to one built on the
canvas.
"""
from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Any

from topdown_agent.runtime.models import InputSpec, InputType, ToolName


def _stem(path: str) -> str:
    return PurePosixPath(path).stem


def _first(entry: Any, outs: list[str], group: tuple[str, ...]) -> str | None:
    return next((p for p in outs if entry.matches(p, group)), None)


def _pick(entry: Any, outs: list[str], ancestors: list[tuple[str, list[str]]],
          parent_id: str) -> tuple[str, str] | None:
    """(path, source node) of the first product ``entry`` takes: per match group, the parent's
    products, then (``from: ancestors``) the ancestors' nearest-first."""
    sources = [(parent_id, outs)] + (ancestors if entry.source == "ancestors" else [])
    for group in entry.match:
        hit = next(((p, node) for node, products in sources
                    if (p := _first(entry, products, group))), None)
        if hit:
            return hit
    return None


def _every(entries: list[Any], outs: list[str], parent_id: str) -> list[InputSpec]:
    """One pass over the products: each goes to the first ``every`` entry it matches."""
    specs = []
    for path in outs:
        entry = next((e for e in entries if any(e.matches(path, g) for g in e.match)), None)
        if entry is not None:
            specs.append(_spec(entry, path, parent_id))
    return specs


def _spec(entry: Any, path: str, source: str | None, staged_as: str | None = None) -> InputSpec:
    kind = InputType.EXTERNAL if entry.external or entry.source == "external" else InputType.PRIMARY
    return InputSpec(path=path, input_type=kind, name=entry.name, source_node_id=source,
                     staged_as=staged_as)


def _staged_name(entry: Any, found: dict[str, str]) -> tuple[bool, str | None]:
    """(whether the entry may be staged, its staged name) from ``{stem_of:<name>}<suffix>``."""
    m = re.fullmatch(r"\{stem_of:([\w-]+)\}(.*)", entry.stage_as) if entry.stage_as else None
    if m is None:
        return True, None
    if m.group(1) not in found:
        return False, None
    return True, _stem(found[m.group(1)]) + m.group(2)


def derive_inputs(
    parent_node_id: str,
    parent_outputs: list[str],
    tool: ToolName,
    extras: dict[str, str] | None = None,
    ancestors: list[tuple[str, list[str]]] | None = None,
) -> tuple[list[InputSpec], list[str]]:
    """Derive InputSpecs for a (parent, tool) pair, by its input slots' ``derive`` entries.

    ``extras`` maps an external-input name (``fasta``) to a caller-supplied path for inputs
    that cannot come from the parent's outputs. ``ancestors`` is a nearest-first list of
    ``(node_id, output_files)`` for inputs that may live more than one step up the chain.

    Returns ``(specs, missing_keys)``. ``missing_keys`` lists the inputs the tool needs that
    nothing supplied — a non-empty list means the node can't run yet.
    """
    from topdown_agent.service.specs import TOOL_SPECS

    extras = extras or {}
    ancestors = ancestors or []
    outs = list(parent_outputs or [])
    entries = [s.derive for s in getattr(TOOL_SPECS.get(tool), "inputs", ()) if s.derive]
    if not entries:
        # No declaration: first parent output as the single primary (mirrors the TS
        # fallback; backend tool validation catches a bad shape).
        if outs:
            return [InputSpec(path=outs[0], input_type=InputType.PRIMARY, name="input_0",
                              source_node_id=parent_node_id)], []
        return [], []
    specs: list[InputSpec] = []
    missing: list[str] = []
    found: dict[str, str] = {}
    every = [e for e in entries if e.every]
    for entry in entries:
        if entry.every:
            if entry is every[0]:
                specs += _every(every, outs, parent_node_id)
            if entry.missing and not any(any(entry.matches(p, g) for g in entry.match) for p in outs):
                missing.append(entry.missing)
            continue
        if entry.source == "external":
            hit = (extras[entry.name], None) if extras.get(entry.name) else None
        else:
            hit = _pick(entry, outs, ancestors, parent_node_id)
        if hit is None:
            if entry.missing:
                missing.append(entry.missing)
            continue
        allowed, staged_as = _staged_name(entry, found)
        if allowed:
            found[entry.name] = hit[0]
            specs.append(_spec(entry, hit[0], hit[1], staged_as))
    return specs, missing


def has_primary(inputs: list[InputSpec]) -> bool:
    return any(s.input_type == InputType.PRIMARY for s in inputs)


def extras_from_inputs(inputs: list[InputSpec]) -> dict[str, str]:
    """Pull caller-supplied EXTERNAL inputs (e.g. FASTA) into the extras map
    keyed by spec name, so they survive re-derivation at submit time."""
    extras: dict[str, str] = {}
    for s in inputs:
        if s.input_type == InputType.EXTERNAL and s.name and s.path:
            extras[s.name] = s.path
    return extras


__all__ = ["derive_inputs", "has_primary", "extras_from_inputs"]
