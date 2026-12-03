"""Curated search space for the sweep (FR-10).

Classification, bounds and CLI flags all come from `knobs`; this module is the
query surface the reasoning stages use, scoped to the tools a sweep's mode may
change. A `toppic` sweep searches a pre-deconvoluted msalign, so TopFD knobs are
not offered there — they would be inert (101 controlled comparisons that varied
only TopFD parameters on such runs returned the same count 100 times). A `topfd`
or `joint` sweep runs TopFD in the loop, and offers them.

Plans are expressed as changes to the incumbent keyed `tool.param`; `validate_changes`
is the single point where a proposed change becomes a runnable one or is
reported as dropped, never silently lost.

`SEARCH_SPACE` is retained as a derived view for callers that still read it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from topdown_agent.runtime.experimentalist import knobs
from topdown_agent.runtime.experimentalist.knobs import ParamClass

# Derived view, kept for callers that read the old mapping directly.
SEARCH_SPACE: dict[str, dict[str, ParamClass]] = {
    "toppic": {k.param: k.cls for k in knobs.KNOBS},
    "topfd": {k.param: k.cls for k in knobs.TOPFD_KNOBS},
}


def _num_shift(c: dict[str, dict[str, Any]]) -> int:
    try:
        return int((c.get("toppic") or {}).get("num_shift", 1))
    except (TypeError, ValueError):
        return 1


def _has_var_mods(c: dict[str, dict[str, Any]]) -> bool:
    t = c.get("toppic") or {}
    return bool(t.get("variable_ptms")) or t.get("ptm_strategy") not in (None, "", "unknown_only")


#: A knob that only acts when another knob allows it. Moving it otherwise runs a
#: search identical to its parent and spends a cycle measuring nothing.
CONDITIONS: dict[tuple[str, str], tuple[str, Any]] = {
    ("toppic", "min_shift"): ("num_shift ≥ 1", lambda c: _num_shift(c) >= 1),
    ("toppic", "max_shift"): ("num_shift ≥ 1", lambda c: _num_shift(c) >= 1),
    ("toppic", "miscore_threshold"): (
        "num_shift ≥ 1 (auto-binds -B/--local-ptm-file-name to a generated local_ptm_mod.txt)",
        lambda c: _num_shift(c) >= 1,
    ),
    ("toppic", "variable_ptm_num"): ("a variable-modification set (ptm_strategy / variable_ptms)",
                                     _has_var_mods),
    ("topfd", "env_cnn_cutoff"): ("use_msdeconv off (EnvCNN scoring)",
                                  lambda c: not (c.get("topfd") or {}).get("use_msdeconv")),
}


@dataclass(frozen=True, slots=True)
class KnobSpec:
    tool: str
    param: str
    type: str | None = None
    default: Any = None
    min: float | None = None
    max: float | None = None
    choices: tuple | None = None
    #: Mechanism and when moving this knob pays off — shown to the LLM stages.
    heuristic: str = ""
    #: Coarse values worth trying first, most promising first.
    ladder: tuple = ()
    #: Knobs that must be held fixed for this one's effect to be attributable.
    confounds: tuple = ()

    @property
    def key(self) -> str:
        return f"{self.tool}.{self.param}"


def effective_config(config: dict[str, dict[str, Any]],
                     fixed: dict[str, dict[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
    """The configuration a trial actually runs with.

    A PTM strategy rewrites `num_shift` (`*_var_only` forces 0, `*_hybrid` the
    scenario default); the ledger used to record the requested value, so a
    run that pinned num_shift=2 logged 2 while TopPIC searched with 0, and the
    change was attributed as a single-knob move. Resolving here makes the
    fingerprint, the attribution and the command line agree.

    Raises ValueError for an unknown strategy (it used to fall back to
    unknown_only silently) or one that would override a pinned knob.
    """
    from topdown_agent.runtime.experimentalist.ptm_protocol import PTMLoaderError, suggest_protocol

    out = {t: dict(p) for t, p in (config or {}).items()}
    toppic = out.get("toppic")
    if not toppic:
        return out
    composed = toppic.get("variable_ptms")
    strategy = ("+".join(composed) if isinstance(composed, (list, tuple)) else composed) \
        or toppic.get("ptm_strategy")
    if not strategy or strategy == "unknown_only":
        return out
    try:
        current = int(toppic.get("num_shift", 1))
        protocol = suggest_protocol(str(strategy), num_shift=current)
    except (PTMLoaderError, ValueError, TypeError) as exc:
        raise ValueError(f"invalid PTM strategy {strategy!r}: {exc}") from exc
    if protocol.num_shift != current:
        pinned = (fixed or {}).get("toppic", {})
        if "num_shift" in pinned:
            raise ValueError(
                f"PTM strategy {strategy!r} sets num_shift={protocol.num_shift}, "
                f"but the run pins num_shift={pinned['num_shift']}")
        toppic["num_shift"] = protocol.num_shift
    return out


def validate_fixed(fixed: dict[str, dict[str, Any]], tools: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """Check a run's pinned parameters: known knobs of its tools, values in
    their domains, never the protocol-locked FDR/decoy settings."""
    out: dict[str, dict[str, Any]] = {}
    for tool, params in (fixed or {}).items():
        if tool not in tools or not isinstance(params, dict):
            raise ValueError(f"fixed_params: {tool!r} is not a tool of this run {tools}")
        for param, value in params.items():
            k = knobs.get(tool, param)
            if k is None:
                raise ValueError(f"fixed_params: {tool}.{param} is not a known knob")
            if k.cls is ParamClass.FIXED_INFRA:
                raise ValueError(f"fixed_params: {tool}.{param} is locked by the protocol")
            ok, v = SearchSpace._coerce_value(k, value)
            if not ok:
                raise ValueError(f"fixed_params: {tool}.{param}={value!r} is outside its domain")
            out.setdefault(tool, {})[param] = v
    effective_config(out, out)        # a pinned strategy must be valid and consistent
    return out


class SearchSpace:
    """Query the tunable knob universe + validate plan params."""

    def __init__(
        self,
        tools: tuple[str, ...] = ("toppic",),
        fixed: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self._tools = tuple(tools)
        # Pinned by the run: applied to every trial and never offered.
        self._fixed = {t: set(p) for t, p in (fixed or {}).items()}

    @property
    def tools(self) -> tuple[str, ...]:
        return self._tools

    def tunable_knobs(self, tools: tuple[str, ...] | None = None) -> list[KnobSpec]:
        """The Gap-stage knob universe: every TUNABLE knob of the given tools
        (default: all tools this space covers), with its domain and heuristic."""
        wanted = tuple(t for t in (tools or self._tools) if t in self._tools)
        return [
            KnobSpec(
                tool=k.tool, param=k.param, type=k.type, default=k.default,
                min=k.min, max=k.max, choices=k.choices or None,
                heuristic=k.heuristic, ladder=k.ladder, confounds=k.confounds,
            )
            for tool in wanted
            for k in knobs.tunable(tool)
            if k.param not in self._fixed.get(tool, set())
        ]

    def _class_of(self, tool: str, param: str) -> ParamClass | None:
        if tool not in self._tools:
            return None
        if param in self._fixed.get(tool, set()):
            return None
        return knobs.class_of(param, tool)

    @staticmethod
    def condition_text(tool: str, param: str) -> str:
        cond = CONDITIONS.get((tool, param))
        return cond[0] if cond else ""

    @staticmethod
    def inactive_reason(tool: str, param: str, config: dict[str, dict[str, Any]]) -> str | None:
        """Why `tool.param` has no effect under `config`, or None if it acts."""
        cond = CONDITIONS.get((tool, param))
        if cond and not cond[1](config):
            return f"{tool}.{param} only acts when {cond[0]}"
        return None

    def resolve(self, key: str) -> tuple[str, str] | None:
        """`tool.param` → (tool, param). A bare name is accepted when exactly one
        of this space's tools has a tunable knob by that name."""
        if "." in key:
            tool, param = key.split(".", 1)
            return (tool, param) if tool in self._tools else None
        owners = [t for t in self._tools if self._class_of(t, key) is ParamClass.TUNABLE]
        return (owners[0], key) if len(owners) == 1 else None

    def validate_changes(
        self, changes: dict[str, Any], tools: tuple[str, ...] | None = None,
    ) -> tuple[dict[str, dict[str, Any]], list[str]]:
        """Turn a plan's `{"tool.param": value}` changes into per-tool params.

        Returns (changes_by_tool, dropped). A key is dropped — and named in
        `dropped` with the reason — when it names no tunable knob of the allowed
        tools, or its value is outside a closed domain. Numeric values are clamped
        to their bounds. `tools` narrows the allowed tools further (the active
        block of a joint sweep).
        """
        allowed = tuple(t for t in (tools or self._tools) if t in self._tools)
        out: dict[str, dict[str, Any]] = {}
        dropped: list[str] = []
        for key, value in (changes or {}).items():
            where = self.resolve(key)
            if where is None:
                dropped.append(f"{key} (not a tunable knob of {'/'.join(self._tools)})")
                continue
            tool, param = where
            if tool not in allowed:
                dropped.append(f"{key} (outside this cycle's block {'/'.join(allowed)})")
                continue
            if self._class_of(tool, param) is not ParamClass.TUNABLE:
                dropped.append(f"{key} (not tunable)")
                continue
            ok, v = self._coerce(tool, param, value)
            if not ok:
                dropped.append(f"{key}={value!r} (outside the knob's domain)")
                continue
            out.setdefault(tool, {})[param] = v
        return out, dropped

    def validate(self, tool: str, params: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        """Keep only TUNABLE keys of one tool (clamped to bounds); drop everything else.

        Returns (cleaned_params, dropped_keys). Dropping non-TUNABLE keys is the
        hard FR-2 guarantee — cutoff/decoy emitted by a plan are silently removed.
        """
        cleaned: dict[str, Any] = {}
        dropped: list[str] = []
        for k, v in params.items():
            # The knob universe is presented as `tool.param`, and plans have come
            # back naming params that way.
            name = k[len(tool) + 1:] if k.startswith(f"{tool}.") else k
            if self._class_of(tool, name) is not ParamClass.TUNABLE:
                dropped.append(k)
                continue
            if name in cleaned:
                continue                 # both forms of one knob given; keep the first
            cleaned[name] = self._clamp(name, v, tool)
        return cleaned, dropped

    @staticmethod
    def _clamp(param: str, value: Any, tool: str = "toppic") -> Any:
        spec = knobs.get(tool, param)
        if spec is None or isinstance(value, bool) or not isinstance(value, (int, float)):
            return value
        if spec.min is not None and value < spec.min:
            return spec.min
        if spec.max is not None and value > spec.max:
            return spec.max
        return value

    def _coerce(self, tool: str, param: str, value: Any) -> tuple[bool, Any]:
        spec = knobs.get(tool, param)
        if spec is None:
            return False, value
        return self._coerce_value(spec, value)

    @staticmethod
    def _coerce_value(spec: Any, value: Any) -> tuple[bool, Any]:
        tool, param = spec.tool, spec.param
        if value is None:
            return True, None                       # reset to the tool default
        if spec.type == "bool":
            if isinstance(value, str):
                value = value.strip().lower() in ("1", "true", "yes", "on")
            return True, bool(value)
        if spec.type in ("int", "float"):
            try:
                num = float(value)
            except (TypeError, ValueError):
                return False, value
            num = SearchSpace._clamp(param, num, tool)
            if spec.type == "int":
                num = int(round(num))
                if spec.choices and num not in spec.choices:
                    return False, value
            return True, num
        if spec.type == "list" and spec.members:
            items = value if isinstance(value, (list, tuple)) else str(value).split(",")
            items = [str(i).strip().upper() for i in items if str(i).strip()]
            if not items or any(i not in spec.members for i in items):
                return False, value
            return True, ",".join(items)
        if spec.choices and value not in spec.choices:
            return False, value
        return True, value


__all__ = ["ParamClass", "SEARCH_SPACE", "CONDITIONS", "KnobSpec", "SearchSpace",
           "effective_config", "validate_fixed"]
