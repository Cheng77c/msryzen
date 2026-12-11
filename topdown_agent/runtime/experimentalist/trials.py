"""Pipeline configurations and the trial ledger.

A configuration is one parameter dict per tool, mapping each registered tool id
to its parameter dict. It used to be a flat search-tool dict with deconvolution
parameters smuggled in under a nested key, which every consumer then had to
remember to pop, carry or ignore — and the ones that forgot dropped the upstream
half of the best configuration, fingerprinted two different deconvolutions as
the same plan, and anchored "single-variable" probes on a deconvolution nobody
had chosen.

Every measurement is a `Trial` in one ledger. The reasoning stages used to
rebuild history by zipping a list of plan fingerprints (one per chosen plan)
against a list of scores (one per executed candidate, baseline and probes
included) — two lists of different lengths, so the pairs they were shown were
misaligned. The ledger records the configuration, the split it was scored on,
the scores and the cost together, so nothing has to be reconstructed.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

from . import knobs
from .tool_roles import SEARCH_TOOL

Config = dict[str, dict[str, Any]]

#: Values that mean "leave the knob at the tool's default".
_UNSET_SYMBOLIC = {"ptm_strategy": ("unknown_only",)}


def _is_default(tool: str, param: str, value: Any) -> bool:
    if value is None:
        return True
    k = knobs.get(tool, param)
    if k is None:
        return False
    if value in _UNSET_SYMBOLIC.get(param, ()) and tool == SEARCH_TOOL:
        return True
    if k.default is None:
        return False
    if isinstance(k.default, bool) or isinstance(value, bool):
        return value is k.default
    if isinstance(k.default, (int, float)) and isinstance(value, (int, float)):
        return float(value) == float(k.default)
    return value == k.default


def normalize(config: Config | None, tools: Iterable[str] = knobs.TOOLS) -> Config:
    """Canonical form: every tool present, default-valued and unset keys dropped,
    keys sorted. Two configurations that run identically normalize identically."""
    out: Config = {}
    for tool in tools:
        params = dict((config or {}).get(tool) or {})
        out[tool] = {
            p: _canonical_value(v) for p, v in sorted(params.items())
            if not p.startswith("_") and not _is_default(tool, p, v)
        }
    return out


def _canonical_value(v: Any) -> Any:
    # 10 and 10.0 are the same tolerance; render integral floats as ints so the
    # fingerprint and the command line agree.
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def fingerprint(params: dict[str, Any]) -> str:
    body = json.dumps(params, sort_keys=True, default=str)
    return hashlib.sha1(body.encode("utf-8")).hexdigest()[:12]


def config_fingerprint(config: Config) -> str:
    return fingerprint({t: config.get(t, {}) for t in sorted(config)})


def merge(base: Config, changes: dict[str, dict[str, Any]]) -> Config:
    """``base`` with ``changes`` applied per tool (a None value resets a knob)."""
    out: Config = {t: dict(p) for t, p in base.items()}
    for tool, params in changes.items():
        tgt = out.setdefault(tool, {})
        for p, v in params.items():
            if v is None:
                tgt.pop(p, None)
            else:
                tgt[p] = v
    return out


def diff(new: Config, old: Config) -> list[tuple[str, str, Any, Any]]:
    """(tool, param, old, new) for every knob that differs; defaults compare equal
    and are shown as their value, e.g. `10 (default)`."""
    n, o = normalize(new), normalize(old)
    rows = []
    for tool in sorted(set(n) | set(o)):
        a, b = o.get(tool, {}), n.get(tool, {})
        for p in sorted(set(a) | set(b)):
            if a.get(p) != b.get(p):
                rows.append((tool, p, _shown(tool, p, a), _shown(tool, p, b)))
    return rows


def _shown(tool: str, param: str, params: dict[str, Any]) -> Any:
    if param in params:
        return params[param]
    k = knobs.get(tool, param)
    return f"{_canonical_value(k.default)} (default)" if k is not None and k.default is not None \
        else "(default)"


def describe(config: Config) -> str:
    parts = []
    for tool in knobs.TOOLS:
        params = config.get(tool) or {}
        if tool not in config:
            continue
        body = ", ".join(f"{k}={v}" for k, v in sorted(params.items())) or "defaults"
        parts.append(f"{tool}[{body}]")
    return " ".join(parts) or "defaults"


@dataclass(slots=True)
class Trial:
    """One scored configuration on one split."""
    trial_id: str
    cycle_id: int
    config: Config                      # as run (defaults kept); compare via normalize()
    split: str                          # "A" (selection), "B" (verification), "full"
    status: str = "ok"                  # ok | failed | timeout | skipped
    pfm: float | None = None            # optimization metric on this split
    ptm_masses_recovered: int | None = None
    named_ptm_count: int | None = None
    unknown_shift_count: int | None = None
    pfm_std: float = 0.0
    decoy_hits: int | None = None
    effective_fdr: float | None = None
    diagnostics: dict[str, float] = field(default_factory=dict)
    cost_seconds: dict[str, float] = field(default_factory=dict)   # tool -> seconds actually spent
    cached: dict[str, bool] = field(default_factory=dict)          # tool -> reused a cached artifact
    role: str = "candidate"             # baseline | candidate | verify | final
    #: True when this trial replaced the incumbent as it was scored.
    incumbent: bool = False
    source: str = ""                    # who proposed it: llm | classic | steering
    block: str | None = None            # tool block this trial varied
    parent_id: str | None = None        # incumbent it was derived from
    hypothesis_id: str | None = None
    note: str = ""
    work_dir: str = ""
    result_tsv: str = ""                # the proteoform table the score was read from
    #: Upstream artifact this trial searched: {"topfd_key": ..., "msalign_sha": ...}.
    artifact: dict[str, str] = field(default_factory=dict)
    #: Paired comparison against `parent_id` on the same split (evidence.mcnemar).
    paired: dict[str, Any] = field(default_factory=dict)

    @property
    def fingerprint(self) -> str:
        return config_fingerprint(normalize(self.config))

    def score(self, metric: str = "proteoform_pass_count") -> float | None:
        if metric == "ptm_masses_recovered":
            return None if self.ptm_masses_recovered is None else float(self.ptm_masses_recovered)
        return self.pfm

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Trial":
        return cls(**{k: v for k, v in d.items() if k in cls.__slots__})


class Ledger:
    """Typed view over the list of trial dicts kept in RunState (JSON-safe)."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def add(self, trial: Trial) -> None:
        self._rows.append(trial.to_dict())

    def all(self) -> list[Trial]:
        return [Trial.from_dict(r) for r in self._rows]

    def ok(self, split: str | None = "A") -> list[Trial]:
        return [t for t in self.all()
                if t.status == "ok" and t.pfm is not None and (split is None or t.split == split)]

    def find(self, config: Config, split: str, include_failed: bool = False) -> Trial | None:
        fp = config_fingerprint(normalize(config))
        for t in reversed(self.all()):
            if t.split == split and t.fingerprint == fp and (include_failed or t.status == "ok"):
                return t
        return None

    def get(self, trial_id: str | None) -> Trial | None:
        for t in self.all():
            if t.trial_id == trial_id:
                return t
        return None

    def best(
        self,
        split: str = "A",
        metric: str = "proteoform_pass_count",
        *,
        objective: str = "balanced",
        baseline_pfm: float | None = None,
    ) -> Trial | None:
        """Best selection-split trial ranked by the run objective."""
        from .objective import parse_objective, selection_rank_key, within_annotation_pfm_tolerance

        obj = parse_objective(objective)
        rows = [t for t in self.ok(split) if t.score(metric) is not None]
        if obj == "annotation":
            base_pfm = baseline_pfm
            if base_pfm is None:
                base_t = next((t for t in rows if t.role == "baseline"), None)
                base_pfm = base_t.pfm if base_t is not None else None
            if base_pfm is not None:
                eligible = [t for t in rows if within_annotation_pfm_tolerance(t.pfm, base_pfm)]
                if eligible:
                    rows = eligible
        if not rows:
            return None
        return max(rows, key=lambda t: selection_rank_key(t, objective=obj))

    def varied_values(self, tool: str, param: str, split: str = "A") -> set[str]:
        k = knobs.get(tool, param)
        default = _canonical_value(k.default) if k is not None else None
        return {json.dumps(t.config.get(tool, {}).get(param, default), default=str)
                for t in self.ok(split)}


def _resolved_diag_count(val: Any, trial: Any, diag_key: str) -> int | None:
    if val is not None:
        return int(val)
    diag = getattr(trial, "diagnostics", None) or {}
    raw = diag.get(diag_key)
    return int(raw) if isinstance(raw, (int, float)) else None


def resolved_named_ptm_count(trial: Any) -> int | None:
    """Resolved 1% FDR dictionary named-PTM proteoform count for a trial."""
    val = trial.named_ptm_count if isinstance(trial, Trial) else getattr(trial, "named_ptm_count", None)
    return _resolved_diag_count(val, trial, "named_ptm_proteoform_count")


def resolved_unknown_shift_count(trial: Any) -> int | None:
    """Resolved 1% FDR unexpected-shift proteoform count for a trial."""
    val = trial.unknown_shift_count if isinstance(trial, Trial) else getattr(trial, "unknown_shift_count", None)
    return _resolved_diag_count(val, trial, "unknown_shift_proteoform_count")


def annotation_record(trial: Any) -> dict[str, int | None]:
    """Annotation counts exposed in trial records and final results."""
    return {
        "named_ptm_proteoform_count": resolved_named_ptm_count(trial),
        "unknown_shift_proteoform_count": resolved_unknown_shift_count(trial),
    }


def selection_annotation_fields(base: Any, inc: Any) -> dict[str, int | None]:
    """Baseline and incumbent selection-split annotation counts for verification."""
    return {
        "baseline_selection_named_ptm": resolved_named_ptm_count(base),
        "incumbent_selection_named_ptm": resolved_named_ptm_count(inc),
        "baseline_selection_unknown_shift": resolved_unknown_shift_count(base),
        "incumbent_selection_unknown_shift": resolved_unknown_shift_count(inc),
    }


def n_changes(config: Config) -> int:
    """How many knobs differ from the tool defaults."""
    return sum(len(p) for p in normalize(config).values())


_n_changes = n_changes


_COMPOSITE_SHIFT_PARAM = f"min_shift+{SEARCH_TOOL}.max_shift"
COMPOSITE_SHIFT_KNOB = f"{SEARCH_TOOL}.{_COMPOSITE_SHIFT_PARAM}"
_PAIRED_SHIFT_KEYS = frozenset({(SEARCH_TOOL, "min_shift"), (SEARCH_TOOL, "max_shift")})


def attributed_diff(new: Config, old: Config) -> list[tuple[str, str, Any, Any]]:
    """Like ``diff``, collapsing paired min_shift/max_shift moves into one composite knob."""
    rows = diff(new, old)
    if len(rows) == 2 and {(t, p) for t, p, _, _ in rows} == _PAIRED_SHIFT_KEYS:
        by_p = {p: (a, b) for _t, p, a, b in rows}
        old_pair = f"{by_p['min_shift'][0]}/{by_p['max_shift'][0]}"
        new_pair = f"{by_p['min_shift'][1]}/{by_p['max_shift'][1]}"
        return [(SEARCH_TOOL, _COMPOSITE_SHIFT_PARAM, old_pair, new_pair)]
    return rows


def knob_name(tool: str, param: str) -> str:
    """Format `(tool, param)` from ``attributed_diff`` as a knob key."""
    if (tool, param) == (SEARCH_TOOL, _COMPOSITE_SHIFT_PARAM):
        return COMPOSITE_SHIFT_KNOB
    return f"{tool}.{param}"


def _pop_attributed_param(background: Config, tool: str, param: str) -> None:
    if (tool, param) == (SEARCH_TOOL, _COMPOSITE_SHIFT_PARAM):
        for sub in ("min_shift", "max_shift"):
            background.get(tool, {}).pop(sub, None)
    else:
        background.get(tool, {}).pop(param, None)


def paired_effects(ledger: Ledger, split: str = "A") -> list[dict[str, Any]]:
    """Single-knob effects measured by the ledger itself.

    For every pair of trials on the same split whose configurations differ in
    exactly one knob, the score difference is attributable to that knob and
    nothing else. Reasoning stages see these instead of inferring effects from a
    score history, which is how gains came to be credited to knobs that had not
    moved.

    Each observation carries its paired comparison (exact McNemar on the two
    result tables). An interaction is flagged only when the *same* change (same
    from → to values) was resolved in opposite directions on *different*
    backgrounds. A non-monotone response along one knob on one background
    (10→5 helps, 10→15 hurts) is a curve, not an interaction.
    """
    from topdown_agent.runtime.experimentalist import evidence as E

    uniq: dict[str, Trial] = {}
    for t in ledger.ok(split):
        uniq.setdefault(t.fingerprint, t)       # first measurement of each config
    ordered = list(uniq.values())
    keys: dict[str, Any] = {}

    def paired(a: Trial, b: Trial) -> dict[str, Any] | None:
        if b.paired.get("ref") == a.trial_id:
            return b.paired
        if not a.result_tsv or not b.result_tsv:
            return None
        for t in (a, b):
            if t.result_tsv not in keys:
                keys[t.result_tsv] = E.passing_keys(t.result_tsv)
        return E.mcnemar(keys[a.result_tsv], keys[b.result_tsv])

    effects: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for i, first in enumerate(ordered):
        for second in ordered[i + 1:]:
            d = attributed_diff(second.config, first.config)
            if len(d) != 1:
                continue
            a, b = first, second
            tool, param, va, vb = d[0]
            if str(vb) < str(va):               # one orientation per value pair
                a, b = second, first
                tool, param, va, vb = attributed_diff(b.config, a.config)[0]
            background = {t: dict(p) for t, p in a.config.items()}
            _pop_attributed_param(background, tool, param)
            pr = paired(a, b)
            effects.setdefault((tool, param), []).append({
                "from": va, "to": vb, "delta": (b.pfm or 0) - (a.pfm or 0),
                "background": describe(background),
                "p": None if pr is None else pr.get("p_two_sided"),
                "resolved": pr is not None and E.resolvable(pr),
                "gained": None if pr is None else pr.get("gained"),
                "lost": None if pr is None else pr.get("lost"),
            })
    out = []
    for (tool, param), obs in sorted(effects.items()):
        by_change: dict[tuple[str, str], dict[str, set[int]]] = {}
        for o in obs:
            if o["resolved"] and o["delta"] != 0:
                by_change.setdefault((str(o["from"]), str(o["to"])), {}).setdefault(
                    o["background"], set()).add(1 if o["delta"] > 0 else -1)
        interaction = False
        for bgs in by_change.values():
            signs = {s for ss in bgs.values() for s in ss}
            interaction |= len(bgs) > 1 and len(signs) > 1
        out.append({"knob": knob_name(tool, param), "observations": obs, "interaction": interaction})
    return out


def render_effects(effects: list[dict[str, Any]], limit: int = 12) -> str:
    if not effects:
        return "(no single-knob comparison measured yet)"
    lines = []
    for e in effects[:limit]:
        obs = "; ".join(
            f"{o['from']}→{o['to']}: Δ{o['delta']:+.0f}"
            + (f" (+{o['gained']}/−{o['lost']}, p={o['p']:.3g})" if o.get("p") is not None else "")
            + f" @ {o['background']}"
            for o in e["observations"][:4]
        )
        flag = (" ⚠ the same change resolved in opposite directions on different backgrounds "
                "(interaction)" if e["interaction"] else "")
        lines.append(f"- {e['knob']}: {obs}{flag}")
    return "\n".join(lines)


__all__ = [
    "COMPOSITE_SHIFT_KNOB", "Config", "normalize", "fingerprint", "config_fingerprint", "merge", "diff",
    "attributed_diff", "knob_name", "describe", "n_changes", "Trial", "Ledger", "paired_effects", "render_effects",
]
