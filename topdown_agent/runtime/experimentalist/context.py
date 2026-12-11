"""The fact sheet the reasoning stages read — rendered from the ledger, never recalled.

Every number a model sees comes from here: the trial table, the paired effects,
the schedule and the measured evidence. The stages used to assemble their own
views (a fingerprint list zipped against a score list, a proposal id standing in
for the knobs it ran with), and each assembly was a place for the record and the
prompt to disagree. One renderer means one version of what happened.

The numbers in the sheet are also the only numbers a model's note may quote
(`allowed_numbers`): a note citing a figure that appears nowhere in the evidence
it was shown is discarded rather than stored as knowledge.
"""
from __future__ import annotations

import re
from typing import Any

from . import evidence as E
from . import sav_table, scheduler
from . import trials as T
from .search_space import KnobSpec, SearchSpace
from .tool_roles import DECONV_LABEL, DECONV_PREFIX

_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


def trial_line(t: T.Trial, parent: T.Trial | None = None) -> str:
    score = "failed" if t.pfm is None else f"PFM {t.pfm:.0f}"
    parts = [f"{t.trial_id} c{t.cycle_id} [{t.split}] {T.describe(t.config)} → {score}"]
    if t.paired and parent is not None:
        p = t.paired
        parts.append(f"(vs {parent.trial_id}: +{p['gained']}/−{p['lost']}, "
                     f"p={p.get('p_two_sided', 1.0):.3g})")
    if t.decoy_hits is not None:
        parts.append(f"decoys {t.decoy_hits}")
    iso = t.diagnostics.get("isotope_error_fraction")
    if iso:
        parts.append(f"isotope-shift share {iso:.2f}")
    if t.source:
        parts.append(f"from {t.source}")
    if t.note:
        parts.append(f"— {t.note}")
    return " ".join(parts)


def ledger_table(state: Any, split: str, top: int = 6, recent: int = 4) -> str:
    led = T.Ledger(state.trials)
    rows = led.ok(split)
    if not rows:
        return "(no scored trial yet)"
    by_id = {t.trial_id: t for t in led.all()}
    best = sorted(rows, key=lambda t: (-(t.pfm or 0), T.n_changes(t.config)))[:top]
    last = [t for t in led.all() if t.split == split][-recent:]
    seen, lines = set(), []
    inc = state.incumbent_id
    for label, group in (("best", best), ("latest", last)):
        for t in group:
            if t.trial_id in seen:
                continue
            seen.add(t.trial_id)
            mark = " ← incumbent" if t.trial_id == inc else (" ← baseline" if t.trial_id == state.baseline_id else "")
            lines.append(f"- [{label}] {trial_line(t, by_id.get(t.paired.get('ref', '')))}{mark}")
    failed = [t for t in led.all() if t.status != "ok" and t.split == split]
    if failed:
        lines.append(f"- {len(failed)} failed trial(s), latest: {failed[-1].trial_id} {failed[-1].note[:120]}")
    return "\n".join(lines)


def effects_block(state: Any, split: str) -> str:
    return T.render_effects(T.paired_effects(T.Ledger(state.trials), split))


def tried_values(state: Any, split: str, spec: KnobSpec) -> list[str]:
    return sorted(T.Ledger(state.trials).varied_values(spec.tool, spec.param, split))


_NTERM_LABELS = (
    ("NONE", "nterm_form_none_count"),
    ("NME", "nterm_form_nme_count"),
    ("NME_ACETYLATION", "nterm_form_nme_acetylation_count"),
    ("M_ACETYLATION", "nterm_form_m_acetylation_count"),
)
_TRUNC_LABELS = (
    ("COMPLETE", "proteoform_type_complete_count"),
    ("PREFIX", "proteoform_type_prefix_count"),
    ("SUFFIX", "proteoform_type_suffix_count"),
    ("INTERNAL", "proteoform_type_internal_count"),
)


def _diagnostic_lines(state: Any, base: T.Trial | None, inc: T.Trial | None) -> list[str]:
    trial = inc if (inc is not None and inc.diagnostics) else base
    if trial is None or not trial.diagnostics:
        return []
    label = f"现任 {trial.trial_id}" if trial is inc else f"基线 {trial.trial_id}"
    diag = trial.diagnostics
    lines: list[str] = []
    if any(k in diag for _, k in _TRUNC_LABELS):
        trunc_txt = "、".join(f"{name} {int(diag.get(k, 0))}" for name, k in _TRUNC_LABELS)
        lines.append(f"- 截断分布（{label}）：{trunc_txt}")
    if any(k in diag for _, k in _NTERM_LABELS):
        nterm_txt = "、".join(f"{name} {int(diag.get(k, 0))}" for name, k in _NTERM_LABELS if k in diag)
        lines.append(f"- N-端形态（{label}）：{nterm_txt}")
    if "miscore_localized_proteoform_count" in diag or "modified_proteoform_count" in diag:
        mod_cnt = int(diag.get("modified_proteoform_count", 0))
        loc_cnt = int(diag.get("miscore_localized_proteoform_count", 0))
        lines.append(f"- 修饰定位（{label}）：修饰 proteoform {mod_cnt} 个，MIScore 定位通过 {loc_cnt} 个")
    return lines


def _mass_error_lines(me: dict[str, Any] | None) -> list[str]:
    if me and me.get("n"):
        line = (f"- 前体质量误差（基线的 {me['n']} 个未修饰鉴定）：中位 {me['median_ppm']} ppm，"
                f"σ {me['sigma_ppm']} ppm，|误差| p95 {me['p95_abs_ppm']} ppm（当前容差 {me['tolerance_ppm']} ppm）")
        if me.get("suggested_tolerance_ppm"):
            line += f"；据此的容差建议 {me['suggested_tolerance_ppm']} ppm"
        if me.get("note"):
            line += f"（{me['note']}）"
        return [line]
    if me is not None:
        return ["- 前体质量误差：基线没有可用的未修饰鉴定，无法估计"]
    return []


def _topfd_diag_lines(base: T.Trial | None, inc: T.Trial | None) -> list[str]:
    if base is None or inc is None:
        return []
    keys = sorted(k for k in set(base.diagnostics) | set(inc.diagnostics) if k.startswith(DECONV_PREFIX))
    if not keys:
        return []
    plen = len(DECONV_PREFIX)
    if base.artifact.get("msalign_sha") == inc.artifact.get("msalign_sha"):
        shown = "; ".join(f"{k[plen:]} {base.diagnostics.get(k, 'n/a')}" for k in keys)
        return [f"- 反卷积诊断（现任仍用基线的反卷积）：{shown}"]
    diffs = [f"{k[plen:]} {base.diagnostics.get(k, 'n/a')}→{inc.diagnostics.get(k, 'n/a')}"
             for k in keys if base.diagnostics.get(k) != inc.diagnostics.get(k)]
    return ["- 反卷积诊断（基线→现任）：" + ("; ".join(diffs) or "无变化")]


def _sav_clue_lines(
    state: Any,
    led: T.Ledger,
    *,
    min_occurrences: int | None = None,
) -> list[str]:
    eff_min = min_occurrences
    if eff_min is None:
        eff_min = (getattr(state, "metric_history", None) or {}).get("_ptm_min_occurrences")
    clusters = sav_table.unexplained_clusters(state, min_occurrences=eff_min)
    if not clusters:
        return []
    observations: list[tuple[float, frozenset[str]]] = []
    for t in led.all():
        if t.result_tsv:
            observations.extend(sav_table.extract_shift_intervals_from_tsv(t.result_tsv))
    text = sav_table.format_sav_annotations(clusters, observations=observations)
    return [text] if text else []


def evidence_block(state: Any, split: str, *, min_occurrences: int | None = None) -> str:
    lines: list[str] = []
    lines.extend(_mass_error_lines((state.evidence or {}).get("mass_error")))
    led = T.Ledger(state.trials)
    base, inc = led.get(state.baseline_id), led.get(state.incumbent_id)
    lines.extend(_diagnostic_lines(state, base, inc))
    shift = state.metric_history.get("_shift_evidence")
    if shift:
        lines.append(f"- 未知质量偏移：{shift}")
    lines.extend(_sav_clue_lines(state, led, min_occurrences=min_occurrences))
    lines.extend(_topfd_diag_lines(base, inc))
    align = topfd_alignment(state, split)
    if align:
        lines.append(f"- {DECONV_LABEL} 局部指标与 PFM 的等级相关（仅供筛选参考，不是目标）：" + align)
    return "\n".join(lines) or "(none yet)"


def topfd_alignment(state: Any, split: str) -> str:
    """Spearman ρ of each deconvolution diagnostic against PFM over distinct deconvolutions.

    A local signal is usable for screening only if it tracks the global one on
    this run's own trials; below four deconvolutions nothing is reported.
    """
    per_key: dict[str, T.Trial] = {}
    for t in T.Ledger(state.trials).ok(split):
        k = t.artifact.get("topfd_key")
        if k and (k not in per_key or (t.pfm or 0) > (per_key[k].pfm or 0)):
            per_key[k] = t
    rows = list(per_key.values())
    if len(rows) < 4:
        return ""
    names = sorted({d for t in rows for d in t.diagnostics if d.startswith(DECONV_PREFIX)})
    plen = len(DECONV_PREFIX)
    out = []
    for n in names:
        xs = [t.diagnostics.get(n) for t in rows]
        if any(x is None for x in xs):
            continue
        rho = E.spearman([float(x) for x in xs], [float(t.pfm or 0) for t in rows])
        if rho is not None:
            out.append(f"{n[plen:]} ρ={rho}")
    return ", ".join(out)


def knob_block(space: SearchSpace, tools: tuple[str, ...], state: Any, split: str,
               qualify: bool = True) -> str:
    """The knob universe of `tools` with mechanism, ladder, conditions and what
    the ledger has already measured on each."""
    lines = []
    for k in space.tunable_knobs(tools):
        rng = (f" [{k.min}..{k.max}]" if k.min is not None or k.max is not None
               else f" choices={k.choices}" if k.choices else " (symbolic)")
        lines.append(f"- {k.key if qualify else k.param}{rng} default={k.default}")
        if k.heuristic:
            lines.append(f"    机理与用法: {k.heuristic}")
        if k.ladder:
            lines.append(f"    优先尝试: {', '.join(str(v) for v in k.ladder)}")
        cond = space.condition_text(k.tool, k.param)
        if cond:
            lines.append(f"    生效条件: {cond}")
        if k.confounds:
            lines.append(f"    归因前提: 变动本旋钮时须固定 {', '.join(k.confounds)}")
        vals = tried_values(state, split, k)
        if len(vals) > 1:
            lines.append(f"    已测取值: {', '.join(vals)}")
    return "\n".join(lines)


def schedule_block(state: Any, tools: tuple[str, ...]) -> str:
    if len(tools) < 2:
        return f"单工具调参（只改 {tools[0]}）；{scheduler.describe(state)}"
    return (f"分块交替：本轮只允许改 **{(state.scheduler or {}).get('block', tools[-1])}** 的旋钮，"
            f"另一级固定在现任配置。{scheduler.describe(state)}")


def allowed_numbers(*texts: str) -> set[str]:
    """Numbers that appear in the evidence shown; a note may quote only these."""
    out: set[str] = set()
    for text in texts:
        for m in _NUM_RE.findall(text or ""):
            out.add(_canon(m))
    return out


def unverifiable_numbers(note: str, allowed: set[str]) -> list[str]:
    """Numbers in `note` that the evidence never showed. Small integers (0–3)
    are allowed: they are counts of knobs and cycles, not measurements."""
    bad = []
    for m in _NUM_RE.findall(note or ""):
        c = _canon(m)
        try:
            if float(c).is_integer() and 0 <= abs(float(c)) <= 3:
                continue
        except ValueError:
            continue
        if c not in allowed:
            bad.append(m)
    return bad


def _canon(num: str) -> str:
    try:
        v = float(num)
    except ValueError:
        return num
    v = abs(v)
    return str(int(v)) if v.is_integer() else f"{v:g}"


__all__ = [
    "trial_line", "ledger_table", "effects_block", "evidence_block", "knob_block",
    "schedule_block", "topfd_alignment", "allowed_numbers", "unverifiable_numbers",
]
