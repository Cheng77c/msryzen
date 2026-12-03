from __future__ import annotations

from collections import Counter
from statistics import quantiles
from typing import Any, Iterable, Optional


def percentiles(values: list) -> dict:
    """Return ``{min, p5, median, p95, max}``; all ``None`` when ``values`` is empty.

    For tiny samples (n < 4) we linearly interpolate between min and max so the
    output schema stays consistent. The standard library's ``quantiles(method=
    "inclusive")`` is used for n >= 4.
    """
    if not values:
        return {"min": None, "p5": None, "median": None, "p95": None, "max": None}
    s = sorted(values)
    n = len(s)
    if n == 1:
        v = round(s[0], 4)
        return {"min": v, "p5": v, "median": v, "p95": v, "max": v}
    if n < 4:
        def _lerp(lo: float, hi: float, t: float) -> float:
            return round(lo + (hi - lo) * t, 4)
        return {
            "min": round(s[0], 4),
            "p5": _lerp(s[0], s[-1], 0.05),
            "median": _lerp(s[0], s[-1], (n - 1) / 2 / (n - 1)),
            "p95": _lerp(s[0], s[-1], 0.95),
            "max": round(s[-1], 4),
        }
    qs = quantiles(s, n=20, method="inclusive")
    return {
        "min": round(s[0], 4),
        "p5": round(qs[0], 4),
        "median": round(qs[9], 4),
        "p95": round(qs[18], 4),
        "max": round(s[-1], 4),
    }


def _fmt_num(v: Any) -> str:
    if v is None:
        return "?"
    if isinstance(v, (int,)) or (isinstance(v, float) and v.is_integer()):
        return str(int(v))
    if isinstance(v, float):
        # Compact: use scientific notation for very large/small magnitudes;
        # plain decimals otherwise.
        absv = abs(v)
        if absv != 0 and (absv >= 1e5 or absv < 1e-3):
            return f"{v:.2e}"
        return f"{v:g}"
    return str(v)


def format_percentile_summary(stats: Optional[dict]) -> Optional[str]:
    """Render a percentiles() dict as a compact one-liner.

    Returns ``"min/p5/p50/p95/max: V/V/V/V/V"`` (or ``None`` when empty).
    """
    if not stats or stats.get("median") is None:
        return None
    parts = [
        _fmt_num(stats.get("min")),
        _fmt_num(stats.get("p5")),
        _fmt_num(stats.get("median")),
        _fmt_num(stats.get("p95")),
        _fmt_num(stats.get("max")),
    ]
    return "min/p5/p50/p95/max: " + "/".join(parts)


def summarize_charges(counter: Counter) -> Optional[dict]:
    """Reduce a ``{charge: count}`` counter to a 6-key summary dict.

    Result keys: ``min``, ``max``, ``median``, ``mode``, ``top`` (formatted
    string ``"+11 (18%)"``), ``n_unique``. ``None`` when the counter is empty.
    """
    if not counter:
        return None
    total = sum(counter.values())
    expanded: list[int] = []
    for c, cnt in sorted(counter.items()):
        expanded.extend([c] * cnt)
    median = expanded[len(expanded) // 2]
    mode_charge, mode_count = counter.most_common(1)[0]
    pct = mode_count / total * 100 if total else 0.0
    return {
        "min": int(min(counter)),
        "max": int(max(counter)),
        "median": int(median),
        "mode": int(mode_charge),
        "top": f"+{mode_charge} ({pct:.1f}%)",
        "n_unique": len(counter),
    }


def top_n_dict(counter: Counter, n: int) -> Optional[dict]:
    """Return ``{name: count}`` for the top-n entries; ``None`` if empty."""
    if not counter:
        return None
    return {name: cnt for name, cnt in counter.most_common(n)}
