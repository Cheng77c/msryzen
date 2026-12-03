"""Check grouped statistical assumptions from a CSV or TSV table."""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_SKILLS_ROOT = str(Path(__file__).resolve().parents[2])
if _SKILLS_ROOT not in sys.path:
    sys.path.insert(0, _SKILLS_ROOT)
_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from _scriptkit.envelope import emit_error, emit_ok
from assumption_checks import check_homogeneity_of_variance, check_normality_per_group, detect_outliers


def _finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def _check(table: pd.DataFrame, value_col: str, group_col: str, alpha: float) -> dict:
    normality = check_normality_per_group(table, value_col, group_col, alpha=alpha, plot=False)
    normality = normality.rename(columns={"Group": "group", "N": "n", "W": "statistic", "p-value": "p_value"})
    normality["is_normal"] = normality.pop("Normal").eq("Yes")
    with np.errstate(divide="ignore", invalid="ignore"):
        variance = check_homogeneity_of_variance(table, value_col, group_col, alpha=alpha, plot=False)
    homogeneity = {key: _finite_or_none(variance[key]) for key in ("statistic", "p_value", "variance_ratio")}
    homogeneity["is_homogeneous"] = bool(variance["is_homogeneous"]) if homogeneity["p_value"] is not None else None
    outliers = detect_outliers(table[value_col], plot=False)

    if not normality["is_normal"].all():
        recommendation = "nonparametric"
    elif homogeneity["is_homogeneous"] is None:
        recommendation = None
    else:
        recommendation = "parametric" if homogeneity["is_homogeneous"] else "welch"
    return {
        "normality": normality.to_dict(orient="records"),
        "homogeneity": homogeneity,
        "outliers": {
            "n_outliers": outliers["n_outliers"],
            "outlier_indices": table.index[outliers["outlier_indices"]].tolist(),
            "outlier_values": outliers["outlier_values"].tolist(),
        },
        "recommendation": recommendation,
    }


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--table", type=Path, required=True, help="Input table (.csv or .tsv).")
    parser.add_argument("--value-col", required=True, help="Numeric observation column.")
    parser.add_argument("--group-col", required=True, help="Group label column.")
    parser.add_argument("--alpha", type=float, default=0.05, help="Significance level (default: 0.05).")
    args = parser.parse_args()
    if not 0 < args.alpha < 1:
        parser.error("--alpha must be between 0 and 1")
    if args.value_col == args.group_col:
        parser.error("--value-col and --group-col must name different columns")
    try:
        table = pd.read_csv(args.table, sep="\t" if args.table.suffix.lower() in {".tsv", ".txt"} else ",")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    missing = [column for column in (args.value_col, args.group_col) if column not in table]
    if missing:
        return emit_error(
            "COLUMN_NOT_FOUND", f"Columns absent from the table: {', '.join(missing)}.",
            "Pass the exact value and group column names.",
        )
    try:
        table[args.value_col] = table[args.value_col].astype(float).replace([np.inf, -np.inf], np.nan)
    except ValueError:
        parser.error("--value-col must contain numbers or missing values")
    counts = table.groupby(args.group_col)[args.value_col].count()
    if len(counts) < 2 or (counts < 3).any():
        return emit_error(
            "TOO_FEW_OBSERVATIONS", "Need at least two groups with at least three finite values each.",
            "Supply more observations for the groups, or choose another analysis.",
        )
    table = table.dropna(subset=[args.value_col, args.group_col])
    return emit_ok(_check(table, args.value_col, args.group_col, args.alpha))


if __name__ == "__main__":
    sys.exit(_main())
