# Reference: numpy 1.26+, pandas 2.2+, scipy 1.12+, statsmodels 0.14+ | Verify API if version differs
# Differential protein abundance: log2 transform, median normalization, Welch's t-test, BH correction.
# Welch + BH has NO variance moderation -- only appropriate at large n (>10/group). At n=3-5 use limma/DEqMS.
import argparse
import os
import subprocess
import sys
import tempfile
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _scriptkit.envelope import OutPathError, emit_error, emit_ok, resolve_out_dir

MIN_OBS_PER_GROUP = 2  # need >=2 non-missing values per group for a two-sample t with a variance estimate
LIMMA_SCRIPT = Path(__file__).resolve().with_name("limma_analysis.R")
DEFAULT_OUT_DIR = Path(tempfile.gettempdir()) / "bio-proteomics-differential-abundance"
FDR_THRESHOLD = 0.05


def preprocess(intensities):
    log2_data = np.log2(intensities.replace(0, np.nan))  # zeros are undetected -> NaN to avoid -inf
    sample_medians = log2_data.median(axis=0)
    return log2_data - sample_medians + sample_medians.median()  # center every sample on the global median


def differential_abundance(
    normalized: pd.DataFrame,
    case_cols: list[str],
    ctrl_cols: list[str],
    min_obs: int = MIN_OBS_PER_GROUP,
) -> pd.DataFrame:
    """Test each eligible log2 intensity row using Welch's test and BH correction."""
    rows = []
    for protein in normalized.index:
        case, ctrl = normalized.loc[protein, case_cols].dropna(), normalized.loc[protein, ctrl_cols].dropna()
        if len(case) >= min_obs and len(ctrl) >= min_obs:
            _, pval = stats.ttest_ind(case, ctrl, equal_var=False)  # Welch; scipy defaults to Student's True
            rows.append({'protein': protein, 'log2fc': case.mean() - ctrl.mean(), 'pvalue': pval})
    df = pd.DataFrame(rows, columns=["protein", "log2fc", "pvalue"])
    tested = df["pvalue"].notna()
    df["padj"] = np.nan
    if tested.any():
        df.loc[tested, "padj"] = multipletests(df.loc[tested, "pvalue"], method="fdr_bh")[1]
    df["significant"] = df["padj"] < FDR_THRESHOLD
    return df


def simulate_matrix(n_proteins=400, n_true=40, n_per_group=12, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(20, 0.4, size=(n_proteins, 2 * n_per_group))  # 0.4 log2 within-group spread (clean demo)
    base[:n_true, n_per_group:] += 1.5  # true up-regulation in case (1.5 log2 ~ 2.8-fold)
    cols = [f'ctrl_{i}' for i in range(n_per_group)] + [f'case_{i}' for i in range(n_per_group)]
    proteins = [f'P{i:04d}' for i in range(n_proteins)]
    return pd.DataFrame(2 ** base, index=proteins, columns=cols)


def _column_list(value: str) -> list[str]:
    columns = [column.strip() for column in value.split(",")]
    if "" in columns or len(set(columns)) != len(columns):
        raise argparse.ArgumentTypeError("use comma-separated, distinct sample column names")
    return columns


def _load_matrix(path: Path) -> pd.DataFrame:
    separator = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    matrix = pd.read_csv(path, index_col=0, dtype={0: str}, sep=separator)
    if not matrix.index.is_unique or matrix.index.hasnans:
        raise ValueError("The first column must contain distinct protein identifiers.")
    return matrix


def _limma_results(matrix: pd.DataFrame, control_count: int) -> pd.DataFrame:
    result = subprocess.run(
        ["Rscript", "--vanilla", str(LIMMA_SCRIPT), "--fit-matrix", str(control_count)],
        input=np.log2(matrix).to_csv(index=False, header=False, na_rep="NA"),
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    result.check_returncode()
    table = pd.read_csv(StringIO(result.stdout)).rename(
        columns={"logFC": "log2fc", "P.Value": "pvalue", "adj.P.Val": "padj"}
    )
    table.insert(0, "protein", matrix.index.take(table.pop("protein_row") - 1))
    table["significant"] = table["padj"] < FDR_THRESHOLD
    return table


def _write_results(results: pd.DataFrame, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        pending = Path(staging) / output.name
        results.to_csv(pending, sep="\t", index=False)
        pending.replace(output)


def _run_analysis(args: argparse.Namespace, matrix: pd.DataFrame, *, limma: bool) -> int:
    columns = args.ctrl_cols + args.case_cols
    missing = [column for column in columns if column not in matrix]
    if missing:
        return emit_error(
            "COLUMN_NOT_FOUND", f"Sample columns absent from the matrix: {', '.join(missing)}.",
            "Pass the exact sample column names.",
        )
    values = matrix[columns].apply(pd.to_numeric).replace(0, np.nan)
    if (values < 0).any().any() or np.isinf(values).any().any():
        raise ValueError("Sample columns must contain nonnegative finite intensities or missing values.")
    eligible = (
        values[args.ctrl_cols].count(axis=1).ge(args.min_obs)
        & values[args.case_cols].count(axis=1).ge(args.min_obs)
    )
    if not eligible.any():
        return emit_error(
            "TOO_FEW_OBSERVATIONS", f"No row has at least {args.min_obs} observations in both groups.",
            "Check the selected groups and the number of observed intensities per row.",
        )
    if limma:
        try:
            results = _limma_results(values.loc[eligible], len(args.ctrl_cols))
        except subprocess.CalledProcessError:
            return emit_error("PADJ_INVALID", "limma could not produce adjusted p-values.", "Check the fitted matrix.")
    else:
        results = differential_abundance(preprocess(values), args.case_cols, args.ctrl_cols, args.min_obs)
    results = results.loc[results["pvalue"].notna()]
    adjusted = results["padj"].dropna()
    if adjusted.empty or adjusted.eq(results.loc[adjusted.index, "pvalue"]).all():
        return emit_error(
            "PADJ_INVALID", "Adjusted p-values are missing or identical to the raw p-values.",
            "Check estimability and BH correction across the full set of tested rows.",
        )
    try:
        allowed_tmp = (Path(tempfile.gettempdir()).resolve(), *(() if os.name == "nt" else (Path("/tmp").resolve(),)))
        if args.out_dir.is_absolute() and not any(args.out_dir.resolve().is_relative_to(r) for r in allowed_tmp):
            raise OutPathError("Use a path relative to the workspace or under the temp directory.")
        out_dir = resolve_out_dir(args.out_dir)
    except OutPathError as exc:
        return emit_error("OUT_PATH_OUTSIDE_WORKSPACE", str(exc), "Choose a workspace-relative path or a path in /tmp.")
    output = out_dir / ("limma_abundance.tsv" if limma else "differential_abundance.tsv")
    if output == args.matrix.resolve():
        raise ValueError("Use an output directory distinct from the input matrix location.")
    _write_results(results, output)
    return emit_ok({
        "tested": len(results), "significant": int(results["significant"].sum()), "results_path": str(output),
    })


def _main(argv: list[str], *, limma: bool = False) -> int:
    parser = argparse.ArgumentParser(
        prog="Rscript limma_analysis.R" if limma else None,
        description="Test differential abundance from a CSV or TSV with protein IDs in the first column.",
        allow_abbrev=False,
    )
    parser.add_argument("--matrix", required=True, type=Path, help="Raw intensity matrix. Zeros are missing values.")
    parser.add_argument("--case-cols", required=True, type=_column_list, help="Comma-separated case sample columns.")
    parser.add_argument("--ctrl-cols", required=True, type=_column_list, help="Comma-separated control sample columns.")
    parser.add_argument("--min-obs", type=int, default=MIN_OBS_PER_GROUP, help="Minimum observed values per group.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Directory for the results TSV.")
    args = parser.parse_args(argv)
    if set(args.case_cols) & set(args.ctrl_cols):
        parser.error("case and control sample columns must be distinct")
    if args.min_obs < MIN_OBS_PER_GROUP:
        parser.error(f"--min-obs must be at least {MIN_OBS_PER_GROUP}")
    try:
        matrix = _load_matrix(args.matrix)
        return _run_analysis(args, matrix, limma=limma)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


def _demo() -> None:
    intensities = simulate_matrix()
    ctrl_cols = [c for c in intensities.columns if c.startswith('ctrl')]
    case_cols = [c for c in intensities.columns if c.startswith('case')]

    normalized = preprocess(intensities)
    results = differential_abundance(normalized, case_cols, ctrl_cols)

    n_sig = int(results['significant'].sum())
    print(f'Tested: {len(results)}, Significant (padj<0.05): {n_sig}')
    print(results.sort_values('padj').head().to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        _demo()
    elif sys.argv[1] == "--limma":
        sys.exit(_main(sys.argv[2:], limma=True))
    else:
        sys.exit(_main(sys.argv[1:]))
