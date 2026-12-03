"""Failing arguments for result analysis skill CLIs."""

FAIL_CASES = {
    "result-analysis/compare_results.py": [
        "--a", "absent.tsv", "--b", "absent.tsv",
        "--key-col", "Scan", "--protein-col", "Protein", "--mass-col", "Mass", "--mass-tol-da", "0.5",
    ],
    "result-analysis/fdr_count.py": ["inspect", "absent.tsv"],
    "result-analysis/metrics_table.py": ["--run-dir", "absent"],
}
