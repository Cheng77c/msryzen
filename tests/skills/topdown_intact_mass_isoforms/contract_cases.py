"""Failing inputs for topdown-intact-mass-isoforms script contract checks."""

FAIL_CASES = {
    "topdown-intact-mass-isoforms/targeted_eic.py": [
        "--mzml",
        "/nonexistent/missing_sample.mzML",
        "--fasta",
        "/nonexistent/missing_db.fasta",
        "--genes",
        "GENA",
        "--out",
        "/tmp/contract_eic_out.tsv",
        "--summary",
        "/tmp/contract_eic_summary.tsv",
    ],
    "topdown-intact-mass-isoforms/proteoform_match.py": [
        "--fasta",
        "/nonexistent/missing_db.fasta",
        "--genes",
        "GENA",
        "--features",
        "/nonexistent/missing_features.tsv",
        "--out",
        "/tmp/contract_match_out.tsv",
        "--summary",
        "/tmp/contract_match_summary.tsv",
    ],
}
