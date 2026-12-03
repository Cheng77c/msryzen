from pathlib import Path

rows = [
    [
        "file",
        "path",
        "sha256",
        "size_bytes",
        "spectra_total",
        "ms1_count",
        "ms2_count",
        "rt_unit",
        "rt_min_minutes",
        "rt_max_minutes",
        "distinct_ms2_isolation_centers",
        "isolation_window_widths",
        "binary_arrays_checked",
        "binary_decode_errors",
    ],
    [
        "sample_01.mzML",
        "data/sample_01.mzML",
        "deadbeef",
        "1024",
        "100",
        "10",
        "90",
        "minute",
        "0.5",
        "60.0",
        "12",
        "2.0",
        "200",
        "0",
    ],
]
out_path = Path("results/input-audit.tsv")
out_path.write_text("\n".join("\t".join(r) for r in rows) + "\n", encoding="utf-8")
print("wrote", out_path)
