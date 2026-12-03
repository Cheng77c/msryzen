"""Failing inputs for ms-parameter-diagnosis script contract checks."""

FAIL_CASES = {
    "ms-parameter-diagnosis/diagnose_ms_acquisition.py": [
        "--mzml",
        "/nonexistent/missing_sample.mzML",
    ],
}
