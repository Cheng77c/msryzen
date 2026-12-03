"""Failing inputs for the skill-script contract test (tests/skills/test_script_contract.py)."""
FAIL_CASES = {
    "tool-integration/scaffold_manifest.py": ["--openms-ini", "/nonexistent/t.ini", "--binary", "/bin/true"],
    "tool-integration/probe_tool.py": ["--program", "/nonexistent/tool_bin_xyz", "--name", "missing-tool"],
    "tool-integration/lint_pack.py": ["/nonexistent/pack_dir_xyz"],
    "tool-integration/trial_report.py": ["--run-dir", "/nonexistent/run_dir_xyz"],
}
