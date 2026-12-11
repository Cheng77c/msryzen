"""Tests for the DIA-NN pack skill batch script (diann_analysis.sh)."""
from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

from tests.skills.conftest import REPO_ROOT

SCRIPT = REPO_ROOT / "packs" / "diann" / "1.8.2-beta8" / "skills" / "diann" / "scripts" / "diann_analysis.sh"


def test_diann_analysis_shell_syntax_is_valid() -> None:
    proc = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_diann_analysis_passes_expected_directdia_flags(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    args_log = tmp_path / "argv.txt"
    stub = bin_dir / "diann"
    stub.write_text(f"#!/bin/bash\nprintf '%s\\n' \"$@\" > {str(args_log)!r}\n", encoding="utf-8")
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)

    (tmp_path / "sample1.mzML").write_text("", encoding="utf-8")
    (tmp_path / "sample2.mzML").write_text("", encoding="utf-8")

    env = {"PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}", "HOME": str(tmp_path)}
    proc = subprocess.run(["bash", str(SCRIPT)], cwd=tmp_path, env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    argv = args_log.read_text(encoding="utf-8").splitlines()
    assert "--f" in argv and "sample1.mzML" in argv and "sample2.mzML" in argv
    for flag in ("--fasta-search", "--gen-spec-lib", "--predictor", "--matrices", "--reanalyse", "--smart-profiling"):
        assert flag in argv
    assert argv[argv.index("--qvalue") + 1] == "0.01"
    assert (tmp_path / "diann_out").is_dir()
