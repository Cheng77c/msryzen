"""Windows / non-Linux open-fd path resolution tests for experimentalist execute_io."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from topdown_agent.runtime.experimentalist.stages import execute_io


def _simulate_win32_fd_real_path(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """On Linux, route execute_io._fd_path through win32 branch while resolving open fds."""
    seen_fds: list[int] = []
    if sys.platform.startswith("linux"):
        monkeypatch.setattr(execute_io.sys, "platform", "win32")

        def _fake_real_path(fd: int) -> Path:
            seen_fds.append(fd)
            return Path(os.readlink(f"/proc/self/fd/{fd}"))

        monkeypatch.setattr(execute_io._fd_platform, "fd_real_path", _fake_real_path)
    return seen_fds


def test_open_confined_fd_path_resolves_real_path_under_win32(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    seen_fds = _simulate_win32_fd_real_path(monkeypatch)
    target = tmp_path / "sample_ms2_toppic_proteoform.tsv"
    target.write_text("Data file name\tPrSM ID\n", encoding="utf-8")

    with execute_io.open_confined_fd_path(tmp_path, target.name, anchor=tmp_path) as fd_path:
        assert Path(fd_path).read_text(encoding="utf-8") == "Data file name\tPrSM ID\n"
    if sys.platform.startswith("linux"):
        assert len(seen_fds) == 1
        assert not fd_path.startswith("/proc/self/fd/")


def test_topfd_diagnostics_reads_msalign_and_feature_under_win32(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    seen_fds = _simulate_win32_fd_real_path(monkeypatch)
    msalign = tmp_path / "sample_ms2.msalign"
    msalign.write_text(
        "#Number of MS/MS scans: 1\n"
        "BEGIN IONS\nSPECTRUM_ID=1\nID=1\n100.5\t50.0\n200.5\t60.0\nEND IONS\n",
        encoding="utf-8",
    )
    (tmp_path / "sample_ms2.feature").write_text(
        "Spectrum_ID\tFraction_ID\tIntensity\n1\t0\t1000\n",
        encoding="utf-8",
    )

    diag = execute_io._topfd_diagnostics(msalign, roots=(tmp_path,))
    assert diag["median_peaks_per_spectrum"] == 2.0
    if sys.platform.startswith("linux"):
        assert len(seen_fds) >= 2
