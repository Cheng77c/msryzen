"""Windows / non-Linux open-fd resolution tests for service facts."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from topdown_agent.service import facts
from topdown_agent.service.claiming import claim_outputs
from topdown_agent.service.specs import TOOL_SPECS


def _simulate_win32_fd_real_path(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """On Linux, route facts._fd_path through win32 branch while resolving open fds."""
    seen_fds: list[int] = []
    if sys.platform.startswith("linux"):
        monkeypatch.setattr(facts.sys, "platform", "win32")

        def _fake_real_path(fd: int) -> Path:
            seen_fds.append(fd)
            return Path(os.readlink(f"/proc/self/fd/{fd}"))

        monkeypatch.setattr(facts._fd_platform, "fd_real_path", _fake_real_path)
    return seen_fds


def test_fd_path_uses_proc_self_fd_on_linux(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    sample = tmp_path / "sample.txt"
    sample.write_text("ok\n", encoding="utf-8")
    monkeypatch.setattr(facts.sys, "platform", "linux")
    with sample.open("rb") as fh:
        assert facts._fd_path(fh) == Path(f"/proc/self/fd/{fh.fileno()}")


def test_fd_path_uses_platform_fd_real_path_on_win32(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    sample = tmp_path / "sample.txt"
    sample.write_text("ok\n", encoding="utf-8")
    monkeypatch.setattr(facts.sys, "platform", "win32")
    monkeypatch.setattr(facts._fd_platform, "fd_real_path", lambda fd: Path(f"C:/resolved/{fd}"))
    with sample.open("rb") as fh:
        assert facts._fd_path(fh) == Path(f"C:/resolved/{fh.fileno()}")


def test_toppic_and_fasta_facts_succeed_under_win32_fd_resolution(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    seen_fds = _simulate_win32_fd_real_path(monkeypatch)
    header = "Data file name\tPrsm ID\tProtein accession\n"
    (tmp_path / "s_toppic_prsm.tsv").write_text(
        header + "s.msalign\t0\tP1\ns.msalign\t1\tP2\n", encoding="utf-8",
    )
    (tmp_path / "s_toppic_proteoform_single.tsv").write_text(
        header + "s.msalign\t0\tP1\n", encoding="utf-8",
    )
    fasta = tmp_path / "db.fasta"
    fasta.write_text(">sp|P1|A\nMPEPTIDE\n>rev_sp|P1|A\nEDITPEPM\n", encoding="utf-8")

    result = facts.compute_facts(
        TOOL_SPECS["toppic"],
        output_files=claim_outputs(TOOL_SPECS["toppic"], tmp_path),
        input_paths=(str(fasta),),
        params={"decoy_prefix": "rev_"},
    )
    assert result["facts_status"] == "ok"
    assert result["identifications"]["count"] == 2
    assert result["proteoforms"]["count"] == 1
    assert result["database"]["has_decoys"] is True
    if sys.platform.startswith("linux"):
        assert len(seen_fds) >= 3


def test_mzml_spectra_fact_succeeds_under_win32_fd_resolution(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    seen_fds = _simulate_win32_fd_real_path(monkeypatch)
    spec = '<spectrum index="{i}" id="scan={i}"><binaryDataArrayList/></spectrum>\n'
    body = (
        '<?xml version="1.0" encoding="utf-8"?>\n<indexedmzML>\n<mzML>\n<run>\n'
        '<spectrumList count="2">\n'
        + spec.format(i=0)
        + spec.format(i=1)
        + "</spectrumList>\n</run>\n</mzML>\n"
    ).encode()
    offsets = "".join(f'<offset idRef="scan={i}">{i}</offset>\n' for i in range(2))
    index = (
        f'<indexList count="2">\n<index name="spectrum">\n{offsets}</index>\n'
        '<index name="chromatogram">\n</index>\n</indexList>\n'
    ).encode()
    mzml = tmp_path / "s.mzML"
    mzml.write_bytes(body + index + f"<indexListOffset>{len(body)}</indexListOffset>\n</indexedmzML>\n".encode())

    result = facts.compute_facts(
        TOOL_SPECS["msconvert"],
        output_files=(str(mzml),),
        input_paths=(),
        params={},
    )
    assert result["facts_status"] == "ok"
    assert result["spectra"]["count"] == 2
    if sys.platform.startswith("linux"):
        assert len(seen_fds) >= 1
