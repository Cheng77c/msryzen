"""mzml_integrity names the spectra whose binary arrays cannot be decoded."""
from __future__ import annotations

import base64
import struct
import zlib
from pathlib import Path

from topdown_agent.runtime import mzml_integrity


def _array(values: list[float], *, corrupt: bool = False) -> str:
    packed = zlib.compress(struct.pack(f"<{len(values)}d", *values))
    if corrupt:  # flip a byte inside the deflate stream: "incorrect data check"
        packed = packed[:-3] + bytes([packed[-3] ^ 0xFF]) + packed[-2:]
    return base64.b64encode(packed).decode()


def write_mzml(path: Path, *, bad_spectrum: int | None, n: int = 3) -> None:
    spectra = []
    for i in range(n):
        spectra.append(
            f'<spectrum index="{i}" id="scan={i + 1}">\n'
            '<binaryDataArray>\n<cvParam name="zlib compression"/>\n'
            f"<binary>{_array([100.0 + i, 200.0], corrupt=(i == bad_spectrum))}</binary>\n"
            "</binaryDataArray>\n</spectrum>\n")
    path.write_text("<mzML><run><spectrumList>\n" + "".join(spectra)
                    + "</spectrumList></run></mzML>\n")


def test_a_damaged_array_is_found_and_located(tmp_path: Path) -> None:
    f = tmp_path / "run.mzML"
    write_mzml(f, bad_spectrum=1)
    report = mzml_integrity.scan(f)
    assert (report.arrays, report.bad, report.first_bad_spectrum) == (3, 1, 1)
    assert "run.mzML: 1 of 3" in report.describe() and "spectrum index 1" in report.describe()


def test_an_intact_file_is_not_reported(tmp_path: Path) -> None:
    f = tmp_path / "ok.mzML"
    write_mzml(f, bad_spectrum=None)
    assert mzml_integrity.damaged_inputs([str(f), str(tmp_path / "db.fasta")]) == []


def test_check_inputs_finds_damage_late_in_a_file_and_names_what_it_could_not_finish(
        tmp_path: Path) -> None:
    """cai2019 goal run: 21 inputs scanned by threads, the damaged spectrum in
    the second half of a large export was never reached and nothing was said."""
    late = tmp_path / "late.mzML"
    write_mzml(late, bad_spectrum=1990, n=2000)
    ok = tmp_path / "ok.mzML"
    write_mzml(ok, bad_spectrum=None, n=2000)
    damaged, unfinished = mzml_integrity.check_inputs(
        [str(late), str(ok), str(tmp_path / "db.fasta")], workers=2)
    assert [Path(r.path).name for r in damaged] == ["late.mzML"]
    assert damaged[0].first_bad_spectrum == 1990 and unfinished == []
    # with no time to finish, the file is reported as unchecked, not as intact
    damaged, unfinished = mzml_integrity.check_inputs([str(ok)], max_seconds=0.0, workers=1)
    assert damaged == [] and [Path(r.path).name for r in unfinished] == ["ok.mzML"]



def test_a_file_still_queued_at_the_deadline_is_not_given_time_of_its_own(
        tmp_path: Path) -> None:
    """The limit is one wall-clock deadline for the whole check: 21 files on 8
    workers used to get 600 s each, per wave."""
    import time

    ok = tmp_path / "ok.mzML"
    write_mzml(ok, bad_spectrum=None, n=50)
    report = mzml_integrity._scan_one((str(ok), time.time() - 1))
    assert report.arrays == 0 and not report.complete
    report = mzml_integrity._scan_one((str(ok), time.time() + 60))
    assert report.complete and report.arrays > 0
