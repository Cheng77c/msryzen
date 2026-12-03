"""Runs converted into separate per-file directories (one convert node per raw):
the tools that name ONE spectra directory must still find every run.

ptmshepherd is covered in test_ptmshepherd.py; msbooster here. crystalc keeps its
one-mzML-per-run rule (validate_inputs) and is not changed. ionquant is not affected (it emits one --specdir per distinct directory).
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS, _gather_spectra_dir

_TOOLS = Path("/opt/fragpipe-tools/fragpipe-24.0/tools")
_HAVE_JAVA = bool(shutil.which("java"))
_FRAGGER = Path(__file__).resolve().parents[1] / "data" / "micro" / "bu-dda" / "fragger.params"


def _defaults(spec, overrides: dict | None = None) -> dict:
    base = {n: pd.default for n, pd in spec.param_defs.items() if pd.default is not None}
    base.update(overrides or {})
    return base


def _mzmls(tmp_path: Path, names: list[str]) -> list[Path]:
    out = []
    for i, n in enumerate(names):
        d = tmp_path / f"convert__{i}"; d.mkdir()
        mz = d / f"{n}.mzML"; mz.write_text("<mzML/>")
        out.append(mz)
    return out


def _value(path: Path, key: str) -> Path:
    line = next(l for l in path.read_text().splitlines() if l.startswith(key))
    return Path(line.split("=", 1)[1].strip())


NAMES = ["run_20%_#1", "run_20%_#2"]


class TestMsbooster:
    def _inputs(self, tmp_path):
        mzs = _mzmls(tmp_path, NAMES)
        pin = tmp_path / f"{NAMES[1]}.pin"
        pin.write_text(
            "SpecId\tLabel\tScanNr\tExpMass\tretentiontime\tdelta_RT_loess\tlog10_evalue\thyperscore\tnextscore\tcharge_2\tPeptide\tProteins\n"
            f"{NAMES[1]}.00001.00001.2\t1\t1\t900.0\t0.17\t0\t-1\t20\t10\t1\tK.PEPTIDEK.A\tp1\n")
        frag = tmp_path / "fragger.params"; shutil.copy(_FRAGGER, frag)
        return pin, frag, mzs

    def test_mzml_directory_holds_every_run(self, tmp_path: Path) -> None:
        pin, frag, mzs = self._inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        TOOL_SPECS["msbooster"].build_command(_defaults(TOOL_SPECS["msbooster"]), (pin, *mzs, frag), out)
        d = _value(out / "msbooster_params.txt", "mzmlDirectory")
        assert {p.name for p in d.iterdir()} >= {m.name for m in mzs}

    @pytest.mark.skipif(not _HAVE_JAVA or not (_TOOLS / "MSBooster-1.4.14.jar").exists(),
                        reason="needs java and the FragPipe 24 MSBooster jar")
    def test_real_jar_locates_the_second_run(self, tmp_path: Path) -> None:
        pin, frag, mzs = self._inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["msbooster"].build_command(_defaults(TOOL_SPECS["msbooster"], {"ram_gb": 1}), (pin, *mzs,
                                                                                                        frag), out)
        r = subprocess.run(cmd, cwd=out, capture_output=True, text=True, timeout=120)
        text = r.stdout + r.stderr
        assert "No matching mzml" not in text, text[:800]
        assert "RunHeaderParsingException" in text or "umich.ms.fileio" in text, text[:800]


class TestIonquantUnaffected:
    def test_one_specdir_per_distinct_directory(self, tmp_path: Path) -> None:
        mzs = _mzmls(tmp_path, NAMES)
        psm = tmp_path / "report"; psm.mkdir()
        (psm / "psm.tsv").write_text("h\n")
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["ionquant"].build_command(_defaults(TOOL_SPECS["ionquant"]), (psm / "psm.tsv", *mzs), out)
        dirs = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--specdir"]
        assert dirs == [str(m.parent) for m in mzs]


# ---- _gather_spectra_dir: identity and failure rules ----

def _two_dirs(tmp_path: Path, a: str, b: str) -> list[Path]:
    out = []
    for i, n in enumerate((a, b)):
        d = tmp_path / f"d{i}"; d.mkdir()
        f = d / n; f.write_text(f"run{i}")
        out.append(f)
    return out


class TestGatherIdentity:
    def test_case_differing_names_always_collide(self, tmp_path) -> None:
        fs = _two_dirs(tmp_path, "A.mzML", "a.mzML")
        with pytest.raises(InputError, match="share the name"):
            _gather_spectra_dir(fs, tmp_path / "out", "t")

    def test_unicode_nfc_and_nfd_names_always_collide(self, tmp_path) -> None:
        fs = _two_dirs(tmp_path, "\u00e9.mzML", "e\u0301.mzML")
        with pytest.raises(InputError, match="share the name"):
            _gather_spectra_dir(fs, tmp_path / "out", "t")

    def test_same_file_reached_by_two_paths_is_not_foreign(self, tmp_path) -> None:
        import os
        d0 = tmp_path / "d0"; d0.mkdir(); d1 = tmp_path / "d1"; d1.mkdir()
        (d0 / "r.mzML").write_text("x")
        os.link(d0 / "r.mzML", d1 / "r.mzML")                       # hard link = same file
        (tmp_path / "out").mkdir()
        d = _gather_spectra_dir([d0 / "r.mzML", d1 / "r.mzML"], tmp_path / "out", "t")
        assert [p.name for p in d.iterdir() if p.name != ".run"] == ["r.mzML"]

    def test_failed_copy_fallback_leaves_no_partial_file_and_says_why(self, tmp_path, monkeypatch) -> None:
        import os

        fs = _two_dirs(tmp_path, "a.mzML", "b.mzML")
        out = tmp_path / "out"; out.mkdir()
        monkeypatch.setattr(os, "link", lambda *a, **k: (_ for _ in ()).throw(OSError("no links")))
        def bad_copy(src, dst, **k):
            Path(dst).write_text("par")
            raise OSError(28, "No space left on device")
        from topdown_agent.service import staging
        monkeypatch.setattr(staging, "copy_file", bad_copy)
        from topdown_agent.service.staging import StagingNoSpace  # not wrapped: the run reports STAGING_NO_SPACE
        with pytest.raises(StagingNoSpace):
            _gather_spectra_dir(fs, out, "t")
        assert list((out / "spectra").iterdir()) == []
