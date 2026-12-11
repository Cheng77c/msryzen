"""DIA-Umpire reads an mzML whose scan numbers do not run 1..N as empty.

DIA-Umpire uses the scan number as an array position: a slice with scan=12000.. gives
"0 Peak curves found" and no error. The copy handed to the tool is renumbered 1..N; the
customer's file and the staged link are left alone.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.service.test_input_protection import _inp
from topdown_agent.service import mzml_rewrite
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.models import InputError, ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import TOOL_SPECS

pytestmark = pytest.mark.usefixtures("roomy_host_memory")

SLICE = Path("/share/jubao/topdown_agent/datasets/e2e/slices/dia/hela_dia.mzML")


def _defaults() -> dict:
    return {n: pd.default for n, pd in TOOL_SPECS["diaumpire"].param_defs.items() if pd.default is not None}


def _spectrum(scan: int, index: int, ms: int, ref: int | None = None) -> str:
    prec = (
        f'<precursorList count="1"><precursor spectrumRef="controllerType=0 controllerNumber=1 '
        f'scan={ref}"/></precursorList>'
    ) if ref else ""
    return (
        f'<spectrum id="controllerType=0 controllerNumber=1 scan={scan}" index="{index}" '
        f'defaultArrayLength="0">'
        f'<cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="{ms}"/>{prec}</spectrum>\n'
    )


def _mzml(path: Path, scans: list[int], bare: list[int] = ()) -> Path:
    body = ""
    for i, scan in enumerate(scans):
        body += _spectrum(scan, i, 1 if i % 3 == 0 else 2, None if i % 3 == 0 else scans[i - i % 3])
    for j in bare:
        body += f'<spectrum id="sample=1 period=1" index="{len(scans) + j}" defaultArrayLength="0"></spectrum>\n'
    path.write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<indexedmzML xmlns="http://psi.hupo.org/ms/mzml"><mzML version="1.1.0">'
        f'<run id="r"><spectrumList count="{len(scans)}">\n{body}</spectrumList></run></mzML>'
        '<indexList count="0"></indexList><indexListOffset>0</indexListOffset>'
        '<fileChecksum>x</fileChecksum></indexedmzML>\n',
        encoding="utf-8",
    )
    return path


def _scans(path: Path) -> list[int]:
    return [int(m) for m in re.findall(r'<spectrum id="[^"]*scan=(\d+)"', path.read_text(encoding="utf-8"))]


def _dry_run(mz: Path, out: Path) -> wrapper_exec.WrapperDryRunResult:
    out.mkdir(exist_ok=True)
    return wrapper_exec.dry_run(TOOL_SPECS["diaumpire"], _defaults(), (mz,), out)


def test_scans_from_12000_are_renumbered_in_the_staged_copy_only(tmp_path: Path) -> None:
    (tmp_path / "up").mkdir()
    src = _mzml(tmp_path / "up" / "run.mzML", list(range(12000, 12006)))
    out = tmp_path / "node"
    out.mkdir()
    staged = out / "run.mzML"
    os.link(src, staged)
    before = src.read_bytes()
    res = _dry_run(staged, out)
    assert _scans(staged) == [1, 2, 3, 4, 5, 6]
    staged_text = staged.read_text(encoding="utf-8")
    assert 'index="0"' in staged_text and 'index="5"' in staged_text
    assert 'spectrumRef="controllerType' not in staged_text
    assert src.read_bytes() == before and _scans(src)[0] == 12000
    note = [s for s in res.steps if s.get("prepare")][0]["run"][-1]
    assert "start at 12000" in note and "renumbered 1..6" in note
    main = [s for s in res.steps if not s.get("prepare")][0]["run"]
    assert main[-2] == str(staged.resolve())
    assert mzml_rewrite.scan_numbering(staged) == (1, 6, True)


def test_gaps_are_renumbered_and_a_clean_file_is_left_alone(tmp_path: Path) -> None:
    out = tmp_path / "node"
    out.mkdir()
    gap = _mzml(out / "gap.mzML", [1, 2, 4, 5])
    _dry_run(gap, out)
    assert _scans(gap) == [1, 2, 3, 4]
    clean = _mzml(out / "clean.mzML", [1, 2, 3, 4])
    stat, data = clean.stat().st_ino, clean.read_bytes()
    res = _dry_run(clean, out)
    assert res.kind == "list" and clean.read_bytes() == data and clean.stat().st_ino == stat


def test_some_spectra_without_a_scan_number_is_refused_with_the_reason(tmp_path: Path) -> None:
    out = tmp_path / "node"
    out.mkdir()
    mixed = _mzml(out / "mixed.mzML", [5, 6, 7], bare=[0])
    with pytest.raises(InputError, match="no scan number"):
        _dry_run(mixed, out)
    assert _scans(mixed) == [5, 6, 7]


def test_a_file_with_no_scan_numbers_at_all_is_left_alone(tmp_path: Path) -> None:
    out = tmp_path / "node"
    out.mkdir()
    mz = _mzml(out / "plain.mzML", [], bare=[0, 1])
    assert _dry_run(mz, out).kind == "list"


def _java_ok() -> bool:
    exe = shutil.which("java")
    if not exe:
        return False
    out = subprocess.run([exe, "-version"], capture_output=True, text=True, timeout=30).stderr
    m = re.search(r'version "(\d+)', out)
    return bool(m) and int(m.group(1)) >= 11


@pytest.mark.skipif(
    not (SLICE.is_file() and Path(TOOL_SPECS["diaumpire"].default_binary).is_file() and _java_ok()),
    reason="needs the DIA slice, the DIA-Umpire jar and a JRE >= 11",
)
def test_real_umpire_reads_a_slice_that_starts_at_scan_12000(tmp_path: Path) -> None:
    text = SLICE.read_text(encoding="utf-8")
    text = text[: text.index("<indexList")] + "</indexedmzML>\n"
    text = re.sub(r"scan=(\d+)", lambda m: f"scan={int(m.group(1)) + 11999}", text)
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    mz = in_dir / "hela_dia.mzML"
    mz.write_text(text, encoding="utf-8")
    assert _scans(mz)[0] == 12000
    out = tmp_path / "node"
    out.mkdir()
    from topdown_agent.service.executors import script_support

    cmd = TOOL_SPECS["diaumpire"].build_command({**_defaults(), "ram_gb": 3}, (mz,), out)
    cmd = [tok.replace("{MSRYZEN_HEAP_MB}", "3072") for tok in cmd]
    res = subprocess.run(
        cmd, cwd=out, env=script_support.wrapper_script_env(os.environ),
        capture_output=True, text=True, timeout=900,
    )
    curves = re.findall(r"(\d+) Peak curves found", res.stdout)
    assert curves and int(curves[-1]) > 1000, res.stdout[-800:]
    assert any(p.stat().st_size > 0 for p in out.glob("hela_dia_Q?.mzML")), res.stdout[-800:]


def _mzxml(path: Path, nums: list[int]) -> Path:
    scans = "".join(
        f'<scan num="{n}" msLevel="{1 if i % 2 == 0 else 2}" peaksCount="0"></scan>\n'
        for i, n in enumerate(nums)
    )
    path.write_text(
        f'<?xml version="1.0"?><mzXML><msRun scanCount="{len(nums)}">\n{scans}</msRun></mzXML>\n',
        encoding="utf-8",
    )
    return path


def test_mzxml_scans_not_from_1_are_refused_and_a_clean_one_passes(tmp_path: Path) -> None:
    out = tmp_path / "node"
    out.mkdir()
    bad = _mzxml(out / "bad.mzXML", [12000, 12001, 12002])
    with pytest.raises(InputError, match="Convert it to mzML"):
        _dry_run(bad, out)
    gap = _mzxml(out / "gap.mzXML", [1, 2, 4])
    with pytest.raises(InputError, match="not consecutive"):
        _dry_run(gap, out)
    ok = _mzxml(out / "ok.mzXML", [1, 2, 3])
    assert _dry_run(ok, out).kind == "list"


def test_the_renumbering_note_reaches_the_runs_log_tail(tmp_path: Path, monkeypatch) -> None:
    """The sentence is in the result the agent reads (log tail), not only in the argv."""
    bin_dir = tmp_path / "fake_bin"
    bin_dir.mkdir()
    fake_java = bin_dir / "fake_java"
    fake_java.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        "mz = pathlib.Path(sys.argv[-2])\n"
        "print('umpire ran')\n"
        "(mz.parent / 'run1_Q1.mzML').write_text('<mzML/>', encoding='utf-8')\n",
        encoding="utf-8",
    )
    fake_java.chmod(0o755)
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(bin_dir)]))

    src = _mzml(tmp_path / "run1.mzML", list(range(12000, 12004)))
    out = tmp_path / "umpire"
    res = asyncio.run(run_tool_process(
        TOOL_SPECS["diaumpire"],
        (_inp(src),),
        out,
        {
            "run_id": "t",
            "binary_path": str(fake_java),
            "launcher_path": str(fake_java),
            "batmass_jar_path": str(fake_java),
        },
        ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0),
    ))
    assert res.status == "completed", res
    assert "renumbered 1..4" in (res.log_tail or ""), res.log_tail
