"""Optional real Wine check using the repository's small spectra fixture."""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from topdown_agent.service import toolsandbox
from topdown_agent.service.specs import TOOL_SPECS


@pytest.mark.integration
def test_real_wine_tool_has_a_private_display_and_generates_pbf(tmp_path: Path, monkeypatch):
    wine = os.environ.get("TOPDOWN_TEST_WINE_DISTRIB")
    tool = Path("/opt/InformedProteomics/MSPathFinderT.exe")
    if not wine or not Path(wine).is_file() or not tool.is_file():
        pytest.skip("set TOPDOWN_TEST_WINE_DISTRIB to the original Wine entry")
    if not all(shutil.which(p) for p in ("bwrap", "Xvfb")):
        pytest.skip("needs bubblewrap and Xvfb")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.setenv("WINEPREFIX", "/root/.wine")
    out = tmp_path / "out"
    out.mkdir()
    fixture = Path(__file__).resolve().parents[1] / "data" / "micro" / "td"
    spectra = out / "sample.mzML"
    fasta = out / "sample.fasta"
    shutil.copyfile(fixture / "st_1.mzML", spectra)
    shutil.copyfile(fixture / "uniprot-st-300.fasta", fasta)
    cmd = TOOL_SPECS["mspathfindert"].build_command(
        {"binary_path": str(tool), "launcher_path": wine, "threads": 1},
        (spectra, fasta), out,
    )
    # Capture the display actually seen by the program in the same sandbox.
    probe = ('d=${DISPLAY#:}; d=${d%%.*}; '
             'printf "TEST_DISPLAY=%s\\n" "${DISPLAY:-absent}"; '
             'if [ -n "$d" ] && [ -S "/tmp/.X11-unix/X$d" ]; then '
             'echo TEST_SOCKET=yes; else echo TEST_SOCKET=no; fi; exec "$@"')
    argv = toolsandbox.build_argv(["/bin/sh", "-c", probe, "sh", *cmd],
                                  output_root=out, binary=str(tool), wine=True)
    log = out / "integration.log"
    pbf = out / "sample.pbf"
    reached = False
    with log.open("wb") as log_file:
        process = subprocess.Popen(argv, cwd=out, stdout=log_file, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 85
            while time.monotonic() < deadline:
                text = log.read_text(errors="replace")
                if pbf.exists() and pbf.stat().st_size > 1024 and "Running ProMex" in text:
                    reached = True
                    break
                if process.poll() is not None:
                    break
                time.sleep(0.5)
        finally:
            if process.poll() is None:
                command_line = subprocess.run(["ps", "-ww", "-p", str(process.pid), "-o", "args="],
                                              capture_output=True, text=True, check=False).stdout
                if "bwrap" in command_line and str(out) in command_line:
                    process.terminate()
                    process.wait(timeout=10)
                else:
                    raise AssertionError(f"cannot identify own sandbox PID {process.pid}: {command_line}")
    text = log.read_text(errors="replace")
    print(f"pbf_bytes={pbf.stat().st_size if pbf.exists() else 0} reached_features={reached}")
    print("\n".join(line for line in text.splitlines()
                    if "TEST_" in line or "pbf file" in line or "Running ProMex" in line))
    assert reached, text[-4000:]
    assert "nodrv_CreateWindow" not in text, text[-4000:]
    assert "TEST_DISPLAY=:" in text, text[-4000:]
    assert "TEST_SOCKET=yes" in text, text[-4000:]
