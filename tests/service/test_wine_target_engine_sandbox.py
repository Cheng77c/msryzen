"""A search engine shipped as a Linux build named `.exe`, in the tool sandbox. Runs a real engine (about 10 s).

Root cause measured with strace from outside the sandbox (11-09): the engine
file is an ELF. `wine <engine>.exe` does not run it under wine at all — wine
starts it as a separate native process and the wine process itself exits at
once with status 3. The sandbox runs in its own PID namespace, so when its
first process exits the namespace ends and the engine is killed (SIGKILL)
before it has loaded a spectrum: the pepXML has a header and no result. Outside
a PID namespace the orphaned engine survived and finished, which is why
dropping `--unshare-pid` looked like a fix. Nothing is wrong with the sandbox;
the pack is. A runtime-written pack that hands wine a Linux program is now
refused at load, and the same engine named directly runs to a result.

Needs the engine: set TOPDOWN_TEST_COMET to a Comet executable (Linux build),
plus bubblewrap and, for the characterisation half, wine with a prefix.
"""
from __future__ import annotations

import base64
import os
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from tests.helpers.user_pack import write_user_pack
from topdown_agent.service import mzml_rewrite, packs, toolpacks, toolsandbox

COMET = os.environ.get("TOPDOWN_TEST_COMET", "")

pytestmark = [
    pytest.mark.slow, pytest.mark.integration, pytest.mark.timeout(600),
    pytest.mark.skipif(not toolsandbox.available(), reason="bubblewrap not installed"),
    pytest.mark.skipif(not (COMET and os.path.isfile(COMET)),
                       reason="set TOPDOWN_TEST_COMET to a Comet executable to run this test"),
]

_MONO = {"G": 57.02146, "A": 71.03711, "S": 87.03203, "P": 97.05276, "V": 99.06841,
         "T": 101.04768, "C": 160.03065, "L": 113.08406, "I": 113.08406, "N": 114.04293,
         "D": 115.02694, "Q": 128.05858, "K": 128.09496, "E": 129.04259, "M": 131.04049,
         "H": 137.05891, "F": 147.06841, "R": 156.10111, "Y": 163.06333, "W": 186.07931}
_H2O, _PROTON = 18.010565, 1.007276
_PEPTIDES = ["SAMPLERPEPTIDEK", "LVNELTEFAK", "AEFVEVTK", "YLYEIAR", "HLVDEPQNLIK",
             "QTALVELLK", "VPQVSTPTLVEVSR", "LGEYGFQNALIVR"]


def _ions(pep: str) -> list[float]:
    res = [_MONO[a] for a in pep]
    b = [sum(res[:i]) + _PROTON for i in range(1, len(res))]
    y = [sum(res[i:]) + _H2O + _PROTON for i in range(1, len(res))]
    return sorted(b + y)


def _array(values: list[float], accession: str, name: str) -> str:
    data = base64.b64encode(struct.pack(f"<{len(values)}d", *values)).decode()
    return (f'<binaryDataArray encodedLength="{len(data)}">'
            '<cvParam cvRef="MS" accession="MS:1000523" name="64-bit float" value=""/>'
            '<cvParam cvRef="MS" accession="MS:1000576" name="no compression" value=""/>'
            f'<cvParam cvRef="MS" accession="{accession}" name="{name}" value=""/>'
            f"<binary>{data}</binary></binaryDataArray>")


def _write_sample(d: Path) -> tuple[Path, Path]:
    fasta = d / "tiny.fasta"
    fasta.write_text("".join(f">sp|P{i:05d}|T{i} test protein\nMK{p}GGR{p}\n"
                             for i, p in enumerate(_PEPTIDES)))
    spectra = []
    for i, pep in enumerate(_PEPTIDES * 3):
        mz = (sum(_MONO[a] for a in pep) + _H2O + 2 * _PROTON) / 2
        ions = _ions(pep)
        spectra.append(
            f'<spectrum index="{i}" id="scan={i + 1}" defaultArrayLength="{len(ions)}">'
            '<cvParam cvRef="MS" accession="MS:1000580" name="MSn spectrum" value=""/>'
            '<cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="2"/>'
            '<cvParam cvRef="MS" accession="MS:1000127" name="centroid spectrum" value=""/>'
            f'<scanList count="1"><scan><cvParam cvRef="MS" accession="MS:1000016" '
            f'name="scan start time" value="{60 + i}" unitCvRef="UO" unitAccession="UO:0000010" '
            'unitName="second"/></scan></scanList>'
            '<precursorList count="1"><precursor><selectedIonList count="1"><selectedIon>'
            f'<cvParam cvRef="MS" accession="MS:1000744" name="selected ion m/z" value="{mz:.5f}"/>'
            '<cvParam cvRef="MS" accession="MS:1000041" name="charge state" value="2"/>'
            '</selectedIon></selectedIonList></precursor></precursorList>'
            '<binaryDataArrayList count="2">'
            + _array(ions, "MS:1000514", "m/z array")
            + _array([1000.0] * len(ions), "MS:1000515", "intensity array")
            + "</binaryDataArrayList></spectrum>")
    raw = d / "raw.mzML"
    raw.write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0">'
        '<cvList count="2"><cv id="MS" fullName="MS"/><cv id="UO" fullName="UO"/></cvList>'
        '<run id="r"><spectrumList count="%d">\n%s\n</spectrumList></run></mzML>\n'
        % (len(spectra), "\n".join(spectra)))
    sample = d / "sample.mzML"
    mzml_rewrite.decompress_indexed_copy(raw, sample)       # indexed, uncompressed
    return sample, fasta


def _params(work: Path, fasta: Path) -> Path:
    """The engine's own default parameters, written inside the sandbox, pointed at the FASTA."""
    gen = work / "gen"
    gen.mkdir()
    argv = toolsandbox.build_argv([COMET, "-p"], output_root=gen, binary=COMET)
    subprocess.run(argv, capture_output=True, timeout=120, cwd=gen)
    text = (gen / "comet.params.new").read_text()
    lines = []
    for line in text.splitlines():
        key = line.split("=", 1)[0].strip()
        if key == "database_name":
            line = f"database_name = {fasta}"
        elif key == "num_threads":
            line = "num_threads = 1"
        elif key == "decoy_search":
            line = "decoy_search = 0"
        lines.append(line)
    out = work / "search.params"
    out.write_text("\n".join(lines) + "\n")
    return out


def _queries(pepxml: Path) -> int:
    return pepxml.read_text(errors="replace").count("<spectrum_query") if pepxml.exists() else 0


def _pack(tmp: Path, name: str, binary: str, args: list[str]) -> Path:
    return write_user_pack(
        tmp / "toolpacks",
        name,
        "1",
        tools={
            name: {
                "label": name,
                "summary": "s",
                "family": ["bottom-up"],
                "binary": binary,
                "supported_input_extensions": [".mzml", ".params"],
                "inputs": [
                    {"role": "spectra", "type": "mzml", "extensions": [".mzml"]},
                    {"role": "params", "type": "file", "extensions": [".params"]},
                ],
                "outputs": [{"pattern": "*.pep.xml", "type": "pepxml", "required": True}],
                "params": [{"name": "threads", "type": "int", "default": 1, "core": True, "description": "t"}],
                "run": {
                    "kind": "steps",
                    "steps": {
                        "inputs": {
                            "spectra": {"suffixes": [".mzml"]},
                            "params": {"suffixes": [".params"]},
                        },
                        "steps": [{"args": args}],
                    },
                },
            },
        },
    )


def test_an_engine_named_exe_runs_directly_and_wine_on_it_is_refused(tmp_path: Path) -> None:
    sample, fasta = _write_sample(tmp_path)
    params = _params(tmp_path, fasta)
    with open(COMET, "rb") as fh:
        is_elf = fh.read(4) == b"\x7fELF"

    if is_elf:
        # The shape a model wrote: run the `.exe` through wine. Refused, and the
        # refusal says how to run it instead.
        wine_pack = _pack(tmp_path, "engine-via-wine", "wine",
                          ["binary", f"const:{COMET}", "input:params", "input:spectra"])
        with pytest.raises(toolpacks.ToolpackError) as exc:
            packs.load_suite(wine_pack, origin="workspace", strict=False)
        assert "Linux program" in str(exc.value)

        # Why it is refused: through wine, inside the PID namespace, nothing is loaded.
        if shutil.which("wine"):
            out = tmp_path / "via-wine"
            out.mkdir()
            argv = toolsandbox.build_argv(
                ["wine", COMET, f"-P{params}", f"-N{out / 'r'}", str(sample)],
                output_root=out, inputs=(sample, fasta, params),
                extra_ro=(str(Path(COMET).parent),), wine=True)
            r = subprocess.run(argv, capture_output=True, text=True, errors="replace",
                               timeout=300, cwd=out)
            assert _queries(out / "r.pep.xml") == 0, (r.returncode, r.stdout[-800:])

    # The engine named directly: loads the spectra and writes results.
    direct = _pack(tmp_path, "engine-direct", COMET,
                   ["binary", "input:params", "input:spectra"])
    spec = packs.load_suite(direct, origin="workspace", strict=False)["engine-direct"]
    assert toolsandbox.wine_runtime(spec) is False
    out = tmp_path / "direct"
    out.mkdir()
    argv = toolsandbox.build_argv(
        [spec.default_binary, f"-P{params}", f"-N{out / 'r'}", str(sample)],
        output_root=out, inputs=(sample, fasta, params), binary=spec.default_binary,
        wine=toolsandbox.wine_runtime(spec))
    r = subprocess.run(argv, capture_output=True, text=True, errors="replace",
                       timeout=300, cwd=out)
    assert "Load spectra" in r.stdout, r.stdout[-1500:]
    assert _queries(out / "r.pep.xml") > 0, (r.returncode, r.stdout[-1500:], r.stderr[-800:])
