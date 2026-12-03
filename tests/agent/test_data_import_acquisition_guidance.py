"""DDA/DIA evidence rules must reach the model through the import skill.

The reported failure treated a 1.4 Th window as DIA despite 2573 distinct
precursor targets in 2600 MS2 spectra. These are guidance contract tests,
not a live-model replay or a new numeric acquisition-mode classifier.
"""
from pathlib import Path
import re

import pytest

from topdown_agent.runtime.knowledge_loader import load_card


@pytest.mark.parametrize("rule", [
    r"distinct precursor targets\s*/\s*(?:the )?number of MS2 spectra",
    r"high.*ratio.*narrow isolation windows.*DDA",
    r"wide.*fixed.*windows.*repeat.*cycles.*DIA",
    r"uncertain.*template default.*(?:state|disclose).*uncertainty",
    r"never.*(?:change|switch).*engine.*file\s?name.*subjective guess",
    r"metadata-reading tool.*(?:available|present).*use it.*evidence",
], ids=["ratio", "dda", "dia", "uncertain", "engine", "metadata"])
def test_import_skill_requires_acquisition_evidence(rule: str) -> None:
    body = load_card(
        "bio-proteomics-data-import",
        base_dir=Path(__file__).resolve().parents[2] / "topdown_agent/skills",
    )
    assert body is not None
    assert re.search(rule, body, re.IGNORECASE), rule


def test_import_skill_documents_streaming_cvparam_unit_attributes_and_multilevel_audit() -> None:
    body = load_card(
        "bio-proteomics-data-import",
        base_dir=Path(__file__).resolve().parents[2] / "topdown_agent/skills",
    )
    assert body is not None
    for needle in (
        "MS:1000511",
        "MS:1000016",
        "unitAccession",
        "unitName",
        "UO:0000031",
        "UO:0000010",
        "binary",
        "unspecified",
    ):
        assert needle in body, needle


def test_streaming_mzml_unit_parsing_snippet_handles_ms_levels_units_and_arrays(tmp_path: Path) -> None:
    import base64
    import struct
    import zlib

    body = load_card(
        "bio-proteomics-data-import",
        base_dir=Path(__file__).resolve().parents[2] / "topdown_agent/skills",
    )
    assert body is not None
    match = re.search(r"```python\n(def inspect_mzml_stream\b.*?)```", body, re.DOTALL)
    assert match is not None, "bio-proteomics-data-import/SKILL.md must define inspect_mzml_stream"
    ns: dict = {}
    exec(match.group(1), ns)
    inspect_mzml_stream = ns["inspect_mzml_stream"]

    mz_b64 = base64.b64encode(zlib.compress(struct.pack("<2d", 400.5, 500.5))).decode()
    int_b64 = base64.b64encode(zlib.compress(struct.pack("<2d", 1000.0, 2500.0))).decode()

    def _mzml(filename: str, rt_attr_1: str, rt_attr_2: str) -> Path:
        p = tmp_path / filename
        p.write_text(
            f"""<?xml version="1.0" encoding="utf-8"?>
<mzML xmlns="http://psi.hupo.org/ms/mzml">
  <run><spectrumList count="2">
    <spectrum id="scan=1" index="0" defaultArrayLength="2">
      <cvParam accession="MS:1000511" name="ms level" value="1"/>
      <scanList><scan>
        <cvParam accession="MS:1000016" name="scan start time" {rt_attr_1}/>
      </scan></scanList>
      <binaryDataArrayList count="2">
        <binaryDataArray><cvParam accession="MS:1000514"/><cvParam accession="MS:1000523"/><cvParam accession="MS:1000574"/><binary>{mz_b64}</binary></binaryDataArray>
        <binaryDataArray><cvParam accession="MS:1000515"/><cvParam accession="MS:1000523"/><cvParam accession="MS:1000574"/><binary>{int_b64}</binary></binaryDataArray>
      </binaryDataArrayList>
    </spectrum>
    <spectrum id="scan=2" index="1" defaultArrayLength="2">
      <cvParam accession="MS:1000511" name="ms level" value="2"/>
      <scanList><scan>
        <cvParam accession="MS:1000016" name="scan start time" {rt_attr_2}/>
      </scan></scanList>
      <binaryDataArrayList count="2">
        <binaryDataArray><cvParam accession="MS:1000514"/><cvParam accession="MS:1000523"/><cvParam accession="MS:1000574"/><binary>{mz_b64}</binary></binaryDataArray>
        <binaryDataArray><cvParam accession="MS:1000515"/><cvParam accession="MS:1000523"/><cvParam accession="MS:1000574"/><binary>{int_b64}</binary></binaryDataArray>
      </binaryDataArrayList>
    </spectrum>
  </spectrumList></run>
</mzML>""",
            encoding="utf-8",
        )
        return p

    min_file = _mzml("min.mzML", 'value="3.5" unitAccession="UO:0000031" unitName="minute"',
                     'value="12.5" unitAccession="UO:0000031" unitName="minute"')
    sec_file = _mzml("sec.mzML", 'value="210.0" unitAccession="UO:0000010" unitName="second"',
                     'value="750.0" unitAccession="UO:0000010" unitName="second"')
    unspec_file = _mzml("unspec.mzML", 'value="3.5"', 'value="12.5"')

    res_min = inspect_mzml_stream(str(min_file))
    assert res_min["ms_level_counts"] == {"1": 1, "2": 1}
    assert res_min["binary_decode_errors"] == 0
    assert res_min["rt_unit"] == "minute"
    assert res_min["rt_min_minutes"] == pytest.approx(3.5)
    assert res_min["rt_max_minutes"] == pytest.approx(12.5)

    res_sec = inspect_mzml_stream(str(sec_file))
    assert res_sec["ms_level_counts"] == {"1": 1, "2": 1}
    assert res_sec["binary_decode_errors"] == 0
    assert res_sec["rt_unit"] == "second"
    assert res_sec["rt_min_minutes"] == pytest.approx(3.5)
    assert res_sec["rt_max_minutes"] == pytest.approx(12.5)

    res_unspec = inspect_mzml_stream(str(unspec_file))
    assert res_unspec["rt_unit"] == "unspecified"
    assert res_unspec["rt_min_minutes"] is None

    # Standard PSI-MS <referenceableParamGroupRef> must not produce false binary_decode_errors.
    mz3 = zlib.compress(struct.pack("<3d", 100.0, 200.0, 300.0))
    int3 = zlib.compress(struct.pack("<3f", 10.0, 20.0, 30.0))
    refgroup_file = tmp_path / "valid_refgroup.mzML"
    refgroup_file.write_text(f"""<?xml version="1.0" encoding="utf-8"?>
<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0">
  <referenceableParamGroupList count="2">
    <referenceableParamGroup id="mzArrayParams">
      <cvParam cvRef="MS" accession="MS:1000523" name="64-bit float"/>
      <cvParam cvRef="MS" accession="MS:1000574" name="zlib compression"/>
      <cvParam cvRef="MS" accession="MS:1000514" name="m/z array"/>
    </referenceableParamGroup>
    <referenceableParamGroup id="intArrayParams">
      <cvParam cvRef="MS" accession="MS:1000521" name="32-bit float"/>
      <cvParam cvRef="MS" accession="MS:1000574" name="zlib compression"/>
      <cvParam cvRef="MS" accession="MS:1000515" name="intensity array"/>
    </referenceableParamGroup>
  </referenceableParamGroupList>
  <run id="r1"><spectrumList count="1">
    <spectrum index="0" id="scan=1" defaultArrayLength="3">
      <cvParam accession="MS:1000511" value="1"/>
      <scanList count="1"><scan>
        <cvParam accession="MS:1000016" value="1.5" unitAccession="UO:0000031" unitName="minute"/>
      </scan></scanList>
      <binaryDataArrayList count="2">
        <binaryDataArray><referenceableParamGroupRef ref="mzArrayParams"/><binary>{base64.b64encode(mz3).decode()}</binary></binaryDataArray>
        <binaryDataArray><referenceableParamGroupRef ref="intArrayParams"/><binary>{base64.b64encode(int3).decode()}</binary></binaryDataArray>
      </binaryDataArrayList>
    </spectrum>
  </spectrumList></run>
</mzML>""", encoding="utf-8")
    res_ref = inspect_mzml_stream(str(refgroup_file))
    assert res_ref == {"ms_level_counts": {"1": 1}, "rt_unit": "minute",
                       "rt_min_minutes": pytest.approx(1.5), "rt_max_minutes": pytest.approx(1.5),
                       "binary_decode_errors": 0}

    # Auxiliary non-peak array overriding arrayLength and MS-Numpress peak arrays must decode cleanly;
    # genuine truncated binary peak arrays must still count binary_decode_errors.
    raw_mz3 = base64.b64encode(struct.pack("<3d", 100.0, 200.0, 300.0)).decode()
    raw_int3 = base64.b64encode(struct.pack("<3f", 10.0, 20.0, 30.0)).decode()
    raw_extra1 = base64.b64encode(struct.pack("<1d", 42.0)).decode()
    arrlen_file = tmp_path / "valid_arrlen_numpress.mzML"
    arrlen_file.write_text(f"""<?xml version="1.0" encoding="utf-8"?>
<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0">
  <run id="r1"><spectrumList count="2">
    <spectrum index="0" id="scan=1" defaultArrayLength="3">
      <cvParam accession="MS:1000511" value="2"/>
      <scanList count="1"><scan><cvParam accession="MS:1000016" value="90.0" unitAccession="UO:0000010" unitName="second"/></scan></scanList>
      <binaryDataArrayList count="3">
        <binaryDataArray><cvParam accession="MS:1000523"/><cvParam accession="MS:1000514"/><binary>{raw_mz3}</binary></binaryDataArray>
        <binaryDataArray><cvParam accession="MS:1000521"/><cvParam accession="MS:1000515"/><binary>{raw_int3}</binary></binaryDataArray>
        <binaryDataArray arrayLength="1"><cvParam accession="MS:1000523"/><cvParam accession="MS:1000786" name="non-standard data array"/><binary>{raw_extra1}</binary></binaryDataArray>
      </binaryDataArrayList>
    </spectrum>
    <spectrum index="1" id="scan=2" defaultArrayLength="3">
      <cvParam accession="MS:1000511" value="1"/>
      <scanList count="1"><scan><cvParam accession="MS:1000016" value="120.0" unitAccession="UO:0000010" unitName="second"/></scan></scanList>
      <binaryDataArrayList count="2">
        <binaryDataArray><cvParam accession="MS:1000514"/><cvParam accession="MS:1002746"/><binary>{base64.b64encode(b"numpress-payload").decode()}</binary></binaryDataArray>
        <binaryDataArray arrayLength="2"><cvParam accession="MS:1000523"/><cvParam accession="MS:1000515"/><binary>{base64.b64encode(struct.pack("<2d", 5.0, 6.0)).decode()}</binary></binaryDataArray>
      </binaryDataArrayList>
    </spectrum>
  </spectrumList></run>
</mzML>""", encoding="utf-8")
    res_arr = inspect_mzml_stream(str(arrlen_file))
    assert res_arr["binary_decode_errors"] == 0, res_arr

    corrupt_file = tmp_path / "corrupt.mzML"
    corrupt_file.write_text("""<?xml version="1.0" encoding="utf-8"?>
<mzML xmlns="http://psi.hupo.org/ms/mzml"><run><spectrumList count="1">
  <spectrum id="scan=1" index="0" defaultArrayLength="2">
    <cvParam accession="MS:1000511" value="1"/>
    <binaryDataArrayList count="1">
      <binaryDataArray><cvParam accession="MS:1000514"/><cvParam accession="MS:1000523"/><cvParam accession="MS:1000574"/><binary>AAAA</binary></binaryDataArray>
    </binaryDataArrayList>
  </spectrum>
</spectrumList></run></mzML>""", encoding="utf-8")
    assert inspect_mzml_stream(str(corrupt_file))["binary_decode_errors"] == 1

    root = Path(__file__).resolve().parents[2]
    for fixture in (
        root / "tests/analysis/fixtures/orbitrap.mzML",
        root / "tests/analysis/fixtures/qtof.mzML",
        root / "tests/analysis/fixtures/unknown_instrument.mzML",
        root / "tests/data/micro/bu-dda/pxd000001.mzML",
        root / "tests/data/micro/td/st_1.mzML",
    ):
        assert inspect_mzml_stream(str(fixture))["binary_decode_errors"] == 0, fixture

