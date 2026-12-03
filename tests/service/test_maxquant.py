
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from tests._links import symlink_or_skip
from topdown_agent.service import specs
from topdown_agent.service.tooldefs import hooks_module
from topdown_agent.service import checks


def _render_params() -> dict:
    return {
        "fasta_path": "/data/erwinia.fasta",
        "fasta_identifier_parse_rule": r">(\S+)",
        "threads": 6,
        "enzyme": "Trypsin/P",
        "max_missed_cleavages": 3,
        "fixed_mods": "Carbamidomethyl (C)",
        "variable_mods": "Oxidation (M);Acetyl (Protein N-term)",
        "main_search_tol_ppm": 4.5,
        "min_peptide_length": 8,
        "psm_fdr": 0.01,
        "protein_fdr": 0.05,
        "match_between_runs": True,
        "lfq": True,
    }


class TestRenderMqpar:
    def test_patches_expected_fields(self) -> None:
        raws = [Path("/out/a.raw"), Path("/out/b.raw")]
        xml = hooks_module("maxquant")._render_maxquant_mqpar(_render_params(), tuple(raws), Path("/out"))
        root = ET.fromstring(xml)

        assert root.find("./fastaFiles/FastaFileInfo/fastaFilePath").text == "/data/erwinia.fasta"
        assert root.find("./fastaFiles/FastaFileInfo/identifierParseRule").text == r">(\S+)"
        assert root.find("./fastaFiles/FastaFileInfo/taxonomyParseRule").text in (None, "")
        assert root.find("./numThreads").text == "6"
        assert root.find("./peptideFdr").text == "0.01"
        assert root.find("./proteinFdr").text == "0.05"
        assert root.find("./minPeptideLength").text == "8"
        assert root.find("./matchBetweenRuns").text == "True"

        files = [e.text for e in root.findall("./filePaths/string")]
        exps = [e.text for e in root.findall("./experiments/string")]
        assert files == [str(Path("/out/a.raw")), str(Path("/out/b.raw"))]
        assert exps == ["a", "b"]
        assert len(root.findall("./fractions/short")) == 2
        assert len(root.findall("./paramGroupIndices/int")) == 2

        pg = root.find("./parameterGroups/parameterGroup")
        assert pg.find("enzymes/string").text == "Trypsin/P"
        assert pg.find("maxMissedCleavages").text == "3"
        assert pg.find("mainSearchTol").text == "4.5"
        assert pg.find("lfqMode").text == "1"
        assert [e.text for e in pg.findall("fixedModifications/string")] == ["Carbamidomethyl (C)"]
        assert [e.text for e in pg.findall("variableModifications/string")] == [
            "Oxidation (M)", "Acetyl (Protein N-term)",
        ]

        # 碎片容差 msmsParams/MatchTolerance 刻意保留模板按分析器默认值,不覆写
        # (ITMS=0.5Da / FTMS=ppm 单位不同; 盲刷会给 ITMS 设 20Da 挂死搜索)
        tols = [e.text for e in root.findall("./msmsParamsArray/msmsParams/MatchTolerance")]
        assert "0.5" in tols  # ITMS 块的 Da 容差原样保留

    def test_match_between_runs_gets_maxquants_windows(self) -> None:
        """The template's windows are 0 (made with MBR off); MBR switched on
        over them matched nothing (pruk2026 PXD060431)."""
        xml = hooks_module("maxquant")._render_maxquant_mqpar(_render_params(), (Path("/out/a.raw"),
                                                                                 Path("/out/b.raw")),
                                           Path("/out"))
        root = ET.fromstring(xml)
        assert float(root.find("./matchingTimeWindow").text) == 0.7
        assert float(root.find("./alignmentTimeWindow").text) == 20.0

        p = _render_params(); p["matching_time_window"] = 1.0
        root = ET.fromstring(hooks_module("maxquant")._render_maxquant_mqpar(
            p, (Path("/out/a.raw"), Path("/out/b.raw")), Path("/out")))
        assert float(root.find("./matchingTimeWindow").text) == 1.0     # an explicit value stays

    def test_lfq_off_sets_mode_zero(self) -> None:
        p = _render_params(); p["lfq"] = False; p["match_between_runs"] = False
        xml = hooks_module("maxquant")._render_maxquant_mqpar(p, (Path("/out/a.raw"),), Path("/out"))
        root = ET.fromstring(xml)
        assert root.find("./parameterGroups/parameterGroup/lfqMode").text == "0"
        assert root.find("./matchBetweenRuns").text == "False"

    def test_lfq_forced_off_for_single_sample(self) -> None:
        # MaxLFQ needs >=2 samples; single raw + lfq=True must render lfqMode=0
        # (lfqMode=1 with one experiment deadlocks MaxQuant).
        p = _render_params(); p["lfq"] = True
        xml = hooks_module("maxquant")._render_maxquant_mqpar(p, (Path("/out/only.raw"),), Path("/out"))
        root = ET.fromstring(xml)
        assert root.find("./parameterGroups/parameterGroup/lfqMode").text == "0"

    def test_lfq_on_for_multi_sample(self) -> None:
        p = _render_params(); p["lfq"] = True
        xml = hooks_module("maxquant")._render_maxquant_mqpar(p, (Path("/out/a.raw"), Path("/out/b.raw")), Path("/out"))
        root = ET.fromstring(xml)
        assert root.find("./parameterGroups/parameterGroup/lfqMode").text == "1"


class TestSkeletonIsNeutral:
    """The checked-in mqpar skeleton must carry no paths from the machine that
    generated it — every one is overwritten at render time, so a leftover only
    misleads whoever reads the file."""

    def test_no_absolute_paths_in_skeleton(self) -> None:
        text = hooks_module("maxquant")._MQPAR_TEMPLATE.read_text()
        leaked = [ln.strip() for ln in text.splitlines()
                  if ">/" in ln or ">C:\\" in ln]
        assert leaked == []

    def test_sample_keyed_containers_start_empty(self) -> None:
        root = ET.parse(hooks_module("maxquant")._MQPAR_TEMPLATE).getroot()
        for path in ("./filePaths", "./experiments", "./fractions",
                     "./ptms", "./paramGroupIndices"):
            assert list(root.find(path)) == [], f"{path} still seeded"


class TestBuildCommand:
    def test_writes_mqpar_and_returns_dotnet_invocation(self, tmp_path: Path) -> None:
        out = tmp_path / "out"; out.mkdir()
        raw = out / "sample.raw"; raw.write_bytes(b"\x00")  # 已 stage 进 out
        params = _render_params()
        params["binary_path"] = "/opt/maxquant/MaxQuant_v2.8.1.0/bin/MaxQuantCmd.dll"
        params["launcher_path"] = "/opt/dotnet8/dotnet"
        cmd = specs.TOOL_SPECS["maxquant"].build_command(params, (raw,), out)
        assert cmd == [
            "/opt/dotnet8/dotnet",
            "/opt/maxquant/MaxQuant_v2.8.1.0/bin/MaxQuantCmd.dll",
            str(out / "mqpar.xml"),
        ]
        written = (out / "mqpar.xml").read_text()
        assert str(raw) in written

    def test_copies_external_raw_into_output_dir_as_real_file(self, tmp_path: Path) -> None:
        # raw lives OUTSIDE output_dir -> must be copied in as a REAL file
        # (MaxQuant SDRF crashes on symlinked raw; combined lands next to raw).
        src_dir = tmp_path / "dataset"; src_dir.mkdir()
        raw = src_dir / "sample.raw"; raw.write_bytes(b"\x00\x01")
        out = tmp_path / "out"; out.mkdir()
        params = _render_params()
        params["binary_path"] = "/opt/maxquant/bin/MaxQuantCmd.dll"
        params["launcher_path"] = "/opt/dotnet8/dotnet"
        specs.TOOL_SPECS["maxquant"].build_command(params, (raw,), out)
        staged = out / "sample.raw"
        assert staged.exists() and not staged.is_symlink()  # real copy, not symlink
        assert staged.read_bytes() == b"\x00\x01"
        assert str(staged) in (out / "mqpar.xml").read_text()

    def test_stages_by_hard_link_on_same_filesystem(self, tmp_path: Path) -> None:
        # A hard link is a real file to MaxQuant and costs no space; a 21-file
        # BU run once copied 19 GB here and filled the share quota.
        src_dir = tmp_path / "dataset"; src_dir.mkdir()
        raw = src_dir / "sample.mzML"; raw.write_bytes(b"\x00\x01")
        out = tmp_path / "out"; out.mkdir()
        params = _render_params()
        params["binary_path"] = "/opt/maxquant/bin/MaxQuantCmd.dll"
        params["launcher_path"] = "/opt/dotnet8/dotnet"
        specs.TOOL_SPECS["maxquant"].build_command(params, (raw,), out)
        staged = out / "sample.mzML"
        assert not staged.is_symlink() and staged.samefile(raw)

    def test_zlib_mzml_is_staged_uncompressed_and_indexed(self, tmp_path: Path) -> None:
        # MaxQuant 2.8.1 on Linux cannot read zlib-compressed mzML (cai2019 BU:
        # InvalidDataException in DecompressZlib on all 21 Bruker exports).
        import base64
        import re
        import struct
        import zlib
        values = struct.pack("<3d", 100.5, 200.25, 300.125)
        enc = base64.b64encode(zlib.compress(values))

        def spectrum(i: int) -> str:
            return (f'      <spectrum index="{i}" id="scan={i + 1}" defaultArrayLength="3">\n'
                    f'        <binaryDataArrayList count="1">\n'
                    f'          <binaryDataArray encodedLength="{len(enc)}">\n'
                    f'            <cvParam cvRef="MS" accession="MS:1000523" name="64-bit float" value=""/>\n'
                    f'            <cvParam cvRef="MS" accession="MS:1000574" name="zlib compression" value=""/>\n'
                    f'            <binary>{enc.decode()}</binary>\n'
                    f'          </binaryDataArray>\n'
                    f'        </binaryDataArrayList>\n'
                    f'      </spectrum>\n')
        src_dir = tmp_path / "dataset"; src_dir.mkdir()
        raw = src_dir / "sample.mzML"
        raw.write_text('<?xml version="1.0" encoding="utf-8"?>\n<indexedmzML>\n'
                       '  <mzML>\n    <run>\n      <spectrumList count="2">\n'
                       + spectrum(0) + spectrum(1) +
                       '      </spectrumList>\n    </run>\n  </mzML>\n'
                       '  <indexList count="1"><index name="spectrum"></index></indexList>\n'
                       '  <indexListOffset>1</indexListOffset>\n</indexedmzML>\n')
        out = tmp_path / "out"; out.mkdir()
        params = _render_params()
        params["binary_path"] = "/opt/maxquant/bin/MaxQuantCmd.dll"
        params["launcher_path"] = "/opt/dotnet8/dotnet"
        specs.TOOL_SPECS["maxquant"].build_command(params, (raw,), out)

        staged = (out / "sample.mzML").read_bytes()
        assert b"MS:1000574" not in staged and staged.count(b"MS:1000576") == 2
        arrays = re.findall(rb"<binary>(.*?)</binary>", staged)
        assert [base64.b64decode(a) for a in arrays] == [values, values]
        offsets = [int(o) for o in re.findall(rb'<offset idRef="[^"]+">(\d+)<', staged)]
        assert len(offsets) == 2 and all(staged[o:o + 10] == b"<spectrum " for o in offsets)
        at = int(re.search(rb"<indexListOffset>(\d+)<", staged).group(1))
        assert staged[at:].lstrip().startswith(b"<indexList")
        assert raw.read_bytes().count(b"MS:1000574") == 2          # the original is untouched

    def test_falls_back_to_copy_when_link_fails(self, tmp_path: Path, monkeypatch) -> None:
        src_dir = tmp_path / "dataset"; src_dir.mkdir()
        raw = src_dir / "sample.mzML"; raw.write_bytes(b"\x00\x01")
        out = tmp_path / "out"; out.mkdir()

        def refuse(*_a, **_k):
            raise OSError(18, "Invalid cross-device link")
        monkeypatch.setattr(specs.os, "link", refuse)
        params = _render_params()
        params["binary_path"] = "/opt/maxquant/bin/MaxQuantCmd.dll"
        params["launcher_path"] = "/opt/dotnet8/dotnet"
        specs.TOOL_SPECS["maxquant"].build_command(params, (raw,), out)
        staged = out / "sample.mzML"
        assert not staged.is_symlink() and not staged.samefile(raw)
        assert staged.read_bytes() == b"\x00\x01"

    def test_duplicate_basename_inputs_raise(self, tmp_path: Path) -> None:
        from topdown_agent.service.models import InputError
        d1 = tmp_path / "d1"; d1.mkdir(); d2 = tmp_path / "d2"; d2.mkdir()
        (d1 / "s.raw").write_bytes(b"\x01"); (d2 / "s.raw").write_bytes(b"\x02")
        out = tmp_path / "out"; out.mkdir()
        params = _render_params()
        params["binary_path"] = "/opt/mq/MaxQuantCmd.dll"; params["launcher_path"] = "/opt/dotnet8/dotnet"
        with pytest.raises(InputError, match="basename"):
            specs.TOOL_SPECS["maxquant"].build_command(params, (d1 / "s.raw", d2 / "s.raw"), out)

    def test_overwrites_stale_leftover_copy(self, tmp_path: Path) -> None:
        src_dir = tmp_path / "ds"; src_dir.mkdir()
        raw = src_dir / "s.raw"; raw.write_bytes(b"\xAA\xBB")
        out = tmp_path / "out"; out.mkdir()
        (out / "s.raw").write_bytes(b"\x00")  # stale/truncated leftover from a prior run
        params = _render_params()
        params["binary_path"] = "/opt/mq/MaxQuantCmd.dll"; params["launcher_path"] = "/opt/dotnet8/dotnet"
        specs.TOOL_SPECS["maxquant"].build_command(params, (raw,), out)
        assert (out / "s.raw").read_bytes() == b"\xAA\xBB"  # refreshed, not reused

    def test_replaces_symlinked_raw_with_real_copy(self, tmp_path: Path) -> None:
        src_dir = tmp_path / "dataset"; src_dir.mkdir()
        raw = src_dir / "s.raw"; raw.write_bytes(b"\x02")
        out = tmp_path / "out"; out.mkdir()
        symlink_or_skip(out / "s.raw", raw)
        from topdown_agent.service import staging
        staging.register_created(raw, out / "s.raw", "symlink")  # framework-created alias, with proof
        params = _render_params()
        params["binary_path"] = "/opt/mq/MaxQuantCmd.dll"
        params["launcher_path"] = "/opt/dotnet8/dotnet"
        specs.TOOL_SPECS["maxquant"].build_command(params, (out / "s.raw",), out)
        staged = out / "s.raw"
        assert staged.exists() and not staged.is_symlink()  # symlink replaced by copy
        assert staged.read_bytes() == b"\x02"


class TestValidateInputs:
    def test_requires_spectra_and_fasta(self, tmp_path: Path) -> None:
        from topdown_agent.service.models import InputError
        raw = tmp_path / "a.raw"; raw.write_bytes(b"\x00")
        fasta = tmp_path / "db.fasta"; fasta.write_text(">x\nPEPTIDE\n")
        checks.validate_inputs(specs.TOOL_SPECS["maxquant"], (raw,), {"fasta_path": str(fasta)})
        with pytest.raises(InputError):
            checks.validate_inputs(specs.TOOL_SPECS["maxquant"], (), {"fasta_path": str(fasta)})
        with pytest.raises(InputError):
            checks.validate_inputs(specs.TOOL_SPECS["maxquant"], (raw,), {"fasta_path": str(tmp_path / "nope.fasta")})


def _seed_txt(out: Path, pg_rows: int = 2, ev_rows: int = 3, lfq: bool = False) -> None:
    txt = out / "combined" / "txt"; txt.mkdir(parents=True)
    pg_header = "Protein IDs\tPeptides"
    if lfq:
        pg_header += "\tLFQ intensity sampleA\tLFQ intensity sampleB"
    (txt / "proteinGroups.txt").write_text(
        pg_header + "\n" + "\n".join("row" for _ in range(pg_rows)) + "\n")
    (txt / "evidence.txt").write_text(
        "Sequence\tType\n" + "\n".join("PEP\tMULTI-MSMS" for _ in range(ev_rows)) + "\n")


class TestToolServiceWiring:
    def test_maxquant_is_a_listed_tool(self) -> None:
        # ToolService resolves every registered tool, so the [tools.maxquant]
        # launcher in tool_service.toml is read: without dotnet the .dll exits 126.
        from topdown_agent.service.service import ToolService
        assert "maxquant" in ToolService().list_tools()

    def test_config_injects_dotnet_launcher(self, tmp_path: Path) -> None:
        from topdown_agent.service.service import ToolService
        toml = tmp_path / "tool_service.toml"
        toml.write_text(
            '[tools.maxquant]\n'
            'launcher = "/opt/dotnet8/dotnet"\n'
            'binary = "/opt/maxquant/bin/MaxQuantCmd.dll"\n'
            'version = "2.8.1.0"\n'
        )
        svc = ToolService.from_config_file(toml)
        cfg = svc._config.binaries.get("maxquant")
        assert cfg is not None and cfg.launcher == "/opt/dotnet8/dotnet"
        assert cfg.binary.endswith("MaxQuantCmd.dll")

    def test_fsize_zero_means_unlimited(self) -> None:
        # .NET mmap ftruncate trips RLIMIT_FSIZE -> maxquant needs fsize disabled.
        from topdown_agent.service.limits import resolve_limits
        lim = resolve_limits("maxquant", {"fsize_gb": 200}, {"maxquant": {"fsize_gb": 0}})
        assert lim.fsize_bytes is None  # no RLIMIT_FSIZE applied


def _render(**overrides) -> ET.Element:
    params = _render_params()
    params.pop("main_search_tol_ppm", None)
    params.update(overrides)
    raws = tuple(Path(f"/out/{n}.raw") for n in ("a", "b"))
    return ET.fromstring(hooks_module("maxquant")._render_maxquant_mqpar(params, raws, Path("/out")))


class TestRunTypes:
    def test_defaults_to_standard(self) -> None:
        assert _render().find("./parameterGroups/parameterGroup/lcmsRunType").text == "Standard"

    def test_run_type_written(self) -> None:
        root = _render(lcms_run_type="MaxDIA")
        assert root.find("./parameterGroups/parameterGroup/lcmsRunType").text == "MaxDIA"

    def test_mode_defaults_applied(self) -> None:
        # MaxQuant's own --create writes these companion values for TIMS-DDA;
        # setting lcmsRunType alone would leave a half-configured mqpar.
        pg = _render(lcms_run_type="TIMS-DDA").find("./parameterGroups/parameterGroup")
        assert pg.find("msInstrument").text == "4"        # BrukerTIMS
        assert pg.find("timsResolution").text == "35000"
        assert pg.find("mainSearchTol").text == "10"      # not the Standard 4.5
        assert pg.find("isotopeMatchTolInPpm").text == "False"

    def test_explicit_param_beats_mode_default(self) -> None:
        pg = _render(lcms_run_type="TIMS-DDA", main_search_tol_ppm=6.5).find(
            "./parameterGroups/parameterGroup")
        assert pg.find("mainSearchTol").text == "6.5"

    def test_unset_tolerance_keeps_template_default(self) -> None:
        # main_search_tol_ppm defaults to None = "let the run type decide"
        pg = _render().find("./parameterGroups/parameterGroup")
        assert pg.find("mainSearchTol").text == "4.5"

    def test_instrument_enum_maps_to_int(self) -> None:
        pg = _render(ms_instrument="ThermoAstral").find("./parameterGroups/parameterGroup")
        assert pg.find("msInstrument").text == "5"


class TestIsobaricLabels:
    @pytest.mark.parametrize("plex,count", [
        ("TMT6plex", 6), ("TMT10plex", 10), ("TMT11plex", 11),
        ("TMTpro16plex", 16), ("TMTpro18plex", 18), ("TMTpro35plex", 35),
        ("iTRAQ4plex", 4), ("iTRAQ8plex", 8), ("iodoTMT6plex", 6),
    ])
    def test_channel_count_matches_plex(self, plex: str, count: int) -> None:
        # Higher plexes EXTEND lower ones in conf/modifications.xml (TMT11plex
        # ships only 131C), so the expansion must compose families.
        root = _render(lcms_run_type="Reporter MS2", isobaric_labels=plex)
        infos = root.findall("./parameterGroups/parameterGroup/isobaricLabels/IsobaricLabelInfo")
        assert len(infos) == count

    def test_label_names_pair_lys_and_nterm(self) -> None:
        root = _render(lcms_run_type="Reporter MS2", isobaric_labels="TMT10plex")
        first = root.find("./parameterGroups/parameterGroup/isobaricLabels/IsobaricLabelInfo")
        assert first.find("internalLabel").text == "TMT10plex-Lys126"
        assert first.find("terminalLabel").text == "TMT10plex-Nter126"

    def test_tmtpro_uses_complex_correction_factors(self) -> None:
        # TMTpro mixes C-/N-type reporters; 2.4.0.0 added the complex factor set.
        info = _render(lcms_run_type="Reporter MS2", isobaric_labels="TMTpro16plex").find(
            "./parameterGroups/parameterGroup/isobaricLabels/IsobaricLabelInfo")
        assert info.find("correctionFactorM13C15N") is not None
        assert info.find("correctionFactorM1") is None

    def test_tmt_uses_simple_correction_factors(self) -> None:
        info = _render(lcms_run_type="Reporter MS2", isobaric_labels="TMT10plex").find(
            "./parameterGroups/parameterGroup/isobaricLabels/IsobaricLabelInfo")
        assert info.find("correctionFactorM1") is not None
        assert info.find("correctionFactorM13C15N") is None

    def test_iodotmt_is_cysteine_only(self) -> None:
        # iodoTMT alkylates Cys -> no N-terminal counterpart.
        info = _render(lcms_run_type="Reporter MS2", isobaric_labels="iodoTMT6plex").find(
            "./parameterGroups/parameterGroup/isobaricLabels/IsobaricLabelInfo")
        assert info.find("internalLabel").text == "iodoTMT6plex-Cys126"
        assert (info.find("terminalLabel").text or "") == ""

    def test_no_plex_leaves_block_untouched(self) -> None:
        labels = _render().find("./parameterGroups/parameterGroup/isobaricLabels")
        assert labels.findall("IsobaricLabelInfo") == []


class TestSilacAndDia:
    def test_label_mods_split_per_channel(self) -> None:
        pg = _render(multiplicity=3, label_mods="|Arg6;Lys4|Arg10;Lys8").find(
            "./parameterGroups/parameterGroup")
        # The light channel is an empty <string/>; ElementTree reads that back
        # as None, which is the same XML infoset as <string></string>.
        assert [e.text or "" for e in pg.findall("labelMods/string")] == [
            "", "Arg6;Lys4", "Arg10;Lys8"]
        assert pg.find("multiplicity").text == "3"

    def test_dia_writes_label_indices(self) -> None:
        # An empty diaLabelIndsForLibraryMatch matches nothing in a DIA run.
        pg = _render(lcms_run_type="MaxDIA").find("./parameterGroups/parameterGroup")
        assert [e.text for e in pg.findall("diaLabelIndsForLibraryMatch/int")] == ["0"]
        assert pg.find("diaBatchSize").text == "50"
        assert pg.find("diaDecoyMode").text == "3"

    def test_dda_does_not_write_label_indices(self) -> None:
        pg = _render().find("./parameterGroups/parameterGroup")
        assert pg.findall("diaLabelIndsForLibraryMatch/int") == []

    def test_dia_library_paths_land_in_their_own_elements(self) -> None:
        pg = _render(lcms_run_type="MaxDIA", dia_library_type=2,
                     dia_evidence_paths=["/lib/evidence.txt"],
                     dia_msms_paths=["/lib/msms.txt"]).find("./parameterGroups/parameterGroup")
        assert [e.text for e in pg.findall("diaEvidencePaths/string")] == ["/lib/evidence.txt"]
        assert [e.text for e in pg.findall("diaMsmsPaths/string")] == ["/lib/msms.txt"]


class TestRootLevelKnobs:
    def test_optional_knobs_written_when_set(self) -> None:
        root = _render(ibaq=True, site_fdr=0.05, min_razor_peptides=2, write_mztab=True)
        assert root.find("./ibaq").text == "True"
        assert root.find("./siteFdr").text == "0.05"
        assert root.find("./minRazorPeptides").text == "2"
        assert root.find("./writeMzTab").text == "True"

    def test_unset_knobs_keep_template_values(self) -> None:
        root = _render()
        assert root.find("./ibaq").text == "False"
        assert root.find("./writeMzTab").text == "False"


class TestModeValidation:
    """MaxQuant accepts a bogus run type / label-less reporter run silently
    (verified: --dryrun plans the same jobs), so these must fail here."""

    def _params(self, **kw) -> dict:
        p = {"fasta_path": None}
        p.update(kw)
        return p

    def _ok_inputs(self, tmp_path: Path):
        raw = tmp_path / "a.raw"; raw.write_bytes(b"\x00")
        fasta = tmp_path / "db.fasta"; fasta.write_text(">x\nPEPTIDE\n")
        return (raw,), str(fasta)

    def test_rejects_unknown_run_type(self, tmp_path: Path) -> None:
        from topdown_agent.service.models import InputError
        inputs, fasta = self._ok_inputs(tmp_path)
        with pytest.raises(InputError, match="lcms_run_type"):
            checks.validate_inputs(specs.TOOL_SPECS["maxquant"], 
                inputs, {"fasta_path": fasta, "lcms_run_type": "NotARealMode"})

    def test_rejects_reporter_mode_without_plex(self, tmp_path: Path) -> None:
        from topdown_agent.service.models import InputError
        inputs, fasta = self._ok_inputs(tmp_path)
        with pytest.raises(InputError, match="isobaric_labels is empty"):
            checks.validate_inputs(specs.TOOL_SPECS["maxquant"], 
                inputs, {"fasta_path": fasta, "lcms_run_type": "Reporter MS2"})

    def test_rejects_plex_without_reporter_mode(self, tmp_path: Path) -> None:
        from topdown_agent.service.models import InputError
        inputs, fasta = self._ok_inputs(tmp_path)
        with pytest.raises(InputError, match="reporter run type"):
            checks.validate_inputs(specs.TOOL_SPECS["maxquant"], 
                inputs, {"fasta_path": fasta, "isobaric_labels": "TMT10plex"})

    def test_rejects_unknown_plex(self, tmp_path: Path) -> None:
        from topdown_agent.service.models import InputError
        inputs, fasta = self._ok_inputs(tmp_path)
        with pytest.raises(InputError, match="isobaric_labels"):
            checks.validate_inputs(specs.TOOL_SPECS["maxquant"], inputs, {
                "fasta_path": fasta, "lcms_run_type": "Reporter MS2",
                "isobaric_labels": "TMT9000plex"})

    def test_accepts_valid_reporter_run(self, tmp_path: Path) -> None:
        inputs, fasta = self._ok_inputs(tmp_path)
        checks.validate_inputs(specs.TOOL_SPECS["maxquant"], inputs, {
            "fasta_path": fasta, "lcms_run_type": "Reporter MS2",
            "isobaric_labels": "TMT10plex"})

    def test_rejects_external_dia_library_without_paths(self, tmp_path: Path) -> None:
        from topdown_agent.service.models import InputError
        inputs, fasta = self._ok_inputs(tmp_path)
        with pytest.raises(InputError, match="external library"):
            checks.validate_inputs(specs.TOOL_SPECS["maxquant"], inputs, {
                "fasta_path": fasta, "lcms_run_type": "MaxDIA", "dia_library_type": 2})

    def test_library_free_dia_needs_no_paths(self, tmp_path: Path) -> None:
        inputs, fasta = self._ok_inputs(tmp_path)
        checks.validate_inputs(specs.TOOL_SPECS["maxquant"], inputs, {
            "fasta_path": fasta, "lcms_run_type": "MaxDIA", "dia_library_type": 0})

    def test_rejects_label_mods_multiplicity_mismatch(self, tmp_path: Path) -> None:
        from topdown_agent.service.models import InputError
        inputs, fasta = self._ok_inputs(tmp_path)
        with pytest.raises(InputError, match="multiplicity"):
            checks.validate_inputs(specs.TOOL_SPECS["maxquant"], inputs, {
                "fasta_path": fasta, "multiplicity": 3, "label_mods": "|Arg10;Lys8"})

    def test_rejects_unknown_instrument(self, tmp_path: Path) -> None:
        from topdown_agent.service.models import InputError
        inputs, fasta = self._ok_inputs(tmp_path)
        with pytest.raises(InputError, match="ms_instrument"):
            checks.validate_inputs(specs.TOOL_SPECS["maxquant"], 
                inputs, {"fasta_path": fasta, "ms_instrument": "Nonsense"})


class TestFormatInstrumentCoherence:
    """Reading Bruker .d as a Thermo Orbitrap does not fail — it just detects
    features badly — so the contradiction has to be caught before the run."""

    def _inputs(self, tmp_path: Path, name: str):
        p = tmp_path / name
        if name.endswith(".d"):
            p.mkdir()
        else:
            p.write_bytes(b"\x00")
        fasta = tmp_path / "db.fasta"; fasta.write_text(">x\nPEPTIDE\n")
        return (p,), str(fasta)

    def test_bruker_d_with_default_thermo_instrument_rejected(self, tmp_path: Path) -> None:
        from topdown_agent.service.models import InputError
        inputs, fasta = self._inputs(tmp_path, "s.d")
        with pytest.raises(InputError, match="ms_instrument"):
            checks.validate_inputs(specs.TOOL_SPECS["maxquant"], inputs, {"fasta_path": fasta})

    def test_bruker_d_accepted_with_tims_run_type(self, tmp_path: Path) -> None:
        # TIMS run types select BrukerTIMS themselves.
        inputs, fasta = self._inputs(tmp_path, "s.d")
        checks.validate_inputs(specs.TOOL_SPECS["maxquant"], 
            inputs, {"fasta_path": fasta, "lcms_run_type": "TIMS-DDA"})

    def test_bruker_d_accepted_with_explicit_bruker_qtof(self, tmp_path: Path) -> None:
        # .d is also what a non-TIMS Bruker Q-TOF writes, so Standard is valid there.
        inputs, fasta = self._inputs(tmp_path, "s.d")
        checks.validate_inputs(specs.TOOL_SPECS["maxquant"], 
            inputs, {"fasta_path": fasta, "ms_instrument": "BrukerTOF"})

    def test_thermo_raw_with_bruker_instrument_rejected(self, tmp_path: Path) -> None:
        from topdown_agent.service.models import InputError
        inputs, fasta = self._inputs(tmp_path, "s.raw")
        with pytest.raises(InputError, match="ms_instrument"):
            checks.validate_inputs(specs.TOOL_SPECS["maxquant"], 
                inputs, {"fasta_path": fasta, "ms_instrument": "BrukerTIMS"})

    def test_thermo_raw_default_is_fine(self, tmp_path: Path) -> None:
        inputs, fasta = self._inputs(tmp_path, "s.raw")
        checks.validate_inputs(specs.TOOL_SPECS["maxquant"], inputs, {"fasta_path": fasta})

    def test_mzml_constrains_nothing(self, tmp_path: Path) -> None:
        # Vendor-neutral: any instrument is plausible.
        inputs, fasta = self._inputs(tmp_path, "s.mzML")
        checks.validate_inputs(specs.TOOL_SPECS["maxquant"], 
            inputs, {"fasta_path": fasta, "ms_instrument": "BrukerTIMS"})


_MQ_BIN = Path("/opt/maxquant/MaxQuant_v2.8.1.0/bin/MaxQuantCmd.dll")
_DOTNET = Path("/opt/dotnet8/dotnet")


@pytest.mark.skipif(not (_MQ_BIN.exists() and _DOTNET.exists()),
                    reason="MaxQuant binary not installed")
class TestMqparAcceptedByMaxQuant:
    """Contract test: MaxQuant must be able to READ what we render.

    `--dryrun` deserialises the mqpar and prints its job plan. It rejects a
    malformed element shape ("Could not read mqpar file"), which is exactly the
    failure mode we risk when hand-building isobaricLabels / DIA blocks. It does
    NOT check enum values or label names — those are gated in
    _validate_maxquant_inputs instead, so both layers are needed.
    """

    CASES = {
        "standard": {},
        "tmt10": {"lcms_run_type": "Reporter MS2", "isobaric_labels": "TMT10plex"},
        # TMTpro takes the complex correction-factor field set.
        "tmtpro16": {"lcms_run_type": "Reporter MS2", "isobaric_labels": "TMTpro16plex"},
        "itraq4": {"lcms_run_type": "Reporter MS2", "isobaric_labels": "iTRAQ4plex"},
        # Cys-only labels leave terminalLabel empty.
        "iodotmt6": {"lcms_run_type": "Reporter MS2", "isobaric_labels": "iodoTMT6plex"},
        "maxdia": {"lcms_run_type": "MaxDIA", "dia_library_type": 0},
        "timsdia": {"lcms_run_type": "TIMS-MaxDIA", "dia_library_type": 0},
        "timsdda": {"lcms_run_type": "TIMS-DDA"},
        "silac3": {"multiplicity": 3, "label_mods": "|Arg6;Lys4|Arg10;Lys8"},
    }

    @pytest.mark.parametrize("case", sorted(CASES))
    def test_maxquant_parses_rendered_mqpar(self, case: str, tmp_path: Path) -> None:
        import subprocess

        raw = tmp_path / "s.raw"; raw.write_bytes(b"\x00")
        fasta = tmp_path / "db.fasta"; fasta.write_text(">sp|T|T\nMKVLAAGIVGLNLGK\n")
        params = {**_render_params(), "fasta_path": str(fasta), **self.CASES[case]}
        params.pop("main_search_tol_ppm", None)
        mqpar = tmp_path / "mqpar.xml"
        mqpar.write_text(hooks_module("maxquant")._render_maxquant_mqpar(params, (raw,), tmp_path))

        proc = subprocess.run(
            [str(_DOTNET), str(_MQ_BIN), str(mqpar), "--dryrun"],
            capture_output=True, text=True, timeout=300)
        out = proc.stdout + proc.stderr
        assert "Could not read mqpar file" not in out, out[:400]
        assert "Exception" not in out, out[:400]
        # A parsed mqpar yields a numbered job table; a rejected one yields none.
        job_lines = [ln for ln in out.splitlines() if ln[:1].isdigit() and "\t" in ln]
        assert len(job_lines) > 10, f"no job plan produced:\n{out[:400]}"


class TestSpecRegistration:
    def test_registered(self) -> None:
        assert "maxquant" in specs.TOOL_SPECS
        spec = specs.TOOL_SPECS["maxquant"]
        assert spec.name == "maxquant"
        assert ".raw" in spec.supported_input_extensions
        assert spec.multi_parent.value == "optional"

    def test_defaults_render(self, tmp_path: Path) -> None:
        out = tmp_path / "o"; out.mkdir()
        raw = out / "s.raw"; raw.write_bytes(b"\x00")
        spec = specs.TOOL_SPECS["maxquant"]
        params = {k: v.default for k, v in spec.param_defs.items() if v.default is not None}
        params["fasta_path"] = "/data/db.fasta"
        params["binary_path"] = "/opt/maxquant/bin/MaxQuantCmd.dll"
        params["launcher_path"] = "/opt/dotnet8/dotnet"
        cmd = spec.build_command(params, (raw,), out)
        assert cmd[0] == "/opt/dotnet8/dotnet"
        assert cmd[-1].endswith("mqpar.xml")
