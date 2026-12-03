"""Regression suite for the 2026-07-24 top-down + MaxQuant parameter audit.

Every assertion here is pinned to something the tool itself printed, captured
while running the audit (see ``docs/topdown-参数集成审计-2026-07-24.md``):

* ``topfd --help`` / ``toppic --help``           (TopPIC suite 1.8.1, needs
  ``LD_LIBRARY_PATH=/opt/toppic-suite/lib/toppic``)
* ``FLASHDeconv --helphelp`` + ``-write_ini``    (OpenMS 3.5.0 — the INI is the
  authoritative full parameter set, 56 entries)
* ``wine {PbfGen,ProMex,MSPathFinderT}.exe --help`` (InformedProteomics 1.1.7867)
* the checked-in ``mqpar-template-2.8.1.0.xml`` field set + MaxQuant's own
  ``conf/{modifications,enzymes}.xml`` (MaxQuant 2.8.1.0)

Findings covered:

* **P0** — MSPathFinderT ``-ParamFile`` was emitted as two tokens; PRISM reads
  the leading ``/`` of an absolute path as a flag prefix and aborts with
  "Unrecognized argument name" (verified against the real binary).
* **P1** — FLASHDeconv MS3/MS4 deconvolved-spectrum TSVs were unreachable.
* **P2** — no tool in the top-down chain had an escape hatch, and MaxQuant's
  ~430 mqpar fields were reachable only through the ~50 modelled ParamDefs.

Plus the invariant that matters most: with default parameters the generated
argv / mqpar.xml are byte-for-byte what they were before this audit.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from topdown_agent.service import specs as specs_mod
from topdown_agent.service.models import ParamError
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.tooldefs import hooks_module

TD_TOOLS = ("topfd", "toppic", "flashdeconv", "pbfgen", "promex",
            "mspathfindert", "maxquant")


def _defaults(tool: str, overrides: dict | None = None) -> dict:
    spec = TOOL_SPECS[tool]  # type: ignore[index]
    params = {n: d.default for n, d in spec.param_defs.items() if d.default is not None}
    params["binary_path"] = spec.default_binary
    params.update(overrides or {})
    return params


def _mzml(tmp_path: Path, name: str = "sample.mzML") -> Path:
    p = tmp_path / name
    p.write_text("<mzML/>")
    return p


def _search_argv(built) -> list[str]:
    """MSPathFinderT's own argv: without a feature file the build is a plan whose
    last step is the search (a ProMex step with the feature map off precedes it)."""
    return list(built.main[-1].argv) if hasattr(built, "main") else built


def _msalign(tmp_path: Path) -> Path:
    p = tmp_path / "sample_ms2.msalign"
    p.write_text("BEGIN IONS\nSCANS=1\n100.0 1.0 1\nEND IONS\n")
    return p


def _fasta(tmp_path: Path) -> Path:
    p = tmp_path / "db.fasta"
    p.write_text(">sp|T|T\nMKVLAAGIVGLNLGGKR\n")
    return p


# ---------------------------------------------------------------------------
# P0 — MSPathFinderT -ParamFile


class TestMsPathFinderParamFile:
    """`-ParamFile /abs/path` makes PRISM parse `/abs` as a flag name:

        Error: Unrecognized argument name: tmp/.../pf.txt

    The equals form is accepted and the file's values are honoured. Every other
    path-bearing flag in this spec already used it; ParamFile was the outlier.
    """

    def _cmd(self, tmp_path: Path, **over: object) -> list[str]:
        out = tmp_path / "out"
        out.mkdir(exist_ok=True)
        return _search_argv(TOOL_SPECS["mspathfindert"].build_command(  # type: ignore[index]
            _defaults("mspathfindert", dict(over)),
            (_msalign(tmp_path), _fasta(tmp_path)), out,
        ))

    def test_param_file_uses_equals_form(self, tmp_path: Path) -> None:
        cmd = self._cmd(tmp_path, param_file="/data/run.ini")
        assert "-ParamFile=/data/run.ini" in cmd
        assert "-ParamFile" not in cmd  # never the bare two-token form

    def test_no_bare_absolute_path_argument(self, tmp_path: Path) -> None:
        """Nothing in the argv may be a lone '/...' token — PRISM would read
        it as a flag."""
        cmd = self._cmd(tmp_path, param_file="/data/run.ini",
                        mod_file="/data/mods.txt", scans_file="/data/scans.txt")
        strays = [a for a in cmd[2:] if a.startswith("/")]
        assert not strays, f"bare path arguments PRISM will misparse: {strays}"

    def test_param_file_absent_by_default(self, tmp_path: Path) -> None:
        assert not any(a.startswith("-ParamFile") for a in self._cmd(tmp_path))


# ---------------------------------------------------------------------------
# P1 — FLASHDeconv MS3/MS4 spectrum TSVs


class TestFlashDeconvSpecOutputs:
    """`FLASHDeconv --helphelp` lists -out_spec1..-out_spec4; only 1 and 2
    were wired, so MS3/MS4 deconvolved spectra could not be requested."""

    def _cmd(self, tmp_path: Path, **over: object) -> list[str]:
        out = tmp_path / "out"
        out.mkdir(exist_ok=True)
        return TOOL_SPECS["flashdeconv"].build_command(  # type: ignore[index]
            _defaults("flashdeconv", dict(over)), (_mzml(tmp_path),), out)

    def test_spec3_and_spec4_are_reachable(self, tmp_path: Path) -> None:
        cmd = self._cmd(tmp_path, write_spec3=True, write_spec4=True)
        i3, i4 = cmd.index("-out_spec3"), cmd.index("-out_spec4")
        assert cmd[i3 + 1].endswith("sample_spec3.tsv")
        assert cmd[i4 + 1].endswith("sample_spec4.tsv")

    def test_spec3_and_spec4_off_by_default(self, tmp_path: Path) -> None:
        cmd = self._cmd(tmp_path)
        assert "-out_spec3" not in cmd and "-out_spec4" not in cmd

    def test_all_four_spec_levels_declared(self) -> None:
        names = set(TOOL_SPECS["flashdeconv"].param_defs)  # type: ignore[index]
        assert {"write_spec1", "write_spec2", "write_spec3", "write_spec4"} <= names


# ---------------------------------------------------------------------------
# P2 — escape hatches


class TestEscapeHatches:
    @pytest.mark.parametrize("tool", TD_TOOLS)
    def test_every_top_down_tool_has_a_hatch(self, tool: str) -> None:
        names = set(TOOL_SPECS[tool].param_defs)  # type: ignore[index]
        assert names & {"extra_cmdline", "extra_mqpar"}, tool

    @pytest.mark.parametrize("tool", TD_TOOLS)
    def test_hatch_is_not_core(self, tool: str) -> None:
        spec = TOOL_SPECS[tool]  # type: ignore[index]
        for name in ("extra_cmdline", "extra_mqpar"):
            pd = spec.param_defs.get(name)
            assert pd is None or not pd.primary, f"{tool}.{name} advertised as core"

    def test_topfd_hatch_precedes_the_positional_input(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        mz = _mzml(tmp_path)
        cmd = TOOL_SPECS["topfd"].build_command(  # type: ignore[index]
            _defaults("topfd", {"extra_cmdline": "--future-flag 7"}), (mz,), out)
        assert cmd[-3:] == ["--future-flag", "7", str(mz)]

    def test_toppic_hatch_precedes_both_positionals(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        msa, fas = _msalign(tmp_path), _fasta(tmp_path)
        cmd = TOOL_SPECS["toppic"].build_command(  # type: ignore[index]
            _defaults("toppic", {"extra_cmdline": "--future-flag 7"}), (msa, fas), out)
        assert cmd[-4:] == ["--future-flag", "7", str(fas), str(msa)]

    def test_flashdeconv_hatch_appended(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        cmd = TOOL_SPECS["flashdeconv"].build_command(  # type: ignore[index]
            _defaults("flashdeconv", {"extra_cmdline": "-instance 2"}),
            (_mzml(tmp_path),), out)
        assert cmd[-2:] == ["-instance", "2"]

    @pytest.mark.parametrize("tool", ("pbfgen", "promex"))
    def test_informed_proteomics_hatch_appended(self, tool: str, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        cmd = TOOL_SPECS[tool].build_command(  # type: ignore[index]
            _defaults(tool, {"extra_cmdline": "-ms1ft=."}), (_mzml(tmp_path),), out)
        assert cmd[-1] == "-ms1ft=."

    def test_mspathfindert_hatch_appended(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        cmd = _search_argv(TOOL_SPECS["mspathfindert"].build_command(  # type: ignore[index]
            _defaults("mspathfindert", {"extra_cmdline": "-CreateParamFile=x.txt"}),
            (_msalign(tmp_path), _fasta(tmp_path)), out))
        assert cmd[-1] == "-CreateParamFile=x.txt"

    def test_hatch_rejects_unbalanced_quotes(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(ParamError):
            TOOL_SPECS["topfd"].build_command(  # type: ignore[index]
                _defaults("topfd", {"extra_cmdline": "--a 'unterminated"}),
                (_mzml(tmp_path),), out)


# ---------------------------------------------------------------------------
# MaxQuant


def _render(params_over: dict, tmp_path: Path) -> ET.Element:
    raw = tmp_path / "a.raw"
    raw.write_bytes(b"x")
    params = _defaults("maxquant", {"fasta_path": str(_fasta(tmp_path))})
    params.update(params_over)
    xml = hooks_module("maxquant")._render_maxquant_mqpar(params, (raw,), tmp_path)
    return ET.fromstring(xml)


class TestMaxQuantExtraMqpar:
    def test_patches_a_root_field(self, tmp_path: Path) -> None:
        root = _render({"extra_mqpar": "pvalThres = 0.001"}, tmp_path)
        assert root.findtext("./pvalThres") == "0.001"

    def test_patches_every_parameter_group(self, tmp_path: Path) -> None:
        root = _render(
            {"extra_mqpar": "parameterGroups/parameterGroup/maxCharge = 5"}, tmp_path)
        groups = root.findall("./parameterGroups/parameterGroup")
        assert groups and all(g.findtext("maxCharge") == "5" for g in groups)

    def test_overrides_a_modelled_param(self, tmp_path: Path) -> None:
        """The hatch is applied last, so it wins over first-class params."""
        root = _render({"threads": 8, "extra_mqpar": "numThreads = 32"}, tmp_path)
        assert root.findtext("./numThreads") == "32"

    def test_reaches_a_field_no_paramdef_models(self, tmp_path: Path) -> None:
        """The fragment-tolerance block is deliberately not modelled (blanket
        overwrites hung the search); it must still be reachable."""
        root = _render(
            {"extra_mqpar": "msmsParamsArray/msmsParams/Deisotope = False"}, tmp_path)
        assert root.findtext("./msmsParamsArray/msmsParams/Deisotope") == "False"

    def test_multiple_entries_and_comments(self, tmp_path: Path) -> None:
        root = _render(
            {"extra_mqpar": "# tune\npvalThres = 0.001\nrtShift = True"}, tmp_path)
        assert root.findtext("./pvalThres") == "0.001"
        assert root.findtext("./rtShift") == "True"

    def test_unmatched_path_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ParamError, match="matches no element"):
            _render({"extra_mqpar": "noSuchField = 1"}, tmp_path)

    def test_malformed_entry_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ParamError, match="key = value"):
            _render({"extra_mqpar": "numThreads 32"}, tmp_path)


class TestMaxQuantNamesMatchTheBinary:
    """Names we write into mqpar must exist in MaxQuant's own conf/*.xml —
    an unknown modification title is silently unmatched, not an error."""

    CONF = Path("/opt/maxquant/MaxQuant_v2.8.1.0/bin/conf")

    def _titles(self, filename: str, tag: str) -> set[str]:
        path = self.CONF / filename
        if not path.is_file():
            pytest.skip(f"MaxQuant conf not installed: {path}")
        return {e.get("title") for e in ET.parse(path).getroot().iter(tag)}

    def test_enzymes_are_real(self) -> None:
        known = self._titles("enzymes.xml", "enzyme")
        unknown = [e for e in specs_mod.TOOL_SPECS["maxquant"].param_defs["enzyme"].enum_values if e not in known]
        assert not unknown, f"enzyme names MaxQuant does not know: {unknown}"

    def test_isobaric_channel_labels_are_real(self) -> None:
        known = self._titles("modifications.xml", "modification")
        unknown = sorted({
            name
            for plex in hooks_module("maxquant")._MQ_PLEXES
            for pair in hooks_module("maxquant")._mq_isobaric_channels(plex)
            for name in pair
            if name and name not in known
        })
        assert not unknown, f"label names MaxQuant does not know: {unknown}"

    def test_default_modifications_are_real(self) -> None:
        known = self._titles("modifications.xml", "modification")
        defs = TOOL_SPECS["maxquant"].param_defs  # type: ignore[index]
        for key in ("fixed_mods", "variable_mods"):
            for mod in hooks_module("maxquant")._mq_split_mods(defs[key].default):
                assert mod in known, f"{key} default names unknown mod {mod!r}"


class TestMaxQuantXPathsResolve:
    """`_mq_set_text` is a no-op when the path is absent, so a typo'd field
    name would silently do nothing — the same class of bug the bottom-up audit
    found in PTM-Shepherd's `glyco_mode`."""

    def test_every_rendered_path_exists_in_the_template(self, tmp_path: Path) -> None:
        root = _render({}, tmp_path)
        pg = root.find("./parameterGroups/parameterGroup")
        assert pg is not None
        missing = [f for d in hooks_module("maxquant")._MQ_RUN_TYPE_DEFAULTS.values()
                   for f in d if pg.find(f) is None]
        assert not missing, f"run-type default fields absent from mqpar: {missing}"

    @pytest.mark.parametrize("run_type", sorted(hooks_module("maxquant")._MQ_RUN_TYPE_DEFAULTS))
    def test_run_type_defaults_are_written(self, run_type: str, tmp_path: Path) -> None:
        over: dict = {"lcms_run_type": run_type}
        if run_type in hooks_module("maxquant")._MQ_REPORTER_RUN_TYPES:
            over["isobaric_labels"] = "TMT10plex"
        root = _render(over, tmp_path)
        pg = root.find("./parameterGroups/parameterGroup")
        assert pg is not None and pg.findtext("lcmsRunType") == run_type
        for field, value in hooks_module("maxquant")._MQ_RUN_TYPE_DEFAULTS[run_type].items():
            assert pg.findtext(field) == value, f"{run_type}: {field} not applied"


# ---------------------------------------------------------------------------
# Version metadata + behaviour invariance


class TestVersionMetadata:
    """Spec version vs what the binary prints (audit §2)."""

    EXPECTED = {
        "topfd": "1.8.1", "toppic": "1.8.1", "flashdeconv": "3.5.0",
        "pbfgen": "1.1.7867", "promex": "1.1.7867", "mspathfindert": "1.1.7867",
        "maxquant": "2.8.1.0",
    }

    @pytest.mark.parametrize("tool", TD_TOOLS)
    def test_version_matches_the_installed_binary(self, tool: str) -> None:
        assert TOOL_SPECS[tool].version == self.EXPECTED[tool]  # type: ignore[index]


class TestDefaultsUnchanged:
    """Nothing added by this audit may alter a default run: every new param is
    off/None by default and the hatches contribute no argv."""

    # argv produced by the pre-audit code with spec-default params (threads
    # defaults to None in spec; ToolService supplies deployment default_threads).
    TOPFD_FLAGS = ["-a", "FILE", "-c", "30", "-m", "70000.0", "-e", "0.02",
                   "-r", "3.0", "-s", "1.0", "-w", "3.0", "-v", "0.0",
                   "-t", "0.1", "-b", "1", "-l", "2.5"]
    TOPPIC_FLAGS = ["-a", "FILE"]
    FLASHDECONV_TAIL: list[str] = []

    def test_topfd_default_argv(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        mz = _mzml(tmp_path)
        cmd = TOOL_SPECS["topfd"].build_command(_defaults("topfd"), (mz,), out)  # type: ignore[index]
        assert cmd == ["topfd", *self.TOPFD_FLAGS, str(mz)]

    def test_toppic_default_argv(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        msa, fas = _msalign(tmp_path), _fasta(tmp_path)
        cmd = TOOL_SPECS["toppic"].build_command(  # type: ignore[index]
            _defaults("toppic", {"no_topfd_feature": True}), (msa, fas), out)
        assert cmd == ["toppic", *self.TOPPIC_FLAGS, "-x", str(fas), str(msa)]

    def test_flashdeconv_default_argv(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        mz = _mzml(tmp_path)
        cmd = TOOL_SPECS["flashdeconv"].build_command(  # type: ignore[index]
            _defaults("flashdeconv"), (mz,), out)
        assert cmd == [
            "FLASHDeconv",
            "-in", str(mz),
            "-out", str(out / "sample.tsv"),
            "-out_msalign1", str(out / "sample_ms1.msalign"),
            "-out_msalign2", str(out / "sample_ms2.msalign"),
            "-out_feature1", str(out / "sample_ms1.feature"),
            "-out_feature2", str(out / "sample_ms2.feature"),
            *self.FLASHDECONV_TAIL,
        ]

    def test_pbfgen_default_argv(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        mz = _mzml(tmp_path)
        cmd = TOOL_SPECS["pbfgen"].build_command(_defaults("pbfgen"), (mz,), out)  # type: ignore[index]
        assert cmd == ["/opt/InformedProteomics/PbfGen.exe", f"-i={mz}", f"-o={out}"]

    def test_promex_default_argv(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        pbf = tmp_path / "a.pbf"
        pbf.write_bytes(b"x")
        cmd = TOOL_SPECS["promex"].build_command(_defaults("promex"), (pbf,), out)  # type: ignore[index]
        # D160: -o is always "." (the node's own output_dir doubles as the
        # process cwd); -i stays absolute here because pbf is not staged
        # into out (this call skips the runner's staging step).
        assert cmd == ["/opt/InformedProteomics/ProMex.exe", f"-i={pbf}", "-o=.",
                       "-FeatureMap:false"]

    def test_mspathfindert_default_argv(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        msa, fas = _msalign(tmp_path), _fasta(tmp_path)
        built = TOOL_SPECS["mspathfindert"].build_command(  # type: ignore[index]
            _defaults("mspathfindert"), (msa, fas), out)
        # No feature file: ProMex (map off) runs first, its .ms1ft feeds the search step.
        assert built.main[0].argv[0] == "/opt/InformedProteomics/ProMex.exe"
        cmd = _search_argv(built)
        # D160: -o is always "." (the node's own output_dir doubles as the
        # process cwd); -i/-d stay absolute here because msa/fas are not
        # staged into out (this call skips the runner's staging step).
        assert cmd == [
            "/opt/InformedProteomics/MSPathFinderT.exe",
            f"-i={msa}", f"-d={fas}", "-FeatureFile=sample_ms2.ms1ft", "-o=.",
            "-tda", "1",
            "-PMTolerance", "10.0", "-FragTolerance", "10.0",
            "-MinLength", "21", "-MaxLength", "500",
            "-MinCharge", "2", "-MaxCharge", "50",
            "-MinFragCharge", "1", "-MaxFragCharge", "20",
            "-MinMass", "3000.0", "-MaxMass", "50000.0",
            # P0-4 fix round 1: a rerun in the same directory must search again, not
            # keep results of other parameters ("exists; skipping target search").
            "-overwrite:true",
        ]

    def test_maxquant_default_mqpar_is_unaffected_by_the_hatch(self, tmp_path: Path) -> None:
        raw = tmp_path / "a.raw"
        raw.write_bytes(b"x")
        base = _defaults("maxquant", {"fasta_path": str(_fasta(tmp_path))})
        without = hooks_module("maxquant")._render_maxquant_mqpar(base, (raw,), tmp_path)
        with_empty = hooks_module("maxquant")._render_maxquant_mqpar(
            {**base, "extra_mqpar": ""}, (raw,), tmp_path)
        assert without == with_empty
