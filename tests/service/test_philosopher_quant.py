"""philosopher freequant / labelquant / abacus specs (audit P1-12).

These three subcommands share one architectural quirk: philosopher passes
state between subcommands through a workspace's `.meta/*.bin`, not through
the TSVs. So the quant nodes seed their own workspace from the upstream
philosopher-report step and abacus takes experiment *directories*
positionally. The recipes here were verified against philosopher v5.1.0 on a
real filtered workspace (see the section comment in service/specs.py); these
tests pin the argv/validation contract that the real run exercised.

`subprocess.run` is monkeypatched throughout — `philosopher workspace --init`
is the plan's preparation, carried out here as the runner would
(tests/service/_plans.carry_out), and we test argv, not binaries.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from tests._links import is_link
from tests.service._plans import carry_out, chain, main_argvs, the_argv
from topdown_agent.service.connection_rules import (
    BU_CONNECTION_RULES,
    BU_TOOLS,
    is_connection_allowed,
)
from topdown_agent.service.models import (
    InputError,
    MultiParentPolicy,
    ParamError,
)
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service import checks

CORE_PARAMS = {n: tuple(k for k, p in s.param_defs.items() if p.primary) for n, s in TOOL_SPECS.items()}

BINARY = "/opt/fragpipe-tools/philosopher/philosopher"


def _defaults(spec, overrides: dict | None = None) -> dict:
    base = {n: pd.default for n, pd in spec.param_defs.items() if pd.default is not None}
    if overrides:
        base.update(overrides)
    return base


@pytest.fixture
def stub_subprocess(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    calls: list[tuple] = []

    def fake_run(cmd, **kwargs):  # type: ignore[no-untyped-def]
        calls.append((tuple(cmd), kwargs.get("cwd")))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls


def _report_dir(tmp_path: Path, name: str = "report", *, meta: bool = True) -> Path:
    """A stand-in for a completed philosopher-report step directory."""
    d = tmp_path / name
    d.mkdir()
    (d / "psm.tsv").write_text("Spectrum\tPeptide\n")
    (d / "peptide.tsv").write_text("Peptide\n")
    if meta:
        metadir = d / ".meta"
        metadir.mkdir()
        for b in ("meta.bin", "psm.bin", "pep.bin", "ion.bin", "pro.bin"):
            (metadir / b).write_bytes(b"\x00")
    return d


def _build(spec, params, inputs, out):
    """build_command, then what the runner does before the programs run."""
    cmd = carry_out(spec.build_command(params, inputs, out), out)
    return the_argv(cmd) if spec is TOOL_SPECS["abacus"] else cmd


def _mzml(tmp_path: Path, name: str = "sample.mzML") -> Path:
    p = tmp_path / name
    p.write_text("<mzML/>")
    return p


def _chain(cmd) -> dict[str, list[str]]:
    """A step plan's programs as {subcommand: argv}."""
    return {argv[1]: argv for argv in main_argvs(cmd)}


# ── registration ────────────────────────────────────────────────────────────

class TestRegistration:
    @pytest.mark.parametrize("tool", ["freequant", "labelquant", "abacus"])
    def test_registered(self, tool: str) -> None:
        assert tool in TOOL_SPECS
        assert tool in CORE_PARAMS

    @pytest.mark.parametrize("tool", ["freequant", "labelquant", "abacus"])
    def test_core_params_exist(self, tool: str) -> None:
        spec = TOOL_SPECS[tool]  # type: ignore[index]
        assert set(CORE_PARAMS[tool]) <= set(spec.param_defs)

    @pytest.mark.parametrize("tool", ["freequant", "labelquant", "abacus"])
    def test_escape_hatch(self, tool: str) -> None:
        assert "extra_cmdline" in TOOL_SPECS[tool].param_defs  # type: ignore[index]

    def test_multi_parent_policies(self) -> None:
        # quant nodes: report parent + 1..N spectra parents (like IonQuant).
        assert TOOL_SPECS["freequant"].multi_parent == MultiParentPolicy.OPTIONAL
        assert TOOL_SPECS["labelquant"].multi_parent == MultiParentPolicy.OPTIONAL
        # abacus is a pure merge node — philosopher refuses < 2 datasets.
        assert TOOL_SPECS["abacus"].multi_parent == MultiParentPolicy.REQUIRED

    def test_philosopher_binary(self) -> None:
        for spec in (TOOL_SPECS["freequant"], TOOL_SPECS["labelquant"], TOOL_SPECS["abacus"]):
            assert spec.default_binary.endswith("philosopher")
            assert spec.version == "5.1.0"


# ── freequant ───────────────────────────────────────────────────────────────

class TestFreequantCommand:
    def test_workspace_init_side_effect(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        rep = _report_dir(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        _build(TOOL_SPECS["freequant"], 
            _defaults(TOOL_SPECS["freequant"]), (rep / "psm.tsv", _mzml(tmp_path)), out,
        )
        assert any(c[0][-3:] == ("workspace", "--init", "--nocheck")
                   and c[1] == str(out) for c in stub_subprocess)

    def test_seeds_meta_bins_without_meta_bin(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        """meta.bin holds absolute paths — copying it makes philosopher write
        its reports back into the parent step's directory (verified on 5.1.0)."""
        rep = _report_dir(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        _build(TOOL_SPECS["freequant"], 
            _defaults(TOOL_SPECS["freequant"]), (rep / "psm.tsv", _mzml(tmp_path)), out,
        )
        copied = {p.name for p in (out / ".meta").iterdir()}
        assert {"psm.bin", "pep.bin", "ion.bin", "pro.bin"} <= copied
        assert "meta.bin" not in copied

    def test_stages_spectra_and_points_dir_at_cwd(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        rep = _report_dir(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        mz = _mzml(tmp_path)
        cmd = _build(TOOL_SPECS["freequant"], 
            _defaults(TOOL_SPECS["freequant"]), (rep / "psm.tsv", mz), out,
        )
        assert is_link(out / mz.name)
        argv = _chain(cmd)["freequant"]
        assert argv[argv.index("--dir") + 1] == "."

    def test_defaults(self, tmp_path: Path, stub_subprocess: list[tuple]) -> None:
        rep = _report_dir(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = _build(TOOL_SPECS["freequant"], 
            _defaults(TOOL_SPECS["freequant"]), (rep / "psm.tsv", _mzml(tmp_path)), out,
        )
        argv = _chain(cmd)["freequant"]
        assert argv[argv.index("--ptw") + 1] == "0.4"     # philosopher default
        assert argv[argv.index("--tol") + 1] == "10.0"    # philosopher default
        assert "--faims" not in argv
        assert "--raw" not in argv

    def test_all_flags(self, tmp_path: Path, stub_subprocess: list[tuple]) -> None:
        rep = _report_dir(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = _build(TOOL_SPECS["freequant"], 
            _defaults(TOOL_SPECS["freequant"], {"ptw": 1.5, "tol": 20, "faims": True,
                                       "read_raw": True}),
            (rep / "psm.tsv", _mzml(tmp_path)), out,
        )
        argv = _chain(cmd)["freequant"]
        assert argv[argv.index("--ptw") + 1] == "1.5"
        assert argv[argv.index("--tol") + 1] == "20.0"
        assert "--faims" in argv
        assert "--raw" in argv

    def test_chains_report(self, tmp_path: Path, stub_subprocess: list[tuple]) -> None:
        """Without the report stage the quant values would stay inside .meta."""
        rep = _report_dir(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = _build(TOOL_SPECS["freequant"], 
            _defaults(TOOL_SPECS["freequant"]), (rep / "psm.tsv", _mzml(tmp_path)), out,
        )
        stages = _chain(cmd)
        assert set(stages) == {"freequant", "report"}
        assert chain(cmd).index("freequant") < chain(cmd).index("report")

    def test_extra_cmdline(self, tmp_path: Path, stub_subprocess: list[tuple]) -> None:
        rep = _report_dir(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = _build(TOOL_SPECS["freequant"], 
            _defaults(TOOL_SPECS["freequant"], {"extra_cmdline": "--future 'a b'"}),
            (rep / "psm.tsv", _mzml(tmp_path)), out,
        )
        argv = _chain(cmd)["freequant"]
        assert argv[-2:] == ["--future", "a b"]

    def test_extra_cmdline_unbalanced_quotes(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        rep = _report_dir(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        with pytest.raises(ParamError):
            _build(TOOL_SPECS["freequant"], 
                _defaults(TOOL_SPECS["freequant"], {"extra_cmdline": "--x 'oops"}),
                (rep / "psm.tsv", _mzml(tmp_path)), out,
            )

    def test_reversed_input_order(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        """Inputs arrive in parent-edge order; mzML may come first."""
        rep = _report_dir(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = _build(TOOL_SPECS["freequant"], 
            _defaults(TOOL_SPECS["freequant"]), (_mzml(tmp_path), rep / "psm.tsv"), out,
        )
        assert "freequant" in _chain(cmd)
        assert (out / ".meta" / "psm.bin").exists()


class TestFreequantValidateInputs:
    def test_accepts_report_plus_spectra(self, tmp_path: Path) -> None:
        rep = _report_dir(tmp_path)
        checks.validate_inputs(TOOL_SPECS["freequant"], (rep / "psm.tsv", _mzml(tmp_path)), {})

    def test_rejects_missing_spectra(self, tmp_path: Path) -> None:
        rep = _report_dir(tmp_path)
        with pytest.raises(InputError, match="spectra"):
            checks.validate_inputs(TOOL_SPECS["freequant"], (rep / "psm.tsv",), {})

    def test_rejects_missing_report(self, tmp_path: Path) -> None:
        with pytest.raises(InputError, match="psm.tsv"):
            checks.validate_inputs(TOOL_SPECS["freequant"], (_mzml(tmp_path),), {})

    def test_rejects_report_without_workspace(self, tmp_path: Path) -> None:
        """A psm.tsv copied out of its step directory carries no filter state."""
        rep = _report_dir(tmp_path, meta=False)
        with pytest.raises(InputError, match="workspace"):
            checks.validate_inputs(TOOL_SPECS["freequant"], (rep / "psm.tsv", _mzml(tmp_path)), {})

    def test_rejects_two_experiments(self, tmp_path: Path) -> None:
        """One quant node = one experiment; two report parents would silently
        quantify only the first."""
        e1 = _report_dir(tmp_path, "exp1")
        e2 = _report_dir(tmp_path, "exp2")
        with pytest.raises(InputError, match="one experiment at a time"):
            checks.validate_inputs(TOOL_SPECS["freequant"], 
                (e1 / "psm.tsv", e2 / "psm.tsv", _mzml(tmp_path)), {},
            )

    def test_rejects_nonexistent_file(self, tmp_path: Path) -> None:
        rep = _report_dir(tmp_path)
        with pytest.raises(InputError, match="does not exist"):
            checks.validate_inputs(TOOL_SPECS["freequant"], 
                (rep / "psm.tsv", tmp_path / "ghost.mzML"), {},
            )


# ── labelquant ──────────────────────────────────────────────────────────────

class TestLabelquantCommand:
    def _build(self, tmp_path: Path, overrides: dict | None = None) -> list[str]:
        rep = _report_dir(tmp_path)
        out = tmp_path / "out"
        out.mkdir(exist_ok=True)
        return _build(TOOL_SPECS["labelquant"], 
            _defaults(TOOL_SPECS["labelquant"], overrides),
            (rep / "psm.tsv", _mzml(tmp_path)), out,
        )

    def test_defaults_match_philosopher(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        argv = _chain(self._build(tmp_path))["labelquant"]
        assert argv[argv.index("--dir") + 1] == "."
        assert argv[argv.index("--level") + 1] == "2"
        assert argv[argv.index("--minprob") + 1] == "0.7"
        assert argv[argv.index("--purity") + 1] == "0.5"
        assert argv[argv.index("--tol") + 1] == "20.0"
        # No philosopher default → not emitted unless the user sets them.
        for flag in ("--brand", "--plex", "--annot", "--removelow",
                     "--uniqueonly", "--bestpsm", "--raw"):
            assert flag not in argv

    def test_brand_plex_annotation(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        ann = tmp_path / "annotation.txt"
        ann.write_text("126 sample1\n")
        argv = _chain(self._build(tmp_path, {
            "brand": "tmt", "plex": "16", "annotation_file": str(ann),
        }))["labelquant"]
        assert argv[argv.index("--brand") + 1] == "tmt"
        assert argv[argv.index("--plex") + 1] == "16"
        assert argv[argv.index("--annot") + 1] == str(ann)

    def test_numeric_and_boolean_flags(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        argv = _chain(self._build(tmp_path, {
            "level": 3, "minprob": 0.9, "purity": 0.6, "tol": 15,
            "removelow": 0.05, "uniqueonly": True, "bestpsm": True,
            "read_raw": True,
        }))["labelquant"]
        assert argv[argv.index("--level") + 1] == "3"
        assert argv[argv.index("--minprob") + 1] == "0.9"
        assert argv[argv.index("--purity") + 1] == "0.6"
        assert argv[argv.index("--tol") + 1] == "15.0"
        assert argv[argv.index("--removelow") + 1] == "0.05"
        assert "--uniqueonly" in argv
        assert "--bestpsm" in argv
        assert "--raw" in argv

    def test_chains_report(self, tmp_path: Path, stub_subprocess: list[tuple]) -> None:
        assert set(_chain(self._build(tmp_path))) == {"labelquant", "report"}

    def test_extra_cmdline(self, tmp_path: Path, stub_subprocess: list[tuple]) -> None:
        argv = _chain(self._build(tmp_path, {"extra_cmdline": "--newflag 7"}))["labelquant"]
        assert argv[-2:] == ["--newflag", "7"]

    def test_seeds_workspace(self, tmp_path: Path, stub_subprocess: list[tuple]) -> None:
        self._build(tmp_path)
        copied = {p.name for p in (tmp_path / "out" / ".meta").iterdir()}
        assert "psm.bin" in copied and "meta.bin" not in copied


class TestLabelquantValidateInputs:
    def test_accepts(self, tmp_path: Path) -> None:
        rep = _report_dir(tmp_path)
        checks.validate_inputs(TOOL_SPECS["labelquant"], (rep / "psm.tsv", _mzml(tmp_path)), {})

    def test_rejects_missing_annotation_file(self, tmp_path: Path) -> None:
        rep = _report_dir(tmp_path)
        with pytest.raises(InputError, match="annotation file"):
            checks.validate_inputs(TOOL_SPECS["labelquant"], 
                (rep / "psm.tsv", _mzml(tmp_path)),
                {"annotation_file": str(tmp_path / "nope.txt")},
            )

    def test_rejects_report_without_workspace(self, tmp_path: Path) -> None:
        rep = _report_dir(tmp_path, meta=False)
        with pytest.raises(InputError, match="workspace"):
            checks.validate_inputs(TOOL_SPECS["labelquant"], (rep / "psm.tsv", _mzml(tmp_path)), {})


# ── abacus ──────────────────────────────────────────────────────────────────

def _abacus_inputs(tmp_path: Path, *, peptide: bool = False) -> tuple[Path, ...]:
    e1 = _report_dir(tmp_path, "exp1")
    e2 = _report_dir(tmp_path, "exp2")
    prot = tmp_path / "combined.prot.xml"
    prot.write_text("<protein_summary/>")
    inputs = [e1 / "psm.tsv", e1 / "peptide.tsv", e2 / "psm.tsv", prot]
    if peptide:
        pep = tmp_path / "interact.iproph.pep.xml"
        pep.write_text("<msms_pipeline_analysis/>")
        inputs.append(pep)
    return tuple(inputs)


class TestAbacusCommand:
    def test_workspace_init_and_positional_dirs(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        out = tmp_path / "out"; out.mkdir()
        cmd = _build(TOOL_SPECS["abacus"], 
            _defaults(TOOL_SPECS["abacus"]), _abacus_inputs(tmp_path), out,
        )
        assert any(c[0][-3:] == ("workspace", "--init", "--nocheck")
                   for c in stub_subprocess)
        assert cmd[1] == "abacus"
        # Experiment dirs are trailing positional args, deduped per directory
        # (a philosopher-report parent contributes psm/peptide/... from one dir).
        assert cmd[-2:] == [str(tmp_path / "exp1"), str(tmp_path / "exp2")]

    def test_stages_combined_prot_xml(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        """abacus looks the combined XMLs up by exact filename in its cwd."""
        out = tmp_path / "out"; out.mkdir()
        _build(TOOL_SPECS["abacus"], 
            _defaults(TOOL_SPECS["abacus"]), _abacus_inputs(tmp_path), out,
        )
        assert is_link(out / "combined.prot.xml")

    def test_stages_combined_pep_xml_when_peptide(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        out = tmp_path / "out"; out.mkdir()
        cmd = _build(TOOL_SPECS["abacus"], 
            _defaults(TOOL_SPECS["abacus"], {"peptide": True}),
            _abacus_inputs(tmp_path, peptide=True), out,
        )
        assert is_link(out / "combined.pep.xml")
        assert "--peptide" in cmd

    def test_defaults(self, tmp_path: Path, stub_subprocess: list[tuple]) -> None:
        out = tmp_path / "out"; out.mkdir()
        cmd = _build(TOOL_SPECS["abacus"], 
            _defaults(TOOL_SPECS["abacus"]), _abacus_inputs(tmp_path), out,
        )
        assert cmd[cmd.index("--tag") + 1] == "rev_"
        assert cmd[cmd.index("--pepProb") + 1] == "0.5"   # philosopher default
        assert cmd[cmd.index("--prtProb") + 1] == "0.9"   # philosopher default
        assert "--protein" in cmd
        for flag in ("--peptide", "--razor", "--picked", "--labels",
                     "--uniqueonly", "--full", "--reprint", "--plex"):
            assert flag not in cmd

    def test_all_flags(self, tmp_path: Path, stub_subprocess: list[tuple]) -> None:
        out = tmp_path / "out"; out.mkdir()
        cmd = _build(TOOL_SPECS["abacus"], 
            _defaults(TOOL_SPECS["abacus"], {
                "peptide": True, "decoy_prefix": "DECOY_", "pep_prob": 0.7,
                "prot_prob": 0.95, "razor": True, "picked": True, "labels": True,
                "plex": "16", "uniqueonly": True, "full": True, "reprint": True,
            }),
            _abacus_inputs(tmp_path, peptide=True), out,
        )
        assert cmd[cmd.index("--tag") + 1] == "DECOY_"
        assert cmd[cmd.index("--pepProb") + 1] == "0.7"
        assert cmd[cmd.index("--prtProb") + 1] == "0.95"
        assert cmd[cmd.index("--plex") + 1] == "16"
        for flag in ("--protein", "--peptide", "--razor", "--picked", "--labels",
                     "--uniqueonly", "--full", "--reprint"):
            assert flag in cmd

    def test_plex_only_with_labels(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        out = tmp_path / "out"; out.mkdir()
        cmd = _build(TOOL_SPECS["abacus"], 
            _defaults(TOOL_SPECS["abacus"], {"plex": "11"}), _abacus_inputs(tmp_path), out,
        )
        assert "--plex" not in cmd

    def test_extra_cmdline_before_positional_dirs(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        out = tmp_path / "out"; out.mkdir()
        cmd = _build(TOOL_SPECS["abacus"], 
            _defaults(TOOL_SPECS["abacus"], {"extra_cmdline": "--newflag"}),
            _abacus_inputs(tmp_path), out,
        )
        assert cmd.index("--newflag") < cmd.index(str(tmp_path / "exp1"))

    def test_requires_a_report_level(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        out = tmp_path / "out"; out.mkdir()
        with pytest.raises(ParamError, match="protein=True"):
            _build(TOOL_SPECS["abacus"], 
                _defaults(TOOL_SPECS["abacus"], {"protein": False, "peptide": False}),
                _abacus_inputs(tmp_path), out,
            )

    def test_protein_needs_prot_xml(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        out = tmp_path / "out"; out.mkdir()
        inputs = tuple(p for p in _abacus_inputs(tmp_path)
                       if not p.name.endswith(".prot.xml"))
        with pytest.raises(InputError, match="combined.prot.xml"):
            _build(TOOL_SPECS["abacus"], _defaults(TOOL_SPECS["abacus"]), inputs, out)

    def test_peptide_needs_pep_xml(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        out = tmp_path / "out"; out.mkdir()
        with pytest.raises(InputError, match="combined.pep.xml"):
            _build(TOOL_SPECS["abacus"], 
                _defaults(TOOL_SPECS["abacus"], {"peptide": True}),
                _abacus_inputs(tmp_path), out,
            )


class TestAbacusValidateInputs:
    def test_accepts_two_experiments(self, tmp_path: Path) -> None:
        checks.validate_inputs(TOOL_SPECS["abacus"], _abacus_inputs(tmp_path), _defaults(TOOL_SPECS["abacus"]))

    def test_rejects_single_experiment(self, tmp_path: Path) -> None:
        e1 = _report_dir(tmp_path, "exp1")
        prot = tmp_path / "combined.prot.xml"; prot.write_text("<x/>")
        with pytest.raises(InputError, match="at least two datasets"):
            checks.validate_inputs(TOOL_SPECS["abacus"], (e1 / "psm.tsv", prot), _defaults(TOOL_SPECS["abacus"]))

    def test_rejects_dataset_without_workspace(self, tmp_path: Path) -> None:
        e1 = _report_dir(tmp_path, "exp1")
        e2 = _report_dir(tmp_path, "exp2", meta=False)
        prot = tmp_path / "combined.prot.xml"; prot.write_text("<x/>")
        with pytest.raises(InputError, match="not a philosopher workspace"):
            checks.validate_inputs(TOOL_SPECS["abacus"], 
                (e1 / "psm.tsv", e2 / "psm.tsv", prot), _defaults(TOOL_SPECS["abacus"]),
            )

    def test_rejects_missing_prot_xml(self, tmp_path: Path) -> None:
        inputs = tuple(p for p in _abacus_inputs(tmp_path)
                       if not p.name.endswith(".prot.xml"))
        with pytest.raises(InputError, match="combined.prot.xml"):
            checks.validate_inputs(TOOL_SPECS["abacus"], inputs, _defaults(TOOL_SPECS["abacus"]))

    def test_rejects_missing_pep_xml(self, tmp_path: Path) -> None:
        with pytest.raises(InputError, match="combined.pep.xml"):
            checks.validate_inputs(TOOL_SPECS["abacus"], 
                _abacus_inputs(tmp_path), _defaults(TOOL_SPECS["abacus"], {"peptide": True}),
            )


# ── connection rules: backend ↔ frontend single source ─────────────────────

CONNECTION_SCHEMA = (
    Path(__file__).resolve().parents[2]
    / "topdown_agent/schemas/dag-connections.json"
)

NEW_EDGES = (
    ("philosopher-report", "freequant"),
    ("philosopher-report", "labelquant"),
    ("philosopher-report", "abacus"),
    ("msconvert", "freequant"),
    ("msconvert", "labelquant"),
    ("proteinprophet", "abacus"),
    ("iprophet", "abacus"),
    ("freequant", "abacus"),
    ("labelquant", "abacus"),
    ("labelquant", "tmtintegrator"),
)


class TestConnectionRules:
    @pytest.mark.parametrize("tool", ["freequant", "labelquant", "abacus"])
    def test_in_bu_tools(self, tool: str) -> None:
        assert tool in BU_TOOLS

    @pytest.mark.parametrize("ft,tt", NEW_EDGES)
    def test_allowed(self, ft: str, tt: str) -> None:
        assert is_connection_allowed(ft, tt)

    @pytest.mark.parametrize("ft,tt", [
        ("msconvert", "abacus"),            # abacus 不吃谱图
        ("msfragger-closed", "freequant"),  # 必须先经 filter/report
        ("freequant", "labelquant"),        # 两种定量不串联
        ("abacus", "tmtintegrator"),        # abacus 是终端
        ("abacus", "philosopher-report"),
        ("proteinprophet", "philosopher-report"),  # O3 仍然成立
    ])
    def test_rejected(self, ft: str, tt: str) -> None:
        assert not is_connection_allowed(ft, tt)

    def test_abacus_is_terminal(self) -> None:
        assert "abacus" not in BU_CONNECTION_RULES

    def test_backend_reads_exact_shared_schema(self) -> None:
        schema = json.loads(CONNECTION_SCHEMA.read_text())
        assert BU_TOOLS == frozenset(schema["bottom_up_tools"])
        assert BU_CONNECTION_RULES == {
            source: frozenset(targets)
            for source, targets in schema["rules"].items()
        }

    @pytest.mark.parametrize("tool", ["freequant", "labelquant", "abacus"])
    def test_shared_schema_lists_tool(self, tool: str) -> None:
        """The tool must be in the schema both sides read.

        This used to grep the bottom-up panel's palette.ts for `id: "<tool>"`.
        That file went away with the legacy panel, and the check no longer fits
        the design anyway: the workbench derives its palette from the registry
        at runtime, so there is no hand-written list in the frontend to grep.
        dag-connections.json is the surviving single source — the sibling test
        above asserts the backend reads exactly it.
        """
        schema = json.loads(CONNECTION_SCHEMA.read_text())
        assert tool in schema["bottom_up_tools"]
