"""Unit tests for the Informed Proteomics suite ToolSpec wiring.

Covers PbfGen, ProMex, and MSPathFinderT — the three .NET EXEs invoked via
mono that constitute pipeline C. Mirrors test_service_flashdeconv.py to keep
patterns symmetrical.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from tests import _trust_doubles
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service import checks


@pytest.fixture(autouse=True)
def _confirmed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The stand-in program confirmed, as on a user's Windows machine (§5.1 rule 1)."""
    _trust_doubles.confirm(monkeypatch, tmp_path / "trust-records", _trust_doubles.STAND_IN)


def _service() -> ToolService:
    """The three tools with a program that exists and is confirmed. What these
    tests check is the inputs; /opt/InformedProteomics exists on no Windows
    machine (tests/_trust_doubles.py)."""
    return ToolService(ToolServiceConfig(binaries={
        n: ToolBinaryConfig(binary=_trust_doubles.STAND_IN)
        for n in ("pbfgen", "promex", "mspathfindert")}))


def _write_minimal_mzml(p: Path) -> None:
    p.write_text("<?xml version='1.0'?><mzML><spectrumList count='1'/></mzML>")


def _write_minimal_pbf(p: Path) -> None:
    p.write_bytes(b"PBF\x00fakecontent")


def _write_minimal_fasta(p: Path) -> None:
    p.write_text(">P12345\nACDEFGHIKLMNPQRSTVWY\n")


def _build(spec_func, params: dict, inputs: list[Path], output_dir: str = "/out") -> list[str]:
    runtime = dict(params)
    runtime.setdefault("binary_path", "/opt/InformedProteomics/X.exe")
    runtime.setdefault("launcher_path", "mono")
    runtime.setdefault("run_id", "test")
    return spec_func(runtime, tuple(inputs), Path(output_dir))


# ── Spec / catalog sanity ─────────────────────────────────────────────────────


def test_all_three_specs_registered() -> None:
    for name in ("pbfgen", "promex", "mspathfindert"):
        assert name in TOOL_SPECS, f"{name} missing from TOOL_SPECS"
    # Under wine launcher all three accept .raw directly (no msconvert step needed)
    assert ".raw" in TOOL_SPECS["pbfgen"].supported_input_extensions
    assert ".mzML" in TOOL_SPECS["pbfgen"].supported_input_extensions
    assert ".pbf" in TOOL_SPECS["promex"].supported_input_extensions
    assert ".raw" in TOOL_SPECS["promex"].supported_input_extensions
    assert ".pbf" in TOOL_SPECS["mspathfindert"].supported_input_extensions
    assert ".raw" in TOOL_SPECS["mspathfindert"].supported_input_extensions


def test_param_counts_match_help_doc() -> None:
    # docs/interfaces/informed_proteomics_parameter_reference.md
    # +1 each for the `extra_cmdline` escape hatch added by the 2026-07-24
    # top-down parameter audit (docs/topdown-参数集成审计-2026-07-24.md).
    assert len(TOOL_SPECS["pbfgen"].param_defs) == 3 + 1
    assert len(TOOL_SPECS["promex"].param_defs) == 11 + 1
    assert len(TOOL_SPECS["mspathfindert"].param_defs) == 23 + 1


# ── PbfGen ────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_pbfgen_accepts_raw_via_wine(tmp_path: Path) -> None:
    """Under wine launcher (not standalone mono), Thermo RawFileReader works."""
    raw = tmp_path / "x.raw"
    raw.write_bytes(b"RAW")
    svc = _service()
    res = await svc.validate("pbfgen", [str(raw)], {})
    assert res.valid is True


@pytest.mark.asyncio
async def test_pbfgen_accepts_mzml(tmp_path: Path) -> None:
    mz = tmp_path / "x.mzML"
    _write_minimal_mzml(mz)
    svc = _service()
    res = await svc.validate("pbfgen", [str(mz)], {})
    assert res.valid is True


@pytest.mark.asyncio
async def test_pbfgen_rejects_unsupported_extension(tmp_path: Path) -> None:
    bad = tmp_path / "x.txt"
    bad.write_text("nope")
    svc = _service()
    res = await svc.validate("pbfgen", [str(bad)], {})
    assert res.valid is False
    assert any("unsupported extension" in e.message for e in res.errors)


def test_pbfgen_build_command_uses_equals_for_paths() -> None:
    """PRISM CLI parses '/abs/path' as a flag — every path-bearing flag
    must use the 'key=value' form to dodge the quirk."""
    cmd = _build(TOOL_SPECS["pbfgen"].build_command, {}, [Path("/abs/x.mzML")], output_dir="/tmp/out")
    assert cmd[0] == "mono"
    assert f"-i={Path('/abs/x.mzML')}" in cmd
    assert f"-o={Path('/tmp/out')}" in cmd
    # Bare "-i" / "-o" forms must NOT appear (would break with absolute paths)
    assert "-i" not in cmd
    assert "-o" not in cmd


def test_pbfgen_optional_scan_range() -> None:
    cmd = _build(TOOL_SPECS["pbfgen"].build_command, {"start_scan": 100, "end_scan": 200}, [Path("x.mzML")])
    assert "-start" in cmd and cmd[cmd.index("-start") + 1] == "100"
    assert "-end" in cmd and cmd[cmd.index("-end") + 1] == "200"


# ── ProMex ────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_promex_accepts_pbf(tmp_path: Path) -> None:
    pbf = tmp_path / "x.pbf"
    _write_minimal_pbf(pbf)
    svc = _service()
    res = await svc.validate("promex", [str(pbf)], {})
    assert res.valid is True


@pytest.mark.asyncio
async def test_promex_rejects_unsupported_extension(tmp_path: Path) -> None:
    bad = tmp_path / "x.txt"
    bad.write_text("nope")
    svc = _service()
    res = await svc.validate("promex", [str(bad)], {})
    assert res.valid is False


def test_promex_build_command_threads_and_mass_range() -> None:
    cmd = _build(TOOL_SPECS["promex"].build_command, {"threads": 8, "min_mass": 1000.0, "max_mass": 30000.0},
                 [Path("x.pbf")])
    assert "-MaxThreads" in cmd and cmd[cmd.index("-MaxThreads") + 1] == "8"
    assert "-MinMass" in cmd and cmd[cmd.index("-MinMass") + 1] == "1000.0"
    assert "-MaxMass" in cmd and cmd[cmd.index("-MaxMass") + 1] == "30000.0"


def test_promex_inline_bool_flag_form() -> None:
    cmd = _build(TOOL_SPECS["promex"].build_command, {"feature_map": False, "write_csv": True}, [Path("x.pbf")])
    assert "-FeatureMap:false" in cmd
    assert "-csv:true" in cmd


def test_promex_feature_map_defaults_to_false_for_wine() -> None:
    """Under wine launcher OxyPlot.Wpf crashes the process during PNG render;
    the spec-level default forces -FeatureMap:false to keep the run clean."""
    assert TOOL_SPECS["promex"].param_defs["feature_map"].default is False


@pytest.mark.asyncio
async def test_mspathfindert_accepts_raw_input(tmp_path: Path) -> None:
    """Under wine launcher MSPathFinderT can read .raw directly (no longer
    blocked at validate time as it was in the mono-only era)."""
    raw = tmp_path / "x.raw"; raw.write_bytes(b"RAW")
    fasta = tmp_path / "db.fasta"; _write_minimal_fasta(fasta)
    svc = _service()
    res = await svc.validate("mspathfindert", [str(raw), str(fasta)], {})
    assert res.valid is True


# ── MSPathFinderT ─────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_mspathfindert_requires_two_or_three_inputs(tmp_path: Path) -> None:
    pbf = tmp_path / "x.pbf"; _write_minimal_pbf(pbf)
    svc = _service()
    res = await svc.validate("mspathfindert", [str(pbf)], {})
    assert res.valid is False
    assert any("requires 2 or 3 inputs" in e.message for e in res.errors)


@pytest.mark.asyncio
async def test_mspathfindert_accepts_pbf_and_fasta(tmp_path: Path) -> None:
    pbf = tmp_path / "x.pbf"; _write_minimal_pbf(pbf)
    fasta = tmp_path / "db.fasta"; _write_minimal_fasta(fasta)
    svc = _service()
    res = await svc.validate("mspathfindert", [str(pbf), str(fasta)], {})
    assert res.valid is True


@pytest.mark.asyncio
async def test_mspathfindert_with_feature_file(tmp_path: Path) -> None:
    pbf = tmp_path / "x.pbf"; _write_minimal_pbf(pbf)
    fasta = tmp_path / "db.fasta"; _write_minimal_fasta(fasta)
    ms1ft = tmp_path / "x.ms1ft"; ms1ft.write_text("FeatureID\tMonoMass\n1\t5000.0\n")
    svc = _service()
    res = await svc.validate("mspathfindert", [str(pbf), str(fasta), str(ms1ft)], {})
    assert res.valid is True


def test_mspathfindert_build_command_emits_decoy_mode_and_tolerances() -> None:
    built = _build(TOOL_SPECS["mspathfindert"].build_command,
                   {"tda": 1, "pm_tolerance": 20.0, "frag_tolerance": 15.0, "threads": 8},
                   [Path("/abs/x.pbf"), Path("/abs/db.fasta")])
    # No feature file: the build is a two-step plan (ProMex, then the search); the
    # search is the last step.
    cmd = list(built.main[-1].argv)
    assert f"-i={Path('/abs/x.pbf')}" in cmd
    assert f"-d={Path('/abs/db.fasta')}" in cmd
    assert "-tda" in cmd and cmd[cmd.index("-tda") + 1] == "1"
    assert "-PMTolerance" in cmd and cmd[cmd.index("-PMTolerance") + 1] == "20.0"
    assert "-FragTolerance" in cmd and cmd[cmd.index("-FragTolerance") + 1] == "15.0"
    assert "-ThreadCount" in cmd and cmd[cmd.index("-ThreadCount") + 1] == "8"
    # Bare "-i" / "-d" must not appear (PRISM "/" quirk)
    assert "-i" not in cmd and "-d" not in cmd


def test_mspathfindert_build_command_includes_feature_file() -> None:
    cmd = _build(TOOL_SPECS["mspathfindert"].build_command, {},
                 [Path("/abs/x.pbf"), Path("/abs/db.fasta"), Path("/abs/x.ms1ft")])
    assert f"-FeatureFile={Path('/abs/x.ms1ft')}" in cmd
    assert "-FeatureFile" not in cmd  # bare form forbidden


# ── progress parsers ─────────────────────────────────────────────────────────


def test_pbfgen_progress_matches_writing_lines() -> None:
    p = checks.parse_progress(TOOL_SPECS["pbfgen"], "Writing precursor chromatogram, 42.9% complete", {}, "x", 0.0)
    assert p is not None and p.percent == 42.9


def test_promex_progress_matches_mass_bins_lines() -> None:
    p = checks.parse_progress(TOOL_SPECS["promex"],
        "Processing 97.4% of mass bins (46161.0 Da); elapsed time = 1008.0 sec",
                                            {}, "x", 0.0)
    assert p is not None and p.percent == 97.4


def test_mspathfindert_progress_matches() -> None:
    p = checks.parse_progress(TOOL_SPECS["mspathfindert"],
        "Processing, 5 proteins done, 12.3% complete, 4.2 sec elapsed, 27 matches", {}, "x", 0.0)
    assert p is not None and p.percent == 12.3


def test_progress_parsers_ignore_noise() -> None:
    for line in ("", "Done.", "Writing metadata", "Loading database"):
        assert checks.parse_progress(TOOL_SPECS["pbfgen"], line, {}, "x", 0.0) is None
        assert checks.parse_progress(TOOL_SPECS["promex"], line, {}, "x", 0.0) is None
        assert checks.parse_progress(TOOL_SPECS["mspathfindert"], line, {}, "x", 0.0) is None


# ── output validation ─────────────────────────────────────────────────────────


