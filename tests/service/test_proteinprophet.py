"""ProteinProphet — protein inference via philosopher proteinprophet.

Standalone wrapper exposed for custom DAGs that need protein inference as
its own step. The same logic also runs internally inside philosopher-report
(both paths invoke `philosopher proteinprophet`).
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from tests.service._plans import carry_out, the_argv
from topdown_agent.service.models import InputError, MultiParentPolicy
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service import checks


def _build(params, inputs, out):
    """build_command, then the preparation the runner carries out before the
    program runs (the workspace init); the program's argv."""
    return the_argv(carry_out(TOOL_SPECS["proteinprophet"].build_command(params, inputs, out), out))



def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: pd.default for name, pd in TOOL_SPECS["proteinprophet"].param_defs.items()
        if pd.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


def _seed_pepxml(tmp_path: Path, name: str = "interact.pep.xml") -> Path:
    p = tmp_path / name
    p.write_text("<msms_pipeline_analysis/>")
    return p


@pytest.fixture(autouse=True)
def stub_workspace_init():
    with patch("subprocess.run") as m:
        yield m


class TestSpecRegistration:
    def test_registered(self) -> None:
        assert "proteinprophet" in TOOL_SPECS

    def test_multi_parent_optional(self) -> None:
        assert TOOL_SPECS["proteinprophet"].multi_parent == MultiParentPolicy.OPTIONAL

    def test_supported_extensions(self) -> None:
        assert ".pepXML" in TOOL_SPECS["proteinprophet"].supported_input_extensions

    def test_expected_output(self) -> None:
        assert any(".prot.xml" in pat for pat in TOOL_SPECS["proteinprophet"].expected_output_patterns)


class TestBuildCommand:
    def test_canonical_invocation(self, tmp_path: Path) -> None:
        pep = _seed_pepxml(tmp_path)
        cmd = _build(_defaults(), (pep,), tmp_path)
        assert cmd[0].endswith("philosopher")
        assert cmd[1] == "proteinprophet"
        assert "--maxppmdiff" in cmd
        assert "2000000" in cmd  # baseline default
        assert "--minprob" in cmd
        assert "--output" in cmd
        assert "combined" in cmd  # baseline default prefix
        assert str(pep) in cmd

    def test_iprophet_flag_when_set(self, tmp_path: Path) -> None:
        pep = _seed_pepxml(tmp_path)
        cmd = _build(
            _defaults({"iprophet": True}), (pep,), tmp_path,
        )
        assert "--iprophet" in cmd

    def test_iprophet_flag_omitted_at_default(self, tmp_path: Path) -> None:
        pep = _seed_pepxml(tmp_path)
        cmd = _build(_defaults(), (pep,), tmp_path)
        assert "--iprophet" not in cmd

    def test_optional_toggles(self, tmp_path: Path) -> None:
        pep = _seed_pepxml(tmp_path)
        cmd = _build(
            _defaults({"no_nsp": True, "subgroups": True, "unmapped": True}),
            (pep,), tmp_path,
        )
        assert "--nonsp" in cmd
        assert "--subgroups" in cmd
        assert "--unmapped" in cmd

    def test_accepts_filelist(self, tmp_path: Path) -> None:
        filelist = tmp_path / "filelist_proteinprophet.txt"
        filelist.write_text("/a/sample.pep.xml\n/b/sample.pep.xml\n")
        cmd = _build(_defaults(), (filelist,), tmp_path)
        assert str(filelist) in cmd

    def test_accepts_multiple_pepxmls(self, tmp_path: Path) -> None:
        peps = [_seed_pepxml(tmp_path, f"s{i}.pep.xml") for i in range(3)]
        cmd = _build(_defaults(), tuple(peps), tmp_path)
        for p in peps:
            assert str(p) in cmd

    def test_custom_output_prefix(self, tmp_path: Path) -> None:
        pep = _seed_pepxml(tmp_path)
        cmd = _build(
            _defaults({"output_prefix": "myproj"}), (pep,), tmp_path,
        )
        # The prefix should appear in argv
        assert "myproj" in cmd


class TestValidateInputs:
    def test_accepts_pepxml(self, tmp_path: Path) -> None:
        pep = _seed_pepxml(tmp_path)
        checks.validate_inputs(TOOL_SPECS["proteinprophet"], (pep,), _defaults())

    def test_accepts_filelist(self, tmp_path: Path) -> None:
        fl = tmp_path / "filelist_proteinprophet.txt"
        fl.write_text("")
        checks.validate_inputs(TOOL_SPECS["proteinprophet"], (fl,), _defaults())

    def test_rejects_random_file(self, tmp_path: Path) -> None:
        bad = tmp_path / "spectra.mzML"
        bad.write_text("")
        with pytest.raises(InputError):
            checks.validate_inputs(TOOL_SPECS["proteinprophet"], (bad,), _defaults())

    def test_rejects_zero_inputs(self) -> None:
        with pytest.raises(InputError, match="at least one"):
            checks.validate_inputs(TOOL_SPECS["proteinprophet"], (), _defaults())


