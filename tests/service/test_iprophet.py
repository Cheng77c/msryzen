"""iProphet — multi-experiment peptide-level meta-analysis (philosopher iprophet).

Wraps `philosopher iprophet [flags] <pep.xml ...>`. Build_command calls
`philosopher workspace --init` as its plan's preparation, before the argv
(same pattern as PEPTIDEPROPHET_SPEC).

iProphet isn't used by any of our 78 single-sample baseline workflows but
is required for multi-experiment / multi-fraction TMT pipelines (combines
PeptideProphet outputs across runs into one interact.iproph.pep.xml).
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
    return the_argv(carry_out(TOOL_SPECS["iprophet"].build_command(params, inputs, out), out))



def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: pd.default
        for name, pd in TOOL_SPECS["iprophet"].param_defs.items()
        if pd.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


def _seed_pepxmls(tmp_path: Path, n: int = 2) -> list[Path]:
    out = []
    for i in range(n):
        p = tmp_path / f"interact-sample{i}.pep.xml"
        p.write_text("<msms_pipeline_analysis/>")
        out.append(p)
    return out


@pytest.fixture(autouse=True)
def stub_workspace_init():
    """Avoid invoking real philosopher binary in CI."""
    with patch("subprocess.run") as m:
        yield m


class TestSpecRegistration:
    def test_registered(self) -> None:
        assert "iprophet" in TOOL_SPECS

    def test_multi_parent_optional(self) -> None:
        # iProphet legitimately accepts N upstream peptideprophet outputs.
        assert TOOL_SPECS["iprophet"].multi_parent == MultiParentPolicy.OPTIONAL

    def test_supported_extensions(self) -> None:
        assert ".pepXML" in TOOL_SPECS["iprophet"].supported_input_extensions

    def test_expected_output(self) -> None:
        assert "interact.iproph.pep.xml" in TOOL_SPECS["iprophet"].expected_output_patterns


class TestBuildCommand:
    def test_canonical_invocation(self, tmp_path: Path) -> None:
        peps = _seed_pepxmls(tmp_path)
        cmd = _build(_defaults(), tuple(peps), tmp_path)
        assert cmd[0].endswith("philosopher")
        assert cmd[1] == "iprophet"
        assert "--decoy" in cmd and "rev_" in cmd
        assert "--threads" in cmd
        assert "--output" in cmd
        # input pepXMLs appended at end
        for p in peps:
            assert str(p) in cmd

    def test_min_prob_omitted_at_default(self, tmp_path: Path) -> None:
        peps = _seed_pepxmls(tmp_path)
        cmd = _build(_defaults(), tuple(peps), tmp_path)
        # default min_prob = 0 → skip --minProb to avoid noise
        assert "--minProb" not in cmd

    def test_min_prob_emitted_when_set(self, tmp_path: Path) -> None:
        peps = _seed_pepxmls(tmp_path)
        cmd = _build(
            _defaults({"min_prob": 0.5}), tuple(peps), tmp_path,
        )
        assert "--minProb" in cmd
        assert "0.5" in cmd

    def test_model_disable_flags(self, tmp_path: Path) -> None:
        peps = _seed_pepxmls(tmp_path)
        cmd = _build(
            _defaults({"no_fpkm": True, "no_nrs": True, "no_nss": True}),
            tuple(peps), tmp_path,
        )
        assert "--nofpkm" in cmd
        assert "--nonrs" in cmd
        assert "--nonss" in cmd
        # Untouched ones not present.
        assert "--nonse" not in cmd

    def test_length_and_sharpnse_flags(self, tmp_path: Path) -> None:
        peps = _seed_pepxmls(tmp_path)
        cmd = _build(
            _defaults({"length": True, "sharpnse": True}),
            tuple(peps), tmp_path,
        )
        assert "--length" in cmd
        assert "--sharpnse" in cmd

    def test_accepts_multiple_pepxmls(self, tmp_path: Path) -> None:
        peps = _seed_pepxmls(tmp_path, n=4)
        cmd = _build(_defaults(), tuple(peps), tmp_path)
        for p in peps:
            assert str(p) in cmd

    def test_rejects_zero_inputs(self, tmp_path: Path) -> None:
        with pytest.raises(InputError, match="at least one"):
            _build(_defaults(), (), tmp_path)


class TestValidateInputs:
    @pytest.mark.parametrize("body", [
        b"",
        b"<?xml version='1.0'?><msms_pipeline_analysis><msms_run_summary>",
        b"<msms_pipeline_analysis><msms_run_summary/></msms_pipeline_anal",
    ])
    @pytest.mark.parametrize("suffix", [".pep.xml", ".pepXML"])
    def test_rejects_incomplete_pepxml_with_missing_closing_tag(
        self, tmp_path: Path, body: bytes, suffix: str,
    ) -> None:
        bad = tmp_path / f"interact-incomplete{suffix}"
        bad.write_bytes(body)
        with pytest.raises(InputError, match="closing tag.*</msms_pipeline_analysis>") as caught:
            checks.validate_inputs(TOOL_SPECS["iprophet"], (bad,), _defaults())
        assert str(bad) in str(caught.value)

    def test_accepts_pepxmls(self, tmp_path: Path) -> None:
        peps = _seed_pepxmls(tmp_path)
        checks.validate_inputs(TOOL_SPECS["iprophet"], tuple(peps), _defaults())

    @pytest.mark.parametrize("body", [
        b"<msms_pipeline_analysis><msms_run_summary/></msms_pipeline_analysis>\r\n",
        b"<msms_pipeline_analysis xmlns='urn:pepxml' />\n",
        b"<msms_pipeline_analysis></msms_pipeline_analysis><!-- complete --><?done yes?>\n",
    ])
    @pytest.mark.parametrize("tool", ["iprophet", "ptmprophet"])
    def test_complete_pepxml_needs_no_results_or_statistics(
        self, tmp_path: Path, body: bytes, tool: str,
    ) -> None:
        pep = tmp_path / "interact-complete.pep.xml"
        pep.write_bytes(body)
        checks.validate_inputs(TOOL_SPECS[tool], (pep,), _defaults())

    @pytest.mark.parametrize("tool", ["iprophet", "ptmprophet"])
    @pytest.mark.parametrize("tail", [
        b"\n", b" " * 4096,
        b"<!--" + b"x" * 12345 + b"-->",
        b"<?audit " + b"x" * 8192 + b"?>",
    ], ids=["newline", "4096-spaces", "long-comment", "long-pi"])
    def test_large_complete_pepxml_reads_only_its_tail(
        self, tmp_path: Path, monkeypatch, tool: str, tail: bytes,
    ) -> None:
        pep = tmp_path / "large.pep.xml"
        with pep.open("wb") as fh:
            fh.write(b"<msms_pipeline_analysis><msms_run_summary>")
            for _ in range(16):
                fh.write(b" " * (1 << 20))
            fh.write(b"</msms_run_summary></msms_pipeline_analysis>" + tail)
        import os

        size = pep.stat().st_size
        # One block may overlap the end of the body, but long XML tails must
        # not cause a scan through the 16 MiB body or an unbounded read.
        closure_size = len(b"</msms_pipeline_analysis>")
        first_tail_block = max(0, size - len(tail) - closure_size - 4096)
        original = os.fdopen
        reads = []

        class TailReader:
            def __init__(self, fh):
                self.fh = fh

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.fh.close()

            def seek(self, *args):
                return self.fh.seek(*args)

            def tell(self):
                return self.fh.tell()

            def read(self, *args):
                offset = self.fh.tell()
                assert args and 0 < args[0] <= 4096, "pepXML reads must use bounded chunks"
                data = self.fh.read(*args)
                reads.append((offset, len(data)))
                assert offset >= first_tail_block, "pepXML check scanned the body"
                assert len(data) <= 4096
                return data

        def watch(fd, *args, **kwargs):
            return TailReader(original(fd, *args, **kwargs))

        monkeypatch.setattr(os, "fdopen", watch)
        checks.validate_inputs(TOOL_SPECS[tool], (pep,), _defaults())
        assert reads
        assert sum(length for _, length in reads) <= len(tail) + closure_size + 4096
        assert all(a > b for (a, _), (b, _) in zip(reads, reads[1:]))

    async def test_preview_reads_pepxml_off_the_event_loop(self, tmp_path: Path, monkeypatch) -> None:
        import threading

        from tests import _trust_doubles
        from topdown_agent.service import beneath_read
        from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
        from topdown_agent.service.service import ToolService

        pep = _seed_pepxmls(tmp_path, n=1)[0]
        loop_thread = threading.get_ident()
        original = beneath_read.open_regular_fd
        reads = []

        def watch(path, *args, **kwargs):
            if path == pep:
                reads.append(threading.get_ident())
                assert threading.get_ident() != loop_thread, "pepXML read blocks the event loop"
            return original(path, *args, **kwargs)

        _trust_doubles.confirm(monkeypatch, tmp_path / "trust", _trust_doubles.STAND_IN)
        service = ToolService(ToolServiceConfig(binaries={
            "iprophet": ToolBinaryConfig(binary=_trust_doubles.STAND_IN)}))
        monkeypatch.setattr(beneath_read, "open_regular_fd", watch)
        result = await service.validate("iprophet", [str(pep)])
        assert result.valid, result.errors
        assert reads and all(thread != loop_thread for thread in reads)

    def test_rejects_non_pepxml(self, tmp_path: Path) -> None:
        bad = tmp_path / "spectra.mzML"
        bad.write_text("")
        with pytest.raises(InputError, match="pep.xml"):
            checks.validate_inputs(TOOL_SPECS["iprophet"], (bad,), _defaults())

    def test_rejects_missing_file(self, tmp_path: Path) -> None:
        ghost = tmp_path / "missing.pep.xml"
        with pytest.raises(InputError, match="does not exist"):
            checks.validate_inputs(TOOL_SPECS["iprophet"], (ghost,), _defaults())

    def test_rejects_empty_input_tuple(self) -> None:
        with pytest.raises(InputError, match="at least one"):
            checks.validate_inputs(TOOL_SPECS["iprophet"], (), _defaults())


