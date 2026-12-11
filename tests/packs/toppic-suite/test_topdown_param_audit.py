"""Per-suite tests split from tests/service/test_topdown_param_audit.py."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.service.test_topdown_param_audit import _defaults, _fasta, _msalign, _mzml
from topdown_agent.service.models import ParamError
from topdown_agent.service.specs import TOOL_SPECS


class TestEscapeHatches:

    def test_topfd_hatch_precedes_the_positional_input(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        mz = _mzml(tmp_path)
        cmd = TOOL_SPECS["topfd"].build_command(  # type: ignore[index]  reason: dynamic spec lookup
            _defaults("topfd", {"extra_cmdline": "--future-flag 7"}), (mz,), out)
        assert cmd[-3:] == ["--future-flag", "7", str(mz)]

    def test_toppic_hatch_precedes_both_positionals(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        msa, fas = _msalign(tmp_path), _fasta(tmp_path)
        cmd = TOOL_SPECS["toppic"].build_command(  # type: ignore[index]  reason: dynamic spec lookup
            _defaults("toppic", {"extra_cmdline": "--future-flag 7"}), (msa, fas), out)
        assert cmd[-4:] == ["--future-flag", "7", str(fas), str(msa)]

    def test_hatch_rejects_unbalanced_quotes(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(ParamError):
            TOOL_SPECS["topfd"].build_command(  # type: ignore[index]  reason: dynamic spec lookup
                _defaults("topfd", {"extra_cmdline": "--a 'unterminated"}),
                (_mzml(tmp_path),), out)

class TestDefaultsUnchanged:
    TOPFD_FLAGS = [
        "-a", "FILE", "-c", "30", "-m", "70000.0", "-e", "0.02", "-r", "3.0",
        "-s", "1.0", "-w", "3.0", "-v", "0.0", "-t", "0.1", "-b", "1", "-l", "2.5",
    ]
    TOPPIC_FLAGS = ["-a", "FILE"]

    def test_topfd_default_argv(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        mz = _mzml(tmp_path)
        cmd = TOOL_SPECS["topfd"].build_command(_defaults("topfd"), (mz,), out)  # type: ignore[index]  reason: dynamic spec lookup
        assert cmd == ["topfd", *self.TOPFD_FLAGS, str(mz)]

    def test_toppic_default_argv(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        msa, fas = _msalign(tmp_path), _fasta(tmp_path)
        cmd = TOOL_SPECS["toppic"].build_command(  # type: ignore[index]  reason: dynamic spec lookup
            _defaults("toppic", {"no_topfd_feature": True}), (msa, fas), out)
        assert cmd == ["toppic", *self.TOPPIC_FLAGS, "-x", str(fas), str(msa)]
