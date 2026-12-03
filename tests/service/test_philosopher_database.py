"""Philosopher database spec — argv composition + validators + output parser.

Companion to docs/design/msfragger-integration.md §3.4. The actual subprocess
run (philosopher workspace --init) is exercised via monkeypatched
subprocess.run so the test stays hermetic.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tests.service._plans import carry_out, the_argv
from topdown_agent.service.models import InputError, MultiParentPolicy
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service import checks


def _build(params, inputs, out):
    """build_command, then the preparation the runner carries out before the
    program runs (the workspace init); the program's argv."""
    return the_argv(carry_out(TOOL_SPECS["philosopher-database"].build_command(params, inputs, out), out))



def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: pd.default
        for name, pd in TOOL_SPECS["philosopher-database"].param_defs.items()
        if pd.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


@pytest.fixture
def stub_subprocess(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """Captures subprocess.run calls so build_command stays hermetic in tests."""
    calls: list[tuple] = []

    def fake_run(cmd, **kwargs):  # type: ignore[no-untyped-def]
        calls.append((tuple(cmd), kwargs.get("cwd"), kwargs.get("check")))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls


class TestSpecRegistration:
    def test_registered_in_tool_specs(self) -> None:
        assert "philosopher-database" in TOOL_SPECS

    def test_default_policy_single(self) -> None:
        assert TOOL_SPECS["philosopher-database"].multi_parent == MultiParentPolicy.SINGLE

    def test_supported_extensions(self) -> None:
        assert ".fasta" in TOOL_SPECS["philosopher-database"].supported_input_extensions
        assert ".fa" in TOOL_SPECS["philosopher-database"].supported_input_extensions


class TestBuildCommand:
    def test_runs_workspace_init_before_returning(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        fasta = tmp_path / "db.fasta"
        fasta.write_text(">x\nM\n")
        _build(_defaults(), (fasta,), tmp_path)
        # Exactly one subprocess.run side effect: workspace --init in tmp_path.
        assert len(stub_subprocess) == 1
        cmd, cwd, check = stub_subprocess[0]
        assert cmd[-3:] == ("workspace", "--init", "--nocheck")
        assert cwd == str(tmp_path)
        assert check is True

    def test_canonical_database_argv(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        fasta = tmp_path / "db.fasta"
        fasta.write_text(">x\nM\n")
        cmd = _build(_defaults(), (fasta,), tmp_path)
        # Argv shape: <binary> database --custom <fasta> --prefix <p> --enzyme <e>
        assert cmd[0].endswith("philosopher")
        assert cmd[1] == "database"
        assert "--custom" in cmd
        assert str(fasta) in cmd
        assert "--prefix" in cmd
        assert "rev_" in cmd

    def test_contam_flag_default_on(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        fasta = tmp_path / "db.fasta"
        fasta.write_text("")
        cmd = _build(_defaults(), (fasta,), tmp_path)
        assert "--contam" in cmd

    def test_contam_off_when_disabled(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        fasta = tmp_path / "db.fasta"
        fasta.write_text("")
        cmd = _build(
            _defaults({"add_contam": False}), (fasta,), tmp_path,
        )
        assert "--contam" not in cmd

    def test_isoform_and_reviewed_flags(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        fasta = tmp_path / "db.fasta"
        fasta.write_text("")
        cmd = _build(
            _defaults({"isoform": True, "reviewed": True}),
            (fasta,), tmp_path,
        )
        assert "--isoform" in cmd
        assert "--reviewed" in cmd

    def test_enzyme_propagates(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        fasta = tmp_path / "db.fasta"
        fasta.write_text("")
        cmd = _build(
            _defaults({"enzyme": "lys_c"}), (fasta,), tmp_path,
        )
        # The argument follows --enzyme, not anywhere else.
        idx = cmd.index("--enzyme")
        assert cmd[idx + 1] == "lys_c"

    def test_decoy_prefix_propagates(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        fasta = tmp_path / "db.fasta"
        fasta.write_text("")
        cmd = _build(
            _defaults({"decoy_prefix": "DECOY_"}), (fasta,), tmp_path,
        )
        idx = cmd.index("--prefix")
        assert cmd[idx + 1] == "DECOY_"


class TestValidateInputs:
    def test_rejects_non_fasta(self, tmp_path: Path) -> None:
        bad = tmp_path / "db.txt"
        bad.write_text("")
        with pytest.raises(InputError, match=".fasta"):
            checks.validate_inputs(TOOL_SPECS["philosopher-database"], (bad,), _defaults())

    def test_rejects_missing(self, tmp_path: Path) -> None:
        ghost = tmp_path / "ghost.fasta"
        with pytest.raises(InputError, match="does not exist"):
            checks.validate_inputs(TOOL_SPECS["philosopher-database"], (ghost,), _defaults())

    def test_rejects_wrong_arity(self, tmp_path: Path) -> None:
        a = tmp_path / "a.fasta"
        b = tmp_path / "b.fasta"
        a.write_text(""); b.write_text("")
        with pytest.raises(InputError, match="exactly one"):
            checks.validate_inputs(TOOL_SPECS["philosopher-database"], (a, b), _defaults())

    def test_accepts_valid(self, tmp_path: Path) -> None:
        fasta = tmp_path / "ok.fasta"
        fasta.write_text(">x\nM\n")
        checks.validate_inputs(TOOL_SPECS["philosopher-database"], (fasta,), _defaults())  # no raise


