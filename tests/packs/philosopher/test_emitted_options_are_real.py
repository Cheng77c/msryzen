"""Per-suite tests split from tests/service/test_emitted_options_are_real.py."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.service.test_emitted_options_are_real import (
    _assert_cli_flags,
    _chain_stages,
    _defaults,
    _emitted_flags,
    _out,
    _seed,
    _surface,
)
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.specs import TOOL_SPECS

pytestmark = pytest.mark.usefixtures("roomy_host_memory")


class TestCliFlagsExist:
    def _assert(self, tool: str, argv: list[str], surface_file: str, stage_index: int | None = None) -> None:
        _assert_cli_flags(tool, argv, surface_file, stage_index)

    def test_philosopher_database_flags_are_real(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "db.fasta", "extra.fasta")
        params = _defaults("philosopher-database", {
            "contam_prefix": True, "isoform": True, "reviewed": True,
            "add_sequences": str(f["extra.fasta"]), "proteome_id": "UP000005640",
        })
        argv = TOOL_SPECS["philosopher-database"].build_command(  # type: ignore[index]  reason: dynamic spec lookup
            params, (f["db.fasta"],), _out(tmp_path))
        self._assert("philosopher-database", argv, "philosopher-database.flags")

    def test_peptideprophet_flags_are_real(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "run.pepXML", "db.fasta")
        params = _defaults("peptideprophet", {
            "min_prob": 0.5, "min_pep_len": 9, "mass_width": 3.0, "clevel": 1,
            "enzyme": "trypsin", "ignore_charges": "1,5", "phospho": True, "glyc": True,
            "expectscore": True, "no_mass_model": True, "no_nmc_model": True,
            "no_ntt_model": True,
        })
        argv = TOOL_SPECS["peptideprophet"].build_command(  # type: ignore[index]  reason: dynamic spec lookup
            params, (f["run.pepXML"], f["db.fasta"]), _out(tmp_path))
        # stage 0 is `philosopher database`, stage 1 is `philosopher peptideprophet`
        stages = _chain_stages(argv)
        db_unknown = sorted(_emitted_flags(stages[0]) - _surface("philosopher-database.flags"))
        pp_unknown = sorted(_emitted_flags(stages[1]) - _surface("philosopher-peptideprophet.flags"))
        assert not db_unknown, f"database stage emits unknown flags: {db_unknown}"
        assert not pp_unknown, f"peptideprophet stage emits unknown flags: {pp_unknown}"

    def test_iprophet_flags_are_real(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "interact.pep.xml")
        params = _defaults("iprophet", {
            "min_prob": 0.5, "length": True, "sharpnse": True, "no_fpkm": True,
            "no_nrs": True, "no_nse": True, "no_nsi": True, "no_nsm": True,
            "no_nsp": True, "no_nss": True,
        })
        argv = TOOL_SPECS["iprophet"].build_command(  # type: ignore[index]  reason: dynamic spec lookup
            params, (f["interact.pep.xml"],), _out(tmp_path))
        self._assert("iprophet", argv, "philosopher-iprophet.flags")

    def test_proteinprophet_flags_are_real(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "interact.pep.xml")
        params = _defaults("proteinprophet", {
            "iprophet": True, "no_nsp": True, "subgroups": True, "unmapped": True,
        })
        argv = TOOL_SPECS["proteinprophet"].build_command(  # type: ignore[index]  reason: dynamic spec lookup
            params, (f["interact.pep.xml"],), _out(tmp_path))
        self._assert("proteinprophet", argv, "philosopher-proteinprophet.flags")

    def test_philosopher_report_chain_flags_are_real(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "interact.pep.xml", "db.fasta")
        params = _defaults("philosopher-report", {
            "picked": True, "sequential": True, "report_decoys": True,
            "report_msstats": True, "remove_contam": True, "pep_prob": 0.9,
            "prot_prob": 0.8, "min_pep_len": 8, "peptide_weight": 0.5,
            "two_dimensional": True, "group_filter": True, "map_mods": True,
            "print_models": True, "report_mzid": True, "report_ionmobility": True,
            "report_prefix": True,
        })
        res = wrapper_exec.dry_run(
            TOOL_SPECS["philosopher-report"],  # type: ignore[index]  reason: dynamic spec lookup
            params,
            (f["interact.pep.xml"], f["db.fasta"]),
            _out(tmp_path),
        )
        stages = [list(s["run"]) for s in res.steps if s.get("run") and not s.get("prepare")]
        by_subcommand = {
            "database": "philosopher-database.flags",
            "proteinprophet": "philosopher-proteinprophet.flags",
            "filter": "philosopher-filter.flags",
            "report": "philosopher-report.flags",
        }
        seen = set()
        for stage in stages:
            sub = next((a for a in stage if a in by_subcommand), None)
            assert sub, f"unrecognised chain stage: {stage[:3]}"
            seen.add(sub)
            unknown = sorted(_emitted_flags(stage) - _surface(by_subcommand[sub]))
            assert not unknown, f"{sub} stage emits unknown flags: {unknown}"
        assert seen == set(by_subcommand), f"chain lost a stage: {sorted(seen)}"
