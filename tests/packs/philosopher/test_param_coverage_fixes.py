"""Per-suite tests split from tests/service/test_param_coverage_fixes.py."""
from __future__ import annotations

from pathlib import Path

from tests.service import _plans
from tests.service.test_param_coverage_fixes import _defaults, _out, _seed
from topdown_agent.service import stepplan
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.specs import TOOL_SPECS


class TestPeptideProphetModels:
    def test_ptm_motif_models_and_thresholds(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "run.pepXML", "db.fasta")
        cmd = TOOL_SPECS["peptideprophet"].build_command(  # type: ignore[index]  reason: dynamic spec lookup
            _defaults("peptideprophet", {"phospho": True, "glyc": True, "min_prob": 0.5,
                                         "min_pep_len": 9, "mass_width": 3.0,
                                         "ignore_charges": "1,5"}),
            (f["run.pepXML"], f["db.fasta"]), _out(tmp_path),
        )
        chain = _plans.chain(cmd)
        assert "--phospho" in chain
        assert "--glyc" in chain
        assert "--minprob 0.5" in chain
        assert "--minpeplen 9" in chain
        assert "--masswidth 3.0" in chain
        assert "--ignorechg 1,5" in chain

class TestPhilosopherDatabaseCoverage:
    def test_add_and_proteome_id(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "db.fasta", "extra.fasta")
        cmd = TOOL_SPECS["philosopher-database"].build_command(  # type: ignore[index]  reason: dynamic spec lookup
            _defaults("philosopher-database", {
                "add_sequences": str(f["extra.fasta"]), "proteome_id": "UP000005640",
            }),
            (f["db.fasta"],), _out(tmp_path),
        )
        cmd = _plans.the_argv(cmd)
        pairs = list(zip(cmd, cmd[1:], strict=False))
        assert ("--add", str(f["extra.fasta"])) in pairs
        assert ("--id", "UP000005640") in pairs

class TestPhilosopherReportCoverage:
    def test_filter_thresholds_and_report_formats(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "interact.pep.xml", "db.fasta")
        res = wrapper_exec.dry_run(
            TOOL_SPECS["philosopher-report"],  # type: ignore[index]  reason: dynamic spec lookup
            _defaults("philosopher-report", {
                "pep_prob": 0.9, "prot_prob": 0.8, "min_pep_len": 8,
                "peptide_weight": 0.5, "map_mods": True, "report_mzid": True,
                "report_ionmobility": True,
            }),
            (f["interact.pep.xml"], f["db.fasta"]),
            _out(tmp_path),
        )
        cmd = stepplan.StepPlan(tuple(
            stepplan.run(s["run"], s.get("cwd"), prepare=bool(s.get("prepare")))
            for s in res.steps if s.get("run")
        ))
        chain = _plans.chain(cmd)
        assert "--pepProb 0.9" in chain
        assert "--protProb 0.8" in chain
        assert "--minPepLen 8" in chain
        assert "--weight 0.5" in chain
        assert "--mapmods" in chain
        assert "--mzid" in chain
        assert "--ionmobility" in chain
