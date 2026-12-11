"""Per-suite tests split from tests/service/test_ionquant_glyco_modlist.py."""
from __future__ import annotations

from pathlib import Path

from topdown_agent.service.claiming import claim_outputs
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.specs import TOOL_SPECS


class TestPtmShepherdWritesGlycansToAssignedMods:
    """The column TMT-Integrator's `mod_tag: N-glyco` filter actually reads.

    A mass-offset glyco search leaves the glycan in "Observed Modifications";
    the only step that can move it into "Assigned Modifications" is
    PTM-Shepherd's `put_glycans_to_assigned_mods`. PTM-Shepherd's own default
    is on (`PTMShepherd.java`: the flag is true when the key is absent) and
    FragPipe never writes the key — so leaving ours default-off was a silent
    departure from the reference chain, and the whole glyco-TMT report came
    out empty.
    """

    def test_default_is_on(self) -> None:
        assert TOOL_SPECS["ptmshepherd"].param_defs["put_glycans_to_assigned_mods"].default is True

    def test_config_says_true_by_default(self, tmp_path: Path) -> None:
        params = {
            name: pd.default
            for name, pd in TOOL_SPECS["ptmshepherd"].param_defs.items()
            if pd.default is not None
        }
        params["glyco_mode"] = True
        psm = tmp_path / "rep" / "psm.tsv"
        psm.parent.mkdir(parents=True)
        psm.write_text("Spectrum\tPeptide\n")
        mz = tmp_path / "spec" / "s1.mzML"
        mz.parent.mkdir(parents=True)
        mz.write_text("")
        out = tmp_path / "shep"
        out.mkdir()
        res = wrapper_exec.dry_run(TOOL_SPECS["ptmshepherd"], params, (psm, mz), out)
        cfg = res.files["ptmshepherd_config.txt"]
        assert "put_glycans_to_assigned_mods = true" in cfg, cfg

class TestPtmShepherdPublishesTheList:
    def test_glyco_masses_list_is_declared_output(self, tmp_path: Path) -> None:
        outdir = tmp_path / "ptm_summary"
        shep = outdir / "ptm-shepherd-output"
        shep.mkdir(parents=True)
        (shep / "global.profile.tsv").write_text("a\tb\n1\t2\n")
        (shep / "glyco_masses_list.txt").write_text("203.0794\n892.3172\n")

        outputs = claim_outputs(TOOL_SPECS["ptmshepherd"], outdir)
        assert any(p.endswith("glyco_masses_list.txt") for p in outputs), outputs

    def test_absent_list_is_not_required(self, tmp_path: Path) -> None:
        outdir = tmp_path / "ptm_summary"
        shep = outdir / "ptm-shepherd-output"
        shep.mkdir(parents=True)
        (shep / "global.profile.tsv").write_text("a\tb\n1\t2\n")

        outputs = claim_outputs(TOOL_SPECS["ptmshepherd"], outdir)
        assert outputs and all(p.endswith(".tsv") for p in outputs)
