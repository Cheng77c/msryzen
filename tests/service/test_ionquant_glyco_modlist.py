"""IonQuant must be told the glycan delta masses PTM-Shepherd found.

FragPipe's glyco chain has an `AppendFile` command between PTM-Shepherd and
IonQuant (truth: /share/jubao/fp-dryrun/truth/glyco-N-TMT.DDA.log):

    AppendToFile <wd>/modmasses_ionquant.txt <wd>/ptm-shepherd-output/glyco_masses_list.txt

Without it IonQuant's `--modlist` holds only the search's fixed/variable
masses, so its isobaric pass never recognises the glycan delta mass and never
writes it into psm.tsv's `Assigned Modifications`. TMT-Integrator's
`mod_tag: N-glyco` filter looks for exactly that (`<pos>N(<mass>)`), finds
nothing, and emits an abundance report with no data rows.
"""
from __future__ import annotations

from pathlib import Path

from topdown_agent.service.claiming import claim_outputs
from topdown_agent.service.specs import TOOL_SPECS


def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: pd.default
        for name, pd in TOOL_SPECS["ionquant"].param_defs.items()
        if pd.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


def _mk_inputs(tmp_path: Path) -> tuple[Path, Path]:
    mz = tmp_path / "spec" / "sample1.mzML"
    mz.parent.mkdir(parents=True)
    mz.write_text("")
    psm = tmp_path / "rep" / "psm.tsv"
    psm.parent.mkdir(parents=True)
    psm.write_text(
        "Peptide\tAssigned Modifications\n"
        "DHIHCLGNR\tN-term(229.1629),5C(57.0214)\n"
    )
    return mz, psm


class TestGlycoModlist:
    def test_glyco_masses_reach_the_modlist(self, tmp_path: Path) -> None:
        mz, psm = _mk_inputs(tmp_path)
        glyco = tmp_path / "shep" / "ptm-shepherd-output" / "glyco_masses_list.txt"
        glyco.parent.mkdir(parents=True)
        glyco.write_text("203.0794\n1864.6341\n2133.7717\n")

        out = tmp_path / "quant"
        cmd = TOOL_SPECS["ionquant"].build_command(_defaults(), (mz, psm, glyco), out)

        assert "--modlist" in cmd
        modlist = Path(cmd[cmd.index("--modlist") + 1])
        masses = set(modlist.read_text().split())
        # the search's own masses stay …
        assert {"229.1629", "57.0214"} <= masses
        # … and the glycan masses PTM-Shepherd reported are appended
        assert {"203.0794", "1864.6341", "2133.7717"} <= masses

    def test_without_the_list_only_search_masses(self, tmp_path: Path) -> None:
        mz, psm = _mk_inputs(tmp_path)
        out = tmp_path / "quant"
        cmd = TOOL_SPECS["ionquant"].build_command(
            _defaults({"perform_isoquant": True, "perform_ms1quant": False}),
            (mz, psm), out,
        )
        modlist = Path(cmd[cmd.index("--modlist") + 1])
        assert set(modlist.read_text().split()) == {"229.1629", "57.0214"}

    def test_ms1_only_glyco_run_still_gets_the_modlist(self, tmp_path: Path) -> None:
        """glyco-N-LFQ never runs the isobaric pass, yet FragPipe still passes
        --modlist to its single MS1 IonQuant call."""
        mz, psm = _mk_inputs(tmp_path)
        glyco = tmp_path / "shep" / "glyco_masses_list.txt"
        glyco.parent.mkdir(parents=True)
        glyco.write_text("892.3172\n")
        cmd = TOOL_SPECS["ionquant"].build_command(
            _defaults({"perform_isoquant": False}), (mz, psm, glyco), tmp_path / "q2"
        )
        assert "--modlist" in cmd
        modlist = Path(cmd[cmd.index("--modlist") + 1])
        assert "892.3172" in modlist.read_text().split()

    def test_txt_is_an_accepted_input_extension(self) -> None:
        # dag_runner filters a step's inputs by the consumer's supported
        # extensions; a .txt that is filtered out never reaches build_command.
        assert ".txt" in TOOL_SPECS["ionquant"].supported_input_extensions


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
        TOOL_SPECS["ptmshepherd"].build_command(params, (psm, mz), out)
        cfg = (out / "ptmshepherd_config.txt").read_text()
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
