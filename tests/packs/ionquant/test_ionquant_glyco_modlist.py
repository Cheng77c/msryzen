"""Per-suite tests split from tests/service/test_ionquant_glyco_modlist.py."""
from __future__ import annotations

from pathlib import Path

from topdown_agent.service.executors import script as wrapper_exec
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
        out.mkdir()
        cmd = list(wrapper_exec.dry_run(TOOL_SPECS["ionquant"], _defaults(), (mz, psm, glyco), out).inner_argv)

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
        out.mkdir()
        cmd = list(wrapper_exec.dry_run(
            TOOL_SPECS["ionquant"],
            _defaults({"perform_isoquant": True, "perform_ms1quant": False}),
            (mz, psm), out,
        ).inner_argv)
        modlist = Path(cmd[cmd.index("--modlist") + 1])
        assert set(modlist.read_text().split()) == {"229.1629", "57.0214"}

    def test_ms1_only_glyco_run_still_gets_the_modlist(self, tmp_path: Path) -> None:
        """glyco-N-LFQ never runs the isobaric pass, yet FragPipe still passes
        --modlist to its single MS1 IonQuant call."""
        mz, psm = _mk_inputs(tmp_path)
        glyco = tmp_path / "shep" / "glyco_masses_list.txt"
        glyco.parent.mkdir(parents=True)
        glyco.write_text("892.3172\n")
        out = tmp_path / "q2"
        out.mkdir()
        cmd = list(wrapper_exec.dry_run(
            TOOL_SPECS["ionquant"],
            _defaults({"perform_isoquant": False}), (mz, psm, glyco), out,
        ).inner_argv)
        assert "--modlist" in cmd
        modlist = Path(cmd[cmd.index("--modlist") + 1])
        assert "892.3172" in modlist.read_text().split()

    def test_txt_is_an_accepted_input_extension(self) -> None:
        # dag_runner filters a step's inputs by the consumer's supported
        # extensions; a .txt that is filtered out never reaches build_command.
        assert ".txt" in TOOL_SPECS["ionquant"].supported_input_extensions
