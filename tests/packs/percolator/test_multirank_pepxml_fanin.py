"""Per-suite tests split from tests/service/test_multirank_pepxml_fanin.py."""
from __future__ import annotations

from pathlib import Path

from topdown_agent.service.claiming import claim_outputs
from topdown_agent.service.specs import TOOL_SPECS


class TestPercolatorToPepxmlRegistersEveryRank:
    """The converter WROTE all five ranks; its validator only REGISTERED one.

    `_build_percolator_to_pepxml_command` strips `_rank<N>` before handing the
    converter a basename, so the tool writes interact-<run>_rank1..rankN.
    `_validate_percolator_to_pepxml_output` then globbed on the *un*stripped
    stem of inputs[0] — `interact-<run>_rank1*` — and returned rank1 alone as
    the step's output. Since the DAG runner feeds a child the parent's
    *registered* outputs, ranks 2..N never reached philosopher-report or
    easypqp no matter what those builders did with what they were given.

    Caught only by a real e2e (fp-dia-speclib-quant / PXD005573, 2026-07-28):
    every unit test and every offline replay had handed the builders the five
    files straight off disk, so all three defects had to be fixed before the
    runner produced a deeper library.
    """

    def _write(self, d: Path, run: str, n: int) -> None:
        for i in range(1, n + 1):
            (d / f"interact-{run}_rank{i}.pep.xml").write_text(
                "<msms_pipeline_analysis><spectrum_query/></msms_pipeline_analysis>"
            )

    def test_all_ranks_registered(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        self._write(out, "runA", 5)
        claimed = claim_outputs(TOOL_SPECS["percolator-to-pepxml"], out)
        assert [Path(o).name for o in claimed] == [
            f"interact-runA_rank{i}.pep.xml" for i in range(1, 6)
        ]

    def test_dda_single_file_unchanged(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        (out / "interact-runA.pep.xml").write_text(
            "<msms_pipeline_analysis><spectrum_query/></msms_pipeline_analysis>"
        )
        claimed = claim_outputs(TOOL_SPECS["percolator-to-pepxml"], out)
        assert [Path(o).name for o in claimed] == ["interact-runA.pep.xml"]
