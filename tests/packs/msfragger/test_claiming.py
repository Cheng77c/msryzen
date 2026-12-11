"""Per-suite tests split from tests/service/test_claiming.py."""
from __future__ import annotations

from pathlib import Path

from topdown_agent.service.specs import TOOL_SPECS


def test_g4fix1_a_params_file_the_builder_writes_is_a_product_of_the_run(tmp_path: Path) -> None:
    """G4FIX-1 / C02: msfragger-closed's builder writes fragger.params before the
    'before' snapshot; the program only adds the pin and pepXML. The declared
    fragger.params output must still be claimed, or msbooster has no params input."""
    from topdown_agent.service.claiming import claim, snapshot_outputs

    (tmp_path / "fragger.params").write_text("database_name = x\n")          # builder
    before = snapshot_outputs(tmp_path)
    (tmp_path / "s.pin").write_text("a\n")                                    # the program
    (tmp_path / "s.pepXML").write_text("<x/>")
    claimed = claim(TOOL_SPECS["msfragger-closed"], tmp_path, before)
    assert {Path(p).name for p in claimed.fresh} == {"fragger.params", "s.pin", "s.pepXML"}

def test_g4fix1_an_ordinary_declared_output_left_by_an_earlier_run_stays_stale(tmp_path: Path) -> None:
    """The flag is per declaration: other outputs keep the 'unchanged = earlier run' rule."""
    from topdown_agent.service.claiming import claim, snapshot_outputs

    (tmp_path / "old.pin").write_text("a\n")
    before = snapshot_outputs(tmp_path)
    claimed = claim(TOOL_SPECS["msfragger-closed"], tmp_path, before)
    assert claimed.fresh == () and [Path(p).name for p in claimed.stale] == ["old.pin"]
