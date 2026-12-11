"""Per-suite tests split from tests/service/test_facts_r1_agent.py."""
from __future__ import annotations

from pathlib import Path

from tests.service.test_facts import _outputs
from tests.service.test_facts_r1_agent import _ABUNDANCE
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS


def test_tmt_reports_nonmissing_per_channel_with_channel_names(tmp_path: Path) -> None:
    (tmp_path / "abundance_protein_MD.tsv").write_text(_ABUNDANCE)
    (tmp_path / "abundance_gene_MD.tsv").write_text(_ABUNDANCE)
    anno = tmp_path / "annotation.txt"
    anno.write_text("126\tsample_01\n127N\tsample_02\n127C\tsample_03\n")
    f = compute_facts(TOOL_SPECS["tmtintegrator"],
                      output_files=_outputs("tmtintegrator", tmp_path), input_paths=(),
                      params={"annotation_file": str(anno)})
    assert f["facts_status"] == "ok"
    ch = f["channels"]
    assert ch["rows"] == 3
    assert ch["nonmissing"] == {"126 (sample_01)": 3, "127N (sample_02)": 1, "127C (sample_03)": 1}
    assert Path(ch["file"]).name == "abundance_protein_MD.tsv"

def test_tmt_channels_without_annotation_use_sample_names(tmp_path: Path) -> None:
    (tmp_path / "abundance_protein_MD.tsv").write_text(_ABUNDANCE)
    f = compute_facts(TOOL_SPECS["tmtintegrator"],
                      output_files=_outputs("tmtintegrator", tmp_path), input_paths=(), params={"only_psms": True})
    assert f["channels"]["nonmissing"]["sample_02"] == 1

def test_tmt_table_without_the_anchor_column_gives_no_channel_fact(tmp_path: Path) -> None:
    (tmp_path / "abundance_protein_MD.tsv").write_text("Index\tx\nP1\t1\n")
    f = compute_facts(TOOL_SPECS["tmtintegrator"],
                      output_files=_outputs("tmtintegrator", tmp_path), input_paths=(), params={"only_psms": True})
    assert "channels" not in f and f["facts_status"] == "ok"
