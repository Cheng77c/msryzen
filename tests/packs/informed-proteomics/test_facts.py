"""Per-suite tests split from tests/service/test_facts.py."""
from __future__ import annotations

from pathlib import Path

from tests.service.test_facts import _case_facts, _outputs
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS


def test_promex_features_are_ms1ft_rows(tmp_path: Path) -> None:
    (tmp_path / "s.ms1ft").write_text("FeatureID\tMonoMass\n1\t1000\n2\t2000\n3\t3000\n")
    f = compute_facts(TOOL_SPECS["promex"], output_files=_outputs("promex", tmp_path), input_paths=(), params={})
    assert f["features"]["count"] == 3

def test_mspathfindert_identifications_come_from_the_target_table(tmp_path: Path) -> None:
    # _IcDecoy.tsv sorts first and shares the ic_tsv type: the count must still be the target's.
    (tmp_path / "s_IcDecoy.tsv").write_text("Scan\tProteinName\n1\tXXX_P1\n")
    (tmp_path / "s_IcTarget.tsv").write_text("Scan\tProteinName\n1\tP1\n2\tP1\n3\tP2\n")
    (tmp_path / "s_IcTda.tsv").write_text("Scan\tProteinName\n1\tP1\n")
    f = compute_facts(TOOL_SPECS["mspathfindert"], output_files=_outputs("mspathfindert", tmp_path),
                      input_paths=(), params={})
    assert f["identifications"]["file"].endswith("s_IcTarget.tsv")
    assert "_IcTarget.tsv" in f["identifications"]["basis"]
    assert (f["identifications"]["count"], f["identifications"]["proteins"]) == (3, 2)

def test_pbfgen_emits_file_stats_fact(tmp_path: Path) -> None:
    """pbfgen inherits generic file_stats facts from the pbf artifact type."""
    facts = _case_facts("pbfgen", tmp_path)
    assert facts["schema"] == 2
    assert facts["facts_status"] == "ok"
    pbf_path = str(tmp_path / "out" / "s.pbf")
    out = facts["outputs"]
    assert out["count"] == 1
    assert out["total_bytes"] == 8
    assert out["files"] == {pbf_path: 8}
    assert out["basis"] == "各匹配二进制输出文件数与字节大小（容器内部不解析）"
    assert out["coverage"] == {
        "files_considered": 1,
        "files_read": 1,
        "rows_read": None,
        "rows_total": None,
        "complete": True,
        "cap": None,
        "why": None,
        "mode": "index",
    }
    assert out["source"]["run_id"] is None
    assert out["source"]["manifest"] is None
    assert len(out["source"]["files"]) == 1
    src_file = out["source"]["files"][0]
    assert src_file["path"] == pbf_path
    assert src_file["size"] == 8
    assert isinstance(src_file["mtime_ns"], int)
