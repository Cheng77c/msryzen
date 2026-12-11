"""Per-suite tests split from tests/service/test_facts_v2.py."""
from __future__ import annotations

import csv
import shutil
from pathlib import Path

from tests.service.test_facts import _outputs
from tests.service.test_facts_v2 import TMTI
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS


def _tmti(tmp_path: Path, names: list[str]) -> dict:
    for n in names:
        shutil.copy(TMTI / f"abundance_protein_{n}.tsv", tmp_path / f"abundance_protein_{n}.tsv")
    return compute_facts(TOOL_SPECS["tmtintegrator"], output_files=_outputs("tmtintegrator", tmp_path),
                         input_paths=(), params={})["channels"]

def _truth_channels(path: Path) -> tuple[int, dict[str, int]]:
    """Rows and non-missing cells per channel column, by the csv module."""
    with path.open() as fh:
        rd = csv.reader(fh, delimiter="\t")
        head = next(rd)
        first = head.index("ReferenceIntensity") + 1
        rows = [r for r in rd if r]
    miss = {"", "NA", "nan", "NaN", "null", "None"}
    return len(rows), {h: sum(r[first + i].strip() not in miss for r in rows)
                       for i, h in enumerate(head[first:])}

def test_three_normalisations_of_a_real_tmt_report_keep_the_v1_keys(tmp_path: Path) -> None:
    """TMT-Integrator writes abundance_protein_{MD,GN,None}.tsv of the same proteins. The v1 keys
    (`file`, `rows`, `nonmissing`) are the first file's, exactly as with one file; nothing is added."""
    n, want = _truth_channels(TMTI / "abundance_protein_GN.tsv")        # sorted first
    assert n == 30
    ch = _tmti(tmp_path, ["MD", "GN", "None"])
    assert ch["rows"] == n and ch["nonmissing"] == want and ch["file"].endswith("_GN.tsv")
    assert sorted(Path(p).name for p in ch["per_file"]) == [
        "abundance_protein_GN.tsv", "abundance_protein_MD.tsv", "abundance_protein_None.tsv"]
    assert ch["coverage"]["files_read"] == 3 and ch["coverage"]["complete"] is True
    one = _tmti(tmp_path / "x" if (tmp_path / "x").mkdir() is None else tmp_path, ["MD"])
    assert one["rows"] == 30 and "per_file" not in one

def test_a_file_without_the_anchor_column_is_reported_in_coverage(tmp_path: Path) -> None:
    (tmp_path / "abundance_protein_ZZ.tsv").write_text("Index\tNumberPSM\nP1\t1\n")
    ch = _tmti(tmp_path, ["MD"])
    cov = ch["coverage"]
    assert cov["files_considered"] == 2 and cov["files_read"] == 1
    assert cov["complete"] is False and cov["why"] == "missing_column:ReferenceIntensity"
    assert cov["rows_total"] is None and ch["rows"] == 30
