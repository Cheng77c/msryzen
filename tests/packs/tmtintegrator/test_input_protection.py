"""Per-suite tests split from tests/service/test_input_protection.py."""
from __future__ import annotations

from pathlib import Path

from tests.service.test_input_protection import _file, _stub_run
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.specs import TOOL_SPECS


def test_tmtintegrator_leaves_the_upstream_psm_untouched(tmp_path):
    up = tmp_path / "philosopher-report"
    psm = _file(up / "psm.tsv", "Peptide\tPeptideProphet Probability\nAAA\t0.99\n")
    anno = _file(tmp_path / "anno.txt", "126\ts1\n")
    out = tmp_path / "tmt"
    before, after = _stub_run(tmp_path, TOOL_SPECS["tmtintegrator"], {"annotation_file": str(anno)}, [psm], out, up)
    assert before == after, "上游 psm.tsv 被就地改写"
    wrapper_exec.dry_run(TOOL_SPECS["tmtintegrator"], {"annotation_file": str(anno)}, (psm,), out)
    assert psm.read_text() == "Peptide\tPeptideProphet Probability\nAAA\t0.99\n"

def test_tmtintegrator_hands_the_tool_a_real_patched_copy(tmp_path):
    up = tmp_path / "philosopher-report"
    psm = _file(up / "psm.tsv", "Peptide\tPeptideProphet Probability\nAAA\t0.99\n")
    anno = _file(tmp_path / "anno.txt", "126\ts1\n")
    out = tmp_path / "tmt"
    out.mkdir()
    params = {"annotation_file": str(anno), "binary_path": "x.jar"}
    dry = wrapper_exec.dry_run(TOOL_SPECS["tmtintegrator"], params, (psm,), out)
    handed = Path(dry.inner_argv[-1])
    assert handed != psm and out.resolve() in handed.parents and handed.name == "psm.tsv"
    assert not handed.is_symlink() and handed.stat().st_nlink == 1
    assert handed.read_text().splitlines()[0].endswith("\tProbability")

def test_tmtintegrator_two_plexes_with_the_same_dirname_do_not_collide(tmp_path):
    p1 = _file(tmp_path / "n1" / "report" / "psm.tsv", "Peptide\tPeptideProphet Probability\nA\t0.9\n")
    p2 = _file(tmp_path / "n2" / "report" / "psm.tsv", "Peptide\tPeptideProphet Probability\nB\t0.8\n")
    anno = _file(tmp_path / "anno.txt", "126\ts1\n")
    out = tmp_path / "tmt"
    out.mkdir()
    dry = wrapper_exec.dry_run(TOOL_SPECS["tmtintegrator"], {"annotation_file": str(anno)}, (p1, p2), out)
    h1, h2 = Path(dry.inner_argv[-2]), Path(dry.inner_argv[-1])
    assert h1 != h2 and "A" in h1.read_text() and "B" in h2.read_text()
