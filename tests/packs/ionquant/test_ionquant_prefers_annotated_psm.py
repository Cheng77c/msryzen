"""IonQuant prefers PTM-Shepherd-annotated psm.tsv over its superseded report psm.tsv.

When both a report psm.tsv and the ptmshepherd copy annotated from it arrive as
inputs, IonQuant drops the superseded report copy per experiment.
"""
from __future__ import annotations

from pathlib import Path

from topdown_agent.service.claiming import claim_outputs
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.specs import TOOL_SPECS

_HDR = "Peptide\tAssigned Modifications\nAAA\tN-term(229.1629)\n"


def _params() -> dict:
    return {n: p.default for n, p in TOOL_SPECS["ionquant"].param_defs.items() if p.default is not None}


def _report(tmp_path: Path, exp: str) -> Path:
    d = tmp_path / "report" / exp
    d.mkdir(parents=True)
    (d / "psm.tsv").write_text(_HDR + exp + "\t1\n")
    (d / "peptide.tsv").write_text("pep-" + exp)
    (d / "protein.tsv").write_text("prot-" + exp)
    return d / "psm.tsv"


def _shepherd(tmp_path: Path, psm: Path, tag: str) -> Path:
    mz = tmp_path / "spec" / f"{tag}.mzML"
    mz.parent.mkdir(exist_ok=True)
    mz.write_text("")
    out = tmp_path / f"ptm-{tag}"
    out.mkdir()
    wrapper_exec.dry_run(TOOL_SPECS["ptmshepherd"], {"binary_path": "x.jar"}, (psm, mz), out)
    return out / "psm.tsv"


def _mz(tmp_path: Path) -> Path:
    mz = tmp_path / "spec" / "s.mzML"
    mz.parent.mkdir(exist_ok=True)
    mz.write_text("")
    return mz


def _psm_args(cmd: list[str]) -> list[str]:
    return [cmd[i + 1] for i, a in enumerate(cmd) if a == "--psm" and cmd[i + 1].endswith("psm.tsv")]


def test_ptmshepherd_node_carries_psm_siblings_and_declares_psm(tmp_path):
    rep = _report(tmp_path, "e1")
    ann = _shepherd(tmp_path, rep, "a")
    assert ann.read_text() == rep.read_text() and not ann.is_symlink()
    assert (ann.parent / "peptide.tsv").read_text() == "pep-e1"
    assert (ann.parent / "protein.tsv").read_text() == "prot-e1"
    assert str(ann) in claim_outputs(TOOL_SPECS["ptmshepherd"], ann.parent)


def _iq_cmd(tmp_path: Path, *inputs: Path) -> list[str]:
    out = tmp_path / "q"
    out.mkdir(exist_ok=True)
    return list(wrapper_exec.dry_run(TOOL_SPECS["ionquant"], _params(), inputs, out).inner_argv)


def test_only_the_annotated_psm_is_used_when_both_are_present(tmp_path):
    rep = _report(tmp_path, "e1")
    ann = _shepherd(tmp_path, rep, "a")
    ann.write_text(_HDR + "ANNOTATED\n")
    cmd = _iq_cmd(tmp_path, _mz(tmp_path), rep, ann)
    staged = _psm_args(cmd)
    assert len(staged) == 1, cmd
    assert "ANNOTATED" in Path(staged[0]).read_text()


def test_multi_experiment_pairs_each_annotated_psm_with_its_own_report(tmp_path):
    r1, r2, r3 = (_report(tmp_path, e) for e in ("e1", "e2", "e3"))
    a1 = _shepherd(tmp_path, r1, "a1")
    a2 = _shepherd(tmp_path, r2, "a2")      # e3 has no PTMShepherd: its report psm stays
    a1.write_text(_HDR + "ANN1\n")
    a2.write_text(_HDR + "ANN2\n")
    cmd = _iq_cmd(tmp_path, _mz(tmp_path), r1, r2, r3, a1, a2)
    texts = sorted(Path(p).read_text() for p in _psm_args(cmd))
    assert len(texts) == 3
    assert any("ANN1" in t for t in texts) and any("ANN2" in t for t in texts)
    assert any("\te3\t" in t or "e3\t1" in t for t in texts)
    assert not any("e1\t1" in t or "e2\t1" in t for t in texts), "superseded report psm still present"


def test_a_lone_report_psm_is_unaffected(tmp_path):
    rep = _report(tmp_path, "e1")
    cmd = _iq_cmd(tmp_path, _mz(tmp_path), rep)
    assert len(_psm_args(cmd)) == 1
