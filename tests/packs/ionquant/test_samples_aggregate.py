"""Per-suite tests split from tests/runtime/test_samples_aggregate.py."""
from __future__ import annotations

import shlex
from pathlib import Path

import pytest

from tests.runtime.test_samples_aggregate import FIX, PLEXES, TMT, _fp_psm_dirs, _plex, _set
from tests.runtime.test_samples_pairing import FASTA, TH, Rig, _files, store  # noqa: F401  (fixture)
from topdown_agent.runtime import sample_derive as sd
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS


def _dry_chain(params: dict, inputs: tuple[Path, ...], out: Path) -> str:
    out.mkdir(parents=True, exist_ok=True)
    res = wrapper_exec.dry_run(TOOL_SPECS["ionquant"], params, inputs, out)
    return " && ".join(shlex.join(step["run"]) for step in res.steps)


def _params(**over) -> dict:
    base = {n: pd.default for n, pd in TOOL_SPECS["ionquant"].param_defs.items() if pd.default is not None}
    base.update({"perform_isoquant": True, "isotype": "TMT-10"}, **over)
    return base

def _psms(tmp_path, *groups):
    out = []
    for g in groups:
        p = tmp_path / "rep" / g / "psm.tsv"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("Peptide\n")
        out.append(p)
    return out

def test_each_plex_gets_its_own_annotation_and_each_group_points_at_it(tmp_path):
    d = sd.derive("ionquant", {"perform_isoquant": True}, _set(TMT, PLEXES), tmp_path)
    (p1, t1), (p2, t2) = d.files.items()
    assert d.params == {"annotation_by_group": [f"plex1_1={p1}", f"plex2_1={p2}"]}
    assert t1.splitlines()[0] == "ch1\tp1_s1"
    assert t2.splitlines()[0] == "ch1\tp2_s1"
    # the reference channel has no name in the plex: a name no other plex can share
    assert t1.splitlines()[9].split("\t") == ["ch10", "P1_ch10"]
    assert len(t1.splitlines()) == 10

def test_ms1_runs_get_no_annotation(tmp_path):
    assert sd.derive("ionquant", {"perform_isoquant": False}, _set(TMT, PLEXES), tmp_path).params == {}

def test_the_users_own_annotation_by_group_wins(tmp_path):
    mine = {"perform_isoquant": True, "annotation_by_group": ["plex1_1=/x.txt"]}
    assert sd.derive("ionquant", mine, _set(TMT, PLEXES), tmp_path).params == {}

def test_names_repeated_across_plexes_are_refused_as_fragpipe_does(tmp_path):
    same = {"P1": _plex(names={"ch1": "ctl"}), "P2": _plex(names={"ch1": "ctl"})}
    with pytest.raises(sd.DeriveError, match="ctl"):
        sd.derive("ionquant", {"perform_isoquant": True}, _set(TMT, same), tmp_path)

def test_ionquant_repeats_annotation_once_per_group(tmp_path):
    a1, a2 = tmp_path / "A1.txt", tmp_path / "A2.txt"
    for a in (a1, a2):
        a.write_text("ch1\ts\n")
    psms = _psms(tmp_path, "plex1_1", "plex2_1")
    mz = tmp_path / "x.mzML"
    mz.write_text("<mzML/>")
    cmd = _dry_chain(
        _params(annotation_by_group=[f"plex1_1={a1}", f"plex2_1={a2}"]), (mz, *psms), tmp_path / "out",
    )
    assert cmd.count("--annotation") == 2
    # the group is the directory the report wrote, whatever the staged copy is called
    assert f"{tmp_path / 'out' / 'plex1_1' / 'psm.tsv'}={a1}" in cmd
    assert f"{tmp_path / 'out' / 'plex2_1' / 'psm.tsv'}={a2}" in cmd

def test_a_single_group_is_found_before_it_is_staged_under_the_output_folder(tmp_path):
    a1 = tmp_path / "A1.txt"
    a1.write_text("ch1\ts\n")
    (psm,) = _psms(tmp_path, "plex1_1")
    mz = tmp_path / "x.mzML"
    mz.write_text("<mzML/>")
    cmd = _dry_chain(
        _params(annotation_by_group=[f"plex1_1={a1}"]), (mz, psm), tmp_path / "out",
    )
    assert f"{tmp_path / 'out' / 'psm.tsv'}={a1}" in cmd

def test_a_group_without_annotation_is_refused_by_name_not_given_another_groups(tmp_path):
    a1 = tmp_path / "A1.txt"
    a1.write_text("ch1\ts\n")
    psms = _psms(tmp_path, "plex1_1", "plex2_1")
    mz = tmp_path / "x.mzML"
    mz.write_text("<mzML/>")
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(InputError, match="plex2_1"):
        wrapper_exec.dry_run(
            TOOL_SPECS["ionquant"],
            _params(annotation_by_group=[f"plex1_1={a1}"]), (mz, *psms), out,
        )

def test_the_single_annotation_file_still_covers_groups_the_table_lacks(tmp_path):
    a1, one = tmp_path / "A1.txt", tmp_path / "one.txt"
    for a in (a1, one):
        a.write_text("ch1\ts\n")
    psms = _psms(tmp_path, "plex1_1", "plex2_1")
    mz = tmp_path / "x.mzML"
    mz.write_text("<mzML/>")
    cmd = _dry_chain(
        _params(annotation_by_group=[f"plex1_1={a1}"], annotation_file=str(one)), (mz, *psms), tmp_path / "out",
    )
    assert f"{tmp_path / 'out' / 'plex2_1' / 'psm.tsv'}={one}" in cmd
    assert f"{tmp_path / 'out' / 'plex1_1' / 'psm.tsv'}={a1}" in cmd

def test_our_isobaric_annotation_arguments_have_fragpipes_shape(tmp_path):
    fp_args = (FIX / "tmt-refu.annotation_args.txt").read_text().split()
    fp_pairs = [a.split("=", 1) for a in fp_args if a != "--annotation"]
    fp_shape = [(Path(psm).parent.name, Path(ann).parent.name) for psm, ann in fp_pairs]
    assert fp_shape == [("plex1_1", "plex1"), ("plex2_1", "plex2")]          # group -> its own plex file
    d = sd.derive("ionquant", {"perform_isoquant": True}, _set(TMT, PLEXES), tmp_path / "ann")
    for path, text in d.files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    psms = []
    for g in _fp_psm_dirs("tmt-refu"):
        p = tmp_path / "rep" / g / "psm.tsv"
        p.parent.mkdir(parents=True)
        p.write_text("Peptide\n")
        psms.append(p)
    mz = tmp_path / "x.mzML"
    mz.write_text("<mzML/>")
    cmd = shlex.split(_dry_chain(_params(**d.params), (mz, *psms), tmp_path / "out"))
    ours = [cmd[i + 1].split("=", 1) for i, a in enumerate(cmd) if a == "--annotation"]
    assert [Path(psm).parent.name for psm, ann in ours] == ["plex1_1", "plex2_1"]
    assert [Path(ann) for _, ann in ours] == list(d.files)
    assert len(ours) == len(fp_pairs) == 2 and ours[0][1] != ours[1][1]       # one file per plex, repeated flag
