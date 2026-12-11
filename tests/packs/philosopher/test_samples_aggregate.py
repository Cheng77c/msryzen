"""Per-suite tests split from tests/runtime/test_samples_aggregate.py."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.runtime.test_samples_aggregate import LFQ, _fp_groups, _fp_psm_dirs, _row, _set
from tests.runtime.test_samples_pairing import FASTA, TH, Rig, _files, store  # noqa: F401  (fixture)
from topdown_agent.runtime import sample_derive as sd
from topdown_agent.runtime.samples import group_runs_by_experiments


def test_experiments_come_from_experiment_and_bioreplicate(tmp_path):
    d = sd.derive("philosopher-report", {}, _set(LFQ), tmp_path)
    assert d.params == {"experiments": ["expA_1=a1", "expA_1=a2", "expB_1=b1"]}
    # ... and the report's own grouping turns that into FragPipe's two group directories
    pep = [Path(f"interact-{k}.pep.xml") for k in ("a1", "a2", "b1")]
    assert sorted(group_runs_by_experiments(pep, d.params["experiments"])) == ["expA_1", "expB_1"]

def test_an_empty_bioreplicate_names_the_group_by_experiment_alone(tmp_path):
    rows = [_row("a1", "expA"), _row("a2", "expA"), _row("b1", "expB")]
    assert sd.derive("philosopher-report", {}, _set(rows), tmp_path).params["experiments"] == [
        "expA=a1", "expA=a2", "expB=b1"]

def test_no_experiment_column_keeps_one_experiment(tmp_path):
    rows = [_row("a1"), _row("a2")]
    assert sd.derive("philosopher-report", {}, _set(rows), tmp_path).params == {}

def test_the_users_own_experiments_win(tmp_path):
    mine = {"experiments": ["all=*"]}
    assert sd.derive("philosopher-report", mine, _set(LFQ), tmp_path).params == {}

def test_a_partly_empty_experiment_column_is_refused_at_run_time_too(tmp_path):
    rows = [_row("a1", "expA"), _row("b1")]
    with pytest.raises(sd.DeriveError, match="EXPERIMENT_PARTIAL"):
        sd.derive("philosopher-report", {}, _set(rows), tmp_path)

@pytest.mark.parametrize("case,rep", [("lfq-rep", "1"), ("lfq-norep", None)])
def test_our_groups_are_the_directories_fragpipe_made(case, rep, tmp_path):
    fp = _fp_groups(case)
    rows = [_row(k, e, rep) for e, ks in (("expA", ("a1", "a2")), ("expB", ("b1",))) for k in ks]
    entries = sd.derive("philosopher-report", {}, _set(rows), tmp_path).params["experiments"]
    ours = group_runs_by_experiments([Path(f"interact-{r['sample_key']}.pep.xml") for r in rows], entries)
    assert {g: [p.name.split("-")[1].split(".")[0] for p in ps] for g, ps in ours.items()} == fp
    assert list(ours) == _fp_psm_dirs(case)          # the psm.tsv directories IonQuant is given
