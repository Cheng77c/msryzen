"""philosopher-report experiments vs a combined PeptideProphet output."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.runtime.samples import group_runs_by_experiments
from topdown_agent.service import checks
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS


def _seed_report(tmp_path: Path, *runs: str) -> tuple[Path, ...]:
    peps = []
    for run in runs:
        p = tmp_path / f"interact-{run}.pep.xml"
        p.write_text("<msms_pipeline_analysis/>", encoding="utf-8")
        peps.append(p)
    fas = tmp_path / "decoy.fas"
    fas.write_text(">sp|P1|X\nM\n>rev_sp|P1|X\nM\n", encoding="utf-8")
    return (*peps, fas)


def test_a_combined_pepxml_against_several_experiments_points_at_combine(tmp_path: Path):
    """cai2019 rerun: peptideprophet combine=true merged every run into one
    interact-PXD file; the report refused it and the agent kept rewiring the
    downstream steps for an hour because nothing named the upstream cause."""
    with pytest.raises(InputError) as e:
        checks.validate_inputs(
            TOOL_SPECS["philosopher-report"],
            _seed_report(tmp_path, "PXD"),
            {"experiments": ["day30a=day30a_*", "day59a=day59a_*"]},
        )
    assert "combine=false" in str(e.value)


def test_per_run_pepxmls_that_do_not_match_get_no_combine_hint(tmp_path: Path):
    with pytest.raises(InputError) as e:
        checks.validate_inputs(
            TOOL_SPECS["philosopher-report"],
            _seed_report(tmp_path, "x_1", "y_1"),
            {"experiments": ["day30a=day30a_*", "day59a=day59a_*"]},
        )
    assert "combine" not in str(e.value)


# ── WINFIX-G3B: run names are matched case-insensitively, and a tool's `_c` suffix is no sample ──
# G3-WINPC F5: a batch report derived `e2_3=A1`, the crystalc output was `A1_c.pepXML` and the
# Windows side showed it lower-cased; fnmatchcase refused all four runs.

def _peps(*names):
    return [Path(f"interact-{n}.pep.xml") for n in names]


@pytest.mark.parametrize("run,entry", [
    ("a1_c", "e=A1"),            # lower-cased run, `_c` from crystalc
    ("A1_c", "e=A1"),            # `_c` only
    ("a1", "e=A1"),              # case only
    ("A1", "e=a1"),              # entry lower-cased
    ("HeLa_rep1_c", "e=hela_rep1"),
    ("A1", "e=A?"),              # globs fold too
])
def test_a_run_matches_its_entry_whatever_the_case_or_tool_suffix(run, entry):
    assert group_runs_by_experiments(_peps(run), [entry]) == {"e": _peps(run)}


def test_the_longer_name_is_not_swallowed_by_the_shorter_one():
    """A1 and A10 are two samples: `a10_c` must not land in A1 (the boundary rule of
    runtime.samples.attribute)."""
    groups = group_runs_by_experiments(_peps("a1_c", "a10_c"), ["e1=A1", "e2=A10"])
    assert groups == {"e1": _peps("a1_c"), "e2": _peps("a10_c")}


def test_an_exact_name_beats_a_prefix_of_another_entry():
    """Samples `x` and `x_c` both exist: x_c.pepXML is x_c's, not x's."""
    groups = group_runs_by_experiments(_peps("x", "x_c"), ["a=x", "b=x_c"])
    assert groups == {"a": _peps("x"), "b": _peps("x_c")}


def test_the_longest_prefix_wins_among_prefix_matches():
    groups = group_runs_by_experiments(_peps("s_1_c"), ["a=s", "b=s_1"])
    assert groups == {"b": _peps("s_1_c")}


def test_a_bare_glob_names_the_experiment_after_the_run_as_written():
    assert set(group_runs_by_experiments(_peps("A1_c"), ["*"])) == {"A1_c"}


def test_a_name_that_only_shares_letters_is_still_refused():
    with pytest.raises(InputError, match="no entry matches"):
        group_runs_by_experiments(_peps("a1x"), ["e=A1"])


# ── WINFIX-G3AB-FIX1: a run taken in only by name prefix is never silent; the longest entry wins ──

def test_ctrl_entry_takes_ctrl_treat_mix_and_says_so():
    notes: list[str] = []
    groups = group_runs_by_experiments(_peps("ctrl", "ctrl_treat_mix"), ["c=ctrl"], notes)
    assert groups == {"c": _peps("ctrl", "ctrl_treat_mix")}
    assert len(notes) == 1 and "ctrl_treat_mix" in notes[0] and "'ctrl'" in notes[0] and "c" in notes[0]


def test_whole_name_matches_are_not_noted():
    notes: list[str] = []
    group_runs_by_experiments(_peps("A1", "a1"), ["e=A1"], notes)
    group_runs_by_experiments(_peps("A1"), ["e=A?"], notes)
    assert notes == []


def test_longest_prefix_entry_wins_and_is_the_one_named():
    notes: list[str] = []
    groups = group_runs_by_experiments(_peps("ctrl_treat_mix"), ["c=ctrl", "t=ctrl_treat"], notes)
    assert groups == {"t": _peps("ctrl_treat_mix")}
    assert "'ctrl_treat'" in notes[0] and "'ctrl'" not in notes[0]


def test_build_command_puts_the_prefix_notice_in_the_plan(tmp_path):
    inputs = []
    for n in ("ctrl", "ctrl_treat_mix"):
        p = tmp_path / f"interact-{n}.pep.xml"
        p.write_text("<msms_pipeline_analysis/>")
        inputs.append(p)
    fas = tmp_path / "decoy.fas"
    fas.write_text(">sp|P1|X\nM\n>rev_sp|P1|X\nM\n")
    out = tmp_path / "out"
    out.mkdir()
    spec = TOOL_SPECS["philosopher-report"]
    params = {n: p.default for n, p in spec.param_defs.items() if p.default is not None}
    params["experiments"] = ["c=ctrl"]
    res = wrapper_exec.dry_run(spec, params, (*inputs, fas), out)
    shown = [a for s in res.steps for a in s.get("run", ()) if "name prefix" in a]
    assert len(shown) == 1 and "ctrl_treat_mix" in shown[0]
    params["experiments"] = ["c=ctrl", "m=ctrl_treat_mix"]
    res = wrapper_exec.dry_run(spec, params, (*inputs, fas), out)
    assert not [a for s in res.steps for a in s.get("run", ()) if "name prefix" in a]


def test_unsupported_reason_has_no_test_data_wording():
    from topdown_agent.templates.policy import UNSUPPORTED_TEMPLATE_REASONS
    for text in UNSUPPORTED_TEMPLATE_REASONS.values():
        assert "test data" not in text and "测试数据" not in text
