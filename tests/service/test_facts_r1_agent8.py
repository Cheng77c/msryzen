"""R1-AGENT8 (DEC-114): a q-value fact is counted at the threshold the run used.

G3-AGENT dp-name-trap r1/r2: percolator ran with --testFDR 0.05, but facts.json said
``q_threshold: 0.01, target_at_q: 0`` for all three samples (truth 60/140/112 at 5 %). The agent
read the fact, then either retracted its own correct 5 % count (r1) or reported 0 (r2).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS

from .test_facts import _outputs
from .test_facts_r1_agent import _PERC_HEAD

#: five of these are <= 0.05, two <= 0.01, one is 0.02-0.04 only
QS = [0.5, 0.2, 0.005, 0.01, 0.02, 0.04, 0.05, 0.06]


def _facts(tmp_path: Path, params: dict) -> dict:
    rows = "".join(f"s.{i}\t0\t{q}\t0.03\tK.PEP{i}.R\tsp|P{i}|X_HUMAN;\n" for i, q in enumerate(QS))
    (tmp_path / "target_psms.tsv").write_text(_PERC_HEAD + rows)
    return compute_facts(TOOL_SPECS["percolator"], output_files=_outputs("percolator", tmp_path),
                         input_paths=(), params={**params, "only_psms": True})


def test_percolator_fact_is_counted_at_the_run_test_fdr(tmp_path: Path) -> None:
    f = _facts(tmp_path, {"test_fdr": 0.05, "train_fdr": 0.05})
    assert f["psm_fdr"]["q_threshold"] == 0.05
    assert f["psm_fdr"]["target_at_q"] == 5          # 0.005 0.01 0.02 0.04 0.05
    assert f["psm_fdr"]["fdr"] == 0.05


def test_the_test_fdr_decides_not_the_train_fdr(tmp_path: Path) -> None:
    f = _facts(tmp_path, {"test_fdr": 0.01, "train_fdr": 0.05})
    assert f["psm_fdr"]["q_threshold"] == 0.01 and f["psm_fdr"]["target_at_q"] == 2


@pytest.mark.parametrize("params", [{}, {"test_fdr": None}])
def test_a_run_without_the_param_uses_the_tool_default(tmp_path: Path, params: dict) -> None:
    f = _facts(tmp_path, params)
    assert f["psm_fdr"]["q_threshold"] == 0.01 and f["psm_fdr"]["target_at_q"] == 2


def test_a_text_value_is_read_as_the_number_it_is(tmp_path: Path) -> None:
    f = _facts(tmp_path, {"test_fdr": "0.05"})
    assert f["psm_fdr"]["q_threshold"] == 0.05 and f["psm_fdr"]["target_at_q"] == 5


def test_an_unreadable_value_falls_back_and_never_fails_the_fact(tmp_path: Path) -> None:
    f = _facts(tmp_path, {"test_fdr": "five percent"})
    assert f["facts_status"] == "ok"
    assert f["psm_fdr"]["q_threshold"] == 0.01


def test_the_identification_rate_cut_names_the_run_threshold(tmp_path: Path) -> None:
    """The rate line the agent reads cites the cut of the numerator: it must not say 1 %."""
    from topdown_agent.service.facts import _numerator

    f = _facts(tmp_path, {"test_fdr": 0.05})
    assert _numerator(f) == (1, 5, ("fdr", 0.05))


@pytest.mark.parametrize("value", [5, 0.0, "0.05", "five percent"])
def test_fdr_and_q_threshold_are_one_number_in_one_fact(tmp_path: Path, value) -> None:
    """FABLE-1 #1: a text or out-of-range test_fdr must not leave fdr raw beside a fallen-back q_threshold."""
    p = _facts(tmp_path, {"test_fdr": value})["psm_fdr"]
    assert isinstance(p["q_threshold"], float) and isinstance(p["fdr"], float)
    assert p["fdr"] == p["q_threshold"] and 0.0 < p["q_threshold"] <= 1.0


def test_declarative_psm_fact_may_carry_fdr_param() -> None:
    """P4-INTEGRATE: facts v2's FACT_KEYS lets a toolpack's psm fact name the cut-off param."""
    from topdown_agent.service.declarative import contract_facts
    got = contract_facts({"contract": {"facts": {"psm": {
        "output_type": "x_tsv", "q_column": "q", "fdr_param": "test_fdr"}}}})
    assert got["psm"]["fdr_param"] == "test_fdr"
