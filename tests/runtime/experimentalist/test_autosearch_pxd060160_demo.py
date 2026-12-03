"""Smoke coverage for the PXD060160 autosearch demo script."""
from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

from tests.helpers.state import state_db_file


def _load_demo_module():
    script = Path(__file__).resolve().parents[3] / "scripts" / "autosearch_pxd060160_demo.py"
    spec = importlib.util.spec_from_file_location("autosearch_pxd060160_demo", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


async def test_pxd060160_demo_reaches_plateau_with_autosearch_artifacts(tmp_path: Path):
    demo = _load_demo_module()
    args = demo.build_parser().parse_args([
        "--no-sync",
        "--run-id", "smoke",
        "--outputs", str(tmp_path / "runs"),
        "--db", str(state_db_file(tmp_path)),
        "--data-dir", str(tmp_path / "PXD060160"),
    ])

    summary = await demo.run_demo(args)

    assert summary["stop_reason"] == "goal_met"
    assert summary["trajectory"] == [930, 1180, 1420, 1620, 1640, 1644]
    run_dir = Path(summary["outputs_dir"])
    assert json.loads((run_dir / "results.json").read_text())["best_metric_values"] == {
        "proteoform_pass_count": 1644.0,
    }
    assert (run_dir / "demo_report.md").exists()
    # cycle 0 is the bootstrap baseline the engine measures before reasoning
    assert sorted(p.name for p in (run_dir / "checkpoints").glob("cycle_*.json")) == [
        f"cycle_{i:05d}.json" for i in range(0, 6)
    ]

    with sqlite3.connect(state_db_file(tmp_path)) as cx:
        stage_count = cx.execute(
            "SELECT count(*) FROM cycle_stage_outputs WHERE run_id = 'smoke'",
        ).fetchone()[0]
        proposal_count = cx.execute(
            "SELECT count(*) FROM sweep_proposals WHERE run_id = 'smoke'",
        ).fetchone()[0]
    assert stage_count == 30
    assert proposal_count == 5


async def test_pxd060160_demo_can_insert_extra_exploration_rounds(tmp_path: Path):
    demo = _load_demo_module()
    args = demo.build_parser().parse_args([
        "--no-sync",
        "--run-id", "smoke-extra",
        "--outputs", str(tmp_path / "runs"),
        "--db", str(state_db_file(tmp_path)),
        "--data-dir", str(tmp_path / "PXD060160"),
        "--extra-explore-rounds", "2",
    ])

    summary = await demo.run_demo(args)

    assert summary["stop_reason"] == "goal_met"
    assert summary["extra_explore_rounds"] == 2
    assert summary["trajectory"] == [930, 1013, 1097, 1180, 1420, 1620, 1640, 1644]
    assert [row["plan"] for row in summary["cycles"][:4]] == [
        "tool-default",
        "unknown-explore-e15-s1",
        "unknown-explore-e14-s2",
        "wider-shift-search",
    ]

    with sqlite3.connect(state_db_file(tmp_path)) as cx:
        stage_count = cx.execute(
            "SELECT count(*) FROM cycle_stage_outputs WHERE run_id = 'smoke-extra'",
        ).fetchone()[0]
        proposal_count = cx.execute(
            "SELECT count(*) FROM sweep_proposals WHERE run_id = 'smoke-extra'",
        ).fetchone()[0]
    assert stage_count == 42          # 7 reasoning cycles; the baseline is the bootstrap
    assert proposal_count == 7
