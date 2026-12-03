"""g6fixUC: the long-job hints say a single process has a CPU time limit."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TC = ROOT / "topdown_agent" / "skills" / "topdown-intact-mass-isoforms"


def test_the_skill_card_and_script_say_one_process_has_a_cpu_time_limit():
    card = (TC / "SKILL.md").read_text(encoding="utf-8")
    script = (TC / "scripts" / "targeted_eic.py").read_text(encoding="utf-8")
    assert "单个进程有 CPU 时间上限" in card and "分批或并行" in card
    assert "A single process has a CPU time limit" in script
    assert "batches or in parallel" in script


def test_the_cpu_limit_receipt_names_the_foreground_ampersand_wait_way_to_run_in_parallel():
    from topdown_agent.agent.tools.bash_ops import _cpu_limit_note
    note = _cpu_limit_note(600)
    assert "in the same foreground command with `&` and `wait`" in note
