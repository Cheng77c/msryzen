"""Tests for runtime.experimentalist.config."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from topdown_agent.runtime.experimentalist.config import (
    NotificationChannel,
    ResourceBudget,
    RunConfig,
)
from topdown_agent.runtime.experimentalist.goal_dsl import GoalAny, GoalThreshold


MINIMAL_YAML = """
dataset_path: /data/PXD045330.msalign
fasta_path: /data/uniprot.fasta
goal:
  threshold: { metric: pfm, op: ">=", value: 1800 }
budget:
  max_cpu_hours: 20
  max_wall_clock_hours: 24
  max_disk_gb: 50
"""


def _write_yaml(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "run.yaml"
    p.write_text(text)
    return p


class TestRunConfigParsing:
    def test_minimal(self, tmp_path: Path):
        cfg = RunConfig.from_yaml(_write_yaml(tmp_path, MINIMAL_YAML))
        assert cfg.run_id.startswith("run-")
        assert cfg.dataset_path == Path("/data/PXD045330.msalign")
        assert cfg.fasta_path == Path("/data/uniprot.fasta")
        assert isinstance(cfg.goal, GoalThreshold)
        assert cfg.budget_max_cpu_hours == 20.0
        # Defaults
        assert cfg.confirmation_runs == 1
        assert cfg.unattended_max_hours == 24
        assert cfg.hard_wall_hours == 72
        assert cfg.allow_knowledge_write is False
        assert cfg.aggregate == "median"
        # Default notification = file channel
        assert len(cfg.notification_channels) == 1
        assert cfg.notification_channels[0].type == "file"

    def test_explicit_run_id(self, tmp_path: Path):
        text = MINIMAL_YAML + "run_id: my-custom-id\n"
        cfg = RunConfig.from_yaml(_write_yaml(tmp_path, text))
        assert cfg.run_id == "my-custom-id"

    def test_composite_goal(self, tmp_path: Path):
        text = """
dataset_path: /d.msalign
fasta_path: /f.fa
goal:
  any:
    - threshold: { metric: pfm, op: ">=", value: 1800 }
    - plateau: { metric: pfm, cycles: 5, eps: 0.01 }
budget:
  max_cpu_hours: 1
  max_wall_clock_hours: 1
  max_disk_gb: 1
"""
        cfg = RunConfig.from_yaml(_write_yaml(tmp_path, text))
        assert isinstance(cfg.goal, GoalAny)
        assert len(cfg.goal.children) == 2

    def test_missing_required_field(self, tmp_path: Path):
        text = "dataset_path: /d.msalign\nfasta_path: /f.fa\ngoal: {threshold: {metric: x, op: '>=', value: 1}}\n"
        with pytest.raises(ValueError, match="budget"):
            RunConfig.from_yaml(_write_yaml(tmp_path, text))

    def test_missing_budget_field(self, tmp_path: Path):
        text = """
dataset_path: /d.msalign
fasta_path: /f.fa
goal: { threshold: { metric: x, op: ">=", value: 1 } }
budget:
  max_cpu_hours: 1
  max_disk_gb: 1
"""
        with pytest.raises(ValueError, match="max_wall_clock_hours"):
            RunConfig.from_yaml(_write_yaml(tmp_path, text))

    def test_slack_channel(self, tmp_path: Path):
        text = MINIMAL_YAML + """
notification_channels:
  - type: slack
    webhook_url: https://hooks.slack.com/xyz
"""
        cfg = RunConfig.from_yaml(_write_yaml(tmp_path, text))
        assert len(cfg.notification_channels) == 2
        slack = [c for c in cfg.notification_channels if c.type == "slack"][0]
        assert slack.webhook_url == "https://hooks.slack.com/xyz"

    def test_slack_channel_missing_url(self, tmp_path: Path):
        text = MINIMAL_YAML + """
notification_channels:
  - type: slack
"""
        with pytest.raises(ValueError, match="webhook_url"):
            RunConfig.from_yaml(_write_yaml(tmp_path, text))

    def test_unknown_channel_type(self, tmp_path: Path):
        text = MINIMAL_YAML + """
notification_channels:
  - type: pigeon
"""
        with pytest.raises(ValueError, match="Unknown notification channel"):
            RunConfig.from_yaml(_write_yaml(tmp_path, text))

    def test_risk_overrides(self, tmp_path: Path):
        text = MINIMAL_YAML + """
risk_overrides:
  submit_toppic: medium
  propose_knowledge_entry: high
"""
        cfg = RunConfig.from_yaml(_write_yaml(tmp_path, text))
        d = dict(cfg.risk_overrides)
        assert d["submit_toppic"] == "medium"
        assert d["propose_knowledge_entry"] == "high"

    def test_invalid_risk_override(self, tmp_path: Path):
        text = MINIMAL_YAML + """
risk_overrides:
  submit_toppic: extreme
"""
        with pytest.raises(ValueError, match="safe/medium/high"):
            RunConfig.from_yaml(_write_yaml(tmp_path, text))

    def test_invalid_aggregate(self, tmp_path: Path):
        text = MINIMAL_YAML + "aggregate: mean\n"
        with pytest.raises(ValueError, match="aggregate"):
            RunConfig.from_yaml(_write_yaml(tmp_path, text))

    def test_confirmation_runs(self, tmp_path: Path):
        text = MINIMAL_YAML + "confirmation_runs: 3\n"
        cfg = RunConfig.from_yaml(_write_yaml(tmp_path, text))
        assert cfg.confirmation_runs == 3

    def test_confirmation_runs_min(self, tmp_path: Path):
        text = MINIMAL_YAML + "confirmation_runs: 0\n"
        with pytest.raises(ValueError, match="confirmation_runs"):
            RunConfig.from_yaml(_write_yaml(tmp_path, text))


class TestResourceBudget:
    def test_make_budget(self):
        cfg = RunConfig.from_dict(yaml.safe_load(MINIMAL_YAML))
        b = cfg.make_budget()
        assert isinstance(b, ResourceBudget)
        assert b.max_cpu_hours == 20.0
        assert b.used_cpu_hours == 0.0

    def test_cpu_used_pct(self):
        b = ResourceBudget(max_cpu_hours=10, max_wall_clock_hours=10, max_disk_gb=10)
        b.used_cpu_hours = 8
        assert b.cpu_used_pct == 0.8

    def test_cpu_hard_wall(self):
        b = ResourceBudget(max_cpu_hours=10, max_wall_clock_hours=10, max_disk_gb=10)
        b.used_cpu_hours = 10
        assert b.any_hard_wall_hit

    def test_cpu_pct_capped(self):
        b = ResourceBudget(max_cpu_hours=10, max_wall_clock_hours=10, max_disk_gb=10)
        b.used_cpu_hours = 20
        assert b.cpu_used_pct == 1.0


def test_serializable_dict_round_trip(tmp_path: Path):
    cfg = RunConfig.from_yaml(_write_yaml(tmp_path, MINIMAL_YAML))
    d = cfg.to_serializable_dict()
    # Must be JSON-serializable
    import json
    json.dumps(d)
    assert d["dataset_path"] == str(Path("/data/PXD045330.msalign"))  # a native path on every platform
    assert d["goal_type"] == "GoalThreshold"
