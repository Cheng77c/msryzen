"""The per-search timeout must be configurable without editing code.

Four runs in the 43-sample benchmark died against the 32 MB pea database: each
search exceeded the hard-coded 1800 s, both candidates in a cycle timed out, and
three such cycles ended the run. The limit was reachable only by editing the
factory default, so an operator who knew the database was large had no way to
raise it.
"""
from __future__ import annotations

import topdown_agent.cli.run as run_cli
from topdown_agent.cli.run import resolve_toppic_timeout, resolve_tool_binary
from topdown_agent.runtime.experimentalist.config import RunConfig
from topdown_agent.runtime.experimentalist.stages.execute import (
    ExecuteStage,
    TOPPIC_TIMEOUT_SECONDS,
)


class TestTimeoutResolution:
    def test_default_matches_two_hours(self):
        assert TOPPIC_TIMEOUT_SECONDS == 7200
        assert ExecuteStage().timeout_seconds == 7200
        assert resolve_toppic_timeout(env={}) == 7200

    def test_configured_run_config_timeout_is_used_when_env_unset(self, tmp_path):
        cfg = RunConfig.from_dict({
            "fasta_path": str(tmp_path / "db.fasta"),
            "dataset_path": str(tmp_path / "in.msalign"),
            "budget": {"max_cpu_hours": 1.0, "max_wall_clock_hours": 1.0, "max_disk_gb": 1.0},
            "toppic_timeout_seconds": 9000,
        })
        assert cfg.toppic_timeout_seconds == 9000
        assert resolve_toppic_timeout(env={}, configured=cfg.toppic_timeout_seconds) == 9000

    def test_env_override_is_honoured(self):
        assert resolve_toppic_timeout(env={"TOPPIC_TIMEOUT_SECONDS": "5400"}) == 5400
        assert resolve_toppic_timeout(env={"TOPPIC_TIMEOUT_SECONDS": "5400"}, configured=9000) == 5400

    def test_unparseable_override_falls_back(self):
        assert resolve_toppic_timeout(env={"TOPPIC_TIMEOUT_SECONDS": "soon"}) == 7200

    def test_non_positive_override_falls_back(self):
        assert resolve_toppic_timeout(env={"TOPPIC_TIMEOUT_SECONDS": "0"}) == 7200
        assert resolve_toppic_timeout(env={"TOPPIC_TIMEOUT_SECONDS": "-1"}) == 7200


class TestBinaryResolution:
    """The sweep spawns toppic/topfd itself instead of going through the tool
    service, so it never saw ``tool_service.toml``'s binary path and died with
    ``FileNotFoundError: 'toppic'`` wherever the suite is installed outside
    PATH (the packaged image puts it in /opt/toppic-suite/bin)."""

    def test_explicit_override_wins(self, monkeypatch):
        monkeypatch.setattr(run_cli.shutil, "which", lambda _: "/usr/bin/toppic")
        assert resolve_tool_binary(
            "toppic", env={"TOPPIC_BINARY": "/custom/toppic"},
        ) == "/custom/toppic"

    def test_override_is_per_tool(self, monkeypatch):
        monkeypatch.setattr(run_cli.shutil, "which", lambda _: None)
        monkeypatch.setattr(run_cli, "_configured_binary", lambda _: None)
        env = {"TOPFD_BINARY": "/custom/topfd"}
        assert resolve_tool_binary("topfd", env=env) == "/custom/topfd"
        assert resolve_tool_binary("toppic", env=env) == "toppic"

    def test_path_lookup_when_no_override(self, monkeypatch):
        monkeypatch.setattr(
            run_cli.shutil, "which", lambda name: f"/somewhere/{name}",
        )
        assert resolve_tool_binary("toppic", env={}) == "/somewhere/toppic"

    def test_falls_back_to_configured_location_off_path(self, monkeypatch, tmp_path):
        configured = tmp_path / "toppic"
        configured.touch()
        monkeypatch.setattr(run_cli.shutil, "which", lambda _: None)
        monkeypatch.setattr(run_cli, "_configured_binary", lambda _: str(configured))
        assert resolve_tool_binary("toppic", env={}) == str(configured)

    def test_ignores_configured_location_that_does_not_exist(self, monkeypatch):
        monkeypatch.setattr(run_cli.shutil, "which", lambda _: None)
        monkeypatch.setattr(run_cli, "_configured_binary", lambda _: "/nope/toppic")
        assert resolve_tool_binary("toppic", env={}) == "toppic"

    def test_bare_name_is_the_last_resort(self, monkeypatch):
        """Never invent a path: an unresolvable tool must still produce the
        system's own ENOENT naming the command the operator asked for."""
        monkeypatch.setattr(run_cli.shutil, "which", lambda _: None)
        monkeypatch.setattr(run_cli, "_configured_binary", lambda _: None)
        assert resolve_tool_binary("toppic", env={}) == "toppic"


class TestStagesUseResolvedBinaries:
    def test_execute_stage_gets_the_resolved_toppic(self, monkeypatch, tmp_path):
        """Regression: the Execute stage used to construct its runner with the
        bare default, so resolution never reached the subprocess."""
        from topdown_agent.runtime.experimentalist.config import RunConfig

        monkeypatch.setenv("TOPPIC_BINARY", "/opt/toppic-suite/bin/toppic")
        monkeypatch.setenv("TOPFD_BINARY", "/opt/toppic-suite/bin/topfd")
        cfg = RunConfig(
            run_id="r1",
            dataset_path=None,
            fasta_path=tmp_path / "db.fasta",
            goal=None,
            budget_max_cpu_hours=1.0,
            budget_max_wall_clock_hours=1.0,
            budget_max_disk_gb=1.0,
            mzml_path=tmp_path / "in.mzML",
            mode="joint",
        )
        stages = run_cli._make_stages(cfg, tmp_path)
        execute = next(s for s in stages if s.name == "execute")
        assert execute.runner._binary == "/opt/toppic-suite/bin/toppic"
        assert execute.topfd_runner._binary == "/opt/toppic-suite/bin/topfd"
        # the tool service's [env] reaches the subprocess (topfd needs its lib dir)
        assert execute.topfd_runner._env is not None
        # TopFD's own limits, not the search's; threads are the stage's to deal out
        assert execute.topfd_runner._stall_seconds == 20 * 60
        assert execute.timeout_seconds == 7200
        assert execute.topfd_timeout_seconds == 6 * 3600 and execute.physical_cores >= 1
        assert "--thread-number" not in execute.topfd_extra_args

    def test_toppic_mode_runs_no_topfd_even_with_an_mzml(self, tmp_path):
        """A toppic sweep searches the given msalign; an mzML alongside it is inert."""
        from topdown_agent.runtime.experimentalist.config import RunConfig

        cfg = RunConfig(
            run_id="r1", dataset_path=tmp_path / "in.msalign",
            fasta_path=tmp_path / "db.fasta", goal=None, budget_max_cpu_hours=1.0,
            budget_max_wall_clock_hours=1.0, budget_max_disk_gb=1.0,
            mzml_path=tmp_path / "in.mzML",
        )
        execute = next(s for s in run_cli._make_stages(cfg, tmp_path) if s.name == "execute")
        assert execute.topfd_runner is None and execute.mzml_path is None
