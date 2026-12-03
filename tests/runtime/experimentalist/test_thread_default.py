"""TopPIC's thread count must not depend on remembering an environment variable.

The 43-sample benchmark ran every search single-threaded on a 128-core machine:
`TOPPIC_EXTRA_ARGS` was the only way to pass `--thread-number`, and nobody set it.
The count is now the Execute stage's (physical cores over concurrent searches);
the CLI only passes an operator's explicit choice through.
"""
from __future__ import annotations

from topdown_agent.cli.run import resolve_toppic_extra_args
from topdown_agent.runtime.experimentalist.stages.execute import _thread_args


class TestThreadDefault:
    def test_without_an_override_the_stage_sets_the_count(self):
        assert "--thread-number" not in resolve_toppic_extra_args(env={})
        args = _thread_args(list(resolve_toppic_extra_args(env={})), physical_cores=128, concurrency=1)
        assert args == ["--thread-number", "128"]

    def test_explicit_env_override_wins(self):
        args = resolve_toppic_extra_args(env={"TOPPIC_THREADS": "8"})
        assert args[args.index("--thread-number") + 1] == "8"
        assert _thread_args(list(args), physical_cores=128, concurrency=1) == []

    def test_thread_flag_already_in_extra_args_is_left_alone(self):
        args = resolve_toppic_extra_args(
            env={"TOPPIC_EXTRA_ARGS": "--thread-number 3 --lookup-table", "TOPPIC_THREADS": "8"})
        assert args.count("--thread-number") == 1
        assert args[args.index("--thread-number") + 1] == "3"

    def test_other_extra_args_are_preserved(self):
        args = resolve_toppic_extra_args(env={"TOPPIC_EXTRA_ARGS": "--lookup-table"})
        assert args == ("--lookup-table",)

    def test_single_core_machine_stays_at_one(self):
        assert _thread_args([], physical_cores=1, concurrency=2) == ["--thread-number", "1"]

    def test_unparseable_override_falls_back_rather_than_crashing(self):
        assert resolve_toppic_extra_args(env={"TOPPIC_THREADS": "many"}) == ()
