"""Reading what a builder returns, in tests: a plain argv or a step plan.

Builders that run more than one program return a `stepplan.StepPlan` (desk-S2B1)
instead of `["bash", "-c", "a && b"]`; these helpers give the tests the same
views they used to cut out of that string.
"""
from __future__ import annotations

import shlex

from topdown_agent.service import stepplan


def main_argvs(cmd) -> list[list[str]]:
    """The programs that are the run, in order (a plain argv is one)."""
    if isinstance(cmd, stepplan.StepPlan):
        return [list(s.argv) for s in cmd.main]
    return [list(cmd)]


def the_argv(cmd) -> list[str]:
    """The one program a single-step build runs (its preparation aside)."""
    (argv,) = main_argvs(cmd)
    return argv


def chain(cmd) -> str:
    """The run as one line — the text the `bash -c` chain used to be."""
    if isinstance(cmd, stepplan.StepPlan):
        return cmd.display()
    return " ".join(shlex.quote(a) for a in cmd)


def prepare_runs(cmd) -> list[tuple[tuple[str, ...], str | None]]:
    """(argv, cwd) of each preparation program — what building used to run."""
    if not isinstance(cmd, stepplan.StepPlan):
        return []
    return [(s.argv, s.cwd) for s in cmd.steps if isinstance(s, stepplan.Run) and s.prepare]


def assert_no_shell(cmd) -> None:
    """The plan hands no script to a shell: every step is a program of its own."""
    assert isinstance(cmd, stepplan.StepPlan), cmd
    for s in cmd.steps:
        if isinstance(s, stepplan.Run):
            assert s.argv[0].rsplit("/", 1)[-1] not in ("bash", "sh"), s
            assert "-c" not in s.argv[:2], s


def carry_out(cmd, output_dir=None):
    """Do what the runner does before a plan's programs run: its preparation
    programs — through `subprocess.run`, which these tests stub to record
    them, as they recorded the builder's own calls before — and its local
    steps (links, directories, the seeded workspace). What the old builders
    did while building, skipped as they skipped it when `output_dir` does not
    exist. Returns `cmd`.
    """
    import subprocess

    if not isinstance(cmd, stepplan.StepPlan):
        return cmd
    if output_dir is not None and not output_dir.exists():
        return cmd
    for s in cmd.steps:
        if isinstance(s, stepplan.Run):
            if s.prepare:
                subprocess.run(list(s.argv), cwd=s.cwd, check=True,
                               capture_output=True, text=True)
        else:
            stepplan.do_local(s)
    return cmd
