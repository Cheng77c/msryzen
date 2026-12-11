"""I4: a failure can be traced to its cause.

Every tool of the registry, real runner and real spec, stub program:

- exits non-zero after saying one sentence on stderr / on stdout: the run's `error_message`
  must carry that sentence verbatim (the tool's own words, DEC-014 §5);
- dies of a signal: the `error_message` classifies the signal (-9, -15, -6 have their own
  wording, any other signal is named by its number).

The stub exits right after saying it (the runner drains the pipe after the process is gone, P0-4b).
The sentence starts with `Error:` / `ERROR`, the shapes the product quotes (failure_words
rules): a line with no sign of failure in it is not quoted by design.
"""
from __future__ import annotations

import asyncio
import shlex
import signal
from pathlib import Path

import pytest

from tests.invariants import _support_i347 as S
from topdown_agent.service.specs import TOOL_SPECS

NAMES = S.tool_names()
SUPERVISED_TOOL = NAMES[0]


def _sentence(name: str, stream: str) -> str:
    return f"Error: INV4 {stream} {name} cannot open zq9-{name}.dat"


# what the product says for a signal death (hard-coded here, not read from the product)
SIGNALS = {
    "SIGKILL": (signal.SIGKILL, "被系统或用户终止"),
    "SIGTERM": (signal.SIGTERM, "被终止"),
    "SIGABRT": (signal.SIGABRT, "异常中止"),
    "SIGUSR1": (signal.SIGUSR1, f"被信号 {int(signal.SIGUSR1)} 终止"),
}


def _case_argv(name: str, case: str) -> list[str]:
    if case == "stderr":
        return ["/bin/sh", "-c", f"printf '%s\\n' {shlex.quote(_sentence(name, 'stderr'))} >&2; exit 3"]
    if case == "stdout":
        return ["/bin/sh", "-c", f"printf '%s\\n' {shlex.quote(_sentence(name, 'stdout'))}; exit 3"]
    num, _note = SIGNALS[case]
    return ["/bin/sh", "-c", f"kill -{int(num)} $$"]


class _Results:
    """Lazily execute each (tool, case) on demand so xdist workers never duplicate the full matrix."""

    def __init__(self, base: Path) -> None:
        self._base = base
        self._cache: dict[tuple[str, str], object] = {}

    def __getitem__(self, key: tuple[str, str]):
        if key not in self._cache:
            name, case = key
            spec = TOOL_SPECS[name]
            supervised = (name == SUPERVISED_TOOL and case in SIGNALS)
            self._cache[key] = asyncio.run(
                S.run_sh(spec, self._base / name / case, _case_argv(name, case), supervised=supervised)
            )
        return self._cache[key]


@pytest.fixture(scope="module")
def results():
    mp = pytest.MonkeyPatch()
    S.no_sandbox(mp)
    scratch = S.scratch("i04", sandbox_safe=True)
    base = scratch.__enter__()
    try:
        yield _Results(base)
    finally:
        mp.undo()
        scratch.__exit__(None, None, None)


def _res(results, name: str, case: str):
    res = results[name, case]
    if isinstance(res, BaseException):
        raise res
    return res


@pytest.mark.parametrize("stream", ["stderr", "stdout"])
@pytest.mark.parametrize("name", NAMES)
def test_the_error_message_carries_the_tool_sentence_verbatim(name: str, stream: str, results) -> None:
    res = _res(results, name, stream)
    assert res.status == "failed", (res.status, res.error_message)
    assert _sentence(name, stream) in (res.error_message or ""), (res.error_code, res.error_message)


# Tools that take an ordinary non-zero exit as success when the products exist (the same four as in I3):
# killed by a signal they are judged failed with the signal named like any other tool.
ACCEPTS_NONZERO = {"crystalc", "mspathfindert", "percolator-to-pepxml", "ptmshepherd"}
SIGNAL_CASES = [pytest.param(name, sig, id=f"{name}-{sig}") for name in NAMES for sig in sorted(SIGNALS)]


def test_the_accept_nonzero_list_matches_the_registry() -> None:
    declared = {n for n, s in TOOL_SPECS.items() if s.accept_nonzero_exit_if_output_valid}
    assert declared == ACCEPTS_NONZERO, f"accept_nonzero tools are {sorted(declared)}: update the list"


@pytest.mark.parametrize("name,sig", SIGNAL_CASES)
def test_a_signal_death_is_classified(name: str, sig: str, results) -> None:
    num, note = SIGNALS[sig]
    res = _res(results, name, sig)
    assert res.status == "failed" and res.exit_code == -int(num), (res.status, res.exit_code, res.error_message)
    assert note in (res.error_message or ""), (res.error_code, res.error_message)


def test_wrapper_pack_fixture_failure_words_and_signals_are_attributed() -> None:
    """A ``run.form: wrapper`` tool runs through the I4 fixture with verbatim errors and signal notes."""
    mp = pytest.MonkeyPatch()
    S.no_sandbox(mp)
    try:
        with S.scratch("i04-wrap", sandbox_safe=True) as base:
            assert not base.is_relative_to(Path("/dev")), f"scratch root must stay outside /dev: {base}"
            spec = S.synthetic_wrapper_spec(base / "pkg")
            for stream in ("stderr", "stdout"):
                res = asyncio.run(S.run_sh(spec, base / spec.name / stream, _case_argv(spec.name, stream)))
                assert res.status == "failed", (res.status, res.error_message)
                assert _sentence(spec.name, stream) in (res.error_message or ""), (res.error_code, res.error_message)
            for sig, (num, note) in SIGNALS.items():
                res = asyncio.run(S.run_sh(spec, base / spec.name / sig, _case_argv(spec.name, sig)))
                assert res.status == "failed" and res.exit_code == -int(num), (
                    sig, res.status, res.exit_code, res.error_message)
                assert note in (res.error_message or ""), (sig, res.error_code, res.error_message)
    finally:
        mp.undo()
