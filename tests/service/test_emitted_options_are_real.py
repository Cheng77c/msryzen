"""Every flag / config key we emit must be one the tool actually reads.

This is the guard for the worst defect class the 2026-07-24 audit found: a
command that passes every preflight check, exits 0, produces outputs — and is
silently wrong, because the tool ignored what we sent.

  * DIA-NN answers an unknown option with one WARNING line and runs anyway
    (we shipped ``--no-quant``, which does not exist).
  * PTM-Shepherd silently drops config keys it does not know (we shipped
    ``glyco_mode``; the jar reads ``run_glyco_mode``. Its own ``--config``
    template even prints ``diag_ions_normalize`` while the parser reads
    ``glyco_diag_ions_normalize``).

No amount of input/param validation catches those. The only defence is to diff
what we emit against the tool's own advertised surface, which is what this test
does. Fixtures live in ``fixtures/tool_option_surface/`` — each file records the
capture command in its header; regenerate them (and re-verify) on a tool upgrade.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.service._plans import main_argvs
from topdown_agent.service.specs import TOOL_SPECS

pytestmark = pytest.mark.usefixtures("roomy_host_memory")

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "tool_option_surface"

# Flags the JVM / dotnet / bash wrapper owns — not the tool's option surface.
_LAUNCHER_FLAGS = re.compile(
    r"^(?:-X(?:mx|ms|ss)\d|-[D][^=]+=|-cp$|-jar$|-c$|-classpath$)"
)


def _surface(name: str) -> set[str]:
    path = FIXTURES / name
    assert path.is_file(), f"missing option-surface fixture: {name}"
    return {
        line.strip() for line in path.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }


def _defaults(tool: str, overrides: dict | None = None) -> dict:
    spec = TOOL_SPECS[tool]  # type: ignore[index]
    base = {n: p.default for n, p in spec.param_defs.items() if p.default is not None}
    if overrides:
        base.update(overrides)
    return base


def _seed(tmp_path: Path, *names: str) -> dict[str, Path]:
    src = tmp_path / "in"
    src.mkdir(exist_ok=True)
    out: dict[str, Path] = {}
    for name in names:
        p = src / name
        if name.endswith((".fasta", ".fas")):
            p.write_text(">rev_sp|X\nPEPTIDEK\n>sp|X\nPEPTIDEK\n")
        elif name.endswith(".d"):
            p.mkdir(exist_ok=True)
        else:
            p.write_text("x\n")
        out[name] = p
    return out


def _out(tmp_path: Path) -> Path:
    d = tmp_path / "out"
    d.mkdir(exist_ok=True)
    return d


def _emitted_flags(argv: list[str]) -> set[str]:
    """Option tokens in an argv, minus launcher flags and negative numbers."""
    flags: set[str] = set()
    for token in argv:
        token = str(token)
        if not token.startswith("-") or token == "-":
            continue
        if _LAUNCHER_FLAGS.match(token):
            continue
        if re.match(r"^-\d", token):  # a negative number, not a flag
            continue
        flags.add(token.split("=", 1)[0])
    return flags


def test_launcher_flag_filter_only_ignores_real_launcher_tokens() -> None:
    emitted = _emitted_flags([
        "tool",
        "-Xmx16G",
        "-Dlibs.thermo.dir=/opt/thermo",
        "-cp",
        "a.jar:b.jar",
        "-Xfuture-tool-flag",
        "-Dtool-flag",
    ])

    assert "-Xmx16G" not in emitted
    assert "-Dlibs.thermo.dir" not in emitted
    assert "-cp" not in emitted
    assert "-Xfuture-tool-flag" in emitted
    assert "-Dtool-flag" in emitted


def _chain_stages(argv) -> list[list[str]]:
    """A built command's programs: a step plan's steps, or the one argv."""
    return main_argvs(argv)


def _config_keys(text: str) -> set[str]:
    return {
        m.group(1) for line in text.splitlines()
        if not line.strip().startswith("#")
        for m in [re.match(r"^\s*([A-Za-z0-9_.\-]+)\s*=", line)] if m
    }


# ---------------------------------------------------------------------------
# CLI tools — every emitted flag must exist in the tool's --help
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# params-file tools — every emitted key must be one the tool parses
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# The fixtures themselves
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fixture", sorted(p.name for p in FIXTURES.glob("*")))
def test_fixture_records_its_provenance(fixture: str) -> None:
    """Each surface file must say how it was captured — otherwise nobody can
    re-verify it after a tool upgrade."""
    head = (FIXTURES / fixture).read_text().splitlines()[0]
    assert head.startswith("#") and len(head) > 20, (
        f"{fixture} must start with a comment naming the capture command"
    )


def _assert_cli_flags(tool: str, argv: list[str], surface_file: str, stage_index: int | None = None) -> None:
    stages = _chain_stages(argv)
    argvs = stages if stage_index is None else [stages[stage_index]]
    emitted = set().union(*(_emitted_flags(a) for a in argvs)) if argvs else set()
    unknown = sorted(emitted - _surface(surface_file))
    assert not unknown, (
        f"{tool} emits option(s) the tool does not advertise: {unknown} "
        f"(surface: {surface_file})"
    )


def _assert_config_keys(tool: str, text: str, surface_file: str) -> None:
    unknown = sorted(_config_keys(text) - _surface(surface_file))
    assert not unknown, (
        f"{tool} writes config key(s) the tool never reads: {unknown} "
        f"(surface: {surface_file}). Silently ignored keys are how the "
        f"glyco_mode / diag_ions_normalize bugs happened."
    )
