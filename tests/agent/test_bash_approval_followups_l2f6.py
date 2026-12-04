"""Regression tests for bash approval follow-ups collected from the L2-F4, L2-F5 and X-QN2 reviews."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.agent.test_bash_targets_short_options import _needs_parser, _setup_ws, _state
from topdown_agent.agent import bash_platform_tools as bpt
from topdown_agent.agent import permissions


def _behavior(cmd: str, ws: Path, mode: str = "auto") -> str:
    return permissions.decide("bash", {"commands": cmd}, _state(mode), workspace_root=str(ws)).behavior


@_needs_parser
@pytest.mark.parametrize("cmd", [
    "python3 -c'print(\"hi\")'",
    "python3 -c'import os'",
    "python3 -c\"print('hi')\"",
    "perl -e'print 1'",
])
def test_attached_inline_code_without_paths_matches_spaced_form(
    cmd: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`-c'code'` with no path-like text is allowed like `-c 'code'` (L2-F4 review-g/f follow-up)."""
    ws, _ = _setup_ws(tmp_path, monkeypatch)
    spaced = cmd.replace(" -c", " -c ", 1) if " -c" in cmd else cmd.replace("-e", "-e ", 1)
    assert _behavior(spaced, ws) == "allow"
    assert _behavior(cmd, ws) == "allow"


@_needs_parser
@pytest.mark.parametrize("cmd", [
    "python3 -c'open(\"/etc/hosts\").read()'",
    "python3 -c'open(\"/tmp/x\",\"w\")'",
    "python3 -c'open(\"~/x\")'",
    "python3 -c'open(\"link\")' ../x",
])
def test_attached_inline_code_with_path_hints_stays_ask(
    cmd: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Attached inline code that mentions paths is still scanned and never relaxed."""
    ws, _ = _setup_ws(tmp_path, monkeypatch)
    assert _behavior(cmd, ws) in {"ask", "deny"}


@pytest.mark.parametrize(("argv", "prog"), [
    (["java", "-jar", r"C:/opt/fp/MSFragger\ 4.4.jar", "p"], "java"),
    (["java", "-jar", r"C:\opt\fp\MSFragger\ 4.4.jar", "p"], "java"),
])
def test_drive_path_with_shell_escaped_space_keeps_jar_basename(argv: list[str], prog: str) -> None:
    """A drive path whose file name uses `\\ ` must not be cut at the escaped space (X-QN2 review-c/d)."""
    assert ["java", "-jar", "MSFragger 4.4.jar", "p"] in bpt.candidate_argvs(argv, prog)


def test_launcher_target_with_backslash_offers_windows_basename() -> None:
    """`dotnet 'tools\\CMD.dll'` must be matched on the Windows basename as well (X-QN2 review-d)."""
    assert ["dotnet", "CMD.dll"] in bpt.candidate_argvs(["dotnet", r"tools\CMD.dll"], "dotnet")


@_needs_parser
@pytest.mark.parametrize("cmd", [
    r"java -jar C:/opt/fp/MSFragger\ 4.4.jar params.txt a.mzML",
    r"dotnet 'tools\CMD.dll' -r filelist.txt",
    r"dotnet 'C:\opt\fragpipe-tools\opair\CMD.dll' -r filelist.txt",
])
@pytest.mark.parametrize("mode", ["auto", "demo"])
def test_platform_tool_paths_with_backslashes_are_denied(
    cmd: str, mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, _ = _setup_ws(tmp_path, monkeypatch)
    assert _behavior(cmd, ws, mode) == "deny"


@_needs_parser
@pytest.mark.parametrize("cmd", [
    "awk -W interactive '{print $1}' raw.tsv",
    "awk '$2 > 0 {print $1}' raw.tsv",
    "awk '$3' raw.tsv",
    "sqlite3 -header db.sqlite 'select * from t where a > 5;'",
    "sqlite3 -column db.sqlite 'select 1'",
])
def test_read_only_awk_and_sqlite_forms_are_not_over_blocked(
    cmd: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, _ = _setup_ws(tmp_path, monkeypatch)
    assert _behavior(cmd, ws) == "allow"


@_needs_parser
@pytest.mark.parametrize("cmd", [
    "perl -lpi -e 's/a/b/' raw.tsv",
    "perl -0777pi -e 's/a/b/' raw.tsv",
    "ruby -0pi -e 'x' raw.tsv",
    "ruby -W0pi -e 'x' raw.tsv",
    "gawk -f inplace.awk -e 1 raw.tsv",
    "gawk --file=inplace.awk raw.tsv",
    "env -C ./a -C ./b cp x.txt out.txt",
    "env -C=./sub cp a.txt out.txt",
    "7z a out.7z -i!{a,/etc/passwd}",
    "7z a out.7z -I!link",
])
def test_in_place_and_filter_bypass_forms_never_auto_allow(
    cmd: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, _ = _setup_ws(tmp_path, monkeypatch)
    (ws / "raw.tsv").write_text("col\n1\n", encoding="utf-8")
    assert _behavior(cmd, ws) in {"ask", "deny"}
    assert _behavior(cmd, ws, mode="interactive") in {"ask", "deny"}


@_needs_parser
@pytest.mark.parametrize("cmd", [
    "python3 s.py -clink",
    "python3 s.py -c..",
    "python3 s.py -e..",
    "python3 s.py -Elink",
    "perl s.py -elink",
])
def test_attached_values_after_a_script_are_still_scanned(
    cmd: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The inline-code exemption applies only without a script; `-clink` after a script stays ask."""
    ws, _ = _setup_ws(tmp_path, monkeypatch)
    assert _behavior(cmd.replace(" -c", " -c ").replace(" -e", " -e ").replace(" -E", " -E "), ws) == "ask"
    assert _behavior(cmd, ws) == "ask"
    assert _behavior("python3 -c'print(\"hi\")'", ws) == "allow"



@_needs_parser
@pytest.mark.parametrize("cmd", [
    "python3 -m mod -clink",
    "python3 - -clink",
    "python3 -c'x' -clink",
    "python3 -m mod -c..",
    "python3 -c'x' -c..",
])
def test_only_the_inline_program_token_is_exempt(
    cmd: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the first attached `-c...` token that carries the program is exempt; the rest is scanned."""
    ws, _ = _setup_ws(tmp_path, monkeypatch)
    assert _behavior(cmd, ws) == "ask"
    assert _behavior("python3 -c'print(\"hi\")'", ws) == "allow"
