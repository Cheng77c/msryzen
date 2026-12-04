"""Fail-closed regression tests for R7 Windows AST argv0, interpreter interactive flags, and cp --rec/--ar."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from topdown_agent.agent import bash_command_guards, bash_rules, permissions

_needs_parser = pytest.mark.skipif(
    not bash_rules._parser_available(),
    reason="requires tree_sitter and tree_sitter_bash",
)


def _state(mode: str = "auto", **extra: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "approval_mode": mode,
        "approved_categories": [],
        "elevated_paths": [],
    }
    base.update(extra)
    return base


def _set_profile(monkeypatch: pytest.MonkeyPatch, unsandboxed: bool) -> None:
    if unsandboxed:
        monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    else:
        monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
    monkeypatch.setattr(bash_rules, "_windows", lambda: False)


def _set_windows(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setattr(bash_rules, "_windows", lambda: True)
    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
    monkeypatch.setenv("STUDIO_GIT_ROOT", r"C:\Users\u\PortableGit")
    monkeypatch.setenv("TEMP", r"C:\Users\u\AppData\Local\Temp")
    return r"C:\Users\u\ws"


@pytest.fixture
def ws_env(tmp_path: Path) -> tuple[Path, Path]:
    ws = tmp_path / "ws"
    out = tmp_path / "outside"
    ws.mkdir()
    out.mkdir()
    for name, body in (
        ("a.txt", "source\n"),
        ("analyze.py", "print(1)\n"),
        ("analyze.jl", "println(1)\n"),
        ("app.js", "console.log(1)\n"),
        ("run.pl", "print 1;\n"),
        ("analyze.R", "cat(1)\n"),
    ):
        (ws / name).write_text(body, encoding="utf-8")
    return ws, out


# ── Item 1: Windows AST argv[0] concat, 1-char parent dir, and non-mutation ────


def test_normalize_program_preserves_single_char_windows_parent_dirs() -> None:
    for raw, want in (
        (r"C:\t\rm.exe", "rm"),
        (r"'C:\t\rm.exe'", "rm"),
        (r'"C:\t\rm.exe"', "rm"),
        (r"C:\\t\\rm.exe", "rm"),
        (r"C:\\t\\rm", "rm"),
        (r"'C:\a\git.exe'", "git"),
        (r"C:\a\git.exe", "git"),
    ):
        assert bash_command_guards.normalize_program(raw, windows=True) == want, raw


@_needs_parser
@pytest.mark.parametrize(("command", "expected"), [
    (r"'C:/Git/usr/bin\rm'.exe -rf build", "ask"),
    ('""\'C:/Git/usr/bin\\rm.exe\' -rf build', "ask"),
    (r"'C:/Git/usr/bin\git'.exe push", "deny"),
    (r"env 'C:/Git/usr/bin\rm'.exe -rf build", "ask"),
    (r"'C:\t\rm.exe' -rf build", "ask"),
    (r'"C:\t\rm.exe" -rf build', "ask"),
    (r"C:\\t\\rm.exe -rf build", "ask"),
    (r"C:\\t\\rm -rf build", "ask"),
    (r"'C:\a\git.exe' push", "deny"),
])
def test_windows_ast_concat_and_single_char_dir_programs_hit_real_rules(
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    expected: str,
) -> None:
    win_ws = _set_windows(monkeypatch)
    dec = permissions.decide("bash", {"commands": command}, _state("auto"), workspace_root=win_ws)
    assert dec.behavior == expected, (command, dec)
    if expected == "ask":
        assert dec.category is None, (command, dec)


@_needs_parser
def test_windows_data_operands_are_not_mutated_by_program_normalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    win_ws = _set_windows(monkeypatch)
    verdict = bash_rules.evaluate(r"grep 'C:/a\b' file.txt", workspace_root=win_ws, mode="auto")
    assert [c.argv for c in verdict.commands] == [("grep", r"C:/a\b", "file.txt")]


# ── Item 2: Unsandboxed non-shell interactive -i / --interactive / -d guards ───


@_needs_parser
def test_unsandboxed_non_shell_interactive_flags_ask_in_auto(
    ws_env: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, _ = ws_env
    _set_profile(monkeypatch, True)

    for cmd in (
        'python3 -i analyze.py <<< "import os; os.system(\'id\')"',
        "python3 -i analyze.py",
        'julia -i analyze.jl <<< "run(`id`)"',
        "julia --interactive analyze.jl",
        'node -i app.js <<< "console.log(1)"',
        "node --interactive app.js",
        'perl -d run.pl <<< "system(\'id\')"',
        'Rscript --interactive analyze.R <<< "system(\'id\')"',
    ):
        dec = permissions.decide("bash", {"commands": cmd}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "ask" and dec.category is None, (cmd, dec)

    for safe_cmd in (
        "python3 analyze.py",
        "python3 -m pytest -k x",
        "julia analyze.jl",
        "node app.js",
        "perl run.pl",
        "Rscript analyze.R",
    ):
        dec = permissions.decide("bash", {"commands": safe_cmd}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "allow", (safe_cmd, dec)


# ── Item 3: Unsandboxed cp GNU abbreviated --rec / --ar options ────────────────


@_needs_parser
def test_unsandboxed_cp_abbreviated_recursive_long_options_guard_symlinks(
    ws_env: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, out = ws_env
    _set_profile(monkeypatch, True)

    src_tree = ws / "src"
    src_tree.mkdir()
    (src_tree / "esc").symlink_to(out)

    clean_src = ws / "clean_src"
    clean_src.mkdir()
    (clean_src / "ok.txt").write_text("ok\n", encoding="utf-8")

    dst = ws / "dst"
    dst.mkdir()

    for risky_cmd in (
        "cp --rec -L src dst",
        "cp --rec src dst",
        "cp --ar src dst",
        "cp --re src dst",
        "cp --arch src dst",
    ):
        dec = permissions.decide("bash", {"commands": risky_cmd}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "ask" and dec.category is None, (risky_cmd, dec)

    clean_dec = permissions.decide(
        "bash", {"commands": "cp --rec clean_src dst"}, _state("auto"), workspace_root=str(ws),
    )
    assert clean_dec.behavior == "allow", clean_dec


# ── R8 regressions: env -S suffix bounds & C:\\t\\R single-char program ───────


@_needs_parser
def test_windows_env_split_string_does_not_crash_or_mutate_trailing_operand(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    win_ws = _set_windows(monkeypatch)

    dec_expand = permissions.decide(
        "bash", {"commands": 'env -S "a b c d e f g"'}, _state("auto"), workspace_root=win_ws,
    )
    assert dec_expand.behavior == "ask", dec_expand

    verdict = bash_rules.evaluate("env -S \"a b c d\" 'C:/a\\b'", workspace_root=win_ws, mode="auto")
    assert verdict.commands[0].argv == ("env", "-S", "a b c d", r"C:/a\b")

    rm_dec = permissions.decide(
        "bash", {"commands": r"env 'C:/Git/usr/bin\rm'.exe -rf build"}, _state("auto"), workspace_root=win_ws,
    )
    assert rm_dec.behavior == "ask" and rm_dec.category is None, rm_dec


@_needs_parser
def test_windows_double_backslash_single_char_R_interpreter_asks_in_auto(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    win_ws = _set_windows(monkeypatch)
    assert bash_command_guards.normalize_program(r"C:\\t\\R", windows=True) == "r"
    dec = permissions.decide(
        "bash", {"commands": 'C:\\\\t\\\\R -e "system(\'id\')"'}, _state("auto"), workspace_root=win_ws,
    )
    assert dec.behavior == "ask" and dec.category is None, dec
