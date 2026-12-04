"""Fail-closed regression tests for bash guards, interpreter scanning, git allowlist, and Windows normalization."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from topdown_agent.agent import bash_command_guards, bash_rules, bash_targets, permissions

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
        ("existing.txt", "customer-data\n"),
        ("a.txt", "source\n"),
        ("a.tsv", "col1\tcol2\n1\t2\n"),
        ("analyze.py", "print(1)\n"),
        ("run.pl", "print 1;\n"),
        ("run.rb", "puts 1\n"),
        ("run.js", "console.log(1);\n"),
        ("s.sed", "p\n"),
        ("s.awk", "{print}\n"),
    ):
        (ws / name).write_text(body, encoding="utf-8")
    (out / "script.py").write_text("print('outside')\n", encoding="utf-8")
    return ws, out


# ── P0-1: Windows backslash-escaped command names ─────────────────────────────


def test_normalize_program_unescapes_posix_backslashes_and_keeps_windows_paths() -> None:
    for raw, want in (
        (r"r\m", "rm"),
        (r"\rm", "rm"),
        (r"g\it", "git"),
        (r"b\ash", "bash"),
        (r"s\ort", "sort"),
        (r"/usr/bin/r\m", "rm"),
        (r"s\ort.exe", "sort"),
        (r"C:\Git\usr\bin\sort.exe", "sort"),
        (r"'C:\Git\usr\bin\sort.exe'", "sort"),
        (r"C:/Git/usr/bin/sort.exe", "sort"),
        (r"\\server\share\sort.exe", "sort"),
    ):
        assert bash_command_guards.normalize_program(raw, windows=True) == want, raw


@_needs_parser
@pytest.mark.parametrize(("command", "expected"), [
    (r"r\m -rf build", "ask"),
    (r"r\m -rf 'C:\Users\u\outside\victim.txt'", "deny"),
    (r"g\it push", "deny"),
    (r"b\ash -c 'rm -rf build'", "ask"),
    (r"s\ort -o 'C:\Users\u\outside\victim.txt' in.txt", "ask"),
    (r"p\erl.exe -pi -e 's/a/b/' 'C:\Users\u\outside\victim.txt'", "deny"),
    (r"e\nv rm -rf build", "ask"),
])
def test_windows_backslash_escaped_commands_hit_real_rules(
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    expected: str,
) -> None:
    win_ws = _set_windows(monkeypatch)
    dec = permissions.decide("bash", {"commands": command}, _state("auto"), workspace_root=win_ws)
    assert dec.behavior == expected, (command, dec)
    if expected == "ask":
        assert dec.category is None, (command, dec)


# ── P0-2: Fail-closed interpreter inline-code scanning ────────────────────────


@_needs_parser
@pytest.mark.parametrize("command", [
    "python3 --check-hash-based-pycs default -c 'import os'",
    "node --title foo -e 'console.log(1)'",
    "ruby --enable frozen-string-literal -e 'puts 1'",
    "perl -C -e 'print 1'",
    "perl -V -e 'print 1'",
    "ruby -F -e 'puts 1'",
    "julia --project . -e 'println(1)'",
    "julia --project ./env -e 'println(1)'",
    "perl -d -e 'print 1'",
    "ruby -K -e 'puts 1'",
    "julia -O -e 'println(1)'",
])
def test_unsandboxed_interpreter_unknown_long_and_noarg_short_flags_ask_in_auto(
    ws_env: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    command: str,
) -> None:
    ws, _ = ws_env
    _set_profile(monkeypatch, True)
    dec = permissions.decide("bash", {"commands": command}, _state("auto"), workspace_root=str(ws))
    assert dec.behavior == "ask" and dec.category is None, (command, dec)


def test_asks_inline_code_handles_optional_short_flags_without_swallowing_eval() -> None:
    from topdown_agent.agent import bash_wrappers

    for prog, argv in (
        ("perl", ["perl", "-C", "-e", "print 1"]),
        ("perl", ["perl", "-V", "-e", "print 1"]),
        ("perl", ["perl", "-d", "-e", "print 1"]),
        ("ruby", ["ruby", "-F", "-e", "puts 1"]),
        ("ruby", ["ruby", "-K", "-e", "puts 1"]),
        ("ruby", ["ruby", "-x", "-e", "puts 1"]),
        ("julia", ["julia", "-O", "-e", "println(1)"]),
    ):
        assert bash_wrappers.asks_inline_code(
            prog, argv, unsandboxed=True, interpreters=bash_rules._INTERPRETERS,
        ) is True, (prog, argv)


@_needs_parser
@pytest.mark.parametrize("command", [
    "python3 analyze.py -c foo",
    "python3 -I analyze.py -c foo",
    "python3 -m pytest -k x",
    "python3 -m pytest -c pytest.ini",
    "perl run.pl -e foo",
    "ruby run.rb -e foo",
    "node run.js -e foo",
])
def test_unsandboxed_interpreter_scripts_and_modules_with_dash_flags_stay_allowed(
    ws_env: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    command: str,
) -> None:
    ws, _ = ws_env
    _set_profile(monkeypatch, True)
    dec = permissions.decide("bash", {"commands": command}, _state("auto"), workspace_root=str(ws))
    assert dec.behavior == "allow", (command, dec)


# ── P0-3: Fail-closed sed and awk opaque writes ───────────────────────────────


@_needs_parser
@pytest.mark.parametrize("command", [
    "sed ':a; w /outside/v.txt' a.txt",
    "sed ':a; w existing.txt' a.txt",
    "sed 'b x; :x; w /outside/v.txt' a.txt",
    "sed ':x; s/z/z/; t x; w /outside/v.txt' a.txt",
    "sed ':x; s/a/a/; T x; w /outside/v.txt' a.txt",
    "sed -f s.sed a.txt",
    "sed -nf s.sed a.txt",
    "sed --file=s.sed a.txt",
    "sed -e 'p' a.txt -f s.sed",
    "sed -e 'p' a.txt -e 'w /outside/v.txt'",
    "awk -f s.awk a.txt",
    "gawk -l evil '{print}' a.txt",
    "gawk '@include \"evil.awk\"; {print}' a.txt",
    "gawk '@load \"evil\"; {print}' a.txt",
])
def test_unsandboxed_sed_label_branches_and_awk_sed_external_files_ask_in_auto(
    ws_env: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    command: str,
) -> None:
    ws, _ = ws_env
    _set_profile(monkeypatch, True)
    dec = permissions.decide("bash", {"commands": command}, _state("auto"), workspace_root=str(ws), thread_id="t-r3-op")
    assert dec.behavior == "ask" and dec.category is None, (command, dec)


@_needs_parser
@pytest.mark.parametrize("command", [
    "sed 's/a/b/' a.txt",
    "sed ':a; s/a/b/; b a' a.txt",
    "awk '{print $1}' a.tsv",
    "awk -vf=1 '{print f}' a.tsv",
])
def test_unsandboxed_benign_sed_and_awk_stay_allowed_in_auto(
    ws_env: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    command: str,
) -> None:
    ws, _ = ws_env
    _set_profile(monkeypatch, True)
    dec = permissions.decide("bash", {"commands": command}, _state("auto"), workspace_root=str(ws))
    assert dec.behavior == "allow", (command, dec)


# ── P0-4: Fail-closed git-write and git-network subcommand allowlist ──────────


@_needs_parser
@pytest.mark.parametrize("unsandboxed", [False, True])
def test_git_unlisted_and_exec_path_subcommands_stay_gated_in_auto(
    ws_env: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    unsandboxed: bool,
) -> None:
    ws, out = ws_env
    _set_profile(monkeypatch, unsandboxed)
    monkeypatch.setattr(bash_rules, "network_profile", lambda: "proxied")

    for cmd in (
        f"git worktree add --orphan {out}/wt",
        f"git worktree remove -f {out}/wt",
    ):
        dec = permissions.decide("bash", {"commands": cmd}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == ("ask" if unsandboxed else "deny"), (unsandboxed, cmd, dec)

    for cmd in (
        f"git --exec-path={out} status",
        "git config --global alias.pwn '!rm -rf /'",
        f"git bundle create {out}/a.bundle HEAD",
        f"git format-patch -o {out} HEAD~1",
        "git rebase -x 'rm -rf /' HEAD~1",
        "git worktree add wt_local",
        "git submodule status",
        "git remote add origin https://example.com/repo.git",
        "git init local_repo",
        "git -c user.name=x commit -m x",
        "git --config-env=GIT_AUTHOR_NAME=X commit -m x",
        "git custom-alias",
    ):
        dec = permissions.decide("bash", {"commands": cmd}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "ask", (unsandboxed, cmd, dec)


@_needs_parser
@pytest.mark.parametrize("unsandboxed", [False, True])
def test_git_safe_allowlisted_subcommands_and_guard_helper(
    ws_env: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    unsandboxed: bool,
) -> None:
    ws, out = ws_env
    _set_profile(monkeypatch, unsandboxed)
    monkeypatch.setattr(bash_rules, "network_profile", lambda: "proxied")

    for cmd in (
        "git add a.txt",
        "git commit -m x",
        "git switch main",
        "git checkout -- a.txt",
        "git branch topic",
        "git tag v1",
        "git stash",
        "git merge topic",
        "git cherry-pick HEAD",
        "git revert HEAD",
        "git restore a.txt",
        "git fetch origin",
        "git pull origin main",
        "git clone https://example.com/repo.git",
    ):
        dec = permissions.decide("bash", {"commands": cmd}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "allow", (unsandboxed, cmd, dec)

    assert bash_command_guards.git_allows_auto_relax(["git", "commit", "-m", "x"], str(ws)) is True
    assert bash_command_guards.git_allows_auto_relax(["git", "--exec-path=/outside", "status"], str(ws)) is False
    assert bash_command_guards.git_allows_auto_relax(["git", "config", "user.name", "x"], str(ws)) is False
    assert bash_command_guards.git_allows_auto_relax(["git", "-C", str(out), "commit", "-m", "x"], str(ws)) is False
    assert bash_command_guards.git_allows_auto_relax(
        ["git", "-C", "sub", "-C", "../..", "commit", "-m", "x"], str(ws),
    ) is False


# ── P1-5: xxd stdin '-' placeholder extraction ────────────────────────────────


@_needs_parser
@pytest.mark.parametrize("unsandboxed", [False, True])
def test_xxd_stdin_dash_extracts_outside_and_overwrite_targets(
    ws_env: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    unsandboxed: bool,
) -> None:
    ws, out = ws_env
    _set_profile(monkeypatch, unsandboxed)

    ext_dec = permissions.decide(
        "bash", {"commands": f"echo 41 | xxd -r - {out}/v.txt"}, _state("auto"), workspace_root=str(ws),
    )
    assert ext_dec.behavior == ("ask" if unsandboxed else "deny"), (unsandboxed, ext_dec)

    ow_dec = permissions.decide(
        "bash", {"commands": "echo 41 | xxd -r - existing.txt"},
        _state("auto"), workspace_root=str(ws), thread_id="t-xxd",
    )
    assert ow_dec.behavior == "ask" and ow_dec.code == "bash_overwrite", (unsandboxed, ow_dec)


# ── P1-6: translated_string ($"...") redirects and bash -c argv ───────────────


@_needs_parser
@pytest.mark.parametrize("unsandboxed", [False, True])
def test_translated_string_redirects_and_inline_shell_fail_closed(
    ws_env: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    unsandboxed: bool,
) -> None:
    ws, _ = ws_env
    _set_profile(monkeypatch, unsandboxed)

    for redir_cmd in ('echo x > $"existing.txt"', 'echo x > $"/etc/passwd"'):
        parsed = bash_rules.parse_write_targets(redir_cmd)
        assert parsed is not None and len(parsed.redirects) == 1
        assert parsed.redirect_meta[0][0] is True
        dec = permissions.decide("bash", {"commands": redir_cmd}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "deny", (unsandboxed, redir_cmd, dec)

    sh_dec = permissions.decide(
        "bash", {"commands": 'bash -c $"echo ok"'}, _state("auto"), workspace_root=str(ws),
    )
    assert sh_dec.behavior == "ask" and sh_dec.category is None, (unsandboxed, sh_dec)


# ── P1-7: Windows env.exe semantic env prefix detection ───────────────────────


@_needs_parser
@pytest.mark.parametrize("command", [
    "env.exe BASH_ENV=./evil bash -c 'echo ok'",
    "env.exe PATH=.:$PATH ls",
])
def test_windows_env_exe_semantic_prefixes_ask_without_grant(
    monkeypatch: pytest.MonkeyPatch,
    command: str,
) -> None:
    win_ws = _set_windows(monkeypatch)
    dec = permissions.decide("bash", {"commands": command}, _state("auto"), workspace_root=win_ws)
    assert dec.behavior == "ask" and dec.category is None, (command, dec)


# ── P1-8: xargs find argument injection guard ─────────────────────────────────


@_needs_parser
@pytest.mark.parametrize("unsandboxed", [False, True])
def test_xargs_find_stays_ask_and_uncertain_in_auto(
    ws_env: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    unsandboxed: bool,
) -> None:
    ws, _ = ws_env
    _set_profile(monkeypatch, unsandboxed)
    cmd = "echo -delete | xargs find ."
    dec = permissions.decide("bash", {"commands": cmd}, _state("auto"), workspace_root=str(ws))
    assert dec.behavior == "ask" and dec.category is None, (unsandboxed, dec)
    assert bash_targets.analyze_write_targets(cmd, ws).uncertain is True
    assert permissions.is_read_only("bash", {"commands": cmd}) is False
