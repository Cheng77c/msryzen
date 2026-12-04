"""Fail-closed regression tests for R4 bash normalization, interpreter flags, sed/awk, git clone, env, and xargs."""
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
        ("run.pl", "print 1;\n"),
    ):
        (ws / name).write_text(body, encoding="utf-8")
    return ws, out


# ── P0-1 + P0-7: Unified POSIX/Windows backslash program normalization ─────────


def test_normalize_program_unifies_linux_and_windows_backslash_paths() -> None:
    for raw, want in (
        (r"e\nv", "env"),
        (r"/usr/bin/e\nv", "env"),
        (r"s\ed", "sed"),
        (r"/usr/bin/r\m", "rm"),
    ):
        assert bash_command_guards.normalize_program(raw, windows=False) == want, raw

    for raw, want in (
        (r"C:/Git/usr/bin/r\m", "rm"),
        (r"C:/Git/usr/bin/g\it", "git"),
        (r"C:/Git/usr/bin/b\ash", "bash"),
        (r"C:/Git/usr/bin/e\nv", "env"),
        (r"C:/Git/usr/bin/s\ort", "sort"),
        (r"C:/Git/usr/bin/b\a\sh", "bash"),
        (r"C:/Git/usr/bin/ba\sh", "bash"),
        (r"C:\Git\usr\bin\r\m", "rm"),
        (r"C:\\Git\\usr\\bin\\r\\m", "rm"),
        (r"C:\Git\usr\bin\g\it", "git"),
        (r"C:\Git\usr\bin\b\ash", "bash"),
        (r"C:\Git\usr\bin\e\nv", "env"),
        (r"C:\Git\usr\bin\sort.exe", "sort"),
        (r"'C:\Git\usr\bin\sort.exe'", "sort"),
        (r"C:/Git/usr/bin/sort.exe", "sort"),
        (r"\\server\share\sort.exe", "sort"),
        (r"C:\Users\u\ws\script.py", "script.py"),
    ):
        assert bash_command_guards.normalize_program(raw, windows=True) == want, raw


@_needs_parser
@pytest.mark.parametrize("unsandboxed", [False, True])
def test_linux_backslash_env_wrapper_hits_overwrite_and_outside_targets(
    ws_env: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    unsandboxed: bool,
) -> None:
    ws, out = ws_env
    _set_profile(monkeypatch, unsandboxed)

    ow_cmd = r"e\nv sed -i 's/a/b/' existing.txt"
    ow_dec = permissions.decide(
        "bash", {"commands": ow_cmd}, _state("auto"), workspace_root=str(ws), thread_id="t-r4-ow",
    )
    assert ow_dec.behavior == "ask" and ow_dec.code == "bash_overwrite", (unsandboxed, ow_dec)
    assert bash_targets.analyze_write_targets(ow_cmd, ws).targets == (ws / "existing.txt",)

    for tpl in (
        f"e\\nv sort -o {out}/v.txt a.txt",
        f"e\\nv xxd -r a.txt {out}/v.txt",
        f"e\\nv tree -o {out}/v.txt",
    ):
        dec = permissions.decide("bash", {"commands": tpl}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == ("ask" if unsandboxed else "deny"), (unsandboxed, tpl, dec)
        assert bash_targets.analyze_write_targets(tpl, ws).targets == (out / "v.txt",)


@_needs_parser
@pytest.mark.parametrize(("command", "expected"), [
    (r"C:/Git/usr/bin/r\m -rf build", "ask"),
    (r"C:/Git/usr/bin/r\m -rf 'C:\Users\u\outside\victim.txt'", "deny"),
    (r"C:/Git/usr/bin/g\it push", "deny"),
    (r"C:/Git/usr/bin/b\ash -c 'rm -rf build'", "ask"),
    (r"C:/Git/usr/bin/e\nv rm -rf build", "ask"),
    (r"C:\Git\usr\bin\r\m -rf build", "ask"),
    (r"C:\\Git\\usr\\bin\\r\\m -rf build", "ask"),
    (r"C:/Git/usr/bin/s\ort -o 'C:\Users\u\outside\victim.txt' in.txt", "ask"),
    (r"C:\Git\usr\bin\sort.exe -o 'C:\Users\u\outside\b.txt' in.txt", "ask"),
])
def test_windows_drive_backslash_escaped_programs_hit_real_rules(
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    expected: str,
) -> None:
    win_ws = _set_windows(monkeypatch)
    dec = permissions.decide("bash", {"commands": command}, _state("auto"), workspace_root=win_ws)
    assert dec.behavior == expected, (command, dec)
    if expected == "ask":
        assert dec.category is None, (command, dec)


# ── P0-2: perl -M / -m inline code guard ──────────────────────────────────────


@_needs_parser
@pytest.mark.parametrize("command", [
    "perl -M'warnings;system+qw(echo PWNED)' run.pl",
    "perl -Mstrict run.pl",
    "perl -Mstrict run.pl -e foo",
    "perl -mstrict run.pl",
    "perl -m'warnings' run.pl",
    "perl -I/tmp/inc -Mstrict -e 'print 1'",
])
def test_unsandboxed_perl_module_flags_ask_in_auto(
    ws_env: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    command: str,
) -> None:
    ws, _ = ws_env
    _set_profile(monkeypatch, True)
    dec = permissions.decide("bash", {"commands": command}, _state("auto"), workspace_root=str(ws))
    assert dec.behavior == "ask" and dec.category is None, (command, dec)


# ── P0-3: sed POSIX [] / [^] character-class handling ─────────────────────────


@_needs_parser
def test_unsandboxed_sed_bracket_first_close_and_negated_writes_ask_in_auto(
    ws_env: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, out = ws_env
    _set_profile(monkeypatch, True)

    for cmd in (
        f"sed 's/[]/]/;/\nw {out}/v.txt\n/a/d' a.txt",
        "sed 's/[]/]/;/\nw existing.txt\n/a/d' a.txt",
        f"sed 's/[^]/]/;/\nw {out}/v.txt\n/a/d' a.txt",
        f"sed 's/[[:alpha:]/]/;/\nw {out}/v.txt\n/a/d' a.txt",
    ):
        dec = permissions.decide("bash", {"commands": cmd}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "ask" and dec.category is None, (cmd, dec)

    for benign in (
        "sed 's/[]]/x/' a.txt",
        "sed 's/[^]]/x/' a.txt",
        "sed 's/[[:alpha:]]/x/' a.txt",
        r"sed 's/[\]/x/' a.txt",
    ):
        dec = permissions.decide("bash", {"commands": benign}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "allow", (benign, dec)


# ── P0-4: gawk file-writing options ───────────────────────────────────────────


@_needs_parser
def test_unsandboxed_gawk_file_output_options_ask_in_auto(
    ws_env: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, out = ws_env
    _set_profile(monkeypatch, True)

    for cmd in (
        f"gawk --pretty-print={out}/v.txt '{{print}}' a.tsv",
        f"gawk --profile={out}/v.txt '{{print}}' a.tsv",
        f"gawk --dump-variables={out}/v.txt '{{print}}' a.tsv",
        f"gawk -W pretty-print={out}/v.txt '{{print}}' a.tsv",
        "gawk -W profile '{print}' a.tsv",
        "gawk -W dump-variables '{print}' a.tsv",
        f"gawk -o{out}/v.txt '{{print}}' a.tsv",
        f"gawk -p{out}/v.txt '{{print}}' a.tsv",
        f"gawk -d{out}/v.txt '{{print}}' a.tsv",
        "gawk --pretty-print '{print}' a.tsv",
    ):
        dec = permissions.decide("bash", {"commands": cmd}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "ask" and dec.category is None, (cmd, dec)

    ok_dec = permissions.decide(
        "bash", {"commands": "gawk -W interactive '{print $1}' a.tsv"}, _state("auto"), workspace_root=str(ws),
    )
    assert ok_dec.behavior == "allow", ok_dec


# ── P0-5 + P0-6: git_allows_auto_relax cwd check & git clone whitelist ────────


@_needs_parser
@pytest.mark.parametrize("unsandboxed", [False, True])
def test_git_outside_cwd_and_clone_unlisted_flags_stay_ask_in_auto(
    ws_env: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    unsandboxed: bool,
) -> None:
    ws, out = ws_env
    _set_profile(monkeypatch, unsandboxed)
    monkeypatch.setattr(bash_rules, "network_profile", lambda: "proxied")

    for cmd in (
        f"cd {out} && git clone https://example.com/repo.git",
        f"cd {out} && git checkout -- victim.txt",
        "git clone -qu evil https://example.com/repo.git",
        "git clone -qc alias.x=y https://example.com/repo.git",
        "git clone -qb main https://example.com/repo.git",
        "git clone --upload-pack=evil https://example.com/repo.git",
        "git clone --config core.fsmonitor=evil https://example.com/repo.git",
        "git clone --template=/tmp/tpl https://example.com/repo.git",
        "git clone --filter=blob:none https://example.com/repo.git",
        "git clone --separate-git-dir=local_gd https://example.com/repo.git",
        "git clone -bmain https://example.com/repo.git",
    ):
        dec = permissions.decide("bash", {"commands": cmd}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "ask", (unsandboxed, cmd, dec)
        if unsandboxed:
            assert dec.category is None, (cmd, dec)

    for safe_cmd in (
        "git clone -q -v --recursive --recurse-submodules --bare --mirror --no-checkout "
        "--single-branch --no-tags --depth 1 --branch main -b dev https://example.com/repo.git",
        "git clone -qv https://example.com/repo.git local_dir",
    ):
        dec = permissions.decide("bash", {"commands": safe_cmd}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "allow", (unsandboxed, safe_cmd, dec)

    assert bash_command_guards.git_allows_auto_relax(
        ["git", "checkout", "--", "victim.txt"], str(ws), cwd=bash_rules._Cwd(frozenset({None}), True),
    ) is False


# ── P1-8: env -S / --split-string and nested env ──────────────────────────────


@_needs_parser
@pytest.mark.parametrize("unsandboxed", [False, True])
def test_env_split_string_and_nested_env_ask_without_grant(
    ws_env: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    unsandboxed: bool,
) -> None:
    ws, _ = ws_env
    _set_profile(monkeypatch, unsandboxed)

    for cmd in (
        "env FOO=1 env BASH_ENV=./evil ls",
        "env FOO=1 timeout 5 env BASH_ENV=./evil ls",
        "env -S 'FOO=1 ls'",
        "env --split-string='FOO=1 ls'",
        "env --split-string 'FOO=1 ls'",
        "env -iS 'FOO=1 ls'",
        "env -S'FOO=1 ls'",
    ):
        dec = permissions.decide("bash", {"commands": cmd}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "ask" and dec.category is None, (unsandboxed, cmd, dec)

    for ok_cmd in ("env -i FOO=bar ls", "env -u BASH_OPTS ls"):
        dec = permissions.decide("bash", {"commands": ok_cmd}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "allow", (unsandboxed, ok_cmd, dec)


@_needs_parser
def test_windows_nested_env_exe_asks_without_grant(monkeypatch: pytest.MonkeyPatch) -> None:
    win_ws = _set_windows(monkeypatch)
    for cmd in (
        "env.exe FOO=1 env.exe BASH_ENV=./evil ls",
        "env.exe -S 'FOO=1 ls'",
    ):
        dec = permissions.decide("bash", {"commands": cmd}, _state("auto"), workspace_root=win_ws)
        assert dec.behavior == "ask" and dec.category is None, (cmd, dec)


# ── P1-9: All unsandboxed xargs commands ask ──────────────────────────────────


@_needs_parser
def test_unsandboxed_all_xargs_commands_ask_while_sandbox_readonly_stays_allowed(
    ws_env: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, out = ws_env
    _set_profile(monkeypatch, True)
    for cmd in (
        f"echo --output={out}/v.txt | xargs git diff",
        "echo foo | xargs ls",
        "echo foo | xargs grep bar",
        "echo foo | env xargs ls",
    ):
        dec = permissions.decide("bash", {"commands": cmd}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "ask" and dec.category is None, (cmd, dec)
        assert permissions.is_read_only("bash", {"commands": cmd}) is False

    _set_profile(monkeypatch, False)
    for sbx_ok in ("echo foo | xargs ls", "echo foo | xargs grep bar"):
        dec = permissions.decide("bash", {"commands": sbx_ok}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "allow", (sbx_ok, dec)
    assert permissions.decide(
        "bash", {"commands": "echo -delete | xargs find ."}, _state("auto"), workspace_root=str(ws),
    ).behavior == "ask"
