"""Fail-closed regression tests for R6 tar old-style flags, Windows tails, non-shell stdin, and cp -r targets."""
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
    (ws / "sub").mkdir()
    for name, body in (
        ("existing.txt", "customer-data\n"),
        ("a.txt", "source\n"),
        ("a.tar", ""),
        ("a.tar.gz", ""),
        ("analyze.py", "print(1)\n"),
        ("run.pl", "print 1;\n"),
        ("run.rb", "puts 1\n"),
        ("run.js", "console.log(1)\n"),
        ("analyze.R", "cat(1)\n"),
    ):
        (ws / name).write_text(body, encoding="utf-8")
    return ws, out


# ── P0-1: Old-style tar clusters (xfI, xfF, xCI, tfI, cfI) ───────────────────


@_needs_parser
@pytest.mark.parametrize("unsandboxed", [False, True])
def test_tar_old_style_clusters_with_unlisted_flags_fail_closed(
    ws_env: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    unsandboxed: bool,
) -> None:
    ws, _ = ws_env
    _set_profile(monkeypatch, unsandboxed)

    for cmd in (
        'tar xfI a.tar "sh -c id"',
        "tar xfF a.tar script",
        "tar xCI sub a.tar",
        "tar tfI a.tar",
        "tar cfI a.tar .",
    ):
        dec = permissions.decide("bash", {"commands": cmd}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "ask", (unsandboxed, cmd, dec)
        if unsandboxed:
            assert dec.category is None, (cmd, dec)

    for argv in (
        ["tar", "xfI", "a.tar", "sh -c id"],
        ["tar", "xfF", "a.tar", "script"],
        ["tar", "xCI", "sub", "a.tar"],
        ["tar", "tfI", "a.tar"],
        ["tar", "cfI", "a.tar", "."],
    ):
        assert bash_command_guards.archive_has_dangerous_flags(argv) is True, argv

    for safe_cmd in ("tar xzf a.tar.gz", "tar -xzf a.tar.gz", "tar xf a.tar", "tar tzf a.tar.gz"):
        dec = permissions.decide("bash", {"commands": safe_cmd}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "allow", (unsandboxed, safe_cmd, dec)


# ── P0-2: Windows _win_program_tail (C:\\...\\unli\nk and quoted mixed paths) ─


def test_normalize_program_handles_double_backslash_escapes_and_quoted_mixed_seps() -> None:
    for raw, want in (
        (r"C:\\Git\\usr\\bin\\unli\nk", "unlink"),
        ("C:\\\\Git\\\\usr\\\\bin\\\\unli\\nk", "unlink"),
        (r"C:\\Git\\usr\\bin\\trun\cate", "truncate"),
        (r"C:\\Git\\usr\\bin\\gi\t.exe", "git"),
        (r"C:\\Git\\usr\\bin\\bas\h.exe", "bash"),
        (r"C:\\Git\\usr\\bin\\se\d.exe", "sed"),
        (r"C:\\Git\\usr\\bin\\xx\d.exe", "xxd"),
        (r"C:\\Git\\usr\\bin\\r\\m", "rm"),
        (r"\\server\\share\\unli\nk", "unlink"),
        (r"'C:/Git/usr/bin\rm.exe'", "rm"),
        (r'"C:/Git/usr/bin\rm.exe"', "rm"),
        (r"'C:\Git\usr\bin\sort.exe'", "sort"),
        (r"\\server\share\sort.exe", "sort"),
        (r"C:/Git/usr/bin/gi\t.exe", "git"),
        (r"C:\Users\u\ws\script.py", "script.py"),
    ):
        assert bash_command_guards.normalize_program(raw, windows=True) == want, raw


@_needs_parser
@pytest.mark.parametrize(("command", "expected"), [
    (r"C:\\Git\\usr\\bin\\unli\nk victim", "ask"),
    (r"C:\\Git\\usr\\bin\\trun\cate -s 0 victim", "ask"),
    (r"C:\\Git\\usr\\bin\\gi\t.exe push", "deny"),
    ('C:\\\\Git\\\\usr\\\\bin\\\\bas\\h.exe -c "rm -rf build"', "ask"),
    ('C:\\\\Git\\\\usr\\\\bin\\\\se\\d.exe -i "s/a/b/" "C:\\Users\\u\\outside\\v.txt"', "deny"),
    ('C:\\\\Git\\\\usr\\\\bin\\\\xx\\d.exe -r a.txt "C:\\Users\\u\\outside\\v.txt"', "ask"),
    (r"'C:/Git/usr/bin\rm.exe' -rf build", "ask"),
    (r'"C:/Git/usr/bin\rm.exe" -rf build', "ask"),
])
def test_windows_double_backslash_and_quoted_mixed_paths_hit_real_rules(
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
def test_windows_double_backslash_sed_existing_file_triggers_overwrite_ask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    win_ws = _set_windows(monkeypatch)
    cmd = r'C:\\Git\\usr\\bin\\se\d.exe -i "s/a/b/" existing.txt'
    verdict = bash_rules.evaluate(cmd, workspace_root=win_ws, mode="auto")
    assert verdict.commands[0].rule_id == "sed-in-place", verdict
    assert bash_targets.write_targets(cmd, Path(win_ws)) == (Path(r"C:\Users\u\ws\existing.txt"),)
    monkeypatch.setattr(bash_targets, "customer_overwrite", lambda _root, _tgt, _tid: "existing.txt")
    dec = permissions.decide(
        "bash", {"commands": cmd}, _state("auto"), workspace_root=win_ws, thread_id="t-r6-sed",
    )
    assert dec.behavior == "ask" and dec.code == "bash_overwrite", dec


# ── P0-3: Unsandboxed non-shell interpreters with <<< / <<EOF / < / - ──────────


@_needs_parser
def test_unsandboxed_non_shell_interpreters_require_script_against_stdin_streams(
    ws_env: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, out = ws_env
    _set_profile(monkeypatch, True)

    for cmd in (
        'python3 <<< "import os; os.system(\'id\')"',
        "python3 <<'EOF'\nimport os\nEOF",
        f"python3 < {out}/evil.py",
        "python3 -",
        'python3 - <<< "print(1)"',
        "python3 - analyze.py",
        "python3 -- -",
        'perl <<< "print 1"',
        "perl -",
        'node <<< "console.log(1)"',
        "node -",
        'ruby <<< "puts 1"',
        "ruby -",
        'julia <<< "println(1)"',
        "julia -",
        'Rscript <<< "cat(1)"',
    ):
        dec = permissions.decide("bash", {"commands": cmd}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "ask" and dec.category is None, (cmd, dec)

    for safe_cmd in (
        "python3 analyze.py",
        "python3 analyze.py -c foo",
        "python3 -I analyze.py -c foo",
        "python3 -m pytest -k x",
        "perl run.pl -e foo",
        "ruby run.rb -e foo",
        "node run.js -e foo",
        "Rscript analyze.R",
    ):
        dec = permissions.decide("bash", {"commands": safe_cmd}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "allow", (safe_cmd, dec)


# ── P0-4: Unsandboxed cp -r glob/brace and --target-directory / -t checks ─────


@_needs_parser
def test_unsandboxed_cp_recursive_guards_globs_braces_and_target_directory_options(
    ws_env: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, out = ws_env
    _set_profile(monkeypatch, True)

    src_tree = ws / "src_tree"
    src_tree.mkdir()
    (src_tree / "esc").symlink_to(out)

    clean_dir = ws / "clean_dir"
    clean_dir.mkdir()
    (clean_dir / "ok.txt").write_text("ok\n", encoding="utf-8")

    dst_tree = ws / "dst_tree"
    dst_tree.mkdir()

    sym_dst = ws / "sym_dst"
    sym_dst.mkdir()
    (sym_dst / "esc").symlink_to(out)

    dst_link = ws / "dst_link"
    dst_link.symlink_to(out)

    for risky_cmd in (
        "cp -r src* dst_tree",
        "cp -r -L src* dst_tree",
        "cp -r {src_tree,a} dst_tree",
        "cp -r --target-directory=dst_tree src_tree",
        "cp -r -tdst_tree src_tree",
        "cp -r --target-directory=sym_dst clean_dir",
        "cp -r --target-directory sym_dst clean_dir",
        "cp -r -tsym_dst clean_dir",
        "cp -r -t sym_dst clean_dir",
        "cp -r --target-directory=dst_link clean_dir",
        "cp -r -tdst_link clean_dir",
        "cp -r --target=dst_tree clean_dir",
    ):
        dec = permissions.decide("bash", {"commands": risky_cmd}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "ask" and dec.category is None, (risky_cmd, dec)

    for safe_cmd in (
        "cp -r clean_dir dst_tree",
        "cp -r --target-directory=dst_tree clean_dir",
        "cp -r -tdst_tree clean_dir",
    ):
        dec = permissions.decide("bash", {"commands": safe_cmd}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "allow", (safe_cmd, dec)
