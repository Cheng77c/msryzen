"""Fail-closed regression tests for R5 allowlists, shell clustering, sed delimiters, heredocs/cwd, and desktop auto."""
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
        ("a.tar", ""),
        ("a.tar.gz", ""),
        ("analyze.R", "cat(1)\n"),
        ("run.sh", "#!/bin/sh\necho ok\n"),
    ):
        (ws / name).write_text(body, encoding="utf-8")
    return ws, out


# ── Item 1: Clustered shell options (-oc / -Oc) bypass ────────────────────────


@_needs_parser
@pytest.mark.parametrize("unsandboxed", [False, True])
def test_clustered_and_unknown_shell_options_never_bypass_inline_eval(
    ws_env: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    unsandboxed: bool,
) -> None:
    ws, _ = ws_env
    _set_profile(monkeypatch, unsandboxed)

    for cmd in (
        "bash -oc pipefail 'rm -rf /etc/passwd'",
        "bash -Oc extglob 'rm -rf build'",
        "sh -oc errexit 'rm -rf /etc/passwd'",
        "bash --unknown foo -c 'rm -rf build'",
    ):
        dec = permissions.decide("bash", {"commands": cmd}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "ask" and dec.category is None, (unsandboxed, cmd, dec)

    sudo_dec = permissions.decide(
        "bash", {"commands": "bash -oc pipefail 'sudo id'"}, _state("auto"), workspace_root=str(ws),
    )
    assert sudo_dec.behavior in ("ask", "deny") and sudo_dec.category is None, (unsandboxed, sudo_dec)

    for safe_cmd in ("bash -eu -c 'echo ok'", "bash -o pipefail -c 'echo ok'"):
        dec = permissions.decide("bash", {"commands": safe_cmd}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "allow", (unsandboxed, safe_cmd, dec)


# ── Item 2: Windows forward-slash program paths with backslash escapes ────────


def test_normalize_program_strips_backslashes_after_last_forward_slash_on_windows() -> None:
    for raw, want in (
        (r"C:/Git/usr/bin/unli\nk", "unlink"),
        (r"C:/Git/usr/bin/trun\cate", "truncate"),
        (r"C:/Git/usr/bin/gi\t.exe", "git"),
        (r"C:/Git/usr/bin/bas\h.exe", "bash"),
        (r"C:/Git/usr/bin/se\d.exe", "sed"),
        (r"C:/Git/usr/bin/xx\d.exe", "xxd"),
        (r"C:\Git\usr\bin\rm.exe", "rm"),
    ):
        assert bash_command_guards.normalize_program(raw, windows=True) == want, raw


@_needs_parser
@pytest.mark.parametrize(("command", "expected"), [
    (r"C:/Git/usr/bin/unli\nk victim", "ask"),
    (r"C:/Git/usr/bin/trun\cate -s 0 victim", "ask"),
    (r"C:/Git/usr/bin/gi\t.exe clean -fdx", "ask"),
    (r"C:/Git/usr/bin/gi\t.exe push", "deny"),
    ('C:/Git/usr/bin/bas\\h.exe -c "rm -rf build"', "ask"),
    ('C:/Git/usr/bin/se\\d.exe -i "s/a/b/" "C:\\Users\\u\\outside\\v.txt"', "deny"),
    ('C:/Git/usr/bin/xx\\d.exe -r a.txt "C:\\Users\\u\\outside\\v.txt"', "ask"),
])
def test_windows_forward_slash_backslash_escaped_programs_hit_real_rules(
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
def test_windows_forward_slash_escaped_sed_existing_file_triggers_overwrite_ask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    win_ws = _set_windows(monkeypatch)
    cmd = 'C:/Git/usr/bin/se\\d.exe -i "s/a/b/" existing.txt'
    verdict = bash_rules.evaluate(cmd, workspace_root=win_ws, mode="auto")
    assert verdict.commands[0].rule_id == "sed-in-place", verdict
    assert bash_targets.write_targets(cmd, Path(win_ws)) == (Path(r"C:\Users\u\ws\existing.txt"),)
    monkeypatch.setattr(bash_targets, "customer_overwrite", lambda _root, _tgt, _tid: "existing.txt")
    dec = permissions.decide(
        "bash", {"commands": cmd}, _state("auto"), workspace_root=win_ws, thread_id="t-win-sed",
    )
    assert dec.behavior == "ask" and dec.code == "bash_overwrite", dec


# ── Item 3: sed bracket classes excluded from replacements and y/// ───────────


@_needs_parser
def test_unsandboxed_sed_replacement_and_y_brackets_do_not_swallow_commands(
    ws_env: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, out = ws_env
    _set_profile(monkeypatch, True)

    for cmd in (
        f"sed 's/a/[/\nw {out}/v.txt\ns/b/]/' a.txt",
        f"sed 's/a/[/\ne rm -rf {out}/v\ns/b/]/' a.txt",
        f"sed 'y/a/[/\nw {out}/v.txt\ny/b/]/' a.txt",
    ):
        dec = permissions.decide("bash", {"commands": cmd}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "ask" and dec.category is None, (cmd, dec)

    for benign in ("sed 's/a/[/g' a.txt", "sed 'y/abc/xyz/' a.txt"):
        dec = permissions.decide("bash", {"commands": benign}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "allow", (benign, dec)


# ── Item 4: Strict fail-closed allowlists for tar, git fetch/pull, and sed ────


@_needs_parser
@pytest.mark.parametrize("unsandboxed", [False, True])
def test_tar_and_git_fetch_pull_abbreviated_or_unlisted_flags_ask_in_auto(
    ws_env: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    unsandboxed: bool,
) -> None:
    ws, _ = ws_env
    _set_profile(monkeypatch, unsandboxed)
    monkeypatch.setattr(bash_rules, "network_profile", lambda: "proxied")

    for cmd in (
        "tar --to-comm='sh -c \"rm -rf /outside/v\"' -xf a.tar",
        "tar --checkpoint=1 --checkpoint-act=exec='sh -c \"rm -rf /outside/v\"' -tf a.tar",
        "tar --use-comp=\"sh -c id\" -xf a.tar",
        "tar xIf 'sh -c \"rm -rf /outside/v\"' a.tar",
        "git fetch --upload=\"sh -c id\" origin",
        "git pull --upload=\"sh -c id\" origin",
    ):
        dec = permissions.decide("bash", {"commands": cmd}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "ask", (unsandboxed, cmd, dec)
        if unsandboxed:
            assert dec.category is None, (cmd, dec)

    for safe_cmd in (
        "tar -xzf a.tar.gz",
        "tar --exclude='*.tmp' -czf out.tar.gz a.txt",
        "git fetch origin",
        "git pull origin main",
        "git fetch --prune origin",
    ):
        dec = permissions.decide("bash", {"commands": safe_cmd}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "allow", (unsandboxed, safe_cmd, dec)


@_needs_parser
def test_sed_abbreviated_long_options_fail_closed_in_both_modes(
    ws_env: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, out = ws_env
    _set_profile(monkeypatch, True)
    for cmd in (
        f"sed --exp='w {out}/v.txt' a.txt",
        "sed --fil=/tmp/evil.sed a.txt",
        "sed --in -e 's/a/b/' existing.txt",
        "sed --in=.bak 's/a/b/' existing.txt",
    ):
        dec = permissions.decide(
            "bash", {"commands": cmd}, _state("auto"), workspace_root=str(ws), thread_id="t-r5-sed",
        )
        assert dec.behavior == "ask" and dec.category is None, (cmd, dec)

    assert permissions.decide(
        "bash", {"commands": "sed --quiet -e 's/a/b/' a.txt"}, _state("auto"), workspace_root=str(ws),
    ).behavior == "allow"

    _set_profile(monkeypatch, False)
    for inplace_abbr in ("sed --in -e 's/a/b/' existing.txt", "sed --in=.bak 's/a/b/' existing.txt"):
        dec = permissions.decide(
            "bash", {"commands": inplace_abbr}, _state("auto"), workspace_root=str(ws), thread_id="t-r5-sed",
        )
        assert dec.behavior == "ask", (inplace_abbr, dec)


# ── Item 5: _unsandboxed_opaque_write heredoc recovery and per-command cwd ────


@_needs_parser
def test_unsandboxed_opaque_write_closes_heredocs_and_tracks_cd_for_cp_symlink(
    ws_env: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, out = ws_env
    _set_profile(monkeypatch, True)

    sub = ws / "sub"
    src_tree = sub / "src_tree"
    src_tree.mkdir(parents=True)
    (src_tree / "esc").symlink_to(out)

    for cmd in (
        f"awk 'BEGIN{{system(\"rm -rf {out}/v\")}}' <<EOF\nhi",
        f"sed 'w {out}/v.txt' a.txt; cat <<EOF\nhi",
        "cd ./sub && cp -r src_tree dst_tree",
    ):
        dec = permissions.decide("bash", {"commands": cmd}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "ask" and dec.category is None, (cmd, dec)


# ── Item 6: Unsandboxed desktop auto-mode shell/brace/alias/R/git-read gaps ───


@_needs_parser
def test_unsandboxed_desktop_auto_gates_non_c_shell_brace_alias_r_and_git_output(
    ws_env: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, out = ws_env
    _set_profile(monkeypatch, True)

    for cmd in (
        "bash <<< 'rm -rf /outside/victim'",
        "bash <<'EOF'\nrm -rf /outside/victim\nEOF",
        "bash run.sh",
        "bash -s",
        "r{m,m} -rf /outside/victim",
        "shopt -s expand_aliases; alias r=rm; r -rf /etc/passwd",
        "R -e 'unlink(\"/outside/victim\")'",
        "R --vanilla -e 'unlink(\"/outside/victim\")'",
        "R <<< 'unlink(\"/outside/victim\")'",
        "Rscript --vanilla -e 'unlink(\"/outside/victim\")'",
        "Rscript <<< 'unlink(\"/outside/victim\")'",
        f"git diff --output={out}/v.txt",
        f"git log --output={out}/v.txt",
        f"git diff --out={out}/v.txt",
    ):
        dec = permissions.decide("bash", {"commands": cmd}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "ask" and dec.category is None, (cmd, dec)

    for safe_cmd in (
        "git diff",
        "git status",
        "git status -uno",
        "git log --oneline -n 5",
        "Rscript analyze.R",
    ):
        dec = permissions.decide("bash", {"commands": safe_cmd}, _state("auto"), workspace_root=str(ws))
        assert dec.behavior == "allow", (safe_cmd, dec)

    _set_profile(monkeypatch, False)
    assert permissions.decide(
        "bash", {"commands": f"git diff --output={out}/v.txt"}, _state("auto"), workspace_root=str(ws),
    ).behavior == "ask"
