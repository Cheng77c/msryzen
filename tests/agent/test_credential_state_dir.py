"""D146 on the desktop profile and Windows: the product's real state directory is a credential location.

The rule list only knew a state directory called ``topdown``. The real one (``STUDIO_STATE_DIR``,
``%LOCALAPPDATA%\\Topdown-<profile>\\state.1``, ``~/.local/share/...``) holds the model keys.

Reading it, or anything in it, is refused however the path is spelled (a ``cd`` in any of its
forms, globs, variables, ``..``). A recursive read of a directory above it that reads file
contents (``grep -r``, ``tar``, ``cp -r``, ``find -exec``) asks, with a reason naming the
directory; a name-only listing (``ls -R``, ``find -name``, ``du``) behaves as before.
"""
from __future__ import annotations

import os

import pytest

from topdown_agent.agent import bash_rules as br
from topdown_agent.agent.permissions import decide


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A home directory that is also the workspace (`msryzen start` run from ~), with the state inside it."""
    h = tmp_path / "home"
    state = h / ".local" / "share" / "msryzen" / "state"
    (state / "secrets").mkdir(parents=True)
    (state / "secrets" / "models").write_text("sk-secret")
    (state / "config").mkdir()
    (state / "config" / "app.yaml").write_text("features: {}\n")
    for d in ("src", "results", "docs/ws/sub"):
        (h / d).mkdir(parents=True)
    (h / "docs" / "ws" / "results.tsv").write_text("a\tb\n")
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state))
    return h, state


def _run(cmd: str, home, mode: str = "auto"):
    h, state = home
    ws = h
    if cmd.startswith("WS2:"):       # a workspace that does not contain the state directory
        cmd, ws = cmd[4:], h / "docs" / "ws"
    cmd = cmd.replace("<S>", str(state)).replace("<P>", str(state.parent))
    return decide("bash", {"commands": cmd}, {"approval_mode": mode}, workspace_root=str(ws))


DENIED = [
    "cat <S>/secrets/models",
    "cat <S>/config/app.yaml",
    "ls <S>",
    "grep -r sk- <S>",
    "rg sk- <S>",
    "tar cf - <S> | wc -c",
    "cp -r <S> ./x",
    # every spelling of cd bash accepts
    "cd -- <P> && cat state/secrets/models",
    "cd -P <P> && cat state/secrets/models",
    "cd -L <P> && cat state/secrets/models",
    "builtin cd <P> && cat state/secrets/models",
    "command cd <P> && cat state/secrets/models",
    "WS2:cd && cat .local/share/msryzen/state/config/app.yaml",
    "WS2:cd ~ && cat .local/share/msryzen/state/config/app.yaml",
    "WS2:cd <P> && cd /tmp && cd - && cat state/config/app.yaml",
    "WS2:cd <P> && cat state/config/app.yaml",
    "WS2:cd <P>/state && cat */models",
    # globs are expanded
    "cd <P> && grep -r sk- */",
    "WS2:cat ~/.local/share/msr*/st*/config/app.yaml",
    "WS2:cat <P>/../msryzen/./state/config/app.yaml",
]

ASKED = [
    "grep -r foo .",
    "grep -r sk- ~/.loc*",
    "grep -d recurse sk- ~",
    "grep --directories=recurse sk- ~",
    "grep -rn sk- <P>",
    "grep --recursive sk- <P>",
    "WS2:grep -r sk- /",
    "WS2:grep -r sk- ~/..",
    "WS2:timeout 9 grep -r sk- ~",
    "WS2:find ~ -name '*.csv' -exec cat {} +",
    "WS2:rsync -a ~ /tmp/x",
    "WS2:cp -r ~ backup",
    # where it goes is decided at run time
    'WS2:cd "$X" && cat secrets/models',
    "WS2:cd $(cat f) && cat secrets/models",
    'WS2:cd "$X" && grep -r sk-',
    'WS2:grep -r sk- "$X"',
    "WS2:cat <P>/$X/secrets/models",
]

AS_BEFORE = [
    "ls -R",
    "find . -name x",
    "du -sh .",
    "find ~ -name '*.raw'",
    "find ~/.l* -type f",
    "find <P> -type f",
    "du -a <P>",
    "grep -rn / src",
    "grep -r '..' src",
    'grep -r "$HOME" src',
    "WS2:cd .. && cd ws && grep -r foo .",
    "WS2:grep -r foo .",
    "WS2:cd sub && grep -r foo .",
    "WS2:cat results.tsv",
    "WS2:ls -R",
]


@pytest.mark.parametrize("mode", ["auto", "interactive"])
@pytest.mark.parametrize("cmd", DENIED)
def test_reading_the_state_dir_is_denied_however_it_is_spelled(home, cmd, mode):
    d = _run(cmd, home, mode)
    assert d.behavior == "deny", (cmd, d.reason)


def test_a_denied_recursive_read_says_to_search_a_narrower_directory(home):
    d = _run("grep -r sk- <S>", home)
    assert str(home[1]) in d.reason and "narrower directory that does not contain" in d.reason


@pytest.mark.parametrize("cmd", ASKED)
def test_a_content_scan_that_may_reach_the_state_dir_asks_and_names_it(home, cmd):
    d = _run(cmd, home)
    assert d.behavior == "ask", (cmd, d.reason)
    assert str(home[1]) in d.reason and "密钥" in d.reason, d.reason


@pytest.mark.parametrize("mode", ["auto", "interactive"])
def test_the_card_for_a_content_scan_names_the_state_dir_in_both_languages(home, mode):
    d = _run("cd src && grep -r foo ..", home, mode)
    assert d.behavior == "ask" and d.category is None     # one approval, never a standing grant
    assert d.code == "bash_state_scan" and d.code_args["path"] == str(home[1])
    assert d.code_args["command"] == "grep -r foo .." and d.code_args["scope"] == ".."


@pytest.mark.parametrize("cmd", AS_BEFORE)
def test_name_listings_and_unrelated_reads_are_as_before(home, cmd):
    d = _run(cmd, home)
    assert d.behavior == "allow", (cmd, d.reason)


def test_a_destination_above_the_state_dir_is_not_a_read(home):
    d = _run("cp -r results ~", home)
    assert d.behavior == "ask" and "密钥" not in d.reason


def test_a_find_feeding_xargs_cat_names_the_state_dir(home):
    d = _run("WS2:find ~ -name '*.csv' | xargs cat", home)
    assert d.behavior == "ask" and str(home[1]) in d.reason


def test_the_real_path_of_a_symlinked_state_dir_is_the_same_location(home, monkeypatch, tmp_path):
    h, state = home
    link = tmp_path / "var-home"
    link.symlink_to(h)
    monkeypatch.setenv("STUDIO_STATE_DIR", str(link / ".local" / "share" / "msryzen" / "state"))
    assert _run(f"cat {state}/config/app.yaml", home).behavior == "deny"
    assert _run(f"WS2:grep -r foo {link}", home).behavior == "ask"


def test_a_state_dir_around_the_workspace_still_guards_the_rest_of_it(tmp_path, monkeypatch):
    state = tmp_path / "state"
    ws = state / "ws"
    (state / "secrets").mkdir(parents=True)
    ws.mkdir()
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state))
    run = lambda c: decide("bash", {"commands": c}, {"approval_mode": "auto"}, workspace_root=str(ws)).behavior  # noqa: E731: local shorthand
    assert run("grep -r foo .") == "allow"
    assert run(f"cat {ws}/a.txt") == "allow"
    assert run("cat ../secrets/models") == "deny"


def test_python_kernel_code_naming_the_state_dir_is_denied(home):
    h, state = home
    for code in (f"print(open(r'{state}/config/app.yaml').read())",
                 "open('.local/share/msryzen/state/config/app.yaml').read()"):
        d = decide("python_kernel", {"action": "exec", "code": code}, {"approval_mode": "auto"},
                   workspace_root=str(h))
        assert d.behavior == "deny", code


def test_the_sandbox_profile_is_unchanged(home, monkeypatch):
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "sandbox")
    for cmd in ("WS2:cd <P> && cat state/config/app.yaml", "grep -r foo .", 'WS2:cd "$X" && cat a'):
        assert _run(cmd, home).behavior == "allow", cmd


# ── Windows (Git Bash) ───────────────────────────────────────────────────────

LOCAL = r"C:\Users\u\AppData\Local"
STATE = LOCAL + r"\Topdown-beta2-22cf12e7\state.1"


@pytest.fixture
def windows(monkeypatch):
    monkeypatch.setattr(br, "_windows", lambda: True)
    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
    monkeypatch.setenv("STUDIO_GIT_ROOT", r"C:\Users\u\PortableGit")
    for name, value in {"HOME": r"C:\Users\u", "USERPROFILE": r"C:\Users\u", "LOCALAPPDATA": LOCAL,
                        "TEMP": LOCAL + r"\Temp", "TMP": LOCAL + r"\Temp", "STUDIO_STATE_DIR": STATE}.items():
        monkeypatch.setenv(name, value)
    return r"C:\Users\u\Documents\Topdown"


@pytest.mark.parametrize(("cmd", "expected"), [
    ('cat "$LOCALAPPDATA/Topdown-beta2-22cf12e7/state.1/secrets/models"', "deny"),
    ("cat /c/Users/u/AppData/Local/Topdown-beta2-22cf12e7/state.1/config/app.yaml", "deny"),
    ("cd /c/Users/u/AppData/Local/Topdown-beta2-22cf12e7/state.1 && cat secrets/models", "deny"),
    ("cd /proc/cygdrive/c/Users/u/AppData/Local && cat Topdown-beta2-22cf12e7/state.1/config/app.yaml", "deny"),
    ("cat $TEMP/../Topdown-x/state.1/secrets/pg-password", "deny"),
    ("cat $TEMP/../Topdown-beta2-22cf12e7/state.1/config/app.yaml", "deny"),
    ("cat $TMP/../Topdown-beta2-22cf12e7/state.1/config/app.yaml", "deny"),
    ('grep -r sk- "$LOCALAPPDATA"/Top*', "ask"),
    ("grep -r sk- ~/AppData/Loc*", "ask"),
    ('grep -r sk- "$LOCALAPPDATA/Topdown-beta2-22cf12e7"', "ask"),
    ("grep -r sk- /proc/cygdrive/c/Users/u/AppData", "ask"),
    ("ls -R ~/AppData/Local", "allow"),
])
def test_windows_spellings_of_the_state_dir(windows, cmd, expected):
    d = decide("bash", {"commands": cmd}, {"approval_mode": "auto"}, workspace_root=windows)
    assert d.behavior == expected, (cmd, d.reason)


def test_windows_glob_keeps_the_directory_before_the_wildcard(windows):
    assert not os.path.exists(LOCAL)          # nothing to expand on this machine: the prefix decides
    d = decide("bash", {"commands": 'grep -r sk- "$LOCALAPPDATA"/Top*'}, {"approval_mode": "auto"},
               workspace_root=windows)
    assert STATE.replace("\\", "/").lower() in d.reason.replace("\\", "/").lower()
