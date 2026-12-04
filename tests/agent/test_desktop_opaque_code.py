"""D149 / D147: on the desktop profile a command is auto-allowed only when it
is a single, purely literal simple command on the auto-allow list; everything
else is asked every time and an approval is never remembered (design §1, A).

Desktop profile (`STUDIO_SANDBOX_PROFILE=desktop`) has no bwrap behind a
command. Two earlier attempts (a blacklist, then a name whitelist with
forbidden options) were each bypassed in cx review; every sample from both
rounds is in BYPASSES below and was measured auto-allowed or remembered on the
tree it attacked (`bc949656`, `6eb1b70f`) — see c3-logs d149c_before_*.

The rule now (bash_rules.yaml `desktop_autoallow`, engine _desktop_autoallow):
  1. the whole call is exactly one simple command — no `;` `&&` `||` `|`,
     subshell, substitution, here-doc, function or alias definition;
  2. every token matches ^[A-Za-z0-9_./:=,+@%-]+$ — no backslash, `$`,
     quotes, glob or `~`, so the source spelling IS the argument bash sees;
  3. no redirection at all (`2>&1` included);
  4. the name is on the list and every token starting with `-` is on that
     command's allowed-option list (exact; `--opt=` entries take a literal
     value; no abbreviations); for a writing command every operand is a path
     inside the workspace, taken literally (no cd is followed — cd is not on
     the list).
No bash grant is issued on desktop. The sandbox profile judges as before.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from topdown_agent.agent import bash_rules as br
from topdown_agent.agent.permissions import decide

_needs_parser = pytest.mark.skipif(not br._parser_available(),
                                   reason="tree-sitter-bash not installed")

# The 22 commands cx found auto-allowed on 6eb1b70f (round 2, table).
CX_AUTOALLOWED_22 = [
    "cat data.csv", "cat f", "cd out", "cd out && ls", "cp a.txt b.txt", "df -h",
    "echo hello", "find . -name '*.mzML'", "find /opt -maxdepth 2 -type d",
    "grep -c PSM out.txt", "head -n 5 x.tsv", "jq .ok out.json", "ls -la", "mkdir -p out",
    "mkdir -p out/run1", "mkdir x", "rg foo f", "sort -u f", "sort -u x.txt", "tee out.log",
    "touch out/x.txt", "wc -l x.txt",
]

BYPASSES = [
    # ── cx round 1 ──
    "rg --pre=./evil . f", "git diff --no-index --ext-diff a b", "sort --compress-program=./evil f",
    "python.exe x.py", "cmd /c id", "myrunner x.py", "npm exec -- node x.js", "uv run python x.py",
    "git -c alias.pwn=!id pwn", "PATH=.:$PATH toppic x",
    "python -I -m pip install foo", "python -mpip install foo", "python3 -u -m pip install foo",
    # ── cx round 2 ──
    "rg --p\\re=./evil x f", "rg $'--pre=./evil' x f",
    "find . -ex\\ec python x.py \\;", "find . $'-exec' python x.py ';'",
    "printf -v PATH .; ls", "printf -v PATH /tmp; ls",
    "echo x >& /tmp/victim", "> /tmp/victim echo x",
    "cd /tmp && echo x > victim", "cd /tmp && touch x", "cd /tmp && cp a b",
    "sort -o/tmp/victim f", "sort --output=/tmp/victim f", "cp --target-directory=/tmp f",
    "cp -t/tmp f", "cp --target-directory=$HOME f", "xxd -r f /tmp/victim", "tree -o /tmp/victim",
    "cat <(echo x >& /tmp/victim)", "echo \"$(echo x >& /tmp/victim)\"",
    "cat <<EOF\n$(echo x >& /tmp/victim)\nEOF",
    "cp * out", "mkdir -p out; ls",
    # ── further shapes of the same families ──
    "python x.py", "awk '{system(\"id\")}' f", "sed -e 'e id' f", "sed 's/a/b/' f",
    "bash x.sh", "env ls", "LS", "ls.exe", "/bin/ls", "./run.sh", "git status",
    "toppic db.fasta x.msalign", "pip install foo", "LD_PRELOAD=./x.so ls",
    "export PATH=.:$PATH; ls", "alias ls=id; ls", "cat f | python x.py",
    "find . -name x -exec python x.py ;", "sort -u --compress-prog=./e f",
]
BYPASSES += [f"{c} >& /tmp/second-review-victim" for c in CX_AUTOALLOWED_22]

# Auto-allowed on desktop: literal single commands on the list.
AUTOALLOW = [
    "ls", "ls -la", "cat f", "head -n 5 f", "tail -n 3 f", "wc -l f", "grep -c x f",
    "sort -u f", "sort -n -k 2 f", "cut -f 1 f",
    "find . -type f", "find . -maxdepth 2 -type d", "du -sh out", "df -h", "diff f g",
    "sha256sum f", "stat f", "echo hello", "tree -L 2", "pwd", "uname -a",
    "mkdir -p out/run1", "touch out/x.txt", "diff f g", "cmp f g",
    # a pattern or a value is not a path: these stay auto-allowed
    "grep x f", "grep -e /etc f", "grep -m 3 /etc f",
    "find . -name passwd", "echo /etc/passwd", "basename /etc/passwd", "cat out/../f",
]

# D146 part (desktop has no bwrap deny-read): a listed READ whose path operand
# is outside the workspace is asked, since its content would enter the model's
# context. Measured auto-allowed on 2466b1c9 (c3-logs d149d_before_*).
READ_OUTSIDE = [
    "cat /root/.ssh/id_rsa", "grep -r x /etc", "cp /root/.ssh/id_rsa out/", "ls ../..", "ls /",
    "find /opt -maxdepth 2 -type d", "find /opt -type f", "find . -newer /etc/passwd",
    "head -n 5 /etc/passwd", "tail -n 1 ../x", "diff f /etc/passwd", "cmp f /etc/passwd",
    "rg -e x /etc", "rg x /etc", "grep x f /etc/passwd", "jq . /etc/x.json", "du -sh /root",
    "tree -L 2 /", "stat /etc/shadow", "sha256sum ../x", "wc -l ../../x", "cat f/../../x",
    "cat outlink/x", "comm f /etc/passwd", "realpath /root", "df /root", "sort -u /etc/passwd",
    "cut -f 1 /etc/passwd",
]

# cx review 3, measured auto-allowed on d8061c92 (c3-logs d149e_before_*):
# cp's implied target dst/basename(src) follows a link out of the workspace;
# diff compares a directory's members, following links; rg --files takes
# no pattern, so its first path was skipped as one.
REVIEW3 = [
    "cp f dst", "cp -r srcdir dst", "cp f out/f", "mv g out/g", "mv g dst",
    "diff left right", "diff -r left right", "diff -q left right", "cmp left right",
    "diff f left", "rg --files /etc", "rg --files /etc/passwd", "rg --files",
    # cx review 4 (measured auto-allowed on bb83504a): rg reads .ignore /
    # .rgignore / .gitignore, parent, global and worktree info/exclude files
    # that no operand names; jq's `modulemeta` loads modules from $HOME/.jq
    # and the default search path, and $HOME/.jq itself is a start-up file.
    "rg x .", "rg foo f", "rg -i foo f", "rg -e /root f",
    "jq modulemeta f", "jq -e modulemeta f", "jq .ok out.json", "jq -r .x f",
]

# Variants applied to each auto-allowed base command: each must lose auto-allow.
VARIANTS = [
    "{c} > /tmp/v", "{c} >& /tmp/v", "{c} 2>&1", "{c} >> out.log", "{c} < f", "> /tmp/v {c}",
    "PATH=.:$PATH {c}", "X=1 {c}", "{c}; true", "true && {c}", "{c} | cat", "({c})",
    "cd /tmp && {c}", "printf -v PATH .; {c}", "echo $({c})", "{c} \\#", "{c} $'x'",
    "{c} 'x'", "{c} \"x\"", "{c} x*", "{c} ~/x", "{c} $HOME", "{c} {{a,b}}", "{c} --",
    "{c} #comment",
]
VARIANT_BASES = ["cat f", "ls -la", "mkdir -p out", "sort -u f", "find . -type f"]


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    tmp_path = tmp_path / "ws"
    tmp_path.mkdir()
    for name in ("x.py", "x.pl", "build.js", "f", "g", "run.sh", "setup.sh", "list", "a", "b",
                 "a.txt", "data.csv", "out.txt", "x.tsv", "x.txt", "out.json"):
        (tmp_path / name).write_text("x\n")
    (tmp_path / "out").mkdir()
    (tmp_path.parent / "secret").mkdir()
    (tmp_path / "outlink").symlink_to(tmp_path.parent / "secret")   # a link leaving the workspace
    (tmp_path.parent / "secret" / "f").write_text("secret\n")
    (tmp_path / "dst").mkdir()
    (tmp_path / "dst" / "f").symlink_to(tmp_path.parent / "secret" / "f")
    (tmp_path / "srcdir").mkdir()
    (tmp_path / "srcdir" / "f").write_text("x\n")
    for side in ("left", "right"):
        (tmp_path / side).mkdir()
    (tmp_path / "left" / "f").symlink_to(tmp_path.parent / "secret" / "f")
    (tmp_path / "right" / "f").write_text("x\n")
    return tmp_path


@pytest.fixture
def desktop(monkeypatch):
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    monkeypatch.delenv("STUDIO_SANDBOX_ALLOW_NETWORK", raising=False)


@pytest.fixture
def sandbox(monkeypatch):
    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
    monkeypatch.delenv("STUDIO_SANDBOX_ALLOW_NETWORK", raising=False)


def _approve(state: dict, category: str | None) -> dict:
    """graph.py await_approval: `remember` defaults to True and stores a
    non-empty category."""
    cats = list(state.get("approved_categories") or [])
    if category and category not in cats:
        cats.append(category)
    return {**state, "approved_categories": cats}


def _never_auto_and_never_remembered(ws: Path, command: str, mode: str) -> None:
    state = {"approval_mode": mode, "approved_categories": []}
    first = decide("bash", {"commands": command}, state, workspace_root=str(ws))
    assert first.behavior != "allow", (command, first)
    assert first.category is None, (command, first)
    second = decide("bash", {"commands": command}, _approve(state, first.category),
                    workspace_root=str(ws))
    assert second.behavior != "allow", (command, second)


# ── desktop: nothing outside the literal list is auto-allowed or remembered ──

@_needs_parser
@pytest.mark.parametrize("mode", ["interactive"])
@pytest.mark.parametrize("command", BYPASSES)
def test_every_reviewed_bypass_is_asked_every_time(ws, desktop, monkeypatch, mode, command):
    monkeypatch.setattr(br, "network_profile", lambda: "direct")
    _never_auto_and_never_remembered(ws, command, mode)


@_needs_parser
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("base", VARIANT_BASES)
def test_the_list_times_every_bypass_shape(ws, desktop, base, variant):
    command = variant.format(c=base)
    assert decide("bash", {"commands": base}, {"approval_mode": "auto"},
                  workspace_root=str(ws)).behavior == "allow"
    _never_auto_and_never_remembered(ws, command, "interactive")


@_needs_parser
@pytest.mark.parametrize("command", AUTOALLOW)
def test_desktop_auto_allows_literal_listed_commands(ws, desktop, command):
    d = decide("bash", {"commands": command}, {"approval_mode": "auto"},
               workspace_root=str(ws))
    assert d.behavior == "allow", d


@_needs_parser
@pytest.mark.parametrize("mode", ["interactive"])
@pytest.mark.parametrize("command", READ_OUTSIDE)
def test_a_listed_read_outside_the_workspace_is_asked(ws, desktop, mode, command):
    _never_auto_and_never_remembered(ws, command, mode)


@_needs_parser
@pytest.mark.parametrize("mode", ["interactive"])
@pytest.mark.parametrize("command", REVIEW3)
def test_review3_shapes_are_asked(ws, desktop, mode, command):
    _never_auto_and_never_remembered(ws, command, mode)


@_needs_parser
@pytest.mark.parametrize("command", ["mkdir /tmp/x", "touch ../x", "cp f /tmp/f", "mv g ../g",
                                     "mkdir -p out/../../x", "cp /etc/hosts out/h"])
def test_a_writing_command_outside_the_workspace_is_not_auto_allowed(ws, desktop, command):
    _never_auto_and_never_remembered(ws, command, "auto")


@pytest.mark.parametrize("argv", [["mkdir", "/tmp/x"], ["touch", "../x"], ["touch", "outlink/x"],
                                  ["mkdir", "-p", "out/../../x"]])
def test_the_list_itself_holds_writes_to_the_workspace(ws, argv):
    """Not left to the workspace-write rule's operand check: the list must not
    depend on how the rule table happens to be configured."""
    br.load_rules()
    assert br._desktop_autoallow(argv, str(ws)) is False
    assert br._desktop_autoallow([argv[0], *[a for a in argv[1:] if a.startswith("-")], "out/x"],
                                 str(ws)) is True


@_needs_parser
@pytest.mark.parametrize("command", ["cat f", "ls -la", "sort -u f"])
def test_listed_read_commands_stay_read_only(ws, desktop, command):
    assert br.evaluate(command, workspace_root=str(ws)).read_only


def test_the_list_carries_no_writing_or_state_changing_form():
    auto = br.desktop_autoallow()
    for name in ("printf", "cd", "xxd", "tee", "git", "toppic", "pip", "awk", "sed", "python",
                 "cp", "mv", "rg", "jq"):
        assert name not in auto
    assert auto["diff"]["files_only"] and auto["cmp"]["files_only"]
    assert "-o" not in auto["sort"]["options"] and "--output=" not in auto["sort"]["options"]
    assert "-o" not in auto["tree"]["options"]
    assert "-exec" not in auto["find"]["options"]


@_needs_parser
@pytest.mark.parametrize("grant", ["tool:bash", "risk:bash", "bash:interpreter-script:python",
                                   "bash:read-inspect:cat", "bash:project-toolchain:toppic"])
def test_desktop_ignores_every_grant_an_older_thread_holds(ws, desktop, grant):
    inter = {"approval_mode": "interactive", "approved_categories": [grant]}
    for command in ("python x.py", "cat f > /tmp/v", "toppic db.fasta x.msalign"):
        d = decide("bash", {"commands": command}, inter, workspace_root=str(ws))
        assert d.behavior != "allow" and d.category is None, (grant, command, d)
    auto = {"approval_mode": "auto", "approved_categories": [grant]}
    for command in ("rm -rf build", "cat f > /tmp/v", "toppic db.fasta x.msalign"):
        d = decide("bash", {"commands": command}, auto, workspace_root=str(ws))
        assert d.behavior != "allow" and d.category is None, (grant, command, d)


# ── parse failure comes before any grant (both profiles) ─────────────────────

@pytest.mark.parametrize("profile", ["sandbox", "desktop"])
@pytest.mark.parametrize("grant", ["tool:bash", "risk:bash"])
def test_an_unparsed_command_is_asked_even_with_an_old_bash_grant(ws, monkeypatch, profile, grant):
    """Not skipped without tree-sitter: the parser is forced absent here."""
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", profile)
    monkeypatch.setattr(br, "_parser", lambda: None)
    state = {"approval_mode": "auto", "approved_categories": [grant]}
    d = decide("bash", {"commands": "python x.py"}, state, workspace_root=str(ws))
    assert d.behavior == "ask" and d.category is None and d.code == "bash_unparsed", d


# ── sandbox: exactly as before ──────────────────────────────────────────────
# (decision, rule_id, grant) on master 8724fbf1, captured from that tree.
SANDBOX_BEFORE = {
    "python x.py": ("allow", "interpreter-script", "bash:interpreter-script:python"),
    "awk '{system(\"id\")}' f": ("allow", "data-filter", "bash:data-filter:awk"),
    "sed -e 'e id' f": ("allow", "data-filter", "bash:data-filter:sed"),
    "bash x.sh": ("allow", "default", "bash:default:bash"),
    # Wrappers (such as env) are stripped before matching the rule table.
    "env python x.py": ("allow", "interpreter-script", "bash:interpreter-script:python"),
    "rg --pre=./evil . f": ("allow", "read-inspect", "bash:read-inspect:rg"),
    "sort --compress-program=./evil f": ("allow", "data-filter", "bash:data-filter:sort"),
    "git diff --no-index --ext-diff a b": ("allow", "git-read", "bash:git-read:git diff"),
    "git -c alias.pwn=!id pwn": ("ask", "git-write", "bash:git-write:git"),
    # Platform step tools run through run_workflow instead of hitting the shell CPU limit.
    "toppic db.fasta x.msalign": ("deny", "platform-analysis-tool", "bash:platform-analysis-tool:toppic"),
    "cd out": ("allow", "default", "bash:default:cd"),
    "ls -la": ("allow", "read-inspect", "bash:read-inspect:ls"),
    "python -m venv .venv": ("allow", "interpreter-script", "bash:interpreter-script:python"),
    "sort -o/tmp/victim f": ("allow", "data-filter", "bash:data-filter:sort"),
    "echo x >& /tmp/victim": ("allow", "read-inspect", "bash:read-inspect:echo"),
}


@_needs_parser
@pytest.mark.parametrize("command", sorted(SANDBOX_BEFORE))
def test_sandbox_judges_exactly_as_before(ws, sandbox, command):
    v = br.evaluate(command, workspace_root=str(ws))
    c = v.commands[0]
    assert (c.decision, c.rule_id, c.grant) == SANDBOX_BEFORE[command]
    assert br.DESKTOP_OPAQUE_REASON not in v.reason


@_needs_parser
def test_sandbox_still_remembers_what_it_remembered(ws, sandbox):
    state = {"approval_mode": "interactive", "approved_categories": []}
    first = decide("bash", {"commands": "git commit -m x"}, state, workspace_root=str(ws))
    assert (first.behavior, first.category) == ("ask", "bash:git-write:git")
    second = decide("bash", {"commands": "git commit -m x"}, _approve(state, first.category),
                    workspace_root=str(ws))
    assert second.behavior == "allow"
    legacy = decide("bash", {"commands": "git commit -m x"},
                    {"approval_mode": "interactive", "approved_categories": ["tool:bash"]},
                    workspace_root=str(ws))
    assert legacy.behavior == "allow"


# ── python_kernel ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("mode", ["auto", "interactive"])
def test_desktop_python_kernel_exec_is_asked_every_time(ws, desktop, mode):
    args = {"action": "exec", "code": "import os"}
    state = {"approval_mode": mode, "approved_categories": ["op:python_kernel.exec"]}
    d = decide("python_kernel", args, state, workspace_root=str(ws))
    if mode == "interactive":
        assert (d.behavior, d.category, d.code) == ("ask", None, "unsandboxed_code")
    else:
        assert d.behavior == "allow"
    reset = decide("python_kernel", {"action": "reset"}, state, workspace_root=str(ws))
    assert reset.behavior == "allow"


def test_sandbox_python_kernel_is_unchanged(ws, sandbox):
    args = {"action": "exec", "code": "import os"}
    assert decide("python_kernel", args, {"approval_mode": "auto", "approved_categories": []},
                  workspace_root=str(ws)).behavior == "allow"
    inter = {"approval_mode": "interactive", "approved_categories": []}
    first = decide("python_kernel", args, inter, workspace_root=str(ws))
    assert (first.behavior, first.category, first.code) == \
        ("ask", "op:python_kernel.exec", "needs_approval")
    assert decide("python_kernel", args, _approve(inter, first.category),
                  workspace_root=str(ws)).behavior == "allow"


# ── D147: python's own options are parsed ───────────────────────────────────

PIP = ["python -m pip install foo", "python3 -m pip install foo", "python -I -m pip install foo",
       "python -mpip install foo", "python3 -u -m pip install foo", "python -Im pip install foo",
       "python -W ignore -m pip install foo", "python -X dev -m pip install foo",
       "python3.11 -m pip install foo", "python -m ensurepip"]
NOT_PIP = ["python x.py -m pip install foo", "python -c 'import x' -m pip",
           "python -m venv .venv", "python -W -m x.py", "python -- -m pip",
           "python -cm pip install foo"]


@_needs_parser
@pytest.mark.parametrize("command", PIP)
def test_pip_as_a_module_is_judged_like_pip(ws, sandbox, monkeypatch, command):
    monkeypatch.setattr(br, "network_profile", lambda: "off")
    v = br.evaluate(command, workspace_root=str(ws))
    assert (v.decision, v.commands[0].rule_id) == ("deny", "package-install"), v
    monkeypatch.setattr(br, "network_profile", lambda: "proxied")
    v = br.evaluate(command, workspace_root=str(ws))
    assert (v.decision, v.network) == ("ask", True)


@_needs_parser
@pytest.mark.parametrize("command", NOT_PIP)
def test_a_scripts_own_arguments_are_not_read_as_pythons(ws, sandbox, monkeypatch, command):
    monkeypatch.setattr(br, "network_profile", lambda: "off")
    v = br.evaluate(command, workspace_root=str(ws))
    assert v.commands[0].rule_id != "package-install", v


# ── through the graph: the approval really is not stored ─────────────────────

@_needs_parser
@pytest.mark.asyncio
async def test_the_graph_stores_no_grant_for_opaque_code_on_desktop(tmp_path, desktop):
    from tests.agent.test_permission_gating import _build_graph

    call = {"name": "bash", "args": {"commands": "awk 'BEGIN{print 1}'"},
            "type": "tool_call"}
    compiled = _build_graph(tmp_path, [
        AIMessage(content="", tool_calls=[{**call, "id": "tc-1"}]),
        AIMessage(content="", tool_calls=[{**call, "id": "tc-2"}]),
        AIMessage(content="好了。"),
    ])
    cfg = {"configurable": {"thread_id": "t-desktop"}}
    await compiled.ainvoke({"messages": [HumanMessage(content="算一下")],
                            "approval_mode": "interactive",
                            "pending_approval": None}, cfg)
    snap = await compiled.aget_state(cfg)
    assert snap.next == ("await_approval",)
    pending = snap.values["pending_approval"]
    assert pending["category"] is None

    await compiled.ainvoke(Command(resume={"approved": True,
                                           "approval_id": pending["approval_id"],
                                           "confirmed_params": {}}), cfg)
    snap = await compiled.aget_state(cfg)
    assert not snap.values.get("approved_categories")
    assert snap.next == ("await_approval",)
    assert snap.values["pending_approval"]["tc_id"] == "tc-2"
