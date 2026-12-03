"""Redirect denial reason distinguishes runtime expansion from statically outside paths."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.helpers.state import make_thread_store, state_env
from topdown_agent.agent import bash_rules, goal, permissions

pytestmark = pytest.mark.skipif(
    bash_rules._parser() is None,
    reason="requires tree_sitter and tree_sitter_bash",
)

EXPANSION_PHRASE_CN = "目标含运行时展开，无法静态确认在工作区内"
EXPANSION_PHRASE_EN = (
    "contains runtime expansion and cannot be statically verified inside the workspace"
)
STATIC_OUTSIDE_TEMPLATE = (
    "the redirect target {tgt} is outside the workspace; "
    "write the output inside the workspace instead"
)


def _setup_ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / "analysis").mkdir(parents=True)
    (ws / "raw").mkdir()
    (ws / "scripts").mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (ws / "escape_link").symlink_to(outside, target_is_directory=True)
    return ws


@pytest.mark.parametrize("command", [
    (
        'for f in raw/*.dat; do b=$(basename "$f" .dat); '
        'python scripts/worker.py --in "$f" --out "analysis/${b}.tsv" '
        '>"analysis/sub_${b}.log" 2>&1 & done; wait'
    ),
    (
        'for f in raw/*.dat; do b=$(basename "$f" .dat); '
        'python scripts/worker.py --in "$f" --out "analysis/${b}.tsv" '
        '>"analysis/${b}.log" 2>&1 & done; wait'
    ),
    'echo x > "analysis/${b}.log"',
    'echo x > "${b}.log"',
    'echo x > "$OUT"',
    'echo x > "analysis/$(printf ../outside/pwn).txt"',
    'echo x > analysis/`printf ../outside/pwn`_${b}.txt',
    'echo x > .${b}',
    'echo x > {ws}${b}',
    'echo x > analysis/${UNSET:-../../outside/pwn.txt}',
    'cd analysis && echo x > "item_${b}.log"',
])
def test_runtime_expansion_redirect_denial_gives_honest_reason_and_alternatives(tmp_path, command):
    ws = _setup_ws(tmp_path)
    verdict = bash_rules.evaluate(command, workspace_root=str(ws))
    assert verdict.decision == "deny"
    assert EXPANSION_PHRASE_CN in verdict.reason
    assert EXPANSION_PHRASE_EN in verdict.reason
    assert "outside the workspace" not in verdict.reason.lower()
    assert "工作区之外" not in verdict.reason
    assert "不在工作区" not in verdict.reason
    assert "字面路径" in verdict.reason and "脚本内部" in verdict.reason
    assert "literal path" in verdict.reason and "inside the script" in verdict.reason
    assert "you" not in verdict.reason.lower() and "你" not in verdict.reason

    dec = permissions.decide(
        "bash", {"commands": command}, {"approval_mode": "auto"}, workspace_root=str(ws),
    )
    assert dec.behavior == "deny"
    assert EXPANSION_PHRASE_CN in dec.reason and EXPANSION_PHRASE_EN in dec.reason


@pytest.mark.parametrize("command", [
    "echo x > ./$'../outside/pwn.txt'",
    'echo x > ./$"../outside/pwn.txt"',
    "echo x > analysis/$(printf ../outside/pwn).txt",
    'echo x > analysis/`printf ../outside/pwn`_${b}.txt',
    "echo x > {/tmp,analysis}/${b}.log",
    "echo x > analysis/${UNSET:-../../outside/pwn.txt}",
    "echo x > {ws}${b}",
    "echo x > .${b}",
    "echo x > 'analysis/$literal.txt'",
    r"echo x > analysis/\$literal.txt",
    'echo x > "/tmp/${b}.log"',
    'echo x > "../${b}.log"',
    'echo x > "~/${b}.log"',
    'echo x > "escape_link/${b}.log"',
    'cd /tmp && echo x > "analysis/${b}.log"',
])
@pytest.mark.asyncio
async def test_all_p0_p1_escape_shapes_remain_denied_across_modes(tmp_path, monkeypatch, command):
    ws = _setup_ws(tmp_path)
    studio = tmp_path / "studio"
    studio.mkdir()
    state_env(monkeypatch, studio)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio))

    # Sandboxed auto mode & even stale tool:bash grant must keep denying.
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    dec = permissions.decide("bash", {"commands": command}, {"approval_mode": "auto"}, workspace_root=str(ws))
    assert dec.behavior == "deny"
    dec_granted = permissions.decide(
        "bash", {"commands": command},
        {"approval_mode": "auto", "approved_categories": ["tool:bash"]},
        workspace_root=str(ws),
    )
    assert dec_granted.behavior == "deny"

    # Desktop mode must still deny.
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: True)
    dec_desktop = permissions.decide(
        "bash", {"commands": command}, {"approval_mode": "auto"},
        workspace_root=str(ws), thread_id="desktop-thread",
    )
    assert dec_desktop.behavior == "deny"

    # Demo sandbox & terminal.open must refuse to auto-approve.
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    store = await make_thread_store(studio)
    try:
        await store.set_workspace("demo-tid", str(ws))
        await store.mark_demo("demo-tid", str(ws))
        dec_demo = permissions.decide(
            "bash", {"commands": command}, {"approval_mode": "auto"},
            workspace_root=str(ws), thread_id="demo-tid",
        )
        assert dec_demo.behavior == "deny"
        term_review = goal.review_ask(
            "demo-tid", "high_risk_auto", unsandboxed=False,
            tool="terminal", args={"action": "open", "command": command},
            workspace_root=str(ws),
        )
        assert term_review is None
    finally:
        await store.close()


@pytest.mark.parametrize(("command", "tgt"), [
    ("echo x > /etc/passwd", "/etc/passwd"),
    ("echo x > ../out.log", "../out.log"),
    ("echo x > ~/.bashrc", "~/.bashrc"),
    ("echo x > escape_link/out.log", "escape_link/out.log"),
    ("cd /tmp && echo x > out.log", "out.log"),
    ('echo x > "/tmp/${b}.log"', "/tmp/${b}.log"),
    ('echo x > "../${b}.log"', "../${b}.log"),
    ('echo x > "~/${b}.log"', "~/${b}.log"),
    ('echo x > "escape_link/${b}.log"', "escape_link/${b}.log"),
    ('cd /tmp && echo x > "analysis/${b}.log"', "analysis/${b}.log"),
    (r'echo x > "/tmp/\$a_${b}.log"', r"/tmp/\$a_${b}.log"),
    ('echo x > "/tmp/${a}"_${b}.log', "/tmp/${a}_${b}.log"),
    ("echo x > 'analysis/$literal.txt'", "analysis/$literal.txt"),
    (r"echo x > analysis/\$literal.txt", r"analysis/\$literal.txt"),
    ("echo x > ./$'../outside/pwn.txt'", "./$'../outside/pwn.txt'"),
    ('echo x > ./$"../outside/pwn.txt"', './$../outside/pwn.txt'),
])
def test_static_outside_redirects_preserve_baseline_reason_verbatim(tmp_path, command, tgt):
    ws = _setup_ws(tmp_path)
    verdict = bash_rules.evaluate(command, workspace_root=str(ws))
    assert verdict.decision == "deny"
    assert verdict.reason == f"`echo x`: {STATIC_OUTSIDE_TEMPLATE.format(tgt=tgt)}"


BASELINE_MATRIX = [
    ("ls -la", "allow", True, ()),
    ("cat input.dat > analysis/out.log", "allow", False, ("analysis/out.log",)),
    ("cat input.dat > /dev/null", "allow", True, ("/dev/null",)),
    ("python scripts/worker.py --in raw/a.dat --out analysis/a.tsv", "allow", False, ()),
    ("python scripts/worker.py --in raw/a.dat --out analysis/a.tsv > analysis/a.log 2>&1", "allow", False, ("analysis/a.log",)),
    ("python scripts/worker.py --in raw/a.dat --out analysis/a.tsv & python scripts/worker.py --in raw/b.dat --out analysis/b.tsv & wait", "allow", False, ()),
    ("for f in raw/*.dat; do python scripts/worker.py --in \"$f\" --out-dir analysis & done; wait", "ask", False, ()),
    ("for f in raw/*.dat; do python scripts/worker.py --in \"$f\" >\"analysis/${f}.log\" & done; wait", "deny", False, ("analysis/${f}.log",)),
    ("echo x > /etc/passwd", "deny", False, ("/etc/passwd",)),
    ("echo x > \"${OUT}\"", "deny", False, ("${OUT}",)),
    ("rm -rf /etc/passwd", "deny", False, ()),
    ("rm -rf analysis/tmp.txt", "ask", False, ()),
    ("cd analysis && cat ../raw/a.dat > out.log", "ask", False, ("out.log",)),
    ("cd /tmp && cat a.dat > out.log", "deny", False, ("out.log",)),
    ("unzip -l raw/pack.zip", "allow", True, ()),
    ("unzip -o raw/pack.zip -d /tmp/x", "deny", False, ()),
]


@pytest.mark.parametrize(("command", "decision", "read_only", "redirects"), BASELINE_MATRIX)
def test_verdict_equivalence_with_baseline_across_matrix(tmp_path, command, decision, read_only, redirects):
    ws = _setup_ws(tmp_path)
    verdict = bash_rules.evaluate(command, workspace_root=str(ws))
    assert verdict.decision == decision
    assert verdict.read_only is read_only
    seen_redirects = tuple(r for cmd in verdict.commands for r in cmd.redirects)
    assert seen_redirects == redirects


@pytest.mark.asyncio
async def test_parallel_sharding_without_variable_redirect_passes_review(tmp_path, monkeypatch):
    from topdown_agent.agent.tools.bash_ops import _cpu_limit_note

    note = _cpu_limit_note(600)
    assert "&" in note and "`wait`" in note and ">" not in note and "${" not in note

    ws = _setup_ws(tmp_path)
    studio = tmp_path / "studio"
    studio.mkdir()
    state_env(monkeypatch, studio)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio))
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)

    allowed_serial = (
        "python scripts/worker.py --in raw/a.dat --out analysis/a.tsv > analysis/a.log 2>&1; "
        "python scripts/worker.py --in raw/b.dat --out analysis/b.tsv > analysis/b.log 2>&1"
    )
    assert permissions.decide("bash", {"commands": allowed_serial}, {"approval_mode": "auto"}, workspace_root=str(ws)).behavior == "allow"

    parallel_cmds = [
        (
            "python scripts/worker.py --in raw/a.dat --out analysis/a.tsv > analysis/a.log 2>&1 & "
            "python scripts/worker.py --in raw/b.dat --out analysis/b.tsv > analysis/b.log 2>&1 & wait"
        ),
        (
            'for f in raw/*.dat; do python scripts/worker.py --in "$f" '
            '--out-dir analysis & done; wait'
        ),
    ]
    store = await make_thread_store(studio)
    try:
        await store.set_workspace("demo-tid", str(ws))
        await store.mark_demo("demo-tid", str(ws))
        allow_dec = permissions.decide(
            "bash", {"commands": parallel_cmds[0]}, {"approval_mode": "auto"},
            workspace_root=str(ws), thread_id="demo-tid",
        )
        assert allow_dec.behavior == "allow"
        assert isinstance(allow_dec.demo_sandbox_plan, dict)

        ask_dec = permissions.decide(
            "bash", {"commands": parallel_cmds[1]}, {"approval_mode": "auto"},
            workspace_root=str(ws), thread_id="demo-tid",
        )
        assert ask_dec.behavior == "ask"
        assert goal._bash_is_safe(ask_dec.code_args) is True
        review = goal.review_ask(
            "demo-tid", ask_dec.code, unsandboxed=False, tool="bash",
            args={"commands": parallel_cmds[1]}, code_args=ask_dec.code_args, workspace_root=str(ws),
        )
        assert review == "approve"
    finally:
        await store.close()


def test_windows_redirect_expansion_denial_and_static_outside_consistency(monkeypatch):
    ws = r"C:\ws"
    monkeypatch.setattr(bash_rules, "_windows", lambda: True)
    monkeypatch.setattr(bash_rules, "_real_windows", lambda: False)
    monkeypatch.setattr(bash_rules, "_git_bash_context", lambda: (r"C:\Program Files\Git", r"C:\Temp"))

    exp_v = bash_rules.evaluate('echo x > "analysis/${b}.log"', workspace_root=ws)
    assert exp_v.decision == "deny" and EXPANSION_PHRASE_CN in exp_v.reason

    bare_v = bash_rules.evaluate('echo x > "${b}.log"', workspace_root=ws)
    assert bare_v.decision == "deny" and EXPANSION_PHRASE_CN in bare_v.reason

    for cmd, tgt in [
        ('echo x > "C:/outside/${b}.log"', "C:/outside/${b}.log"),
        ('echo x > "/tmp/${b}.log"', "/tmp/${b}.log"),
        ('echo x > "~/${b}.log"', "~/${b}.log"),
    ]:
        st_v = bash_rules.evaluate(cmd, workspace_root=ws)
        assert st_v.decision == "deny"
        assert st_v.reason == f"`echo x`: {STATIC_OUTSIDE_TEMPLATE.format(tgt=tgt)}"
