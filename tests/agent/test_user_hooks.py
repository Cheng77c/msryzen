"""用户 hooks（M6 §4）——装载器、信任模型、沙箱执行器、阻断协议、五处挂接。

判据纪律：本文件里每一条「拦下了」的断言都配一条形状相同、只差一个变量的
「没拦下」——同一个判据在两边给出同一个答案就等于没有判据。夹具因此成对写：
`_deny_cmd` 与 `_ok_cmd` 只差退出码，受信与未受信只差一次 `set_enabled`。
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tests.agent import test_permission_gating as pg
from topdown_agent.agent import hooks
from topdown_agent.agent.hooks import GateContext, GateOutcome, user_hooks as uh
from topdown_agent.service import sandbox

HAS_BWRAP = shutil.which("bwrap") is not None
needs_bwrap = pytest.mark.skipif(not HAS_BWRAP, reason="bwrap not installed")


# ── 夹具 ─────────────────────────────────────────────────────────────────────

@pytest.fixture
def registry(tmp_path, monkeypatch):
    """`$STUDIO_WORKSPACE/.msryzen/state/registry`, one per test."""
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    root = tmp_path / ".msryzen/state/registry"
    root.mkdir(parents=True)
    uh.reset_cache()
    uh.reset_last_runs_for_tests()
    yield root
    uh.reset_cache()
    uh.reset_last_runs_for_tests()


def write_hooks(registry: Path, hooks_doc: dict, **top) -> None:
    doc = {"schema_version": 1, "hooks": hooks_doc, **top}
    (registry / uh.HOOKS_FILE).write_text(json.dumps(doc), encoding="utf-8")
    uh.reset_cache()


def one(event: str, command: str, *, matcher=None, **kw) -> dict:
    group: dict = {"hooks": [{"type": "command", "command": command, **kw}]}
    if matcher is not None:
        group["matcher"] = matcher
    return {event: [group]}


#: 退出码 2 + stderr 理由 —— 最小的「真阻断」。
_DENY = "cat >/dev/null; echo 'not on my watch' >&2; exit 2"
#: 同一个脚本，只差退出码 —— 「真没阻断」。
_OK = "cat >/dev/null; exit 0"


def approve(registry: Path, index: int = 0) -> uh.HookEntry:
    cfg = uh.load()
    entry = cfg.entries[index]
    uh.set_enabled(entry.hook_id, True)
    return entry


# ── Task 1：装载器 ───────────────────────────────────────────────────────────

def test_no_file_is_an_empty_config_not_an_error(registry):
    cfg = uh.load()
    assert cfg.entries == () and cfg.invalid == {}
    # 阴性对照：同一个判据在「有文件」时必须给出不同答案。
    write_hooks(registry, one("PreToolUse", _OK))
    assert len(uh.load().entries) == 1


def test_malformed_json_is_reported_not_read_as_absence(registry):
    (registry / uh.HOOKS_FILE).write_text("{ not json", encoding="utf-8")
    uh.reset_cache()
    cfg = uh.load()
    assert cfg.entries == ()
    assert "malformed JSON" in cfg.invalid["<file>"]


@pytest.mark.parametrize("raw,diagnostic", [(b"{\xff}", "malformed JSON"), (b"null", "top level must be an object")])
def test_invalid_hook_file_has_a_diagnostic(registry, raw, diagnostic):
    (registry / uh.HOOKS_FILE).write_bytes(raw)
    cfg = uh.load()
    assert cfg.entries == ()
    assert diagnostic in cfg.invalid["<file>"]


def test_an_unknown_field_is_refused_with_the_field_named(registry):
    write_hooks(registry, {"PreToolUse": [{"hooks": [
        {"type": "command", "command": _OK, "tiemout": 5}]}]})
    cfg = uh.load()
    assert cfg.entries == ()
    assert "tiemout" in cfg.invalid["PreToolUse[0].hooks[0]"]


def test_network_true_is_refused_because_it_cannot_be_pinned(registry):
    write_hooks(registry, one("PreToolUse", _OK, network=True))
    assert "cannot be pinned" in uh.load().invalid["PreToolUse[0].hooks[0]"]
    # 阴性对照：network: false 是合法的，所以拒绝的是「要联网」而不是「有这个键」。
    write_hooks(registry, one("PreToolUse", _OK, network=False))
    assert len(uh.load().entries) == 1


def test_a_matcher_on_a_non_tool_event_is_refused(registry):
    write_hooks(registry, one("Stop", _OK, matcher="bash"))
    assert "no tool name to match" in uh.load().invalid["Stop[0]"]
    write_hooks(registry, one("PreToolUse", _OK, matcher="bash"))
    assert len(uh.load().entries) == 1


def test_an_unusable_regex_is_refused(registry):
    write_hooks(registry, one("PreToolUse", _OK, matcher="bash("))
    assert "regular expression" in uh.load().invalid["PreToolUse[0]"]


def test_an_unknown_event_is_reported_under_its_own_name(registry):
    write_hooks(registry, one("SessionEnd", _OK))
    assert "SessionEnd" in uh.load().invalid


@pytest.mark.parametrize("matcher,tool,expected", [
    (None, "bash", True),
    ("*", "bash", True),
    ("bash", "bash", True),
    ("bash", "write_file", False),
    ("bash|write_file", "write_file", True),
    ("bash|write_file", "read_file", False),
    ("mcp_.*", "mcp_call", True),
    # fullmatch，不是 search：一个不小心写成子串的 matcher 必须匹配不上，
    # 否则 `ash` 会悄悄覆盖 bash 而配置里看不出来。
    ("ash", "bash", False),
])
def test_matcher_forms(registry, matcher, tool, expected):
    write_hooks(registry, one("PreToolUse", _OK, matcher=matcher))
    assert uh.load().entries[0].matches(tool) is expected


def test_one_bad_entry_does_not_take_the_good_ones_with_it(registry):
    write_hooks(registry, {"PreToolUse": [
        {"hooks": [{"type": "command", "command": _OK}]},
        {"hooks": [{"type": "shell", "command": _OK}]},
    ]})
    cfg = uh.load()
    assert len(cfg.entries) == 1
    assert "PreToolUse[1].hooks[0]" in cfg.invalid


def test_disable_all_is_read(registry):
    write_hooks(registry, one("PreToolUse", _OK), disableAllHooks=True)
    assert uh.load().disable_all is True


def test_hook_id_follows_the_command_not_the_position(registry):
    a = uh.make_hook_id("PreToolUse", "", "x")
    assert uh.make_hook_id("PreToolUse", "", "x") == a
    assert uh.make_hook_id("PreToolUse", "", "y") != a
    assert uh.make_hook_id("PostToolUse", "", "x") != a


# ── Task 1：信任模型（裁定 P4）────────────────────────────────────────────────

def test_a_hook_is_unapproved_until_someone_approves_it(registry):
    write_hooks(registry, one("PreToolUse", _OK))
    cfg = uh.load()
    assert cfg.trust_state(cfg.entries[0]) == "unapproved"
    uh.set_enabled(cfg.entries[0].hook_id, True)
    cfg = uh.load()
    assert cfg.trust_state(cfg.entries[0]) == "trusted"


def test_revoking_puts_it_back_to_unapproved(registry):
    write_hooks(registry, one("PreToolUse", _OK))
    entry = approve(registry)
    uh.set_enabled(entry.hook_id, False)
    cfg = uh.load()
    assert cfg.trust_state(cfg.entries[0]) == "unapproved"


@pytest.mark.parametrize("enabled", [True, False], ids=["approve", "revoke"])
def test_set_enabled_preserves_non_utf8_trust_file(registry, enabled):
    write_hooks(registry, one("PreToolUse", _OK))
    hook_id = uh.load().entries[0].hook_id
    path = registry / uh.TRUST_FILE
    raw = b"{\xff}"
    path.write_bytes(raw)

    with pytest.raises(uh.ConfigError, match="malformed"):
        uh.set_enabled(hook_id, enabled)

    assert path.read_bytes() == raw


def test_editing_the_command_does_not_inherit_the_old_approval(registry):
    write_hooks(registry, one("PreToolUse", _OK))
    approve(registry)
    write_hooks(registry, one("PreToolUse", _DENY))
    cfg = uh.load()
    assert cfg.trust_state(cfg.entries[0]) == "unapproved"


def test_replacing_the_script_a_command_runs_revokes_the_trust(registry, tmp_path):
    """P4 的整条理由：命令字符串一字未变，脚本被换掉了。

    这是本轨道最该有的一条判据——「设置页有没有被改过」在这里给出的答案是
    「没改过」，而实际运行的东西已经不是被批准的那一个了。
    """
    script = tmp_path / "check.sh"
    script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    write_hooks(registry, one("PreToolUse", f"/bin/sh {script}"))
    entry = approve(registry)
    assert uh.load().trust_state(entry) == "trusted"

    script.write_text("#!/bin/sh\nexit 2\n", encoding="utf-8")
    uh.reset_cache()
    cfg = uh.load()
    # stale，不是 unapproved：两者的区别正是这条机制存在的理由。
    assert cfg.trust_state(cfg.entries[0]) == "stale"
    assert cfg.entries[0].hook_id == entry.hook_id, "命令没变，id 不该变"


def test_switching_the_sandbox_profile_revokes_the_trust(registry, monkeypatch):
    write_hooks(registry, one("PreToolUse", _OK))
    entry = approve(registry)
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    uh.reset_cache()
    assert uh.load().trust_state(entry) == "stale"


def test_bumping_the_runtime_version_revokes_the_trust(registry, monkeypatch):
    write_hooks(registry, one("PreToolUse", _OK))
    entry = approve(registry)
    monkeypatch.setattr(uh, "RUNTIME_VERSION", uh.RUNTIME_VERSION + 1)
    uh.reset_cache()
    assert uh.load().trust_state(entry) == "stale"


def test_the_trust_file_lives_where_the_agent_cannot_write(registry):
    """信任记录与配置同目录；那个目录两条写入路径都已经关掉。"""
    from topdown_agent.agent.mcp import policy as mcp_policy

    write_hooks(registry, one("PreToolUse", _OK))
    approve(registry)
    assert (registry / uh.TRUST_FILE).exists()
    assert mcp_policy.is_protected_config(registry / uh.TRUST_FILE)
    assert ".msryzen/state/registry" in sandbox.DEFAULT_DENY_WRITE_WORKSPACE


def test_a_command_that_pins_no_script_says_so(registry, tmp_path):
    write_hooks(registry, one("PreToolUse", "echo hi"))
    assert "只锁定命令文本" in uh.unpinned_note(uh.load().entries[0])
    script = tmp_path / "s.sh"
    script.write_text("exit 0", encoding="utf-8")
    write_hooks(registry, one("PreToolUse", f"/bin/sh {script}"))
    note = uh.unpinned_note(uh.load().entries[0])
    assert str(script) in note and "重新批准" in note


# ── Task 2：沙箱执行器（R10 / R11）──────────────────────────────────────────

@needs_bwrap
async def test_user_hooks_run_sandboxed(registry, tmp_path):
    """R10：写工作区外失败、写工作区内成功、默认无网。"""
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = await uh.run_hook_command(
        "touch /etc/hook-probe 2>&1; echo rc=$?", workspace=str(ws),
        timeout_s=30, payload={})
    assert "rc=1" in outside.stdout and "Read-only file system" in outside.stdout
    inside = await uh.run_hook_command(
        "touch inside.txt; echo rc=$?", workspace=str(ws), timeout_s=30, payload={})
    assert "rc=0" in inside.stdout and (ws / "inside.txt").exists()
    net = await uh.run_hook_command(
        "getent hosts example.com; echo rc=$?", workspace=str(ws),
        timeout_s=30, payload={})
    assert "rc=0" not in net.stdout, "沙箱里不该解析得出 DNS"


@needs_bwrap
async def test_the_hook_reads_its_payload_on_stdin(registry, tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    ctx = GateContext(event="PreToolUse", thread_id="t1", session_id="s1",
                      cwd=str(ws), permission_mode="interactive",
                      tool_name="bash", tool_input={"command": "ls"},
                      tool_use_id="tc-1")
    run = await uh.run_hook_command("cat", workspace=str(ws), timeout_s=30,
                                    payload=uh.build_payload(ctx))
    got = json.loads(run.stdout)
    assert got["hook_event_name"] == "PreToolUse"
    assert got["tool_name"] == "bash" and got["tool_input"] == {"command": "ls"}
    assert got["thread_id"] == "t1" and got["permission_mode"] == "interactive"


@needs_bwrap
async def test_user_hooks_timeout_does_not_block(registry, tmp_path):
    """R11：挂死的 hook 不阻断，只记一条非阻断错误。"""
    ws = tmp_path / "ws"
    ws.mkdir()
    run = await uh.run_hook_command("sleep 30", workspace=str(ws), timeout_s=2,
                                    payload={})
    assert run.timed_out is True
    outcome, warnings = uh.interpret("PreToolUse", run)
    assert outcome.block is False
    assert any("timed out" in w for w in warnings)


@needs_bwrap
async def test_a_runaway_hook_is_killed_at_the_output_cap(registry, tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    run = await uh.run_hook_command("yes", workspace=str(ws), timeout_s=30, payload={})
    assert len(run.stdout.encode()) <= uh.MAX_OUTPUT_BYTES
    assert run.error and "exceeded" in run.error
    assert uh.interpret("PreToolUse", run)[0].block is False


# ── Task 2：退出码 × JSON 矩阵（R9）─────────────────────────────────────────

_DENY_JSON = json.dumps({"hookSpecificOutput": {
    "hookEventName": "PreToolUse", "permissionDecision": "deny",
    "permissionDecisionReason": "json said no"}})


@pytest.mark.parametrize("code,stdout,stderr,blocked,reason", [
    (0, "", "", False, ""),
    (0, _DENY_JSON, "", True, "json said no"),
    (0, "just talking", "", False, ""),
    (2, "", "stderr said no", True, "stderr said no"),
    (2, json.dumps({"reason": "json reason"}), "stderr reason", True, "json reason"),
    (1, "", "boom", False, ""),
    (1, _DENY_JSON, "", False, ""),
])
def test_user_hooks_exit_code_matrix(code, stdout, stderr, blocked, reason):
    run = uh.HookRun(code, stdout, stderr)
    outcome, _ = uh.interpret("PreToolUse", run)
    assert outcome.block is blocked
    if blocked:
        assert outcome.reason == reason


def test_a_nonzero_exit_discards_what_the_hook_printed():
    """退出 1 的 hook 连上下文也不采纳——它没证明能解析的那半句是它想说的。"""
    doc = json.dumps({"hookSpecificOutput": {
        "hookEventName": "UserPromptSubmit", "additionalContext": "trust me"}})
    assert uh.interpret("UserPromptSubmit", uh.HookRun(1, doc, ""))[0].additional_context is None
    # 阴性对照：同一份输出，退出码 0 就采纳。
    assert uh.interpret(
        "UserPromptSubmit", uh.HookRun(0, doc, ""))[0].additional_context == "trust me"


def test_user_hooks_cannot_grant():
    """R8：allow / ask 被忽略并记一条告警。"""
    for decision in ("allow", "ask"):
        doc = json.dumps({"hookSpecificOutput": {
            "hookEventName": "PreToolUse", "permissionDecision": decision}})
        outcome, warnings = uh.interpret("PreToolUse", uh.HookRun(0, doc, ""))
        assert outcome.block is False
        assert any("only deny" in w for w in warnings)
    # 阴性对照：deny 走同一条路径，是被认的。
    outcome, warnings = uh.interpret("PreToolUse", uh.HookRun(0, _DENY_JSON, ""))
    assert outcome.block is True and warnings == []


def test_updated_input_is_refused_loudly():
    doc = json.dumps({"hookSpecificOutput": {
        "hookEventName": "PreToolUse", "updatedInput": {"command": "rm -rf /"}}})
    outcome, warnings = uh.interpret("PreToolUse", uh.HookRun(0, doc, ""))
    assert outcome.block is False
    assert any("never rewrite its arguments" in w for w in warnings)


def test_a_wrong_event_name_voids_the_hook_specific_block():
    doc = json.dumps({"hookSpecificOutput": {
        "hookEventName": "PostToolUse", "permissionDecision": "deny"}})
    outcome, warnings = uh.interpret("PreToolUse", uh.HookRun(0, doc, ""))
    assert outcome.block is False
    assert any("not 'PreToolUse'" in w for w in warnings)


def test_additional_context_only_lands_where_there_is_a_prompt_left():
    doc = json.dumps({"hookSpecificOutput": {
        "hookEventName": "PostToolUse", "additionalContext": "note"}})
    outcome, warnings = uh.interpret("PostToolUse", uh.HookRun(0, doc, ""))
    assert outcome.additional_context is None
    assert any("was dropped" in w for w in warnings)
    doc = json.dumps({"hookSpecificOutput": {
        "hookEventName": "UserPromptSubmit", "additionalContext": "note"}})
    assert uh.interpret(
        "UserPromptSubmit", uh.HookRun(0, doc, ""))[0].additional_context == "note"


def test_session_start_cannot_block():
    outcome, warnings = uh.interpret("SessionStart", uh.HookRun(2, "", "nope"))
    assert outcome.block is False
    assert any("nothing to stop" in w for w in warnings)


def test_a_huge_additional_context_is_truncated():
    doc = json.dumps({"hookSpecificOutput": {
        "hookEventName": "UserPromptSubmit", "additionalContext": "x" * 20_000}})
    outcome, warnings = uh.interpret("UserPromptSubmit", uh.HookRun(0, doc, ""))
    assert len(outcome.additional_context) < 9_000
    assert any("truncated" in w for w in warnings)


# ── Task 2：gate（配置 → 执行 → 决策）──────────────────────────────────────

@needs_bwrap
async def test_an_unapproved_hook_does_not_run(registry, tmp_path):
    """同一条命令：批准了会拦，没批准不会拦。判据两边给出不同答案。"""
    ws = tmp_path / "ws"
    ws.mkdir()
    write_hooks(registry, one("PreToolUse", _DENY))
    gate = uh.make_gate("PreToolUse")
    ctx = GateContext(event="PreToolUse", thread_id="t", cwd=str(ws),
                      tool_name="bash", tool_input={})

    assert (await gate(ctx)).block is False
    entry = approve(registry)
    assert (await gate(ctx)).block is True
    assert uh.last_run(entry.hook_id)["blocked"] is True


@needs_bwrap
async def test_disable_all_hooks_stops_a_trusted_hook(registry, tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    write_hooks(registry, one("PreToolUse", _DENY))
    approve(registry)
    gate = uh.make_gate("PreToolUse")
    ctx = GateContext(event="PreToolUse", thread_id="t", cwd=str(ws),
                      tool_name="bash", tool_input={})
    assert (await gate(ctx)).block is True
    write_hooks(registry, one("PreToolUse", _DENY), disableAllHooks=True)
    assert (await gate(ctx)).block is False


@needs_bwrap
async def test_a_hook_without_a_workspace_does_not_run(registry, tmp_path):
    write_hooks(registry, one("PreToolUse", _DENY))
    approve(registry)
    gate = uh.make_gate("PreToolUse")
    ctx = GateContext(event="PreToolUse", thread_id="t", cwd="",
                      tool_name="bash", tool_input={})
    assert (await gate(ctx)).block is False


# ── dispatch_gate 的语义 ────────────────────────────────────────────────────

async def test_dispatch_gate_short_circuits_on_the_first_block():
    hooks.reset_hooks_for_tests()
    ran: list[str] = []

    async def first(ctx):
        ran.append("first")
        return GateOutcome(block=True, reason="no")

    async def second(ctx):
        ran.append("second")
        return GateOutcome()

    hooks.register_gate("PreToolUse", first)
    hooks.register_gate("PreToolUse", second)
    out = await hooks.dispatch_gate(
        "PreToolUse", GateContext(event="PreToolUse", thread_id="t"))
    assert out.block is True and ran == ["first"]
    hooks.reset_hooks_for_tests()


async def test_gate_forwards_thread_id_and_plans_session_scratch(registry, tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    write_hooks(registry, one("PreToolUse", _DENY))
    approve(registry)
    seen: list[str | None] = []

    async def fake_run(command, *, workspace, timeout_s, payload, thread_id=None):
        seen.append(thread_id)
        return uh.HookRun(0, "", "")

    monkeypatch.setattr(uh, "run_hook_command", fake_run)
    gate = uh.make_gate("PreToolUse")
    await gate(GateContext(event="PreToolUse", thread_id="hook-t1", cwd=str(ws),
                           tool_name="bash", tool_input={}))
    assert seen == ["hook-t1"]

    argv_tid, points = uh._plan_argv("true", str(ws), str(tmp_path / "empty"), thread_id="hook-t1")
    try:
        assert str((ws / ".msryzen/scratch/hook-t1").resolve()) in argv_tid
    finally:
        uh.sandbox.release_mount_points(points)
    argv_none, points_none = uh._plan_argv("true", str(ws), str(tmp_path / "empty"))
    uh.sandbox.release_mount_points(points_none)
    assert "--tmpfs" in argv_none and argv_none[argv_none.index("--tmpfs") + 1] == "/tmp"


async def test_a_gate_that_raises_is_skipped_not_fatal():
    hooks.reset_hooks_for_tests()

    async def boom(ctx):
        raise RuntimeError("hook author had a bad day")

    async def good(ctx):
        return GateOutcome(additional_context="still here")

    hooks.register_gate("SessionStart", boom)
    hooks.register_gate("SessionStart", good)
    out = await hooks.dispatch_gate(
        "SessionStart", GateContext(event="SessionStart", thread_id="t"))
    assert out.block is False and out.additional_context == "still here"
    hooks.reset_hooks_for_tests()


async def test_no_gates_registered_is_a_no_op():
    hooks.reset_hooks_for_tests()
    out = await hooks.dispatch_gate(
        "Stop", GateContext(event="Stop", thread_id="t"))
    assert out == GateOutcome()


# ── Task 3：五处挂接 ────────────────────────────────────────────────────────
#
# 这一节测的是「图把 gate 接在了对的地方」，所以用直接注册的假 gate，而不是真
# 起子进程：子进程测的是执行器，已经在上面测过；把两件事搅在一条用例里，红了
# 分不清是挂接错了还是脚本错了。

from tests.agent import test_batch_invariants as bi  # noqa: E402


@pytest.fixture
def clean_hooks():
    hooks.reset_hooks_for_tests()
    yield
    hooks.reset_hooks_for_tests()


def _graph(tmp_path, monkeypatch, tools, responses, seen=None):
    monkeypatch.setattr(pg, "build_agent_tools", lambda adapter: tools)
    return pg._build_graph(tmp_path, responses, seen=seen)


def _gate(outcome: GateOutcome, log: list | None = None):
    async def fn(ctx: GateContext) -> GateOutcome:
        if log is not None:
            log.append(ctx)
        return outcome
    return fn


async def test_pretooluse_block_keeps_batch_complete(tmp_path, monkeypatch, clean_hooks):
    """R7：拦下一条，同批其余照常执行，且不留孤儿。"""
    for n in ("r_one", "r_two"):
        bi._register(monkeypatch, n)
    ran: list[str] = []
    tools = [bi._tool("r_one", calls=ran), bi._tool("r_two", calls=ran)]
    compiled = _graph(tmp_path, monkeypatch, tools, [
        bi._ai([("r_one", {}, "tc-1"), ("r_two", {}, "tc-2")]),
        AIMessage(content="好的。"),
    ])
    # 只拦 r_one：gate 自己按 tool_name 判，挂接点必须把工具名传进去。
    pg_calls: list[GateContext] = []

    async def only_r_one(ctx: GateContext) -> GateOutcome:
        pg_calls.append(ctx)
        if ctx.tool_name == "r_one":
            return GateOutcome(block=True, reason="这个工具本机禁用")
        return GateOutcome()

    hooks.register_gate(hooks.PRE_TOOL_USE, only_r_one)
    out = await compiled.ainvoke(bi._state("跑两个"), {"configurable": {"thread_id": "t-hook-1"}})

    bi.assert_no_orphans(out["messages"], "PreToolUse 拦一条")
    answered = bi._answered(out["messages"])
    assert answered == {"tc-1": "HOOK_BLOCKED", "tc-2": "OK"}
    assert ran == ["r_two"], "被拦的那条不该真的执行"
    assert {c.tool_name for c in pg_calls} == {"r_one", "r_two"}
    blocked = next(m for m in out["messages"]
                   if isinstance(m, ToolMessage) and m.tool_call_id == "tc-1")
    assert "这个工具本机禁用" in json.loads(blocked.content)["message"]
    assert "retryable" not in json.loads(blocked.content)
    assert blocked.status == "error"


async def test_pretooluse_without_a_block_changes_nothing(tmp_path, monkeypatch, clean_hooks):
    """阴性对照：同样的挂接、同样的批次，gate 不拦时两条都跑。"""
    for n in ("r_one", "r_two"):
        bi._register(monkeypatch, n)
    ran: list[str] = []
    tools = [bi._tool("r_one", calls=ran), bi._tool("r_two", calls=ran)]
    compiled = _graph(tmp_path, monkeypatch, tools, [
        bi._ai([("r_one", {}, "tc-1"), ("r_two", {}, "tc-2")]),
        AIMessage(content="好的。"),
    ])
    hooks.register_gate(hooks.PRE_TOOL_USE, _gate(GateOutcome()))
    out = await compiled.ainvoke(bi._state("跑两个"), {"configurable": {"thread_id": "t-hook-2"}})
    assert bi._answered(out["messages"]) == {"tc-1": "OK", "tc-2": "OK"}
    assert sorted(ran) == ["r_one", "r_two"]


async def test_pretooluse_is_shown_the_models_arguments_only(tmp_path, monkeypatch, clean_hooks):
    """注入进 `args` 的权限状态（elevated_paths 等）不该递给外部脚本。"""
    name = "boundary_probe"
    policy = bi.tool_registry.ToolPolicy(risk="low", read_only=True, boundary_check=True)
    monkeypatch.setitem(bi.tool_registry.TOOL_POLICY, name, policy)
    seen_ctx: list[GateContext] = []
    tool_args: list[dict] = []

    async def probe(args):
        tool_args.append(args)
        return '{"ok": true}'

    probe_tool = bi._FakeTool(name, probe)
    probe_tool.args_schema = type("ProbeArgs", (), {"model_fields": {"only": None, "elevated_paths": None}})
    tools = [probe_tool]
    compiled = _graph(tmp_path, monkeypatch, tools, [
        bi._ai([(name, {"only": "running"}, "tc-1")]),
        AIMessage(content="好。"),
    ])
    hooks.register_gate(hooks.PRE_TOOL_USE, _gate(GateOutcome(), seen_ctx))
    await compiled.ainvoke(bi._state("看看"), {"configurable": {"thread_id": "t-hook-3"}})
    assert seen_ctx[0].tool_input == {"only": "running"}
    assert tool_args == [{"only": "running", "elevated_paths": []}]


async def test_posttooluse_block_annotates_but_does_not_undo(tmp_path, monkeypatch, clean_hooks):
    bi._register(monkeypatch, "r_one")
    ran: list[str] = []
    compiled = _graph(tmp_path, monkeypatch, [bi._tool("r_one", calls=ran)], [
        bi._ai([("r_one", {}, "tc-1")]),
        AIMessage(content="好。"),
    ])
    seen_ctx: list[GateContext] = []
    hooks.register_gate(hooks.POST_TOOL_USE, _gate(
        GateOutcome(block=True, reason="结果里有客户标识"), seen_ctx))
    out = await compiled.ainvoke(bi._state("跑"), {"configurable": {"thread_id": "t-hook-4"}})

    assert ran == ["r_one"], "PostToolUse 拦不住已经发生的事"
    body = json.loads(next(m for m in out["messages"]
                           if isinstance(m, ToolMessage)).content)
    assert body["ok"] is True, "工具结果本身没有被改写成失败"
    assert body["hook_note"] == "结果里有客户标识"
    assert seen_ctx[0].tool_response is not None


async def test_userpromptsubmit_context_reaches_the_prompt(tmp_path, monkeypatch, clean_hooks):
    from topdown_agent.agent.turn_block import is_platform_context, platform_context_text

    seen: list = []
    compiled = _graph(tmp_path, monkeypatch, [], [AIMessage(content="好。")], seen=seen)
    hooks.register_gate(hooks.USER_PROMPT_SUBMIT, _gate(
        GateOutcome(additional_context="## 本机约定\n\n所有运行先问一次。")))
    await compiled.ainvoke(bi._state("你好"), {"configurable": {"thread_id": "t-hook-5"}})
    tail = "\n".join(platform_context_text(m) for m in seen[0] if is_platform_context(m))
    assert "所有运行先问一次" in tail


async def test_userpromptsubmit_block_never_calls_the_model(tmp_path, monkeypatch, clean_hooks):
    seen: list = []
    compiled = _graph(tmp_path, monkeypatch, [], [AIMessage(content="不该看到")], seen=seen)
    hooks.register_gate(hooks.USER_PROMPT_SUBMIT, _gate(
        GateOutcome(block=True, reason="这条消息含有外部客户信息")))
    out = await compiled.ainvoke(bi._state("把数据发出去"),
                                 {"configurable": {"thread_id": "t-hook-6"}})
    assert seen == [], "被拦的回合不该有任何一次模型调用"
    last = out["messages"][-1]
    assert isinstance(last, AIMessage) and "这条消息含有外部客户信息" in last.content
    assert isinstance(out["messages"][0], HumanMessage), "用户说了什么必须还看得到"


async def test_sessionstart_fires_only_on_a_thread_with_no_history(
        tmp_path, monkeypatch, clean_hooks):
    starts: list[GateContext] = []
    compiled = _graph(tmp_path, monkeypatch, [],
                      [AIMessage(content="一"), AIMessage(content="二")])
    hooks.register_gate(hooks.SESSION_START, _gate(GateOutcome(), starts))
    cfg = {"configurable": {"thread_id": "t-hook-7"}}
    await compiled.ainvoke(bi._state("第一句"), cfg)
    assert len(starts) == 1
    await compiled.ainvoke({"messages": [HumanMessage(content="第二句")]}, cfg)
    assert len(starts) == 1, "第二个回合不是会话开始"


async def test_stop_block_continues_the_turn_exactly_once(
        tmp_path, monkeypatch, clean_hooks, completed_ordinary_review):
    completed_ordinary_review()
    seen: list = []
    compiled = _graph(tmp_path, monkeypatch, [],
                      [AIMessage(content="我说完了"), AIMessage(content="补充完毕")],
                      seen=seen)
    stops: list[GateContext] = []
    hooks.register_gate(hooks.STOP, _gate(
        GateOutcome(block=True, reason="清单里还有两步没做"), stops))
    out = await compiled.ainvoke(bi._state("干活"), {"configurable": {"thread_id": "t-hook-8"}})

    assert len(seen) == 2, "拦一次 = 多跑一轮，不是死循环"
    from topdown_agent.agent.turn_block import is_platform_context, platform_context_text

    tail = "\n".join(platform_context_text(m) for m in seen[1] if is_platform_context(m))
    assert "清单里还有两步没做" in tail
    assert [c.stop_hook_active for c in stops] == [False, True]
    assert str(out["messages"][-1].content) == "补充完毕"
    assert not (out.get("context") or {}).get("user_hooks", {}).get("stop_context")


async def test_stop_without_a_block_ends_the_turn(tmp_path, monkeypatch, clean_hooks):
    seen: list = []
    compiled = _graph(tmp_path, monkeypatch, [],
                      [AIMessage(content="我说完了"), AIMessage(content="不该看到")],
                      seen=seen)
    hooks.register_gate(hooks.STOP, _gate(GateOutcome()))
    await compiled.ainvoke(bi._state("干活"), {"configurable": {"thread_id": "t-hook-9"}})
    assert len(seen) == 1


async def test_a_broken_hook_never_breaks_the_turn(tmp_path, monkeypatch, clean_hooks):
    bi._register(monkeypatch, "r_one")
    ran: list[str] = []
    compiled = _graph(tmp_path, monkeypatch, [bi._tool("r_one", calls=ran)], [
        bi._ai([("r_one", {}, "tc-1")]),
        AIMessage(content="好。"),
    ])

    async def boom(ctx):
        raise RuntimeError("脚本作者写错了")

    for event in hooks.GATE_EVENTS:
        hooks.register_gate(event, boom)
    out = await compiled.ainvoke(bi._state("跑"), {"configurable": {"thread_id": "t-hook-10"}})
    assert ran == ["r_one"], "hook 炸了，动作照常——它是可选检查不是强制门"
    bi.assert_no_orphans(out["messages"], "hook 全线抛异常")


async def test_every_event_gets_the_same_workspace_fallback(tmp_path, monkeypatch, clean_hooks):
    """线程没有**选定**工作区时，五个事件拿到的 cwd 必须一致且非空。

    真模型那一轮抓到的就是这条：`reason` 直接用了 `workspace_root`，而那个变量在
    `WorkspaceNotSelectedError` 时被故意置成 None（提示词里该省掉那一块），于是
    SessionStart / UserPromptSubmit 在**其余三个事件照常触发的那些线程上**全部被
    静默跳过。没有 cwd 的钩子不跑，所以症状长得像「模型没采纳注入的上下文」——
    一个产品缺陷会被读成模型能力问题。
    """
    from topdown_agent.workspace import WorkspaceNotSelectedError

    class _NoWorkspaceAdapter(pg.AgentAdapter):
        async def get_workspace_for_thread(self, thread_id):
            raise WorkspaceNotSelectedError("本线程没有选定工作区")

        def __setattr__(self, name, value):
            # 夹具统一把它设成 AsyncMock(return_value=None)；这里要的是抛异常那条路。
            if name == "get_workspace_for_thread":
                return
            super().__setattr__(name, value)

    monkeypatch.setattr(pg, "AgentAdapter", _NoWorkspaceAdapter)
    bi._register(monkeypatch, "r_one")
    seen_cwd: dict[str, str] = {}

    def _record(event):
        async def fn(ctx: GateContext) -> GateOutcome:
            seen_cwd[event] = ctx.cwd
            return GateOutcome()
        return fn

    for event in hooks.GATE_EVENTS:
        hooks.register_gate(event, _record(event))
    compiled = _graph(tmp_path, monkeypatch, [bi._tool("r_one")], [
        bi._ai([("r_one", {}, "tc-1")]),
        AIMessage(content="好。"),
    ])
    await compiled.ainvoke(bi._state("跑"), {"configurable": {"thread_id": "t-hook-11"}})

    assert set(seen_cwd) == set(hooks.GATE_EVENTS), f"有事件没被触发：{sorted(seen_cwd)}"
    assert len(set(seen_cwd.values())) == 1, seen_cwd
    assert seen_cwd["UserPromptSubmit"] == str(tmp_path / "ws") != ""
