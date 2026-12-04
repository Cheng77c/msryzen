"""Tests for --opt=value and -o=value bash operand and write-target handling."""
from __future__ import annotations

import json
import shlex
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

import topdown_agent
from tests.helpers.state import make_job_store, seed_thread, state_env
from topdown_agent.agent import approval_tiers, bash_rules, bash_targets, permissions, subagent_allowances
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import task as task_mod
from topdown_agent.service import sandbox

_needs_parser = pytest.mark.skipif(
    not bash_rules._parser_available(),
    reason="requires tree_sitter and tree_sitter_bash",
)

PROBE = shlex.quote(
    str(Path(topdown_agent.__file__).resolve().parent / "skills" / "tool-integration" / "scripts" / "probe_tool.py")
)


def _state(mode: str = "auto", **extra: object) -> dict[str, Any]:
    base: dict[str, Any] = {
        "approval_mode": mode,
        "approved_categories": [],
        "elevated_paths": [],
    }
    base.update(extra)
    return base


def _setup_ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, unsandboxed: bool = False) -> tuple[Path, Path]:
    ws = tmp_path / "ws"
    outside = tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    (ws / "s.py").write_text("print('ok')\n", encoding="utf-8")
    (ws / "a.txt").write_text("a\n", encoding="utf-8")
    (ws / "b.txt").write_text("b\n", encoding="utf-8")
    (ws / "x.tar").write_text("tar\n", encoding="utf-8")
    (ws / "results").mkdir()
    (ws / "existing.txt").write_text("customer\n", encoding="utf-8")
    (ws / "existing_dir").mkdir()
    (ws / "existing_dir" / "a.txt").write_text("customer\n", encoding="utf-8")
    (ws / "link_to_outside").symlink_to(outside)
    (outside / "secret").write_text("secret\n", encoding="utf-8")
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: unsandboxed)
    if unsandboxed:
        monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    else:
        monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
    return ws, outside


class _BashArgs(BaseModel):
    commands: str = Field(...)


class _ScriptModel:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls: list[list[Any]] = []

    async def ainvoke(self, messages: list[Any], config: Any = None, **kwargs: Any) -> AIMessage:
        self.calls.append(list(messages))
        return self._responses.pop(0)


def _bash_sibling(calls: list[str]) -> list[BaseTool]:
    def _run(commands: str) -> str:
        calls.append(commands)
        return json.dumps({"ok": True})

    return [StructuredTool.from_function(func=_run, name="bash", description="bash", args_schema=_BashArgs)]


@_needs_parser
@pytest.mark.parametrize(("eq_cmd", "space_cmd", "expected_behavior"), [
    ("mkdir --program=/etc/passwd out", "mkdir --program /etc/passwd out", "ask"),
    ("mkdir --out=/tmp/x out", "mkdir --out /tmp/x out", "allow"),
    ("mkdir --in=~/secret out", "mkdir --in ~/secret out", "ask"),
    ("mkdir --cfg=../../outside.yaml out", "mkdir --cfg ../../outside.yaml out", "ask"),
    ("mkdir --db=./link_to_outside/x out", "mkdir --db ./link_to_outside/x out", "ask"),
    ("mkdir -o=/abs/x out", "mkdir -o /abs/x out", "ask"),
    ("mkdir --a=1 --b=/abs/x out", "mkdir --a 1 --b /abs/x out", "ask"),
    ("env X=1 mkdir --p=/abs out", "env X=1 mkdir --p /abs out", "ask"),
    ("echo hi | mkdir --p=/abs out", "echo hi | mkdir --p /abs out", "ask"),
    ("ls && mkdir --p=/abs out", "ls && mkdir --p /abs out", "ask"),
    ("touch --cfg=../../outside.yaml a.txt", "touch --cfg ../../outside.yaml a.txt", "ask"),
    ("tee --dir=/etc/passwd out.txt", "tee --dir /etc/passwd out.txt", "ask"),
    ("python3 s.py -o=/abs/x", "python3 s.py -o /abs/x", "ask"),
    ("python3 -c 'print(1)' --out=/etc/passwd", "python3 -c 'print(1)' --out /etc/passwd", "ask"),
    ("rm -f --dir=/etc/passwd", "rm -f --dir /etc/passwd", "deny"),
    ("rm -f --out=/tmp/x", "rm -f --out /tmp/x", "deny"),
    ("rm -f --in=~/secret", "rm -f --in ~/secret", "deny"),
    ("rm -f --cfg=../../outside.yaml", "rm -f --cfg ../../outside.yaml", "deny"),
    ("rm -f --db=./link_to_outside/x", "rm -f --db ./link_to_outside/x", "deny"),
    ("rm -f -o=/abs/x", "rm -f -o /abs/x", "deny"),
    ("chmod +x --reference=/etc/passwd a.txt", "chmod +x --reference /etc/passwd a.txt", "deny"),
    ("tar -xf x.tar --directory=/etc", "tar -xf x.tar -C /etc", "deny"),
    ("tar -cf=/etc/x.tar .", "tar -cf /etc/x.tar .", "deny"),
    ("sed -i --follow-symlinks=/etc/passwd a.txt", "sed -i --follow-symlinks /etc/passwd a.txt", "deny"),
    ("cp -t=/etc/passwd a.txt", "cp -t /etc/passwd a.txt", "deny"),
    ("mv -t=/etc/passwd a.txt", "mv -t /etc/passwd a.txt", "deny"),
    ("install -t=/etc/passwd a.txt", "install -t /etc/passwd a.txt", "deny"),
    ("ln -t=/etc/passwd a.txt", "ln -t /etc/passwd a.txt", "deny"),
    ("sort -o=/etc/passwd a.txt", "sort -o /etc/passwd a.txt", "deny"),
    ("sort -uo=/abs/x a.txt", "sort -u -o /abs/x a.txt", "deny"),
])
def test_main_agent_equals_operands_match_space_form(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, eq_cmd: str, space_cmd: str, expected_behavior: str,
) -> None:
    ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    eq_dec = permissions.decide("bash", {"commands": eq_cmd}, _state(), workspace_root=str(ws))
    sp_dec = permissions.decide("bash", {"commands": space_cmd}, _state(), workspace_root=str(ws))
    assert eq_dec.behavior == expected_behavior, (eq_cmd, eq_dec)
    assert eq_dec.behavior == sp_dec.behavior, (eq_cmd, space_cmd, eq_dec, sp_dec)
    if expected_behavior == "ask":
        assert "不在 workspace 内" in eq_dec.reason, (eq_cmd, eq_dec)


@_needs_parser
@pytest.mark.parametrize(("eq_cmd", "space_cmd"), [
    ("mkdir --out=/tmp/x out", "mkdir --out /tmp/x out"),
    ("python3 s.py -o=/tmp/x", "python3 s.py -o /tmp/x"),
    ("cp -t=/tmp/x a.txt", "cp -t /tmp/x a.txt"),
    ("sort -o=/tmp/x a.txt", "sort -o /tmp/x a.txt"),
])
def test_unsandboxed_equals_tmp_matches_space_ask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, eq_cmd: str, space_cmd: str,
) -> None:
    ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=True)
    eq_dec = permissions.decide("bash", {"commands": eq_cmd}, _state(), workspace_root=str(ws))
    sp_dec = permissions.decide("bash", {"commands": space_cmd}, _state(), workspace_root=str(ws))
    assert eq_dec.behavior == "ask" and eq_dec.category is None
    assert sp_dec.behavior == "ask"


@_needs_parser
@pytest.mark.parametrize("cmd", [
    'mkdir --program="/etc/passwd" out',
    "mkdir '--program=/etc/passwd' out",
    'mkdir --in="$HOME/secret" out',
    "env X=1 python3 s.py -o=/abs/x",
    "echo hi | rm -f -o=/abs/x",
    "ls && chmod +x --opt=/etc/passwd a.txt",
    "cp --reflink=/etc/passwd a.txt out.txt",
    "tee --output-error=/etc/passwd out.txt",
])
def test_quoted_env_pipeline_and_chain_equals_paths_do_not_allow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cmd: str,
) -> None:
    ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    dec = permissions.decide("bash", {"commands": cmd}, _state(), workspace_root=str(ws))
    assert dec.behavior != "allow", (cmd, dec)


@_needs_parser
def test_tar_short_f_equals_reports_create_outside(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    v = bash_rules.evaluate("tar -cf=/etc/x.tar .", workspace_root=str(ws))
    assert v.decision == "deny"
    assert v.commands[0].reason == bash_rules.ARCHIVE_CREATE_OUTSIDE


@_needs_parser
def test_short_equals_targets_and_overwrite_in_bash_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    assert bash_targets.write_targets("sort -o=/abs/x a.txt", ws) == (Path("/abs/x"), ws / "=/abs/x")
    assert bash_targets.write_targets("cp -t=/abs/x a.txt", ws) == (Path("/abs/x/a.txt"), ws / "=/abs/x/a.txt")
    assert bash_targets.write_targets("mv -t=/abs/x a.txt", ws) == (Path("/abs/x/a.txt"), ws / "=/abs/x/a.txt")
    assert bash_targets.write_targets("install -t=/abs/x a.txt", ws) == (Path("/abs/x/a.txt"), ws / "=/abs/x/a.txt")
    assert bash_targets.write_targets("ln -t=/abs/x a.txt", ws) == (Path("/abs/x/a.txt"), ws / "=/abs/x/a.txt")
    assert bash_targets.write_targets("sort -o=results/a=b.tsv a.txt", ws) == (
        ws / "results/a=b.tsv", ws / "=results/a=b.tsv",
    )
    assert bash_targets.write_targets("install -m 644 -t=results a.txt", ws) == (
        ws / "results/a.txt", ws / "=results/a.txt",
    )

    sort_ow = permissions.decide("bash", {"commands": "sort -o=existing.txt a.txt"}, _state(), workspace_root=str(ws))
    cp_ow = permissions.decide("bash", {"commands": "cp -t=existing_dir a.txt"}, _state(), workspace_root=str(ws))
    assert sort_ow.behavior == "ask" and sort_ow.code == "bash_overwrite"
    assert cp_ow.behavior == "ask" and cp_ow.code == "bash_overwrite"


@_needs_parser
@pytest.mark.parametrize("cmd", [
    "mkdir --threads=4 --format=json --name=foo --out=results/x.tsv --url=https://example.org/x --name=a=b",
    "mkdir --opt= out",
    "mkdir --opt==/etc/passwd out",
    "rm -- --opt=/etc/passwd",
    "python3 s.py --threads=4 --format=json --name=foo --out=results/x.tsv --url=https://example.org/x --name=a=b",
    "python3 s.py -n=4 --out=results/a=b.tsv --url=https://example.org/x",
    "sort --parallel=4 -o=results/x.tsv a.txt",
    "install -m=644 -t=results a.txt",
    "cp -t=results a.txt",
    "cp --reflink=auto a.txt out.txt",
    "tee --output-error=warn out.txt",
])
def test_non_path_workspace_and_url_equals_values_stay_allowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cmd: str,
) -> None:
    ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    dec = permissions.decide("bash", {"commands": cmd}, _state(), workspace_root=str(ws))
    if cmd.startswith("rm "):
        assert dec.behavior == "ask" and "不在 workspace 内" not in dec.reason
    else:
        assert dec.behavior == "allow", (cmd, dec)


@_needs_parser
@pytest.mark.asyncio
async def test_subagent_keeps_strict_equals_refusals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
        await seed_thread(store, "t-sub-eq", ws)
        monkeypatch.setattr(sandbox, "DEPLOYMENT_ROOT", "/app")

        allowed_cmd = f"python3 {PROBE} --program=/opt/openms3/bin/FileInfo --name=demo-tool"
        blocked_ask = [
            f"python3 {PROBE} -o=/abs/x",
            f"python3 {PROBE} --out-dir=/etc/evil",
            f"python3 {PROBE} --program=~/.ssh/id_rsa",
            f"python3 {PROBE} --program=/app/topdown_agent/agent/graph.py",
            "python3 s.py --program=/etc/passwd",
            "python3 s.py -o=/abs/x",
            "mkdir --out=/etc/passwd out",
            "mkdir -o=/abs/x out",
        ]
        blocked_deny = [
            "rm --dir=/etc/passwd",
            "chmod --reference=/etc/passwd a.txt",
            "cp -t=/etc/passwd a.txt",
            "sort -o=/etc/passwd a.txt",
        ]
        all_cmds = [allowed_cmd, *blocked_ask, *blocked_deny]
        calls: list[str] = []
        responses = [
            AIMessage(content="", tool_calls=[{"id": f"c{i}", "name": "bash", "args": {"commands": cmd}}])
            for i, cmd in enumerate(all_cmds)
        ] + [AIMessage(content="", tool_calls=[
            {"id": "sub", "name": "submit_result", "args": {"status": "needs_parent", "note": "checked"}},
        ])]
        model = _ScriptModel(responses)
        monkeypatch.setattr(task_mod, "_bound_model", lambda _t: model)
        task_tool = task_mod.build_task_tools(AgentAdapter(MagicMock(), None, ws), _bash_sibling(calls))[0]
        cfg = {"configurable": {"workspace_root": str(ws), "thread_id": "t-sub-eq"}}

        res = json.loads(await task_tool.ainvoke(
            {"instruction": "integrate", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config=cfg,
        ))
        assert res["ok"] is True
        assert calls == [allowed_cmd]
        msgs = {m.tool_call_id: json.loads(m.content) for m in model.calls[-1] if getattr(m, "type", "") == "tool"}
        for idx in range(1, 1 + len(blocked_ask)):
            assert msgs[f"c{idx}"]["error_code"] == "TOOL_NEEDS_APPROVAL", (all_cmds[idx], msgs[f"c{idx}"])
        for idx in range(1 + len(blocked_ask), len(all_cmds)):
            assert msgs[f"c{idx}"]["error_code"] == "PERMISSION_DENIED", (all_cmds[idx], msgs[f"c{idx}"])

        inv_calls: list[str] = []
        inv_model = _ScriptModel([
            AIMessage(content="", tool_calls=[
                {"id": "inv0", "name": "bash", "args": {"commands": "mkdir --p=/etc/passwd out"}},
            ]),
            AIMessage(content="refused"),
        ])
        monkeypatch.setattr(task_mod, "_bound_model", lambda _t: inv_model)
        inv_tool = task_mod.build_task_tools(AgentAdapter(MagicMock(), None, ws), _bash_sibling(inv_calls))[0]
        await inv_tool.ainvoke({"instruction": "check", "profile": "investigate"}, config=cfg)
        assert inv_calls == []
        inv_msgs = {
            m.tool_call_id: json.loads(m.content) for m in inv_model.calls[-1] if getattr(m, "type", "") == "tool"
        }
        assert inv_msgs["inv0"]["error_code"] == "APPROVAL_REQUIRED_IN_SUBAGENT"
    finally:
        await store.close()


@_needs_parser
@pytest.mark.parametrize("cmd", [
    "python3 s.py --opt={a,/etc/passwd}",
    r"python3 s.py --opt=\/etc\/passwd",
    "python3 s.py --opt=`echo /etc/passwd`",
    f"python3 {PROBE} --out-dir={{/etc/evil,a}}",
    rf"python3 {PROBE} --out-dir=\/etc\/evil",
    f"python3 {PROBE} --out-dir=`echo /etc/evil`",
    "python3 s.py --glob=*.py",
    "python3 s.py --url=https://example.org/x?a=1",
    "python3 s.py --opt=a~/b",
    "python3 s.py --opt=sub/[a]",
    "python3 s.py -o={a,/etc/passwd}",
    "python3 -c 'print(1)' --opt={a,/etc/passwd}",
    "mkdir --opt={a,/etc/passwd} out",
    r"mkdir --opt=\/etc\/passwd out",
    "mkdir --opt=`echo /etc/passwd` out",
    "mkdir --opt=a~/b out",
    "mkdir --opt=link_to_outs?de/secret out",
    "cp --backup=a~/b a.txt out.txt",
])
def test_main_agent_shell_expansion_and_escape_equals_stay_gated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cmd: str,
) -> None:
    ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    dec = permissions.decide("bash", {"commands": cmd}, _state(), workspace_root=str(ws))
    assert dec.behavior != "allow", (cmd, dec)


@_needs_parser
def test_baseline_subagent_allowances_blocks_four_expansion_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirm pre-fix eecfe0403 baseline (subagent_allowances) already flagged all 4 cases."""
    ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    for cmd in [
        "python3 s.py --opt={a,/etc/passwd}",
        r"python3 s.py --opt=\/etc\/passwd",
        "python3 s.py --opt=`echo /etc/passwd`",
        f"python3 {PROBE} --out-dir={{/etc/evil,a}}",
    ]:
        argv = bash_rules._parse(cmd).argvs[0][0]
        where = subagent_allowances.classify_workspace_operands(
            "interpreter-script", argv, (str(ws), None, bash_rules._where),
            tier4_inbounds_fn=approval_tiers._is_tier4_inbounds,
            inline_flags=approval_tiers.INLINE_CODE_FLAGS, unsandboxed=False,
        )
        assert any(loc == "out" for _op, loc in where), (cmd, where)
        dec = permissions.decide("bash", {"commands": cmd}, _state(), workspace_root=str(ws))
        assert dec.behavior == "ask", (cmd, dec)


@_needs_parser
@pytest.mark.asyncio
async def test_subagent_blocks_shell_expansion_and_new_path_forms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
        await seed_thread(store, "t-sub-d1081", ws)
        blocked_cmds = [
            "python3 s.py --opt={a,/etc/passwd}",
            r"python3 s.py --opt=\/etc\/passwd",
            "python3 s.py --opt=`echo /etc/passwd`",
            f"python3 {PROBE} --out-dir={{/etc/evil,a}}",
            rf"python3 {PROBE} --out-dir=\/etc\/evil",
            f"python3 {PROBE} --out-dir=`echo /etc/evil`",
            "python3 s.py -o/etc/passwd",
            "python3 s.py -=/etc/passwd",
            "python3 s.py --opt=file:///etc/passwd",
            "python3 s.py --opt=@/etc/passwd",
            f"python3 {PROBE} -o/etc/evil",
            f"python3 {PROBE} --out-dir=file:///etc/evil",
            f"python3 {PROBE} --out-dir=@/etc/evil",
        ]
        calls: list[str] = []
        responses = [
            AIMessage(content="", tool_calls=[{"id": f"d{i}", "name": "bash", "args": {"commands": cmd}}])
            for i, cmd in enumerate(blocked_cmds)
        ] + [AIMessage(content="", tool_calls=[
            {"id": "sub", "name": "submit_result", "args": {"status": "needs_parent", "note": "done"}},
        ])]
        model = _ScriptModel(responses)
        monkeypatch.setattr(task_mod, "_bound_model", lambda _t: model)
        task_tool = task_mod.build_task_tools(AgentAdapter(MagicMock(), None, ws), _bash_sibling(calls))[0]
        cfg = {"configurable": {"workspace_root": str(ws), "thread_id": "t-sub-d1081"}}
        res = json.loads(await task_tool.ainvoke(
            {"instruction": "integrate", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config=cfg,
        ))
        assert res["ok"] is True
        assert calls == []
        msgs = {m.tool_call_id: json.loads(m.content) for m in model.calls[-1] if getattr(m, "type", "") == "tool"}
        for i, cmd in enumerate(blocked_cmds):
            assert msgs[f"d{i}"]["error_code"] == "TOOL_NEEDS_APPROVAL", (cmd, msgs[f"d{i}"])
    finally:
        await store.close()


@_needs_parser
@pytest.mark.parametrize(("cmd", "space_cmd", "expected_behavior"), [
    ("python3 s.py -o/etc/passwd", "python3 s.py -o /etc/passwd", "ask"),
    ("mkdir -o/etc/passwd out", "mkdir -o /etc/passwd out", "ask"),
    ("rm -f -o/etc/passwd", "rm -f -o /etc/passwd", "deny"),
    ("tar -cf/etc/x.tar .", "tar -cf /etc/x.tar .", "deny"),
    ("mkdir -=/etc/passwd out", "mkdir /etc/passwd out", "ask"),
    ("mkdir --=/etc/passwd out", "mkdir /etc/passwd out", "ask"),
    ("python3 s.py -=/etc/passwd", "python3 s.py /etc/passwd", "ask"),
    ("python3 s.py --=/etc/passwd", "python3 s.py /etc/passwd", "ask"),
    ("rm -f -=/etc/passwd", "rm -f /etc/passwd", "deny"),
    ("mkdir --opt=file:///etc/passwd out", "mkdir --opt /etc/passwd out", "ask"),
    ("mkdir --opt file:///etc/passwd out", "mkdir --opt /etc/passwd out", "ask"),
    ("python3 s.py --opt=file:///etc/passwd", "python3 s.py --opt /etc/passwd", "ask"),
    ("python3 s.py --opt file:///etc/passwd", "python3 s.py --opt /etc/passwd", "ask"),
    ("rm -f --dir=file:///etc/passwd", "rm -f --dir /etc/passwd", "deny"),
    ("mkdir --opt=@/etc/passwd out", "mkdir --opt /etc/passwd out", "ask"),
    ("mkdir --opt @/etc/passwd out", "mkdir --opt /etc/passwd out", "ask"),
    ("python3 s.py --opt=@/etc/passwd", "python3 s.py --opt /etc/passwd", "ask"),
    ("python3 s.py --opt @/etc/passwd", "python3 s.py --opt /etc/passwd", "ask"),
    ("rm -f --dir=@/etc/passwd", "rm -f --dir /etc/passwd", "deny"),
    ("python3 s.py -o./link_to_outside/x", "python3 s.py -o ./link_to_outside/x", "ask"),
    ("python3 s.py -o~/secret", "python3 s.py -o ~/secret", "ask"),
    ("python3 s.py -o../../outside.yaml", "python3 s.py -o ../../outside.yaml", "ask"),
    ("mkdir --opt=file:///tmp/x out", "mkdir --opt /tmp/x out", "allow"),
    ("mkdir --opt=@results/x.tsv out", "mkdir --opt results/x.tsv out", "allow"),
    ("mkdir --email=user@example.com --opt=@foo out", "mkdir --email user@example.com --opt foo out", "allow"),
    ("python3 s.py -o./results/x.tsv", "python3 s.py -o ./results/x.tsv", "allow"),
    ("python3 s.py -o=results/a=b.tsv", "python3 s.py -o results/a=b.tsv", "allow"),
    ("sed -i -es/a/b/ a.txt", "sed -i -e s/a/b/ a.txt", "ask"),
])
def test_attached_short_empty_head_and_file_ref_match_space_form(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cmd: str, space_cmd: str, expected_behavior: str,
) -> None:
    ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    got = permissions.decide("bash", {"commands": cmd}, _state(), workspace_root=str(ws))
    want = permissions.decide("bash", {"commands": space_cmd}, _state(), workspace_root=str(ws))
    assert got.behavior == expected_behavior, (cmd, got)
    assert got.behavior == want.behavior, (cmd, space_cmd, got, want)


@_needs_parser
def test_tar_short_attached_f_reports_create_outside(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    v = bash_rules.evaluate("tar -cf/etc/x.tar .", workspace_root=str(ws))
    assert v.decision == "deny"
    assert v.commands[0].reason == bash_rules.ARCHIVE_CREATE_OUTSIDE
    v_extract = bash_rules.evaluate("tar -xf/tmp/create.tar", workspace_root=str(ws))
    assert v_extract.decision == "deny"
    assert v_extract.commands[0].reason == bash_rules.ARCHIVE_EXTRACT_OUTSIDE


@_needs_parser
def test_tmp_workspace_symlink_escape_not_allowed_via_interp_loc(monkeypatch: pytest.MonkeyPatch) -> None:
    """When workspace lives under /tmp, symlink escape under ws must not be treated as sandbox /tmp."""
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="l2f4-ws-") as td:
        ws, _ = _setup_ws(Path(td), monkeypatch, unsandboxed=False)
        escape = f"{ws}/link_to_outside/x"
        for cmd in [
            f"python3 s.py -o={escape}",
            f"python3 s.py --out={escape}",
            f"python3 s.py --out {escape}",
            f"python3 {PROBE} --out-dir={escape}",
        ]:
            dec = permissions.decide("bash", {"commands": cmd}, _state(), workspace_root=str(ws))
            assert dec.behavior == "ask", (cmd, dec)
        assert permissions.decide(
            "bash", {"commands": "python3 s.py --out=/tmp/sandbox_ok"}, _state(), workspace_root=str(ws),
        ).behavior == "allow"
        assert permissions.decide(
            "bash", {"commands": f"python3 s.py --out={ws}/results/ok"}, _state(), workspace_root=str(ws),
        ).behavior == "allow"


@_needs_parser
def test_strip_env_stops_at_first_non_option(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    (ws / "sub").mkdir()
    for env_cmd, plain_cmd in [
        ("env FOO=1 cp -u=x a.txt", "cp -u=x a.txt"),
        ("env -i FOO=1 cp -u=x a.txt", "cp -u=x a.txt"),
        ("env FOO=1 cp -u=all a.txt b.txt", "cp -u=all a.txt b.txt"),
        ("env FOO=1 cp -S=.bak a.txt b.txt", "cp -S=.bak a.txt b.txt"),
    ]:
        assert bash_targets.analyze_write_targets(env_cmd, ws) == bash_targets.analyze_write_targets(plain_cmd, ws)
        d_env = permissions.decide("bash", {"commands": env_cmd}, _state(), workspace_root=str(ws))
        d_plain = permissions.decide("bash", {"commands": plain_cmd}, _state(), workspace_root=str(ws))
        assert (d_env.behavior, d_env.code) == (d_plain.behavior, d_plain.code)
    assert bash_targets.write_targets("env -C ./sub -u=FOO cp a.txt b.txt", ws) == (ws / "sub" / "b.txt",)


@_needs_parser
def test_file_ref_evaluates_both_raw_and_unwrapped_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check both raw and unwrapped targets for `@` and `file://`, taking the stricter."""
    ws, outside = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    (ws / "@link").symlink_to(outside)
    (ws / "file:").symlink_to(outside)
    monkeypatch.setattr(sandbox, "DEPLOYMENT_ROOT", "/app")

    for cmd, space_cmd, expect in [
        ("mkdir @link/evil", "mkdir link_to_outside/evil", "ask"),
        ("rm -f @link/evil", "rm -f link_to_outside/evil", "deny"),
        ("mkdir --out=@link/evil out", "mkdir --out link_to_outside/evil out", "ask"),
        ("rm -f --dir=@link/evil", "rm -f --dir link_to_outside/evil", "deny"),
        ("python3 s.py -o@link/evil", "python3 s.py -o link_to_outside/evil", "ask"),
        ("mkdir file:///tmp/x out", "mkdir link_to_outside/x out", "ask"),
        (f"python3 {PROBE} --out-dir=@link/evil", f"python3 {PROBE} --out-dir link_to_outside/evil", "ask"),
        (f"python3 {PROBE} --program=@/app/topdown_agent/agent/graph.py",
         f"python3 {PROBE} --program /app/topdown_agent/agent/graph.py", "ask"),
        (f"python3 {PROBE} --program @/app/topdown_agent/agent/graph.py",
         f"python3 {PROBE} --program /app/topdown_agent/agent/graph.py", "ask"),
        (f"python3 {PROBE} --program=file:///root/.ssh/id_rsa",
         f"python3 {PROBE} --program /root/.ssh/id_rsa", "ask"),
        (f"python3 {PROBE} --program file:///root/.ssh/id_rsa",
         f"python3 {PROBE} --program /root/.ssh/id_rsa", "ask"),
    ]:
        got = permissions.decide("bash", {"commands": cmd}, _state(), workspace_root=str(ws))
        want = permissions.decide("bash", {"commands": space_cmd}, _state(), workspace_root=str(ws))
        assert got.behavior == expect and got.behavior == want.behavior, (cmd, got, want)


@_needs_parser
@pytest.mark.parametrize(("cmd", "space_cmd", "expected_behavior"), [
    ("python3 s.py -vo/etc/passwd", "python3 s.py -v -o /etc/passwd", "ask"),
    (f"python3 {PROBE} -vo/etc/evil", f"python3 {PROBE} -v -o /etc/evil", "ask"),
    ("tar -xC/etc -f x.tar", "tar -x -C /etc -f x.tar", "deny"),
    ("unzip -od/etc x.zip", "unzip -o -d /etc x.zip", "deny"),
    ("python3 s.py -o/etc/a=b", "python3 s.py -o /etc/a=b", "ask"),
    ("mkdir -o/etc/a=b out", "mkdir -o /etc/a=b out", "ask"),
    ("mkdir -ofile:///etc/a=b out", "mkdir -o /etc/a=b out", "ask"),
    ("python3 s.py -ofile:///etc/a=b", "python3 s.py -o /etc/a=b", "ask"),
    ("python3 s.py -vofile:///etc/a=b", "python3 s.py -v -o /etc/a=b", "ask"),
    ("python3 s.py -vo~/secret", "python3 s.py -v -o ~/secret", "ask"),
    ("python3 s.py -vo../outside.yaml", "python3 s.py -v -o ../outside.yaml", "ask"),
    ("python3 s.py -vo@/etc/a=b", "python3 s.py -v -o /etc/a=b", "ask"),
    ("mkdir -/etc/passwd out", "mkdir /etc/passwd out", "ask"),
    ("mkdir -~/secret out", "mkdir ~/secret out", "ask"),
    ("mkdir -../outside.yaml out", "mkdir ../outside.yaml out", "ask"),
    ("mkdir -file:///etc/passwd out", "mkdir /etc/passwd out", "ask"),
    ("mkdir -@/etc/passwd out", "mkdir /etc/passwd out", "ask"),
    ("tar -cf/etc/a=b.tar .", "tar -cf /etc/a=b.tar .", "deny"),
    ("rm -f -o/etc/a=b", "rm -f -o /etc/a=b", "deny"),
    ("rm -f -ofile:///etc/a=b", "rm -f -o /etc/a=b", "deny"),
    ("rm -f -vo~/secret", "rm -f -v -o ~/secret", "deny"),
    ("cp -ft/etc/a=b a.txt", "cp -f -t /etc/a=b a.txt", "deny"),
    ("python3 s.py -oresults/etc/passwd", "python3 s.py -o /etc/passwd", "ask"),
])
def test_clustered_short_and_path_before_equals_match_space_form(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cmd: str, space_cmd: str, expected_behavior: str,
) -> None:
    """Clustered short options and path prefixes before `=` match space-form decisions."""
    ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    (ws / "x.zip").write_text("zip\n", encoding="utf-8")
    got = permissions.decide("bash", {"commands": cmd}, _state(), workspace_root=str(ws))
    want = permissions.decide("bash", {"commands": space_cmd}, _state(), workspace_root=str(ws))
    assert got.behavior == expected_behavior and got.behavior == want.behavior, (cmd, got, want)


@_needs_parser
@pytest.mark.parametrize(("cmd", "min_behaviors"), [
    ("mkdir -$(printf ' /etc/passwd ')=x out", ("ask", "deny")),
    ("python3 s.py -$(printf ' /etc/passwd ')=x", ("ask", "deny")),
    ("mkdir --/etc/passwd out", ("ask", "deny")),
    ("python3 s.py --/etc/passwd", ("ask", "deny")),
    ("mkdir --$(echo /etc/passwd) out", ("ask", "deny")),
    ("python3 s.py --$(echo /etc/passwd)", ("ask", "deny")),
    ("mkdir --/etc/passwd=x out", ("ask", "deny")),
    ("python3 s.py --/etc/passwd=x", ("ask", "deny")),
    ("mkdir --$(echo /etc/passwd)=x out", ("ask", "deny")),
    ("python3 s.py --$(echo /etc/passwd)=x", ("ask", "deny")),
    (f"python3 {PROBE} -$(printf ' /etc/evil ')=x", ("ask", "deny")),
    (f"python3 {PROBE} --/etc/evil", ("ask", "deny")),
    ("rm -f -$(printf ' /etc/passwd ')=x", ("deny",)),
    ("rm -f --$(echo /etc/passwd)", ("deny",)),
])
def test_invalid_option_names_with_expansion_or_path_never_allow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cmd: str, min_behaviors: tuple[str, ...],
) -> None:
    """Option names outside `[A-Za-z0-9_-]` are treated as shell expansion."""
    ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    dec = permissions.decide("bash", {"commands": cmd}, _state(), workspace_root=str(ws))
    assert dec.behavior in min_behaviors, (cmd, dec)


@_needs_parser
@pytest.mark.asyncio
async def test_subagent_blocks_clustered_and_invalid_option_bypasses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sub-agent integrate_tool blocks clustered short options, `@`, `file://`, and bad flags."""
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        ws, outside = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
        (ws / "@link").symlink_to(outside)
        await seed_thread(store, "t-sub-opt-bypasses", ws)
        monkeypatch.setattr(sandbox, "DEPLOYMENT_ROOT", "/app")
        blocked_cmds = [
            f"python3 {PROBE} -vo/etc/evil",
            f"python3 {PROBE} --out-dir=@link/evil",
            f"python3 {PROBE} --program=@/app/topdown_agent/agent/graph.py",
            f"python3 {PROBE} --program=file:///root/.ssh/id_rsa",
            f"python3 {PROBE} -$(printf ' /etc/evil ')=x",
            f"python3 {PROBE} --/etc/evil",
        ]
        calls: list[str] = []
        responses = [
            AIMessage(content="", tool_calls=[{"id": f"e{i}", "name": "bash", "args": {"commands": cmd}}])
            for i, cmd in enumerate(blocked_cmds)
        ] + [AIMessage(content="", tool_calls=[
            {"id": "sub", "name": "submit_result", "args": {"status": "needs_parent", "note": "done"}},
        ])]
        model = _ScriptModel(responses)
        monkeypatch.setattr(task_mod, "_bound_model", lambda _t: model)
        task_tool = task_mod.build_task_tools(AgentAdapter(MagicMock(), None, ws), _bash_sibling(calls))[0]
        cfg = {"configurable": {"workspace_root": str(ws), "thread_id": "t-sub-opt-bypasses"}}
        res = json.loads(await task_tool.ainvoke(
            {"instruction": "integrate", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config=cfg,
        ))
        assert res["ok"] is True and calls == []
        msgs = {m.tool_call_id: json.loads(m.content) for m in model.calls[-1] if getattr(m, "type", "") == "tool"}
        for i, cmd in enumerate(blocked_cmds):
            assert msgs[f"e{i}"]["error_code"] == "TOOL_NEEDS_APPROVAL", (cmd, msgs[f"e{i}"])
    finally:
        await store.close()


@_needs_parser
def test_tar_attached_directory_flags_keep_extract_outside_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Attached -C/etc path letters like `c` must not flip extract to create."""
    ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    for cmd, space_cmd in [
        ("tar -xf x.tar -C/etc", "tar -xf x.tar -C /etc"),
        ("tar -xC/etc -f x.tar", "tar -x -C /etc -f x.tar"),
        ("tar -xf x.tar -C/usr/local/create", "tar -xf x.tar -C /usr/local/create"),
    ]:
        got = bash_rules.evaluate(cmd, workspace_root=str(ws))
        want = bash_rules.evaluate(space_cmd, workspace_root=str(ws))
        assert got.decision == "deny" and got.commands[0].reason == bash_rules.ARCHIVE_EXTRACT_OUTSIDE, (cmd, got)
        assert got.commands[0].reason == want.commands[0].reason, (cmd, got, want)
    create_v = bash_rules.evaluate("tar -cf x.tar -C/etc .", workspace_root=str(ws))
    assert create_v.decision == "deny" and create_v.commands[0].reason == bash_rules.ARCHIVE_INPUT_OUTSIDE.format(
        path="/etc",
    )


@_needs_parser
@pytest.mark.parametrize(("cmd", "space_cmd", "expected_behavior"), [
    ("tar --exclude='*.tmp' -czf results/out.tar.gz results/",
     "tar --exclude '*.tmp' -czf results/out.tar.gz results/", "allow"),
    (r"sed -i -e's/a\/b/c/' a.txt", r"sed -i -e 's/a\/b/c/' a.txt", "ask"),
    ("sed -i --expression='s/[0-9]/x/g' a.txt", "sed -i --expression 's/[0-9]/x/g' a.txt", "ask"),
    ("tar --exclude='*.tmp' -czf /etc/out.tar.gz results/",
     "tar --exclude '*.tmp' -czf /etc/out.tar.gz results/", "deny"),
    ("sed -i --expression='s/[0-9]/x/g' /etc/passwd",
     "sed -i --expression 's/[0-9]/x/g' /etc/passwd", "deny"),
    ("rm -f --opt={a,b} a.txt", "rm -f --opt {a,b} a.txt", "ask"),
    ("rm -f --opt=/etc/passwd a.txt", "rm -f --opt /etc/passwd a.txt", "deny"),
    ("rm -f --opt=$HOME/x a.txt", "rm -f --opt $HOME/x a.txt", "deny"),
])
def test_unclean_option_values_match_space_form_on_ask_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cmd: str, space_cmd: str, expected_behavior: str,
) -> None:
    """Unclean option values on ask rules do not escalate to deny unless space form does."""
    ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    got = permissions.decide("bash", {"commands": cmd}, _state(), workspace_root=str(ws))
    want = permissions.decide("bash", {"commands": space_cmd}, _state(), workspace_root=str(ws))
    assert got.behavior == expected_behavior and got.behavior == want.behavior, (cmd, got, want)


@_needs_parser
def test_short_option_slash_preserves_symlink_prefix_in_main_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Short options containing `/` must resolve the full attached value against symlinks."""
    ws, outside = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    (ws / "link").symlink_to(outside)
    cases = [
        ("mkdir -olink/tmp/secret out", "mkdir -o link/tmp/secret out", "ask"),
        ("mkdir -olink/dev/null out", "mkdir -o link/dev/null out", "ask"),
        (f"mkdir -olink{ws}/x out", f"mkdir -o link{ws}/x out", "ask"),
        (f"rm -f -olink{ws}/x", f"rm -f -o link{ws}/x", "deny"),
        ("mkdir -volink/tmp/secret out", "mkdir -v -o link/tmp/secret out", "ask"),
        (f"rm -f -volink{ws}/x", f"rm -f -v -o link{ws}/x", "deny"),
        ("python3 s.py -olink/tmp/secret", "python3 s.py -o link/tmp/secret", "ask"),
        ("python3 s.py -olink/dev/null", "python3 s.py -o link/dev/null", "ask"),
        (f"python3 s.py -olink{ws}/x", f"python3 s.py -o link{ws}/x", "ask"),
        ("python3 s.py -volink/tmp/secret", "python3 s.py -v -o link/tmp/secret", "ask"),
        ("mkdir -o./results/x out", "mkdir -o ./results/x out", "allow"),
        ("python3 s.py -o./results/x.tsv", "python3 s.py -o ./results/x.tsv", "allow"),
    ]
    for cmd, space_cmd, expect in cases:
        got = permissions.decide("bash", {"commands": cmd}, _state(), workspace_root=str(ws))
        want = permissions.decide("bash", {"commands": space_cmd}, _state(), workspace_root=str(ws))
        assert got.behavior == expect and got.behavior == want.behavior, (cmd, got, want)


@_needs_parser
@pytest.mark.asyncio
async def test_subagent_blocks_short_symlink_prefix_and_allows_clean_scientific_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sub-agent blocks attached symlink escapes and allows clean scientific short flags."""
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        ws, outside = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
        (ws / "link").symlink_to(outside)
        await seed_thread(store, "t-sub-short-sym", ws)
        monkeypatch.setattr(sandbox, "DEPLOYMENT_ROOT", "/app")
        allowed_cmd = (
            f"python3 {PROBE} --program=/opt/openms3/bin/FileInfo -p10.5 -k1,2 -m'Oxidation(M)' -f'%Y-%m-%d'"
        )
        blocked_ask = [
            f"python3 {PROBE} -olink/tmp/secret",
            f"python3 {PROBE} -olink/dev/null",
            f"python3 {PROBE} -olink{ws}/x",
            f"python3 {PROBE} -volink/tmp/secret",
            "mkdir -olink/tmp/secret out",
            "python3 s.py -o'*.py'",
        ]
        blocked_deny = [f"rm -f -olink{ws}/x"]
        all_cmds = [allowed_cmd, *blocked_ask, *blocked_deny]
        calls: list[str] = []
        responses = [
            AIMessage(content="", tool_calls=[{"id": f"s{i}", "name": "bash", "args": {"commands": cmd}}])
            for i, cmd in enumerate(all_cmds)
        ] + [AIMessage(content="", tool_calls=[
            {"id": "sub", "name": "submit_result", "args": {"status": "needs_parent", "note": "done"}},
        ])]
        model = _ScriptModel(responses)
        monkeypatch.setattr(task_mod, "_bound_model", lambda _t: model)
        task_tool = task_mod.build_task_tools(AgentAdapter(MagicMock(), None, ws), _bash_sibling(calls))[0]
        cfg = {"configurable": {"workspace_root": str(ws), "thread_id": "t-sub-short-sym"}}
        res = json.loads(await task_tool.ainvoke(
            {"instruction": "integrate", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config=cfg,
        ))
        assert res["ok"] is True and calls == [allowed_cmd]
        msgs = {m.tool_call_id: json.loads(m.content) for m in model.calls[-1] if getattr(m, "type", "") == "tool"}
        for idx in range(1, 1 + len(blocked_ask)):
            assert msgs[f"s{idx}"]["error_code"] == "TOOL_NEEDS_APPROVAL", (all_cmds[idx], msgs[f"s{idx}"])
        assert msgs[f"s{len(all_cmds) - 1}"]["error_code"] == "PERMISSION_DENIED"
    finally:
        await store.close()


@_needs_parser
def test_tier4_inbounds_excludes_workspace_realpath_under_tmp(monkeypatch: pytest.MonkeyPatch) -> None:
    """When workspace is a symlink to /tmp, <ws_real>/link/x must not pass as sandbox /tmp."""
    with (
        tempfile.TemporaryDirectory(dir="/tmp", prefix="l2f4-real-") as td_real,
        tempfile.TemporaryDirectory(dir="/tmp", prefix="l2f4-link-") as td_link,
    ):
        real_ws = Path(td_real) / "real_ws"
        outside = Path(td_real) / "outside"
        ws_link = Path(td_link) / "ws_link"
        real_ws.mkdir()
        outside.mkdir()
        (real_ws / "results").mkdir()
        (real_ws / "s.py").write_text("print('ok')\n", encoding="utf-8")
        (real_ws / "a.txt").write_text("a\n", encoding="utf-8")
        (real_ws / "link").symlink_to(outside)
        ws_link.symlink_to(real_ws)
        monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
        monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
        ws_real = str(real_ws.resolve())
        for cmd, expect in [
            (f"mkdir --out={ws_real}/link/x out", "ask"),
            (f"mkdir --out {ws_real}/link/x out", "ask"),
            (f"mkdir {ws_real}/link/x out", "ask"),
            (f"cp -t={ws_real}/link/x a.txt", "deny"),
            (f"python3 s.py --out={ws_real}/link/x", "ask"),
            (f"mkdir --out={ws_real}/results/ok out", "allow"),
            ("mkdir --out=/tmp/scratch_ok out", "allow"),
        ]:
            dec = permissions.decide("bash", {"commands": cmd}, _state(), workspace_root=str(ws_link))
            assert dec.behavior == expect, (cmd, dec)


@_needs_parser
@pytest.mark.parametrize(("cmd", "expect", "unsandboxed"), [
    ("chmod -w,u+r a.txt", "allow", False),
    ("chmod -w,u=r a.txt", "allow", False),
    ("chmod -rwx a.txt", "allow", False),
    ("chmod -R -w,u+r results", "allow", False),
    ("chmod -w,u+r a.txt", "allow", True),
    ("chmod -w,u+r /etc/passwd", "deny", False),
    ("chmod -w,u+r ~/secret", "deny", False),
    ("chmod +x --reference=/etc/passwd a.txt", "deny", False),
    ("chmod -$(echo /etc/passwd) a.txt", "deny", False),
])
def test_chmod_symbolic_mode_stays_ask_like_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cmd: str, expect: str, unsandboxed: bool,
) -> None:
    """Symbolic chmod mode flags allow inside workspace in auto, ask in interactive, and deny outside."""
    ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=unsandboxed)
    dec = permissions.decide("bash", {"commands": cmd}, _state(), workspace_root=str(ws))
    assert dec.behavior == expect, (cmd, dec)
    inter = permissions.decide("bash", {"commands": cmd}, _state("interactive"), workspace_root=str(ws))
    assert inter.behavior == ("deny" if expect == "deny" else "ask"), (cmd, inter)


@_needs_parser
@pytest.mark.parametrize(("cmd", "space_cmd", "expected_behavior"), [
    ("zip -r results/out.zip results -x'*.pyc'", "zip -r results/out.zip results -x '*.pyc'", "allow"),
    ("zip -r results/out.zip results -x'results/*.pyc'",
     "zip -r results/out.zip results -x 'results/*.pyc'", "allow"),
    ("unzip -o x.zip -x'*.pyc'", "unzip -o x.zip -x '*.pyc'", "allow"),
    ("7z a results/out.7z results -x!'*.tmp'", "7z a results/out.7z results -x '!*.tmp'", "allow"),
    ("rm -f -o'*.tmp' a.txt", "rm -f -o '*.tmp' a.txt", "ask"),
    ("rm -f -o{a,b} a.txt", "rm -f -o {a,b} a.txt", "ask"),
    ("rm -f -a{x,y}=1 a.txt", "rm -f -a {x,y}=1 a.txt", "ask"),
    ("zip -r results/out.zip results -x'/etc/*'", "zip -r results/out.zip results -x '/etc/*'", "deny"),
    ("unzip -o x.zip -x'/etc/*'", "unzip -o x.zip -x '/etc/*'", "deny"),
    ("7z x x.zip -o/etc", "7z x x.zip -o /etc", "deny"),
    ("rm -f -o'/etc/*.tmp' a.txt", "rm -f -o '/etc/*.tmp' a.txt", "deny"),
    ("rm -f -o$HOME/x a.txt", "rm -f -o $HOME/x a.txt", "deny"),
    ("rm -f -o'~/secret' a.txt", "rm -f -o ~/secret a.txt", "deny"),
])
def test_unclean_attached_short_options_match_space_form_on_ask_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cmd: str, space_cmd: str, expected_behavior: str,
) -> None:
    """Attached short options with wildcards or punctuation match space form on ask rules."""
    ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    (ws / "x.zip").write_text("zip\n", encoding="utf-8")
    got = permissions.decide("bash", {"commands": cmd}, _state(), workspace_root=str(ws))
    want = permissions.decide("bash", {"commands": space_cmd}, _state(), workspace_root=str(ws))
    assert got.behavior == expected_behavior and got.behavior == want.behavior, (cmd, got, want)


@_needs_parser
def test_archive_unclean_attached_short_and_allow_rules_gate_unclean_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Archive attached globs stay ask in demo/desktop while allow rules still gate unclean values."""
    ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    (ws / "x.zip").write_text("zip\n", encoding="utf-8")
    for cmd in [
        "zip -r results/out.zip results -x'*.pyc'",
        "unzip -o x.zip -x'*.pyc'",
        "7z a results/out.7z results -x!'*.tmp'",
    ]:
        assert permissions.decide("bash", {"commands": cmd}, _state("demo"), workspace_root=str(ws)).behavior == "ask"
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: True)
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    for cmd in [
        "zip -r results/out.zip results -x'*.pyc'",
        "unzip -o x.zip -x'*.pyc'",
        "7z a results/out.7z results -x!'*.tmp'",
    ]:
        inter = permissions.decide("bash", {"commands": cmd}, _state("interactive"), workspace_root=str(ws))
        assert inter.behavior == "ask"
        assert permissions.decide("bash", {"commands": cmd}, _state("auto"), workspace_root=str(ws)).behavior == "allow"
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
    for cmd in ["mkdir -o'*.py' out", "python3 s.py -o'*.py'", "python3 s.py -o{a,b}", "python3 s.py -o$(echo 1)"]:
        assert permissions.decide("bash", {"commands": cmd}, _state(), workspace_root=str(ws)).behavior == "ask"


@_needs_parser
@pytest.mark.parametrize(("cmd", "space_cmd", "expected_behavior"), [
    ("python3 s.py -p10.5", "python3 s.py -p 10.5", "allow"),
    ("python3 s.py -k1,2", "python3 s.py -k 1,2", "allow"),
    ("python3 s.py -m'Oxidation(M)'", "python3 s.py -m 'Oxidation(M)'", "allow"),
    ("python3 s.py -f'%Y-%m-%d'", "python3 s.py -f '%Y-%m-%d'", "allow"),
    ("Rscript s.py -p0.05", "Rscript s.py -p 0.05", "allow"),
    ("python3 s.py -a1:2+3", "python3 s.py -a 1:2+3", "allow"),
    ("python3 s.py -m'Oxidation(M)=1'", "python3 s.py -m 'Oxidation(M)=1'", "allow"),
    ("python3 s.py -p10.5/etc/passwd", "python3 s.py -p /etc/passwd", "ask"),
    ("python3 s.py -p10.5~/secret", "python3 s.py -p ~/secret", "ask"),
    ("python3 s.py -p10.5../outside", "python3 s.py -p ../outside", "ask"),
    ("python3 s.py -a.b=/etc/passwd", "python3 s.py -a /etc/passwd", "ask"),
])
def test_scientific_attached_short_options_stay_allowed_like_space_form(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cmd: str, space_cmd: str, expected_behavior: str,
) -> None:
    """Scientific short options with clean punctuation stay allowed like space form."""
    ws, _ = _setup_ws(tmp_path, monkeypatch, unsandboxed=False)
    got = permissions.decide("bash", {"commands": cmd}, _state(), workspace_root=str(ws))
    want = permissions.decide("bash", {"commands": space_cmd}, _state(), workspace_root=str(ws))
    assert got.behavior == expected_behavior and got.behavior == want.behavior, (cmd, got, want)
