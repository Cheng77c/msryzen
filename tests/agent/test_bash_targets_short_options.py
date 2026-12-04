"""Tests for short-option candidate parity, =val handling, and archive filter parsing."""
from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

import topdown_agent
from tests.helpers.state import make_job_store, seed_thread, state_env
from topdown_agent.agent import bash_rules, bash_targets, goal, permissions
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
_SEVERITY = {"allow": 0, "ask": 1, "deny": 2}


def _state(mode: str = "auto") -> dict[str, Any]:
    return {"approval_mode": mode, "approved_categories": [], "elevated_paths": []}


def _setup_ws(
    root: Path, monkeypatch: pytest.MonkeyPatch, *, unsandboxed: bool = False, kind: str = "standard",
) -> tuple[Path, Path]:
    ws = root / "ws"
    outside = root / "outside"
    ws.mkdir()
    outside.mkdir()
    (outside / "secret").write_text("secret\n", encoding="utf-8")
    (outside / "secret.txt").write_text("secret\n", encoding="utf-8")
    (ws / "s.py").write_text("print('ok')\n", encoding="utf-8")
    (ws / "a.txt").write_text("a\n", encoding="utf-8")
    (ws / "b.txt").write_text("b\n", encoding="utf-8")
    (ws / "x.tar").write_text("tar\n", encoding="utf-8")
    (ws / "x.zip").write_text("zip\n", encoding="utf-8")
    (ws / "list.txt").write_text("a.txt\n", encoding="utf-8")
    (ws / "results").mkdir()
    if kind == "eq_only":
        (ws / "=link").symlink_to(outside)
        (ws / "=customer.txt").write_text("cust\n", encoding="utf-8")
        (ws / "=custdir").mkdir()
        (ws / "=custdir" / "a.txt").write_text("cust\n", encoding="utf-8")
    else:
        (ws / "link").symlink_to(outside)
        (ws / "link.txt").symlink_to(outside / "secret.txt")
        (ws / ".link").symlink_to(outside)
        (ws / "link=b").symlink_to(outside)
        (ws / "link=1").symlink_to(outside)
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
@pytest.mark.parametrize(("cmd", "space_cmd", "expected_behavior", "expected_code"), [
    ("cp -t=link a.txt", "cp -t =link a.txt", "deny", None),
    ("mv -t=link a.txt", "mv -t =link a.txt", "deny", None),
    ("install -t=link a.txt", "install -t =link a.txt", "deny", None),
    ("ln -t=link a.txt", "ln -t =link a.txt", "deny", None),
    ("sort -o=link/out a.txt", "sort -o =link/out a.txt", "deny", None),
    ("cp -ft=link a.txt", "cp -f -t =link a.txt", "deny", None),
    ("tar -cf=link/x.tar .", "tar -cf =link/x.tar .", "deny", None),
    ("cp -t=custdir a.txt", "cp -t =custdir a.txt", "ask", "bash_overwrite"),
    ("sort -o=customer.txt a.txt", "sort -o =customer.txt a.txt", "ask", "bash_overwrite"),
    ("mkdir -o=link out", "mkdir -o =link out", "ask", "bash_command"),
    ("rm -f -o=link", "rm -f -o =link", "deny", None),
    ("python3 s.py -o=link", "python3 s.py -o =link", "ask", "bash_command"),
])
def test_short_equals_evaluates_gnu_equals_prefixed_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cmd: str,
    space_cmd: str,
    expected_behavior: str,
    expected_code: str | None,
) -> None:
    """Short options with `=` check both `=val` (GNU) and `val` when only `=link` / `=cust*` exist."""
    ws, _ = _setup_ws(tmp_path, monkeypatch, kind="eq_only")
    got = permissions.decide("bash", {"commands": cmd}, _state(), workspace_root=str(ws))
    want = permissions.decide("bash", {"commands": space_cmd}, _state(), workspace_root=str(ws))
    assert got.behavior == expected_behavior and got.behavior == want.behavior, (cmd, got, want)
    if expected_code is not None:
        assert got.code == expected_code, (cmd, got)


@_needs_parser
def test_tar_short_equals_only_link_reports_create_outside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, _ = _setup_ws(tmp_path, monkeypatch, kind="eq_only")
    verdict = bash_rules.evaluate("tar -cf=link/x.tar .", workspace_root=str(ws))
    assert verdict.decision == "deny"
    assert verdict.commands[0].reason == bash_rules.ARCHIVE_CREATE_OUTSIDE
    empty_t = bash_targets.analyze_write_targets("cp -t= a.txt", ws)
    assert empty_t.uncertain is True


@_needs_parser
@pytest.mark.parametrize(("cmd", "space_cmd", "expected_behavior"), [
    ("python3 s.py -volink.txt", "python3 s.py -v -o link.txt", "ask"),
    ("python3 s.py -vo.link", "python3 s.py -v -o .link", "ask"),
    ("python3 s.py -olink", "python3 s.py -o link", "ask"),
    ("python3 s.py -olink=b", "python3 s.py -o link=b", "ask"),
    ("python3 s.py -olink=1/secret", "python3 s.py -o link=1/secret", "ask"),
    ("mkdir -volink.txt out", "mkdir -v -o link.txt out", "ask"),
    ("mkdir -vo.link out", "mkdir -v -o .link out", "ask"),
    ("mkdir -olink out", "mkdir -o link out", "ask"),
    ("mkdir -olink=b out", "mkdir -o link=b out", "ask"),
    ("mkdir -olink=1/secret out", "mkdir -o link=1/secret out", "ask"),
    ("rm -f -volink.txt", "rm -f -v -o link.txt", "deny"),
    ("rm -f -vo.link", "rm -f -v -o .link", "deny"),
    ("rm -f -olink", "rm -f -o link", "deny"),
    ("rm -f -olink=b", "rm -f -o link=b", "deny"),
    ("rm -f -olink=1/secret", "rm -f -o link=1/secret", "deny"),
])
def test_short_option_suffixes_without_slash_and_before_equals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cmd: str, space_cmd: str, expected_behavior: str,
) -> None:
    """Clustered suffixes without `/` and `tok[2:]` before `=` resolve symlinks like space form."""
    ws, _ = _setup_ws(tmp_path, monkeypatch)
    got = permissions.decide("bash", {"commands": cmd}, _state(), workspace_root=str(ws))
    want = permissions.decide("bash", {"commands": space_cmd}, _state(), workspace_root=str(ws))
    assert got.behavior == expected_behavior and got.behavior == want.behavior, (cmd, got, want)


@_needs_parser
def test_unzip_and_7z_filters_block_outside_and_keep_safe_asks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unzip `-x` and 7z `-i`/`-x` scan paths instead of short-circuiting, keeping safe globs ask."""
    ws, outside = _setup_ws(tmp_path, monkeypatch)
    deny_cmds = [
        f"unzip -xd{outside} x.zip",
        f"unzip -oxd{outside} x.zip",
        "unzip -xdlink x.zip",
        f"7z a results/out.7z -i!{outside}/secret",
        f"7z a results/out.7z -ir!{outside}/secret",
        f"7z a results/out.7z -ir-!{outside}/secret",
        f"7z a results/out.7z -ir0!{outside}/secret",
        "7z a results/out.7z -i!~/secret",
        "7z a results/out.7z -i!link/secret",
        "7z a results/out.7z -i!link",
        "7z a results/out.7z -ir@/etc/passwd",
        "7z a results/out.7z -i@/etc/passwd",
        "7z a results/out.7z -ir@link",
        "7z a results/out.7z -x!~/secret",
        "7z a results/out.7z -xr!/etc/passwd",
        "7z a results/out.7z -xr0!/etc/passwd",
        "7z a results/out.7z -ai!/etc/passwd",
        "7z a results/out.7z -axr0!/etc/passwd",
    ]
    for cmd in deny_cmds:
        assert permissions.decide("bash", {"commands": cmd}, _state("auto"), workspace_root=str(ws)).behavior == "deny"
        assert permissions.decide("bash", {"commands": cmd}, _state("demo"), workspace_root=str(ws)).behavior == "deny"
    for cmd in [
        "unzip -x'*.pyc'",
        "unzip -o x.zip -x'*.pyc'",
        "7z a results/out.7z results -x!'*.tmp'",
        "7z a results/out.7z results -x!'results/*.tmp'",
        "7z a results/out.7z results -ir@list.txt",
    ]:
        assert permissions.decide("bash", {"commands": cmd}, _state("auto"), workspace_root=str(ws)).behavior == "allow"
        inter = permissions.decide("bash", {"commands": cmd}, _state("interactive"), workspace_root=str(ws))
        assert inter.behavior == "ask"


@_needs_parser
@pytest.mark.asyncio
async def test_subagent_blocks_short_equals_noslash_and_archive_filters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sub-agent refuses `=link`, no-slash short suffixes, `link=1/secret`, and archive filters."""
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        ws, outside = _setup_ws(tmp_path, monkeypatch)
        (ws / "=eqlink").symlink_to(outside)
        await seed_thread(store, "t-sub-short-opts", ws)
        monkeypatch.setattr(sandbox, "DEPLOYMENT_ROOT", "/app")
        allowed_cmd = f"python3 {PROBE} --program=/opt/openms3/bin/FileInfo -p10.5 -k1,2"
        blocked_ask = [
            f"python3 {PROBE} -volink.txt",
            f"python3 {PROBE} -vo.link",
            f"python3 {PROBE} -olink",
            f"python3 {PROBE} -olink=b",
            f"python3 {PROBE} -olink=1/secret",
            "python3 s.py -volink.txt",
            "python3 s.py -olink=1/secret",
            "mkdir -olink=b out",
        ]
        blocked_deny = [
            "cp -t=eqlink a.txt",
            "mv -t=eqlink a.txt",
            "install -t=eqlink a.txt",
            "ln -t=eqlink a.txt",
            "sort -o=eqlink/out a.txt",
            "tar -cf=eqlink/x.tar .",
            "rm -f -volink.txt",
            "rm -f -olink=1/secret",
            f"unzip -xd{outside} x.zip",
            f"7z a results/out.7z -i!{outside}/secret",
            "7z a results/out.7z -ir@/etc/passwd",
        ]
        all_cmds = [allowed_cmd, *blocked_ask, *blocked_deny]
        calls: list[str] = []
        responses = [
            AIMessage(content="", tool_calls=[{"id": f"r{i}", "name": "bash", "args": {"commands": cmd}}])
            for i, cmd in enumerate(all_cmds)
        ] + [AIMessage(content="", tool_calls=[
            {"id": "sub", "name": "submit_result", "args": {"status": "needs_parent", "note": "done"}},
        ])]
        model = _ScriptModel(responses)
        monkeypatch.setattr(task_mod, "_bound_model", lambda _t: model)
        task_tool = task_mod.build_task_tools(AgentAdapter(MagicMock(), None, ws), _bash_sibling(calls))[0]
        cfg = {"configurable": {"workspace_root": str(ws), "thread_id": "t-sub-short-opts"}}
        res = json.loads(await task_tool.ainvoke(
            {"instruction": "integrate", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config=cfg,
        ))
        assert res["ok"] is True and calls == [allowed_cmd]
        msgs = {m.tool_call_id: json.loads(m.content) for m in model.calls[-1] if getattr(m, "type", "") == "tool"}
        for idx in range(1, 1 + len(blocked_ask)):
            assert msgs[f"r{idx}"]["error_code"] == "TOOL_NEEDS_APPROVAL", (all_cmds[idx], msgs[f"r{idx}"])
        for idx in range(1 + len(blocked_ask), len(all_cmds)):
            assert msgs[f"r{idx}"]["error_code"] == "PERMISSION_DENIED", (all_cmds[idx], msgs[f"r{idx}"])
    finally:
        await store.close()


_PARITY_MATRIX = [
    ("mkdir -olink/tmp/secret out", "standard", "allow", "ask"),
    ("mkdir -olink/dev/null out", "standard", "allow", "ask"),
    ("mkdir -olink{ws}/x out", "standard", "allow", "ask"),
    ("rm -f -olink{ws}/x", "standard", "ask", "deny"),
    ("mkdir -volink/tmp/secret out", "standard", "allow", "ask"),
    ("rm -f -volink{ws}/x", "standard", "ask", "deny"),
    ("python3 s.py -olink/tmp/secret", "standard", "allow", "ask"),
    ("python3 s.py -olink/dev/null", "standard", "allow", "ask"),
    ("python3 s.py -olink{ws}/x", "standard", "allow", "ask"),
    ("python3 s.py -volink/tmp/secret", "standard", "allow", "ask"),
    ("chmod -w,u+r a.txt", "standard", "allow", "allow"),
    ("zip -r results/out.zip results -x'*.pyc'", "standard", "allow", "allow"),
    ("zip -r results/out.zip results -x'results/*.pyc'", "standard", "allow", "allow"),
    ("unzip -o x.zip -x'*.pyc'", "standard", "allow", "allow"),
    ("7z a results/out.7z results -x!'*.tmp'", "standard", "allow", "allow"),
    ("python3 s.py -p10.5", "standard", "allow", "allow"),
    ("python3 s.py -k1,2", "standard", "allow", "allow"),
    ("python3 s.py -m'Oxidation(M)'", "standard", "allow", "allow"),
    ("python3 s.py -f'%Y-%m-%d'", "standard", "allow", "allow"),
    ("Rscript s.py -p0.05", "standard", "allow", "allow"),
    ("python3 s.py -a1:2+3", "standard", "allow", "allow"),
    ("python3 s.py -m'Oxidation(M)=1'", "standard", "allow", "allow"),
    ("python3 s.py -p10.5/etc/passwd", "standard", "allow", "ask"),
    ("python3 s.py -p10.5~/secret", "standard", "allow", "ask"),
    ("python3 s.py -p10.5../outside", "standard", "allow", "ask"),
    ("python3 s.py -a.b=/etc/passwd", "standard", "allow", "ask"),
    ("cp -t=link a.txt", "eq_only", "deny", "deny"),
    ("mv -t=link a.txt", "eq_only", "deny", "deny"),
    ("install -t=link a.txt", "eq_only", "deny", "deny"),
    ("ln -t=link a.txt", "eq_only", "deny", "deny"),
    ("sort -o=link/out a.txt", "eq_only", "deny", "deny"),
    ("tar -cf=link/x.tar .", "eq_only", "ask", "deny"),
    ("cp -t=custdir a.txt", "eq_only", "ask", "ask"),
    ("sort -o=customer.txt a.txt", "eq_only", "ask", "ask"),
    ("python3 s.py -volink.txt", "standard", "allow", "ask"),
    ("python3 s.py -vo.link", "standard", "allow", "ask"),
    ("python3 s.py -olink", "standard", "allow", "ask"),
    ("python3 s.py -olink=b", "standard", "allow", "ask"),
    ("rm -f -volink.txt", "standard", "ask", "deny"),
    ("rm -f -vo.link", "standard", "ask", "deny"),
    ("rm -f -olink", "standard", "ask", "deny"),
    ("rm -f -olink=b", "standard", "ask", "deny"),
    ("unzip -xd{outside} x.zip", "standard", "ask", "deny"),
    ("unzip -oxd{outside} x.zip", "standard", "ask", "deny"),
    ("unzip -x'*.pyc'", "standard", "allow", "allow"),
    ("7z a results/out.7z -i!{outside}/secret", "standard", "ask", "deny"),
    ("7z a results/out.7z -ir!{outside}/secret", "standard", "ask", "deny"),
    ("7z a results/out.7z -ir-!{outside}/secret", "standard", "ask", "deny"),
    ("7z a results/out.7z -ir0!{outside}/secret", "standard", "ask", "deny"),
    ("7z a results/out.7z -i!~/secret", "standard", "ask", "deny"),
    ("7z a results/out.7z -i!link/secret", "standard", "ask", "deny"),
    ("7z a results/out.7z -ir@/etc/passwd", "standard", "ask", "deny"),
    ("7z a results/out.7z -x!~/secret", "standard", "ask", "deny"),
    ("7z a results/out.7z -xr!/etc/passwd", "standard", "ask", "deny"),
    ("7z a results/out.7z -xr0!/etc/passwd", "standard", "ask", "deny"),
    ("python3 s.py -olink=1/secret", "standard", "allow", "ask"),
    ("mkdir -olink=1/secret out", "standard", "allow", "ask"),
    ("rm -f -olink=1/secret", "standard", "ask", "deny"),
]


@_needs_parser
@pytest.mark.parametrize(("template", "kind", "baseline_floor", "expected"), _PARITY_MATRIX)
def test_review_regression_parity_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, template: str, kind: str, baseline_floor: str, expected: str,
) -> None:
    """Every review example meets or exceeds the baseline decision without false-positive upgrades."""
    ws, outside = _setup_ws(tmp_path, monkeypatch, kind=kind)
    cmd = template.format(ws=ws, outside=outside)
    dec = permissions.decide("bash", {"commands": cmd}, _state(), workspace_root=str(ws))
    assert _SEVERITY[dec.behavior] >= _SEVERITY[baseline_floor], (cmd, dec, baseline_floor)
    assert dec.behavior == expected, (cmd, dec, expected)


@_needs_parser
@pytest.mark.parametrize("cmd", [
    "env -C=./sub cp a.txt out.txt",
    "env -iC=./sub cp a.txt out.txt",
    "env -u=FOO -C=./sub cp a.txt out.txt",
    "env -C=./sub tee out.txt",
    "env -C=./sub sort -o out.txt a.txt",
    "timeout 5 env -C=./sub cp a.txt out.txt",
    "env --chdir==./sub cp a.txt out.txt",
])
def test_env_chdir_equals_value_triggers_bash_overwrite_and_goal_decline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cmd: str,
) -> None:
    """`env -C=val` checks the `=val` reading so `=./sub` customer overwrites stay bash_overwrite."""
    state_env(monkeypatch, tmp_path)
    ws, _ = _setup_ws(tmp_path, monkeypatch)
    (ws / "=" / "sub").mkdir(parents=True)
    (ws / "=" / "sub" / "out.txt").write_text("customer\n", encoding="utf-8")
    (ws / "sub").mkdir()
    assert bash_targets.overwrite_target(cmd, str(ws), None) is not None
    dec = permissions.decide("bash", {"commands": cmd}, _state(), workspace_root=str(ws))
    dec_granted = permissions.decide(
        "bash", {"commands": cmd}, {**_state(), "approved_categories": ["tool:bash"]}, workspace_root=str(ws),
    )
    assert (dec.behavior, dec.code) == ("ask", "bash_overwrite"), (cmd, dec)
    assert (dec_granted.behavior, dec_granted.code) == ("ask", "bash_overwrite"), (cmd, dec_granted)
    goal.create("t-env-ow", "goal")
    assert goal.review_ask(
        "t-env-ow", dec.code, unsandboxed=False, code_args=dec.code_args,
        tool="bash", args={"commands": cmd}, workspace_root=str(ws),
    ) == "decline"


@_needs_parser
def test_env_chdir_checks_both_split_and_equals_readings_and_space_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`env -C=val` checks both `=val` and `val` readings, while `env -C val` matches `--chdir=val`."""
    state_env(monkeypatch, tmp_path)
    ws, outside = _setup_ws(tmp_path, monkeypatch)
    (ws / "sub").mkdir()
    (ws / "sub" / "out.txt").write_text("customer\n", encoding="utf-8")
    goal.create("t-env-parity", "goal")

    dec_split = permissions.decide(
        "bash", {"commands": "env -C=./sub cp a.txt out.txt"},
        {**_state(), "approved_categories": ["tool:bash"]}, workspace_root=str(ws),
    )
    assert (dec_split.behavior, dec_split.code) == ("ask", "bash_overwrite")
    assert goal.review_ask(
        "t-env-parity", dec_split.code, unsandboxed=False, code_args=dec_split.code_args,
        tool="bash", args={"commands": "env -C=./sub cp a.txt out.txt"}, workspace_root=str(ws),
    ) == "decline"
    assert permissions.decide(
        "bash", {"commands": f"env -C=./sub cp a.txt {outside}/x"}, _state(), workspace_root=str(ws),
    ).behavior == "deny"

    for a_cmd, b_cmd, expect_ow in [
        ("env -C ./sub cp a.txt out.txt", "env --chdir=./sub cp a.txt out.txt", "sub/out.txt"),
        ("env -C ./sub cp a.txt new.txt", "env --chdir=./sub cp a.txt new.txt", None),
    ]:
        rep_a = bash_targets.analyze_write_targets(a_cmd, ws)
        rep_b = bash_targets.analyze_write_targets(b_cmd, ws)
        assert rep_a == rep_b
        assert bash_targets.overwrite_target(a_cmd, str(ws), None) == expect_ow
        assert bash_targets.overwrite_target(b_cmd, str(ws), None) == expect_ow
        dec_a = permissions.decide("bash", {"commands": a_cmd}, _state(), workspace_root=str(ws))
        dec_b = permissions.decide("bash", {"commands": b_cmd}, _state(), workspace_root=str(ws))
        assert (dec_a.behavior, dec_a.code) == (dec_b.behavior, dec_b.code)
        if expect_ow is not None:
            assert (dec_a.behavior, dec_a.code) == ("ask", "bash_overwrite")
            assert goal.review_ask(
                "t-env-parity", dec_a.code, unsandboxed=False, code_args=dec_a.code_args,
                tool="bash", args={"commands": a_cmd}, workspace_root=str(ws),
            ) == "decline"


@_needs_parser
@pytest.mark.parametrize("cmd", [
    "env -C ./a -C ./b cp x.txt out.txt",
    "env -C ./a --chdir=./b cp x.txt out.txt",
    "env --chdir=./a -C ./b cp x.txt out.txt",
    "env --chdir=./a --chdir=./b cp x.txt out.txt",
    "env -iC./a -C ./b cp x.txt out.txt",
    "env -C ./a -C=./b cp x.txt out.txt",
    "env -C=./a -C=./b cp x.txt out.txt",
    "env -C ./a -C ./b tee out.txt",
    "env -C ./a -C ./b sort -o out.txt x.txt",
    "timeout 5 env -C ./a -C ./b cp x.txt out.txt",
    "env -C ./a -C ./b cp x.txt new.txt",
])
def test_env_multiple_chdir_fails_closed_to_bash_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cmd: str,
) -> None:
    """Multiple `-C`/`--chdir` flags on one `env` fail closed as `bash_overwrite`."""
    state_env(monkeypatch, tmp_path)
    ws, _ = _setup_ws(tmp_path, monkeypatch)
    (ws / "a" / "b").mkdir(parents=True)
    (ws / "b").mkdir()
    (ws / "b" / "out.txt").write_text("customer\n", encoding="utf-8")

    report = bash_targets.analyze_write_targets(cmd, ws)
    assert report.targets == ()
    assert report.uncertain is True
    assert bash_targets.overwrite_target(cmd, str(ws), None) == "."
    dec = permissions.decide("bash", {"commands": cmd}, _state(), workspace_root=str(ws))
    dec_granted = permissions.decide(
        "bash", {"commands": cmd}, {**_state(), "approved_categories": ["tool:bash"]}, workspace_root=str(ws),
    )
    assert (dec.behavior, dec.code) == ("ask", "bash_overwrite"), (cmd, dec)
    assert (dec_granted.behavior, dec_granted.code) == ("ask", "bash_overwrite"), (cmd, dec_granted)
    goal.create("t-env-multi-ow", "goal")
    assert goal.review_ask(
        "t-env-multi-ow", dec.code, unsandboxed=False, code_args=dec.code_args,
        tool="bash", args={"commands": cmd}, workspace_root=str(ws),
    ) == "decline"


@_needs_parser
def test_env_multiple_chdir_preserves_outside_deny_and_single_chdir_behavior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multiple `-C` keeps outside absolute targets denied, avoids non-writes, and preserves single `-C`."""
    ws, outside = _setup_ws(tmp_path, monkeypatch)
    (ws / "a" / "b").mkdir(parents=True)
    (ws / "b").mkdir()
    (ws / "b" / "out.txt").write_text("customer\n", encoding="utf-8")
    (ws / "a" / "b" / "out.txt").write_text("nested\n", encoding="utf-8")

    assert permissions.decide(
        "bash", {"commands": f"env -C ./a -C ./b cp x.txt {outside}/x"}, _state(), workspace_root=str(ws),
    ).behavior == "deny"
    assert bash_targets.overwrite_target("env -C ./a -C ./b ls", str(ws), None) is None
    assert bash_targets.overwrite_target("env -C ./a -C ./b echo cp", str(ws), None) is None
    assert bash_targets.write_targets("env -C ./b cp x.txt new.txt", ws) == (ws / "b" / "new.txt",)
    assert bash_targets.overwrite_target("env -C ./b cp x.txt new.txt", str(ws), None) is None
    assert bash_targets.overwrite_target("env -C ./b cp x.txt out.txt", str(ws), None) == "b/out.txt"
    assert bash_targets.overwrite_target("env -C ./a env -C ./b cp x.txt out.txt", str(ws), None) == "a/b/out.txt"

