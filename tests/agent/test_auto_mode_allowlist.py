"""auto 模式放行清单（M8 设计稿 §5 的四张表，用户 2026-09-14 已按建议批准）。

auto 是默认模式，这四张表就是「agent 在没人看着的时候能自己做什么」的完整答案。
每张表一组用例：写下来才能在改动风险级别时立刻看见清单变了。

interactive 只会更严（medium 也要问），所以这里只测 auto。
"""
from __future__ import annotations

import pytest

from topdown_agent.agent import bash_rules as _bash_rules
from topdown_agent.agent.permissions import MAX_ACTIVE_JOBS, PermissionFacts, decide

_needs_parser = pytest.mark.skipif(
    not _bash_rules._parser_available(),
    reason="需要 tree_sitter + tree_sitter_bash（requirements.txt 已声明）")


def _auto(**kw) -> dict:
    base = {"approval_mode": "auto",
            "approved_categories": [], "elevated_paths": []}
    base.update(kw)
    return base


# ── §5.1 文件读写 ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("tool,args,expected", [
    ("read_file",      {"file_path": "a.txt"},                          "allow"),
    ("list_directory", {"dir_path": "results"},                         "allow"),
    ("file_search",    {"dir_path": "."},                               "allow"),
    ("write_file",     {"file_path": "out/a.txt", "text": "x"},         "allow"),
    ("edit_file",      {"file_path": "out/a.txt"},                      "allow"),
    ("write_file",     {"file_path": "/etc/x", "text": "x"},            "ask"),
    ("edit_file",      {"file_path": "/etc/x"},                         "ask"),
    ("copy_file",      {"source_path": "a", "destination_path": "/tmp/b"}, "ask"),
    ("move_file",      {"source_path": "a", "destination_path": "/tmp/b"}, "ask"),
    ("file_delete",    {"file_path": "out/a.txt"},                      "ask"),
    ("file_delete",    {"file_path": "/etc/passwd"},                    "deny"),
])
def test_file_table(tool: str, args: dict, expected: str, tmp_path):
    d = decide(tool, args, _auto(), workspace_root=str(tmp_path))
    assert d.behavior == expected, f"{tool} {args} → {d.behavior}（{d.reason}）"


def test_writing_memory_via_file_tools_is_denied_and_memory_tool_is_op_gated(tmp_path, monkeypatch):
    mem = tmp_path / "m"
    monkeypatch.setenv("STUDIO_MEMORY_DIR", str(mem))
    mem.mkdir()
    d = decide("write_file", {"file_path": str(mem / "pref.md"), "text": "x"},
               _auto(), workspace_root=str(tmp_path / "ws"))
    assert d.behavior == "deny" and "USE_MEMORY_TOOL" in d.reason
    assert decide("memory", {"op": "create", "scope": "user", "name": "pref.md"},
                  _auto(), workspace_root=str(tmp_path / "ws")).behavior == "allow"
    assert decide("memory", {"op": "delete", "scope": "user", "name": "pref.md"},
                  _auto(), workspace_root=str(tmp_path / "ws")).behavior == "ask"


# ── §5.2 bash 前缀 ──────────────────────────────────────────────────────────

@_needs_parser
@pytest.mark.parametrize("command,expected", [
    # 只读查看 / 只读数据处理 / git 只读
    ("ls -la",                              "allow"),
    ("cat results/a.tsv",                   "allow"),
    ("head -n 5 a.tsv",                     "allow"),
    ("grep -c PSM out.txt",                 "allow"),
    ("find . -name '*.mzML'",               "allow"),
    ("jq '.ok' out.json",                   "allow"),
    ("awk '{print $1}' a.tsv",              "allow"),
    ("sed 's/a/b/' a.txt",                  "allow"),
    ("git status",                          "allow"),
    ("git log --oneline -5",                "allow"),
    # workspace 内建目录 / 写文件 / 跑项目工具链
    ("mkdir -p out/run1",                   "allow"),
    ("touch out/a.txt",                     "allow"),
    ("cp a.txt out/b.txt",                  "allow"),
    ("python3 analyze.py",                  "allow"),
    ("toppic db.fasta x.msalign",           "deny"),   # platform step tool: run_workflow
    # 删除 / 包安装 / 出网 / git 写 / 解释器 / 无法解析
    ("rm -rf build",                        "ask"),
    ("rmdir build",                         "ask"),
    ("pip install requests",                "ask"),
    ("curl https://pypi.org/simple/",       "ask"),
    ("git clone https://x/y",               "allow"),
    ("git commit -m x",                     "allow"),
    ("git reset --hard",                    "ask"),
    ("git clean -fdx",                      "ask"),
    ("python3 -c 'print(1)'",               "allow"),
    ("bash -c 'echo hi'",                   "allow"),
    ("bash -c 'rm -rf build'",              "ask"),
    ("echo 'unclosed",                      "allow"),
    ("rm -rf 'unclosed",                    "ask"),
    ("weirdtool --x",                       "allow"),
    # 破坏系统 / 提权 / 远程 / git push
    ("sudo ls",                             "deny"),
    ("git push",                            "deny"),
])
def test_bash_table(command: str, expected: str, tmp_path, monkeypatch):
    # 出网档由 m8-b 的部署配置决定；这张表描述「命令类别」本身的档位，
    # 所以把出网通道固定成已配置，否则 network 规则会被降级成 deny。
    monkeypatch.setattr(_bash_rules, "network_profile", lambda: "proxied")
    d = decide("bash", {"commands": command}, _auto(), workspace_root=str(tmp_path))
    assert d.behavior == expected, f"{command!r} → {d.behavior}（{d.reason}）"


# ── §5.3 工作流编辑与运行 ───────────────────────────────────────────────────

@pytest.mark.parametrize("ops,expected", [
    ([{"op": "add_step", "tool": "toppic"}],          "allow"),
    ([{"op": "set_params", "step_id": "s"}],          "allow"),
    ([{"op": "connect", "from": "a", "to": "b"}],     "allow"),
    ([{"op": "disconnect", "from": "a", "to": "b"}],  "allow"),
    ([{"op": "bind_input", "step_id": "s"}],          "allow"),
    ([{"op": "fork_step", "step_id": "s"}],           "allow"),
    ([{"op": "pin_run", "step_id": "s"}],             "allow"),
    ([{"op": "save_template", "name": "x"}],          "ask"),
    ([{"op": "remove_step", "step_id": "s"}],         "allow"),
    ([{"op": "load_template", "template_id": "t"}],   "allow"),
])
def test_workflow_edit_table(ops: list, expected: str):
    d = decide("edit_workflow", {"ops": ops}, _auto(), workspace_root=None)
    assert d.behavior == expected, f"{ops} → {d.behavior}（{d.reason}）"


@pytest.mark.parametrize("tool,args,expected", [
    ("run_workflow",    {"action": "start"},                "allow"),  # Tier 2 medium (quota-checked)
    ("run_workflow",    {"action": "cancel"},               "allow"),  # 停比跑安全
    ("inspect_autosearch",   {"view": "runs"},                   "allow"),
    ("start_autosearch", {"spec": {}},                       "allow"),
    ("control_autosearch",   {"run_id": "r", "action": "pause"}, "allow"),
    ("control_autosearch",   {"run_id": "r", "action": "abort"}, "allow"),
    ("control_autosearch",   {"run_id": "r", "action": "steer"}, "allow"),
    ("control_autosearch",   {"run_id": "r", "action": "resume"}, "allow"),
    ("manage_autosearch",    {"run_id": "r", "action": "delete"},  "ask"),
])
def test_run_and_sweep_table(tool: str, args: dict, expected: str):
    d = decide(tool, args, _auto(), workspace_root=None)
    assert d.behavior == expected, f"{tool} {args} → {d.behavior}（{d.reason}）"


def test_the_quota_still_bites_above_the_limit():
    """放行清单不覆盖硬线：配额满了照样问。"""
    d = decide("run_workflow", {"action": "start"}, _auto(), workspace_root=None,
               facts=PermissionFacts(active_job_count=MAX_ACTIVE_JOBS))
    assert d.behavior == "ask" and d.category == "quota:active_jobs"


def test_save_template_asks_every_call_and_in_mixed_batches():
    """X14 and X19: save_template always asks with category=None, even after grants or in mixed batches."""
    granted = _auto(approved_categories=[
        "op:edit_workflow.save_template",
        "op:edit_workflow.remove_step",
        "op:edit_workflow.load_template",
        "tool:edit_workflow",
    ])
    for ops in (
        [{"op": "save_template", "template_id": "tpl-a"}],
        [{"op": "remove_step", "step_id": "s"}, {"op": "save_template", "template_id": "tpl-a"}],
        [{"op": "load_template", "template_id": "t"}, {"op": "save_template", "template_id": "tpl-a"}],
    ):
        d = decide("edit_workflow", {"ops": ops}, granted, workspace_root=None)
        assert d.behavior == "ask", (ops, d)
        assert d.category is None, (ops, d)
        assert d.code == "every_call", (ops, d)
        assert (d.code_args or {}).get("tool") == "edit_workflow.save_template"


def test_writing_presets_via_file_tools_is_denied_for_dual_roots(tmp_path, monkeypatch):
    """X16: direct file writes to workspace or global preset roots return USE_PRESET_WORKFLOW."""
    ws = tmp_path / "ws"
    ws.mkdir()
    global_presets = tmp_path / "global-presets"
    global_presets.mkdir()
    monkeypatch.setenv("STUDIO_PRESETS_DIR", str(global_presets))

    targets = [
        ("write_file", {"file_path": ".msryzen/presets/forged.yaml", "text": "x"}),
        ("edit_file", {"file_path": str(ws / ".msryzen" / "presets" / "forged.yaml")}),
        ("file_delete", {"file_path": ".msryzen/presets/forged.yaml"}),
        ("write_file", {"file_path": str(global_presets / "forged.yaml"), "text": "x"}),
        ("move_file", {"source_path": "a.yaml", "destination_path": str(global_presets / "b.yaml")}),
    ]
    for tool, args in targets:
        d = decide(tool, args, _auto(), workspace_root=str(ws))
        assert d.behavior == "deny" and "USE_PRESET_WORKFLOW" in d.reason, (tool, args, d)


def test_edit_workflow_rejects_top_level_op_action_and_case_bypasses():
    """P0: top-level op/action fields and uppercase op names cannot bypass approval."""
    from pydantic import ValidationError

    from topdown_agent.agent.tools.edit_workflow import EditWorkflowSchema

    bypasses = [
        {"op": "noop", "ops": [{"op": "save_template", "template_id": "t"}]},
        {"action": "x", "ops": [{"op": "save_template", "template_id": "t"}]},
        {"ops": [{"op": "SAVE_TEMPLATE", "template_id": "t"}]},
        {"ops": [{"op": " Save_Template ", "template_id": "t"}]},
    ]
    for args in bypasses:
        d = decide("edit_workflow", args, _auto(), workspace_root=None)
        assert d.behavior == "ask" and d.category is None and d.code == "every_call", (args, d)
        assert (d.code_args or {}).get("tool") == "edit_workflow.save_template", (args, d)

    for args in (
        {"op": "noop", "ops": [{"op": "remove_step", "step_id": "s"}]},
        {"ops": [{"op": "REMOVE_STEP", "step_id": "s"}]},
    ):
        d = decide("edit_workflow", args, _auto(approval_mode="interactive"), workspace_root=None)
        assert d.behavior == "ask", (args, d)

    for extra_args in (
        {"op": "noop", "ops": [{"op": "add_step", "tool": "topfd"}]},
        {"action": "x", "ops": [{"op": "add_step", "tool": "topfd"}]},
    ):
        with pytest.raises(ValidationError):
            EditWorkflowSchema.model_validate(extra_args)


def test_edit_workflow_policy_follows_the_schema_casefold_and_tuple_ops():
    """P0: ops the schema folds with casefold (long s, Kelvin sign) are judged like their ASCII form."""
    pairs = [
        ("ſave_template", "save_template", {"template_id": "t"}),
        ("remove_ſtep", "remove_step", {"step_id": "s"}),
        ("ſet_params", "set_params", {"step_id": "s", "params": {}}),
        ("Kork_step", "fork_step", {"step_id": "s"}),
        ("ſave_template", "save_template", {"template_id": "t"}),
    ]
    for odd, plain, extra in pairs:
        for ops in ([{"op": odd, **extra}], ({"op": odd, **extra},)):
            got = decide("edit_workflow", {"ops": ops}, _auto(), workspace_root=None)
            want = decide("edit_workflow", {"ops": [{"op": plain, **extra}]}, _auto(), workspace_root=None)
            assert (got.behavior, got.category, got.code) == (want.behavior, want.category, want.code), (odd, got, want)
    d = decide("edit_workflow", {"ops": [{"op": "ſave_template", "template_id": "t"}]}, _auto(), workspace_root=None)
    assert d.behavior == "ask" and (d.code_args or {}).get("tool") == "edit_workflow.save_template"
