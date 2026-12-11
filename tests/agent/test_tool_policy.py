from topdown_agent.agent.tool_registry import (
    TOOL_POLICY, ToolPolicy, policy_for, ALL_TOOL_NAMES,
)
from unittest.mock import MagicMock


def test_policy_covers_all_built_tools():
    from topdown_agent.agent.tools import build_agent_tools
    built = {t.name for t in build_agent_tools(MagicMock())}
    assert built == set(TOOL_POLICY)        # 完全相等（真正的不变量）
    # 变更探测器：新增/删除工具时必须同步这个数字，顺便逼迫作者确认注册表也改了。
    # 39 = 元工具 3（find_tools / edit_workflow / run_workflow）+ bash 1 + uniprot 2
    #      + 文件 8 + 产物 2 + sweep 4 + 知识 10（设计稿 §13.1 的目标数）
    #      + 通用探索 2（python_kernel / terminal，M4 要求 1、2）
    #      + 网页 2（web_fetch / web_search）+ 看图 1（view_image，M4 要求 3、4）
    #      + 可视化 1（visualize，可视化接入设计稿 §3.2）
    #      + 工具管理 1（register_toolpack，agent 发起、审批卡确认的注册）
    #      + 委派 1（task，M2 §4 的子 agent）+ 计划 1（update_plan，M2 §5）
    #      + MCP 1（mcp_call，M6：一个工具通往所有外部 MCP 服务器，目录由
    #        find_tools(op='mcp') 按需披露，不进 bind_tools 也不进 SYSTEM_PROMPT）。
    #      + 展示 1（show_result，M10 §5：把结果摆成预批准组件，D104 补的生产者）。
    assert len(TOOL_POLICY) == 37


def test_orchestration_is_three_meta_tools_plus_bash():
    """The eleven builders, the three runners and the five view tools are gone:
    building is edit_workflow, running is run_workflow, looking is bash."""
    from topdown_agent.agent.tools import build_agent_tools
    names = {t.name for t in build_agent_tools(MagicMock())}
    assert {"find_tools", "edit_workflow", "run_workflow", "bash"} <= names
    assert not any(n.startswith("submit_") for n in names), \
        f"agent 不应再暴露 submit_* 工具：{[n for n in names if n.startswith('submit_')]}"
    retired = {
        "create_draft", "edit_draft", "delete_node", "fork_node",
        "build_pipeline_chain", "edit_canvas_node", "update_draft_dag",
        "expand_tree", "load_template_to_canvas", "build_dag",
        "save_custom_template", "run_draft", "run_dag", "cancel_job",
        "query_job_status", "list_active_jobs", "export_job_context",
        "read_tool_result", "get_node_params", "describe_tool",
        "list_workflows", "suggest_params_inline",
    }
    assert not (names & retired), f"已下线的工具仍在：{sorted(names & retired)}"


def test_risk_and_checks():
    assert policy_for("file_delete").risk == "high"
    assert policy_for("file_delete").boundary_check is True
    assert policy_for("read_file").risk == "low"
    assert policy_for("run_workflow").quota_check is True
    assert policy_for("start_autosearch").quota_check is True


def test_sweep_ops_keep_the_risk_of_the_tools_they_replace():
    from topdown_agent.agent.tool_registry import OP_POLICY
    assert OP_POLICY["control_autosearch.pause"] == ToolPolicy(risk="low")        # pause_sweep_run
    assert OP_POLICY["control_autosearch.resume"] == ToolPolicy(risk="medium", quota_check=True, background="always")
    assert OP_POLICY["control_autosearch.abort"] == ToolPolicy(risk="medium")     # abort_sweep_run
    assert OP_POLICY["control_autosearch.steer"] == ToolPolicy(risk="medium")     # steer_sweep_run
    assert OP_POLICY["control_autosearch.finish"] == ToolPolicy(risk="medium")    # 带验证收尾
    assert OP_POLICY["manage_autosearch.delete"] == ToolPolicy(risk="high")       # manage_autosearch
    # Tool level: the most lenient of pause / resume / steer; the views are read-only.
    assert policy_for("control_autosearch") == ToolPolicy(risk="low")
    assert policy_for("inspect_autosearch") == ToolPolicy(risk="low", read_only=True)
    assert policy_for("manage_autosearch") == ToolPolicy(risk="high")


def test_the_meta_tool_ops_carry_the_risk_of_the_tools_they_replace():
    from topdown_agent.agent.tool_registry import OP_POLICY
    assert OP_POLICY["edit_workflow.remove_step"] == ToolPolicy(risk="medium")
    assert OP_POLICY["run_workflow.start"] == ToolPolicy(
        risk="medium", quota_check=True, boundary_check=True, background="auto",
    )
    assert OP_POLICY["run_workflow.cancel"] == ToolPolicy(risk="medium")      # cancel_job
    assert OP_POLICY["convert_library.start"] == ToolPolicy(risk="medium", boundary_check=True, background="auto")
    assert policy_for("bash").background == "auto"
    assert policy_for("start_autosearch").background == "always"


def test_every_op_policy_names_a_registered_tool():
    from topdown_agent.agent.tool_registry import OP_POLICY
    assert OP_POLICY
    assert {k.split(".", 1)[0] for k in OP_POLICY} <= set(TOOL_POLICY)


# ── read_only 标注（M8 §2.2）─────────────────────────────────────────────────
# 判据：该调用不改变工作区文件、图文档、运行状态、知识库、产物登记中的任何一项。
# 返回网络数据但不落盘算只读。表按设计稿逐个列出，不是从代码反推——反推的断言
# 永远通过，也就永远发现不了漏标。
_READ_ONLY_TOOLS = {
    "read_file", "list_directory", "file_search",       # 只读文件系统
    "find_tools",                                       # 查工具注册表
    "uniprot_search", "uniprot_fetch",                   # 只读网络查询，不落盘
    "load_skill", "ptm_lookup",
    "inspect_autosearch",                                    # 工具自述「无副作用」
    "web_search",                                       # 只读网络查询，不落盘
    "view_image",                                       # 只读一个文件，问一次模型
    "show_result",                                      # 只是把已有结果摆给用户看
    "run_history",                                      # Read-only query over jobs.db run history
}
_WRITING_TOOLS = {
    "convert_library",
    "web_fetch",                                        # 长页面在工作区落一份全文
    "write_file", "edit_file", "copy_file", "move_file", "file_delete",
    "create_artifact", "edit_artifact",
    "edit_workflow",
    "run_workflow", "start_autosearch", "control_autosearch", "manage_autosearch",
    "bash",                                             # 静态保守，逐次由前缀引擎覆盖
    "python_kernel", "terminal",                        # 在沙箱里执行代码 / 起进程
    "visualize",                                        # prepare 写 viewer 的展示库
    "register_toolpack",                                # 装一个全局工具、删工作区草稿
    "task",                                             # 子 agent 只读，但委派本身按写独占
    "update_plan",                                      # 写 state.plan
    "update_goal",                                      # 写目标文件（goal-mode §3.1）
    "mcp_call",                                         # 外部服务器，一律按写处理
    "memory",                                           # Long-term memory CRUD (per-op risk in OP_POLICY)
}


def test_every_tool_is_annotated_read_only_or_not():
    assert _READ_ONLY_TOOLS | _WRITING_TOOLS == set(TOOL_POLICY)
    assert not (_READ_ONLY_TOOLS & _WRITING_TOOLS)
    assert len(_READ_ONLY_TOOLS) == 13 and len(_WRITING_TOOLS) == 24
    for name in sorted(TOOL_POLICY):
        assert policy_for(name).read_only is (name in _READ_ONLY_TOOLS), name


# terminal.read 会清空会话缓冲（不幂等），架构会话 09-15 定为不算只读
# （m4-a 报告 §8.2 方案 b），免得并行门要按 session_id 串行的特例。
# visualize 的三个查询 op 只是读 viewer 的 REST 再拼一条链接，落在只读那一侧；
# prepare 会往展示库里写一份数据集，不是。
_READ_ONLY_OPS: set[str] = {
    "memory.view",
    "ptm_lookup.by_mass",
    "ptm_lookup.protocol",
    "convert_library.status",
    "visualize.status", "visualize.list", "visualize.open",
    "register_toolpack.catalog", "register_toolpack.help", "register_toolpack.plan", "register_toolpack.detect",
}


def test_every_op_is_annotated_read_only_or_not():
    from topdown_agent.agent.tool_registry import OP_POLICY
    assert OP_POLICY["run_workflow.accept_and_continue"].risk == "low"
    assert len(OP_POLICY) == 44
    assert OP_POLICY["run_workflow.resume"].risk == "low"
    assert _READ_ONLY_OPS <= set(OP_POLICY)
    for key, pol in OP_POLICY.items():
        assert pol.read_only is (key in _READ_ONLY_OPS), key


def test_op_policy_read_only_matches_its_tool():
    """登记 op 会整条替换工具策略：给只读工具加 op 条目时若忘了 read_only=True，
    一个只读工具就会悄悄变成写工具。"""
    from topdown_agent.agent.tool_registry import OP_POLICY
    for key, pol in OP_POLICY.items():
        tool = key.split(".", 1)[0]
        if policy_for(tool).read_only:
            assert pol.read_only is True, f"{key} 属于只读工具 {tool}，必须显式标 read_only=True"


def test_the_general_exploration_tools_ask_before_executing_code():
    """python_kernel.exec and terminal.open are Tier 2 medium inside the sandbox; bash keeps high static fallback."""
    from topdown_agent.agent.tool_registry import OP_POLICY
    assert policy_for("bash").risk == "high"
    assert OP_POLICY["python_kernel.exec"].risk == "medium"
    assert OP_POLICY["terminal.open"].risk == "medium"
    assert policy_for("python_kernel").risk == "medium"
    assert policy_for("terminal").risk == "medium"


def test_a_terminal_read_is_allowed_without_asking(tmp_path):
    """起会话问一次之后，取输出不该再打断用户。"""
    from topdown_agent.agent import permissions
    decision = permissions.decide(
        "terminal", {"action": "read", "session_id": "t-0"},
        {"approval_mode": "auto"}, workspace_root=str(tmp_path))
    assert decision.behavior == "allow"
    # 不打断 ≠ 只读：read 清空会话缓冲，对并行门不算只读（见 tool_registry 注释）。
    assert permissions.is_read_only("terminal", {"action": "read"}) is False
    assert permissions.is_read_only("terminal", {"action": "write"}) is False
    assert permissions.is_read_only("python_kernel", {"action": "exec"}) is False


def test_read_only_defaults_to_false():
    assert ToolPolicy().read_only is False


def test_the_web_tools_split_on_whether_they_touch_the_workspace() -> None:
    """m8-a §3 的判据是「这一次调用改没改工作区文件…；返回网络数据但不落盘算只读」，
    §10 又说出网的 bash 命令按写处理更安全。两个网页工具刚好落在这条线的两边，
    所以把理由写下来，而不是让下一个人再判一次：

    * ``web_fetch`` 长页面会在工作区留一份全文 —— 改了工作区文件，非只读。
      它也是 §10 那条「出网有副作用」的口径下更保守的一侧。
    * ``web_search`` 只调部署自己的 SearXNG，拿回摘要，不落盘 —— 与已在册的
      ``uniprot_search`` / ``uniprot_fetch`` 同类，只读。
    """
    assert policy_for("web_fetch").read_only is False
    assert policy_for("web_search").read_only is True
    assert policy_for("uniprot_search").read_only is True   # 对照物，同类同标注


def test_view_image_is_read_only_but_still_asks_in_interactive_mode() -> None:
    """看图不改任何东西，但它把一个文件的内容发给模型提供方。read_only 回答的是
    「能不能和别的只读调用并行」，risk 回答的是「要不要问一次」——这里两者刻意
    不同向。"""
    assert policy_for("view_image").read_only is True
    assert policy_for("view_image").risk == "medium"
    assert policy_for("view_image").boundary_check is True


def test_the_two_m2b_tools_are_registered_as_writes_for_different_reasons() -> None:
    """`task` and `update_plan` are registered as non-read-only for different reasons:

    * `task` isolates delegation in the parallel gate and has profile-level
      `OP_POLICY` entries (`task.investigate`, `task.integrate_tool`).
    * `update_plan` writes `state["plan"]` and has no op-level `OP_POLICY` entry.
    """
    assert policy_for("task") == ToolPolicy(risk="medium")
    assert policy_for("update_plan") == ToolPolicy(risk="low")
    from topdown_agent.agent.tool_registry import OP_POLICY
    assert not [k for k in OP_POLICY if k.split(".", 1)[0] == "update_plan"]
