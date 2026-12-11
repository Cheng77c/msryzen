"""Centralized tool policy registry.

Single source for the risk / boundary / quota policy of every tool the agent
can call, and for the per-operation policy of the tools that take one.

The ``submit_*`` name table that used to live here is gone: the agent no
longer has a tool per mass-spec tool. It builds a workflow with
``edit_workflow`` and runs it with ``run_workflow`` (design §13.1), so there
is no per-tool schema to map back to a runtime name.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class ToolPolicy:
    risk: Literal["low", "medium", "high"] = "low"
    boundary_check: bool = False
    quota_check: bool = False
    # 这次调用是否不改变工作区文件、图文档、运行状态、知识库、产物登记中的任何
    # 一项（返回网络数据但不落盘算只读）。默认 False = 保守：漏标一个只读工具
    # 只会少一点并行，漏标一个写工具会让并行门把写操作并发出去。
    read_only: bool = False
    background: Literal["never", "auto", "always"] = "never"


# 注释里的分组（core/file/...）仅为可读性分块，无运行时含义。
TOOL_POLICY: dict[str, ToolPolicy] = {
    # ── core (常驻) ─────────────────────────────────────────────────────────
    "find_tools":             ToolPolicy(risk="low", read_only=True),
    "uniprot_search":         ToolPolicy(risk="low", read_only=True),
    "uniprot_fetch":          ToolPolicy(risk="low", read_only=True),
    # 编排元工具：工具级取最宽松的一档，逐操作的风险登记在 OP_POLICY。
    "edit_workflow":          ToolPolicy(risk="low"),
    "run_workflow":           ToolPolicy(risk="medium", quota_check=True),

    # ── file ────────────────────────────────────────────────────────────────
    "read_file":              ToolPolicy(risk="low",    boundary_check=True, read_only=True),
    "write_file":             ToolPolicy(risk="medium", boundary_check=True),
    "edit_file":              ToolPolicy(risk="medium", boundary_check=True),
    "list_directory":         ToolPolicy(risk="low",    boundary_check=True, read_only=True),
    "file_search":            ToolPolicy(risk="low",    boundary_check=True, read_only=True),
    "convert_library":        ToolPolicy(risk="medium", boundary_check=True),
    "copy_file":              ToolPolicy(risk="medium", boundary_check=True),
    "move_file":              ToolPolicy(risk="medium", boundary_check=True),
    "file_delete":            ToolPolicy(risk="high",   boundary_check=True),

    # ── artifact ────────────────────────────────────────────────────────────
    "create_artifact":        ToolPolicy(risk="low"),
    "edit_artifact":          ToolPolicy(risk="low"),

    # ── exec ────────────────────────────────────────────────────────────────
    # high risk → asked once per thread; the bwrap sandbox is the real boundary,
    # this gate exists for the user's awareness and ability to interrupt.
    # read_only=False is the static, conservative answer; a single call is judged
    # command-by-command by the prefix engine (agent/bash_rules.py), which is what
    # permissions.is_read_only("bash", args) actually consults.
    "bash":                   ToolPolicy(risk="high", background="auto"),

    # General exploration (M4): sandboxed default is medium so auto allows and
    # interactive asks; OP_POLICY overrides safe ops like reset/read/close to low.
    "python_kernel":          ToolPolicy(risk="medium"),
    "terminal":               ToolPolicy(risk="medium"),

    # ── sweep ────────────────────────────────────────────────────────────────
    # 11 → 4。各 action 的级别沿用被取代的旧工具，登记在 OP_POLICY；
    # control_autosearch 的工具级取 pause / resume / steer 中最宽松的一级。
    "start_autosearch":          ToolPolicy(risk="medium", quota_check=True, boundary_check=True, background="always"),
    "inspect_autosearch":            ToolPolicy(risk="low", read_only=True),
    "control_autosearch":            ToolPolicy(risk="low"),
    "manage_autosearch":             ToolPolicy(risk="high"),

    # ── knowledge ────────────────────────────────────────────────────────────
    "load_skill":                   ToolPolicy(risk="low", read_only=True),
    "memory":                       ToolPolicy(risk="low"),
    "run_history":                  ToolPolicy(risk="low", read_only=True),
    "ptm_lookup":                   ToolPolicy(risk="low", read_only=True),

    # ── web / vision ─────────────────────────────────────────────────────────
    # web_fetch 拉的是外部的、不可信的正文，长页面还会在工作区落一份全文 —— 按
    # §3 的判据（改了工作区文件）不是只读，也与 m8-a §10 对出网命令的口径一致。
    # medium 而不是 high：白名单已经是硬门（只有管理员列过的域名到得了），auto
    # 下每次都问的代价与它挡住的风险不成比例。
    "web_fetch":              ToolPolicy(risk="medium"),
    # 搜索只调部署自己的 SearXNG，固定端点、不落盘 —— 与 uniprot_search 同类。
    "web_search":             ToolPolicy(risk="low", read_only=True),
    # 看图不改任何东西，但会把一个文件的内容发给模型提供方：interactive 下问一次
    # 是对的，所以是 medium 不是 low。boundary_check 让工作区外的图先过提权。
    "view_image":             ToolPolicy(risk="medium", boundary_check=True, read_only=True),

    # ── 可视化 ───────────────────────────────────────────────────────────────
    # 工具级取**最保守**的一档（prepare 会写 viewer 的库），只在 action 缺失或
    # 未登记时兜底；三个只读 op 登记在 OP_POLICY。risk=low：不出网、不动工作区
    # 里的任何文件，写的是一个可重建的展示库。
    "visualize":              ToolPolicy(risk="low"),

    # ── 展示（M10 §5）────────────────────────────────────────────────────────
    # 只把已经拿到的结果摆给用户看：不出网、不碰工作区文件、不动运行状态，
    # 所以是只读。**不登记 op 级策略**——三个 op 全是只读，而登记一条就得逐条
    # 显式写 read_only=True，漏一条会把只读工具悄悄变成写工具（见下方 OP_POLICY
    # 开头那段陷阱说明）。
    "show_result":            ToolPolicy(risk="low", read_only=True),

    # ── 计划（M2 §5）─────────────────────────────────────────────────────────
    # 它写 state，所以不是只读：并行门给它独占一段，免得同批两个 update_plan 争
    # 最后写者。risk=low —— 改的只是 agent 自己的步骤清单，机器上没有任何东西
    # 因此改变，auto 与 interactive 两档都不该为它打断用户。
    "update_plan":            ToolPolicy(risk="low"),
    "update_goal":            ToolPolicy(risk="low"),

    # ── 委派（M2 §4）─────────────────────────────────────────────────────────
    # 子 agent 只拿得到只读工具，但 task 本身按写登记：并行门因此给它独占一段，
    # v1 不并行委派（N 个子 agent 同时烧模型配额，收益未验证）。medium 而不是
    # low —— 它自己起一轮模型调用，interactive 下值得问一次。
    "task":                   ToolPolicy(risk="medium"),

    # ── 工具管理 ─────────────────────────────────────────────────────────────
    # 把工作区草稿注册成全局工具：对所有对话生效，并删掉草稿。high 让 auto 下
    # 也问；每次调用都问、批准不留会话授权，见 permissions._ASK_EVERY_CALL。
    "register_toolpack":      ToolPolicy(risk="high"),

    # ── MCP（M6）────────────────────────────────────────────────────────────
    # 一个工具通往所有外部 MCP 服务器。工具级 high 是兜底：真正判这次调用的是
    # agent/mcp/policy.py，它按 `mcp_call.<server>.<tool>` 逐工具给出策略与审批
    # 类别（未配置风险默认 high）。**不登记 OP_POLICY**——MCP 工具是运行时发现
    # 的，写不进静态表，而 `_effective_policy` 对未登记的 op 会退回工具级，正是
    # 那条退路让「批准一个 MCP 工具」变成了「批准全部」。
    # read_only=False 且不可配置：并行门按它决定并发，而服务器自述的
    # readOnlyHint 是被看管者自己的说法，只配用在审批卡文案上。
    "mcp_call":               ToolPolicy(risk="high"),
}

# ── (tool, op) 策略 ─────────────────────────────────────────────────────────
# 键为 "<tool>.<op>"，op 取调用参数的 action 或 op；edit_workflow 一次带一批
# ops，由其中最高风险的一条决定。命中时整条策略（risk / quota_check /
# boundary_check / read_only）都**整条**取这里，审批类别也按这个键记；未登记的
# op 回落到 TOOL_POLICY。不放进 TOOL_POLICY：那里的键须与组装出的工具一一对应。
#
# 陷阱：整条替换意味着给一个只读工具登记 op 时必须显式写 read_only=True，否则
# 默认 False 会把只读工具变成写工具（并行门会因此少并行，或更糟，反过来）。
# test_op_policy_read_only_matches_its_tool 守住这一点。
OP_POLICY: dict[str, ToolPolicy] = {
    "memory.view":            ToolPolicy(risk="low", read_only=True),
    "memory.create":          ToolPolicy(risk="low"),
    "memory.str_replace":     ToolPolicy(risk="low"),
    "memory.delete":          ToolPolicy(risk="high"),
    "ptm_lookup.by_mass":     ToolPolicy(risk="low", read_only=True),
    "ptm_lookup.protocol":    ToolPolicy(risk="low", read_only=True),
    "convert_library.start":  ToolPolicy(risk="medium", boundary_check=True, background="auto"),
    "convert_library.status": ToolPolicy(risk="low", boundary_check=True, read_only=True),
    "convert_library.cancel": ToolPolicy(risk="low", boundary_check=True),
    # sweep：停与改下一轮指令自动放行，重新占资源要问（M8 §5.3，用户已批）
    "control_autosearch.pause":      ToolPolicy(risk="low"),
    # Tier 2 (medium) with quota check: auto allows within quota.
    "control_autosearch.resume":     ToolPolicy(risk="medium", quota_check=True, background="always"),
    "control_autosearch.abort":      ToolPolicy(risk="medium"),
    "control_autosearch.steer":      ToolPolicy(risk="medium"),
    "control_autosearch.finish":     ToolPolicy(risk="medium"),                    # 带验证收尾：停探索、跑留出验证
    "manage_autosearch.delete":      ToolPolicy(risk="high"),                      # manage_autosearch 现状
    # Workflow editing: step removal and template load are medium risk (auto allows, interactive asks).
    "edit_workflow.remove_step": ToolPolicy(risk="medium"),
    "edit_workflow.load_template": ToolPolicy(risk="medium"),
    # Issuing a reusable template persists beyond the session and requires explicit approval.
    "edit_workflow.save_template": ToolPolicy(risk="high"),
    # Tier 2 (medium): auto mode allows within quota (1c asks if at limit); cancel stops work cleanly.
    "run_workflow.start":        ToolPolicy(risk="medium", quota_check=True, boundary_check=True, background="auto"),
    "run_workflow.cancel":       ToolPolicy(risk="medium"),
    # Partial-failure continuation: retry/accept/resume are low risk; excluding samples is medium risk.
    "run_workflow.retry_failed": ToolPolicy(risk="low"),
    "run_workflow.exclude_and_continue": ToolPolicy(risk="medium"),
    "run_workflow.accept_and_continue": ToolPolicy(risk="low"),
    "run_workflow.resume": ToolPolicy(risk="low"),
    # Tier 2 (medium): auto mode allows in all profiles; unsandboxed interactive asks per call (1e).
    "python_kernel.exec":        ToolPolicy(risk="medium"),
    # 只丢弃 agent 自己的会话变量，机器上没有别的东西因此改变。
    "python_kernel.reset":       ToolPolicy(risk="low"),
    # Tier 2 (medium) in sandboxed mode; non-empty command also passes bash_rules in permissions.
    "terminal.open":             ToolPolicy(risk="medium"),
    # 会话的命令在 open 时已经批准过，续写 stdin 是那次批准的延续。
    "terminal.write":            ToolPolicy(risk="medium"),
    # 取已经产生的输出。它会清空该会话的待读缓冲——不是幂等读：同一个会话上
    # 并发两次 read 会把输出分成两半。所以对并行门它**不算只读**（宁可少并发
    # 一次，也不给并行门留一个按 session_id 串行的特例）；风险仍是 low，
    # auto 模式下不打断。架构会话 09-15 定（m4-a 报告 §8.2 的方案 b）。
    "terminal.read":             ToolPolicy(risk="low"),
    # 停掉自己起的会话；停比起安全。
    "terminal.close":            ToolPolicy(risk="low"),
    # 可视化：导入会往 viewer 的展示库里写一份数据集（可重建，不改工作区文件），
    # 所以非只读但仍是 low；另外三个 op 只是读回来拼一条链接，是只读。
    "visualize.prepare":         ToolPolicy(risk="low", boundary_check=True),
    "visualize.adapt":           ToolPolicy(risk="low", boundary_check=True),
    "visualize.status":          ToolPolicy(risk="low", read_only=True),
    "visualize.list":            ToolPolicy(risk="low", read_only=True),
    "visualize.open":            ToolPolicy(risk="low", read_only=True),
    "register_toolpack.check":   ToolPolicy(risk="medium"),
    # Onboarding steps that only read the registry or the disk, or draft in the workspace
    # (05-tool-packs §6.3); acquire/link/register/remove/reopen keep the tool's ask-every-call.
    "register_toolpack.catalog":  ToolPolicy(risk="low", read_only=True),
    "register_toolpack.help":     ToolPolicy(risk="low", read_only=True),
    "register_toolpack.plan":     ToolPolicy(risk="low", read_only=True),
    "register_toolpack.detect":   ToolPolicy(risk="low", read_only=True),
    "register_toolpack.scaffold": ToolPolicy(risk="low"),
    "register_toolpack.verify":   ToolPolicy(risk="medium"),
    "task.investigate":          ToolPolicy(risk="medium", background="never"),
    "task.integrate_tool":       ToolPolicy(risk="medium", background="auto"),
}

ALL_TOOL_NAMES: frozenset[str] = frozenset(TOOL_POLICY)
#: register_toolpack actions that need no approval card; every other action asks on every call.
TOOLPACK_ACTIONS_WITHOUT_APPROVAL: frozenset[str] = frozenset({
    "catalog", "help", "plan", "detect", "scaffold", "verify", "check",
})
#: Approval-gated actions the integrate_tool sub-agent may propose; the parent issues them through approval.
PROPOSABLE_ACTIONS: frozenset[str] = frozenset({"acquire", "link"})
#: Of those, the ones that run the program (an example or start-up run); the sandbox tier may
#: relax them like run_workflow.start, so approval_tiers derives its downgrades from this set.
TOOLPACK_SANDBOX_RUN_ACTIONS: frozenset[str] = frozenset({"check", "verify"})


def policy_for(name: str) -> ToolPolicy:
    return TOOL_POLICY[name]
