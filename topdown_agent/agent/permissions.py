from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from topdown_agent.agent import approval_tiers, bash_rules, bash_targets, inplace_guard, sensitive_paths
from topdown_agent.agent.mcp import policy as mcp_policy
from topdown_agent.agent.tool_registry import OP_POLICY, TOOL_POLICY, TOOLPACK_ACTIONS_WITHOUT_APPROVAL, ToolPolicy
from topdown_agent.repos import artifacts as artifact_repos
from topdown_agent.runtime import memory_paths
from topdown_agent.runtime.memory.path_scope import Category, classify_path
from topdown_agent.service import permission_settings
from topdown_agent.workspace.layout import REGISTRY_DIR
from topdown_agent.workspace.ledger import customer_overwrite
from topdown_agent.workspace.paths import PathResolutionError, resolve_host

MAX_ACTIVE_JOBS = 20   # 极简线程级配额：单线程并发活跃作业上限

# 各工具的"路径参数名"（boundary_check 用；可能多个，全部要查）
_PATH_ARGS: dict[str, list[str]] = {
    "read_file": ["file_path"],
    "write_file": ["file_path"],
    "ptm_lookup": ["output_path"],
    "uniprot_search": ["output_path"],
    "edit_file": ["file_path"],
    "file_delete": ["file_path"],
    "list_directory": ["dir_path"],
    "file_search": ["dir_path"],
    "convert_library": ["source_path", "output_path"],
    "copy_file": ["source_path", "destination_path"],
    "move_file": ["source_path", "destination_path"],
    # 看一张工作区外的图要先提权：读本身是开放的（m8-a §7.4），但这一个
    # 工具还会把文件内容发给模型提供方，那一步值得问一次。
    "view_image": ["file_path"],
    "register_toolpack": ["scan_dir", "program_path", "archive_path"],  # host paths it reads and hashes
}
# Operations that gate specific path parameters when boundary_check is enabled.
_PATH_ARG_OPS: dict[str, set[str]] = {
    "run_workflow.datasets": {"start"},
    "run_workflow.annotation_path": {"start"},
    "visualize.path": {"prepare", "adapt"},
}
# 上面这些路径参数里会造成写入（或删除）的那些；其余都是读（copy 的来源也是读）。
# 项目外的读默认放行，项目外的写要申请（设计稿「2026-10 项目模型与读写分层」）。
_WRITE_PATH_ARGS: dict[str, tuple[str, ...]] = {
    "write_file":  ("file_path",),
    "ptm_lookup": ("output_path",),
    "uniprot_search": ("output_path",),
    "edit_file":   ("file_path",),
    "file_delete": ("file_path",),
    "convert_library": ("output_path",),
    "copy_file":   ("destination_path",),
    "move_file":   ("source_path", "destination_path"),   # 搬走来源 = 删掉它
}
# 项目外读也要问的工具：看图会把文件内容发给模型提供方。
_READ_ASK_OUTSIDE = {"view_image"}
_DESTRUCTIVE = {"delete_node", "file_delete"}
# 每次调用都要人点头、批准不记会话授权的工具：注册一个全局工具对所有对话生效，
# 批准注册 A 不等于批准注册 B。
_ASK_EVERY_CALL = {"register_toolpack"}
# Per-operation calls that always require explicit approval with no session grant.
_ASK_EVERY_CALL_OPS = frozenset({"edit_workflow.save_template"})

_FILE_WRITE  = {"write_file", "edit_file", "ptm_lookup", "uniprot_search"}

# Copy and move overwrite their destination. The source still goes through the boundary checks.
_WRITE_TARGET_ARGS: dict[str, str] = {
    "write_file": "file_path",
    "ptm_lookup": "output_path",
    "uniprot_search": "output_path",
    "edit_file": "file_path",
    "convert_library": "output_path",
    "copy_file": "destination_path",
    "move_file": "destination_path",
}

@dataclass(frozen=True)
class PermissionDecision:
    behavior: Literal["allow", "deny", "ask"]
    reason: str
    category: str | None = None        # 会话记忆 key
    updated_input: dict | None = None
    # 询问的理由代码与参数（ASK_REASONS）：审批卡按它们在前端词典里渲染。
    code: str | None = None
    code_args: dict[str, Any] | None = None
    demo_sandbox_plan: dict | None = None


# 进审批卡的「询问」理由：稳定代码 → 中文模板。卡片按代码 + 参数在前端词典里渲染
# （B28：英文界面曾原样显示这里的中文）；`reason` 仍是同一模板填好的中文，给日志、
# 模型侧与旧前端。前端 zh 词典的 approval.reason.<code> 必须与这里逐字一致，
# 中文界面的文案才不变（tests/agent/test_permission_reason_codes.py 盯着）。
ASK_REASONS: dict[str, str] = {
    "unregistered_tool": "{tool} 没有登记权限策略，需确认",
    "outside_workspace": "{tool} 申请写入项目文件夹外的路径 {path}；批准后本对话内可写入 {scope}",
    "outside_workspace_read": "{tool} 读取项目文件夹外的路径 {path}；批准后本对话内可读取 {scope}",
    "destructive":       "{tool} 为破坏性操作，需确认",
    "quota_active_jobs": "活跃作业已达上限 {limit}，再提交需确认",
    "every_call":        "{tool} 对所有对话生效，每次都需确认",
    "high_risk_auto":    "{tool} 高危，自动模式下仍需确认",
    "needs_approval":    "{tool} 需审批",
    "overwrite_file":    "{tool} 将覆盖已有文件 {path}，需确认",
    "bash_overwrite":    "Shell 命令将覆盖已有文件 {path}，需确认",
    # bash：detail 是规则表或解析器给的中文说明，英文词典不引用它。
    "bash_unparsed":     "{detail}",
    "bash_command":      "`{command}`：{detail}",
    "bash_commands":     "`{command}`：{detail}（本次还有 {more} 条命令同样需要确认）",
    "unsandboxed_code":  "{tool} 在本机直接执行代码（桌面档没有沙箱），批准后以当前用户的全部权限运行，每次都需确认",
}


def _ask(code: str, category: str | None, **args: Any) -> PermissionDecision:
    return PermissionDecision("ask", ASK_REASONS[code].format(**args), category,
                              code=code, code_args=args)


# Writing under these paths rewrites the tool registry's configuration: the MCP
# server list (which decides the binary the client executes), the tool switches,
# the user packs. A global directory is no protection by itself: a thread's
# workspace is any folder the user picked (`sandbox.py:266-271`), and the picker
# opens on `$STUDIO_WORKSPACE` (`api/browse.py:33-37`), the level the registry
# lives under. Pick it and the config sits inside the workspace, boundary_check
# passes, and the write degrades to an ordinary medium-risk one.
#
# So this is a hard refusal regardless of mode or session grants, never
# elevated (as in §1a): elevation reaches data elsewhere, it does not rewrite the
# config that decides whether this call may happen. Covers the path arguments
# that write; reads pass, as the files hold no credentials (`mcp-servers.json`
# env takes ${VAR} references only). A move's source is refused: moving deletes.
_CONFIG_WRITE_ARGS: dict[str, tuple[str, ...]] = {
    "write_file":  ("file_path",),
    "ptm_lookup": ("output_path",),
    "uniprot_search": ("output_path",),
    "edit_file":   ("file_path",),
    "file_delete": ("file_path",),
    "copy_file":   ("destination_path",),
    "move_file":   ("source_path", "destination_path"),
}


def _protected_config_denial(
    tool_name: str, args: dict, workspace_root: str | None
) -> PermissionDecision | None:
    """A write that changes the tool registry's configuration -> deny; else None.

    `bash`, `python_kernel` and `terminal` go through the sandbox rather than
    these path arguments; their counterpart is the registry entry in
    `service/sandbox.py`'s `DEFAULT_DENY_WRITE_WORKSPACE`, next to `.mcp.json`,
    which is there for the same reason.
    """
    for _arg, raw in approval_tiers.iter_path_values(
            tool_name, args, _CONFIG_WRITE_ARGS.get(tool_name, ()), _PATH_ARG_OPS):
        if "\x00" in raw:
            continue
        resolved = approval_tiers.resolve_with_fallback(raw, workspace_root) if workspace_root else Path(raw)
        if mcp_policy.is_protected_config(resolved):
            return PermissionDecision(
                "deny",
                f"{tool_name} cannot write {raw}: {REGISTRY_DIR} holds the "
                "configuration that decides which tools and MCP servers may run, "
                "and it is changed from the settings page, not by the agent",
            )
    return None


def _sensitive_denial(tool_name: str, args: dict,
                      workspace_root: str | None,
                      elevated_paths: Iterable[str] = ()) -> PermissionDecision | None:
    """文件工具的任一路径参数指向凭据 / 密钥 / 本产品密钥与状态库 → deny。

    各档、读写都适用，无视 mode 与会话授权，不给提权入口：项目外开放只读之后，
    这是读那一侧唯一的硬边界。copy 的来源也在内——「读出来再写进项目」是同一次读。
    file_search 的 pattern 拼到 dir_path 后一起比，pattern 里不许出现 `..`。
    """
    if not (arg_names := approval_tiers.path_args_for(tool_name, _PATH_ARGS)):
        return None
    raws = approval_tiers.iter_path_values(
        tool_name, args, arg_names, _PATH_ARG_OPS)
    if tool_name == "file_search":
        pattern = args.get("pattern")
        if isinstance(pattern, str) and pattern:
            if ".." in pattern.replace("\\", "/").split("/"):
                return PermissionDecision(
                    "deny", "file_search pattern must not contain '..': search from the "
                            "directory you mean with dir_path instead")
            raws.append(("pattern", os.path.join(str(args.get("dir_path") or "."), pattern)))
    if (
        tool_name in {"copy_file", "move_file"}
        and isinstance(src := args.get("source_path"), str)
        and isinstance(dst := args.get("destination_path"), str)
        and src and "\x00" not in src + dst
    ):
        dst_eff = dst or "."
        dst_path = approval_tiers.resolve_with_fallback(dst_eff, workspace_root) if workspace_root else Path(dst_eff)
        trailing_sep = dst_eff.endswith(("/", "\\"))
        src_lex = os.path.normpath(src.rstrip("/\\").replace("\\", "/"))
        src_res = approval_tiers.resolve_with_fallback(src, workspace_root) if workspace_root else Path(src)
        bases = dict.fromkeys((Path(src_lex).name, src_res.name))
        if trailing_sep or os.path.isdir(dst_path):
            raws.extend(
                ("destination_path", f"{dst_eff}{b}" if trailing_sep else os.path.join(dst_eff, b))
                for b in bases if b not in ("", ".", "..")
            )
    extra_roots = tuple(elevated_paths)
    for _arg, raw in raws:
        hit = sensitive_paths.sensitive_reference(raw, workspace_root=workspace_root, writable_roots=extra_roots)
        if hit == "\x00":
            return PermissionDecision(
                "deny", f"{tool_name} cannot access this path: it contains an illegal character "
                        "(NUL). Use a valid path.")
        if hit:
            return PermissionDecision(
                "deny", f"{tool_name} cannot access {raw}: it is a credential or secret "
                        f"location ({hit}). This is refused in every mode and cannot be "
                        "approved; do not retry it, continue without that file.")
    return None


def _isolation_denial(tool_name: str, args: dict,
                      workspace_root: str | None) -> PermissionDecision | None:
    """沙箱档：别的对话的工作区 → deny（读写都是）。

    沙箱档是多用户 / 服务器部署，别的对话的工作区属于别的用户；bash 沙箱把它们
    遮掉（`sandbox.masked_thread_workspace` 是同一条规则），文件工具也不能读。
    桌面档是同一个人的本机数据，不拦。记忆根（agent 自己的知识库）不算。
    """
    arg_names = approval_tiers.path_args_for(tool_name, _PATH_ARGS)
    if not workspace_root or bash_rules.unsandboxed() or not arg_names:
        return None
    from topdown_agent.service import sandbox
    mem = memory_paths.memory_root()
    for _arg, raw in approval_tiers.iter_path_values(
            tool_name, args, arg_names, _PATH_ARG_OPS):
        resolved = approval_tiers.resolve_host_path(raw, workspace_root)
        if resolved is None:
            return PermissionDecision(
                "deny", f"{tool_name} cannot access {raw}: the path could not be resolved cleanly.")
        if approval_tiers.targets_within(resolved, [mem]):
            continue
        if sandbox.masked_thread_workspace(str(resolved), workspace_root):
            return PermissionDecision(
                "deny", f"{tool_name} cannot access {raw}: it belongs to another "
                        "conversation's project folder, which is isolated on this "
                        "deployment (the shell cannot see it either). Ask the user to "
                        "upload or expose the files you need.")
    return None


def _protected_subpath_denial(tool_name: str, args: dict, workspace_root: str | None,
                              elevated: list[str]) -> PermissionDecision | None:
    """项目文件夹里写了就等于日后执行代码的那几处（`.git/hooks`、`.git/config`、
    `.mcp.json`、`.claude/commands` ……）→ deny。

    与 bash 沙箱的 `DEFAULT_DENY_WRITE_WORKSPACE` 同一份清单：项目是可写根，但这几处
    在可写根里也只读（Codex workspace-write 对 `.git` / `.codex` 同样处理）。以前只有
    bash 被挡，write_file 照写。已批准的项目外可写目录同样是可写根，一并保护。
    """
    if not workspace_root:
        return None
    from topdown_agent.service.sandbox import DEFAULT_DENY_WRITE_WORKSPACE
    roots = [Path(workspace_root).resolve()]
    for r in elevated:
        try:
            roots.append(Path(r).resolve())
        except (OSError, RuntimeError):
            continue
    for _arg, raw in approval_tiers.iter_path_values(
            tool_name, args, _WRITE_PATH_ARGS.get(tool_name, ()), _PATH_ARG_OPS):
        target = approval_tiers.resolve_with_fallback(raw, workspace_root)
        for root in roots:
            try:
                parts = tuple(p.lower() for p in target.relative_to(root).parts)
            except ValueError:
                continue
            for entry in DEFAULT_DENY_WRITE_WORKSPACE:
                ep = tuple(entry.lower().split("/"))
                if parts[:len(ep)] == ep:
                    return PermissionDecision(
                        "deny", f"{tool_name} cannot write {raw}: {entry} inside a writable "
                                "folder is read-only for the agent (changing it would run "
                                "code later). Choose another destination.")
    return None


def _write_grant_root(resolved: Path, workspace_root: str) -> Path | None:
    """项目外写入批准后，本对话记住的可写前缀：目标所在的目录。

    目标本身是已有目录时就是它。那个目录太宽——家目录及其祖先、盘符根 / 文件系统
    根、本项目文件夹的祖先（会把别的项目一起放开）——时只记这一个文件；目标本身
    就是这样的目录时返回 None（调用方拒绝：对 `/` 申请写入，批准后就是整盘可写）。
    """
    try:
        home: Path | None = Path.home().resolve()
    except (OSError, RuntimeError):
        home = None
    ws = Path(workspace_root).resolve()

    def too_broad(p: Path) -> bool:
        return (p == Path(p.anchor) or p == ws or p in ws.parents
                or (home is not None and (p == home or p in home.parents)))

    candidate = resolved if resolved.is_dir() else resolved.parent
    if not too_broad(candidate):
        return candidate
    if resolved.is_dir() or too_broad(resolved):
        return None
    return resolved


def _memory_write_decision(tool_name: str, args: dict, workspace_root: str | None) -> PermissionDecision | None:
    return approval_tiers.memory_write_decision(
        tool_name, args, workspace_root,
        (_WRITE_PATH_ARGS, _FILE_WRITE, _PATH_ARGS), PermissionDecision,
    )


def _preset_write_decision(tool_name: str, args: dict, workspace_root: str | None) -> PermissionDecision | None:
    return approval_tiers.preset_write_decision(
        tool_name, args, workspace_root,
        (_WRITE_PATH_ARGS, _FILE_WRITE, _PATH_ARGS), PermissionDecision,
    )


def _every_call_op(tool_name: str, args: dict) -> str | None:
    """Return the first op policy key that must ask on every call, or None."""
    for op_key in _policy_keys(tool_name, args):
        if op_key in _ASK_EVERY_CALL_OPS:
            return op_key
    return None


def _overwrite_decision(tool: str, relative: str | None, state: dict) -> PermissionDecision | None:
    if relative is None:
        return None
    category = f"overwrite:{relative}"
    if _granted(state, category):
        return PermissionDecision("allow", "本会话已批准覆盖该文件", category)
    return _ask("overwrite_file", category, tool=tool, path=relative)


def _file_overwrite(
    tool: str, args: dict, workspace_root: str, thread_id: str | None, state: dict,
) -> PermissionDecision | None:
    if tool == "convert_library" and (args.get("action") or "start") != "start":
        return None
    field = _WRITE_TARGET_ARGS.get(tool)
    raw = args.get(field) if field else None
    if not isinstance(raw, str) or not raw:
        return None
    try:
        root = resolve_host(Path(workspace_root))
        target = root / raw
        source = args.get("source_path")
        if tool in {"copy_file", "move_file"} and isinstance(source, str) and source and target.is_dir():
            target /= resolve_host(root / source).name
        relative = customer_overwrite(root, target, thread_id)
    except (OSError, PathResolutionError):
        return _ask("overwrite_file", None, tool=tool, path=raw)
    return _overwrite_decision(tool, relative, state)


def _artifact_overwrite(
    args: dict, workspace_root: str, thread_id: str | None, state: dict,
) -> PermissionDecision | None:
    """Gate edit_artifact write-back to an unrecorded customer file."""
    artifact_id = args.get("artifact_id")
    if not isinstance(artifact_id, str) or not artifact_id:
        return None
    try:
        target = artifact_repos.bound_source_sync(artifact_id, thread_id=thread_id)
        if target is None:
            return None
        reason, resolved = artifact_repos.validate_writeback_target(workspace_root, target)
        if reason is not None or resolved is None:
            return PermissionDecision(
                "deny",
                f"edit_artifact cannot write to a protected or symlinked target ({target.name}).",
            )
        relative = customer_overwrite(resolve_host(Path(workspace_root)), resolved, thread_id)
    except (OSError, sqlite3.Error, PathResolutionError):
        return _ask("overwrite_file", None, tool="edit_artifact", path=artifact_id)
    return _overwrite_decision("edit_artifact", relative, state)


def _hardline_boundary_decision(
    tool_name: str, args: dict, state: dict, ctx: tuple[str | None, str | None, str, ToolPolicy, list[str]],
) -> PermissionDecision | None:
    workspace_root, thread_id, mode, pol, elevated = ctx
    if not workspace_root:
        return None
    if tool_name == "edit_artifact":
        return _artifact_overwrite(args, workspace_root, thread_id, state)
    if not pol.boundary_check:
        return None
    pairs = approval_tiers.iter_path_values(
        tool_name, args, approval_tiers.path_args_for(tool_name, _PATH_ARGS), _PATH_ARG_OPS)
    cfg = (
        workspace_root, thread_id, mode, pol, elevated, _WRITE_PATH_ARGS.get(tool_name, ()),
        _READ_ASK_OUTSIDE, _DESTRUCTIVE, permission_settings.outside_read(),
        (sensitive_paths.restricted_read, _is_memory, _read_granted, _path_granted,
         _write_grant_root, _file_overwrite, _ask, PermissionDecision),
    )
    return approval_tiers.boundary_decision(tool_name, args, state, pairs, cfg)


def _is_memory(resolved: Path, workspace_root: str) -> bool:
    cat = classify_path(str(resolved), workspace_root=workspace_root,
                        memory_root=memory_paths.memory_root())
    return cat in (Category.MEMORY_GLOBAL, Category.MEMORY_THREAD)


_RISK_RANK = {"low": 0, "medium": 1, "high": 2}


def _policy_keys(tool_name: str, args: dict) -> list[str]:
    """The ``"<tool>.<op>"`` keys this call could be judged by.

    A tool that performs one action names it (``action`` / ``op``).
    ``task`` keys by ``profile`` (defaulting to ``"investigate"``).
    ``edit_workflow`` applies a whole batch, so every op in it is a candidate —
    otherwise a delete hidden among edits would be judged as an edit. A top-level
    ``op`` / ``action`` never shadows ``ops``, and names are normalised the way
    the schema normalises them (strip, case-fold).
    """
    if tool_name == "task":
        profile = args.get("profile")
        if profile is None or profile == "":
            return ["task.investigate"]
        return [f"task.{profile}"] if isinstance(profile, str) else []
    from topdown_agent.agent.tools._schema_validation import EditWorkflowOp, normalize_literal_case

    names = [args.get("action") or args.get("op")]
    ops = args.get("ops")
    if isinstance(ops, (list, tuple)):
        # the schema's own folding (casefold, not lower), so what runs is what is judged
        names += [normalize_literal_case(EditWorkflowOp, o).get("op") for o in ops if isinstance(o, dict)]
    return [f"{tool_name}.{str(n).strip().casefold()}" for n in names if n]


def _effective_policy(tool_name: str, args: dict) -> tuple[str, ToolPolicy | None]:
    """The (category key, policy) this call is judged by.

    A registered ``"<tool>.<op>"`` entry replaces the tool's policy wholesale and
    keys the approval category; an unregistered op falls back to the tool. When a
    call carries several ops, the riskiest registered one decides.
    """
    if tool_name in {"ptm_lookup", "uniprot_search"} and args.get("output_path"):
        return "write_file", TOOL_POLICY["write_file"]
    if (tool_name == "register_toolpack"
            and str(args.get("action") or "").strip().casefold() == "help"
            and args.get("program_path")):
        return "register_toolpack.help.probe", ToolPolicy(risk="low", read_only=False)
    if tool_name == mcp_policy.TOOL_NAME:
        # MCP tools are discovered at runtime; policy.py assigns per-server/per-tool categories.
        return mcp_policy.effective_policy(args, TOOL_POLICY.get(tool_name))
    registered = [(k, OP_POLICY[k]) for k in _policy_keys(tool_name, args) if k in OP_POLICY]
    if registered:
        return max(registered, key=lambda kv: _RISK_RANK.get(kv[1].risk, 0))
    return tool_name, TOOL_POLICY.get(tool_name)


def is_read_only(tool_name: str, args: dict) -> bool:
    """Does this one call leave files, graph documents, runs, knowledge and the
    artifact registry untouched?

    The circuit breaker asks with empty args (it only has a tool name); the
    parallel gate (M2) asks with the real args. ``bash`` is the one tool whose
    answer depends on the arguments — it is judged command by command by the
    prefix engine, and an unparsed or unknown command is not read-only (so empty
    args answer ``False``, which is what the breaker saw before this existed).
    """
    if tool_name == "bash":
        command = args.get("commands")
        if not isinstance(command, str) or not command.strip():
            return False
        return bash_rules.evaluate(command).read_only
    _, pol = _effective_policy(tool_name, args)
    return bool(pol is not None and pol.read_only)


def _grant_key(key: str) -> str:
    """判定键 → 会话授权字符串（M8 §4.1）：``op:<tool>.<op>`` 或 ``tool:<tool>``。

    形状换了名字，粒度没变：批准一个 op 仍然不等于批准它所在的工具，反之亦然。
    """
    return f"op:{key}" if "." in key else f"tool:{key}"


def _granted(state: dict, category: str) -> bool:
    """会话授权集合里有没有覆盖 *category* 的条目。

    旧线程写的是 ``risk:<key>`` / ``fs_elevation:<p>``（M8 §4.1 之前的形状）：
    ``risk:<key>`` 等价于 ``tool:<key>`` 或 ``op:<key>``（key 里有点就是 op），
    ``fs_elevation:<p>`` 等价于 ``path:<p>``。**只读兼容，不回写、不迁移**——
    迁移一张只在活跃线程里有意义的表，风险大于收益。
    """
    approved = set(state.get("approved_categories") or [])
    if category in approved:
        return True
    kind, _, rest = category.partition(":")
    if kind in ("tool", "op") and f"risk:{rest}" in approved:
        return True
    if kind == "path" and f"fs_elevation:{rest}" in approved:
        return True
    return False


def _path_granted(state: dict, resolved: Path, raw: str) -> bool:
    """这条路径是否已被提权。批准一个路径覆盖它及其子树（§4.1）。

    *raw* 是调用里写的原样字符串：旧线程记的是它而不是解析后的绝对路径。
    """
    approved = state.get("approved_categories") or []
    if f"fs_elevation:{raw}" in approved:
        return True
    roots = [c.split(":", 1)[1] for c in approved
             if c.startswith("path:") or c.startswith("fs_elevation:")]
    return approval_tiers.targets_within(resolved, roots)


def _read_granted(state: dict, resolved: Path, raw: str) -> bool:
    """读授权：``read:<p>`` 只管读；写授权（``path:`` / 旧的 ``fs_elevation:``）
    覆盖的地方当然也能读。反过来不成立——读授权从不放开写。"""
    if _path_granted(state, resolved, raw):
        return True
    roots = [c.split(":", 1)[1] for c in state.get("approved_categories") or []
             if c.startswith("read:")]
    return approval_tiers.targets_within(resolved, roots)


def _credential_arg(tool_name: str, args: dict, workspace_root: str | None) -> str | None:
    """桌面档（D146）：python_kernel 的代码里提到的凭据位置（含经符号链接、8.3
    短名到达的）。文件工具的路径参数改由 :func:`_sensitive_denial` 判（各档都判，
    并区分项目内外——项目内只拒精确的密钥文件名，见 sensitive_paths）。"""
    if tool_name == "python_kernel":
        return bash_rules.credential_reference(args.get("code") or "",
                                               workspace_root=workspace_root)
    return None


#: 整次 bash 调用被拒时回执末尾的一句（DEC-374 P4）。
BASH_NOT_RUN = "No command in this call was executed."


def _with_bash_overwrite(ow_path: str | None, decision: PermissionDecision) -> PermissionDecision:
    if ow_path is None:
        return decision
    ow = _ask("bash_overwrite", None, path=ow_path)
    if decision.behavior != "ask":
        return ow
    merged_args = dict(ow.code_args or {})
    for key in ("rules", "commands"):
        if decision.code_args and key in decision.code_args:
            merged_args[key] = decision.code_args[key]
    return PermissionDecision("ask", f"{ow.reason}；{decision.reason}", None, code=ow.code, code_args=merged_args)


def _decide_bash(
    args: dict, state: dict, mode: str, *, workspace_root: str | None,
    thread_id: str | None = None, subagent_draft_dir: Path | None = None,
) -> PermissionDecision:
    """Apply the strictest decision across the shell call's commands."""
    command = args.get("commands")
    if not isinstance(command, str) or not command.strip():
        return PermissionDecision(
            "deny", "commands is empty: there is nothing to run. Put the shell command "
                    "text in `commands`.")
    verdict = bash_rules.evaluate(
        command, workspace_root=workspace_root, subagent_draft_dir=subagent_draft_dir, mode=mode)

    if denied := approval_tiers.bash_precheck_denial(verdict, BASH_NOT_RUN):
        return PermissionDecision("deny", denied)

    # A parse failure or an out-of-workspace write takes precedence over standing grants.
    if not verdict.commands:
        return _ask("bash_unparsed", None, detail=verdict.reason)
    if denied := approval_tiers.sandboxed_outside_bash_write(
            command, workspace_root, unsandboxed=bash_rules.unsandboxed(), not_run_note=BASH_NOT_RUN):
        return PermissionDecision("deny", denied)
    if outside_tgt := approval_tiers.unsandboxed_outside_bash_write(
            command, workspace_root, unsandboxed=bash_rules.unsandboxed()):
        return _ask("bash_command", None, command=command, detail=f"命令将写入项目文件夹外的路径 {outside_tgt}，需确认")
    ow_path = bash_targets.overwrite_target(command, workspace_root, thread_id) if workspace_root else None

    # 旧线程（与旧形状 risk:bash）里勾过「本会话都允许 bash」的，整工具仍然覆盖——
    # 桌面档不认（D149：设计稿 §1 要求升级时清掉宽泛授权；桌面档本身也不发前缀授权）。
    if ow_path is None and not bash_rules.unsandboxed() and _granted(state, "tool:bash"):
        return PermissionDecision("allow", "本线程已批准 bash", "tool:bash")

    # interactive 下「放行但会写盘」的命令仍要过一次审批：auto 与 interactive 的
    # 区别本来就是 medium 这一档问不问。只读命令两档都直接放行。
    needs_ask = [
        c for c in verdict.commands
        if c.decision != "allow" or (mode != "auto" and not c.read_only)
    ]
    pending = [c for c in needs_ask if not _granted(state, c.grant)]
    if not pending:
        return _with_bash_overwrite(ow_path, PermissionDecision(
            "allow", verdict.reason if verdict.decision == "allow"
            else "本次每条命令都在已批准的前缀里"))

    first = pending[0]
    detail = first.reason or first.justification
    # 命中了哪些规则：目标模式据此把删除一类留给用户（agent/goal.py auto_approves）。
    rules = [c.rule_id for c in pending]
    argvs = [list(c.argv) for c in pending]
    # 空 grant（桌面档一律如此）→ category None：批准不留会话授权。
    if len(pending) > 1:
        decision = _ask("bash_commands", first.grant or None, command=first.text, detail=detail,
                        more=len(pending) - 1, rules=rules, commands=argvs)
    else:
        decision = _ask("bash_command", first.grant or None, command=first.text, detail=detail,
                        rules=rules, commands=argvs)
    return _with_bash_overwrite(ow_path, decision)


@dataclass(frozen=True)
class PermissionFacts:
    """Facts loaded by the gate for quota and operation-specific grants."""
    active_job_count: int = 0
    operation_key: str | None = None
    subagent_draft_dir: Path | None = None


def decide(tool_name: str, args: dict, state: dict, *, workspace_root: str | None,
           thread_id: str | None = None, facts: PermissionFacts | None = None) -> PermissionDecision:
    """Decide a tool call using its policy, session grants, and preloaded facts."""
    facts = facts or PermissionFacts()
    if thread_id:
        from topdown_agent.agent import goal

        if goal.is_demo(thread_id) is None:
            return _ask("every_call", None, tool=tool_name)

    protected = _protected_config_denial(tool_name, args, workspace_root)
    if protected is not None:
        return protected

    unsandboxed = bash_rules.unsandboxed()
    sensitive = _sensitive_denial(tool_name, args, workspace_root, state.get("elevated_paths") or ())
    if sensitive is not None:
        return sensitive
    isolated = _isolation_denial(tool_name, args, workspace_root)
    if isolated is not None:
        return isolated
    protected_sub = _protected_subpath_denial(
        tool_name, args, workspace_root, list(state.get("elevated_paths") or []))
    if protected_sub is not None:
        return protected_sub

    if unsandboxed:
        cred = _credential_arg(tool_name, args, workspace_root)
        if cred is not None:
            return PermissionDecision("deny", bash_rules.credential_denial(cred))

    if tool_name == mcp_policy.TOOL_NAME:
        # 未配置的服务器、未暴露的工具、自带 op/action 想挑授权键的调用：直接
        # 拒。不退回 ask——ask 是一次点击就能过的,而那次点击会被记成授权。
        rejected = mcp_policy.reject_reason(args)
        if rejected:
            return PermissionDecision("deny", rejected)

    mode = state.get("approval_mode") or "auto"
    key, pol = approval_tiers.policy_for_profile(
        *_effective_policy(tool_name, args), unsandboxed=unsandboxed, mode=mode)
    if pol is None:
        # 未登记 → 询问。放行是错的默认值：一个新工具（或拼错的工具名，或将来
        # 从工具包动态装进来的工具）在没人给它定过级别之前就已经能跑了，而漏登
        # 记恰恰是最可能发生的事。问一次的代价是一次点击。
        cat = f"tool:{tool_name}"
        if _granted(state, cat):
            return PermissionDecision("allow", "本线程已批准该工具", cat)
        return _ask("unregistered_tool", cat, tool=tool_name)

    # ── 0. 路径分类分级（workspace_root 已知时先行；None 时跳过保留旧行为）──
    if (target := _memory_write_decision(tool_name, args, workspace_root)):
        return target
    if (target := _preset_write_decision(tool_name, args, workspace_root)):
        return target

    elevated = list(state.get("elevated_paths") or [])

    if tool_name == "terminal" and args.get("action") == "write" and thread_id:
        from topdown_agent.agent import goal

        if goal.is_demo(thread_id):
            return _ask("every_call", None, tool="terminal.write")

    # ── 1. Hardline：无视 mode ──
    # 1a. 项目外：读默认放行（敏感位置已在上面拒掉），受限的读与看图问一次；
    #     写 → 申请写入（检查该工具所有路径参数，第一个需要问的触发）
    if bound := _hardline_boundary_decision(
        tool_name, args, state, (workspace_root, thread_id, mode, pol, elevated)
    ):
        return bound

    # 1b. 破坏性删除 → ask
    if tool_name in _DESTRUCTIVE:
        cat = f"destructive:{tool_name}"
        if not _granted(state, cat):
            return _ask("destructive", cat, tool=tool_name)

    # 1c. 配额超限 → ask
    if pol.quota_check and facts.active_job_count >= MAX_ACTIVE_JOBS:
        cat = "quota:active_jobs"
        if not _granted(state, cat):
            return _ask("quota_active_jobs", cat, limit=MAX_ACTIVE_JOBS)

    # 1d. 每次都问 → ask，无视 mode 与会话授权；category 为空，批准后不留授权
    if tool_name in _ASK_EVERY_CALL and not (tool_name == "register_toolpack"
                                             and args.get("action") in TOOLPACK_ACTIONS_WITHOUT_APPROVAL):
        return _ask("every_call", None, tool=tool_name)
    if op_key := _every_call_op(tool_name, args):
        return _ask("every_call", None, tool=op_key)

    # Unsandboxed interactive mode asks per call for python_kernel execution without storing a grant.
    if tool_name == "python_kernel" and key != "python_kernel.reset" and unsandboxed and mode != "auto":
        return _ask("unsandboxed_code", None, tool=tool_name)

    # ── 2. bash：逐条命令过前缀引擎，取最严 ──
    demo_ctx = (thread_id, unsandboxed, workspace_root, _ask)
    if tool_name == "bash":
        decision = _decide_bash(
            args, state, mode, workspace_root=workspace_root,
            thread_id=thread_id, subagent_draft_dir=facts.subagent_draft_dir,
        )
        return approval_tiers.attach_demo_plan(decision, tool_name, args, demo_ctx)

    if tool_name == "terminal" and (
        term_dec := _decide_terminal(args, state, mode, facts, workspace_root, thread_id)
    ):
        return term_dec

    # ── 3. 会话记忆命中 → allow ──
    cat = _grant_key(key)
    if facts.operation_key:
        cat = f"{cat}:{facts.operation_key}"
    if _granted(state, cat):
        decision = PermissionDecision("allow", "本线程已批准该类操作", cat)
        return approval_tiers.attach_demo_plan(decision, tool_name, args, demo_ctx)

    # ── 4. mode × risk ──
    if mode == "auto":
        if pol.risk == "high":
            return _ask("high_risk_auto", cat, tool=tool_name)
        decision = PermissionDecision("allow", "自动模式放行 low/medium", cat)
        return approval_tiers.attach_demo_plan(decision, tool_name, args, demo_ctx)
    else:  # interactive
        if pol.risk in ("medium", "high"):
            return _ask("needs_approval", cat, tool=tool_name)
        return PermissionDecision("allow", "low 风险放行", cat)


def _decide_terminal_write(
    args: dict, state: dict, mode: str, facts: PermissionFacts,
    workspace_root: str | None, thread_id: str | None,
) -> PermissionDecision | None:
    cmd = args.get("text")
    if not isinstance(cmd, str):
        return None
    from topdown_agent.agent.tools import terminal as terminal_tool

    sess_cmd = terminal_tool.session_command(thread_id, args.get("session_id"))
    is_interp = inplace_guard.is_interactive_interpreter_command(sess_cmd)
    if inplace_guard.has_terminal_control_chars(cmd, allow_tab=is_interp):
        return _ask(
            "bash_unparsed", None,
            detail="terminal.write 包含会改变行编辑或终端解释的控制字符，无法逐条判定，需确认",
        )
    if is_interp:
        return None
    normalized = inplace_guard.normalize_terminal_write(cmd)
    if not normalized.strip():
        return None
    bash_dec = _decide_bash(
        {"commands": normalized}, state, mode, workspace_root=workspace_root,
        thread_id=thread_id, subagent_draft_dir=facts.subagent_draft_dir)
    return bash_dec if bash_dec.behavior != "allow" else None


def _decide_terminal(
    args: dict, state: dict, mode: str, facts: PermissionFacts,
    workspace_root: str | None, thread_id: str | None,
) -> PermissionDecision | None:
    action = args.get("action")
    if action == "write":
        return _decide_terminal_write(args, state, mode, facts, workspace_root, thread_id)
    if action == "open":
        cmd = args.get("command")
        if isinstance(cmd, str) and cmd.strip():
            bash_dec = _decide_bash(
                {"commands": cmd}, state, mode, workspace_root=workspace_root,
                thread_id=thread_id, subagent_draft_dir=facts.subagent_draft_dir)
            return bash_dec if bash_dec.behavior != "allow" else None
    return None
