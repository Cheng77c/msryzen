"""bash 复合命令的拆分与前缀规则引擎（M8 设计稿 §3）。

一次 `bash` 调用不是一个操作，是一串操作。`ls && rm -rf build` 今天只被当成
「bash 这个工具」判一次，批准一次之后整个线程的任何命令都放行——包括那条 rm。
这个模块把一次调用拆成若干**简单命令**，逐条按 ``bash_rules.yaml`` 判定，整批取
最严（deny > ask > allow）。

为什么用 tree-sitter 而不是 shlex：``shlex.split("cat a | grep x")`` 返回
``['cat','a','|','grep','x']`` —— 它是**分词器不是解析器**，`|` `&&` `;` 都只是
普通 token。任何建立在 shlex 之上的「命令前缀白名单」都能被 ``foo; rm -rf /``
一行绕过。bashlex 能拆操作符但解析 heredoc 必崩，而本项目的 agent 高度依赖
``cat > x.py <<'EOF' … EOF`` 写脚本（设计稿 §3.1 的三方对照实测）。

解析器缺席（没装 tree_sitter / tree_sitter_bash）时**不放行**：整条落 ask，
理由写明解析器不可用。安全侧的失败方向永远是「问用户」。
"""
from __future__ import annotations

import fnmatch
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from topdown_agent import yaml_fast
from topdown_agent.agent import approval_tiers, bash_platform_tools, bash_wrappers, inplace_guard, subagent_allowances

Decision = Literal["allow", "ask", "deny"]

_SEVERITY: dict[str, int] = {"allow": 0, "ask": 1, "deny": 2}

RULES_PATH = Path(__file__).with_name("bash_rules.yaml")

# 管道下游是这些东西时，上游的输出就是被执行的代码（`curl … | sh`）。
_SHELLS = frozenset({
    "sh", "bash", "zsh", "ksh", "dash", "csh", "tcsh", "fish",
    "python", "python3", "perl", "ruby", "node",
})
# 解释器 + -c / -e：要执行什么在运行时才知道，规则看不见。
_INTERPRETERS = frozenset({
    "python", "python3", "perl", "ruby", "node", "R", "Rscript", "julia",
    "sh", "bash", "zsh", "ksh", "dash",
})
# 写重定向的目标是这些时不算落盘（`2>/dev/null` 到处都是）。
_NULL_SINKS = frozenset({"/dev/null", "/dev/stdout", "/dev/stderr", "/dev/tty"})
_WRITE_REDIRECTS = frozenset({">", ">>", "&>", "&>>", ">|"})

DESKTOP_OPAQUE_REASON = (
    "桌面档没有沙箱：这段代码以当前用户的全部权限运行，可读写当前用户能访问的"
    "任何文件；每次都需确认，批准不留存"
)
# 桌面档自动放行只认纯字面量 token（D149）：没有反斜杠、`$`、引号、通配符、`~`，
# 源码里的拼写就是 bash 交给程序的参数，不存在「检查的与执行的不是同一个值」。
_LITERAL = re.compile(r"^[A-Za-z0-9_./:=,+@%-]+$")
# `python -m <这些>` 就是装包（D147）。
_PIP_MODULES = frozenset({"pip", "pip3", "ensurepip"})
# python 启动选项里要吃一个参数的（-c 之后是代码，另算）。
_PY_OPTS_WITH_ARG = frozenset("WX")

# ── 桌面档的 Windows 加固（设计稿 §4.3，desk-S2C）────────────────────────────
# 危险能力：桌面档下每次都问（或直接拒）、不发授权，B 模式（本线程全权）也不放行。
# 按程序身份比：不分大小写，去掉 .exe/.cmd/.bat/.com，不论绝对路径还是反斜杠写法。
WIN_DANGEROUS = frozenset({
    "powershell", "pwsh", "cmd", "wsl", "start", "runas", "bitsadmin", "certutil",
    "wmic", "reg", "setx", "icacls", "schtasks", "winget", "msiexec", "wscript",
    "cscript", "mshta", "rundll32", "regsvr32", "mklink",
})
# 其中与 Linux 规则表已拒绝的类别同类的，直接拒：runas ~ sudo（privilege-escalation），
# schtasks ~ crontab/at（persistence）。
WIN_DENY = {
    "runas": "runas runs a program as another user; no permission beyond the user's own is granted",
    "schtasks": "scheduled tasks keep running after the session ends",
}
# 这些程序会把后面的参数当成要运行的程序（或命令串）——危险能力藏在它们后面也要认出来。
_LAUNCHERS = frozenset({
    "env", "exec", "command", "builtin", "nohup", "xargs", "timeout", "nice", "time",
    "stdbuf", "setsid", "eval", "winpty", "find", "sh", "bash", "dash", "zsh", "ksh",
    "busybox", "cygstart",
})
# 管道下游是这些时，上游的输出就是被执行的代码（Windows 的写法）。
_WIN_SHELLS = frozenset({"powershell", "pwsh", "cmd", "iex", "invoke-expression"})
_WIN_EVAL_TOKENS = frozenset({"iex", "invoke-expression"})
_WIN_EXTS = (".exe", ".cmd", ".bat", ".com")
_UNKNOWN_PROGRAM = re.compile(r"[$`*?\[{]")
# cmd 风格的单字母开关（`/s` `/q`）。在 Git Bash 里它们是盘符根目录（`/s` = S:\），
# 所以不能当成越界路径直接拒（`rmdir /s /q build` 会被误判），也不能当成无害的开关
# 放过（`rm -rf /c` 就是删 C 盘）：这类命令每次都问、B 模式也不放行，卡片上写明。
_CMD_SWITCH = re.compile(r"^/[A-Za-z?]$")
DESKTOP_DANGEROUS_REASON = (
    "危险能力，每次都需确认，批准不留存；本线程全权也不放行。注意：这只管得住 agent "
    "直接调用这些命令，管不住已放行的代码在内部做同样的事"
)


class BashRuleError(RuntimeError):
    """规则文件本身不自洽（样例不符、字段非法、id 重复）。"""


@dataclass(frozen=True)
class Rule:
    id: str
    pattern: tuple[Any, ...]
    decision: Decision
    read_only: bool = False
    network: bool = False
    operands: str | None = None
    args_contain: tuple[str, ...] = ()
    justification: str = ""
    case_insensitive: bool = False


@dataclass(frozen=True)
class SimpleCmd:
    """一条简单命令的判定结果。审批卡与日志直接读这些字段。"""

    argv: tuple[str, ...]
    decision: Decision
    rule_id: str
    read_only: bool
    network: bool
    justification: str
    reason: str = ""
    redirects: tuple[str, ...] = ()
    grant: str = ""          # 「本会话允许这个前缀」写进 approved_categories 的字符串
    # 桌面档：B 模式（本线程全权）也不放行、每次都问（危险能力、cmd 风格开关）。
    always_ask: bool = False

    @property
    def text(self) -> str:
        return " ".join(self.argv)


@dataclass(frozen=True)
class BashVerdict:
    decision: Decision
    reason: str
    commands: tuple[SimpleCmd, ...] = ()
    parsed: bool = True
    read_only: bool = False
    network: bool = False


# ── 规则装载 ────────────────────────────────────────────────────────────────

_rules_lock = threading.Lock()
_rules_cache: tuple[tuple[Rule, ...], Decision] | None = None
_desktop_cache: dict[str, dict[str, Any]] | None = None


def _coerce_pattern(raw: Any, rule_id: str) -> tuple[Any, ...]:
    if not isinstance(raw, list) or not raw:
        raise BashRuleError(f"规则 {rule_id} 的 pattern 必须是非空列表")
    out: list[Any] = []
    for i, tok in enumerate(raw):
        if isinstance(tok, str):
            if tok == "*":
                if i != len(raw) - 1:
                    raise BashRuleError(f'规则 {rule_id} 的 "*" 只能出现在末位')
                continue          # 前缀匹配本就允许多余参数
            out.append(tok)
        elif isinstance(tok, list) and tok and all(isinstance(t, str) for t in tok):
            out.append(tuple(tok))
        else:
            raise BashRuleError(f"规则 {rule_id} 的 pattern 第 {i} 位非法：{tok!r}")
    return tuple(out)


def load_rules(path: Path | None = None, *, force: bool = False) -> tuple[tuple[Rule, ...], Decision]:
    """装载并自检规则表，返回 (rules, default_decision)。

    自检（照 Codex execpolicy 的做法：examples are validated at load time）失败
    就抛 :class:`BashRuleError`——规则表错了要让服务起不来，而不是带着一张错表
    默默放行。
    """
    global _rules_cache
    with _rules_lock:
        if _rules_cache is not None and path is None and not force:
            return _rules_cache
        doc = yaml_fast.safe_load((path or RULES_PATH).read_text(encoding="utf-8")) or {}
        default = str((doc.get("defaults") or {}).get("decision") or "ask")
        if default not in _SEVERITY:
            raise BashRuleError(f"defaults.decision 非法：{default}")
        rules: list[Rule] = []
        seen: set[str] = set()
        raw_rules = bash_platform_tools.expand_registry_rules(doc.get("rules") or [])
        for raw in raw_rules:
            rid = str(raw.get("id") or "")
            if not rid or rid in seen:
                raise BashRuleError(f"规则 id 缺失或重复：{rid!r}")
            seen.add(rid)
            decision = str(raw.get("decision") or default)
            if decision not in _SEVERITY:
                raise BashRuleError(f"规则 {rid} 的 decision 非法：{decision}")
            operands = raw.get("operands")
            if operands not in (None, "workspace"):
                raise BashRuleError(f"规则 {rid} 的 operands 非法：{operands}")
            rules.append(Rule(
                id=rid, pattern=_coerce_pattern(raw.get("pattern"), rid),
                decision=decision,          # type: ignore[arg-type]
                read_only=bool(raw.get("read_only", False)), network=bool(raw.get("network", False)),
                operands=operands, case_insensitive=bool(raw.get("case_insensitive", False)),
                args_contain=tuple(raw.get("args_contain") or ()),
                justification=str(raw.get("justification") or ""),
            ))
        ruleset = (tuple(rules), default)      # type: ignore[assignment]
        _self_check(ruleset, raw_rules)
        whitelist = _coerce_autoallow(doc.get("desktop_autoallow"))
        creds = _coerce_credentials(doc.get("credential_paths"))
        _cred_self_check(creds, doc.get("credential_paths"))
        if path is None:
            global _desktop_cache, _cred_cache
            _rules_cache = ruleset             # type: ignore[assignment]
            _desktop_cache = whitelist
            _cred_cache = creds
        return ruleset                         # type: ignore[return-value]


def _coerce_autoallow(raw: Any) -> dict[str, dict[str, Any]]:
    """`desktop_autoallow`：命令名 → 选项、值选项、路径值选项、模式、是否路径、是否写。"""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise BashRuleError("desktop_autoallow 必须是 命令名 → {options, writes} 的映射")
    out: dict[str, dict[str, Any]] = {}
    for name, spec in raw.items():
        spec = spec or {}
        if not isinstance(spec, dict):
            raise BashRuleError(f"desktop_autoallow 的 {name!r} 非法：{spec!r}")
        opts = spec.get("options") or []
        values = spec.get("values") or []
        path_values = spec.get("path_values") or []
        if (not isinstance(name, str) or not _LITERAL.match(name) or name.startswith("-")
                or set(spec) - {"options", "values", "path_values", "pattern", "paths",
                                "files_only", "writes"}
                or not all(isinstance(x, list) for x in (opts, values, path_values))
                or not all(isinstance(o, str) and o.startswith("-") and _LITERAL.match(o)
                           for o in opts)
                or not set(values) | set(path_values) <= set(opts)):
            raise BashRuleError(f"desktop_autoallow 的 {name!r} 非法：{spec!r}")
        out[name] = {"options": tuple(opts), "values": tuple(values),
                     "path_values": tuple(path_values),
                     "pattern": bool(spec.get("pattern", False)),
                     "paths": bool(spec.get("paths", True)),
                     "files_only": bool(spec.get("files_only", False)),
                     "writes": bool(spec.get("writes", False))}
    return out


def desktop_autoallow() -> dict[str, dict[str, Any]]:
    """桌面档自动放行清单：命令名 → 允许的选项与是否写盘（D149）。"""
    load_rules()
    return {k: dict(v) for k, v in (_desktop_cache or {}).items()}


def rule_examples(path: Path | None = None) -> list[tuple[str, str, str]]:
    """(rule_id, "match"/"not_match", 样例命令) —— 供测试参数化成具名用例。"""
    doc = yaml_fast.safe_load((path or RULES_PATH).read_text(encoding="utf-8")) or {}
    out: list[tuple[str, str, str]] = []
    for raw in bash_platform_tools.expand_registry_rules(doc.get("rules") or []):
        for kind in ("match", "not_match"):
            for sample in raw.get(kind) or []:
                out.append((str(raw["id"]), kind, _sample_text(sample)))
    return out


def _sample_text(sample: Any) -> str:
    return " ".join(str(s) for s in sample) if isinstance(sample, list) else str(sample)


def _self_check(ruleset: tuple[tuple[Rule, ...], Decision], raw_rules: list[dict]) -> None:
    rules, _ = ruleset
    by_id = {r.id: r for r in rules}
    if not _parser_available():
        return       # 没有解析器时整条都落 ask，样例无从验；由测试环境保证
    for raw in raw_rules:
        rid = str(raw["id"])
        for kind in ("match", "not_match"):
            for sample in raw.get(kind) or []:
                text = _sample_text(sample)
                cmds = _parse_commands(text)
                if cmds is None or not cmds:
                    raise BashRuleError(f"规则 {rid} 的样例解析不了：{text!r}")
                hit = _first_match(rules, cmds[0])
                if kind == "match" and (hit is None or hit.id != rid):
                    raise BashRuleError(
                        f"规则 {rid} 的 match 样例 {text!r} 首先命中的是 "
                        f"{hit.id if hit else '（无规则）'}")
                if kind == "not_match" and hit is not None and hit.id == rid:
                    raise BashRuleError(f"规则 {rid} 的 not_match 样例 {text!r} 命中了本条")
    assert by_id  # 规则表不得为空


# ── 解析 ────────────────────────────────────────────────────────────────────

_parser_lock = threading.Lock()
_parser_obj: Any = None
_parser_failed = False


def _parser() -> Any:
    global _parser_obj, _parser_failed
    with _parser_lock:
        if _parser_obj is not None or _parser_failed:
            return _parser_obj
        try:
            import tree_sitter_bash
            from tree_sitter import Language, Parser
            _parser_obj = Parser(Language(tree_sitter_bash.language()))
        except Exception:      # 没装 wheel、ABI 不匹配 —— 一律当作解析不了
            _parser_failed = True
        return _parser_obj


def _parser_available() -> bool:
    return _parser() is not None


_ARGV_SKIP = frozenset({
    "file_redirect", "heredoc_redirect", "herestring_redirect", "variable_assignment", "comment"})
_VALUE_TYPES = frozenset({
    "word", "string", "raw_string", "concatenation", "simple_expansion", "expansion",
    "command_substitution", "number", "ansi_c_string", "translated_string"})


def _token(node: Any, *, mark_ansi_c: bool = True) -> tuple[str, bool]:
    """(渲染出的 token, 是否含未展开的变量 / 命令替换)。"""
    t = node.type
    text = node.text.decode("utf-8", "replace")
    if t == "raw_string":
        return text[1:-1] if len(text) >= 2 else text, False
    if t == "string":
        inner = text[1:-1] if len(text) >= 2 and text[0] == text[-1] == '"' else text
        var = any(c.type in ("simple_expansion", "expansion", "command_substitution")
                  for c in node.children)
        return inner, var
    if t in ("simple_expansion", "expansion", "command_substitution") or (
            mark_ansi_c and t in ("ansi_c_string", "translated_string")):
        return text, True
    if t == "concatenation":
        parts, var = [], False
        kids = node.children
        for idx, c in enumerate(kids):
            s, v = _token(c, mark_ansi_c=mark_ansi_c)
            parts.append(s)
            var = var or v or (mark_ansi_c and c.type == "$" and idx + 1 < len(kids) and kids[idx + 1].type == "string")
        return "".join(parts), var
    return text, False


_EXPANSION_NODES = frozenset({"simple_expansion", "expansion", "command_substitution"})


def _static_prefix(node: Any) -> str:
    """AST node's literal path prefix strictly before its first runtime expansion."""
    t = node.type
    if t in _EXPANSION_NODES:
        return ""
    if t == "string":
        parts: list[str] = []
        for c in node.children:
            if c.type in _EXPANSION_NODES:
                break
            if c.type == "string_content":
                parts.append(c.text.decode("utf-8", "replace"))
        return "".join(parts)
    if t == "concatenation":
        parts = []
        for c in node.children:
            s, v = _token(c)
            if v or c.type in _EXPANSION_NODES:
                parts.append(_static_prefix(c))
                break
            parts.append(s)
        return "".join(parts)
    s, v = _token(node)
    return "" if v else s


def _redirect_target_info(node: Any) -> tuple[str, bool, str] | None:
    """写重定向的 (目标文本, 是否含运行时展开, 展开前静态前缀)；读与 fd 复制返回 None。"""
    op: str | None = None
    target: Any = None
    for c in node.children:
        if c.type in _WRITE_REDIRECTS or c.type in (">&", "<", "<&", "<<<", "<>"):
            op = c.type
        elif c.type in _VALUE_TYPES:
            target = c
    if op is None or op not in _WRITE_REDIRECTS or target is None:
        return None
    tgt, has_exp = _token(target, mark_ansi_c=False)
    if not tgt:
        return None
    if not has_exp and target.type != "translated_string":
        return tgt, False, tgt
    prefix = _static_prefix(target)
    if "$" in prefix and "/" in prefix:
        head = prefix[:prefix.rfind("/") + 1]
        if "$" not in head:
            prefix = head
    return tgt, True, prefix


def parse_write_targets(command: str) -> _Parsed | None:
    """Expose parsed command operands and write redirects for target extraction."""
    parsed = _parse(command)
    return parsed if parsed is not None and not parsed.has_error else None


def _parse_commands(command: str) -> list[list[str]] | None:
    """只取 argv 列表；解析失败返回 None。装载期自检用。"""
    parsed = _parse(command)
    if parsed is None or parsed.has_error:
        return None
    return [argv for argv, _unexpanded, _start in parsed.argvs]


#: What the "cannot be parsed" ask says went wrong; the gate tells it from "no parser".
UNPARSEABLE = "未闭合的引号或语法错误"


@dataclass
class _Parsed:
    argvs: list[tuple[list[str], bool, int]]         # (argv, 含未展开变量, 起始字节)
    redirects: list[tuple[str, int]]                 # (目标, 起始字节)
    has_error: bool
    has_function_def: bool
    piped_into_shell: bool
    # 整次调用恰好是一条简单命令、且每个 token 都是纯字面量时，它的 argv；否则 None。
    single_literal: list[str] | None = None
    # 本条命令里自己定义的函数名 → 定义结束的字节位置（只收顶层的定义）：调用它不是一条要查前缀表的外部命令，函数体里的命令已逐条判定。
    function_names: dict[str, int] = field(default_factory=dict)
    # 管道下游按程序身份是 shell / PowerShell / cmd，或带 iex（只在桌面档生效）。
    piped_into_win_shell: bool = False
    # 语法树根节点：判定时按它跟踪同一条命令里的 cd（_track_cwd）。
    tree: Any = None
    # 与 redirects 一一对应：(是否含运行时展开, 展开前静态前缀)
    redirect_meta: list[tuple[bool, str]] = field(default_factory=list)
    exps: dict[int, tuple[bool, ...]] = field(default_factory=dict)


def _single_literal(root: Any) -> list[str] | None:
    """整棵树是否恰好一条简单命令、只由不加引号的纯字面量 word 组成（D149）。

    不认任何别的节点：`;` 与第二条语句、管道、子 shell、替换、here-doc、重定向
    （它会把命令包进 redirected_statement）、变量赋值、注释，都让它返回 None。
    """
    if root.type != "program" or root.has_error or len(root.children) != 1:
        return None
    cmd = root.children[0]
    if cmd.type != "command":
        return None
    argv: list[str] = []
    for child in cmd.children:
        node = child
        if child.type == "command_name":
            if len(child.children) != 1:
                return None
            node = child.children[0]
        if node.type not in ("word", "number"):
            return None
        text = node.text.decode("utf-8", "replace")
        if not _LITERAL.match(text):
            return None
        argv.append(text)
    return argv or None


def _argv_of(node: Any, out: _Parsed | None = None) -> tuple[list[str], bool]:
    """一个 command 节点的 (argv, 是否含未展开的变量 / 命令替换)。"""
    raw = [c.children[0] if c.type == "command_name" and c.children else c
           for c in node.children if c.type not in _ARGV_SKIP]
    srcs = [src for src in raw if src.type in _VALUE_TYPES]
    pairs = [(s, v or (i > 0 and raw[i - 1].type == "$" and raw[i - 1].end_byte == src.start_byte))
             for i, src in enumerate(raw) if src.type in _VALUE_TYPES for s, v in (_token(src),)]
    argv = bash_wrappers.win_ast_program_argv(srcs, pairs, _token, _windows())
    unexpanded = any(v for _s, v in pairs)
    if out is not None and argv:
        out.argvs.append((argv, unexpanded, node.start_byte))
        out.exps[node.start_byte] = tuple(v for _s, v in pairs)
    return argv, unexpanded


def _parse(command: str) -> _Parsed | None:
    parser = _parser()
    if parser is None:
        return None
    raw = command.encode("utf-8")
    tree = parser.parse(raw)
    root = tree.root_node
    if root.has_error:
        # tree-sitter-bash lexes a bare `==` / `=~` argument (`echo ==`) as a test operator and
        # reports a syntax error although the shell accepts it as an ordinary word. Swap exactly
        # those tokens for a same-length word and parse again: a genuine error (an unclosed
        # quote, ...) is still an error after the swap, so it still lands on "unparseable".
        spans: list[tuple[int, int]] = []
        stack = [root]
        while stack:
            n = stack.pop()
            if n.type in ("==", "=~") and not n.is_named:
                spans.append((n.start_byte, n.end_byte))
            stack.extend(n.children)
        if spans:
            fixed = bytearray(raw)
            for a, b in spans:
                fixed[a:b] = b"_" * (b - a)
            retry = parser.parse(bytes(fixed))
            if not retry.root_node.has_error:
                tree, root = retry, retry.root_node
    out = _Parsed([], [], bool(root.has_error), False, False)
    # (name, every word in the body, whether the body runs a name only known at run time,
    #  defined at the top level, where the definition ends)
    functions: list[tuple[str, set[str], bool, bool, int]] = []
    unset: set[str] = set()      # names given to `unset` (a builtin node of its own in the grammar)

    def plain(text: str) -> str:
        """A word as the shell will read it: quotes and backslashes gone."""
        return text.replace("'", "").replace('"', "").replace("\\", "")

    def body_words(node: Any) -> tuple[set[str], bool]:
        words: set[str] = set()
        dynamic = False
        stack = [node]
        while stack:
            n = stack.pop()
            if n.type == "command_name":
                text = n.text.decode("utf-8", "replace")
                # a name only the shell can resolve: expansion, or a glob (`?`, `*`, `[abc]`;
                # the test command `[` / `[[` is itself a plain name)
                if any(ch in text for ch in "$`*?") or ("[" in text and text not in ("[", "[[")):
                    dynamic = True
                words.add(plain(text))
            elif n.type in ("word", "string", "raw_string", "concatenation", "number"):
                words.add(plain(n.text.decode("utf-8", "replace")))
            stack.extend(n.children)
        return words, dynamic

    def visit(node: Any) -> None:
        t = node.type
        if t == "ERROR" or node.is_missing:
            out.has_error = True
        elif t == "unset_command":
            unset.update(plain(c.text.decode("utf-8", "replace")) for c in node.children[1:])
        elif t == "function_definition":
            name = node.child_by_field_name("name")
            body = node.child_by_field_name("body")
            words, dynamic = body_words(body) if body is not None else (set(), False)
            functions.append((plain(name.text.decode("utf-8", "replace")) if name is not None else "",
                              words, dynamic,
                              node.parent is not None and node.parent.type == "program",
                              node.end_byte))
        elif t == "file_redirect":
            info = _redirect_target_info(node)
            if info is not None:
                tgt, has_exp, prefix = info
                out.redirects.append((tgt, node.start_byte))
                out.redirect_meta.append((has_exp, prefix))
        elif t == "command":
            _argv_of(node, out)
        elif t == "pipeline":
            downstream = [c for c in node.children if c.type in ("command", "redirected_statement")][1:]
            for c in downstream:
                cmd = c if c.type == "command" else next(
                    (g for g in c.children if g.type == "command"), None)
                if cmd is None or not cmd.children:
                    continue
                head = cmd.children[0]
                name = _token(head.children[0] if head.children else head)[0]
                if os.path.basename(name) in _SHELLS:
                    out.piped_into_shell = True
                words = [_token(g)[0] for g in cmd.children if g.type in _VALUE_TYPES]
                if (_identities(name) & (_SHELLS | _WIN_SHELLS)
                        or any(_identities(w) & _WIN_EVAL_TOKENS for w in words)):
                    out.piped_into_win_shell = True
        for child in node.children:
            visit(child)

    visit(root)
    # A fork bomb is a function that runs a function (itself, `:(){ :|:& };:`) or a name it
    # cannot know before it runs; a function that only runs ordinary commands
    # (`key(){ awk … "$1"; }`) is plain shell. Any word of the body naming a defined function
    # counts, quoted or not, as a command or as an argument (`command f`, `xargs f`).
    defined = {name for name, *_rest in functions}
    # An alias is another name for a command, so a body that runs one may be running a
    # defined function (`alias g=f; f(){ g & g; }`): alias names count as defined ones.
    aliases = {a.partition("=")[0] for argv, _u, _s in out.argvs if argv[0] == "alias"
               for a in argv[1:] if not a.startswith("-")}
    out.has_function_def = any(dynamic or "eval" in words or words & (defined | aliases)
                               for _name, words, dynamic, _top, _end in functions)
    # Only a definition the shell has certainly run before the call makes the call a local
    # function: at the top level, unconditional, earlier in the text.
    # `builtin unset f` / `command unset f` reach the same place through a plain command
    unset.update(a for argv, _u, _s in out.argvs if "unset" in argv for a in argv[argv.index("unset") + 1:])
    out.function_names = {name: end for name, _w, _d, top, end in functions
                          if top and name not in unset}
    out.single_literal = _single_literal(root)
    out.argvs.sort(key=lambda a: a[2])
    out.tree = root
    return out


# ── Windows：程序身份与路径 ────────────────────────────────────────────────

def _windows() -> bool:
    """审批按 Windows + Git Bash 的语义判（路径、程序名）。测试里替换它来模拟。"""
    return _real_windows()


def _real_windows() -> bool:
    from topdown_agent import platform_layer
    return platform_layer.IS_WINDOWS


def _canon(name: str) -> str:
    """程序名的比较形：小写，去掉结尾的点与空格、再去掉 .exe/.cmd/.bat/.com。"""
    name = name.lower().rstrip(". ")
    for ext in _WIN_EXTS:
        if name.endswith(ext):
            return name[: -len(ext)].rstrip(". ")
    return name


def _identity(token: str) -> str:
    r"""bash 实际运行的程序身份：去掉引号、反斜杠与 `$'…'` 的 `$`（`p\owershell`、
    `$'cmd'` 就是 powershell、cmd），取最后一段路径。"""
    name = re.sub(r"[\\'\"]", "", re.sub(r"^\$(?=['\"])", "", token))
    return _canon(re.split(r"[\\/]", name)[-1])


def _identities(token: str) -> set[str]:
    r"""同上，另加「按反斜杠分段」的读法：`'C:\…\cmd.exe'` 加了引号时反斜杠是路径分隔符。"""
    unquoted = re.sub(r"['\"]", "", re.sub(r"^\$(?=['\"])", "", token))
    return {_identity(token), _canon(re.split(r"[\\/]", unquoted)[-1])} - {""}


def _dangerous(argv: list[str]) -> str | None:
    """这条命令直接调用的危险能力（身份名）；程序名在运行时才确定时返回 ``"?"``。"""
    if not argv:
        return None
    hit = _identities(argv[0]) & WIN_DANGEROUS
    if hit:
        return min(hit)
    if _UNKNOWN_PROGRAM.search(argv[0]):
        return "?"
    if _identities(argv[0]) & _LAUNCHERS:
        for tok in argv[1:]:
            words = tok.split()
            hit = _identities(words[0]) & WIN_DANGEROUS if words else set()
            if hit:
                return min(hit)
    return None


def _git_bash_context() -> tuple[str | None, str | None]:
    """(Git 根目录, TEMP)：MSYS 把 `/usr/…` 与 `/tmp/…` 映射到哪里。没配就是 None。"""
    from topdown_agent.service import gitbash
    try:
        root = gitbash.git_root()
    except gitbash.GitBashUnavailable:
        root = None
    return root, os.environ.get("TEMP") or os.environ.get("TMP")


def _win_operand(raw: str, workspace_root: str) -> str | None:
    """Windows：操作数按 Git Bash 的读法规范化成绝对 Windows 路径；特殊形式为 None。"""
    from topdown_agent.service import gitbash
    if not raw or raw.startswith("~") or "$" in raw:
        return None
    root, temp = _git_bash_context()
    path = gitbash.to_windows(raw, cwd=workspace_root, root=root, temp=temp)
    if path is not None and _real_windows():
        try:
            path = os.path.realpath(path)    # 已存在的符号链接与联接点
        except OSError:
            # 普通用户令牌下穿过工作区里的联接点：WinError 448「不受信任的装入点」
            # （desk-debt 在 winpc TOKEN=low 实测）。落不到真实路径就算不能证明在内。
            return None
    return path


# ── 匹配与判定 ──────────────────────────────────────────────────────────────

def _program(argv0: str) -> str:
    """规则表按它比第 0 位：Linux 是 basename；Windows 是程序身份。"""
    return bash_wrappers.normalize_program(argv0, windows=_windows())


def _matches(rule: Rule, argv: list[str], exps: tuple[bool, ...] | None = None) -> bool:
    if len(argv) < len(rule.pattern):
        return False
    is_win = _windows()
    for i, want in enumerate(rule.pattern):
        got = _program(argv[i]) if i == 0 else argv[i]
        if not bash_platform_tools.token_matches(got, want, case_insensitive=rule.case_insensitive,
                                                 windows=is_win, is_program=(i == 0)):
            return False
    if rule.args_contain and not (set(rule.args_contain) & set(argv[1:])):
        return False
    if rule.id == "git-push":
        return bash_wrappers.is_git_push(argv)
    if rule.id == "git-network":
        return bash_wrappers.is_git_network(argv)
    if rule.id == "git-destructive":
        return bash_wrappers.is_git_destructive(argv)
    return (True if rule.id != inplace_guard.CLI_INPLACE_RULE_ID
            else inplace_guard.is_cli_inplace(_program(argv[0]), argv[1:], exps))


#: What `find … -exec` may run and still be a read: none of these writes, deletes or
#: runs anything else. Anything not listed keeps find-destructive's question.
_FIND_EXEC_READERS = frozenset({"cat", "head", "tail", "wc", "ls", "stat", "file", "grep",
                                "md5sum", "sha1sum", "sha256sum", "du", "readlink"})
#: find's own actions that write, delete or prompt.
_FIND_WRITERS = frozenset({"-delete", "-fls", "-fprint", "-fprint0", "-fprintf", "-ok", "-okdir"})


def _find_exec_reads_only(argv: list[str]) -> bool:
    """`find … -exec cat {} \\;`: every -exec/-execdir runs a listed reader, ended by `;` or `+`."""
    args = argv[1:]
    if any(a in _FIND_WRITERS for a in args):
        return False
    seen = False
    i = 0
    while i < len(args):
        if args[i] in ("-exec", "-execdir"):
            seen = True
            # a bare program name only: `./cat` or `/tmp/cat` is whatever file sits there
            if i + 1 >= len(args) or args[i + 1] not in _FIND_EXEC_READERS:
                return False
            j = i + 1
            while j < len(args) and args[j] not in (";", "\\;", "+"):
                if args[j] in ("-exec", "-execdir"):
                    return False
                # `file -C` compiles a magic file and writes `.mgc`
                if args[i + 1] == "file" and j > i + 1 and (
                        (args[j].startswith("--c") and "--compile".startswith(args[j]))
                        or (args[j].startswith("-") and not args[j].startswith("--") and "C" in args[j])):
                    return False
                j += 1
            if j >= len(args):
                return False
            i = j
        i += 1
    return seen


def _cand_exps(argv: list[str], cand: list[str], exps: tuple[bool, ...] | None) -> tuple[bool, ...] | None:
    if exps is None or len(exps) < len(argv):
        return exps if cand is argv else None
    base = exps[-len(argv) :]
    if cand[:2] == ["java", "-cp"] and len(cand) >= 3:
        rest = len(argv) - (len(cand) - 3)
        return (base[0], False, any(base[1:rest]), *base[rest:])
    return base if cand is argv else ((base[0], *base[-(len(cand) - 1) :]) if len(cand) > 1 else base[: len(cand)])


def _first_match(rules: tuple[Rule, ...], argv: list[str], exps: tuple[bool, ...] | None = None) -> Rule | None:
    """文件顺序第一条命中的规则。

    顺序敏感是故意的：同一个命令的危险用法（`sed -i`、`find -delete`）排在安全
    用法前面，比「所有命中里取最严」更能表达「一般放行、这几种情况除外」。规则
    样例在装载期按「首先命中的必须是本条」验，顺序写错起不来。
    """
    if _python_module(argv) in _PIP_MODULES:
        # D147：装包就按装包判，不管前面写了几个启动选项。
        pip_rule = next((r for r in rules if r.id == "package-install"), None)
        if pip_rule is not None:
            return pip_rule
    if _program(argv[0]) == "find" and _find_exec_reads_only(argv):
        read_rule = next((r for r in rules if r.id == "find-read"), None)
        if read_rule is not None:
            return read_rule
    prog = _program(argv[0]) if argv else ""
    cands = [(c, _cand_exps(argv, c, exps)) for c in bash_platform_tools.candidate_argvs(argv, prog)]
    return next((r for r in rules if any(_matches(r, c, ce) for c, ce in cands)), None)


def _python_module(argv: list[str]) -> str | None:
    """`python … -m <mod> …` 的 <mod>；跑脚本、-c 代码或不是 python 时 None。

    照 CPython 的命令行读法：选项可以成簇（`-Im pip`、`-mpip`），`-W`/`-X` 吃
    一个参数（紧连或下一项），`-c` 与 `-m` 结束选项，第一个非选项参数就是脚本、
    其后都是脚本自己的参数，`--` 之后也是脚本。
    """
    if not argv or not fnmatch.fnmatchcase(_program(argv[0]), "python*"):
        return None
    i = 1
    while i < len(argv):
        tok = argv[i]
        if tok == "--" or not tok.startswith("-") or tok == "-":
            return None
        if tok.startswith("--"):          # --version / --help …：没有取参数的
            i += 1
            continue
        j = 1
        while j < len(tok):
            ch = tok[j]
            if ch == "c":
                return None
            if ch == "m":
                rest = tok[j + 1:]
                if rest:
                    return rest
                return argv[i + 1] if i + 1 < len(argv) else None
            if ch in _PY_OPTS_WITH_ARG:
                if j + 1 == len(tok):
                    i += 1                # 参数在下一项
                break
            j += 1
        i += 1
    return None


def _stricter(a: Decision, b: Decision) -> Decision:
    return a if _SEVERITY[a] >= _SEVERITY[b] else b


def _escalate(d: Decision) -> Decision:
    return "ask" if d == "allow" else "deny"


def _inside(raw: str, workspace_root: str, base: str | None = None) -> bool:
    """这个操作数能否**被证明**落在 workspace 内。未展开的变量与 ~ 一律算不能。

    相对路径按 *base*（命令执行时的工作目录，见 :func:`_track_cwd`）解析，没给就是
    workspace 根。

    Windows：按 Git Bash 的读法（`/c/…`、`/tmp/…`、`C:\\…`、`C:/…`）规范化后再比，
    UNC、设备路径、ADS、8.3 短名、盘符相对路径这些特殊形式一律算不能（desk-S2C）。
    """
    if _windows():
        path = _win_operand(raw, base or workspace_root)
        if path is None:
            return False
        from topdown_agent.service import gitbash
        root = os.path.realpath(workspace_root) if _real_windows() else workspace_root
        return gitbash.inside(path, root)
    if not raw or raw.startswith("~") or "$" in raw:
        return False
    p = Path(raw)
    if not p.is_absolute():
        p = Path(base or workspace_root) / p
    try:
        p.resolve().relative_to(Path(workspace_root).resolve())
        return True
    except (ValueError, OSError):
        return False


# ── 同一条命令里的 cd（DEC-374 P3）──────────────────────────────────────────
# `cd analysis/pkg && zip -qr ../out.zip .` 的 `../out.zip` 在 analysis/ 里。相对路径
# 操作数按命令执行时的工作目录解析：只跟踪字面量 `cd <路径>`；别的能改变工作目录
# （或改变 cd 含义）的写法之后，工作目录记为不确定，其后的相对操作数至少询问。

@dataclass(frozen=True)
class _Cwd:
    """一条命令执行时可能的工作目录。

    ``paths``：可能的逻辑路径（绝对路径，`..` 已按 bash 的逻辑读法消去）；None 表示
    一个工作区外的目录——其后的相对操作数一律算越界。``known`` 为 False：前面有
    规则看不清的目录切换，``paths`` 不全。
    """
    paths: frozenset
    known: bool = True


_CWD_UNKNOWN = _Cwd(frozenset(), False)
_CWD_MAX = 16                     # 候选目录再多就不算了：当作不确定
_CWD_NAMES = frozenset({"cd", "pushd", "popd"})
# 在当前 shell 里执行运行时才知道的内容，或改变 cd 本身的含义（别名、关掉内建 cd）。
_CWD_OPAQUE = frozenset({"eval", "source", ".", "trap", "alias", "enable"})
# 内部是另一个 shell 进程：里面的 cd 不影响外面。
_CWD_SUBSHELLS = frozenset({"subshell", "command_substitution", "process_substitution"})


def _cwd_join(a: _Cwd, b: _Cwd) -> _Cwd:
    paths = a.paths | b.paths
    if len(paths) > _CWD_MAX:
        return _CWD_UNKNOWN
    return _Cwd(paths, a.known and b.known)


def _plain(text: str) -> str:
    return re.sub(r"[\\'\"]", "", text)


def _relative(raw: str) -> bool:
    """按工作目录解析的相对路径；绝对路径、`~`、含变量的照旧按 :func:`_inside` 判。"""
    if not raw or raw[0] in "/~" or "$" in raw:
        return False
    return not (_windows() and (raw[0] == "\\" or re.match(r"^[A-Za-z]:", raw)))


def _where(raw: str, workspace_root: str, cwd: _Cwd | None) -> str:
    """操作数相对 workspace 的位置：``in`` / ``out`` / ``unsure``（工作目录看不清）。"""
    if cwd is None or not _relative(raw):
        return "in" if _inside(raw, workspace_root) else "out"
    if None in cwd.paths or not all(_inside(raw, workspace_root, b) for b in cwd.paths):
        return "out"
    return "in" if cwd.known else "unsure"


def _cd_candidates(target: str, base: str) -> list[str] | None:
    """`cd target` 之后 bash 可能所在的目录（逻辑路径）；看不清时 None。

    bash 的 cd 先按逻辑路径消去 `..`（`link/..` 是 link 所在的目录），失败时再按物理
    路径；``set -P`` 也走物理路径。两种都算候选。
    """
    if _windows():
        path = _win_operand(target, base)
        return None if path is None else [path]
    joined = target if target.startswith("/") else os.path.join(base, target)
    return sorted({os.path.normpath(joined), os.path.realpath(joined)})


def _cd(s: _Cwd, target: str, workspace_root: str) -> _Cwd:
    absolute = not _relative(target)
    bases = (workspace_root,) if absolute else tuple(s.paths)
    out: set[str | None] = set()
    for base in bases:
        if base is None:
            out.add(None)
            continue
        cands = _cd_candidates(target, base)
        if cands is None:
            return _CWD_UNKNOWN
        for c in cands:
            if _inside(c, workspace_root):
                out.add(c)
            else:
                out.add(None)       # cd 到工作区外：其后的相对操作数一律越界
    if not out or len(out) > _CWD_MAX:
        return _CWD_UNKNOWN
    # `cd name`（不以 ./ ../ 开头）会先查 CDPATH、shopt cdable_vars 下还能当变量名用，
    # 而这两样都能用规则看不见的写法设置（`printf -v CD''PATH …`）。bash 只对 `/`、`./`、
    # `../` 开头的目标与 `.`、`..` 不查这两样：只有这几种算确定。
    pinned = absolute or target in (".", "..") or target.startswith(("./", "../"))
    return _Cwd(frozenset(out), (True if absolute else s.known) and pinned)


def _track_cwd(parsed: _Parsed, command: str, workspace_root: str,
               initial_cwd: _Cwd | None = None) -> tuple[dict[int, _Cwd], dict[int, _Cwd]]:
    """每条简单命令与每个写重定向执行时可能的工作目录，按起始字节索引。

    `&&` 与 `;`（换行）按顺序累积；`;` 之后 cd 可能失败、命令仍在原目录里跑，
    所以两处都算。子 shell 与命令替换结束后回到外层目录。管道、`||`、后台 `&`、
    条件与循环、函数体里出现目录切换时，整段与其后都记为不确定。
    """
    root = parsed.tree
    cmds: dict[int, _Cwd] = {}
    redirs: dict[int, _Cwd] = {}
    entered: dict[int, _Cwd] = {}       # 节点 id → 开始执行时的目录

    def nodes(node: Any, *, into_subshells: bool = True):
        stack = [node]
        while stack:
            n = stack.pop()
            yield n
            if into_subshells or n is node or n.type not in _CWD_SUBSHELLS:
                stack.extend(n.children)

    # 同名函数、别名、`enable -n cd`、eval / source 能让 cd 不再是内建 cd：此后任何 cd
    # 都当作看不清。（CDPATH / cdable_vars 在 _cd 里按目标写法处理。）
    literal_cd = True
    for n in nodes(root):
        if n.type == "function_definition":
            name = n.child_by_field_name("name")
            if name is not None and _plain(name.text.decode("utf-8", "replace")) in _CWD_NAMES:
                literal_cd = False
        elif n.type == "command":
            argv, _unexp = _argv_of(n)
            if argv and _plain(argv[0]) in _CWD_OPAQUE:
                literal_cd = False

    def effect(node: Any) -> tuple[str, str] | None:
        """("cd", 目标) / ("unknown", "") / None（不改变工作目录）。"""
        argv, unexpanded = _argv_of(node)
        if not argv:
            return None
        name = next((c for c in node.children if c.type == "command_name"), None)
        if (literal_cd and argv[0] == "cd" and name is not None and name.text == b"cd"
                and len(argv) == 2 and not unexpanded and _LITERAL.match(argv[1])
                and not argv[1].startswith("-")
                and not any(c.type == "variable_assignment" for c in node.children)):
            return ("cd", argv[1])
        head = argv[0]
        if ({_plain(a) for a in argv} & _CWD_NAMES or _plain(head) in _CWD_OPAQUE
                or _UNKNOWN_PROGRAM.search(head) or "{" in head):
            return ("unknown", "")
        return None

    def changes(node: Any) -> bool:
        return any(n.type == "command" and effect(n) is not None
                   for n in nodes(node, into_subshells=False))

    # 函数体在调用处执行，调用处的目录可能已被 cd 改过：有任何目录切换时按不确定判。
    moves = any(n.type == "command" and effect(n) is not None for n in nodes(root))
    if not moves and initial_cwd is None:
        return cmds, redirs           # 没有目录切换：与以前一样按 workspace 根判

    def mark_redirects(node: Any, s: _Cwd) -> None:
        for n in nodes(node, into_subshells=False):
            if n.type == "file_redirect":
                redirs[n.start_byte] = s

    def seq(children: list[Any], s: _Cwd) -> tuple[_Cwd, _Cwd]:
        cur = last = s
        for i, c in enumerate(children):
            if not c.is_named or c.type == "comment":
                continue
            succ, after = walk(c, cur)
            if i + 1 < len(children) and children[i + 1].type == "&":
                # 后台执行：它的 cd 不影响后面，但先后无法确定
                if after != cur:
                    cur = _Cwd(_cwd_join(cur, after).paths, False)
                last = cur
            else:
                cur, last = after, succ
        return last, cur

    def opaque(node: Any, s: _Cwd) -> tuple[_Cwd, _Cwd]:
        if not changes(node):
            seq(node.children, s)
            return s, s
        _succ, after = seq(node.children, s)
        vague = _Cwd(_cwd_join(s, after).paths, False)
        seq(node.children, vague)            # 重记一遍：整段按不确定的目录判
        return vague, vague

    def walk(node: Any, s: _Cwd) -> tuple[_Cwd, _Cwd]:
        """(成功执行后的目录, 不论成败之后的目录)。"""
        t = node.type
        entered[node.id] = s
        if t == "command":
            cmds[node.start_byte] = s
            mark_redirects(node, s)
            for c in node.children:
                walk(c, s)                   # 命令名与参数里的命令替换（子 shell，不改外层）
            eff = effect(node)
            if eff is None:
                return s, s
            if eff[0] == "unknown":
                return _CWD_UNKNOWN, _cwd_join(s, _CWD_UNKNOWN)
            new = _cd(s, eff[1], workspace_root)
            return new, _cwd_join(s, new)
        if t in ("program", "compound_statement"):
            return seq(node.children, s)
        if t in _CWD_SUBSHELLS:
            seq(node.children, s)
            return s, s
        if t == "redirected_statement":
            body = next((c for c in node.children if c.is_named and c.type not in (
                "file_redirect", "heredoc_redirect", "herestring_redirect")), None)
            result = walk(body, s) if body is not None else (s, s)
            # 重定向在它所属的那条语句开始时打开。语法树把 `a && b > o`、`a | b > o`
            # 的重定向挂在整个 list / pipeline 上，bash 却只给最后一段（b）。
            owner = body
            while owner is not None and owner.type in ("list", "pipeline") and owner.children:
                owner = owner.children[-1]
            at = entered.get(owner.id, s) if owner is not None else s
            for c in node.children:
                if c.type in ("file_redirect", "heredoc_redirect", "herestring_redirect"):
                    mark_redirects(c, at)
                    walk(c, at)
            return result
        if t == "list" and len(node.children) == 3 and node.children[1].type == "&&":
            left_succ, left_after = walk(node.children[0], s)
            right_succ, right_after = walk(node.children[2], left_succ)
            return right_succ, _cwd_join(left_after, right_after)
        if t == "file_redirect":
            seq(node.children, s)
            return s, s
        if t == "function_definition":
            seq(node.children, _CWD_UNKNOWN if moves else s)
            return (s, s) if not changes(node) else (_Cwd(s.paths, False),) * 2
        return opaque(node, s)

    start = initial_cwd or _Cwd(frozenset({workspace_root if _windows() else os.path.normpath(workspace_root)}))
    walk(root, start)
    return cmds, redirs


# ── 压缩包只读查看 ──────────────────────────────────────────────────────────
# 查看工作区外一个压缩包里有什么（`unzip -l x.jar`）不落任何盘，按 archive 规则的
# 「操作数越界升一档」却会被直接禁掉——模型据此认定文件不可访问而停下（案例 ②
# MS-GF+ 集成）。这里只认**完整**的只读形状：每个选项都在白名单里，且必须带列表 /
# 校验动作；出现任何不认识的选项（-d、-o、-x、-C、-I、--to-command…）就不算，
# 落回 archive 规则原来的判定。

_UNZIP_LIST_ACTIONS = frozenset("lvtZ")
_UNZIP_LIST_FLAGS = frozenset("lvtZqz")
# `unzip -Z` 之后的选项是 zipinfo 的。
_ZIPINFO_FLAGS = frozenset("12smlvhMtTz")
_TAR_LIST_LONG = frozenset({"--list", "--verbose", "--gzip", "--gunzip", "--bzip2",
                            "--xz", "--file"})


def _flag_cluster_ok(tok: str, allowed: frozenset[str]) -> bool:
    return len(tok) > 1 and tok[0] == "-" and not tok.startswith("--") \
        and all(ch in allowed for ch in tok[1:])


def _unzip_listing(args: list[str], *, zipinfo: bool) -> bool:
    opts = [a for a in args if a.startswith("-")]
    if zipinfo:
        return all(_flag_cluster_ok(o, _ZIPINFO_FLAGS) for o in opts) and bool(
            [a for a in args if not a.startswith("-")])
    if not opts:
        return False                       # 裸 `unzip x.zip` 就是解压
    zipinfo_mode = False
    action = False
    for o in opts:
        allowed = _ZIPINFO_FLAGS | {"Z"} if zipinfo_mode else _UNZIP_LIST_FLAGS
        if not _flag_cluster_ok(o, allowed):
            return False
        if "Z" in o:
            zipinfo_mode = True
        action = action or bool(set(o[1:]) & _UNZIP_LIST_ACTIONS)
    return action


def _jar_listing(args: list[str]) -> bool:
    if not args:
        return False
    head = args[0]
    mode = head[1:] if head.startswith("-") and not head.startswith("--") else head
    if mode and set(mode) <= set("tvf") and "t" in mode:
        # 旧式 `jar tf x.jar [成员…]`：模式串之后只能是包名与成员名。
        return not any(a.startswith("-") for a in args[1:])
    # 新式 `jar --list --file x.jar` / `jar -t -f x.jar`
    listing = False
    for a in args:
        if a in ("--list", "-t"):
            listing = True
        elif a in ("--verbose", "-v", "--file", "-f") or a.startswith("--file="):
            continue
        elif a.startswith("-"):
            return False
    return listing


def _tar_listing(args: list[str]) -> bool:
    if not args:
        return False
    listing = False
    rest = list(args)
    head = rest[0]
    # 旧式首参不带横线：`tar tzf x.tgz`
    if not head.startswith("-"):
        if not (set(head) <= set("tvfzjJ") and "t" in head):
            return False
        if "f" in head and not head.endswith("f"):
            return False
        listing = True
        rest = rest[1:]
    for a in rest:
        if ":" in a:
            return False                   # `host:file` 会被 tar 当远程归档（走 rsh）
        if a.startswith("--"):
            name = a.split("=", 1)[0]
            if name not in _TAR_LIST_LONG:
                return False
            listing = listing or name == "--list"
        elif a.startswith("-") and len(a) > 1:
            letters = a[1:]
            if not set(letters) <= set("tvfzjJ"):
                return False
            # `-ftz` 里 f 会吞掉后面的字母当文件名，这种形状不认。
            if "f" in letters and not letters.endswith("f"):
                return False
            listing = listing or "t" in letters
        elif ":" in a:
            return False                   # `host:file` 会被 tar 当远程归档（走 rsh）
    return listing


def _7z_listing(args: list[str]) -> bool:
    if not args or args[0] not in ("l", "t"):
        return False
    return all(a in ("-slt", "-ba", "-bd") for a in args[1:] if a.startswith("-"))


def archive_listing(argv: list[str]) -> bool:
    """这条命令是否只**列出或校验**压缩包内容、不解压也不写任何文件。"""
    if not argv:
        return False
    base, args = _program(argv[0]), list(argv[1:])
    if base == "unzip":
        return _unzip_listing(args, zipinfo=False)
    if base == "zipinfo":
        return _unzip_listing(args, zipinfo=True)
    if base == "jar":
        return _jar_listing(args)
    if base == "tar":
        return _tar_listing(args)
    if base == "7z":
        return _7z_listing(args)
    return False


ARCHIVE_EXTRACT_OUTSIDE = (
    "Listing archives outside the workspace is allowed (unzip -l / jar tf); "
    "extracting them is not — copy the archive into the workspace first."
)
# 创建归档（zip、tar -c …）越界：deny 回给模型，英文。archive 规则本身是 ask，越界升一档
# 必为 deny，所以越界没有中文（审批卡）版；看不清 cd 时的询问才进审批卡，见下面的 _ZH。
_CD_FOLLOWED = (
    "A cd in the same command is followed only when its path is a literal starting with "
    "./, ../ or / (after `;` or a newline the starting directory is checked as well, since "
    "the cd may fail); otherwise use paths relative to the workspace root.")
ARCHIVE_CREATE_OUTSIDE = "The archive output path resolves outside the workspace. " + _CD_FOLLOWED
ARCHIVE_INPUT_OUTSIDE = ("{path} (a file this archive command reads) resolves outside the "
                         "workspace. " + _CD_FOLLOWED)
ARCHIVE_CREATE_UNSURE_ZH = (
    "归档路径取决于同一条命令里无法静态确定的 cd；同一条命令里的 cd 只在字面量路径、"
    "且以 ./、../ 或 / 开头时才被跟踪（如 cd ./analysis/pkg），可改用这种写法或相对工作区根的路径"
)


def _archive_outputs(argv: list[str]) -> tuple[str, ...]:
    """Candidate archive output paths written when creating an archive."""
    base, args = _program(argv[0]), argv[1:]
    if base == "zip":
        first = next((a for a in args if not a.startswith("-")), None)
        return (first,) if first is not None else ()
    if base == "7z":
        return (args[1],) if len(args) > 1 and args[0] in ("a", "u") else ()
    if base in ("tar", "jar"):
        from topdown_agent.agent import bash_targets
        return bash_targets.tar_archive_outputs(args)
    return ()


def _archive_creates(argv: list[str]) -> bool:
    """这条归档命令是在创建（或追加）归档，而不是解压或查看。"""
    base, args = _program(argv[0]), argv[1:]
    from topdown_agent.agent import bash_targets
    shorts = bash_targets.archive_short_flags(base, args)
    if base == "zip":
        return True
    if base == "tar":
        first = args[0] if args and not args[0].startswith("-") else ""
        return bool(set(first + shorts) & set("cru")) or any(
            a.split("=", 1)[0] in ("--create", "--append", "--update") for a in args)
    if base == "7z":
        return bool(args) and args[0] in ("a", "u")
    if base == "jar":
        mode = args[0].lstrip("-") if args else ""
        return mode[:1] in ("c", "u") or "--create" in args or "--update" in args
    if base == "cpio":
        return "o" in shorts or "--create" in args
    if base in ("gzip", "bzip2", "xz"):
        return not (set(shorts) & set("dltL") or {"--decompress", "--uncompress", "--list",
                                                  "--test"} & set(args))
    return False


def network_profile() -> str:
    """部署的出网档：``"off"`` 或 ``"proxied"``。

    m8-b 会在 `service/sandbox.py` 里提供权威实现（白名单代理是否配起来了）。
    在它合入之前回落到现有的部署开关：开关关着就是 ``off``，此时 `network: true`
    的规则一律降为 deny——命令出不了网，与其让它在沙箱里静默失败，不如带着可读
    的理由挡在门口。
    """
    try:
        from topdown_agent.service import sandbox
    except Exception:
        return "off"
    fn = getattr(sandbox, "network_profile", None)
    if callable(fn):
        try:
            return str(fn())
        except Exception:
            return "off"
    try:
        return "proxied" if sandbox.network_allowed() else "off"
    except Exception:
        return "off"


def unsandboxed() -> bool:
    """是否桌面档：命令直接跑在用户机器上，没有 bwrap 兜底。

    Windows 上没有 bwrap，不论 STUDIO_SANDBOX_PROFILE 写没写都是桌面档：漏配这个
    变量时，T8 在 Windows 上实测按沙箱档判，`powershell` 批准一次就记成了前缀授权。
    """
    from topdown_agent.service.sandbox import is_desktop
    return is_desktop() or _windows()


def _desktop_autoallow(single: list[str] | None, workspace_root: str | None) -> bool:
    """桌面档：这次调用能否自动放行（D149，严格字面量白名单）。

    `single` 是 `_Parsed.single_literal`：已经保证整次调用只有这一条命令、
    每个 token 都是纯字面量、没有重定向。这里再要求命令名逐字在清单上，每个以
    `-` 开头的 token 都在它的允许选项里（`--x=v` 按 `--x=` 比），并且每个路径
    操作数——读命令的也算（D146：桌面档没有 bwrap 禁读兜底）——按字面量相对
    工作区解析后仍在工作区内（不跟踪 cd——cd 不在清单上）。
    """
    if not single:
        return False
    spec = (_desktop_cache or {}).get(single[0])
    if spec is None:
        return False
    operands: list[str] = []
    paths: list[str] = []
    pattern_given = False
    i = 1
    while i < len(single):
        tok = single[i]
        if tok.startswith("-"):
            name = tok.split("=", 1)[0] + "=" if "=" in tok else tok
            if name not in spec["options"]:
                return False
            if tok in spec["values"] or tok in spec["path_values"]:
                i += 1
                if i < len(single):
                    if tok in spec["path_values"]:
                        paths.append(single[i])
                    elif tok == "-e":
                        pattern_given = True
        else:
            operands.append(tok)
        i += 1
    if spec["pattern"] and not pattern_given and operands:
        operands = operands[1:]          # grep 的模式
    if spec["paths"]:
        paths += operands
    if spec["writes"] and not operands:
        return False
    if paths and not workspace_root:
        return False
    if not all(_inside(p, workspace_root) for p in paths):  # type: ignore[arg-type]
        return False
    if spec["files_only"]:
        # diff/cmp on a directory read its members, links included (cx review 3).
        if _windows():
            resolved = [_win_operand(p, workspace_root) for p in paths]  # type: ignore[arg-type]
            return bool(paths) and all(r is not None and os.path.isfile(r) for r in resolved)
        return bool(paths) and all(
            Path(workspace_root, p).resolve().is_file() for p in paths)  # type: ignore[arg-type]
    return True


def _grant(rule: Rule | None, argv: list[str]) -> str:
    """「本会话允许这个前缀」记进 approved_categories 的字符串。

    前缀长度 = 规则 pattern 的长度（没有规则时取命令名一位），所以批准
    `git status` 覆盖 `git status --short`，但不覆盖 `git commit`。
    """
    n = max(1, len(rule.pattern)) if rule is not None else 1
    prefix = " ".join(argv[:n]) if argv else ""
    return f"bash:{rule.id if rule else 'default'}:{prefix}"


_REDIRECT_EXPANSION_DENY = (
    "the redirect target {tgt} contains runtime expansion and cannot be statically "
    "verified inside the workspace; specify a literal path for each output or write "
    "per-item outputs inside the script "
    "（重定向至 {tgt} 的目标含运行时展开，无法静态确认在工作区内；"
    "可为各输出写出字面路径，或将逐项输出的写入放进脚本内部完成）"
)


def _expansion_only_denial(tgt: str, has_expansion: bool, static_prefix: str,
                           workspace_root: str, tgt_cwd: _Cwd | None) -> bool:
    """Whether a write redirect became 'out' solely because runtime expansion prevents static verification."""
    if not has_expansion or tgt.startswith("~"):
        return False
    if not static_prefix:
        return True
    return _where(static_prefix, workspace_root, tgt_cwd) != "out"


def _judge(argv: list[str], unexpanded: bool, redirects: list[tuple[str, _Cwd | None]],
           rules: tuple[Rule, ...], default: Decision, workspace_root: str | None,
           single: list[str] | None = None, cwd: _Cwd | None = None,
           redirect_meta: list[tuple[bool, str]] | None = None,
           subagent_draft_dir: Path | None = None, exps: tuple[bool, ...] | None = None,
           mode: str = "interactive", depth: int = 0) -> SimpleCmd:
    """*cwd*：这条命令执行时可能的工作目录（:func:`_track_cwd`）；None 即 workspace 根。"""
    eval_argv, wrapped, unresolvable = approval_tiers.unwrap_command(argv, windows=_windows())
    rule = _first_match(rules, eval_argv, exps)
    decision: Decision = rule.decision if rule else default
    read_only = bool(rule.read_only) if rule else False
    network = bool(rule.network) if rule else False
    reason = ""
    if rule is not None and rule.id == "package-install":
        from topdown_agent.service.local_packages import classify
        tail = None
        if _python_module(eval_argv) in _PIP_MODULES:
            tail = next((eval_argv[i + 1:] for i in range(1, len(eval_argv))
                         if _python_module(eval_argv[:i + 1]) in _PIP_MODULES), [])
        operation = classify(eval_argv, module_tail=tail)
        network = operation == "network"
        if operation == "readonly":
            decision, read_only = "allow", True

    # 只列出 / 校验压缩包：不落盘，包在哪都放行。写重定向照样在下面判。
    listing = rule is not None and rule.id == "archive" and archive_listing(eval_argv)
    if listing:
        decision, read_only = "allow", True

    # Check non-option path operands against workspace root; outside escalates by one tier.
    always_ask, switches, outside, unsure = False, [], [], []
    if rule is not None and rule.operands == "workspace" and workspace_root and not listing:
        where = inplace_guard.workspace_operands_for_rule(
            rule.id, eval_argv, (workspace_root, cwd, _where), unsandboxed=unsandboxed(), exps=exps)
        switches, outside, unsure = subagent_allowances.partition_workspace_operands(
            where, windows=_windows(), switch_re=_CMD_SWITCH)
        creates = rule.id == "archive" and _archive_creates(eval_argv)
        if switches:
            always_ask, decision, read_only = True, _stricter(decision, "ask"), False
            reason = f"{switches[0]} 在 Git Bash 里是 {switches[0][1].upper()}: 盘根目录，不是 cmd 的开关"
        if outside:
            decision, read_only = _escalate(decision), False
            if decision != "deny":
                reason = f"参数 {outside[0]} 不在 workspace 内"
            elif creates:
                reason = (ARCHIVE_CREATE_OUTSIDE if any(o in outside for o in _archive_outputs(eval_argv))
                          else ARCHIVE_INPUT_OUTSIDE.format(path=outside[0]))
            elif rule.id == "archive":
                reason = ARCHIVE_EXTRACT_OUTSIDE
            else:
                reason = (f"{outside[0]} is outside the workspace; this command may "
                          "only touch paths inside the workspace")
        elif unsure:
            decision, read_only = _stricter(decision, "ask"), False
            reason = reason or (ARCHIVE_CREATE_UNSURE_ZH if creates else (
                f"参数 {unsure[0]} 的位置取决于同一条命令里无法静态确定的 cd"
                "（只跟踪以 ./、../ 或 / 开头的字面量路径），需确认"))

    base, rule_id = _program(eval_argv[0]) if eval_argv else "", rule.id if rule else "default"
    g_state = bash_wrappers.InlineShellState(
        decision, read_only, reason, _grant(rule, eval_argv), rule_id, network, always_ask)
    g_ctx = bash_wrappers.InlineShellContext(
        evaluate, _stricter, workspace_root, subagent_draft_dir, cwd, mode, depth, exps, unexpanded, _where)
    op_flags = (bool(outside or unsure or switches), bool(rule and rule.operands == "workspace"),
                bool(workspace_root), bash_wrappers.uses_xargs_wrapper(argv, windows=_windows()))
    g = bash_wrappers.finalize_command_guards(
        g_state, (base, eval_argv, wrapped, unresolvable), g_ctx,
        unsandboxed=unsandboxed(), interpreters=_INTERPRETERS, operand_flags=op_flags)
    decision = g.decision  # type: ignore[assignment]: InlineShellState.decision is a Decision literal
    read_only, reason, grant, rule_id, network, always_ask = (
        g.read_only, g.reason, g.grant, g.rule_id, g.network, g.always_ask)
    if (not unsandboxed() and subagent_draft_dir is not None and rule is not None
            and rule.id == "permission-change" and not unexpanded and not wrapped
            and not unresolvable and not listing and not outside and not unsure
            and subagent_allowances.is_draft_chmod_allowed(eval_argv, workspace_root, cwd, subagent_draft_dir)):
        decision, read_only, reason, grant = "allow", False, "", ""

    if unexpanded and rule is not None and rule.operands == "workspace" and not workspace_root:
        decision = _stricter(decision, "ask")
        reason = reason or "参数里有未展开的变量，值在运行时才确定"

    if unsandboxed():
        grant = ""
        if mode != "auto" and not _desktop_autoallow(single, workspace_root):
            if decision != "deny":
                decision = _stricter(decision, "ask")
                reason = f"{reason}；{DESKTOP_OPAQUE_REASON}" if reason else DESKTOP_OPAQUE_REASON
            read_only = False
        # 危险能力（§4.3）：每次都问或直接拒，B 模式也不放行。
        danger = _dangerous(eval_argv)
        if danger is not None and decision != "deny":
            always_ask = True
            read_only = False
            if danger in WIN_DENY:
                decision, reason = "deny", WIN_DENY[danger]
            else:
                decision = _stricter(decision, "ask")
                what = "程序名在运行时才确定，可能是" if danger == "?" else f"{danger} 是"
                reason = f"{what}{DESKTOP_DANGEROUS_REASON}"

    # 写重定向：目标越界直接禁；落在 workspace 内也不再算只读。
    for idx, (tgt, tgt_cwd) in enumerate(redirects):
        if tgt in _NULL_SINKS:
            continue
        read_only = False
        if not workspace_root:
            continue
        place = _where(tgt, workspace_root, tgt_cwd)
        if place == "out":
            decision = "deny"
            has_exp, static_prefix = (
                redirect_meta[idx] if redirect_meta and idx < len(redirect_meta)
                else (False, tgt)
            )
            if _expansion_only_denial(tgt, has_exp, static_prefix, workspace_root, tgt_cwd):
                reason = _REDIRECT_EXPANSION_DENY.format(tgt=tgt)
            else:
                reason = (f"the redirect target {tgt} is outside the workspace; "
                          "write the output inside the workspace instead")
        elif place == "unsure" and decision != "deny":
            decision = _stricter(decision, "ask")
            reason = reason or (f"重定向目标 {tgt} 的位置取决于同一条命令里无法静态确定的 cd，需确认")

    if network and network_profile() == "off":
        decision = "deny"
        reason = ("this deployment has no egress proxy configured, so commands "
                  "that need the network are not run. For local pip artefacts, use "
                  "--no-index with explicit local wheel/source paths and local --find-links; "
                  "build dependencies must also be prepared locally")

    return SimpleCmd(
        argv=tuple(argv), decision=decision, rule_id=rule_id,
        read_only=read_only, network=network,
        justification=rule.justification if rule else "没有匹配的前缀规则",
        reason=reason, redirects=tuple(t for t, _c in redirects), grant=grant,
        always_ask=always_ask,
    )


# ── 凭据位置（D146）────────────────────────────────────────────────────────
# 清单与比法写在 bash_rules.yaml 的 credential_paths 一节（那里有完整说明）。
# 看不透的代码在运行时读什么这里看不见——这只是多加的一道。

_SEG_START = r"(?:^|[/\s=:(<>|;&,`{])"
_SEG_END = r"(?:$|[/\s):;|&<>,`}])"
_GLOB = re.compile(r"[*?\[]")
_PURE_WILDCARD = re.compile(r"^[*?]+$")
# 8.3 短名：前 1–6 个字符 + ~数字 + 可选扩展名（`SSH~1`、`APPDAT~1`、`PG-PAS~1`）。
_SHORT_NAME = re.compile(r"^([^~/]{1,6})~\d+(?:\.[^./]*)?$")
_WORD_SPLIT = re.compile(r"[\s;|&<>()`]+")
_BRACE = re.compile(r"\{([^{}]*,[^{}]*)\}")
# 解析时展开的变量：Git Bash 从服务给的环境里拿到这些（Linux 上只有 HOME）。
_PATH_VARS = ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA")
_RESOLVE_WORDS = 400      # 一次最多解析这么多个词（heredoc 里的整段脚本）
_GLOB_RESULTS = 200       # 一个通配最多展开这么多个


@dataclass(frozen=True)
class _CredSpec:
    segments: tuple[tuple[str, ...], ...]
    dotenv: str
    product_dirs: tuple[tuple[str, ...], ...]
    secret_words: tuple[str, ...]
    literal: tuple[re.Pattern[str], ...]


# key_files 的通配只认 `*`，且只在一段之内展开（不跨 `/`）。
_KEY_FILE_STAR = r"[^/\s:;|&<>,`]*"


_cred_cache: _CredSpec | None = None


def _coerce_credentials(raw: Any) -> _CredSpec:
    """`credential_paths`：段序列、.env 前缀、本产品目录与密钥词。"""
    if not isinstance(raw, dict):
        raise BashRuleError("credential_paths 必须是映射")
    extra = set(raw) - {"segments", "dotenv", "product_dirs", "secret_words",
                        "key_files", "match", "not_match"}
    lists = [raw.get(k) for k in ("segments", "product_dirs", "secret_words")]
    dotenv = raw.get("dotenv")
    if (extra or not all(isinstance(x, list) and x for x in lists)
            or not all(isinstance(s, str) and s and s == s.lower() and s.strip("/") == s
                       for x in lists for s in x)
            or not isinstance(dotenv, str) or not dotenv.startswith(".")):
        raise BashRuleError(f"credential_paths 非法（字段、非空列表、小写、首尾无 /）：{raw!r}")
    # 密钥文件名（`id_rsa*`、`*.pem`）：不论在哪个目录，按文件名认。只比字面量与真实路径。
    key_files = raw.get("key_files") or []
    if (not isinstance(key_files, list)
            or not all(isinstance(k, str) and k and k == k.lower() and "/" not in k
                       and k.strip("*") for k in key_files)):
        raise BashRuleError(f"credential_paths.key_files 非法（小写、不含 /）：{key_files!r}")
    segments, product_dirs, words = lists
    literal = (
        re.compile(_SEG_START + "(" + "|".join(re.escape(s) for s in segments) + ")" + _SEG_END),
        re.compile(_SEG_START + "(" + re.escape(dotenv) + r"[\w.-]*)" + _SEG_END),
        re.compile(_SEG_START + "(?:" + "|".join(re.escape(d) for d in product_dirs) + ")"
                   r"/(?:[^\s:;|&<>]*/)?([^/\s:;|&<>]*(?:"
                   + "|".join(re.escape(w) for w in words) + r")[^/\s:;|&<>]*)"),
    )
    if key_files:
        literal += (re.compile(
            _SEG_START + "(" + "|".join(re.escape(k).replace(r"\*", _KEY_FILE_STAR)
                                        for k in key_files) + ")" + _SEG_END),)
    return _CredSpec(
        segments=tuple(tuple(s.split("/")) for s in segments), dotenv=dotenv,
        product_dirs=tuple(tuple(d.split("/")) for d in product_dirs),
        secret_words=tuple(words), literal=literal)


def _cred_self_check(spec: _CredSpec, raw: dict) -> None:
    for kind in ("match", "not_match"):
        for sample in raw.get(kind) or []:
            hit = _reference(str(sample), spec, None)
            if (hit is None) == (kind == "match"):
                raise BashRuleError(
                    f"credential_paths 的 {kind} 样例 {sample!r} 判成了 {hit!r}")


def _readings(text: str) -> list[str]:
    """*text* 的两种读法：反斜杠当路径分隔符、反斜杠当 bash 转义。去掉引号，保留大小写。"""
    s = re.sub(r"['\"]", "", text)
    slash = re.sub(r"/{2,}", "/", s.replace("\\ ", " ").replace("\\", "/"))
    escaped = re.sub(r"\\(.)", r"\1", s)
    return [slash] if slash == escaped else [slash, escaped]


def _lower(s: str) -> str:
    s = s.lower()
    for var, path in (("localappdata", "localappdata"), ("appdata", "appdata/roaming")):
        s = re.sub(r"(?:\$\{" + var + r"\}|\$" + var + r"\b|%" + var + "%)", path, s)
    return s


def _braces(word: str) -> list[str]:
    """bash 的花括号展开（`.{ssh,aws}` → `.ssh` `.aws`），最多 64 个。"""
    out, todo = [], [word]
    while todo and len(out) + len(todo) <= 64:
        w = todo.pop()
        m = _BRACE.search(w)
        if not m:
            out.append(w)
            continue
        todo.extend(w[:m.start()] + alt + w[m.end():] for alt in m.group(1).split(","))
    return out + todo


def _words(reading: str) -> list[str]:
    out: list[str] = []
    for w in _WORD_SPLIT.split(reading):
        for e in _braces(w):
            out.extend(x for x in re.split(r"[=:,]", e) if x)
    return out


def _seg_hit(word_seg: str, cred_seg: str) -> bool:
    """一段词（小写）是否可能就是清单里的那一段：逐字、通配、或 8.3 短名。"""
    if word_seg == cred_seg:
        return True
    if _GLOB.search(word_seg):
        # bash：不以 . 开头的模式不匹配以 . 开头的名字（dotglob 默认关）。
        if cred_seg.startswith(".") and not word_seg.startswith("."):
            return False
        return fnmatch.fnmatchcase(cred_seg, word_seg)
    m = _SHORT_NAME.match(word_seg)
    if m:
        base = cred_seg.lstrip(".")
        base = base.rsplit(".", 1)[0] if "." in base else base
        return m.group(1) == re.sub(r"[ .]", "", base)[:6]
    return False


def _window_hit(segs: list[str], entry: tuple[str, ...]) -> int | None:
    """*entry* 在 *segs* 里（按段、允许通配与短名）出现的起点；纯通配段须有逐字段作伴。"""
    n = len(entry)
    for i in range(len(segs) - n + 1):
        win = segs[i:i + n]
        if (all(_seg_hit(w, c) for w, c in zip(win, entry))
                and not all(_PURE_WILDCARD.match(w) for w in win)):
            return i
    return None


def _fuzzy_reference(word: str, spec: _CredSpec) -> str | None:
    """含通配或 8.3 短名的词：按段比清单。"""
    segs = [s for s in word.split("/") if s]
    for entry in spec.segments:
        if not any(" " in c for c in entry) and _window_hit(segs, entry) is not None:
            return "/".join(entry)
    for seg in segs:          # .env 族：`.e*`、`.env*`、`ENV~1`
        if _seg_hit(seg, spec.dotenv) or (
                _GLOB.search(seg) and _seg_hit(seg, spec.dotenv + ".local")):
            return spec.dotenv
    for d in spec.product_dirs:
        i = _window_hit(segs, d)
        if i is not None:
            for seg in segs[i + len(d):]:
                if (_GLOB.search(seg) or _SHORT_NAME.match(seg)
                        or any(w in seg for w in spec.secret_words)):
                    return seg
    return None


def _literal_reference(text: str, spec: _CredSpec) -> str | None:
    for pattern in spec.literal:
        m = pattern.search(text)
        if m:
            return m.group(1)
    return None


def _expand(word: str) -> str | None:
    """`~`、`$HOME` 等展开成真实路径；还有别的变量或命令替换就给不出（None）。"""
    if word == "~" or word.startswith("~/"):
        word = os.path.expanduser("~") + word[1:]
    for var in _PATH_VARS:
        val = os.environ.get(var)
        if val:
            word = re.sub(r"\$\{" + var + r"\}|\$" + var + r"\b", lambda _m: val, word)
    return None if "$" in word or "`" in word or word.startswith("~") else word


def _local_path(word: str, workspace_root: str | None) -> str | None:
    """这个词按本机 shell 的读法落在哪个路径上（Windows：Git Bash 的读法）。"""
    if _windows():
        s = word.replace("\\", "/")
        m = re.match(r"^/([A-Za-z])(/.*)?$", s)
        if m:
            return f"{m.group(1)}:{m.group(2) or '/'}"
        if re.match(r"^[A-Za-z]:/", s):
            return s
        if s.startswith("/"):
            from topdown_agent.service import gitbash
            root, temp = _git_bash_context()
            return gitbash.to_windows(s, cwd=workspace_root or "", root=root, temp=temp)
        return f"{workspace_root}/{s}" if workspace_root else None
    if word.startswith("/"):
        return word
    return os.path.join(workspace_root, word) if workspace_root else None


def _resolved_reference(words: list[str], workspace_root: str | None,
                        spec: _CredSpec) -> str | None:
    """落得到磁盘上的词取真实路径（符号链接、联接点、8.3 短名、通配展开）再比。"""
    import glob
    import itertools
    seen: set[str] = set()
    # 反斜杠两种读法：bash 转义（`my\ dir`），与 Windows 路径分隔符（_local_path 里换成 /）。
    variants = (v for w in words for v in dict.fromkeys((w, re.sub(r"\\(.)", r"\1", w))))
    for word in variants:
        if len(seen) >= _RESOLVE_WORDS:
            break
        if not word or word in seen or word.startswith("-"):
            continue
        seen.add(word)
        expanded = _expand(word)
        path = _local_path(expanded, workspace_root) if expanded else None
        if not path:
            continue
        try:
            found = [path]
            if _GLOB.search(path):
                # 整条通配展不开时退到更短的前缀：`k*/id_rsa` 里 k* 是一个穿不过的
                # 联接点时，整条展开为空，而 k* 本身展得开（再按上面解析）。
                parts = path.replace("\\", "/").split("/")
                found = []
                for n in range(len(parts), 0, -1):
                    pattern = "/".join(parts[:n])
                    if not _GLOB.search(pattern):
                        break
                    found = list(itertools.islice(glob.iglob(pattern), _GLOB_RESULTS))
                    if found:
                        break
            for p in found:
                # 取最深的已存在前缀：穿不过的联接点后面的路径 lexists 答 False。
                while not os.path.lexists(p):
                    parent = os.path.dirname(p)
                    if parent == p:
                        break
                    p = parent
                else:
                    try:
                        real = _lower(os.path.realpath(p).replace("\\", "/"))
                    except OSError:
                        # 存在却解析不了（Windows 普通用户令牌穿不过的联接点，WinError 448）：
                        # 证明不了它不指向凭据，按凭据处理。
                        return f"{word} (a link that cannot be resolved)"
                    hit = _literal_reference(real, spec) or _literal_reference(real + "/", spec)
                    if hit:
                        return hit
                    continue
        except (OSError, ValueError):
            continue
    return None


def credential_reference(text: str, *, workspace_root: str | None = None) -> str | None:
    """*text*（命令、代码或路径）里提到的第一个凭据位置；没有就 None。

    *workspace_root* 给了才解析相对路径（`cat lnk/id_rsa`，lnk 指向 ~/.ssh）。
    """
    if not isinstance(text, str) or not text:
        return None
    load_rules()
    return _reference(text, _cred_cache, workspace_root) if _cred_cache else None


def credential_patterns() -> tuple[str, ...]:
    """Serializable lexical rules for the isolated directory search worker."""
    load_rules()
    return tuple(pattern.pattern for pattern in _cred_cache.literal) if _cred_cache else ()


def _reference(text: str, spec: _CredSpec, workspace_root: str | None) -> str | None:
    readings = _readings(text)
    # 整段也当一个词：文件工具的路径参数里可以有空格（`my data/x.csv`）。
    words: list[str] = [r for r in readings if "\n" not in r and len(r) < 4096]
    for reading in readings:
        low = _lower(reading)
        hit = _literal_reference(low, spec)
        if hit:
            return hit
        for word in _words(low):       # 花括号展开之后的词，另比通配与短名
            hit = _literal_reference(word, spec) or (
                _fuzzy_reference(word, spec) if _GLOB.search(word) or "~" in word else None)
            if hit:
                return hit
        words.extend(_words(reading))
    return _resolved_reference(words, workspace_root, spec)


def credential_in_tokens(tokens: list[str], workspace_root: str | None) -> str | None:
    """解析器给出的 token（引号已去掉，`'my dir/k'` 是一个词）按真实路径比。"""
    load_rules()
    return _resolved_reference(tokens, workspace_root, _cred_cache) if _cred_cache else None


def credential_denial(found: str) -> str:
    return (f"this call refers to {found!r}, a credential location; reading "
            "credentials is not allowed on the desktop (not even with approval)")


# ── 对外接口 ────────────────────────────────────────────────────────────────

def classify(command: str, *, workspace_root: str | None = None) -> list[SimpleCmd]:
    """把一次 bash 调用拆成逐条判定过的简单命令。

    解析不了时返回空列表——调用方要按「无法解析 → 询问」处理，
    :func:`evaluate` 已经替大多数调用方做了这件事。
    """
    return list(evaluate(command, workspace_root=workspace_root).commands)


_HEREDOC_START = re.compile(r"<<-?[ \t]*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")


def _close_heredocs(command: str) -> str | None:
    """补上文件尾处缺失的 here-doc 结束行；没有缺的返回 None。"""
    missing = []
    for m in _HEREDOC_START.finditer(command):
        delim = m.group(2)
        rest = command[m.end():]
        if not re.search(rf"(?m)^[ \t]*{re.escape(delim)}[ \t]*$", rest):
            missing.append(delim)
    if not missing:
        return None
    return command.rstrip("\n") + "".join(f"\n{d}" for d in reversed(missing)) + "\n"


def evaluate(command: str, *, workspace_root: str | None = None, subagent_draft_dir: Path | None = None,
             mode: str = "interactive", _depth: int = 0, _initial_cwd: _Cwd | None = None) -> BashVerdict:
    """整次调用的判定：逐条拆、逐条判、取最严。"""
    rules, default = load_rules()
    default = approval_tiers.effective_default(default, unsandboxed=unsandboxed(), mode=mode)
    if not isinstance(command, str) or not command.strip():
        return BashVerdict("ask", "没有可判定的命令", (), True, False, False)

    if unsandboxed() and (cred := credential_reference(command, workspace_root=workspace_root)) is not None:
        return BashVerdict("deny", credential_denial(cred), (), True, False, False)

    parsed = _parse(command)
    if parsed is not None and parsed.has_error:
        # bash 把文件尾当作未写结束行的 here-doc 的结束（只给 warning 照常执行）；
        # 补上结束行再解析，判定的就是 bash 实际会跑的命令。cai2019 BU：模型常漏写
        # `python - <<'PY'` 的结尾 PY，目标模式下被当成"解析不了"拒了 4 次。
        closed = _close_heredocs(command)
        if closed is not None:
            reparsed = _parse(closed)
            if reparsed is not None and not reparsed.has_error:
                parsed = reparsed
    verdict = approval_tiers.unparsed_verdict(
        command, parsed, (SimpleCmd, BashVerdict),
        unsandboxed=unsandboxed(), unparseable=UNPARSEABLE)
    if verdict is not None:
        return verdict
    if unsandboxed():
        cred = credential_in_tokens(
            [tok for argv, _unexp, _start in parsed.argvs for tok in argv[1:]]
            + [tgt for tgt, _pos in parsed.redirects], workspace_root)
        if cred is not None:
            return BashVerdict("deny", credential_denial(cred), (), True, False, False)

    # 重定向节点是命令的兄弟而不是子节点（`echo x > /etc/passwd` 的 command 只有
    # ['echo','x']），按源码位置归给它前面最近的那条命令。
    starts = [start for _argv, _unexp, start in parsed.argvs]
    cwds, redirect_cwds = (_track_cwd(parsed, command, workspace_root, _initial_cwd)
                           if workspace_root and parsed.tree is not None else ({}, {}))
    meta = (parsed.redirect_meta if len(parsed.redirect_meta) == len(parsed.redirects)
            else [(False, tgt) for tgt, _pos in parsed.redirects])
    per_cmd: list[list[tuple[str, _Cwd | None]]] = [[] for _ in starts]
    per_meta: list[list[tuple[bool, str]]] = [[] for _ in starts]
    for (target, pos), rmeta in zip(parsed.redirects, meta):
        owners = [i for i, start in enumerate(starts) if start < pos]
        if owners:
            per_cmd[owners[-1]].append((target, redirect_cwds.get(pos)))
            per_meta[owners[-1]].append(rmeta)
    cmds = [
        SimpleCmd(tuple(argv), "allow", "local-function", False, False,
                  "调用本命令内定义的函数；函数体里的每条命令已逐条判定")
        if (argv[0] in parsed.function_names and not per_cmd[i]
            and parsed.argvs[i][2] >= parsed.function_names[argv[0]]
            # a name the rule table knows stays that command: the definition may not run
            and _first_match(rules, argv) is None) else
        _judge(argv, unexpanded, per_cmd[i], rules, default, workspace_root,
               parsed.single_literal, cwds.get(pos),
               redirect_meta=per_meta[i], subagent_draft_dir=subagent_draft_dir, exps=parsed.exps.get(pos),
               mode=mode, depth=_depth)
        for i, (argv, unexpanded, pos) in enumerate(parsed.argvs)
    ]
    cmds = approval_tiers.apply_env_prefixes(parsed.tree, parsed.argvs, cmds, _stricter)

    decision: Decision = "allow"
    reason = ""
    for c in cmds:
        if _SEVERITY[c.decision] > _SEVERITY[decision]:
            decision = c.decision
            sep = ": " if c.decision == "deny" else "："
            reason = f"`{c.text}`{sep}{c.reason or c.justification}"
    if parsed.has_function_def:
        decision, reason = "deny", ("the command defines a shell function "
                                    "(the shape of a fork bomb)")
    if parsed.piped_into_shell or (parsed.piped_into_win_shell and unsandboxed()):
        decision, reason = "deny", ("the output of a command is piped straight "
                                    "into a shell or interpreter")
    if not cmds:
        return BashVerdict("ask", "没有可判定的命令", (), True, False, False)

    return BashVerdict(
        decision=decision,
        reason=reason or (cmds[0].justification if len(cmds) == 1 else "全部命令均可自动放行"),
        commands=tuple(cmds),
        parsed=True,
        read_only=all(c.read_only for c in cmds) and decision == "allow",
        network=any(c.network for c in cmds),
    )


def needs_network(command: str) -> bool:
    """这次调用里有没有需要出网的命令（m8-b 据此决定桥 socket 与 seccomp 档）。

    解析不了时返回 False：给不出证据就不开网，方向与本模块其余部分一致
    （判定上保守 = 问用户，能力上保守 = 不给）。
    """
    try:
        return evaluate(command).network
    except Exception:
        return False


def has_offline_package_operation(command: str) -> bool:
    """Keep the whole shell invocation offline when it contains a local package operation.

    A later network command must be submitted separately; sharing its bridge
    with a local build would also expose that bridge to the build backend.
    Other approved commands retain the deployment's existing network profile.
    """
    try:
        return any(c.rule_id == "package-install" and not c.network
                   for c in evaluate(command).commands)
    except Exception:
        return False


# 装载即自检。规则表错了要让服务起不来，而不是带着一张错表默默放行；顺带把 YAML
# 读盘与 tree-sitter 初始化钉死在 import 期——这两件事若发生在事件循环上，
# blockbuster 会当场拦下来（本项目已经为同步 IO 踩过三次）。
load_rules()
