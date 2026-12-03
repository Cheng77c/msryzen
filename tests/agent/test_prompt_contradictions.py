"""Contradictions resolved in the static system prompt stay resolved (L5 §2.1, §4, §6).

Each check names a combination that must not come back: two sentences that pull
the model in opposite directions, one rule stated in several places with
different conditions, or a rule the prefix must carry. The wording itself is held
by the prompt snapshot (``tests/golden/prompts/system_prompt.txt``).

The checks match concepts, not sentences: each concept is a set of words and
phrasings, and "stated once" counts rule units (a bullet with its continuation
lines, or a paragraph) that carry the concept. Every check runs on the
sentences it replaced, and every sub-criterion on a rephrased counterexample,
so none of them passes vacuously and none is beaten by saying the old rule in
other words.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import pytest

from topdown_agent.agent.prompts import SYSTEM_PROMPT

_AUTOSEARCH_CARD = Path(__file__).resolve().parents[2] / "topdown_agent" / "skills" / "autosearch" / "SKILL.md"

_CN_NUM = r"(?:[一二两三四五六七八九十]|\d+)"
_EN_NUM = r"(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)"
_UNIT_START_RE = re.compile(r"\s*(?:[-*]|\d+\.)\s|#")


def _section(heading: str, text: str) -> str | None:
    """The text from the ``## <heading>`` line up to the next ``## `` heading."""
    start = text.find(f"## {heading}")
    if start < 0:
        return None
    end = text.find("\n## ", start + 1)
    return text[start:end if end >= 0 else len(text)]


def _units(text: str) -> list[str]:
    """Rule units: a bullet, numbered item or heading with its continuation lines, or a paragraph."""
    units: list[str] = []
    current: list[str] = []
    for line in text.splitlines():
        if not line.strip() or _UNIT_START_RE.match(line):
            if current:
                units.append(" ".join(current))
            current = [line.strip()] if line.strip() else []
        else:
            current.append(line.strip())
    if current:
        units.append(" ".join(current))
    return units


def _sentences(text: str) -> list[str]:
    flat = " ".join(text.split())
    return [s for s in re.split(r"(?<=[.。；;])\s*", flat) if s]


def _has(pattern: str, text: str) -> bool:
    return re.search(pattern, text, re.IGNORECASE) is not None


# ── M1 ──────────────────────────────────────────────────────────────────────
_PARAM_BAN_EN_RE = re.compile(
    r"\b(?:no|never|don't|do not|avoid)\b[^.\n]{0,40}?\bparameter (?:names?|keys?)\b", re.IGNORECASE)
_PARAM_BAN_ZH_RE = re.compile(
    r"(?:不|别|勿|不要|不得)[^。\n]{0,6}?(?:吐|说|念|提|露|暴露|告诉|透露)[^。\n]{0,20}?参数(?:名|键)")
_PARAM_ALLOWED_RE = re.compile(
    r"参数(?:名|键)[^。\n]{0,20}?(?:可以说|可以提|不算泄露)"
    r"|parameter (?:names?|keys?)[^.\n]{0,30}?(?:may|can) be (?:named|said)",
    re.IGNORECASE)


def check_parameter_names_not_banned(prompt: str) -> list[str]:
    """M1: parameter keys and values may be named; only internal identifiers are off limits."""
    problems = []
    if any("unless" not in m.group(0) for m in _PARAM_BAN_EN_RE.finditer(prompt)):
        problems.append("ban_en")
    if _PARAM_BAN_ZH_RE.search(prompt):
        problems.append("ban_zh")
    if not _PARAM_ALLOWED_RE.search(prompt):
        problems.append("no_allowance")
    return problems


# ── M4 ──────────────────────────────────────────────────────────────────────
def check_run_json_has_one_owner(prompt: str) -> list[str]:
    """M4: run.json belongs to the run group, not to each step's own .run/."""
    owner = r"run group|运行组|流程目录|workflow directory|group directory"
    unowned = [u for u in _units(prompt) if "run.json" in u and not _has(owner, u)]
    return ["unowned"] if unowned else []


# ── M5 ──────────────────────────────────────────────────────────────────────
_TOOL_COUNT_RE = re.compile(
    r"(?:只有|仅有|只用|仅用|仅|只|就|一共|总共|共|合计)[^。，,；;\n]{0,6}?"
    + _CN_NUM + r"\s*[个种样]?[^。，,；;\n]{0,6}?工具"
    r"|\b(?:only|just|exactly|in total|a total of)\b[^.,;\n]{0,24}?\b" + _EN_NUM + r"\b[^.,;\n]{0,24}?\btools\b",
    re.IGNORECASE,
)


def check_no_fixed_tool_count(prompt: str) -> list[str]:
    """M5: tools are listed by role; a fixed count drifts from the registry."""
    return ["count"] if _TOOL_COUNT_RE.search(prompt) else []


# ── M7 / X11 ────────────────────────────────────────────────────────────────
_ASK_USER = r"向用户|问用户|请用户|让用户|ask the user"


def check_fasta_rule_has_three_layers(prompt: str) -> list[str]:
    """M7: workspace FASTA, then UniProt for a stated species, else ask the user."""
    section = _section("蛋白数据库（FASTA Database Policy）", prompt)
    if section is None:
        return ["no_section"]
    first = [re.search(p, section, re.IGNORECASE) for p in (r"工作区|项目文件夹|workspace", r"uniprot", _ASK_USER)]
    problems = []
    if None in first or [m.start() for m in first] != sorted(m.start() for m in first):
        problems.append("order")
    for label, pattern in (
        ("reviewed", r"reviewed|Swiss-Prot|已审阅"),
        ("isoform", r"异构体|isoform"),
        ("source", r"来源|\bsource\b"),
        ("entries", r"条目数|条数|entry count|number of entries"),
    ):
        if not _has(pattern, section):
            problems.append(label)
    return problems


def check_fasta_ask_covers_offline_and_unknown_species(prompt: str) -> list[str]:
    """X11: with no species, a failed download or no network, ask instead of guessing a database."""
    section = _section("蛋白数据库（FASTA Database Policy）", prompt)
    if section is None:
        return ["no_section"]
    unknown = r"物种不明|物种不清楚|不知道物种|没说物种|species (?:is )?unknown|unknown species|no species"
    ask = [u for u in _units(section) if _has(unknown, u)]
    if len(ask) != 1:
        return ["ask_layer"]
    return [
        label
        for label, pattern in (
            ("download", r"下载失败|下载不成功|下载出错|download fail"),
            ("offline", r"离线|无法联网|没有网络|不能联网|断网|offline|no network"),
            ("ask", _ASK_USER),
        )
        if not _has(pattern, ask[0])
    ]


# ── M8 ──────────────────────────────────────────────────────────────────────
_RECUR_RE = re.compile(
    r"(?:同一|同样的?|相同的?|同)[^。；;\n]{0,6}?(?:错误|错|报错|失败)[^。；;\n]{0,12}?(?:再次|又|重复|再)(?:出现|发生|现|报)"
    r"|\bsame (?:error|failure)\b[^.;\n]{0,30}?\b(?:recurs?|again|repeats?|reappears?)\b",
    re.IGNORECASE,
)
_CAUSE_GUESS_RE = re.compile(
    r"(?:RUNTIME_ERROR|validation failed|reject\w*|校验失败|报错|被拒)[^.。\n]{0,40}?"
    r"(?:almost always|usually|most likely|probably|多半|通常|基本|大多|一般)[^.。\n]{0,30}?(?:path|路径)",
    re.IGNORECASE,
)


def check_retry_rule_stated_once(prompt: str) -> list[str]:
    """M8: one retry-and-stop rule; no guess that a rejection usually means a bad path."""
    problems = []
    if _CAUSE_GUESS_RE.search(prompt):
        problems.append("cause_guess")
    if sum(1 for u in _units(prompt) if _RECUR_RE.search(u)) != 1:
        problems.append("stated_once")
    return problems


# ── M10 ─────────────────────────────────────────────────────────────────────
_RANK_RE = re.compile(
    r"最高|首要|头号|至高|第一要务|铁律|压倒一切"
    r"|top priority|highest priority|above all|overrides? (?:everything|all)|cardinal rule|golden rule|iron rule",
    re.IGNORECASE,
)
_CLAIM_RE = re.compile(
    r"做成|完成|搭好|就绪|已提交|提交了|运行中|在运行|开始运行|正在排队|产出|\b(?:done|completed?|submitted|running|queued|outcome)\b",
    re.IGNORECASE,
)
_EVIDENCE_RE = re.compile(
    r"回执|句柄|成功返回|返回了?成功|工具调用|调用了?工具|调过工具|作证据"
    r"|\b(?:receipts?|handles?|returned successfully|tool calls?|evidence)\b",
    re.IGNORECASE,
)
_QUOTED_RE = re.compile(r'"[^"\n]*"|「[^」\n]*」|“[^”\n]*”')
_WORKFLOW_ONLY_EVIDENCE_RE = re.compile(r"\bedit_workflow\b|\brun_workflow\b")
_GENERAL_EVIDENCE_RE = re.compile(
    r"一切|所有|其余|通用|不限于|涵盖|对应工具|实有文件|without its evidence",
    re.IGNORECASE,
)


def check_one_evidence_rule(prompt: str) -> list[str]:
    """M10: one rule ties general outcome, artifact, submitted and running claims to evidence."""
    problems = []
    if _RANK_RE.search(prompt):
        problems.append("rank")
    # A quoted claim ("I am running") is an example of what not to say, not a claim the rule is about.
    rules = [u for u in _units(prompt) if _CLAIM_RE.search(_QUOTED_RE.sub("", u)) and _EVIDENCE_RE.search(u)]
    if len(rules) != 1:
        problems.append("stated_once")
    else:
        rule = rules[0]
        if not (
            _has(r"做成|完成|outcome|done", rule)
            and _has(r"已提交|submitted", rule)
            and _has(r"运行|running", rule)
            and _has(r"文件|工件|产物|artifacts?", rule)
        ):
            problems.append("coverage")
        if _WORKFLOW_ONLY_EVIDENCE_RE.search(rule) and not _GENERAL_EVIDENCE_RE.search(rule):
            problems.append("too_narrow")
    return problems


# ── M11 ─────────────────────────────────────────────────────────────────────
_ONCE_PER_SESSION_RE = re.compile(
    r"(?:每|一个|同一|整个)[^。；;\n]{0,4}(?:会话|对话|线程)[^。；;\n]{0,12}?(?:只|仅|最多|至多)[^。；;\n]{0,6}?(?:一次|1\s*次|一遍)"
    r"|\bonce (?:per|a|each|every) (?:session|conversation|thread)\b",
    re.IGNORECASE,
)
_ANY_PARAMETER_RE = re.compile(
    r"(?:任何|每个|每一个|所有|每次)[^。；;\n]{0,6}?参数[^。；;\n]{0,6}?(?:前|之前)[^。；;\n]{0,8}?(?:查|describe)"
    r"|\bbefore (?:setting |changing )?(?:any|every|each) parameter",
    re.IGNORECASE,
)


def check_describe_not_rationed(prompt: str) -> list[str]:
    """M11: a schema already read this session is reused, not banned from a second look."""
    problems = []
    if _ONCE_PER_SESSION_RE.search(prompt):
        problems.append("once_per_session")
    if _ANY_PARAMETER_RE.search(prompt):
        problems.append("before_any_parameter")
    return problems


# ── M9 ──────────────────────────────────────────────────────────────────────
_SELF_CONFIRM_RE = re.compile(
    r"(?:先|事先|提前|执行前|之前|前)[^。；;\n]{0,6}?(?:向|跟|问|征得|征求|请)[^。；;\n]{0,3}?用户[^。；;\n]{0,4}?(?:确认|同意|许可|批准)"
    r"|征得用户同意|\bask the user (?:to confirm|for confirmation|first|before)\b|\bconfirm with the user\b",
    re.IGNORECASE,
)
_ABORT_APPROVAL_RE = re.compile(
    r"(?:中止|终止|停止|停掉|\babort|\bstop|\bcancel)[^。\n]{0,30}?(?:审批|批准|approval|approve)", re.IGNORECASE)
_DELETE_APPROVAL_RE = re.compile(r"(?:删除|\bdelet\w*)[^。\n]{0,10}?(?:审批|批准|approval|approve)", re.IGNORECASE)


def check_autosearch_confirmation_left_to_the_gate(text: str) -> list[str]:
    """M9: the agent drives AutoSearch; the approval gate confirms a deletion and does not ask before an abort."""
    problems = []
    if _SELF_CONFIRM_RE.search(text):
        problems.append("self_confirm")
    if _ABORT_APPROVAL_RE.search(text):
        problems.append("abort_approval")
    if not _DELETE_APPROVAL_RE.search(text):
        problems.append("delete_approval")
    return problems


# ── P1-P3 ───────────────────────────────────────────────────────────────────
_ONLY_ON_REQUEST_RE = re.compile(
    r"仅当用户要求报告"
    r"|没有用户请求时[^。\n]{0,20}对话里"
    r"|只在用户要求[^。\n]{0,24}(?:交付物|报告)"
    r"|默认在对话中给出结论"
    r"|用户要求报告或文件时加载"
    r"|\b(?:only\s+(?:when\s+the\s+user\s+(?:asks|requests)|on\s+request)|default\s+to\s+evidence\s+in\s+chat)\b"
    r"[^.\n]{0,40}?\b(?:report|artifact|deliverables?)\b"
    r"|\b(?:report|deliverables?)\b[^.\n]{0,40}?\bonly\s+(?:on\s+request|when\s+(?:the\s+user\s+)?(?:asks|requested))\b",
    re.IGNORECASE,
)


def _has_default_html(scope: str) -> bool:
    zh = _has(r"默认", scope) and _has(r"自包含", scope) and _has(r"HTML", scope) and "analysis_report.html" in scope
    en = (
        _has(r"\bdefault\b", scope)
        and _has(r"self-contained", scope)
        and _has(r"\bHTML\b", scope)
        and "analysis_report.html" in scope
    )
    return zh or en


def _has_no_markdown_final(scope: str) -> bool:
    return _has(r"不以\s*Markdown\s*作(?:为)?最终报告", scope) or _has(
        r"not\s+Markdown\s+as\s+(?:the\s+)?final\s+report", scope
    )


def _has_chat_exceptions(scope: str) -> bool:
    zh = (
        _has(r"状态查询", scope)
        and _has(r"单(?:个)?指标", scope)
        and _has(r"失败解释", scope)
        and _has(r"对话", scope)
    )
    en = (
        _has(r"status\s+checks?", scope)
        and _has(r"single-metric", scope)
        and _has(r"failure\s+explanations?", scope)
        and _has(r"\bchat\b", scope)
    )
    return zh or en


def check_default_html_report_delivery(text: str) -> list[str]:
    """P1-P3: full analysis, wrapup, and goal closure default to registered self-contained HTML reports."""
    if "## 身份与开场" in text or "## 场景入口" in text:
        scope_raw = _section("场景入口", text)
        if scope_raw is None:
            return ["no_section"]
    else:
        scope_raw = text
    scope = " ".join(scope_raw.split())
    problems = []
    if _ONLY_ON_REQUEST_RE.search(scope):
        problems.append("only_on_request")
    if not _has_default_html(scope):
        problems.append("default_html")
    if not _has_no_markdown_final(scope):
        problems.append("no_markdown_final")
    if not _has(r"登记|\bcreate_artifact\b|\bregister\b", scope):
        problems.append("register_artifact")
    if not _has_chat_exceptions(scope):
        problems.append("chat_exceptions")
    return problems


# ── emphasis ────────────────────────────────────────────────────────────────
_EMPHASIS_RE = re.compile(
    r"\b(?:CRITICAL|MANDATORY|STRICTLY|NEVER|MUST|NOT|IMPORTANT|ALWAYS|ABSOLUTELY)\b"
    r"|最高|铁律|严禁|口诀|绝不|务必|切记|千万|一定要"
)


def check_no_emphasis_words(prompt: str) -> list[str]:
    """Rules carry no emphasis words: they dilute the priority they claim (L5 §2)."""
    return ["emphasis"] if _EMPHASIS_RE.search(prompt) else []


# ── R13 ─────────────────────────────────────────────────────────────────────
def check_failed_run_numbers_rule(prompt: str) -> list[str]:
    """R13: the reply rules say a failed run gets no numbers, and a verified one keeps its counts."""
    section = _section("回复规范", prompt)
    if section is None:
        return ["no_section"]
    rules = [
        u for u in _units(section)
        if _has(r"失败|failed", u) and _has(r"数字|计数|数值|numbers?|counts?", u)
        and _has(r"不给|不报|不要给|不提供|no numbers?|do not give|don't give|don't report", u)
    ]
    if len(rules) != 1:
        return ["rule"]
    return [
        label
        for label, pattern in (
            ("refused", r"被拒|拒绝|refused|rejected"),
            ("verified", r"经核验|核验|核实|verified"),
            ("keeps_counts", r"不丢弃|保留[^。]{0,6}计数|keeps? (?:its|the) counts?"),
        )
        if not _has(pattern, rules[0])
    ]


# ── R14 / X12 ───────────────────────────────────────────────────────────────
_ASK_BEFORE_CHANGE_RE = re.compile(
    r"(?:改|修改|调整|更改|动)[^。\n]{0,12}?参数[^。\n]{0,8}?(?:前|之前)[^。\n]{0,8}?(?:先问|询问|问用户|征求|请示)"
    r"|\bbefore (?:you )?(?:change|changing|modify|modifying)[^.\n]{0,40}?parameter[^.\n]{0,40}?\bask\b",
    re.IGNORECASE,
)


def check_non_default_parameters_reported(prompt: str) -> list[str]:
    """R14 / X12: the prefix has the agent pick parameters, then report each non-default one with its source."""
    problems = ["ask_before_change"] if _ASK_BEFORE_CHANGE_RE.search(prompt) else []
    section = _section("回复规范", prompt)
    if section is None:
        return [*problems, "no_section"]
    rules = [u for u in _units(section) if _has(r"默认|default", u) and _has(r"来源|\bsources?\b", u)]
    if len(rules) != 1:
        return [*problems, "rule"]
    problems += [
        label
        for label, pattern in (
            ("source_user", r"用户指定|用户给定|用户要求|用户提出|user-specified|the user"),
            ("source_task", r"题面|任务描述|题目|task statement|the task"),
            ("source_judgment", r"你的判断|你自己的判断|自行判断|your (?:own )?judge?ment"),
        )
        if not _has(pattern, rules[0])
    ]
    return problems


CHECKS: dict[str, Callable[[str], list[str]]] = {
    "m1_parameter_names": check_parameter_names_not_banned,
    "m4_run_json_owner": check_run_json_has_one_owner,
    "m5_tool_count": check_no_fixed_tool_count,
    "m7_fasta_layers": check_fasta_rule_has_three_layers,
    "x11_fasta_offline": check_fasta_ask_covers_offline_and_unknown_species,
    "m8_retry_rule": check_retry_rule_stated_once,
    "m10_evidence_rule": check_one_evidence_rule,
    "m11_describe": check_describe_not_rationed,
    "m9_autosearch_confirmation": check_autosearch_confirmation_left_to_the_gate,
    "p1_p3_reports": check_default_html_report_delivery,
    "emphasis_words": check_no_emphasis_words,
    "r13_failed_run_numbers": check_failed_run_numbers_rule,
    "r14_x12_non_default_parameters": check_non_default_parameters_reported,
}

# The sentences each check replaced, as the prompt had them before this change.
REPLACED_WORDING: dict[str, str] = {
    "m1_parameter_names": (
        '   NEVER expose UI/internal jargon — no "DAG"/"canvas"/"画布"/"流程图节点", no function/parameter names.\n'
        "  - **参数名/取值是有用信息，可以说。** 用户问\"参数怎么设 / 有什么建议\"时，"
        "**点名相关参数并给数值是正确回答**——这**不算泄露**。\n"
    ),
    "m4_run_json_owner": (
        "  correct input for `topfd` or `toppic`. Downstream tools consume the outputs of upstream steps, which\n"
        "  live inside the run's job workspace; step directory names are shortened, so read each step's "
        "`output_dir` from `.run/run.json` rather than guessing it.\n"
    ),
    "m5_tool_count": "编排只有三个工具加 bash：`find_tools` 找工具、`edit_workflow` 搭和改、`run_workflow` 跑和停；\n",
    "m7_fasta_layers": (
        "## 蛋白数据库（FASTA Database Policy）\n"
        "When about to run a TopPIC search (a toppic step, or a full pipeline that includes toppic) and no FASTA\n"
        "database path is available, DO NOT run yet. Ask the user:\n"
        '  "I need a protein database (.fasta / .fa). Please provide the server-side path to your FASTA file."\n'
    ),
    "x11_fasta_offline": (
        "## 蛋白数据库（FASTA Database Policy）\n"
        "When about to run a TopPIC search and no FASTA database path is available, DO NOT run yet. Ask the user.\n"
    ),
    "m8_retry_rule": (
        "- 遇可在当前步骤内自行修正的本地错误，先修正并重试，勿中途汇报；若同一错误在修正后再次出现、"
        "或属外部条件造成的确定性失败，则停止重试并如实说明。\n"
        "- A `RUNTIME_ERROR` / `input validation failed` response from a run is almost always a bad path.\n"
        "- 本地错误先修重试；同错再现、属外部条件确定性失败时，停止重试并如实说明。\n"
    ),
    "m10_evidence_rule": (
        "- **最高铁律 — 声称完成前必须已调用工具。** "
        "对任何「搭建 / 运行」类请求，你**必须**在本条响应里实际发出工具调用。\n"
        "- **最高铁律 — 没拿到成功句柄,禁止声称已提交/运行中。** "
        "只有当 `run_workflow` 本轮真的返回了成功句柄时才可以说已提交。\n"
    ),
    "m11_describe": (
        "- `op='describe'`（+`tool`）：该工具完整参数 schema。**设置任何参数前先查它**。\n"
        "- **同一工具每会话只查一次**，结果已在上文勿重查。\n"
    ),
    "m9_autosearch_confirmation": (
        "AutoSearch 是一个后台 job。你是它的全自主操作员：启动、监控、纠偏、读结局、沉淀发现都由你驱动。\n"
        "两条不可等到读卡的铁律：**绝不轮询空转**；**破坏性操作（中止 / 删除 run）执行前先向用户确认**。\n"
    ),
    "p1_p3_reports": (
        "## 场景入口\n"
        '- 仅当用户要求报告、图表或文件（或成果本身须交付）时先 `load_skill("deliverables")` 再登记，'
        "其余结论直接在对话中给；不注册草稿、日志或凭据。\n"
    ),
    "emphasis_words": "## Action Discipline (CRITICAL)\n## Multi-Job Disambiguation (MANDATORY)\n",
    "r13_failed_run_numbers": (
        "## 回复规范\n"
        "- **回复里的每个数字都要有出处。** 事实里没有你要报的数，就用 bash 从结果表里数出来再答。\n"
    ),
    "r14_x12_non_default_parameters": (
        "## 回复规范\n"
        "- Before you change a key parameter the user did not ask you to change, ask them.\n"
    ),
}

# What each check can report, apart from a missing section.
SUB_CRITERIA: dict[str, set[str]] = {
    "m1_parameter_names": {"ban_en", "ban_zh", "no_allowance"},
    "m4_run_json_owner": {"unowned"},
    "m5_tool_count": {"count"},
    "m7_fasta_layers": {"order", "reviewed", "isoform", "source", "entries"},
    "x11_fasta_offline": {"ask_layer", "download", "offline", "ask"},
    "m8_retry_rule": {"cause_guess", "stated_once"},
    "m10_evidence_rule": {"rank", "stated_once", "coverage", "too_narrow"},
    "m11_describe": {"once_per_session", "before_any_parameter"},
    "m9_autosearch_confirmation": {"self_confirm", "abort_approval", "delete_approval"},
    "p1_p3_reports": {"only_on_request", "default_html", "no_markdown_final", "register_artifact", "chat_exceptions"},
    "emphasis_words": {"emphasis"},
    "r13_failed_run_numbers": {"rule", "refused", "verified", "keeps_counts"},
    "r14_x12_non_default_parameters": {"ask_before_change", "rule", "source_user", "source_task", "source_judgment"},
}

_FASTA_OK = (
    "## 蛋白数据库（FASTA Database Policy）\n"
    "1. 工作区里已有匹配的 FASTA，就用它。\n"
    "2. 没有时，若题面明确了物种，用 `uniprot_search` 生成：只取 reviewed 条目、不含异构体。\n"
    "3. 物种不明、下载失败或无法联网时，向用户要蛋白库。\n"
    "三种情况都在回复中说明库的来源和条目数。\n"
)
_RPT_OK = (
    "## 场景入口\n"
    "- 完整分析与结案默认交付一份自包含 HTML 报告（`analysis_report.html`），"
    '先 `load_skill("deliverables")` 生成并登记，不以 Markdown 作最终报告；\n'
    "  状态查询、单个指标、失败解释与简短确认仍在对话里回答，不出报告。\n"
)
_R13_OK = (
    "## 回复规范\n- 失败、被拒的运行不给任何数字。运行已完成且有经核验的产出时，不丢弃它的计数。\n"
)
_R14_OK = "## 回复规范\n- 凡与默认值不同的参数，列出参数、取值和来源（用户指定、题面、你的判断）。\n"
_PARAM_ALLOWED = "- 参数名和取值有信息量时可以说，不算泄露。\n"

# Each sub-criterion against the old rule said in other words (or with that one piece missing).
COUNTEREXAMPLES: list[tuple[str, str, str]] = [
    ("m1_parameter_names", "ban_en", "Do not mention parameter keys to the user.\n" + _PARAM_ALLOWED),
    ("m1_parameter_names", "ban_zh", "- 回复里别说参数名。\n" + _PARAM_ALLOWED),
    ("m1_parameter_names", "no_allowance", "- 回复里不吐内部 id。\n"),
    ("m4_run_json_owner", "unowned", "- Read each step's `output_dir` from that step's own `.run/run.json`.\n"),
    ("m5_tool_count", "count", "编排共三种工具：找工具、搭流程、跑流程。\n"),
    ("m5_tool_count", "count", "Orchestration uses exactly 3 tools plus bash.\n"),
    ("m7_fasta_layers", "order", _FASTA_OK.replace("1. 工作区", "0. 先向用户要库。\n1. 工作区")),
    ("m7_fasta_layers", "reviewed", _FASTA_OK.replace("reviewed ", "")),
    ("m7_fasta_layers", "isoform", _FASTA_OK.replace("、不含异构体", "")),
    ("m7_fasta_layers", "source", _FASTA_OK.replace("库的来源和", "")),
    ("m7_fasta_layers", "entries", _FASTA_OK.replace("和条目数", "")),
    ("x11_fasta_offline", "download", _FASTA_OK.replace("、下载失败", "")),
    ("x11_fasta_offline", "offline", _FASTA_OK.replace("或无法联网", "")),
    ("x11_fasta_offline", "ask", _FASTA_OK.replace("向用户要蛋白库", "换一个近缘物种的库")),
    ("x11_fasta_offline", "ask_layer", _FASTA_OK.replace("物种不明、", "")),
    ("m8_retry_rule", "cause_guess",
     "- 可修正的错误修正后重试；同一错误再次出现即停下。\n- A rejected run usually means the path is wrong.\n"),
    ("m8_retry_rule", "stated_once", "- 同一错误在修正后再次出现即停下。\n- 相同的报错改过之后又出现，就停止重试。\n"),
    ("m10_evidence_rule", "rank", "- 头号规则：说已提交或运行中，要有本轮的回执。\n"),
    ("m10_evidence_rule", "stated_once", "- 说已提交或运行中，要有本轮的回执。\n- 没拿到句柄，就不要说作业在运行。\n"),
    ("m10_evidence_rule", "stated_once",
     "- 说已提交或运行中，要有本轮的回执。\n- Do not claim a step is done without a tool call this turn.\n"),
    ("m10_evidence_rule", "coverage", "- 说已搭好，要有本轮成功的回执。\n"),
    ("m10_evidence_rule", "coverage",
     "- **动作证据**：声称已搭好、已提交或运行中前，须有本轮对应 `edit_workflow` / `run_workflow` 成功回执；\n"),
    ("m10_evidence_rule", "too_narrow",
     "- 声称完成、已提交、运行中或产出文件前，须有本轮 `edit_workflow` / `run_workflow` 成功回执。\n"),
    ("m11_describe", "once_per_session", "- 同一个工具，一个会话里最多查一遍 schema。\n"),
    ("m11_describe", "once_per_session", "- Describe each tool once per session.\n"),
    ("m11_describe", "before_any_parameter", "- 每个参数设置之前都要先 describe。\n"),
    ("m11_describe", "before_any_parameter", "- Before setting any parameter, call describe again.\n"),
    ("m9_autosearch_confirmation", "self_confirm", "删除会经审批确认。删 run 之前要征得用户同意。\n"),
    ("m9_autosearch_confirmation", "self_confirm", "删除会经审批确认。Before an abort, confirm with the user.\n"),
    ("m9_autosearch_confirmation", "abort_approval",
     "你驱动 AutoSearch 的启动、监控、读结局；中止和删除会经审批确认。\n"),
    ("m9_autosearch_confirmation", "abort_approval", "删除会经审批确认。Stopping a search also needs approval.\n"),
    ("m9_autosearch_confirmation", "delete_approval", "你驱动 AutoSearch 的启动、监控、读结局。\n"),
    ("p1_p3_reports", "only_on_request", _RPT_OK + "- 仅当用户要求报告时才生成文件。\n"),
    ("p1_p3_reports", "only_on_request", _RPT_OK + "Report only when requested.\n"),
    ("p1_p3_reports", "default_html", _RPT_OK.replace("自包含 HTML 报告（`analysis_report.html`）", "分析说明文件")),
    ("p1_p3_reports", "no_markdown_final", _RPT_OK.replace("，不以 Markdown 作最终报告", "")),
    ("p1_p3_reports", "register_artifact", _RPT_OK.replace("并登记", "")),
    ("p1_p3_reports", "chat_exceptions",
     _RPT_OK.replace("状态查询、单个指标、失败解释与简短确认仍在对话里回答", "所有结论都直接写入文件")),
    ("emphasis_words", "emphasis", "## Path Discipline (IMPORTANT)\n- 务必先查树。\n"),
    ("r13_failed_run_numbers", "rule", "## 回复规范\n- 失败的运行要说明原因。\n"),
    ("r13_failed_run_numbers", "refused", _R13_OK.replace("、被拒", "")),
    ("r13_failed_run_numbers", "verified", _R13_OK.replace("有经核验的产出", "有产出")),
    ("r13_failed_run_numbers", "keeps_counts", _R13_OK.replace("不丢弃它的计数", "照常汇报")),
    ("r14_x12_non_default_parameters", "ask_before_change", _R14_OK + "- 改动关键参数之前先问用户。\n"),
    ("r14_x12_non_default_parameters", "rule", "## 回复规范\n- 参数用默认值。\n"),
    ("r14_x12_non_default_parameters", "source_user", _R14_OK.replace("用户指定、", "")),
    ("r14_x12_non_default_parameters", "source_task", _R14_OK.replace("题面、", "")),
    ("r14_x12_non_default_parameters", "source_judgment", _R14_OK.replace("、你的判断", "")),
]


@pytest.mark.parametrize("name", sorted(CHECKS))
def test_system_prompt_has_no_resolved_contradiction(name: str) -> None:
    assert CHECKS[name](SYSTEM_PROMPT) == []


@pytest.mark.parametrize("name", sorted(CHECKS))
def test_each_check_flags_the_wording_it_replaced(name: str) -> None:
    assert CHECKS[name](REPLACED_WORDING[name]), f"{name} passes on the wording it replaced"


def test_every_check_has_the_wording_it_replaced() -> None:
    assert set(REPLACED_WORDING) == set(CHECKS)


@pytest.mark.parametrize(
    ("name", "label", "text"),
    COUNTEREXAMPLES,
    ids=[f"{n}-{label}-{i}" for i, (n, label, _) in enumerate(COUNTEREXAMPLES)],
)
def test_each_sub_criterion_flags_a_rephrased_counterexample(name: str, label: str, text: str) -> None:
    assert label in CHECKS[name](text)


def test_every_sub_criterion_has_a_counterexample() -> None:
    assert set(SUB_CRITERIA) == set(CHECKS)
    expected = {(name, label) for name, labels in SUB_CRITERIA.items() for label in labels}
    assert {(name, label) for name, label, _ in COUNTEREXAMPLES} == expected


def test_autosearch_card_says_what_the_prefix_says_about_confirmation() -> None:
    """M9: the card and the prefix state the same thing, so neither contradicts the other."""
    assert check_autosearch_confirmation_left_to_the_gate(_AUTOSEARCH_CARD.read_text(encoding="utf-8")) == []


def test_four_report_surfaces_agree_on_default_html_delivery() -> None:
    """System prompt, deliverables, result-analysis, and goal prompt agree on default HTML reports."""
    from topdown_agent.agent import goal

    skills_dir = Path(__file__).resolve().parents[2] / "topdown_agent" / "skills"
    surfaces = {
        "system_prompt": SYSTEM_PROMPT,
        "deliverables": (skills_dir / "deliverables" / "SKILL.md").read_text(encoding="utf-8"),
        "result-analysis": (skills_dir / "result-analysis" / "SKILL.md").read_text(encoding="utf-8"),
        "goal_prompt": goal.prompt_block({"objective": "Analyze dataset", "budget": {}}),
    }
    problems = {name: check_default_html_report_delivery(text) for name, text in surfaces.items()}
    assert {name: p for name, p in problems.items() if p} == {}
