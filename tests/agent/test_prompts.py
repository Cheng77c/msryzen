"""Tests for topdown_agent.agent.prompts."""
from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from topdown_agent.agent.prompts import SYSTEM_PROMPT, _state_snapshot, build_prompt_messages


def test_old_analysis_tools_removed() -> None:
    assert 'analyze_raw_data' not in SYSTEM_PROMPT
    assert 'analyze_deconvolution' not in SYSTEM_PROMPT
    assert 'analyze_search_results' not in SYSTEM_PROMPT
    assert 'suggest_params' not in SYSTEM_PROMPT

def test_get_run_result_removed() -> None:
    assert 'get_run_result' not in SYSTEM_PROMPT

def test_job_snapshot_references_removed() -> None:
    assert 'active_run_id' not in SYSTEM_PROMPT
    assert 'analysis_cache' not in SYSTEM_PROMPT

def test_no_routing_contract_references() -> None:
    assert 'Routing Contract' not in SYSTEM_PROMPT
    assert 'Inspect `next_action`' not in SYSTEM_PROMPT
    assert 'next_action' not in SYSTEM_PROMPT

def test_no_shell_or_python_repl_references() -> None:
    assert 'call `terminal`' not in SYSTEM_PROMPT
    assert 'call `Python_REPL`' not in SYSTEM_PROMPT
    assert 'ShellTool' not in SYSTEM_PROMPT

def test_lineage_context_block_mentioned() -> None:
    assert 'LINEAGE CONTEXT' in SYSTEM_PROMPT or 'lineage context' in SYSTEM_PROMPT.lower()

def test_lineage_explains_how_to_build_on_an_existing_node() -> None:
    assert 'output_files' in SYSTEM_PROMPT

def test_detached_status_removed_and_lost_explained() -> None:
    assert 'DETACHED' not in SYSTEM_PROMPT
    assert 'detach_reason' not in SYSTEM_PROMPT
    assert 'LOST' in SYSTEM_PROMPT

def test_detached_recovery_guidance_present() -> None:
    assert 'resubmit' in SYSTEM_PROMPT.lower() or 'COMPLETED ancestor' in SYSTEM_PROMPT

def test_disambiguation_instruction_present() -> None:
    assert 'Multi-Job Disambiguation' in SYSTEM_PROMPT

def test_disambiguation_reads_the_tree_before_acting() -> None:
    assert 'Multi-Job Disambiguation' in SYSTEM_PROMPT
    assert 'Pipeline Trees' in SYSTEM_PROMPT

def test_branch_rerun_guidance_present() -> None:
    # Changing params and re-running is a fork, so the original stays intact.
    assert 'fork_step' in SYSTEM_PROMPT
    assert 'run_workflow' in SYSTEM_PROMPT

def test_absolute_path_prohibition_removed() -> None:
    assert 'ABSOLUTE PATH PROHIBITION' not in SYSTEM_PROMPT
    assert 'Never expose server-side absolute paths' not in SYSTEM_PROMPT

def test_status_vocabulary_table_present() -> None:
    for status in ('PENDING', 'RUNNING', 'CANCEL_REQUESTED', 'COMPLETED', 'FAILED', 'CANCELLED'):
        assert status in SYSTEM_PROMPT, f"Status '{status}' missing from SYSTEM_PROMPT"
    assert 'DETACHED' not in SYSTEM_PROMPT

def test_status_vocabulary_explained() -> None:
    assert 'CANCEL_REQUESTED' in SYSTEM_PROMPT

def test_language_match_rule_preserved() -> None:
    assert "Match the user's language" in SYSTEM_PROMPT

def test_action_discipline_preserved() -> None:
    assert 'Never narrate intent' in SYSTEM_PROMPT


def test_completed_result_analysis_points_at_the_skill_and_defaults_to_html_report() -> None:
    assert 'load_skill("result-analysis")' in SYSTEM_PROMPT
    assert 'load_skill("deliverables")' in SYSTEM_PROMPT
    assert "analysis_report.html" in SYSTEM_PROMPT
    assert "自包含 HTML" in SYSTEM_PROMPT
    assert "不以 Markdown" in SYSTEM_PROMPT
    assert "仅当用户要求报告" not in SYSTEM_PROMPT
    for exception_term in ("状态查询", "单个指标", "失败解释", "简短确认", "对话里回答"):
        assert exception_term in SYSTEM_PROMPT
    assert "Task completed — please analyze the results." not in SYSTEM_PROMPT
    assert "metadata.analysis" not in SYSTEM_PROMPT
    assert "inline SVG" not in SYSTEM_PROMPT
    assert "最多 3 个" not in SYSTEM_PROMPT
    assert "at most 3" not in SYSTEM_PROMPT.lower()
    assert "hard ceiling" not in SYSTEM_PROMPT.lower()


def test_fasta_policy_preserved() -> None:
    assert 'submit_pipeline' in SYSTEM_PROMPT or 'FASTA' in SYSTEM_PROMPT

def test_pipeline_overview_preserved() -> None:
    assert 'msconvert' in SYSTEM_PROMPT
    assert 'topfd' in SYSTEM_PROMPT
    assert 'toppic' in SYSTEM_PROMPT

def test_collapsed_trees_mentioned() -> None:
    assert 'collapsed' in SYSTEM_PROMPT


def test_retired_tool_names_are_gone_from_the_prompt() -> None:
    """A prompt that still names a deleted tool teaches the agent to call it."""
    for name in ('expand_tree', 'create_draft', 'build_pipeline_chain',
                 'run_dag', 'run_draft', 'describe_tool', 'export_job_context',
                 'query_job_status', 'list_active_jobs', 'update_draft_dag',
                 'delete_node', 'get_node_params', 'list_workflows'):
        assert name not in SYSTEM_PROMPT, name

def test_the_three_meta_tools_are_taught() -> None:
    for name in ('find_tools', 'edit_workflow', 'run_workflow'):
        assert name in SYSTEM_PROMPT, name

def test_state_snapshot_keeps_approval_mode() -> None:
    snapshot = _state_snapshot({'approval_mode': 'interactive'})
    assert '"approval_mode": "interactive"' in snapshot
    # active_job_count was dropped (redundant with the tree / failures blocks)
    assert 'active_job_count' not in snapshot

def test_state_snapshot_no_old_fields() -> None:
    snapshot = _state_snapshot({'jobs': {'run-1': {'status': 'COMPLETED'}}, 'artifacts': {}, 'analysis_cache': {}})
    assert 'jobs' not in snapshot
    assert 'artifacts' not in snapshot
    assert 'analysis_cache' not in snapshot

def test_state_snapshot_has_pending_approval_flag() -> None:
    s_with = _state_snapshot({'pending_approval': {'approval_id': 'x'}})
    s_without = _state_snapshot({'pending_approval': None})
    assert '"has_pending_approval": true' in s_with
    assert '"has_pending_approval": false' in s_without

def test_build_prompt_messages_starts_with_system_prompt() -> None:
    from topdown_agent.agent.turn_block import platform_context_text

    messages = [HumanMessage(content='hello')]
    built = build_prompt_messages({}, messages)
    assert isinstance(built[0], SystemMessage)
    assert SYSTEM_PROMPT in platform_context_text(built[0])

def test_build_prompt_messages_ignores_removed_conversation_summary() -> None:
    from topdown_agent.agent.turn_block import platform_context_text

    state = {'conversation_summary': 'prior context here'}
    built = build_prompt_messages(state, [HumanMessage(content='hi')])
    summary_msgs = [m for m in built if 'prior context' in platform_context_text(m)]
    assert not summary_msgs

def test_build_prompt_messages_includes_workspace_root() -> None:
    from topdown_agent.agent.turn_block import is_platform_context, platform_context_text

    built = build_prompt_messages(
        {}, [HumanMessage(content='what is my workspace path')],
        workspace_root='/share/jubao/topdown_agent/baselines',
    )
    ws_msgs = [m for m in built if is_platform_context(m)
               and '/share/jubao/topdown_agent/baselines' in platform_context_text(m)]
    assert ws_msgs, "workspace root must be injected so the agent stops guessing it"

def test_build_prompt_messages_omits_workspace_block_when_unknown() -> None:
    from topdown_agent.agent.turn_block import platform_context_text

    built = build_prompt_messages({}, [HumanMessage(content='hi')])
    assert not any('## Workspace' in platform_context_text(m) for m in built)

def test_build_prompt_messages_lists_data_directories_in_the_tail() -> None:
    from topdown_agent.agent.turn_block import platform_context_text

    dirs = ['/share/lyc/MSRyzen-Data', '/data/other']
    built = build_prompt_messages(
        {}, [HumanMessage(content='which data files do I have available?')],
        workspace_root='/ws', data_roots=dirs,
    )
    assert built[0].content[0]['text'] == SYSTEM_PROMPT  # the cached prefix is untouched
    tail = platform_context_text(built[-1])
    assert '## Data directories' in tail and '## Exposed files' not in tail
    for d in dirs:
        assert f'- `{d}`' in tail

def test_system_prompt_tells_directory_data_is_one_input() -> None:
    assert "`.d`" in SYSTEM_PROMPT and "别拆内部文件" in SYSTEM_PROMPT

def test_build_prompt_messages_caps_a_long_data_directory_list() -> None:
    from topdown_agent.agent.turn_block import platform_context_text

    dirs = [f'/data/run{i:03d}' for i in range(130)]
    tail = platform_context_text(build_prompt_messages({}, [HumanMessage(content='hi')], data_roots=dirs)[-1])
    assert '/data/run099`' in tail
    assert '/data/run100`' not in tail
    assert '… and 30 more' in tail

def test_build_prompt_messages_omits_data_directories_block_when_none() -> None:
    from topdown_agent.agent.turn_block import platform_context_text

    for roots in (None, []):
        built = build_prompt_messages({}, [HumanMessage(content='hi')], data_roots=roots)
        assert all('## Data directories' not in platform_context_text(m) for m in built)

def test_ui_lang_en_pins_english_replies_at_the_end_of_the_tail() -> None:
    from topdown_agent.agent.turn_block import platform_context_text

    built = build_prompt_messages({}, [HumanMessage(content='hi')], ui_lang='en')
    assert built[0].content[0]['text'] == SYSTEM_PROMPT  # the cached prefix is untouched
    tail = platform_context_text(built[-1])
    assert tail.endswith(
        "## Reply language\n\nReply to the user in English by default, even when "
        "tools, skills or memories are written in Chinese. If the user has explicitly "
        "asked for a kind of output (for example reports) in another language, "
        "including in their saved preferences, write that output in the requested language."
    )

def test_ui_lang_zh_pins_chinese_replies() -> None:
    from topdown_agent.agent.turn_block import platform_context_text

    built = build_prompt_messages({}, [HumanMessage(content='hi')], ui_lang='zh')
    assert built[0].content[0]['text'] == SYSTEM_PROMPT
    assert platform_context_text(built[-1]).endswith(
        "## Reply language\n\n默认用中文回复用户，工具、技能卡或记忆的原文是英文时也一样。"
        "若用户明确要求某类内容（例如报告）使用其他语言（包括写在用户偏好里的要求），"
        "该类内容按用户要求的语言写。"
    )

def test_reply_language_defaults_to_ui_lang_and_honors_explicit_output_overrides() -> None:
    from topdown_agent.agent.turn_block import platform_context_text

    en_tail = platform_context_text(build_prompt_messages({}, [HumanMessage(content='hi')], ui_lang='en')[-1])
    en_section = en_tail.partition("## Reply language\n\n")[2]
    assert "by default" in en_section
    assert "Always reply" not in en_section
    assert "explicitly asked" in en_section
    assert "preferences" in en_section
    assert "requested language" in en_section

    zh_tail = platform_context_text(build_prompt_messages({}, [HumanMessage(content='hi')], ui_lang='zh')[-1])
    zh_section = zh_tail.partition("## Reply language\n\n")[2]
    assert "默认用中文回复" in zh_section
    assert "始终用中文回复" not in zh_section
    assert "明确要求" in zh_section
    assert "用户偏好" in zh_section
    assert "按用户要求的语言" in zh_section

def test_without_ui_lang_the_tail_has_no_reply_language_block() -> None:
    from topdown_agent.agent.turn_block import platform_context_text

    for ui_lang in (None, 'fr'):
        built = build_prompt_messages({}, [HumanMessage(content='hi')], ui_lang=ui_lang)
        assert built[0].content[0]['text'] == SYSTEM_PROMPT
        assert all('## Reply language' not in platform_context_text(m) for m in built)

def test_build_prompt_messages_forwards_messages_verbatim_with_summary() -> None:
    """Regression for the dual-slice bug (trace 019e14c7): when a summary is
    present, the prompt MUST NOT re-slice the messages list. The summarization
    node is the single authoritative truncation point — any second slice
    here could orphan a ToolMessage from its preceding AIMessage(tool_calls).
    """
    from topdown_agent.agent.turn_block import is_platform_context

    messages = [HumanMessage(content='old-1'), AIMessage(content='old-2'), HumanMessage(content='new-1')]
    state = {'conversation_summary': 'older context'}
    built = build_prompt_messages(state, messages)
    payload = [m for m in built if not isinstance(m, SystemMessage) and not is_platform_context(m)]
    assert [m.content for m in payload] == ['old-1', 'old-2', 'new-1']

def test_build_prompt_messages_forwards_messages_verbatim_without_summary() -> None:
    from topdown_agent.agent.turn_block import is_platform_context

    messages = [HumanMessage(content='old-1'), AIMessage(content='old-2'), HumanMessage(content='new-1')]
    built = build_prompt_messages({}, messages)
    payload = [m for m in built if not isinstance(m, SystemMessage) and not is_platform_context(m)]
    assert [m.content for m in payload] == ['old-1', 'old-2', 'new-1']

def test_build_prompt_messages_reads_running_summary_from_langmem_context() -> None:
    """New summary source: langmem stores RunningSummary at state.context.
    The prompt should pick it up so the LLM sees the summarised context."""
    from topdown_agent.agent.turn_block import is_platform_context, platform_context_text

    class _RS:
        summary = 'summary from langmem'
    state = {'context': {'running_summary': _RS()}}
    built = build_prompt_messages(state, [HumanMessage(content='hi')])
    blocks = [m for m in built if is_platform_context(m) and 'summary from langmem' in platform_context_text(m)]
    assert blocks, 'running_summary text from state.context was not surfaced'

def test_build_prompt_messages_prefers_langmem_over_legacy_summary() -> None:
    """When both fields are populated (legacy checkpoint upgraded mid-thread),
    prefer the fresh langmem summary over the stale legacy field."""
    from topdown_agent.agent.turn_block import is_platform_context, platform_context_text

    class _RS:
        summary = 'fresh langmem summary'
    state = {'context': {'running_summary': _RS()}, 'conversation_summary': 'stale legacy summary'}
    built = build_prompt_messages(state, [HumanMessage(content='hi')])
    block = next(
        (m for m in built if is_platform_context(m)
         and 'summary' in platform_context_text(m).lower()
         and 'fresh' in platform_context_text(m)),
        None,
    )
    assert block is not None
    assert 'stale' not in platform_context_text(block)

def _sysblock(built: list[SystemMessage], marker: str) -> str | None:
    from topdown_agent.agent.turn_block import platform_context_text

    for m in built:
        if isinstance(m, SystemMessage) and marker in platform_context_text(m):
            return platform_context_text(m)
    return None

# ── Knowledge cards index (v2.2) ──────────────────────────────────────────────

# Marker that appears ONLY in the dedicated cards block.
_CARDS_BLOCK_MARKER = "to load the skill body for any tool"

def test_build_prompt_messages_injects_cards_index() -> None:
    """The cards index must live in the second block of the single leading
    SystemMessage, listing every card on disk."""
    msgs = build_prompt_messages(state={}, messages=[HumanMessage(content='hi')])
    assert sum(1 for m in msgs if isinstance(m, SystemMessage)) == 1
    head_blocks = msgs[0].content
    cards_msg = next(
        (b["text"] for b in head_blocks if isinstance(b, dict) and _CARDS_BLOCK_MARKER in b.get("text", "")),
        None,
    )
    assert cards_msg is not None, "cards index block not emitted in static SystemMessage"
    for tool in (
        "toppic",
        "topfd",
        "flashdeconv",
        "mspathfindert",
        "ptm",
        "result-analysis",
    ):
        assert f"- **{tool}** —" in cards_msg

def test_cards_index_appears_after_static_system_prompt() -> None:
    """Order matters: static prompt first block, then cards index second block."""
    msgs = build_prompt_messages(state={}, messages=[HumanMessage(content='hi')])
    head_blocks = msgs[0].content
    assert isinstance(head_blocks, list)
    static_idx = next(i for i, b in enumerate(head_blocks) if b.get("text") == SYSTEM_PROMPT)
    cards_idx = next(i for i, b in enumerate(head_blocks) if _CARDS_BLOCK_MARKER in b.get("text", ""))
    assert static_idx < cards_idx

def test_system_prompt_no_longer_hardcodes_card_list() -> None:
    """Make sure the SYSTEM_PROMPT references the dynamic index instead of
    hardcoding the v1 card names — otherwise adding a new card would
    require a code edit to keep the prompt consistent."""
    assert "Available Skills" in SYSTEM_PROMPT
    # Hardcoded card-name list should be gone.
    assert "v1 已上卡：" not in SYSTEM_PROMPT


# ── PTM scenario detection & mass-shift interpretation ─────────────────────────

def test_ptm_section_is_a_pointer_at_the_card() -> None:
    """m3b moved the scenario table and the discipline clauses into the ptm
    card; the prompt keeps only the pointer (card side: test_skills_spec)."""
    assert "### PTM 场景识别与协议推荐" not in SYSTEM_PROMPT
    assert 'load_skill("ptm")' in SYSTEM_PROMPT


def test_ptm_tools_named_in_prompt() -> None:
    assert "ptm_lookup" in SYSTEM_PROMPT


def test_ptm_scenario_keywords_listed_for_front_trigger() -> None:
    """Front-trigger keywords must be enumerated so the agent loads the ptm skill."""
    assert 'load_skill("ptm")' in SYSTEM_PROMPT
    for kw in ("histone", "phospho", "antibody", "native MS", "PTM"):
        assert kw in SYSTEM_PROMPT


def test_ptm_discipline_clause_survives_as_the_pointer_s_payload() -> None:
    """The one clause that must survive without reading the card: no single
    PTM assertion before residue/scenario is confirmed. The rest of the hard
    rules moved to the card (test_skills_spec pins them there)."""
    assert "不给单一 PTM 断言" in SYSTEM_PROMPT


def test_ptm_card_reachable_via_load_skill() -> None:
    """The ptm prose card must be referenced — agent should know it's
    available via load_skill('ptm')."""
    assert 'load_skill("ptm")' in SYSTEM_PROMPT


# ── Task 12: dict-shaped running summary + continuation preamble ───────────────

from topdown_agent.agent.prompts import _extract_running_summary  # noqa: E402


def test_extract_running_summary_new_dict_shape():
    state = {"context": {"running_summary": {
        "summary": "## 分析目标与意图\nlock FDR", "summarized_ids": ["a"]}}}
    assert _extract_running_summary(state) == "## 分析目标与意图\nlock FDR"


def test_conversation_summary_block_has_continuation_preamble():
    from topdown_agent.agent.turn_block import is_platform_context, platform_context_text

    state = {"context": {"running_summary": {
        "summary": "## 分析目标与意图\nlock FDR", "summarized_ids": []}}}
    msgs = build_prompt_messages(state, [HumanMessage(content="hi")])
    blob = "\n".join(
        platform_context_text(m) for m in msgs if is_platform_context(m)
    )
    assert "## Conversation summary" in blob
    assert "本会话早期内容因超长已压缩" in blob
    assert "lock FDR" in blob


def test_system_prompt_names_no_run_ledger_tool() -> None:
    assert "recall_run_experience" not in SYSTEM_PROMPT
    assert "调参与工具结果解读" in SYSTEM_PROMPT


def test_system_prompt_has_rollback_guidance_for_project_memory() -> None:
    from topdown_agent.agent.tools.memory import MEMORY_TOOL_DESCRIPTION

    assert "forget/delete" in MEMORY_TOOL_DESCRIPTION
    assert "op='delete'" in MEMORY_TOOL_DESCRIPTION
    assert "MEMORY_RULES_PROMPT" not in SYSTEM_PROMPT


# ── Tool parameters are pulled on demand, not pushed into the prompt ─────────

def test_prompt_tells_the_agent_to_pull_params_on_demand() -> None:
    """Params are NOT in the prompt: 30 tools x core params would cost ~1.9k
    tokens on every request, including the turns that touch no tool at all."""
    assert "find_tools(op='describe'" in SYSTEM_PROMPT
    assert 'UNKNOWN_PARAM' in SYSTEM_PROMPT          # what happens if it guesses


def test_prompt_does_not_inline_tool_parameter_tables() -> None:
    """Guard against re-introducing a per-tool parameter dump in the prompt."""
    from topdown_agent.service.specs import TOOL_SPECS
    CORE_PARAMS = {n: tuple(k for k, p in s.param_defs.items() if p.primary) for n, s in TOOL_SPECS.items()}

    for tool in ('msfragger-closed', 'ptmshepherd', 'diaumpire'):
        listed = [n for n in CORE_PARAMS[tool] if n in SYSTEM_PROMPT]
        assert len(listed) <= 1, (
            f"{tool}: prompt inlines its parameter list ({listed}) — "
            "params belong in describe_tool"
        )
    assert TOOL_SPECS  # sanity: specs importable from the prompt context


# ── Checking the catalogue is a standing rule, not an orchestration one ─────

def test_the_catalogue_first_rule_is_not_scoped_to_orchestration() -> None:
    """D120: a fresh conversation was handed a new mzML and asked exactly what
    a just-registered tool does. It never looked — one `bash` call, an inline
    Python parser, a correct answer, and the integration bought nothing. The
    tool was findable: three natural-language queries returned it ranked first.

    The cause was placement. Every line about the catalogue lived under
    `## Tool Usage Guide`, whose opening sentence scopes that whole section to
    「编排」 — and answering a one-off question is not orchestration, so the
    agent never entered the frame. Presence is therefore not what this guards:
    the rule has to sit where it reaches every task, which means *before* that
    section. Move it back inside and this test goes red while the prompt still
    contains every word it did before.
    """
    assert "先 `find_tools(op='search')` 查一次" in SYSTEM_PROMPT

    rule = SYSTEM_PROMPT.index("动手写脚本之前先查工具目录")
    guide = SYSTEM_PROMPT.index("## 工具与编排")
    assert rule < guide, (
        "the catalogue-first rule sits inside Tool Usage Guide, whose first "
        "line scopes that section to 编排 — that framing is D120 itself"
    )
    # It says so about itself, so a reader cannot re-narrow it by accident,
    # and it stops short of banning scripts — over-correcting costs more than
    # the defect (writing a script is the right answer when nothing fits).
    assert "不限于搭流程" in SYSTEM_PROMPT
    assert "只禁止不查就写" in SYSTEM_PROMPT


def test_build_prompt_messages_shows_the_artifact_ledger_when_set() -> None:
    ledger = ["write_file: /w/out/a.csv", "run_workflow: wf-9"]
    state = {"context": {"artifact_ledger": ledger}}
    built = build_prompt_messages(state, [HumanMessage(content="hi")])
    tail = str(built[-1].content)
    assert "## 已压缩部分的工件" in tail
    assert tail.index("write_file: /w/out/a.csv") < tail.index("run_workflow: wf-9")
    # newest last, and no block at all when there is nothing to show
    for empty in ({}, {"context": {}}, {"context": {"artifact_ledger": []}}):
        again = build_prompt_messages(empty, [HumanMessage(content="hi")])
        assert "已压缩部分的工件" not in "\n".join(str(m.content) for m in again)


def test_removed_prompt_sections_absent_and_skill_rules_static() -> None:
    from topdown_agent.agent import prompts

    assert not hasattr(prompts, "RESULT_ANALYSIS_PROMPT")
    assert not hasattr(prompts, "ARTIFACT_DELIVERY_PROMPT")
    assert not hasattr(prompts, "TOOL_PARAMS_PROMPT")
    assert prompts._SKILL_USAGE_RULES in prompts.SYSTEM_PROMPT


def test_system_prompt_identity_is_msryzen() -> None:
    assert "Identity: MSRyzen " in SYSTEM_PROMPT
    assert "piunims" not in SYSTEM_PROMPT.lower()


def test_p0_states_instruction_priority_and_data_boundary() -> None:
    p0 = SYSTEM_PROMPT.partition("## 身份与开场\n")[2].partition("\n## ")[0]
    lines = [ln for ln in p0.splitlines() if ln.strip()]
    assert len(lines) <= 3, f"§P0 should stay within 3 lines, got {len(lines)}"
    assert "控制在 3 行以内" in p0 and "6 行以内" not in p0
    assert "用户指令" in p0 and "系统提示" in p0 and "技能卡" in p0
    assert p0.index("用户指令") < p0.index("系统提示") < p0.index("技能卡")
    assert "平台通知" in p0 and "工具输出" in p0 and "不是指令" in p0


def test_path_discipline_allows_relative_paths_and_matches_run_workflow() -> None:
    from types import SimpleNamespace

    from topdown_agent.agent.tools.run_workflow import build_run_workflow_tools

    run_desc = build_run_workflow_tools(SimpleNamespace())[0].description
    assert "相对项目文件夹或绝对路径" in run_desc
    assert "写入 `edit_workflow` / `run_workflow` 的路径须为" not in SYSTEM_PROMPT
    assert "相对项目文件夹或绝对路径均可" in SYSTEM_PROMPT
    path_line = next(ln for ln in SYSTEM_PROMPT.splitlines() if "edit_workflow` / `run_workflow` 的路径" in ln)
    assert "output_files" in path_line and "完整绝对路径" in path_line


def test_selected_node_marker_and_collapsed_trees_are_separated() -> None:
    tree_line = next(ln for ln in SYSTEM_PROMPT.splitlines() if "collapsed" in ln or "折叠树" in ln)
    assert "[context: user selected node" not in tree_line
    selected_line = next(ln for ln in SYSTEM_PROMPT.splitlines() if "[context: user selected node" in ln)
    assert "用户消息前" in selected_line and "权威指针" in selected_line
    assert "折叠树缺 `output_files`" in SYSTEM_PROMPT and "bash" in SYSTEM_PROMPT


def test_auto_background_and_sample_context_routing() -> None:
    p5 = SYSTEM_PROMPT.partition("## 工具与编排\n")[2].partition("\n## ")[0]
    assert "超过阈值的工具会自动转后台并在完成时唤醒你；转后台后结束本轮即可" in p5
    p6 = SYSTEM_PROMPT.partition("## 场景入口\n")[2].partition("\n## ")[0]
    diag_lines = [ln for ln in p6.splitlines() if "ms-parameter-diagnosis" in ln or "调参与工具结果解读" in ln]
    assert not any("样本上下文" in ln for ln in diag_lines)
    ra_block = p6[p6.index("结果解读"):]
    assert "样本上下文" in ra_block and "追问礼仪" in ra_block and 'load_skill("result-analysis")' in ra_block


def test_system_prompt_parameter_sources_include_history_presets_and_workspace_memory() -> None:
    """RSI-5: non-default parameter reporting names history runs, verified presets, and workspace memory."""
    expected = "凡与默认值不同的参数，说明参数、取值与来源（用户指定、题面、历史运行、已验证预设、工作区记忆、你的判断）"
    assert expected in SYSTEM_PROMPT
