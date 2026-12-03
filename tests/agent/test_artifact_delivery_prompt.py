from topdown_agent.agent import prompts


def test_artifact_delivery_policy_is_general_and_user_transparent() -> None:
    assert not hasattr(prompts, "ARTIFACT_DELIVERY_PROMPT")
    prompt = prompts.SYSTEM_PROMPT
    assert 'load_skill("deliverables")' in prompt
    assert "create_artifact" not in prompt and "edit_artifact" not in prompt
    assert "完整分析" in prompt and "端到端" in prompt and "目标模式结案" in prompt
    assert "默认交付一份自包含 HTML 报告" in prompt and "analysis_report.html" in prompt
    assert "不以 Markdown 作最终报告" in prompt
    assert "状态查询" in prompt and "对话里回答" in prompt
    assert "不注册草稿" in prompt
