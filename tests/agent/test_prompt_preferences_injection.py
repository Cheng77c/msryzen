from langchain_core.messages import HumanMessage
from topdown_agent.agent import prompts as P
from topdown_agent.agent.turn_block import is_platform_context, platform_context_text


def test_preferences_injected_in_volatile_tail(monkeypatch) -> None:
    # Preferences live in the volatile tail (AFTER the chat history), not the
    # stable prefix: a user editing a preference mid-session must not bust the
    # history prefix cache. So the pref block must come *after* the first Human.
    monkeypatch.setattr(P, "render_preferences_block",
                        lambda: "## 用户偏好（长期记忆）\n\n## 分析偏好\n- 默认 1% FDR")
    msgs = P.build_prompt_messages({}, [HumanMessage(content="hi")])
    assert "默认 1% FDR" not in platform_context_text(msgs[0])
    # Volatile tail: must follow the first user HumanMessage (not prefix).
    first_human = next(i for i, m in enumerate(msgs) if isinstance(m, HumanMessage) and not is_platform_context(m))
    pref_idx = next(i for i, m in enumerate(msgs)
                    if is_platform_context(m) and "默认 1% FDR" in platform_context_text(m))
    assert pref_idx > first_human


def test_render_preferences_block_reads_from_store(tmp_path, monkeypatch) -> None:
    """prompts.render_preferences_block injects user-scope entries written via store.py."""
    from topdown_agent.runtime.memory import store

    monkeypatch.setenv("STUDIO_MEMORY_DIR", str(tmp_path / "user-mem"))
    store.create("user", "report-lang.md", "Report language", "Write reports in English.")
    msgs = P.build_prompt_messages({}, [HumanMessage(content="hi")])
    tail_texts = [platform_context_text(m) for m in msgs if is_platform_context(m)]
    assert any("Write reports in English." in t and store.STALE_NOTICE in t for t in tail_texts)
