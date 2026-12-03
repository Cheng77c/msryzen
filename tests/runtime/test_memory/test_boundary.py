from __future__ import annotations

from topdown_agent.runtime.memory import boundary


def test_prompt_fragment_is_nonempty_str() -> None:
    assert isinstance(boundary.DEV_INFRA_EXCLUSION_PROMPT, str)
    # Must actually name the excluded categories so an LLM can act on it.
    assert "运维" in boundary.DEV_INFRA_EXCLUSION_PROMPT
    assert len(boundary.DEV_INFRA_EXCLUSION_PROMPT) > 80


def test_is_dev_infra_flags_known_infra_terms() -> None:
    assert boundary.is_dev_infra_content("onnxruntime 缺 libonnxruntime，RUNPATH 被清") is True
    assert boundary.is_dev_infra_content("telemetry sinkhole 到 /etc/hosts") is True
    assert boundary.is_dev_infra_content("把 LD_LIBRARY_PATH 放进 tool_service.toml") is True
    assert boundary.is_dev_infra_content("pkill 按端口 inode 杀 langgraph dev server") is True


def test_is_dev_infra_passes_domain_content() -> None:
    # Real proteomics narrative / preference must NOT be flagged.
    assert boundary.is_dev_infra_content("用户实验室默认 1% FDR，物种是 E. coli") is False
    assert boundary.is_dev_infra_content("Plant 的 prsm_per_kdb_protein 系统性低于 Human") is False


def test_is_dev_infra_empty_is_false() -> None:
    assert boundary.is_dev_infra_content("") is False
    assert boundary.is_dev_infra_content("   ") is False
