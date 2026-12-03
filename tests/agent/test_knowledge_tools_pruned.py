from topdown_agent.agent.tool_registry import TOOL_POLICY
from topdown_agent.agent.tools.knowledge import build_knowledge_tools

_CARD_WRITE_AND_AUDIT = ("propose_skill_entry", "revert_skill_entry", "create_skill",
                         "update_skill_description", "list_recent_skill_updates", "lookup_audit")


class _FakeAdapter:
    pass


def test_memory_tools_removed_but_knowledge_kept():
    names = {t.name for t in build_knowledge_tools(_FakeAdapter())}
    for gone in ("remember_preference", "forget_preference",
                 "recall_project_memory", "delete_project_memory", "recall_run_experience"):
        assert gone not in names
    assert "load_skill" in names


def test_knowledge_tools_are_read_only_without_card_writes():
    names = {t.name for t in build_knowledge_tools(_FakeAdapter())}
    assert names == {"load_skill", "ptm_lookup"}
    assert [n for n in _CARD_WRITE_AND_AUDIT + ("recall_run_experience",)
            if n in TOOL_POLICY] == []
