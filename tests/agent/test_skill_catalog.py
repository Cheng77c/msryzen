"""The Available Skills block, and skills the user names in a message.

The per-skill triggers moved out of the static prompt into the descriptions,
under one set of usage rules in the catalog (Codex's layout). The catalog has a
budget, since it is re-sent uncached every turn. And a user can invoke a skill
by name — ``/name`` or ``$name`` — as in Claude Code and Codex.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from topdown_agent.agent import prompts
from topdown_agent.agent.prompts import SYSTEM_PROMPT, build_prompt_messages
from topdown_agent.agent.turn_block import is_platform_context, platform_context_text
from topdown_agent.runtime import skills


def _write(d: Path, frontmatter: str, body: str = "# T\n\nbody\n") -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(f"---\n{frontmatter}---\n\n{body}", encoding="utf-8")


@pytest.fixture
def seed(tmp_path: Path, monkeypatch) -> Path:
    s = tmp_path / "seed"
    s.mkdir()
    monkeypatch.setattr(skills, "_DEFAULT_DIR", s)
    monkeypatch.setenv("STUDIO_MEMORY_DIR", str(tmp_path / "memory"))
    skills.reset_cache_for_tests()
    yield s
    skills.reset_cache_for_tests()


def _tail(msgs) -> str:
    return "\n".join(
        platform_context_text(m) for m in msgs if is_platform_context(m)
    )


# ── the catalog ─────────────────────────────────────────────────────────────

def test_the_catalog_carries_one_set_of_usage_rules(seed: Path) -> None:
    _write(seed / "toppic", "name: toppic\ndescription: TopPIC metrics.\n")
    block = prompts._build_cards_index_block()
    assert "- **toppic** — TopPIC metrics." in block
    assert "使用规则" not in block
    assert "使用规则" in prompts.SYSTEM_PROMPT


def test_the_static_prompt_no_longer_names_analysis_skills() -> None:
    """Their triggers are in their descriptions now; the static prompt only
    points at the catalog, freeing room under the prompt budget."""
    assert "bio-proteomics-proteomics-qc" not in SYSTEM_PROMPT
    assert "Available Skills" in SYSTEM_PROMPT


def test_a_skill_only_the_user_may_invoke_stays_out_of_the_catalog(seed: Path) -> None:
    _write(seed / "open", "name: open\ndescription: d.\n")
    _write(seed / "manual", "name: manual\ndescription: d.\n"
                            "metadata:\n  allow-implicit-invocation: \"false\"\n")
    block = prompts._build_cards_index_block()
    assert "**open**" in block
    assert "**manual**" not in block


def test_a_long_description_is_cut_to_one_short_line(seed: Path) -> None:
    """Without an index-line the catalog shows the description's first sentence, cut short."""
    _write(seed / "long", f"name: long\ndescription: {'x' * 1500}\n")
    line = next(
        ln for ln in prompts._build_cards_index_block().splitlines() if ln.startswith("- **long**")
    )
    assert len(line) < 160


def _entries_by_heading(block: str) -> list[tuple[str, list[str]]]:
    groups: list[tuple[str, list[str]]] = []
    for ln in block.splitlines():
        if ln.startswith("### "):
            groups.append((ln[4:], []))
        elif ln.startswith("- **"):
            assert groups, f"entry before any pack heading: {ln}"
            groups[-1][1].append(ln.split("**")[1])
    return groups


def test_the_catalog_groups_skills_under_pack_headings_in_a_fixed_order(seed: Path) -> None:
    for name, pack in (("st", "stats"), ("bu", "bottomup"), ("td", "topdown"),
                       ("pf", "platform"), ("pf2", "platform")):
        _write(seed / name, f"name: {name}\ndescription: d.\nmetadata:\n  pack: {pack}\n")
    groups = _entries_by_heading(prompts._build_cards_index_block())
    assert [names for _, names in groups] == [["pf", "pf2"], ["td"], ["bu"], ["st"]]
    titles = [t for t, _ in groups]
    for pack, title in zip(skills.PACKS, titles, strict=True):
        assert pack in title, (pack, title)


def test_a_skill_without_a_pack_is_still_listed_after_the_groups(seed: Path) -> None:
    _write(seed / "loose", "name: loose\ndescription: d.\n")
    _write(seed / "td", "name: td\ndescription: d.\nmetadata:\n  pack: topdown\n")
    groups = _entries_by_heading(prompts._build_cards_index_block())
    assert [names for _, names in groups] == [["td"], ["loose"]]


def test_the_shipped_catalog_lists_the_new_platform_cards() -> None:
    """X3: a card the model cannot see in the index is never loaded."""
    skills.reset_cache_for_tests()
    groups = dict(_entries_by_heading(prompts._build_cards_index_block()))
    platform = next(names for title, names in groups.items() if "platform" in title)
    for name in ("workflow-authoring", "deliverables", "result-analysis", "tool-integration"):
        assert name in platform, name
    listed = [n for names in groups.values() for n in names]
    assert len(listed) == len(set(listed))


def test_every_shipped_skill_is_listed_under_its_own_pack() -> None:
    skills.reset_cache_for_tests()
    groups = _entries_by_heading(prompts._build_cards_index_block())
    where = {n: title for title, names in groups for n in names}
    for m in skills.discover().values():
        if m.allow_implicit_invocation:
            assert m.metadata["pack"] in where[m.name], m.name


def test_today_s_shipped_catalog_is_not_cut() -> None:
    """The budget is headroom for future packs, not a cut to today's skills."""
    skills.reset_cache_for_tests()
    block = prompts._build_cards_index_block()
    assert "…" not in block


# ── skills the user names ───────────────────────────────────────────────────

def _explicit_messages(text: str, *, msg_id: str = "u-1") -> list[HumanMessage]:
    return prompts.explicit_skill_messages(HumanMessage(content=text, id=msg_id))


@pytest.fixture
def toppic(seed: Path) -> Path:
    _write(seed / "toppic", "name: toppic\ndescription: d.\n", body="# TopPIC 卡\n\nRULE-42\n")
    return seed


def test_naming_a_skill_puts_its_body_in_this_turn(toppic: Path) -> None:
    injected = _explicit_messages("/toppic 帮我看下这批结果")
    assert len(injected) == 1
    assert injected[0].id == "do-not-render-skill-u-1-toppic"
    assert injected[0].additional_kwargs == {"skill_invocation": "toppic"}
    assert "用户点名的 skill" in str(injected[0].content)
    assert "RULE-42" in str(injected[0].content)
    tail = _tail(build_prompt_messages(state={}, messages=[HumanMessage(content="/toppic"), *injected]))
    assert "RULE-42" not in tail


def test_codex_style_dollar_mentions_work_too(toppic: Path) -> None:
    injected = _explicit_messages("用 $toppic 解读一下")
    assert len(injected) == 1 and "RULE-42" in str(injected[0].content)


def test_paths_are_not_mentions(toppic: Path) -> None:
    assert _explicit_messages("结果在 /data/toppic/out 和 /toppic/x 里") == []


def test_unknown_names_are_ignored(toppic: Path) -> None:
    assert _explicit_messages("/nope 看看") == []


def test_only_the_latest_user_message_counts(toppic: Path) -> None:
    from topdown_agent.agent.heal import _explicit_skill_updates

    history = [HumanMessage(content="/toppic 看看", id="u-0"), AIMessage(content="好的")]
    msgs = [*history, HumanMessage(content="谢谢", id="u-1")]
    assert _explicit_skill_updates(msgs) == []
    assert "RULE-42" not in _tail(build_prompt_messages(state={}, messages=msgs))


def test_the_mention_holds_for_every_call_in_the_turn(toppic: Path) -> None:
    user_msg = HumanMessage(content="/toppic 看看", id="u-turn")
    injected = prompts.explicit_skill_messages(user_msg)
    msgs = [
        user_msg,
        *injected,
        AIMessage(content="", tool_calls=[{"id": "c1", "name": "read_file", "args": {}}]),
        ToolMessage(content="r", tool_call_id="c1"),
    ]
    prompt = build_prompt_messages(state={}, messages=msgs)
    assert sum(1 for m in prompt if "RULE-42" in str(m.content)) == 1
    assert "RULE-42" not in _tail(prompt)


def test_a_skill_only_the_user_may_invoke_can_be_named(seed: Path) -> None:
    _write(seed / "manual", "name: manual\ndescription: d.\n"
                            "metadata:\n  allow-implicit-invocation: \"false\"\n",
           body="# M\n\nMANUAL-BODY\n")
    injected = _explicit_messages("/manual 开始")
    assert len(injected) == 1 and "MANUAL-BODY" in str(injected[0].content)
