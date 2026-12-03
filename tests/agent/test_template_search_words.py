"""find_tools(op='templates') matches by word, ranked by hits (AG-1 / I3)."""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from topdown_agent.agent import adapter as adapter_mod
from topdown_agent.agent.tools.find_tools import build_find_tools

CFG = {"configurable": {"thread_id": "t-1"}}


def _tpl(tid: str, label: str, desc: str, origin: str = "official") -> SimpleNamespace:
    return SimpleNamespace(
        id=tid, label=label, description=desc, origin=origin,
        metadata=SimpleNamespace(raw_types=(".mzML",)),
        steps=[SimpleNamespace(step_id="s1", tool="alpha", inputs=(), map_over=None),
               SimpleNamespace(step_id="s2", tool="beta", inputs=(), map_over=None)],
        edges=[],
    )


TEMPLATES = {t.id: t for t in (
    _tpl("bottomup-lfq", "Bottom-up label-free", "Database search and label-free quantification. Second sentence."),
    _tpl("bottomup-closed", "Bottom-up closed search", "Closed search with FDR filtering."),
    _tpl("tmt-16", "TMT 16-plex", "Isobaric quantification."),
)}


class _Fake:
    _get_workflow_templates = lambda self: TEMPLATES  # noqa: E731
    list_workflow_templates = adapter_mod.AgentAdapter.list_workflow_templates


def _list(**kw):
    return _Fake().list_workflow_templates(**kw)


@pytest.fixture(autouse=True)
def _no_unsupported(monkeypatch):
    monkeypatch.setattr(adapter_mod, "unsupported_reason", lambda _id: None)


def test_whole_sentence_query_now_finds_templates() -> None:
    ids = [t["id"] for t in _list(name_contains="label-free search quantification mzML",
                                  match_any_word=True)]
    assert ids[0] == "bottomup-lfq" and "bottomup-closed" in ids


def test_ranked_by_number_of_words_hit() -> None:
    ids = [t["id"] for t in _list(name_contains="closed, search_fdr", match_any_word=True)]
    assert ids[0] == "bottomup-closed"
    ids = [t["id"] for t in _list(name_contains="search label free", match_any_word=True)]
    assert ids[0] == "bottomup-lfq"


def test_case_insensitive_and_one_word_is_enough() -> None:
    assert [t["id"] for t in _list(name_contains="TMT", match_any_word=True)] == ["tmt-16"]


def test_rest_substring_semantics_unchanged() -> None:
    assert _list(name_contains="label-free search quantification") == []
    assert [t["id"] for t in _list(name_contains="closed search")] == ["bottomup-closed"]


def _adapter(templates):
    def lwt(**kw):
        return _Fake().list_workflow_templates(**kw)
    return SimpleNamespace(list_workflow_templates=lwt,
                           get_workspace_for_thread=AsyncMock(return_value=None))


async def _call(adapter, **kw) -> dict:
    (tool,) = build_find_tools(adapter)
    return json.loads(await tool.coroutine(config=CFG, **kw))


@pytest.mark.asyncio
async def test_no_hit_lists_every_official_id_and_says_it_did_not_match(monkeypatch) -> None:
    many = {f"o{i:02d}": _tpl(f"o{i:02d}", f"Official {i}", "Does a thing. More text.") for i in range(40)}
    monkeypatch.setattr(_Fake, "_get_workflow_templates", lambda self: many)
    for q in ("zzz qqq", ""):
        out = await _call(_adapter(many), op="templates", query=q)
        assert out["data"]["template_ids"] == sorted(many)
        assert "未做匹配" in out["message"] and "按匹配度" not in out["message"]


@pytest.mark.asyncio
async def test_few_hits_keep_full_rows() -> None:
    out = await _call(_adapter(TEMPLATES), op="templates", query="TMT")
    assert out["data"]["count"] == 1 and "steps" in out["data"]["templates"][0]


@pytest.mark.asyncio
async def test_many_hits_are_capped_and_stay_under_5kb(monkeypatch) -> None:
    many = {f"o{i:02d}": _tpl(f"o{i:02d}", f"Official {i}", "Does a thing. More text.") for i in range(71)}
    monkeypatch.setattr(_Fake, "_get_workflow_templates", lambda self: many)
    out = await _call(_adapter(many), op="templates", query="official thing")
    assert out["data"]["count"] == 71 and len(out["data"]["templates"]) == 12
    assert len(json.dumps(out, ensure_ascii=False)) < 5000


# ---- the real template set (fix round 1) --------------------------------

@pytest.fixture(scope="module")
def real():
    from pathlib import Path
    from topdown_agent.templates import load_all
    idx, _ = load_all(Path(__file__).resolve().parents[2] / "templates")

    class Real:
        _get_workflow_templates = lambda self: idx  # noqa: E731
        list_workflow_templates = adapter_mod.AgentAdapter.list_workflow_templates
    return Real(), idx


def _real_ids(real, **kw):
    return [t["id"] for t in real[0].list_workflow_templates(match_any_word=True, **kw)]


def test_specific_label_word_outranks_common_words(real) -> None:
    for q in ("TMT16 data", "TMT16", "tmt16"):
        assert _real_ids(real, name_contains=q)[0] == "fp-tmt16", q


def test_a_common_word_does_not_flush_the_specific_one(real) -> None:
    ids = _real_ids(real, name_contains="search and quantification of TMT16 data")
    assert "fp-tmt16" in ids[:6]          # not pushed out of the 12 rows shown
    ids = _real_ids(real, name_contains="search and quantification of TMT data")
    assert any("tmt" in i for i in ids[:6])


def test_ties_prefer_the_plain_variant(real) -> None:
    ids = _real_ids(real, name_contains="top-down identification")
    assert ids.index("topdown-topfd") < ids.index("topdown-flashdeconv")


def test_word_match_is_by_token_prefix_not_substring(real) -> None:
    ids = _real_ids(real, name_contains="top")
    assert all("diatop" not in i and "isotop" not in i for i in ids)


def test_query_equal_to_an_id_returns_that_full_template(real) -> None:
    rows = real[0].list_workflow_templates(name_contains="fp-tmt16", match_any_word=True)
    assert [r["id"] for r in rows] == ["fp-tmt16"] and "steps" in rows[0]


@pytest.mark.asyncio
async def test_real_set_payloads_stay_small_and_keep_the_library_requirement(real) -> None:
    ad = SimpleNamespace(list_workflow_templates=lambda **kw: real[0].list_workflow_templates(**kw),
                         get_workspace_for_thread=AsyncMock(return_value=None))
    out = await _call(ad, op="templates", query="search and quantification of TMT data")
    assert len(json.dumps(out, ensure_ascii=False)) < 5000 and len(out["data"]["templates"]) == 12
    top = next(t for t in out["data"]["templates"] if t["id"] == "fp-tmt16")
    assert "FASTA" in top["description"] and "Migrated from" not in top["description"]
    out = await _call(ad, op="templates")
    assert len(out["data"]["template_ids"]) == len(
        [t for t in real[1].values() if t.origin == "official"]) and "fp-tmt16" in out["data"]["template_ids"]
    assert len(json.dumps(out)) < 3500 and "topdown-topfd" in out["data"]["template_ids"]


def test_a_rare_word_beats_two_common_ones(monkeypatch) -> None:
    """Flat counting would tie these two and let the tie-break (A: fewer steps) win."""
    def tpl(tid, desc, n_steps):
        t = _tpl(tid, tid, desc)
        t.steps = t.steps[:1] * n_steps
        return t
    pool = {"a": tpl("a", "common1 common2", 1), "b": tpl("b", "rarex common1", 2)}
    pool.update({f"f{i}": tpl(f"f{i}", "common1 common2 filler", 3) for i in range(20)})
    monkeypatch.setattr(_Fake, "_get_workflow_templates", lambda self: pool)
    ids = [t["id"] for t in _list(name_contains="rarex common1 common2", match_any_word=True)]
    assert ids[0] == "b"


# ---- fix round 2 ---------------------------------------------------------

@pytest.mark.parametrize("q", ["TMTpro 16", "TMT 16", "16-plex TMT", "tmtintegrator TMT 16"])
def test_number_written_apart_still_finds_the_template(real, q) -> None:
    assert "fp-tmt16" in _real_ids(real, name_contains=q)[:2], q


def test_compact_rows_have_no_fragment_and_keep_the_requirement(real) -> None:
    from topdown_agent.agent.tools.find_tools import _compact_template
    rows = {t["id"]: _compact_template(t) for t in real[0].list_workflow_templates()}
    assert not [i for i, r in rows.items() if r["description"].startswith(("workflow", "Migrated"))]
    needs = [i for i, t in real[1].items()
             if "Requires" in t.description and "FASTA" in t.description.split("Requires", 1)[1]]
    assert needs and all("Requires" in rows[i]["description"] for i in needs)


@pytest.mark.asyncio
async def test_extension_only_listing_does_not_claim_matching(real) -> None:
    ad = SimpleNamespace(list_workflow_templates=lambda **kw: real[0].list_workflow_templates(**kw),
                         get_workspace_for_thread=AsyncMock(return_value=None))
    out = await _call(ad, op="templates", input_extension=".mzML")
    assert out["data"]["count"] > 12 and "按匹配度" not in out["message"] and "只列前 12" in out["message"]
