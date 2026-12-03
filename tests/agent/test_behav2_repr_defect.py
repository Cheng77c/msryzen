"""A delivered text file that shows a Python object representation where data belongs (a method
written as a column, an object instead of its value) is not a completed task."""
from __future__ import annotations

import json

from langchain_core.messages import AIMessage, HumanMessage

from tests.agent.test_continuation_review_a2 import CFG, call, decision, setup_graph  # noqa: F401
from topdown_agent.agent import continuation as cont

META = {"model_name": "synthetic-model", "finish_reason": "stop"}
SUMMARY = "The report is written to analysis/report.html."
REPR_ESCAPED = "&lt;bound method NDFrame.sample of    score\n0   1.0&gt;"
GOOD_HTML = "<table><tr><th>score</th></tr><tr><td>1.0</td></tr></table>"
BAD_HTML = f"<table><tr><th>score</th></tr><tr><td>{REPR_ESCAPED}</td></tr></table>"
REQUEST = "Write an HTML table of the scores to `analysis/report.html`."


def _state(request=REQUEST):
    return {"messages": [HumanMessage(content=request, id="request")],
            "approval_mode": "auto", "workspace_root": None}


def _write(text, ident, path="analysis/report.html"):
    return call("write_file", {"file_path": path, "text": text}, ident)


def _complete():
    return decision("complete", remaining=[], next_step="", candidate_consistent=True)


def _seen_facts(model):
    """Every completion review's facts, in order."""
    seen = []
    original = model.ainvoke

    async def recording(messages, config=None, **kw):
        if any("Ordinary task completion review" in str(m.content) for m in messages):
            seen.append(json.loads(messages[-1].content))
        return await original(messages, config, **kw)
    model.ainvoke = recording
    return seen


# ----------------------------------------------------------------- detector (unit, real file reads)

def _defects(tmp_path, files):
    for name, data in files.items():
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        (p.write_bytes if isinstance(data, bytes) else p.write_text)(data)
    return cont.deliverable_defects(str(tmp_path), list(files))


# ----------------------------------------------------------------- graph (real execution)


async def test_question_turn_without_deliverables_is_unchanged(setup_graph, tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_CHAT_CONTINUATION_MAX_RESUMES", "3")
    answer = "A bound method is a function attached to an object, shown as <bound method A.f of <A>>."
    graph, model = setup_graph([AIMessage(content=answer, response_metadata=META)], _complete())
    seen = _seen_facts(model)
    result = await graph.ainvoke(_state("What does `<bound method ...>` mean in Python output?"), CFG)
    assert result["messages"][-1].content == answer
    assert len(model.calls) == 1 and all("deliverable_defects" not in f for f in seen)


async def test_user_stop_is_not_overridden_by_a_defect(setup_graph, tmp_path, monkeypatch):
    from unittest.mock import AsyncMock

    from topdown_agent.agent import thread_stop
    monkeypatch.setenv("STUDIO_CHAT_CONTINUATION_MAX_RESUMES", "3")
    (tmp_path / "analysis").mkdir()
    graph, model = setup_graph([_write(BAD_HTML, "w1"), AIMessage(content=SUMMARY, response_metadata=META),
                                _write(GOOD_HTML, "w2")], _complete())
    original = model.ainvoke

    async def stop_during_review(messages, config=None, **kw):
        reply = await original(messages, config, **kw)
        if any("Ordinary task completion review" in str(m.content) for m in messages):
            monkeypatch.setattr(thread_stop, "is_stopped", AsyncMock(return_value=True))
        return reply
    model.ainvoke = stop_during_review
    await graph.ainvoke(_state(), CFG)
    assert len(model.calls) == 2                       # no resume after the stop
    assert "<bound method" in (tmp_path / "analysis/report.html").read_text().replace("&lt;", "<")


