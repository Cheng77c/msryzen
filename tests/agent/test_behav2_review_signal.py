"""The completion review is announced on the custom stream: one start and one end per reviewing
step, whatever the review's outcome; nothing else about the review is carried."""
from __future__ import annotations

from langchain_core.messages import AIMessage

from tests.agent.test_continuation_review_a2 import CFG, call, decision, setup_graph, state  # noqa: F401

META = {"model_name": "synthetic-model", "finish_reason": "stop"}
SUMMARY = "Final summary: the folder holds one unchanged input file."
EVENT = "completion_review"


def _complete():
    return decision("complete", remaining=[], next_step="", candidate_consistent=True)


async def _run(graph, inp=None, cfg=CFG):
    custom, values = [], None
    async for mode, chunk in graph.astream(inp if inp is not None else state(), cfg,
                                           stream_mode=["custom", "values"]):
        if mode == "custom":
            custom.append(chunk)
        else:
            values = chunk
    return [c for c in custom if isinstance(c, dict) and c.get("event") == EVENT], values


def _paired(events):
    phases = [e["phase"] for e in events]
    assert phases == ["start", "end"] * (len(phases) // 2) and len(phases) % 2 == 0, phases
    assert all(set(e) == {"event", "phase"} for e in events)   # status only, no review content
    return len(phases) // 2


def _mark_review_order(model, log):
    original = model.ainvoke

    async def recording(messages, config=None, **kw):
        if any("Ordinary task completion review" in str(m.content) for m in messages):
            log.append("review")
        return await original(messages, config, **kw)
    model.ainvoke = recording


async def test_no_review_no_signal(setup_graph, tmp_path, monkeypatch):
    """Equivalence: a turn the completion review does not run on sends nothing."""
    monkeypatch.setenv("STUDIO_CHAT_CONTINUATION_MAX_RESUMES", "0")
    graph, model = setup_graph([AIMessage(content=SUMMARY, response_metadata=META)], _complete())
    events, values = await _run(graph)
    assert events == [] and model.reviews == 0
    assert values["messages"][-1].content == SUMMARY


