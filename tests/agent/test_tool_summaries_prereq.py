"""Catalog one-liners state the prerequisite stage of the top-down search tools."""
from topdown_agent.service import specs


def test_tool_summaries_state_prerequisites() -> None:
    disp = {n: (s.label, s.summary, s.family) for n, s in specs.TOOL_SPECS.items()}
    assert ".msalign" in disp["toppic"][1] and "deconvolved" in disp["toppic"][1]
    assert not any(w in disp["toppic"][1].lower()
                   for w in ("recommend", "preferred", "default", "alternative"))
