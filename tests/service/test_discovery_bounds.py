"""A bounded discovery must not turn an incomplete inventory into absence."""
from topdown_agent.service import tool_discovery, tool_supply
from .test_s13_fix import Src, _isolated  # noqa: F401  (pytest fixture and fake source)
from .test_s13_fix2 import _workers


def _tree(tmp_path, monkeypatch):
    root = tmp_path / "programs"
    root.mkdir()
    for i in range(30):
        (root / f"neutral-{i}.exe").write_bytes(b"neutral program metadata")
    monkeypatch.setattr(tool_discovery, "_MAX_ENTRIES_PER_ROOT", 7)
    tool = tool_discovery.ProbeSpec("neutral", "Neutral", ("neutral-*.exe",), ("neutral",))
    return Src(common=[str(root)]), [tool]


def test_discovery_returns_partial_candidates_with_stop_reason(tmp_path, monkeypatch):
    source, tools = _tree(tmp_path, monkeypatch)
    found = tool_discovery.discover(source, tools, read_versions=False)
    assert 0 < len(found) <= 7
    assert getattr(found, "complete", True) is False
    assert found.reports[0]["stop_reason"] == "limit"
    assert found.reports[0]["visited"] <= 7


def test_detection_does_not_publish_a_partial_walk_as_complete(tmp_path, monkeypatch):
    source, tools = _tree(tmp_path, monkeypatch)
    try:
        tool_supply.detect(source=source, tools=tools, budget=1)
        _workers()
        snapshot = tool_supply.snapshot()
        assert snapshot and snapshot.candidates
        assert snapshot.complete is False
    finally:
        _workers()
