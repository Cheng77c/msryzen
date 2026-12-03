"""Pure helpers for readable job output dir naming."""
from __future__ import annotations

import pytest

from topdown_agent.runtime import run_naming
from topdown_agent.agent.adapter import _domain_for, _safe_seg, alloc_output_dir_under
from tests.helpers.state import make_thread_store


class TestSafeSeg:
    def test_keeps_safe_chars(self):
        assert _safe_seg("chat-xyz_789.v2", "fb") == "chat-xyz_789.v2"

    def test_replaces_unsafe_chars(self):
        assert _safe_seg("a/b c:d", "fb") == "a_b_c_d"

    def test_strips_dots_and_underscores_edges(self):
        assert _safe_seg("..foo..", "fb") == "foo"

    def test_empty_returns_fallback(self):
        assert _safe_seg("", "fb") == "fb"

    def test_all_unsafe_returns_fallback(self):
        assert _safe_seg("///", "fb") == "fb"


class TestDomainFor:
    def test_bu_tool(self):
        assert _domain_for(tool="msfragger-closed") == "bu"

    def test_td_tool(self):
        assert _domain_for(tool="toppic") == "td"

    def test_unknown_tool_defaults_td(self):
        assert _domain_for(tool="not-a-real-tool") == "td"

    def test_panel_bottom_up(self):
        assert _domain_for(panel="bottom-up") == "bu"

    def test_panel_top_down(self):
        assert _domain_for(panel="top-down") == "td"

    def test_no_args_defaults_td(self):
        assert _domain_for() == "td"


import re as _re
from pathlib import Path, PurePath
from unittest.mock import Mock

import topdown_agent.agent.adapter as adapter_mod
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.workspace import WorkspaceResolver, layout


class _FakeUUID:
    def __init__(self, h: str) -> None:
        self.hex = h


class _FrozenDatetime:
    @staticmethod
    def now():
        import datetime as _dt
        return _dt.datetime(2026, 6, 15, 14, 32)


@pytest.fixture
async def stores(tmp_path):
    store = await make_thread_store(tmp_path)
    yield store, WorkspaceResolver(store)
    await store.close()


def _adapter(system_root: Path, resolver) -> AgentAdapter:
    system_root.mkdir(parents=True, exist_ok=True)
    return AgentAdapter(Mock(), Mock(), system_root, resolver=resolver)


@pytest.mark.asyncio
async def test_layout_shape(tmp_path, stores):
    store, resolver = stores
    ws = tmp_path / "ws"; ws.mkdir()
    await store.set_workspace("chat-1", str(ws))
    adapter = _adapter(tmp_path / "system", resolver)

    out = await adapter._alloc_output_dir("chat-1", label="toppic", domain="td")

    rel = Path(out).relative_to(ws)
    runs_parts = PurePath(layout.PRODUCT_RUNS_DIR).parts
    assert rel.parts[:len(runs_parts)] == runs_parts
    assert len(rel.parts) == len(runs_parts) + 1
    assert _re.fullmatch(r"\d{6}-\d{6}-toppic-[0-9a-f]{6}", rel.parts[-1])
    assert Path(out).is_dir()


@pytest.mark.asyncio
async def test_empty_thread_uses_system_runs_root(tmp_path, stores):
    _, resolver = stores
    adapter = _adapter(tmp_path / "system", resolver)

    out = await adapter._alloc_output_dir("", label="topfd", domain="td")

    rel = Path(out).relative_to(tmp_path / "system")
    runs_parts = PurePath(layout.PRODUCT_RUNS_DIR).parts
    assert rel.parts[:len(runs_parts)] == runs_parts
    assert len(rel.parts) == len(runs_parts) + 1
    assert "_no_thread" not in rel.parts
    assert "td" not in rel.parts


@pytest.mark.asyncio
async def test_empty_label_no_dangling_dash(tmp_path, stores):
    store, resolver = stores
    await store.set_workspace("t", str(tmp_path / "system"))
    adapter = _adapter(tmp_path / "system", resolver)

    out = await adapter._alloc_output_dir("t", label="", domain="bu")

    leaf = Path(out).name
    assert "--" not in leaf
    assert _re.fullmatch(r"\d{6}-\d{6}-[0-9a-f]{6}", leaf)


@pytest.mark.asyncio
async def test_domain_omitted_from_runs_path(tmp_path, stores):
    store, resolver = stores
    await store.set_workspace("t", str(tmp_path / "system"))
    adapter = _adapter(tmp_path / "system", resolver)

    out = await adapter._alloc_output_dir("t", label="x", domain="")

    rel = Path(out).relative_to(tmp_path / "system")
    runs_parts = PurePath(layout.PRODUCT_RUNS_DIR).parts
    assert rel.parts[:len(runs_parts)] == runs_parts
    assert len(rel.parts) == len(runs_parts) + 1
    assert "td" not in rel.parts and "bu" not in rel.parts


@pytest.mark.asyncio
async def test_thread_id_not_embedded_in_runs_path(tmp_path, stores):
    store, resolver = stores
    await store.set_workspace("a/b c", str(tmp_path / "system"))
    adapter = _adapter(tmp_path / "system", resolver)

    out = await adapter._alloc_output_dir("a/b c", label="x", domain="td")

    rel = Path(out).relative_to(tmp_path / "system")
    runs_parts = PurePath(layout.PRODUCT_RUNS_DIR).parts
    assert rel.parts[:len(runs_parts)] == runs_parts
    assert len(rel.parts) == len(runs_parts) + 1
    assert "a_b_c" not in rel.parts


@pytest.mark.asyncio
async def test_collision_retries_until_unique(tmp_path, stores, monkeypatch):
    store, resolver = stores
    ws = tmp_path / "ws"; ws.mkdir()
    await store.set_workspace("t1", str(ws))
    adapter = _adapter(tmp_path / "system", resolver)

    monkeypatch.setattr(run_naming, "datetime", _FrozenDatetime)
    # Pre-create the dir the first oid would map to → first attempt collides.
    clash = ws / layout.PRODUCT_RUNS_DIR / "260615-143200-toppic-aaaaaa"
    clash.mkdir(parents=True)
    seq = iter([_FakeUUID("aaaaaa"), _FakeUUID("bbbbbb")])
    monkeypatch.setattr(adapter_mod.uuid, "uuid4", lambda: next(seq))

    out = await adapter._alloc_output_dir("t1", label="toppic", domain="td")

    assert Path(out).name == "260615-143200-toppic-bbbbbb"


@pytest.mark.asyncio
async def test_collision_exhausted_raises(tmp_path, stores, monkeypatch):
    store, resolver = stores
    ws = tmp_path / "ws"; ws.mkdir()
    await store.set_workspace("t1", str(ws))
    adapter = _adapter(tmp_path / "system", resolver)

    monkeypatch.setattr(run_naming, "datetime", _FrozenDatetime)
    clash = ws / layout.PRODUCT_RUNS_DIR / "260615-143200-toppic-cccccc"
    clash.mkdir(parents=True)
    monkeypatch.setattr(adapter_mod.uuid, "uuid4", lambda: _FakeUUID("cccccc"))

    with pytest.raises(RuntimeError, match="unique job output dir"):
        await adapter._alloc_output_dir("t1", label="toppic", domain="td")


@pytest.mark.asyncio
async def test_alloc_under_layout_shape(tmp_path):
    out = await alloc_output_dir_under(
        tmp_path, "chat-1", label="draft", domain="bu",
    )
    rel = Path(out).relative_to(tmp_path)
    runs_parts = PurePath(layout.PRODUCT_RUNS_DIR).parts
    assert rel.parts[:len(runs_parts)] == runs_parts
    assert len(rel.parts) == len(runs_parts) + 1
    assert _re.fullmatch(r"\d{6}-\d{6}-draft-[0-9a-f]{6}", rel.parts[-1])
    assert Path(out).is_dir()


@pytest.mark.asyncio
async def test_alloc_under_defaults(tmp_path):
    out = await alloc_output_dir_under(tmp_path)
    rel = Path(out).relative_to(tmp_path)
    runs_parts = PurePath(layout.PRODUCT_RUNS_DIR).parts
    assert rel.parts[:len(runs_parts)] == runs_parts
    assert len(rel.parts) == len(runs_parts) + 1
    assert "--" not in rel.parts[-1]


@pytest.mark.asyncio
async def test_alloc_under_collision_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(run_naming, "datetime", _FrozenDatetime)
    clash = tmp_path / layout.PRODUCT_RUNS_DIR / "260615-143200-draft-aaaaaa"
    clash.mkdir(parents=True)
    seq = iter([_FakeUUID("aaaaaa"), _FakeUUID("bbbbbb")])
    monkeypatch.setattr(adapter_mod.uuid, "uuid4", lambda: next(seq))
    out = await alloc_output_dir_under(tmp_path, "", label="draft", domain="td")
    assert Path(out).name == "260615-143200-draft-bbbbbb"
