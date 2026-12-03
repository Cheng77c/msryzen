"""Fix 2: Guard edit_artifact against short-pattern mass replacement and document same-path versioning."""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from tests.agent.test_continuation_review_a2 import CFG, ScriptedModel, call, decision
from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent import continuation, hooks, run_wake
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.tools.artifact_ops import build_artifact_tools
from topdown_agent.agent.tools.file_ops import build_file_tools
from topdown_agent.runtime.artifact_store import ArtifactStore
from topdown_agent.workspace import Workspace, layout


class _Adapter(SimpleNamespace):
    async def get_workspace_for_thread(self, thread_id: str) -> Workspace:
        return Workspace(workspace_root=str(self._workspace_root))

    async def path_context(self, thread_id: str, *, elevated_paths: tuple[str, ...] = ()):
        from topdown_agent.workspace.paths import path_context

        return await path_context(thread_id, self._database, elevated_paths=elevated_paths)


async def _setup_tools(tmp_path: Path):
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    job_store = await make_job_store(tmp_path)
    for thread_id in ("t-fix2", "t-fix2-safe", "t-div"):     # the conversations the tests write for
        await seed_thread(job_store, thread_id, workspace)
    store = ArtifactStore(job_store)
    tools = {
        t.name: t
        for t in build_artifact_tools(
            _Adapter(_workspace_root=workspace, _database=job_store.database),
            artifact_store=store,
        )
    }
    return workspace, job_store, store, tools


def _sample_html_with_228_x(target_size: int = 17_412) -> str:
    # Build synthetic HTML matching the attribution scale: 3 <svg> charts and >= 228 'x' chars.
    svgs = "".join(
        f'<svg viewBox="0 0 120 40"><text x="10" y="20">axis {i} max min</text>'
        '<path d="M0 10 L40 20"/></svg>\n'
        for i in range(3)
    )
    items = "".join(f"<p>row {i}: index value text box example</p>\n" for i in range(50))
    body = f"<html><body><h1>Analysis Report</h1>\n{svgs}{items}</body></html>\n"
    x_needed = max(0, 228 - body.count("x"))
    pad_len = max(0, target_size - len(body) - x_needed - 8)
    tail = ("x" * x_needed) + ("a" * pad_len)
    return body.replace("</body>", f"<!--{tail}--></body>")


@pytest.mark.asyncio
async def test_short_pattern_high_match_blocks_replace_all_and_suggests_safe_reversion(tmp_path: Path) -> None:
    workspace, job_store, store, tools = await _setup_tools(tmp_path)
    started_ms = time.time_ns() // 1_000_000
    time.sleep(0.01)
    cfg = {"configurable": {"thread_id": "t-fix2", "__request_start_time_ms__": started_ms}}
    try:
        report = workspace / "report.html"
        html = _sample_html_with_228_x()
        assert html.count("x") >= 228
        report.write_text(html, encoding="utf-8")
        before_hash = hashlib.sha256(report.read_bytes()).hexdigest()

        created = json.loads(
            await tools["create_artifact"].ainvoke(
                {"path": "report.html", "title": "Analysis Report"}, config=cfg
            )
        )
        assert created["ok"] is True
        aid = created["data"]["artifact_id"]

        # Step 1: non-replace_all with "x" must NOT tell the model to set replace_all=true.
        amb = json.loads(
            await tools["edit_artifact"].ainvoke(
                {"artifact_id": aid, "old_string": "x", "new_string": "<p>Replacement paragraph</p>"},
                config=cfg,
            )
        )
        assert amb["ok"] is False
        assert amb["error_code"] == "AMBIGUOUS_MATCH" and "matched" in amb["message"].lower()
        assert "replace_all=true" not in amb["next_step"].lower()
        assert "create_artifact" in amb["next_step"]

        # Step 2: forced replace_all=True on short single-char pattern matching 228 times MUST fail safely.
        blocked = json.loads(
            await tools["edit_artifact"].ainvoke(
                {
                    "artifact_id": aid,
                    "old_string": "x",
                    "new_string": "<p>Replacement paragraph</p>",
                    "replace_all": True,
                },
                config=cfg,
            )
        )
        assert blocked["ok"] is False and blocked["error_code"] == "MATCH_TOO_BROAD"
        assert "create_artifact" in blocked["next_step"]
        assert hashlib.sha256(report.read_bytes()).hexdigest() == before_hash
        assert len(await store.list_versions(aid)) == 1

        # Empty old_string must also be rejected cleanly.
        empty_err = json.loads(
            await tools["edit_artifact"].ainvoke(
                {"artifact_id": aid, "old_string": "", "new_string": "abc", "replace_all": True},
                config=cfg,
            )
        )
        assert empty_err["ok"] is False
        assert len(await store.list_versions(aid)) == 1

        # Safe recovery: rewrite workspace HTML and call create_artifact on the exact same path -> v2.
        updated_html = html.replace("<h1>Analysis Report</h1>", "<h1>Updated Report</h1>")
        report.write_text(updated_html, encoding="utf-8")
        v2 = json.loads(
            await tools["create_artifact"].ainvoke(
                {"path": "report.html", "title": "Analysis Report"}, config=cfg
            )
        )
        assert v2["ok"] is True
        assert v2["data"]["artifact_id"] == aid
        assert v2["data"]["version"] == 2
        assert "?version=2" in v2["data"]["url"]
        versions = await store.list_versions(aid)
        assert [v.version for v in versions] == [1, 2]
        assert Path(versions[0].path).read_text(encoding="utf-8") == html
        assert Path(versions[1].path).read_text(encoding="utf-8") == updated_html
    finally:
        await job_store.close()


@pytest.mark.asyncio
async def test_edit_artifact_allows_safe_replace_all_and_low_count_short_tokens(tmp_path: Path) -> None:
    workspace, job_store, store, tools = await _setup_tools(tmp_path)
    started_ms = time.time_ns() // 1_000_000
    time.sleep(0.01)
    cfg = {"configurable": {"thread_id": "t-fix2-safe", "__request_start_time_ms__": started_ms}}
    try:
        # Case A: >= 8 chars across 12 occurrences -> allowed cleanly.
        md = workspace / "summary.md"
        md.write_text("\n".join(f"item {i}: old_metric_name = 10" for i in range(12)) + "\n", encoding="utf-8")
        c1 = json.loads(await tools["create_artifact"].ainvoke({"path": "summary.md", "title": "S"}, config=cfg))
        r1 = json.loads(
            await tools["edit_artifact"].ainvoke(
                {
                    "artifact_id": c1["data"]["artifact_id"],
                    "old_string": "old_metric_name",
                    "new_string": "new_metric_name",
                    "replace_all": True,
                },
                config=cfg,
            )
        )
        assert r1["ok"] is True and r1["data"]["version"] == 2
        assert "old_metric_name" not in md.read_text(encoding="utf-8")

        # Case B: short 2-char token with <= 5 matches -> allowed cleanly.
        txt = workspace / "labels.txt"
        txt.write_text("v1 a\nv1 b\nv1 c\n", encoding="utf-8")
        c2 = json.loads(await tools["create_artifact"].ainvoke({"path": "labels.txt", "title": "L"}, config=cfg))
        r2 = json.loads(
            await tools["edit_artifact"].ainvoke(
                {
                    "artifact_id": c2["data"]["artifact_id"],
                    "old_string": "v1",
                    "new_string": "v2",
                    "replace_all": True,
                },
                config=cfg,
            )
        )
        assert r2["ok"] is True and r2["data"]["version"] == 2
        assert txt.read_text(encoding="utf-8") == "v2 a\nv2 b\nv2 c\n"

        # Case C: delimited tag "<span>" (len=6, non-alnum) across 25 elements is allowed;
        # degenerate short alnum ("foo" len=3, 25x) and pure whitespace ("        " 8 spaces, 40x) are blocked.
        tags = workspace / "many_tags.html"
        tags.write_text("".join("<span>a foo</span>\n" for _ in range(25)), encoding="utf-8")
        c3 = json.loads(await tools["create_artifact"].ainvoke({"path": "many_tags.html", "title": "M"}, config=cfg))
        r3_tag = json.loads(
            await tools["edit_artifact"].ainvoke(
                {
                    "artifact_id": c3["data"]["artifact_id"],
                    "old_string": "<span>",
                    "new_string": "<div>",
                    "replace_all": True,
                },
                config=cfg,
            )
        )
        assert r3_tag["ok"] is True

        r3_alnum = json.loads(
            await tools["edit_artifact"].ainvoke(
                {
                    "artifact_id": c3["data"]["artifact_id"],
                    "old_string": "foo",
                    "new_string": "bar",
                    "replace_all": True,
                },
                config=cfg,
            )
        )
        assert r3_alnum["ok"] is False

        # Pure whitespace (8 spaces, len=8 but stripped="") across 40 indented lines MUST be blocked (P2-2).
        ws_html = workspace / "indented.html"
        ws_html.write_text(
            "<html>\n  <body>\n" + "".join(f"        <li>Item {i}</li>\n" for i in range(40)) + "  </body>\n</html>\n",
            encoding="utf-8",
        )
        before_ws = ws_html.read_text(encoding="utf-8")
        c_ws = json.loads(await tools["create_artifact"].ainvoke({"path": "indented.html", "title": "W"}, config=cfg))
        r_ws = json.loads(
            await tools["edit_artifact"].ainvoke(
                {
                    "artifact_id": c_ws["data"]["artifact_id"],
                    "old_string": "        ",
                    "new_string": "<p>BROKEN</p>",
                    "replace_all": True,
                },
                config=cfg,
            )
        )
        assert r_ws["ok"] is False
        assert ws_html.read_text(encoding="utf-8") == before_ws

        # P1-3 delimited bulk edits MUST pass cleanly: 30-row "| N/A |", 21-row "\tNA\t", 24-bar "#3b82f6", 6-row "TBD".
        md_rows = "\n".join(f"| Run_{i:02d} | N/A | 100 |" for i in range(30))
        (workspace / "summary_30runs.md").write_text("| Run | Missing | Count |\n|---|---|---|\n" + md_rows + "\n", encoding="utf-8")
        c_md = json.loads(await tools["create_artifact"].ainvoke({"path": "summary_30runs.md", "title": "MD"}, config=cfg))
        r_md = json.loads(
            await tools["edit_artifact"].ainvoke(
                {"artifact_id": c_md["data"]["artifact_id"], "old_string": "| N/A |", "new_string": "| 0 |", "replace_all": True},
                config=cfg,
            )
        )
        assert r_md["ok"] is True

        tsv_path = workspace / "table_21rows.tsv"
        tsv_path.write_text("run\tval\tflag\n" + "".join(f"R{i}\tNA\tok\n" for i in range(21)), encoding="utf-8")
        c_tsv = json.loads(await tools["create_artifact"].ainvoke({"path": "table_21rows.tsv", "title": "TSV"}, config=cfg))
        r_tsv = json.loads(
            await tools["edit_artifact"].ainvoke(
                {"artifact_id": c_tsv["data"]["artifact_id"], "old_string": "\tNA\t", "new_string": "\t0\t", "replace_all": True},
                config=cfg,
            )
        )
        assert r_tsv["ok"] is True

        bars = "".join(f'<rect x="{i * 20}" y="10" width="14" height="50" fill="#3b82f6"/>' for i in range(24))
        (workspace / "chart.svg").write_text(f'<svg xmlns="http://www.w3.org/2000/svg">{bars}</svg>', encoding="utf-8")
        c_svg = json.loads(await tools["create_artifact"].ainvoke({"path": "chart.svg", "title": "Chart"}, config=cfg))
        r_svg = json.loads(
            await tools["edit_artifact"].ainvoke(
                {"artifact_id": c_svg["data"]["artifact_id"], "old_string": "#3b82f6", "new_string": "#2563eb", "replace_all": True},
                config=cfg,
            )
        )
        assert r_svg["ok"] is True

        # 6-row "TBD" with deleted source file passes cleanly; genuinely broad edit on missing/unbound source
        # must NOT instruct "with the same path" create_artifact.
        tbd_path = workspace / "small_table.tsv"
        tbd_path.write_text("sample\tval\n" + "".join(f"S{i}\tTBD\tx\n" for i in range(6)), encoding="utf-8")
        c_tbd = json.loads(await tools["create_artifact"].ainvoke({"path": "small_table.tsv", "title": "Small"}, config=cfg))
        tbd_path.unlink()
        r_tbd = json.loads(
            await tools["edit_artifact"].ainvoke(
                {"artifact_id": c_tbd["data"]["artifact_id"], "old_string": "TBD", "new_string": "0", "replace_all": True},
                config=cfg,
            )
        )
        assert r_tbd["ok"] is True

        r_missing_broad = json.loads(
            await tools["edit_artifact"].ainvoke(
                {"artifact_id": c_tbd["data"]["artifact_id"], "old_string": "x", "new_string": "y", "replace_all": True},
                config=cfg,
            )
        )
        assert r_missing_broad["ok"] is False
        assert "same path" not in r_missing_broad["next_step"].lower()

        # source_state == "none" (registered snapshot outside bound workspace file) also avoids "same path".
        snap_src = workspace / layout.ARTIFACTS_DIR / "seed-id" / "v1-note.txt"
        snap_src.parent.mkdir(parents=True, exist_ok=True)
        snap_src.write_text("x\n" * 10, encoding="utf-8")
        c_none = json.loads(
            await tools["create_artifact"].ainvoke(
                {"path": f"{layout.ARTIFACTS_DIR}/seed-id/v1-note.txt", "title": "Snap"}, config=cfg
            )
        )
        r_none_broad = json.loads(
            await tools["edit_artifact"].ainvoke(
                {"artifact_id": c_none["data"]["artifact_id"], "old_string": "x", "new_string": "y", "replace_all": True},
                config=cfg,
            )
        )
        assert r_none_broad["ok"] is False
        assert "same path" not in r_none_broad["next_step"].lower()
    finally:
        await job_store.close()


@pytest.mark.asyncio
async def test_descriptions_diverged_sync_and_graph_stale_notice_guide_same_path_reversion(
    tmp_path: Path, monkeypatch
) -> None:
    from unittest.mock import AsyncMock, Mock

    tools = {t.name: t for t in build_artifact_tools(SimpleNamespace())}
    create_desc = tools["create_artifact"].description
    edit_desc = tools["edit_artifact"].description
    assert "v2" in create_desc and "same" in create_desc.lower()
    assert "create_artifact" in edit_desc
    for text in (create_desc, edit_desc):
        assert not re.search(r"\byou(r|rs)?\b", text, re.I)

    # Diverged sync keeps workspace untouched and advises same-path create_artifact without "you/your".
    workspace, job_store, store, real_tools = await _setup_tools(tmp_path)
    try:
        p = workspace / "notes.md"
        p.write_text("original line\n", encoding="utf-8")
        cfg = {"configurable": {"thread_id": "t-div"}}
        c = json.loads(await real_tools["create_artifact"].ainvoke({"path": "notes.md", "title": "N"}, config=cfg))
        p.write_text("external update\n", encoding="utf-8")
        ed = json.loads(
            await real_tools["edit_artifact"].ainvoke(
                {"artifact_id": c["data"]["artifact_id"], "old_string": "original", "new_string": "changed"},
                config=cfg,
            )
        )
        assert ed["ok"] is True
        assert "changed outside this artifact" in ed["message"]
        assert "create_artifact" in ed["message"]
        assert not re.search(r"\byou(r|rs)?\b", ed["message"], re.I)
    finally:
        await job_store.close()
