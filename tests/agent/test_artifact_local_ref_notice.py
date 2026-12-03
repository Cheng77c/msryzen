from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from topdown_agent.agent.tools.artifact_ops import build_artifact_tools
from topdown_agent.runtime.artifact_store import ArtifactStore


from topdown_agent.workspace import Workspace
from tests.helpers.state import make_job_store, seed_thread


class _Adapter(SimpleNamespace):
    async def get_workspace_for_thread(self, thread_id: str) -> Workspace:
        return Workspace(workspace_root=str(self._workspace_root))

    async def path_context(self, thread_id: str, *, elevated_paths: tuple[str, ...] = ()):
        from topdown_agent.workspace.paths import path_context

        return await path_context(thread_id, self._database, elevated_paths=elevated_paths)


async def _make_tools(tmp_path: Path, workspace: Path):
    job_store = await make_job_store(tmp_path)
    await seed_thread(job_store, "t-local-ref", workspace)
    artifact_store = ArtifactStore(job_store)
    tools = {
        t.name: t
        for t in build_artifact_tools(
            _Adapter(_workspace_root=workspace, _database=job_store.database),
            artifact_store=artifact_store,
        )
    }
    return job_store, artifact_store, tools


def _tool_config(run_output_dir: Path, thread_id: str = "t-local-ref") -> dict:
    return {
        "configurable": {
            "thread_id": thread_id,
            "run_output_dir": str(run_output_dir),
        }
    }


@pytest.mark.asyncio
async def test_reports_without_local_refs_keep_baseline_receipt_exact(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    out_dir = workspace / "out"
    out_dir.mkdir(parents=True)

    md_clean = out_dir / "clean.md"
    md_clean.write_text(
        "# Clean Report\n\n"
        "[Anchor](#section-1) and [Remote](https://example.com/a.png)\n\n"
        "![Inline](data:image/png;base64,iVBORw0KGgo=)\n\n"
        "![Doc link](https://cdn.example.org/plot.svg)\n\n"
        "[Details](references/guide.md)\n",
        encoding="utf-8",
    )
    html_clean = out_dir / "clean.html"
    html_clean.write_text(
        "<!doctype html><html><body>"
        "<svg width='10' height='10'><defs><linearGradient id='g'></linearGradient></defs>"
        "<use href='#g'/><image href='data:image/png;base64,AAAA'/></svg>"
        "<img src='data:image/svg+xml;utf8,<svg></svg>'>"
        "<img src='https://example.com/ok.png'>"
        "<a href='#top'>top</a><a href='mailto:test@example.com'>mail</a>"
        "</body></html>",
        encoding="utf-8",
    )
    tsv_file = out_dir / "data.tsv"
    tsv_file.write_text("col\n<img src='rel.png'>\n", encoding="utf-8")

    job_store, _, tools = await _make_tools(tmp_path, workspace)
    try:
        cfg = _tool_config(out_dir)
        r_md = json.loads(
            await tools["create_artifact"].ainvoke(
                {"path": "out/clean.md", "title": "Clean MD"}, config=cfg
            )
        )
        r_html = json.loads(
            await tools["create_artifact"].ainvoke(
                {"path": "out/clean.html", "title": "Clean HTML"}, config=cfg
            )
        )
        r_tsv = json.loads(
            await tools["create_artifact"].ainvoke(
                {"path": "out/data.tsv", "title": "TSV"}, config=cfg
            )
        )
    finally:
        await job_store.close()

    for res in (r_md, r_html, r_tsv):
        assert res["ok"] is True
        assert res["data"]["artifact_id"]
        assert res["message"] == (
            "Registered artifact version 1. "
            "The user sees it as a card in the chat; "
            "do not add a link to it in your reply."
        )


@pytest.mark.asyncio
async def test_html_and_markdown_with_relative_refs_warn_without_blocking_or_reading_targets(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    out_dir = workspace / "out"
    out_dir.mkdir(parents=True)

    # Deliberately do NOT create target files (and point one at ".env") to prove
    # registration never reads or opens referenced asset files on disk.
    env_target = out_dir / ".env"
    env_target.write_text("SECRET_DO_NOT_READ=1\n", encoding="utf-8")

    html_content = (
        "<!doctype html><html><head>"
        "<link rel='stylesheet' href='styles/report.css'>"
        "<script src='bundle.js?v=2'></script>"
        "<style>.bg { background: url(\"textures/grid.png?t=9\"); }</style>"
        "</head><body>"
        "<a href='raw_noext_asset'>asset</a><img src='raw_noext_asset'>"
        "<a href='charts/fig1.png?v=1'>download</a>"
        "<img src='charts/fig1.png?v=1'>"
        "<img src='.env'>"
        "<svg><image xlink:href='sub/vec.svg'/></svg>"
        "<div style=\"background-image: url('./bg.webp#crop')\"></div>"
        "</body></html>"
    )
    html_file = out_dir / "report.html"
    html_file.write_text(html_content, encoding="utf-8")

    md_content = (
        "# Analysis Report\n\n"
        "[Download plot](plots/volcano.png?w=800)\n\n"
        "![Volcano](plots/volcano.png?w=800)\n\n"
        "[Custom asset](plots/custom_asset)\n\n"
        "![Custom img](plots/custom_asset)\n\n"
        "![Ref image][figref]\n\n"
        "[figref]: assets/heatmap.svg\n"
    )
    md_file = out_dir / "report.md"
    md_file.write_text(md_content, encoding="utf-8")

    job_store, store, tools = await _make_tools(tmp_path, workspace)
    try:
        cfg = _tool_config(out_dir)
        r_html = json.loads(
            await tools["create_artifact"].ainvoke(
                {"path": "out/report.html", "title": "HTML Report"}, config=cfg
            )
        )
        r_md = json.loads(
            await tools["create_artifact"].ainvoke(
                {"path": "out/report.md", "title": "MD Report"}, config=cfg
            )
        )
        rec_html = await store.get(r_html["data"]["artifact_id"])
        rec_md = await store.get(r_md["data"]["artifact_id"])
    finally:
        await job_store.close()

    assert r_html["ok"] is True
    assert rec_html is not None
    assert Path(rec_html.path).read_text(encoding="utf-8") == html_content
    msg_html = r_html["message"]
    assert "charts/fig1.png?v=1" in msg_html
    assert "raw_noext_asset" in msg_html
    assert "will not display" in msg_html.lower()
    assert "不会显示" in msg_html
    assert "re-register" in msg_html.lower() and "重新登记" in msg_html

    assert r_md["ok"] is True
    assert rec_md is not None
    assert Path(rec_md.path).read_text(encoding="utf-8") == md_content
    msg_md = r_md["message"]
    assert "plots/volcano.png?w=800" in msg_md
    assert "plots/custom_asset" in msg_md
    assert "assets/heatmap.svg" in msg_md
    assert "will not display" in msg_md.lower()
    assert "不会显示" in msg_md
    assert "re-register" in msg_md.lower() and "重新登记" in msg_md


@pytest.mark.asyncio
async def test_markdown_code_blocks_and_fences_are_excluded(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    out_dir = workspace / "out"
    out_dir.mkdir(parents=True)

    md_code = out_dir / "code_only.md"
    md_code.write_text(
        "# Examples Only\n\n"
        "Inline code `![inline](in_code.png)` and `` `<img src='in_html.png'>` ``.\n\n"
        "```markdown\n"
        "![fenced](fenced.png?v=1)\n"
        "<img src='fenced_html.png'>\n"
        "```\n\n"
        "~~~html\n"
        "<img src='tilde.png'>\n"
        "~~~\n\n"
        "- List item:\n"
        "  - ~~~markdown\n"
        "    ![nested](list_tilde.png)\n"
        "    ~~~\n"
        "  1. ```html\n"
        "     <img src='list_bt.png'>\n"
        "     ```\n\n"
        "Indented code block:\n\n"
        "    ![indented4](indent4.png)\n"
        "    <img src='indent4_html.png'>\n\n"
        "\t![tabbed](tab_code.png)\n\n"
        "<!-- <img src='html_comment.png'> -->\n",
        encoding="utf-8",
    )

    job_store, _, tools = await _make_tools(tmp_path, workspace)
    try:
        res = json.loads(
            await tools["create_artifact"].ainvoke(
                {"path": "out/code_only.md", "title": "Code Only"},
                config=_tool_config(out_dir),
            )
        )
    finally:
        await job_store.close()

    assert res["ok"] is True
    assert res["data"]["artifact_id"]
    assert res["message"] == (
        "Registered artifact version 1. "
        "The user sees it as a card in the chat; "
        "do not add a link to it in your reply."
    )


@pytest.mark.asyncio
async def test_edit_artifact_and_bounds_and_linear_complexity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "ws"
    out_dir = workspace / "out"
    out_dir.mkdir(parents=True)

    # Verify edit_artifact triggers notice on newly introduced relative ref and drops it when removed.
    md_path = out_dir / "editable.md"
    md_path.write_text("# Report\n\nClean body.\n", encoding="utf-8")

    # Verify > 64 refs + very long ref name stays bounded.
    many_refs = "\n".join(
        f"![f{i}](sub/{'x' * 160 if i == 0 else f'img_{i}'}.png)"
        for i in range(90)
    )
    many_path = out_dir / "many.md"
    many_path.write_text(many_refs, encoding="utf-8")

    # Verify huge >2.2 MiB report only inspects prefix and adversarial patterns finish in O(N).
    huge_path = out_dir / "huge_trailing.md"
    huge_path.write_bytes(
        (b"a" * (2 * 1024 * 1024 + 4096)) + b"\n![late](trailing_not_scanned.png)\n"
    )
    adv_md = out_dir / "adv.md"
    adv_md.write_text(
        ("[" * 15000) + ("\n") + ("[](" * 15000) + ("\n") + ("` a `` b " * 5000),
        encoding="utf-8",
    )
    adv_html = out_dir / "adv.html"
    adv_html.write_text("<img src=" * 20000, encoding="utf-8")

    thread_calls = 0
    real_to_thread = asyncio.to_thread

    async def _counting_to_thread(func, /, *args, **kwargs):
        nonlocal thread_calls
        thread_calls += 1
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", _counting_to_thread)

    job_store, _, tools = await _make_tools(tmp_path, workspace)
    try:
        cfg = _tool_config(out_dir)
        created = json.loads(
            await tools["create_artifact"].ainvoke(
                {"path": "out/editable.md", "title": "Editable"}, config=cfg
            )
        )
        aid = created["data"]["artifact_id"]
        v2 = json.loads(
            await tools["edit_artifact"].ainvoke(
                {
                    "artifact_id": aid,
                    "old_string": "Clean body.",
                    "new_string": "![added](charts/new_fig.png)",
                },
                config=cfg,
            )
        )
        v3 = json.loads(
            await tools["edit_artifact"].ainvoke(
                {
                    "artifact_id": aid,
                    "old_string": "![added](charts/new_fig.png)",
                    "new_string": "Clean body again.",
                },
                config=cfg,
            )
        )
        many_res = json.loads(
            await tools["create_artifact"].ainvoke(
                {"path": "out/many.md", "title": "Many"}, config=cfg
            )
        )
        t0 = time.perf_counter()
        huge_res = json.loads(
            await tools["create_artifact"].ainvoke(
                {"path": "out/huge_trailing.md", "title": "Huge"}, config=cfg
            )
        )
        adv_md_res = json.loads(
            await tools["create_artifact"].ainvoke(
                {"path": "out/adv.md", "title": "AdvMD"}, config=cfg
            )
        )
        adv_html_res = json.loads(
            await tools["create_artifact"].ainvoke(
                {"path": "out/adv.html", "title": "AdvHTML"}, config=cfg
            )
        )
        elapsed = time.perf_counter() - t0
    finally:
        await job_store.close()

    assert thread_calls >= 6
    assert "charts/new_fig.png" in v2["message"]
    assert "will not display" in v2["message"].lower()
    assert v3["message"] == "Created artifact version 3. The workspace file was updated to match."
    assert len(many_res["message"]) < 1400
    assert "64+" in many_res["message"]
    assert "..." in many_res["message"]
    assert "trailing_not_scanned.png" not in huge_res["message"]
    assert adv_md_res["ok"] is True
    assert adv_html_res["ok"] is True
    assert elapsed < 2.0


@pytest.mark.asyncio
async def test_two_mib_alternating_fences_and_inline_backticks_scan_fast_and_linear(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """2 MiB alternating fences (~1.5s on 698dab4f) and dense inline backticks must scan in linear O(N) time without wall-clock flakiness."""
    import statistics
    import sys
    from topdown_agent.agent.tools import artifact_ops
    from topdown_agent.runtime import artifact_local_refs as alr
    from topdown_agent.runtime.artifact_local_refs import (
        ASSET_SCAN_MAX_BYTES,
        scan_relative_local_asset_refs,
    )

    scanner_file = alr.__file__

    def _trace_scanner_ops(fn, *args):
        ops = 0

        def _tracer(frame, event, _arg):
            nonlocal ops
            if frame.f_code.co_filename != scanner_file:
                return None
            if event in ("line", "call"):
                ops += 1
            return _tracer

        old = sys.gettrace()
        sys.settrace(_tracer)
        try:
            res = fn(*args)
        finally:
            sys.settrace(old)
        return res, ops

    def _cpu_batch_ratio(small_payload: str, large_payload: str, *, scale: int, inner_reps: int) -> float:
        """Compare CPU time for W(N) vs scale * W(N / scale); ~1x for O(N), ~scale for O(N^2)."""
        ratios: list[float] = []
        for idx in range(3):
            def _run_small() -> float:
                t0 = time.thread_time()
                for _ in range(scale * inner_reps):
                    scan_relative_local_asset_refs(small_payload, "markdown")
                return time.thread_time() - t0

            def _run_large() -> float:
                t0 = time.thread_time()
                for _ in range(inner_reps):
                    scan_relative_local_asset_refs(large_payload, "markdown")
                return time.thread_time() - t0

            if idx % 2 == 0:
                ts, tb = _run_small(), _run_large()
            else:
                tb, ts = _run_large(), _run_small()
            ratios.append(tb / max(ts, 1e-6))
        return statistics.median(ratios)

    small_tr = 32 * 1024
    large_tr = 512 * 1024  # 16x scale for deterministic Python op-count check
    scale = 16             # 2 MiB vs 128 KiB
    small_cpu = ASSET_SCAN_MAX_BYTES // scale

    for label, unit, inner_reps in (
        ("alt_bt_img", "```\n![a](fenced.png)\n```\n", 1),
        ("alt_tilde_img", "~~~\n![a](tilde.png)\n~~~\n", 1),
        ("dense_inline_bt", "`a` ", 4),
    ):
        p_tr_small = (unit * (small_tr // len(unit) + 1))[:small_tr]
        p_tr_large = (unit * (large_tr // len(unit) + 1))[:large_tr]
        r_small, ops_small = _trace_scanner_ops(scan_relative_local_asset_refs, p_tr_small, "markdown")
        r_large, ops_large = _trace_scanner_ops(scan_relative_local_asset_refs, p_tr_large, "markdown")
        assert r_small == ([], False), label
        assert r_large == ([], False), label
        op_ratio = ops_large / max(ops_small, 1)
        assert op_ratio <= 24.0, (
            f"{label} op count grew superlinearly over 16x input: "
            f"{ops_small} -> {ops_large} ({op_ratio:.2f}x; O(N)<=16x, O(N^2)~256x)"
        )

        p_cpu_small = (unit * (small_cpu // len(unit) + 1))[:small_cpu]
        p_2mib = (unit * (ASSET_SCAN_MAX_BYTES // len(unit) + 1))[:ASSET_SCAN_MAX_BYTES]
        assert scan_relative_local_asset_refs(p_2mib, "markdown") == ([], False), label
        med_ratio = _cpu_batch_ratio(p_cpu_small, p_2mib, scale=scale, inner_reps=inner_reps)
        assert med_ratio <= 4.0, (
            f"{label} 2 MiB vs 16x128 KiB CPU batch ratio {med_ratio:.2f}x indicates superlinear scaling"
        )

    # Real create_artifact path: trace scanner ops at 128 KiB vs 2 MiB (16x) across the worker-thread scan.
    workspace = tmp_path / "ws"
    out_dir = workspace / "out"
    out_dir.mkdir(parents=True)
    tail = "\n![real](plots/final.png)\n"
    block = "```\n![ignored](ignored.png)\n```\n"
    for name, byte_limit in (
        ("fences_128kib.md", small_cpu),
        ("fences_2mib.md", ASSET_SCAN_MAX_BYTES),
    ):
        repeat_count = (byte_limit - len(tail)) // len(block)
        (out_dir / name).write_text((block * repeat_count) + tail, encoding="utf-8")

    real_notice = artifact_ops.local_asset_notice_from_path
    traced_calls: list[tuple[str, int]] = []

    def _traced_notice(path: Path, artifact_kind: str | None) -> str:
        msg, ops = _trace_scanner_ops(real_notice, path, artifact_kind)
        traced_calls.append((path.name, ops))
        return msg

    monkeypatch.setattr(artifact_ops, "local_asset_notice_from_path", _traced_notice)

    job_store, _, tools = await _make_tools(tmp_path, workspace)
    try:
        for name, title in (
            ("fences_128kib.md", "Small Fences"),
            ("fences_2mib.md", "Large Fences"),
        ):
            res = json.loads(
                await tools["create_artifact"].ainvoke(
                    {"path": f"out/{name}", "title": title},
                    config=_tool_config(out_dir),
                )
            )
            assert res["ok"] is True, name
            assert "plots/final.png" in res["message"], name
            assert "ignored.png" not in res["message"], name
    finally:
        await job_store.close()

    assert [name for name, _ in traced_calls] == ["fences_128kib.md", "fences_2mib.md"]
    tool_op_ratio = traced_calls[1][1] / max(traced_calls[0][1], 1)
    assert tool_op_ratio <= 24.0, (
        f"create_artifact scanner ops grew superlinearly over 16x input: "
        f"{traced_calls[0][1]} -> {traced_calls[1][1]} ({tool_op_ratio:.2f}x; O(N)<=16x, O(N^2)~256x)"
    )


def test_single_pass_tricky_commonmark_equivalence_and_zero_repo_skill_false_positives() -> None:
    """Single-pass optimization must preserve tricky CommonMark semantics and emit zero false positives on repo skills."""
    from topdown_agent.runtime.artifact_local_refs import scan_relative_local_asset_refs

    # Forward ref-def + backtick column preservation (`x` adds >=4 cols so [notdef]: is not a ref-def)
    md_forward = (
        "See ![Plot][fig-later]\n\n"
        "`x` [notdef]: should_not_resolve.png\n\n"
        "<!-- comment start\n\n"
        "<img src='hidden_across_blank.png'>\n\n"
        "comment end -->\n\n"
        "<style>\n\n"
        ".cls { background: url('css_across_blank.png'); }\n"
        "</style>\n\n"
        "[fig-later]: charts/later.png\n"
    )
    refs, overflow = scan_relative_local_asset_refs(md_forward, "markdown")
    assert overflow is False
    assert "charts/later.png" in refs
    assert "css_across_blank.png" in refs
    assert "hidden_across_blank.png" not in refs
    assert "should_not_resolve.png" not in refs

    # Verify early saturation still reports 64 unique refs + overflow=True on >64 refs (MD and HTML).
    many_html = "\n".join(f"<img src='imgs/p_{i}.png'>" for i in range(80))
    html_refs, html_overflow = scan_relative_local_asset_refs(many_html, "html")
    assert len(html_refs) == 64 and html_overflow is True

    # Zero false positives across all shipped skill markdown docs.
    skills_dir = Path(__file__).resolve().parents[2] / "topdown_agent" / "skills"
    for skill_md in sorted(skills_dir.rglob("*.md")):
        srefs, soverflow = scan_relative_local_asset_refs(
            skill_md.read_text(encoding="utf-8"), "markdown"
        )
        assert (srefs, soverflow) == ([], False), f"False positive in {skill_md}: {srefs}"
