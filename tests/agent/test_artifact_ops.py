from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent.tools.artifact_ops import build_artifact_tools
from topdown_agent.runtime.artifact_store import KNOWN_KINDS, ArtifactStore
from topdown_agent.workspace import Workspace, layout


class _Adapter(SimpleNamespace):
    async def get_workspace_for_thread(self, thread_id: str) -> Workspace:
        return Workspace(workspace_root=str(self._workspace_root))

    async def path_context(self, thread_id: str, *, elevated_paths: tuple[str, ...] = ()):
        from topdown_agent.workspace.paths import path_context

        return await path_context(thread_id, self._database, elevated_paths=elevated_paths)


def test_create_artifact_description_is_a_general_delivery_contract() -> None:
    create_artifact = build_artifact_tools(SimpleNamespace())[0]
    description = create_artifact.description.lower()

    for use_case in ("document", "table", "visualization", "code", "configuration"):
        assert use_case in description
    assert "not limited to experiment analysis" in description
    assert "complete and validated" in description
    # Rule 3: replaced hardcoded "at most 3" turn ceiling (dedup now runs by source_path);
    # the anti-spam / non-scratch / non-duplicate delivery invariant remains enforced.
    assert "at most 3" not in description
    assert "do not publish scratch files" in description
    assert "unchanged" in description


def test_create_artifact_kind_schema_exposes_the_supported_vocabulary() -> None:
    create_artifact = build_artifact_tools(SimpleNamespace())[0]
    schema = create_artifact.args_schema.model_json_schema()
    kind_schema = schema["properties"]["kind"]
    supported = next(
        option["enum"]
        for option in kind_schema["anyOf"]
        if "enum" in option
    )

    assert set(supported) == set(KNOWN_KINDS)
    assert "document" not in supported
    assert "interactive" not in supported


@pytest.mark.asyncio
async def test_an_absolute_path_outside_workspace_registers_an_unbound_snapshot(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside_dir = tmp_path / "external"
    outside_dir.mkdir()
    outside = outside_dir / "report.tsv"
    outside.write_text("col\n1\n", encoding="utf-8")

    job_store = await make_job_store(tmp_path)
    await seed_thread(job_store, "thread-1", workspace)
    artifact_store = ArtifactStore(job_store)
    create_artifact = build_artifact_tools(
        _Adapter(_workspace_root=workspace, _database=job_store.database),
        artifact_store=artifact_store,
    )[0]
    try:
        result = json.loads(
            await create_artifact.ainvoke(
                {"path": str(outside), "title": "External Report"},
                config={"configurable": {"thread_id": "thread-1"}},
            )
        )
        record = await artifact_store.get(result["data"]["artifact_id"])
    finally:
        await job_store.close()

    assert result["ok"] is True
    assert record is not None
    assert record.source_state == "none"
    assert Path(record.path).is_relative_to(workspace / layout.ARTIFACTS_DIR)
    assert Path(record.path).read_text(encoding="utf-8") == "col\n1\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ("../outside.txt", "escape.txt"))
async def test_a_resolved_path_outside_workspace_registers_an_unbound_snapshot(
    tmp_path: Path, path: str
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("external body", encoding="utf-8")
    if path == "escape.txt":
        (workspace / path).symlink_to(outside)

    job_store = await make_job_store(tmp_path)
    await seed_thread(job_store, "thread-1", workspace)
    artifact_store = ArtifactStore(job_store)
    create_artifact = build_artifact_tools(
        _Adapter(_workspace_root=workspace, _database=job_store.database),
        artifact_store=artifact_store,
    )[0]
    try:
        result = json.loads(
            await create_artifact.ainvoke(
                {"path": path, "title": "Outside"},
                config={"configurable": {"thread_id": "thread-1"}},
            )
        )
        record = await artifact_store.get(result["data"]["artifact_id"])
    finally:
        await job_store.close()

    assert result["ok"] is True
    assert record is not None
    assert record.source_state == "none"
    assert Path(record.path).is_relative_to(workspace / layout.ARTIFACTS_DIR)
    assert Path(record.path).read_text(encoding="utf-8") == "external body"


@pytest.mark.asyncio
async def test_a_workspace_file_can_be_registered(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = workspace / "report.tsv"
    source.write_text("name\tvalue\nsample\t3\n", encoding="utf-8")

    job_store = await make_job_store(tmp_path)
    await seed_thread(job_store, "thread-1", workspace)
    artifact_store = ArtifactStore(job_store)
    adapter = _Adapter(_workspace_root=workspace, _database=job_store.database)
    create_artifact = build_artifact_tools(adapter, artifact_store=artifact_store)[0]
    try:
        result = json.loads(
            await create_artifact.ainvoke({"path": "report.tsv", "title": "Report"},
                                          config={"configurable": {"thread_id": "thread-1"}})
        )
    finally:
        await job_store.close()

    assert result["ok"] is True
    assert result["kind"] == "artifact"
    assert result["data"]["version"] == 1
    assert result["data"]["title"] == "Report"
    assert result["data"]["kind"] == "table"
    assert result["data"]["bytes"] == source.stat().st_size
    assert result["data"]["url"].endswith("?version=1&thread_id=thread-1")


@pytest.mark.asyncio
async def test_executable_artifacts_are_gated_by_run_output_directory(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    output = workspace / "run-output"
    output.mkdir(parents=True)
    inside = output / "inside.html"
    outside = workspace / "outside.html"
    inside.write_text("<p>inside</p>", encoding="utf-8")
    outside.write_text("<p>outside</p>", encoding="utf-8")
    job_store = await make_job_store(tmp_path)
    await seed_thread(job_store, "thread-1", workspace)
    artifact_store = ArtifactStore(job_store)
    create_artifact = build_artifact_tools(
        _Adapter(_workspace_root=workspace, _database=job_store.database),
        artifact_store=artifact_store,
    )[0]
    config = {
        "configurable": {
            "thread_id": "thread-1",
            "run_output_dir": str(output),
        }
    }
    try:
        trusted = json.loads(
            await create_artifact.ainvoke(
                {"path": "run-output/inside.html", "title": "Inside"},
                config=config,
            )
        )
        external = json.loads(
            await create_artifact.ainvoke(
                {"path": "outside.html", "title": "Outside"},
                config=config,
            )
        )
    finally:
        await job_store.close()

    assert trusted["data"]["provenance"] == "tool"
    assert external["ok"] is False
    assert "current run" in external["message"].lower()


@pytest.mark.asyncio
async def test_a_file_written_during_the_current_run_is_tool_provenance(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    preexisting = workspace / "preexisting.html"
    preexisting.write_text("<p>old</p>", encoding="utf-8")
    run_started_ms = time.time_ns() // 1_000_000
    time.sleep(0.005)
    generated = workspace / "generated.html"
    generated.write_text("<p>new</p>", encoding="utf-8")

    job_store = await make_job_store(tmp_path)
    await seed_thread(job_store, "thread-1", workspace)
    artifact_store = ArtifactStore(job_store)
    create_artifact = build_artifact_tools(
        _Adapter(_workspace_root=workspace, _database=job_store.database),
        artifact_store=artifact_store,
    )[0]
    config = {
        "configurable": {
            "thread_id": "thread-1",
            "__request_start_time_ms__": run_started_ms,
        }
    }
    try:
        trusted = json.loads(
            await create_artifact.ainvoke(
                {"path": "generated.html", "title": "Generated"},
                config=config,
            )
        )
        external = json.loads(
            await create_artifact.ainvoke(
                {"path": "preexisting.html", "title": "Preexisting"},
                config=config,
            )
        )
    finally:
        await job_store.close()

    assert trusted["data"]["provenance"] == "tool"
    assert external["ok"] is False
    assert "current run" in external["message"].lower()


@pytest.mark.asyncio
async def test_a_file_written_before_an_approval_resume_is_still_this_turn(
    tmp_path: Path,
) -> None:
    from topdown_agent.agent.tools.artifact_ops import note_turn_start

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    old = workspace / "old.html"
    old.write_text("<p>earlier turn</p>", encoding="utf-8")
    turn_started_ms = time.time_ns() // 1_000_000
    time.sleep(0.005)
    fresh = workspace / "fresh.html"
    fresh.write_text("<p>this turn</p>", encoding="utf-8")
    time.sleep(0.005)
    resumed_ms = time.time_ns() // 1_000_000  # approval resume = a new request
    time.sleep(0.005)

    job_store = await make_job_store(tmp_path)
    await seed_thread(job_store, "thread-resume", workspace)
    create_artifact = build_artifact_tools(
        _Adapter(_workspace_root=workspace, _database=job_store.database),
        artifact_store=ArtifactStore(job_store),
    )[0]
    note_turn_start(
        {"thread_id": "thread-resume", "__request_start_time_ms__": turn_started_ms}
    )
    config = {
        "configurable": {
            "thread_id": "thread-resume",
            "__request_start_time_ms__": resumed_ms,
        }
    }
    try:
        accepted = json.loads(
            await create_artifact.ainvoke(
                {"path": "fresh.html", "title": "Fresh"}, config=config
            )
        )
        stale = json.loads(
            await create_artifact.ainvoke(
                {"path": "old.html", "title": "Old"}, config=config
            )
        )
    finally:
        await job_store.close()

    assert accepted["ok"] is True
    assert stale["ok"] is False


@pytest.mark.asyncio
async def test_edit_artifact_no_match_leaves_the_file_unchanged(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = workspace / "notes.md"
    source.write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    job_store = await make_job_store(tmp_path)
    await seed_thread(job_store, "thread-1", workspace)
    artifact_store = ArtifactStore(job_store)
    tools = {
        tool.name: tool
        for tool in build_artifact_tools(
            _Adapter(_workspace_root=workspace, _database=job_store.database),
            artifact_store=artifact_store,
        )
    }
    config = {"configurable": {"thread_id": "thread-1"}}
    try:
        created = json.loads(
            await tools["create_artifact"].ainvoke(
                {"path": "notes.md", "title": "Notes"}, config=config
            )
        )
        before_stat = source.stat()
        before_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        result = json.loads(
            await tools["edit_artifact"].ainvoke(
                {
                    "artifact_id": created["data"]["artifact_id"],
                    "old_string": "not present",
                    "new_string": "replacement",
                },
                config=config,
            )
        )
        versions = await artifact_store.list_versions(created["data"]["artifact_id"])
    finally:
        await job_store.close()

    assert result["ok"] is False
    assert "not match" in result["message"].lower()
    assert source.stat().st_mtime_ns == before_stat.st_mtime_ns
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before_hash
    assert len(versions) == 1


@pytest.mark.asyncio
async def test_edit_artifact_creates_a_new_file_and_preserves_the_old_version(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = workspace / "notes.md"
    source.write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    job_store = await make_job_store(tmp_path)
    await seed_thread(job_store, "thread-1", workspace)
    store = ArtifactStore(job_store)
    tools = {
        tool.name: tool
        for tool in build_artifact_tools(
            _Adapter(_workspace_root=workspace, _database=job_store.database), artifact_store=store
        )
    }
    config = {"configurable": {"thread_id": "thread-1"}}
    try:
        created = json.loads(
            await tools["create_artifact"].ainvoke(
                {"path": "notes.md", "title": "Notes"}, config=config
            )
        )
        edited = json.loads(
            await tools["edit_artifact"].ainvoke(
                {
                    "artifact_id": created["data"]["artifact_id"],
                    "old_string": "alpha\nbeta\ngamma",
                    "new_string": "alpha\nchanged\ngamma",
                },
                config=config,
            )
        )
        versions = await store.list_versions(created["data"]["artifact_id"])
    finally:
        await job_store.close()

    assert edited["ok"] is True
    assert edited["data"]["version"] == 2
    # B11 inverted this line. It used to read "alpha\nbeta\ngamma\n": the
    # workspace file stayed at what it was when the artifact was registered,
    # which is exactly the tear between the two panels. create_artifact now
    # binds the artifact to this file, so the new version is written back to
    # it — while the version itself still lives in its own snapshot, which the
    # two assertions below are what actually check.
    # See tests/agent/test_artifact_binding.py for the binding's own rules.
    assert source.read_text(encoding="utf-8") == "alpha\nchanged\ngamma\n"
    assert Path(versions[1].path).read_text(encoding="utf-8") == (
        "alpha\nchanged\ngamma\n"
    )
    assert versions[0].path != versions[1].path


@pytest.mark.asyncio
async def test_edit_artifact_rejects_an_ambiguous_match(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = workspace / "notes.txt"
    source.write_text("same\nsame\n", encoding="utf-8")
    job_store = await make_job_store(tmp_path)
    await seed_thread(job_store, "thread-1", workspace)
    store = ArtifactStore(job_store)
    tools = {
        tool.name: tool
        for tool in build_artifact_tools(
            _Adapter(_workspace_root=workspace, _database=job_store.database), artifact_store=store
        )
    }
    config = {"configurable": {"thread_id": "thread-1"}}
    try:
        created = json.loads(
            await tools["create_artifact"].ainvoke(
                {"path": "notes.txt", "title": "Notes"}, config=config
            )
        )
        result = json.loads(
            await tools["edit_artifact"].ainvoke(
                {
                    "artifact_id": created["data"]["artifact_id"],
                    "old_string": "same",
                    "new_string": "changed",
                },
                config=config,
            )
        )
    finally:
        await job_store.close()

    assert result["ok"] is False
    assert "matched 2" in result["message"]
    assert source.read_text(encoding="utf-8") == "same\nsame\n"


@pytest.mark.asyncio
async def test_repeated_edits_do_not_nest_the_version_prefix(tmp_path: Path) -> None:
    """B11：新版本路径是 `v{n}-{上一版文件名}`，而上一版的文件名已经带着前缀。
    案例①改了 4 次报告，最后一版叫 `v5-v4-v3-v2-final_analysis_report.html`。"""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = workspace / "report.md"
    source.write_text("v1 body\n", encoding="utf-8")
    job_store = await make_job_store(tmp_path)
    await seed_thread(job_store, "thread-1", workspace)
    store = ArtifactStore(job_store)
    tools = {
        tool.name: tool
        for tool in build_artifact_tools(
            _Adapter(_workspace_root=workspace, _database=job_store.database), artifact_store=store
        )
    }
    config = {"configurable": {"thread_id": "thread-1"}}
    try:
        created = json.loads(
            await tools["create_artifact"].ainvoke(
                {"path": "report.md", "title": "Report"}, config=config
            )
        )
        artifact_id = created["data"]["artifact_id"]
        for n in range(1, 5):
            edited = json.loads(
                await tools["edit_artifact"].ainvoke(
                    {"artifact_id": artifact_id,
                     "old_string": f"v{n} body",
                     "new_string": f"v{n + 1} body"},
                    config=config,
                )
            )
            assert edited["ok"] is True, edited
        versions = await store.list_versions(artifact_id)
    finally:
        await job_store.close()

    names = [Path(v.path).name for v in versions]
    # v1 is a snapshot too (B27), so every version carries exactly one prefix.
    assert names == ["v1-report.md", "v2-report.md", "v3-report.md",
                     "v4-report.md", "v5-report.md"]


@pytest.mark.asyncio
async def test_republishing_the_same_file_versions_its_artifact(tmp_path: Path) -> None:
    # The BU agent registered its rebuilt report ten times; the chat showed ten
    # identical cards. The same file published again is a version, not a card.
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = workspace / "report.tsv"
    source.write_text("name\tvalue\nsample\t3\n", encoding="utf-8")

    job_store = await make_job_store(tmp_path)
    await seed_thread(job_store, "thread-1", workspace)
    artifact_store = ArtifactStore(job_store)
    adapter = _Adapter(_workspace_root=workspace, _database=job_store.database)
    create_artifact = build_artifact_tools(adapter, artifact_store=artifact_store)[0]
    publish = lambda: create_artifact.ainvoke({"path": "report.tsv", "title": "Report"},
                                              config={"configurable": {"thread_id": "thread-1"}})
    try:
        first = json.loads(await publish())["data"]
        same = json.loads(await publish())["data"]
        source.write_text("name\tvalue\nsample\t4\n", encoding="utf-8")
        second = json.loads(await publish())["data"]
        versions = await artifact_store.list_versions(first["artifact_id"])
    finally:
        await job_store.close()

    assert same["artifact_id"] == first["artifact_id"] and same["version"] == 1
    assert second["artifact_id"] == first["artifact_id"] and second["version"] == 2
    assert [v.version for v in versions] == [1, 2]
    assert Path(versions[0].path).read_text(encoding="utf-8").endswith("3\n")
    assert Path(versions[1].path).read_text(encoding="utf-8").endswith("4\n")


@pytest.mark.asyncio
async def test_an_unchanged_report_from_an_earlier_run_can_be_announced_again(
    tmp_path: Path,
) -> None:
    # After its goal closed the BU agent re-registered its finished report and
    # was refused as "not generated in this run". Unchanged, it is the same
    # artifact; changed outside a run, it is still refused.
    workspace = tmp_path / "workspace"
    output = workspace / "run-output"
    output.mkdir(parents=True)
    report = output / "report.html"
    report.write_text("<p>v1</p>", encoding="utf-8")
    job_store = await make_job_store(tmp_path)
    await seed_thread(job_store, "t", workspace)
    artifact_store = ArtifactStore(job_store)
    create_artifact = build_artifact_tools(
        _Adapter(_workspace_root=workspace, _database=job_store.database), artifact_store=artifact_store,
    )[0]
    in_run = {"configurable": {"thread_id": "t", "run_output_dir": str(output)}}
    later = {"configurable": {"thread_id": "t"}}
    publish = lambda cfg: create_artifact.ainvoke(
        {"path": "run-output/report.html", "title": "Report"}, config=cfg)
    try:
        first = json.loads(await publish(in_run))
        again = json.loads(await publish(later))
        report.write_text("<script>changed</script>", encoding="utf-8")
        changed = json.loads(await publish(later))
    finally:
        await job_store.close()

    assert first["ok"] is True
    assert again["ok"] is True and again["data"]["artifact_id"] == first["data"]["artifact_id"]
    assert again["data"]["version"] == 1
    assert changed["ok"] is False and "current run" in changed["message"].lower()


def _assert_artifact_count_policy(tool_description: str, system_prompt: str, deliverables: str) -> None:
    cap_pattern = re.compile(r"at most 3|最多\s*3\s*个|达到\s*3\s*个|hard ceiling", re.IGNORECASE)
    for surface_name, text in (
        ("create_artifact.description", tool_description),
        ("SYSTEM_PROMPT", system_prompt),
        ("deliverables/SKILL.md", deliverables),
    ):
        assert not cap_pattern.search(text), f"{surface_name} still enforces a 3-artifact cap"
    assert "不设每轮数量上限" in deliverables


def test_delivery_count_guard_rejects_cap_and_missing_card_policy() -> None:
    from topdown_agent.agent.prompts import SYSTEM_PROMPT

    with pytest.raises(AssertionError, match="SYSTEM_PROMPT"):
        _assert_artifact_count_policy("", SYSTEM_PROMPT + "\nat most 3 artifacts", "不设每轮数量上限")
    with pytest.raises(AssertionError):
        _assert_artifact_count_policy("", SYSTEM_PROMPT, "deliverables without uncapped rule")


@pytest.mark.asyncio
async def test_three_delivery_surfaces_consistently_allow_more_than_three_core_deliverables(
    tmp_path: Path,
) -> None:
    """The tool, system prompt, and deliverables card allow independent files."""
    from topdown_agent.agent.prompts import SYSTEM_PROMPT

    skills_path = Path(__file__).resolve().parents[2] / "topdown_agent/skills"
    deliverables = (skills_path / "deliverables/SKILL.md").read_text(encoding="utf-8")
    analysis = (skills_path / "result-analysis/SKILL.md").read_text(encoding="utf-8")
    analysis_delivery = analysis.partition("### 交付\n")[2].partition("\n## ")[0]
    assert "自包含 HTML" in analysis_delivery and "analysis_report.html" in analysis_delivery
    assert "deliverables" in analysis_delivery and "create_artifact" in analysis_delivery
    assert "状态查询" in analysis_delivery and "对话里回答" in analysis_delivery
    assert "自包含 HTML" in deliverables and "analysis_report.html" in deliverables

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    files = [
        ("report.md", "# Summary\nResults.\n"),
        ("table_a.tsv", "id\tval\na\t1\n"),
        ("table_b.tsv", "id\tval\nb\t2\n"),
        ("figure_1.svg", "<svg xmlns='http://www.w3.org/2000/svg'/>\n"),
        ("figure_2.svg", "<svg xmlns='http://www.w3.org/2000/svg'><circle r='1'/></svg>\n"),
    ]
    for name, body in files:
        (workspace / name).write_text(body, encoding="utf-8")

    job_store = await make_job_store(tmp_path)
    await seed_thread(job_store, "multi-deliverable", workspace)
    artifact_store = ArtifactStore(job_store)
    create_artifact = build_artifact_tools(
        _Adapter(_workspace_root=workspace, _database=job_store.database), artifact_store=artifact_store,
    )[0]

    cfg = {"configurable": {"thread_id": "multi-deliverable"}}
    try:
        _assert_artifact_count_policy(create_artifact.description, SYSTEM_PROMPT, deliverables)
        ids = []
        for name, _ in files:
            res = json.loads(await create_artifact.ainvoke({"path": name, "title": name}, config=cfg))
            assert res["ok"] is True
            ids.append(res["data"]["artifact_id"])
        dup = json.loads(await create_artifact.ainvoke({"path": "report.md", "title": "Summary"}, config=cfg))
        records, total = await artifact_store.list_for_thread("multi-deliverable")
    finally:
        await job_store.close()

    assert len(set(ids)) == 5
    assert dup["ok"] is True and dup["data"]["artifact_id"] == ids[0] and dup["data"]["version"] == 1
    assert total == 5 and len(records) == 5
