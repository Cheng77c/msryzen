"""The job runner's ``.run`` bookkeeping stays out of the tree handed to format adaptation."""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from topdown_agent.service import viewer_stage as vs
from topdown_agent.workspace import layout


def _node(own: Path, inputs: list[Path]) -> NS:
    return NS(
        node_id="n-sage",
        root_id="r1",
        job_group_id="1",
        output_dir=str(own),
        output_files=[],
        tool="sage",
        inputs=[NS(path=str(p), source_node_id=None) for p in inputs],
    )


def _stage(tmp_path: Path, node: NS) -> Path:
    store = NS(
        get_node=lambda _nid: asyncio.sleep(0, result=None),
        get_root_thread=AsyncMock(return_value="t1"),
    )
    staged, reason = asyncio.run(
        vs.stage_for_adaptation(store, node, vs.SessionScope("t1", str(tmp_path)))
    )
    assert reason is None and staged is not None
    return Path(staged)


def _own(tmp_path: Path) -> Path:
    own = tmp_path / "ws" / layout.PRODUCT_RUNS_DIR / "run1" / "bu" / "sage"
    (own / ".run").mkdir(parents=True)
    (own / "results.sage.tsv").write_text("psm_id\tpeptide\n1\tPEPTIDEK\n", encoding="utf-8")
    (own / ".run" / "env.json").write_text('{"PATH": "/usr/bin"}', encoding="utf-8")
    (own / ".run" / "execution.json").write_text("{}", encoding="utf-8")
    return own


def test_run_records_are_not_staged_with_the_outputs(tmp_path: Path) -> None:
    own = _own(tmp_path)
    mzml = tmp_path / "data" / "a.mzML"
    mzml.parent.mkdir()
    mzml.write_bytes(b"<mzML/>")

    staged = _stage(tmp_path, _node(own, [mzml]))

    assert (staged / "outputs" / "results.sage.tsv").is_file()
    assert (staged / "spectra" / "a.mzML").is_file()
    assert not (staged / "outputs" / ".run").exists()


def test_a_step_without_upstream_inputs_is_staged_rather_than_handed_over_with_its_records(
    tmp_path: Path,
) -> None:
    own = _own(tmp_path)

    staged = _stage(tmp_path, _node(own, []))

    assert staged != own
    assert staged.name == "source"
    assert (staged / "outputs" / "results.sage.tsv").is_file()
    assert not (staged / "outputs" / ".run").exists()


def test_a_clean_step_without_upstream_inputs_is_still_used_in_place(tmp_path: Path) -> None:
    own = tmp_path / "ws" / layout.PRODUCT_RUNS_DIR / "run1" / "bu" / "sage"
    own.mkdir(parents=True)
    (own / "results.sage.tsv").write_text("psm_id\n1\n", encoding="utf-8")

    assert _stage(tmp_path, _node(own, [])) == own


def test_a_job_directory_named_by_path_is_staged_without_its_run_records(tmp_path: Path) -> None:
    own = _own(tmp_path)

    staged_raw, reason = asyncio.run(
        vs.stage_path_for_adaptation(str(own), vs.SessionScope("t1", str(tmp_path)))
    )

    assert reason is None and staged_raw is not None
    staged = Path(staged_raw)
    assert staged != own
    assert staged.name == "source"
    assert (staged / "results.sage.tsv").is_file()
    assert not (staged / ".run" / "env.json").exists()


def test_a_directory_holding_only_run_records_stages_an_empty_source_dir(tmp_path: Path) -> None:
    own = tmp_path / "ws" / layout.PRODUCT_RUNS_DIR / "run1" / "bu" / "empty_step"
    (own / ".run").mkdir(parents=True)
    (own / ".run" / "env.json").write_text('{"PATH": "/usr/bin"}', encoding="utf-8")

    staged_raw, reason = asyncio.run(
        vs.stage_path_for_adaptation(str(own), vs.SessionScope("t1", str(tmp_path)))
    )

    assert reason is None and staged_raw is not None
    staged = Path(staged_raw)
    assert staged != own and staged.is_dir()
    assert staged.name == "source"
    assert list(staged.rglob("*")) == []


def test_the_staging_ledger_stays_outside_the_tree_handed_to_the_viewer(tmp_path: Path) -> None:
    own = _own(tmp_path)

    node_staged = _stage(tmp_path, _node(own, []))
    path_raw, reason = asyncio.run(
        vs.stage_path_for_adaptation(str(own), vs.SessionScope("t1", str(tmp_path)))
    )
    assert reason is None and path_raw is not None
    for staged in (node_staged, Path(path_raw)):
        assert staged.name == "source"
        assert (staged.parent / ".run" / "staging-created.json").is_file()
        assert sorted(p.relative_to(staged).as_posix() for p in staged.rglob("*") if p.is_file()) in (
            ["outputs/results.sage.tsv"],
            ["results.sage.tsv"],
        )


def test_symlink_to_run_record_is_excluded_from_staged_source(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    run = ws / layout.PRODUCT_RUNS_DIR / "run1"
    own = run / "bu" / "sage"
    other = run / "bu" / "other"
    (own / ".run").mkdir(parents=True)
    (other / ".run").mkdir(parents=True)
    (own / "results.sage.tsv").write_text("psm_id\n1\n", encoding="utf-8")
    (own / ".run" / "env.json").write_text('{"SECRET": "1"}', encoding="utf-8")
    (other / ".run" / "execution.json").write_text('{"argv": []}', encoding="utf-8")
    (other / "valid.tsv").write_text("ok\n", encoding="utf-8")
    (own / "leak_local.json").symlink_to(own / ".run" / "env.json")
    (own / "leak_sibling.json").symlink_to(other / ".run" / "execution.json")
    (own / "valid.tsv").symlink_to(other / "valid.tsv")

    staged_raw, reason = asyncio.run(vs.stage_path_for_adaptation(str(own), vs.SessionScope("t1", str(ws))))
    assert reason is None and staged_raw is not None
    staged = Path(staged_raw)
    assert staged.name == "source"
    assert (staged / "results.sage.tsv").is_file()
    assert (staged / "valid.tsv").is_file()
    assert not (staged / "leak_local.json").exists()
    assert not (staged / "leak_sibling.json").exists()
    assert not any(".run" in p.parts for p in staged.rglob("*"))

    clean = run / "bu" / "clean_with_link"
    clean.mkdir()
    (clean / "out.tsv").write_text("x\n", encoding="utf-8")
    (clean / "leak.json").symlink_to(other / ".run" / "execution.json")
    clean_raw, reason2 = asyncio.run(vs.stage_path_for_adaptation(str(clean), vs.SessionScope("t1", str(ws))))
    assert reason2 is None and clean_raw is not None
    clean_staged = Path(clean_raw)
    assert clean_staged != clean and clean_staged.name == "source"
    assert (clean_staged / "out.tsv").is_file()
    assert not (clean_staged / "leak.json").exists()


def test_directory_outside_runs_with_run_records_is_staged_not_in_place(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "step" / ".run").mkdir(parents=True)
    (ws / "results.tsv").write_text("a\n1\n", encoding="utf-8")
    (ws / "step" / ".run" / "env.json").write_text('{"PATH": "/bin"}', encoding="utf-8")

    custom = ws / "exported"
    (custom / ".run").mkdir(parents=True)
    (custom / "table.tsv").write_text("b\n2\n", encoding="utf-8")
    (custom / ".run" / "env.json").write_text('{"SECRET": "2"}', encoding="utf-8")
    (custom / "leak.json").symlink_to(custom / ".run" / "env.json")

    scope = vs.SessionScope("t1", str(ws))
    ws_raw, ws_reason = asyncio.run(vs.stage_path_for_adaptation(str(ws), scope))
    custom_raw, custom_reason = asyncio.run(vs.stage_path_for_adaptation(str(custom), scope))

    assert ws_reason is None and ws_raw is not None
    assert custom_reason is None and custom_raw is not None
    ws_staged, custom_staged = Path(ws_raw), Path(custom_raw)
    assert ws_staged != ws and ws_staged.name == "source"
    assert custom_staged != custom and custom_staged.name == "source"
    assert (ws_staged / "results.tsv").is_file()
    assert (custom_staged / "table.tsv").is_file()
    assert not (custom_staged / "leak.json").exists()
    assert not any(".run" in p.parts for p in ws_staged.rglob("*"))
    assert not any(".run" in p.parts for p in custom_staged.rglob("*"))
    assert (ws_staged.parent / ".run" / "staging-created.json").is_file()
    assert (custom_staged.parent / ".run" / "staging-created.json").is_file()
    assert not (ws / ".viewer-stage").exists()


def test_dot_run_directory_and_subdirectories_are_refused_for_adaptation(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    own = ws / layout.PRODUCT_RUNS_DIR / "run1" / "bu" / "sage"
    dot_run = own / ".run"
    dot_sub = dot_run / "nested"
    dot_sub.mkdir(parents=True)
    (dot_run / "env.json").write_text("{}", encoding="utf-8")
    (dot_sub / "detail.json").write_text("{}", encoding="utf-8")
    alias = ws / "alias_run"
    alias.symlink_to(dot_run, target_is_directory=True)
    scope = vs.SessionScope("t1", str(ws))

    for target in (dot_run, dot_sub, alias):
        with pytest.raises(PermissionError):
            vs._build_path_adaptation_stage(str(target), scope)
        with pytest.raises(PermissionError):
            vs.validate_source_directory(str(target), scope)
        staged, reason = asyncio.run(vs.stage_path_for_adaptation(str(target), scope))
        assert staged is None and reason

    with pytest.raises(PermissionError):
        vs._build_adaptation_stage(_node(dot_run, []), [], scope)


def test_state_directory_and_subdirectories_are_refused_for_adaptation(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    t1_state = layout.thread_state_dir(ws, "t1")
    t1_state.mkdir(parents=True)
    (t1_state / "adaptation-cases.json").write_text('{"case_ids": ["c-1"]}', encoding="utf-8")
    registry_dir = ws / layout.REGISTRY_DIR
    registry_dir.mkdir(parents=True)
    (registry_dir / "tool-settings.json").write_text("{}", encoding="utf-8")
    alias = ws / "alias_state"
    alias.symlink_to(t1_state, target_is_directory=True)
    scope = vs.SessionScope("t2", str(ws))

    for target in (ws / layout.STATE_DIR, ws / layout.THREADS_DIR, t1_state, registry_dir, alias):
        with pytest.raises(PermissionError):
            vs.validate_source_directory(str(target), scope)
        with pytest.raises(PermissionError):
            vs._build_path_adaptation_stage(str(target), scope)
        staged, reason = asyncio.run(vs.stage_path_for_adaptation(str(target), scope))
        assert staged is None and reason

    with pytest.raises(PermissionError):
        vs._build_adaptation_stage(_node(t1_state, []), [], scope)


def test_adapting_workspace_root_excludes_state_dir_and_state_symlinks(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    t1_state = layout.thread_state_dir(ws, "t1")
    t1_state.mkdir(parents=True)
    (t1_state / "adaptation-cases.json").write_text('{"case_ids": ["c-1"]}', encoding="utf-8")
    (ws / "results.tsv").write_text("col\n1\n", encoding="utf-8")
    exported = ws / "exported"
    exported.mkdir()
    (exported / "table.tsv").write_text("x\n1\n", encoding="utf-8")
    (exported / "leak_cases.json").symlink_to(t1_state / "adaptation-cases.json")
    scope = vs.SessionScope("t2", str(ws))

    ws_raw, ws_reason = asyncio.run(vs.stage_path_for_adaptation(str(ws), scope))
    prod_raw, prod_reason = asyncio.run(vs.stage_path_for_adaptation(str(ws / layout.PRODUCT_DIR), scope))
    exp_raw, exp_reason = asyncio.run(vs.stage_path_for_adaptation(str(exported), scope))

    assert ws_reason is None and ws_raw is not None
    assert prod_reason is None and prod_raw is not None
    assert exp_reason is None and exp_raw is not None
    ws_staged, prod_staged, exp_staged = Path(ws_raw), Path(prod_raw), Path(exp_raw)
    assert ws_staged != ws and ws_staged.name == "source"
    assert prod_staged != ws / layout.PRODUCT_DIR and prod_staged.name == "source"
    assert (ws_staged / "results.tsv").is_file()
    assert (exp_staged / "table.tsv").is_file()
    for staged in (ws_staged, prod_staged, exp_staged):
        assert not any(p.name in ("adaptation-cases.json", "leak_cases.json") for p in staged.rglob("*"))
        assert not any(layout.has_dir(p.relative_to(staged).parts, layout.STATE_DIR) for p in staged.rglob("*"))


def test_directory_holding_viewer_stage_ledger_is_staged_without_run_or_ledger(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    run = ws / layout.PRODUCT_RUNS_DIR / "run1"
    (run / "bu" / "sage").mkdir(parents=True)
    (run / "bu" / "sage" / "results.sage.tsv").write_text("psm_id\n1\n", encoding="utf-8")
    ledger = run / ".viewer-stage" / "prev-adapt" / ".run" / "staging-created.json"
    ledger.parent.mkdir(parents=True)
    ledger.write_text('{"files": []}', encoding="utf-8")

    only_stage = ws / "only_stage"
    only_ledger = only_stage / ".viewer-stage" / "n1" / ".run" / "staging-created.json"
    only_ledger.parent.mkdir(parents=True)
    only_ledger.write_text('{"files": []}', encoding="utf-8")

    scope = vs.SessionScope("t1", str(ws))
    run_raw, run_reason = asyncio.run(vs.stage_path_for_adaptation(str(run), scope))
    only_raw, only_reason = asyncio.run(vs.stage_path_for_adaptation(str(only_stage), scope))
    node_staged = _stage(tmp_path, _node(run, []))

    assert run_reason is None and run_raw is not None
    assert only_reason is None and only_raw is not None
    run_staged, only_staged = Path(run_raw), Path(only_raw)
    assert run_staged != run and run_staged.name == "source"
    assert only_staged != only_stage and only_staged.name == "source"
    assert node_staged != run and node_staged.name == "source"
    assert (run_staged / "bu" / "sage" / "results.sage.tsv").is_file()
    assert (node_staged / "outputs" / "bu" / "sage" / "results.sage.tsv").is_file()
    assert list(only_staged.rglob("*")) == []
    for staged in (run_staged, only_staged, node_staged):
        assert not any(p.name in (".run", ".viewer-stage", "staging-created.json") for p in staged.rglob("*"))
