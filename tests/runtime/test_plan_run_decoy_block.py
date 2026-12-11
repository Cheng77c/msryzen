"""Tests for blocking preflight when an already-decoyed FASTA is paired with a decoy-adding step."""
from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
import yaml

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.runtime.graph_doc import empty_doc
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.plan_run import RunRequest, plan_run
from topdown_agent.templates.loader import TemplateValidationError

TID = "t-decoy-block"
MZML_STUB = (
    b'<?xml version="1.0"?>\n<mzML><run id="r"><spectrumList count="1">'
    b'<spectrum index="0" id="scan=1"><binary>AAAA</binary></spectrum>'
    b"</spectrumList></run></mzML>\n"
)
REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeService:
    def list_tools(self) -> list[str]:
        return []

    def locate(self, spec: Any) -> tuple[str, str | None]:
        return "/bin/true", None


@pytest_asyncio.fixture
async def adapter(tmp_path: Path) -> AsyncIterator[AgentAdapter]:
    store = await make_job_store(tmp_path)
    await seed_thread(store, TID, tmp_path)
    jm = JobManager(service=_FakeService(), workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    yield AgentAdapter(jm, _FakeService(), tmp_path)
    await store.close()


def _inputs(tmp_path: Path, fasta_text: str | bytes, *, name: str = "db.fasta") -> tuple[str, str]:
    raw = tmp_path / "sample.mzML"
    if not raw.exists():
        raw.write_bytes(MZML_STUB)
    fa = tmp_path / name
    if isinstance(fasta_text, bytes):
        fa.write_bytes(fasta_text)
    else:
        fa.write_text(fasta_text, encoding="utf-8")
    return str(raw), str(fa)


async def _run_plan(
    adapter: AgentAdapter, steps: list[dict], edges: list[dict], raw: str, fasta: str,
    overrides: dict | None = None,
):
    return await plan_run(
        adapter,
        RunRequest(
            thread_id=TID, steps=steps, edges=edges, raw_paths=[raw],
            fasta_path=fasta, overrides=overrides, by_user=True,
        ),
        submitting=True,
    )


@pytest.mark.asyncio
async def test_fp_basic_search_blocks_existing_rev_decoy_fasta(adapter: AgentAdapter, tmp_path: Path) -> None:
    tpl = yaml.safe_load((REPO_ROOT / "templates/official/migrated/fp-basic-search.yaml").read_text("utf-8"))
    raw, fasta = _inputs(tmp_path, ">P1\nMKV\n>P2\nMSTN\n>rev_P1\nVKM\n>rev_P2\nNTSM\n")
    plan = await _run_plan(adapter, tpl["steps"], tpl["edges"], raw, fasta)
    assert not plan.valid and "FASTA_HAS_DECOY" in plan.codes()
    with pytest.raises(TemplateValidationError) as exc_info:
        plan.raise_for_errors()
    msg = str(exc_info.value)
    assert "rev_" in msg and "2/4" in msg and "50.0%" in msg
    assert "next_step" in msg and "①" in msg and "②" in msg and "add_contam" in msg


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("steps", "edges", "should_block"),
    [
        ([{"step_id": "dd", "tool": "decoy-database"}], [], True),
        ([{"step_id": "sg", "tool": "sage", "params": {"generate_decoys": True}}], [], True),
        ([{"step_id": "sg", "tool": "sage", "params": {"generate_decoys": False}}], [], False),
        (
            [{"step_id": "fd", "tool": "topfd"}, {"step_id": "tp", "tool": "toppic", "params": {"decoy": True}}],
            [{"from": "fd", "to": "tp"}],
            True,
        ),
        (
            [{"step_id": "fd", "tool": "topfd"}, {"step_id": "tp", "tool": "toppic", "params": {"decoy": False}}],
            [{"from": "fd", "to": "tp"}],
            False,
        ),
        ([{"step_id": "mp", "tool": "mspathfindert", "params": {"tda": 1}}], [], True),
        ([{"step_id": "mp", "tool": "mspathfindert", "params": {"tda": 0}}], [], False),
    ],
)
async def test_decoy_generating_steps_block_or_allow_decoy_fasta(
    adapter: AgentAdapter, tmp_path: Path, steps: list[dict], edges: list[dict], should_block: bool
) -> None:
    raw, fasta = _inputs(tmp_path, ">P1\nMKV\n>rev_P1\nVKM\n")
    plan = await _run_plan(adapter, steps, edges, raw, fasta)
    if should_block:
        assert not plan.valid and "FASTA_HAS_DECOY" in plan.codes(), (steps, plan.errors)
    else:
        assert "FASTA_HAS_DECOY" not in plan.codes(), (steps, plan.errors)
        assert plan.valid, plan.errors


@pytest.mark.asyncio
async def test_target_only_fasta_and_no_adder_plan_behave_unchanged(adapter: AgentAdapter, tmp_path: Path) -> None:
    raw, target_fa = _inputs(tmp_path, ">P1\nMKVLAAG\n>P2\nMSTNPKP\n", name="target.fasta")
    for steps in (
        [{"step_id": "db", "tool": "philosopher-database"}],
        [{"step_id": "dd", "tool": "decoy-database"}],
        [{"step_id": "sg", "tool": "sage", "params": {"generate_decoys": True}}],
    ):
        plan = await _run_plan(adapter, steps, [], raw, target_fa)
        assert plan.valid and "FASTA_HAS_DECOY" not in plan.codes(), (steps, plan.errors)

    # No decoy-adding step: pre-decoyed FASTA is allowed without blocking.
    _, decoy_fa = _inputs(tmp_path, ">P1\nMKV\n>rev_P1\nVKM\n", name="decoy.fasta")
    no_adder = await _run_plan(
        adapter,
        [{"step_id": "s", "tool": "msfragger-closed", "params": {"database_path": decoy_fa}}],
        [], raw, decoy_fa,
    )
    assert no_adder.valid and "FASTA_HAS_DECOY" not in no_adder.codes(), no_adder.errors


@pytest.mark.asyncio
async def test_decoy_prefixes_DECOY_and_mixed_are_detected(adapter: AgentAdapter, tmp_path: Path) -> None:
    raw, fa_upper = _inputs(tmp_path, ">P1\nMKV\n>DECOY_P1\nVKM\n", name="upper.fasta")
    plan_upper = await _run_plan(adapter, [{"step_id": "db", "tool": "philosopher-database"}], [], raw, fa_upper)
    assert "FASTA_HAS_DECOY" in plan_upper.codes()
    assert "DECOY_" in plan_upper.errors[0]["message"] and "50.0%" in plan_upper.errors[0]["message"]

    _, fa_mix = _inputs(tmp_path, ">P1\nMKV\n>P2\nMSTN\n>rev_P1\nVKM\n>DECOY_P2\nNTSM\n", name="mix.fasta")
    plan_mix = await _run_plan(adapter, [{"step_id": "dd", "tool": "decoy-database"}], [], raw, fa_mix)
    assert "FASTA_HAS_DECOY" in plan_mix.codes()
    msg = plan_mix.errors[0]["message"]
    assert "rev_" in msg and "DECOY_" in msg and "2/4" in msg and "50.0%" in msg


@pytest.mark.asyncio
async def test_unreadable_fasta_does_not_block_and_warns_cannot_determine(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from topdown_agent.service import beneath_io

    raw, fa_perm = _inputs(tmp_path, ">P1\nMKV\n>rev_P1\nVKM\n", name="unreadable.fasta")
    real_open = beneath_io.open_file

    def deny_open(root, rel, *args, **kwargs):
        if Path(rel).name == Path(fa_perm).name:
            raise PermissionError("permission denied")
        return real_open(root, rel, *args, **kwargs)

    monkeypatch.setattr(beneath_io, "open_file", deny_open)
    plan = await _run_plan(adapter, [{"step_id": "db", "tool": "philosopher-database"}], [], raw, fa_perm)
    assert plan.valid, plan.errors
    assert any("无法判断是否含诱饵" in w["message"] for w in plan.warnings), plan.warnings

    _, fa_hdr = _inputs(tmp_path, b">P1\nMKV\n>P2_\xff\nMSTN\n", name="badhdr.fasta")
    plan_hdr = await _run_plan(adapter, [{"step_id": "db", "tool": "philosopher-database"}], [], raw, fa_hdr)
    assert plan_hdr.valid, plan_hdr.errors
    assert any("无法判断是否含诱饵" in w["message"] for w in plan_hdr.warnings), plan_hdr.warnings


@pytest.mark.asyncio
async def test_binary_fasta_still_blocked_as_invalid_with_decoy_adder(
    adapter: AgentAdapter, tmp_path: Path
) -> None:
    raw, fa_bin = _inputs(tmp_path, b"\x1f\x8b\x08\x00corrupt-gzip-bytes", name="badfmt.fasta")
    plan_bin = await _run_plan(adapter, [{"step_id": "db", "tool": "philosopher-database"}], [], raw, fa_bin)
    assert not plan_bin.valid and "FASTA_INVALID" in plan_bin.codes(), plan_bin.errors


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("steps", "edges", "overrides", "relative_fasta"),
    [
        ([{"step_id": "db", "tool": "philosopher-database"}], [], None, False),
        ([{"step_id": "sg", "tool": "sage"}], [], None, True),
        (
            [{"step_id": "fd", "tool": "topfd"}, {"step_id": "tp", "tool": "toppic", "params": {"decoy": False}}],
            [{"from": "fd", "to": "tp"}],
            {"tp": {"decoy": True}},
            False,
        ),
    ],
)
async def test_preflight_and_submit_block_fasta_has_decoy_identically(
    adapter: AgentAdapter,
    tmp_path: Path,
    steps: list[dict],
    edges: list[dict],
    overrides: dict | None,
    relative_fasta: bool,
) -> None:
    raw, fa_abs = _inputs(tmp_path, ">P1\nMKV\n>rev_P1\nVKM\n", name="preflight_decoy.fasta")
    fasta_arg = "preflight_decoy.fasta" if relative_fasta else fa_abs
    preview = await adapter.preview_dag_execution(
        steps, edges, thread_id=TID, fasta_path=fasta_arg, overrides=overrides,
    )
    submitted = await _run_plan(adapter, steps, edges, raw, fasta_arg, overrides=overrides)
    draft_errs = [e for e in preview["errors"] if e["code"] == "FASTA_HAS_DECOY"]
    sub_errs = [e for e in submitted.errors if e["code"] == "FASTA_HAS_DECOY"]
    assert not preview["valid"] and not submitted.valid
    assert len(draft_errs) == 1 and draft_errs == sub_errs
    assert draft_errs[0]["severity"] == "error" and draft_errs[0]["field"] == "fasta_path"


@pytest.mark.asyncio
async def test_preflight_inherits_tab_fasta_for_decoy_blocking(
    adapter: AgentAdapter, tmp_path: Path
) -> None:
    raw, fa = _inputs(tmp_path, ">P1\nMKV\n>DECOY_P1\nVKM\n", name="tab_decoy.fasta")
    doc = await adapter._jm._store.get_graph_doc(TID) or empty_doc()
    doc["tabs"].append({
        "tab_id": "tab-decoy", "panel": "bottom-up",
        "steps": [{"step_id": "dd", "tool": "decoy-database"}],
        "edges": [], "raw_paths": [raw], "fasta_path": fa,
    })
    await adapter._jm._store.save_graph_doc(TID, doc)
    preview = await adapter.preview_dag_execution([], [], thread_id=TID, tab_id="tab-decoy")
    submitted = await plan_run(
        adapter, RunRequest(thread_id=TID, steps=[], edges=[], tab_id="tab-decoy", by_user=True), submitting=True,
    )
    draft_errs = [e for e in preview["errors"] if e["code"] == "FASTA_HAS_DECOY"]
    sub_errs = [e for e in submitted.errors if e["code"] == "FASTA_HAS_DECOY"]
    assert not preview["valid"] and not submitted.valid
    assert len(draft_errs) == 1 and draft_errs == sub_errs


@pytest.mark.asyncio
async def test_preflight_allows_target_only_and_non_adder_steps(
    adapter: AgentAdapter, tmp_path: Path
) -> None:
    _, fa_target = _inputs(tmp_path, ">P1\nMKV\n", name="target_only.fasta")
    ok_target = await adapter.preview_dag_execution(
        [{"step_id": "db", "tool": "philosopher-database"}], [], thread_id=TID, fasta_path=fa_target,
    )
    assert ok_target["valid"] and ok_target["errors"] == []

    _, fa_decoy = _inputs(tmp_path, ">P1\nMKV\n>rev_P1\nVKM\n", name="no_adder.fasta")
    ok_no_adder = await adapter.preview_dag_execution(
        [{"step_id": "sg", "tool": "sage", "params": {"generate_decoys": False}}],
        [], thread_id=TID, fasta_path=fa_decoy,
    )
    assert ok_no_adder["valid"] and ok_no_adder["errors"] == []


@pytest.mark.asyncio
async def test_preflight_suppresses_non_decoy_fasta_findings_and_missing_workspace(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, fa_bin = _inputs(tmp_path, b"\x1f\x8b\x08\x00corrupt-gzip-bytes", name="draft_bin.fasta")
    ok_bin = await adapter.preview_dag_execution(
        [{"step_id": "db", "tool": "philosopher-database"}], [], thread_id=TID, fasta_path=fa_bin,
    )
    assert ok_bin["valid"] and ok_bin["errors"] == []

    _, fa_dup = _inputs(tmp_path, ">P1\nMKV\n>P1\nMSTN\n>rev_P1\nVKM\n", name="dup_decoy.fasta")
    dup_decoy = await adapter.preview_dag_execution(
        [{"step_id": "db", "tool": "philosopher-database"}], [], thread_id=TID, fasta_path=fa_dup,
    )
    assert not dup_decoy["valid"]
    assert [e["code"] for e in dup_decoy["errors"]] == ["FASTA_HAS_DECOY"]
    assert not any(w["code"] == "FASTA_DUPLICATE_ID" for w in dup_decoy["warnings"])

    from topdown_agent.service import beneath_io

    _, fa_perm = _inputs(tmp_path, ">P1\nMKV\n>rev_P1\nVKM\n", name="draft_perm.fasta")
    real_open = beneath_io.open_file
    monkeypatch.setattr(
        beneath_io, "open_file",
        lambda root, rel, *a, **kw: (_ for _ in ()).throw(PermissionError("denied"))
        if Path(rel).name == Path(fa_perm).name else real_open(root, rel, *a, **kw),
    )
    ok_perm = await adapter.preview_dag_execution(
        [{"step_id": "db", "tool": "philosopher-database"}], [], thread_id=TID, fasta_path=fa_perm,
    )
    assert ok_perm["valid"] and ok_perm["errors"] == []
    assert not any(w["code"] == "DECOY_CHECK_UNVERIFIED" for w in ok_perm["warnings"])

    ok_missing = await adapter.preview_dag_execution(
        [{"step_id": "db", "tool": "philosopher-database"}],
        [], thread_id=TID, fasta_path=str(tmp_path / "missing.fasta"),
    )
    assert ok_missing["valid"] and ok_missing["errors"] == []

    ok_no_ws = await adapter.preview_dag_execution(
        [{"step_id": "db", "tool": "philosopher-database"}], [], thread_id="", fasta_path=fa_perm,
    )
    assert ok_no_ws["valid"] and ok_no_ws["errors"] == []
