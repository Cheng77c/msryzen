"""Grouped report ownership through automatic reuse, aliases, and recovery.

The initial eight cases are the independent rc.20 review reproductions.
"""

import json
from pathlib import Path

import pytest

from tests.runtime.test_dag_runner import _Edge, _Step, _Template
from tests.runtime.test_samples_pairing import FASTA, INTERACT, TH, Rig, _files, store
from topdown_agent.runtime.dag_runner import submit_workflow
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.samples import SampleSet, group_runs_by_experiments
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS


async def _run(tmp_path, store, template, samples, raws, **kw):
    cfg = ToolServiceConfig(
        binaries={
            t: ToolBinaryConfig(binary="/bin/true", launcher="")
            for t in (
                "msfragger-closed",
                "peptideprophet",
                "philosopher-report",
                "ionquant",
                "percolator",
            )
        }
    )
    manager = JobManager(
        service=ToolService(cfg),
        workspace_root=tmp_path,
        store=store,
        lineage_store=LineageStore(),
    )
    fasta = tmp_path / "db.fasta"
    if not fasta.exists():
        fasta.write_text(FASTA)
    return await submit_workflow(
        manager,
        template=template,
        samples=samples,
        raw_files=raws,
        fasta_path=str(fasta),
        output_root=tmp_path / "out",
        **kw, thread_id=TH,
    )


def setup_case(
    tmp_path,
    monkeypatch,
    *,
    duplicate=False,
    pooled=False,
    keys=("A1", "A10"),
    sharded_search=False,
):
    rig = Rig(tmp_path, monkeypatch, pep_style="plain")
    monkeypatch.setitem(
        TOOL_SPECS,
        "peptideprophet",
        rig._stub(
            TOOL_SPECS["peptideprophet"],
            "peptideprophet",
            lambda inputs, out: [
                ("write", f"interact-{Path(p).stem}.pep.xml", INTERACT)
                for p in inputs
                if str(p).endswith(".pepXML")
            ],
        ),
    )

    def report(inputs, out):
        groups = group_runs_by_experiments(
            [Path(p) for p in inputs if str(p).endswith(".pep.xml")],
            ["pooled=*"] if pooled else ["*"],
        )
        for group in groups:
            (out / group).mkdir(exist_ok=True)
        return [("write", f"{group}/psm.tsv", group) for group in groups]

    monkeypatch.setitem(
        TOOL_SPECS,
        "philosopher-report",
        rig._stub(TOOL_SPECS["philosopher-report"], "philosopher-report", report),
    )
    monkeypatch.setitem(
        TOOL_SPECS,
        "ionquant",
        rig._stub(
            TOOL_SPECS["ionquant"],
            "ionquant",
            lambda inputs, out: [("write", "ion.tsv", "ions")],
        ),
    )
    files = _files(tmp_path, {"A1.mzML": "a", "A10.mzML": "b"})
    samples = SampleSet.build(keys, files.values())
    steps = [
        _Step(
            "search", "msfragger-closed", map_over="samples" if sharded_search else None
        ),
        _Step("validate", "peptideprophet", {"combine": False}),
    ]
    edges = [_Edge("search", "validate")]
    if duplicate:
        steps.append(
            _Step(
                "report0",
                "philosopher-report",
                {"experiments": ["pooled=*"] if pooled else ["*"]},
            )
        )
        edges.append(_Edge("validate", "report0"))
    steps += [
        _Step(
            "report1",
            "philosopher-report",
            {"experiments": ["pooled=*"] if pooled else ["*"]},
        ),
        _Step("quant", "ionquant", map_over="samples"),
    ]
    edges += [_Edge("validate", "report1"), _Edge("report1", "quant")]
    return (
        rig,
        samples,
        list(files.values()),
        _Template(id="review-report", steps=steps, edges=edges),
    )


def summary(ref):
    return [
        {"step": s.step_id, "status": s.status, "reused": s.reused, "error": s.error}
        for s in ref.steps
    ]


def own_tables(rig):
    return {
        Path(raw).stem: [
            Path(p).parent.name for p in c["sources"] if p.endswith("psm.tsv")
        ]
        for c in rig.of("ionquant")
        for raw in c["sources"]
        if raw.endswith(".mzML")
    }


@pytest.mark.parametrize("reuse", [False, True])
async def test_duplicate_report_keeps_owners(tmp_path, store, monkeypatch, reuse):
    rig, samples, raws, template = setup_case(tmp_path, monkeypatch, duplicate=True)
    ref = await _run(tmp_path, store, template, samples, raws, reuse=reuse)
    print("DUPLICATE", reuse, json.dumps(summary(ref)), own_tables(rig))
    assert ref.ok, summary(ref)
    assert next(s for s in ref.steps if s.step_id == "report1").reused is reuse
    assert own_tables(rig) == {"A1": ["A1"], "A10": ["A10"]}


@pytest.mark.parametrize("reuse", [False, True])
async def test_duplicate_pooled_report_is_refused(tmp_path, store, monkeypatch, reuse):
    rig, samples, raws, template = setup_case(
        tmp_path, monkeypatch, duplicate=True, pooled=True
    )
    ref = await _run(tmp_path, store, template, samples, raws, reuse=reuse)
    print("POOLED", json.dumps(summary(ref)), own_tables(rig))
    quant = [s for s in ref.steps if s.tool == "ionquant"]
    assert len(quant) == 2
    assert not ref.ok and all(
        s.status == "SUBMIT_FAILED"
        and not s.node_id
        and "PAIRING_AMBIGUOUS" in (s.error or "")
        for s in quant
    )
    assert not rig.of("ionquant")


async def test_pinned_report_alias_keeps_owners(tmp_path, store, monkeypatch):
    rig, samples, raws, template = setup_case(tmp_path, monkeypatch, duplicate=True)
    first = await _run(tmp_path, store, template, samples, raws)
    by = {s.step_id: s for s in first.steps}
    alias = await store.get_node(by["report1"].node_id)
    print("ALIAS", alias.output_dir, alias.metadata.get("reused_output_dir"))
    assert alias.output_dir is None and alias.metadata.get("reused_output_dir")
    reused = {
        sid: {
            "node_id": by[sid].node_id,
            "output_files": by[sid].output_files,
            "source": "pinned",
        }
        for sid in ("search", "validate", "report1")
    }
    rig.calls.clear()
    second = await _run(tmp_path, store, template, samples, raws, reused=reused)
    assert second.ok, summary(second)
    assert own_tables(rig) == {"A1": ["A1"], "A10": ["A10"]}


@pytest.mark.parametrize("keys", [("A1", "A10"), ("N07", "N08")])
@pytest.mark.parametrize("pooled", [False, True])
@pytest.mark.parametrize("sharded_search", [False, True])
async def test_real_exclusion_seed_reaches_healthy_downstream(
    tmp_path, store, monkeypatch, keys, pooled, sharded_search
):
    from topdown_agent.runtime import decision
    from topdown_agent.runtime.decision_seed import load_seed

    rig, samples, raws, base = setup_case(
        tmp_path, monkeypatch, keys=keys, pooled=pooled, sharded_search=sharded_search
    )

    def rescore(inputs, out):
        if any(Path(p).name == "A1.pin" for p in inputs):
            raise ValueError("review fixture: A1 cannot be rescored")
        return rig._rescore(inputs, out)

    monkeypatch.setitem(
        TOOL_SPECS,
        "percolator",
        rig._stub(TOOL_SPECS["percolator"], "percolator", rescore),
    )
    template = _Template(
        id="review-exclusion",
        steps=base.steps[:-1]
        + [
            _Step("check", "percolator", map_over="samples"),
            _Step("gather", "msfragger-closed"),
            _Step("done", "percolator", map_over="samples"),
            _Step("quant", "ionquant", map_over="samples"),
        ],
        edges=base.edges[:-1]
        + [
            _Edge("validate" if pooled else "report1", "check"),
            _Edge("check", "gather"),
            _Edge("gather", "done"),
            _Edge("report1", "quant"),
            _Edge("gather", "quant"),
        ]
        + ([_Edge("report1", "gather")] if pooled else []),
    )
    first = await _run(
        tmp_path, store, template, samples, raws, job_group_id="review-exclude"
    )
    offer = decision.needs_decision(
        statuses=[s.status for s in first.steps],
        shard_failures=first.shard_failures,
        other_failures=first.other_failures,
        sharded_ok=first.sharded_ok,
        skipped_steps=first.skipped_for_partial,
    )
    print("FIRST", json.dumps(summary(first)), "OFFER", offer)
    assert offer and "exclude_and_continue" in offer["options"]
    healthy = next(s for s in first.steps if s.step_id == f"check[{keys[1]}]")
    assert healthy.status == "COMPLETED"
    assert [f["sample_key"] for f in offer["failed"]] == [keys[0]]
    manifest = json.loads((Path(first.output_dir) / ".run/run.json").read_text())
    seed = await load_seed(
        store,
        "review-exclude",
        offer,
        action="exclude_and_continue",
        excluded=[keys[0]],
        pass_no=2,
        manifest=manifest,
    )
    assert seed.seeds["check"]["shards"][keys[1]]["node_id"] == healthy.node_id
    rig.calls.clear()
    second = await _run(
        tmp_path,
        store,
        template,
        samples,
        raws,
        resume=seed,
        job_group_id="review-exclude",
    )
    print("SECOND", json.dumps(summary(second)))
    if pooled:
        blocked = [s for s in second.steps if s.tool in ("percolator", "ionquant")]
        assert len(blocked) == 2
        assert all(
            s.status == "SUBMIT_FAILED"
            and not s.node_id
            and "PAIRING_AMBIGUOUS" in (s.error or "")
            for s in blocked
        )
        assert not rig.of("percolator") and not rig.of("ionquant")
        return
    assert second.ok, summary(second)
    assert (
        next(s for s in second.steps if s.step_id == f"done[{keys[1]}]").status
        == "COMPLETED"
    )
    assert len(rig.of("percolator")) == 1
    assert [
        Path(p).name for p in rig.of("percolator")[0]["paths"] if p.endswith(".pin")
    ] == ["A10.pin"]
    assert [
        Path(p).parent.name
        for c in rig.calls
        for p in c["sources"]
        if p.endswith("psm.tsv")
    ] == ["A10"]
    assert own_tables(rig) == {"A10": ["A10"]}


@pytest.mark.parametrize("duplicate", [False, True])
async def test_without_manifest_keeps_original_behavior(
    tmp_path, store, monkeypatch, duplicate
):
    import dataclasses
    import re

    from topdown_agent.runtime import samples as sample_mod

    rig, samples, raws, template = setup_case(
        tmp_path, monkeypatch, duplicate=duplicate
    )
    template = dataclasses.replace(
        template, steps=[dataclasses.replace(s, map_over=None) for s in template.steps]
    )

    def unexpected(*a, **kw):
        raise AssertionError("no-manifest run entered report owner branch")

    if hasattr(sample_mod, "report_table_owners"):
        monkeypatch.setattr(sample_mod, "report_table_owners", unexpected)
    ref = await _run(tmp_path, store, template, None, raws)
    assert ref.ok, summary(ref)
    normalize = lambda s: re.sub(
        r"review-report__[0-9a-f]+",
        "review-report__RUN",
        str(s).replace(str(tmp_path), "<TMP>"),
    )
    snap = {
        "duplicate": duplicate,
        "steps": summary(ref),
        "calls": [
            {"tool": c["tool"], "paths": [normalize(p) for p in c["paths"]]}
            for c in rig.calls
        ],
        "products": {
            s.step_id: [normalize(p) for p in s.output_files] for s in ref.steps
        },
    }
    (tmp_path / f"no-manifest-{duplicate}.json").write_text(
        json.dumps(snap, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    )
