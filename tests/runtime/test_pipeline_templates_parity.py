"""The three top-down chains, now that the templates ARE the chains (design §9.3).

`JobManager.submit_pipeline` (topfd / flashdeconv) and `submit_ic_pipeline`
wrote these three chains out step by step in Python. They are
`templates/official/topdown-{topfd,flashdeconv,informed}.yaml` run through
`dag_runner.submit_workflow` now, and the hardcoded pair is deleted.

Before deleting them this file compared the two paths directly and they agreed
step for step on all three chains. The expectations below are exactly what that
comparison recorded, so the templates stay pinned to the behaviour they
inherited rather than to whatever they happen to do next:

    (tool, the probe params that step received, [(input file name, staged_as)])

One probe value per tool, so a param routed to the wrong step shows up. Path
prefixes are not compared (the pipeline wrote <out>/<tool>/, a template writes
<out>/<template>__<id>/<step>/); file NAMES are, because which artifact each
step is handed is the whole question.

Three things here were gaps B3 pinned as strict xfails, all closed by C1:
binding reaches past MSPathFinderT's parent to pbfgen for the .pbf (Task 2),
TopPIC's feature table is staged under the msalign's stem (Task 3), and a root
step hangs under a DATASET node (Task 4).
"""
from __future__ import annotations


import uuid
from pathlib import Path

import pytest
import pytest_asyncio
import yaml

from topdown_agent.runtime.dag_runner import submit_workflow
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import _utcnow
from topdown_agent.runtime.store import JobStore
from topdown_agent.service.models import ToolResult
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.templates.loader import validate
from tests.helpers.state import make_job_store, seed_thread

TEMPLATES = Path(__file__).resolve().parents[2] / "templates" / "official"

# What each fake tool writes, named after its first input's stem.
OUTPUTS = {
    "msconvert": ["{stem}.mzML"],
    "topfd": ["{stem}_ms1.msalign", "{stem}_ms2.msalign", "{stem}_ms1.feature",
              "{stem}_ms2.feature", "{stem}_feature.xml"],
    "flashdeconv": ["{stem}.tsv", "{stem}_ms1.msalign", "{stem}_ms2.msalign",
                    "{stem}_ms1.feature", "{stem}_ms2.feature"],
    "toppic": ["{stem}_toppic_prsm.tsv", "{stem}_toppic_proteoform.tsv"],
    "pbfgen": ["{stem}.pbf"],
    "promex": ["{stem}.ms1ft", "{stem}.csv"],
    "mspathfindert": ["{stem}_IcTarget.tsv", "{stem}_IcTda.tsv"],
}
# One probe value per tool, so a param routed to the wrong step shows up.
PROBE = {tool: {f"probe_{tool}": 1} for tool in OUTPUTS}

# What the hardcoded pipelines did, recorded from them before they were deleted.
TOPPIC_INPUTS = [("sample_ms2.msalign", None), ("db.fasta", None),
                 ("sample_ms2.feature", "sample_ms2.feature")]
EXPECTED = {
    "topfd": [
        ("msconvert", ["probe_msconvert"], [("sample.raw", None)]),
        ("topfd", ["probe_topfd"], [("sample.mzML", None)]),
        ("toppic", ["probe_toppic"], TOPPIC_INPUTS),
    ],
    "flashdeconv": [
        ("msconvert", ["probe_msconvert"], [("sample.raw", None)]),
        ("flashdeconv", ["probe_flashdeconv"], [("sample.mzML", None)]),
        ("toppic", ["probe_toppic"], TOPPIC_INPUTS),
    ],
    "informed": [
        ("pbfgen", ["probe_pbfgen"], [("sample.raw", None)]),
        ("promex", ["probe_promex"], [("sample.pbf", None)]),
        ("mspathfindert", ["probe_mspathfindert"],
         [("sample.pbf", None), ("db.fasta", None), ("sample.ms1ft", None)]),
    ],
}
HEADS = {"topfd": "msconvert", "flashdeconv": "msconvert", "informed": "pbfgen"}


class _Handle:
    def __init__(self, result: ToolResult) -> None:
        self._result = result
        self.run_id = result.run_id
        self.log_file: str | None = None

    @property
    def done(self) -> bool:
        return True

    @property
    def status(self) -> str:
        return self._result.status

    def cancel(self) -> bool:
        return False

    async def wait(self, timeout: float | None = None) -> ToolResult:
        return self._result

    def get_progress(self) -> None:
        return None

    @property
    def result(self) -> ToolResult:
        return self._result


class _Svc:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    async def submit(self, tool, input_specs, output_dir, params=None, **kwargs):
        defaults = {n: pd.default for n, pd in TOOL_SPECS[tool].param_defs.items()
                    if pd.default is not None}
        self.calls.append((tool, {**defaults, **(params or {})},
                           [(Path(s.path).name, s.staged_as) for s in input_specs]))
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        stem = Path(input_specs[0].path).stem
        files = []
        for pat in OUTPUTS[tool]:
            p = out / pat.format(stem=stem)
            p.write_text("x\n")
            files.append(str(p))
        now = _utcnow()
        return _Handle(ToolResult(
            tool=tool, run_id=uuid.uuid4().hex, status="completed",
            output_dir=str(output_dir), output_files=tuple(files), params_used={},
            exit_code=0, started_at=now, finished_at=now, duration_seconds=0.1,
        ))


@pytest_asyncio.fixture
async def store(tmp_path: Path):
    s = await make_job_store(tmp_path)
    yield s
    await s.close()


def _template(template_id: str):
    return validate(yaml.safe_load((TEMPLATES / f"{template_id}.yaml").read_text()))


def _inputs(tmp_path: Path) -> tuple[str, str]:
    d = tmp_path / "data"
    d.mkdir(parents=True)
    (d / "sample.raw").write_text("raw\n")
    (d / "db.fasta").write_text(">p\nPEPTIDE\n")
    return str(d / "sample.raw"), str(d / "db.fasta")


async def _run(tmp_path: Path, store: JobStore, chain: str):
    await seed_thread(store, "t")
    svc = _Svc()
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    raw, fasta = _inputs(tmp_path)
    if chain == "informed":
        overrides = {"pbf": PROBE["pbfgen"], "features": PROBE["promex"],
                     "search": PROBE["mspathfindert"]}
    else:
        overrides = {"convert": PROBE["msconvert"], "deconv": PROBE[chain],
                     "search": PROBE["toppic"]}
    ref = await submit_workflow(
        jm, template=_template(f"topdown-{chain}"), raw_files=[raw],
        fasta_path=fasta, output_root=tmp_path / "tpl", overrides=overrides,
        thread_id="t")
    return ref, svc


def _shape(calls):
    return [(tool, sorted(k for k in params if k.startswith("probe_")), inputs)
            for tool, params, inputs in calls]


@pytest.mark.asyncio
@pytest.mark.parametrize("chain", ["topfd", "flashdeconv", "informed"])
async def test_the_template_submits_the_tools_params_and_files_the_pipeline_did(
        tmp_path, store, chain):
    ref, svc = await _run(tmp_path, store, chain)
    assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
    assert _shape(svc.calls) == EXPECTED[chain]


@pytest.mark.asyncio
@pytest.mark.parametrize("chain", ["topfd", "flashdeconv"])
async def test_the_feature_table_is_staged_under_the_msalign_stem(tmp_path, store, chain):
    """TopPIC looks for the feature table beside the msalign, named after it."""
    _ref, svc = await _run(tmp_path, store, chain)
    toppic = next(c for c in svc.calls if c[0] == "toppic")
    assert ("sample_ms2.feature", "sample_ms2.feature") in toppic[2]


@pytest.mark.asyncio
async def test_the_templates_declared_params_reach_the_tool(tmp_path, store):
    """FLASHDeconv's *.feature has 16 columns where TopFD's has 17, so the
    template turns the hand-off off — the branch submit_pipeline did in code."""
    _ref, svc = await _run(tmp_path, store, "flashdeconv")
    assert next(c for c in svc.calls if c[0] == "msconvert")[1]["output_format"] == "mzML"
    assert next(c for c in svc.calls if c[0] == "toppic")[1]["no_topfd_feature"] is True


async def _head_parent(store: JobStore) -> list[tuple[str, str | None]]:
    """(head tool, "DATASET" when its parent is a DATASET node, else None)."""
    nodes = await store.list_recent_nodes()
    out = []
    for h in (n for n in nodes if n.tool in ("msconvert", "pbfgen")):
        parent = await store.get_node(h.parent_node_id) if h.parent_node_id else None
        out.append((h.tool, "DATASET" if parent is not None and parent.status == "DATASET"
                    else None))
    return out


@pytest.mark.asyncio
@pytest.mark.parametrize("chain", ["topfd", "informed"])
async def test_the_template_hangs_its_first_step_under_the_dataset_node(
        tmp_path, store, chain):
    """dataset → msconvert → …: without the DATASET node the frontend's
    groupTreesByDataset has no header (what submit_pipeline's Step 0 did)."""
    await _run(tmp_path, store, chain)
    assert await _head_parent(store) == [(HEADS[chain], "DATASET")]
