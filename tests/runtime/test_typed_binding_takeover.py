"""The 78 broken templates, and what typed binding does about them (C1 Task 2).

Every official template except `bottomup-lfq` feeds `philosopher-report` from
either `percolator-to-pepxml` (which writes `interact-*.pep.xml`) or
`ptmprophet` (`*.mod.pep.xml`). The by-name path filters a parent's products by
`supported_input_extensions` — a flat tuple of suffixes — and report's is
`(".pepXML", ".fas", ".fasta")`. `.pep.xml` does not end in `.pepxml`, so the
filter matched nothing and `_collect_input_paths` raised, failing the step at
submit time. 78 of the 79 reporting templates could not run to the end.
(Cycle-2 debt D7 has since added `.pep.xml` to that tuple, so the by-name path
no longer raises here — but it was typed binding that made these templates
runnable, and the last test below now pins the repaired fallback instead.)

Typed binding asks a different question: not "does this filename end in a
suffix I listed" but "does the producer's declared output type satisfy this
slot". `pepxml.interact` and `pepxml.mod` both satisfy report's `psms` slot, so
the file is found — and found in the right place, the nearest producer, so a
template with PTMProphet reports on the localized pepXML rather than the
pre-localization one.

The by-name path is pinned here too — it is what these templates used to hit,
and `_collect_input_paths` survives as the fallback for a tool whose spec
declares no typed slots at all. Nothing reaches it for a tool that does.
"""
from __future__ import annotations


import uuid
from pathlib import Path

import pytest
import pytest_asyncio
import yaml

from topdown_agent.runtime.dag_runner import (
    _collect_input_paths,
    _resolve_step,
    _staged_names,
    submit_workflow,
)
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import _utcnow
from topdown_agent.runtime.store import JobStore
from topdown_agent.service.binding import artifact_type
from topdown_agent.service.models import ToolResult
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.templates.loader import validate
from tests.helpers.state import make_job_store, seed_thread

OFFICIAL = Path(__file__).resolve().parents[2] / "templates" / "official"
MIGRATED = OFFICIAL / "migrated"

# (template, the step that feeds report, the artifact type report must accept)
CASES = [
    ("fp-basic-search", "to_pepxml", "pepxml.interact"),
    ("fp-chemprot-abpp-iadtb-diapasef", "localize", "pepxml.mod"),
    ("fp-dia-speclib-quant-diapasef", "to_pepxml", "pepxml.interact"),
]


def _template(template_id: str):
    return validate(yaml.safe_load((MIGRATED / f"{template_id}.yaml").read_text()))


def _simulated(template) -> dict[str, list[str]]:
    """Each step's products, one per declared output pattern (`*` → step id)."""
    return {
        s.step_id: [f"/sim/{s.step_id}/{o.pattern.replace('*', s.step_id)}"
                    for o in TOOL_SPECS[s.tool].outputs]
        for s in template.steps
    }


def _step(template, step_id: str):
    return next(s for s in template.steps if s.step_id == step_id)


@pytest.mark.parametrize("template_id,feeder,artifact", CASES)
def test_typed_binding_hands_report_the_pepxml_the_by_name_filter_could_not_see(
        template_id: str, feeder: str, artifact: str) -> None:
    template = _template(template_id)
    produced = _simulated(template)
    report = _step(template, "report")

    res = _resolve_step(
        template, report, produced, raw_files=["/w/run.d"],
        fasta_path="/w/target.fasta", annotation_path=None, specs=TOOL_SPECS,
    )

    psms = next(b for b in res.bindings if b["role"] == "psms")
    assert psms["source_step"] == feeder          # the NEAREST producer, not an ancestor
    assert [artifact_type(f, TOOL_SPECS[_step(template, feeder).tool].outputs)
            for f in psms["files"]] == [artifact]
    # and the decoy library still arrives, across the branch, as an input file
    assert any(f.endswith(".fas") for f in res.input_files), res.input_files
    assert res.missing == []


@pytest.mark.parametrize("template_id,feeder,artifact", CASES)
def test_the_by_name_fallback_reaches_the_same_pepxml_once_the_suffix_is_declared(
        template_id: str, feeder: str, artifact: str) -> None:
    """This asserted `pytest.raises("produced no supported input")` until
    cycle-2 debt D7: report declared `.pepXML` but reads `interact-*.pep.xml`,
    and the filter is a plain `endswith`, so the by-name path threw away the
    only input the step has. D7 added the suffix the tool genuinely reads, and
    on these three templates the repaired fallback lands on exactly what typed
    binding picks.

    Typed binding is still the rule in force and still the better one — it
    knows the nearest producer and that one artifact type refines another,
    neither of which a suffix list can express. What this pins is narrower:
    the declared suffix list must not lie about what the tool can read.
    """
    del artifact
    template = _template(template_id)
    report = _step(template, "report")
    produced = _simulated(template)

    by_name = _collect_input_paths(
        report, list(template.edges), produced,
        raw_files=["/w/run.d"], fasta_path="/w/target.fasta",
        spec=TOOL_SPECS["philosopher-report"],
    )
    assert any(f.endswith(".pep.xml") for f in by_name), by_name

    typed = _resolve_step(
        template, report, produced, raw_files=["/w/run.d"],
        fasta_path="/w/target.fasta", annotation_path=None, specs=TOOL_SPECS,
    )
    assert by_name == typed.input_files


# ── stage_as: the feature table is renamed after the spectra file ───────────


def test_the_feature_table_is_staged_under_the_spectra_files_stem() -> None:
    """TopPIC reads its feature table from beside the msalign, named after it.

    A3 declared `stage_as: "{stem:spectra}.feature"` on the slot and nothing
    consumed it, so the file went in under its own name and TopPIC looked for a
    sibling that was not there.
    """
    template = validate(yaml.safe_load((OFFICIAL / "topdown-topfd.yaml").read_text()))
    produced = {
        "convert": ["/o/convert/sample.mzML"],
        "deconv": ["/o/deconv/sample_ms2.msalign", "/o/deconv/sample_ms2.feature"],
    }
    res = _resolve_step(
        template, _step(template, "search"), produced, raw_files=["/d/sample.raw"],
        fasta_path="/d/db.fasta", annotation_path=None, specs=TOOL_SPECS,
    )
    assert _staged_names(res, TOOL_SPECS["toppic"]) == {
        "/o/deconv/sample_ms2.feature": "sample_ms2.feature"}


def test_a_slot_without_stage_as_is_never_renamed() -> None:
    """Only the declaring slot is touched — the msalign and FASTA go in as-is."""
    template = validate(yaml.safe_load((OFFICIAL / "topdown-topfd.yaml").read_text()))
    res = _resolve_step(
        template, _step(template, "search"),
        {"deconv": ["/o/deconv/sample_ms2.msalign"]}, raw_files=["/d/sample.raw"],
        fasta_path="/d/db.fasta", annotation_path=None, specs=TOOL_SPECS,
    )
    assert _staged_names(res, TOOL_SPECS["toppic"]) == {}


# ── end to end: the same template actually runs (typed) / dies (legacy) ──────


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
    """Writes what the tool declares it writes, named after its first input."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    async def submit(self, tool, input_specs, output_dir, params=None, **kwargs):
        self.calls.append((tool, [Path(s.path).name for s in input_specs]))
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        stem = Path(input_specs[0].path).stem if input_specs else "run"
        files = []
        for decl in TOOL_SPECS[tool].outputs:
            p = out / decl.pattern.replace("*", stem)
            p.parent.mkdir(parents=True, exist_ok=True)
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


async def _run(tmp_path: Path, store: JobStore):
    await seed_thread(store, "t")
    svc = _Svc()
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    data = tmp_path / "data"
    data.mkdir(parents=True, exist_ok=True)
    (data / "sample.mzML").write_text("<mzML/>")
    (data / "db.fasta").write_text(">p\nPEPTIDE\n")
    ref = await submit_workflow(
        jm, template=_template("fp-basic-search"),
        raw_files=[str(data / "sample.mzML")], fasta_path=str(data / "db.fasta"),
        output_root=tmp_path / "out", thread_id="t",
    )
    return ref, svc


@pytest.mark.asyncio
async def test_a_migrated_template_runs_to_the_end_under_typed_binding(
        tmp_path: Path, store: JobStore) -> None:
    ref, svc = await _run(tmp_path, store)
    assert ref.ok, [(s.step_id, s.status, s.error) for s in ref.steps]
    report = next(c for c in svc.calls if c[0] == "philosopher-report")
    assert any(n.endswith(".pep.xml") for n in report[1]), report
    assert any(n.endswith(".fas") for n in report[1]), report


