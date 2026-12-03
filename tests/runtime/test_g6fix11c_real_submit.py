"""The real service stages each sample's declared workflow inputs."""
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from tests.runtime.test_g6fix11c_mixed_inputs import graph, mixed_spec, paths  # noqa: F401 -- fixtures by name
from tests.runtime.test_p3_b1a_real_shard_submit import TH, store  # noqa: F401 -- fixtures by name
from topdown_agent.runtime.dag_runner import submit_workflow
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.samples import SampleSet
from topdown_agent.service import service as service_mod
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS, OutputDecl

RECORD_INPUTS = r"""
import json, pathlib, sys

out = pathlib.Path(sys.argv[1])
inputs = [pathlib.Path(arg) for arg in sys.argv[2:]]
(out / 'received.json').write_text(json.dumps({p.name: p.read_text() for p in inputs}))
"""


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["auto", "samples"])
async def test_real_process_receives_its_sample_and_shared_fasta(
        mixed_spec, mode, tmp_path, store, monkeypatch):
    def build_command(params, inputs, output_root):
        return [sys.executable, "-c", RECORD_INPUTS, str(output_root),
                *(str(getattr(item, "path", item)) for item in inputs)]

    spec = replace(mixed_spec, origin="builtin", build_command=build_command,
                   hooks={**mixed_spec.hooks, "validate_inputs": lambda *_: None}, copy_reason="writes_beside_inputs",
                   expected_output_patterns=("received.json",),
                   outputs=(OutputDecl("received.json", "file", required=True),), facts={})
    monkeypatch.setitem(TOOL_SPECS, "sage", spec)
    monkeypatch.setitem(service_mod.TOOL_SPECS, "sage", spec)
    a, b, ap, bp, fasta = paths(tmp_path, "A.mzML", "B.mzML", "A.pep.xml",
                                "B.pep.xml", "shared.fasta")
    samples = (None if mode == "auto" else
               SampleSet.build(["A", "B"], [a, b], manifest_id="m", version=1))
    service = ToolService(ToolServiceConfig(binaries={
        "sage": ToolBinaryConfig(binary=sys.executable, launcher="", version=None)}))
    manager = JobManager(service=service, workspace_root=tmp_path, store=store,
                         lineage_store=LineageStore())
    out = tmp_path / "output"
    out.mkdir()
    result = await submit_workflow(manager, template=graph(samples=mode == "samples"),
                                   raw_files=[a, b, ap, bp], fasta_path=fasta,
                                   samples=samples, output_root=out, thread_id=TH)
    assert result.ok, [(step.step_id, step.status, step.error) for step in result.steps]
    runs = {step.step_id: step for step in result.steps}
    assert set(runs) == {"read[A]", "read[B]"}, runs
    for label, spectrum, companion in (("A", a, ap), ("B", b, bp)):
        step = runs[f"read[{label}]"]
        node = await store.get_node(step.node_id)
        assert {item.path for item in node.inputs} == {spectrum, companion, fasta}
        output = next(Path(p) for p in step.output_files if p.endswith("received.json"))
        received = json.loads(output.read_text())
        assert received == {Path(p).name: Path(p).read_text() for p in (spectrum, companion, fasta)}
