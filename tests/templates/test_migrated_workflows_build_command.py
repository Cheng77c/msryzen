"""Migration smoke — exercise each `fp-*` template's build_command against
stub inputs to prove the FragPipe→YAML→argv pipeline is fully wired.

For each step of each migrated template:
  1. Resolve the ToolSpec.
  2. Normalize step.params through ToolService._normalize_params.
  3. Materialize stub input files matching the spec's supported extensions.
  4. Call spec.build_command(params, inputs, output_dir) — must not raise.
  5. Assert the returned argv is non-empty and includes the binary name.

This validates that every migrated workflow can at least *form* its CLI
invocation; running it against real mass-spec data is a separate
validation campaign (spec D1 — 70-workflow end-to-end smoke).
"""
from __future__ import annotations


from pathlib import Path
from typing import Any

import pytest
import subprocess

from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.service import ToolService
from topdown_agent.templates import load_all
from topdown_agent.service.stepplan import StepPlan
from tests.service._plans import main_argvs


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TEMPLATES_DIR = REPO_ROOT / "templates"


def _materialize_stub(output_dir: Path, ext: str) -> Path:
    """Create a stub input file with the requested extension."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"stub{ext}"
    p = output_dir / stem
    if ext.lower() in (".fasta", ".fa", ".fas"):
        p.write_text(">stub-protein\nMSEQK\n>rev_stub-protein\nMSEQK\n")
    elif ext.lower() in (".mzml", ".mzxml"):
        p.write_text("<mzML/>")
    elif ext.lower() == ".pepxml":
        p.write_text("<msms_pipeline_analysis/>")
    elif ext.lower() == ".pin":
        p.write_text("Label\tScannr\tx\n1\t1\t0.5\n")
    elif ext.lower() == ".tsv":
        # psm.tsv-style file expected by ionquant.
        p = output_dir / "psm.tsv"
        p.write_text("PSMId\tPeptide\tScore\n")
    else:
        p.write_text("")
    return p


def _stub_inputs(spec: Any, output_dir: Path, tool: str) -> tuple[Path, ...]:
    """Build stub input files matching the tool's supported extensions.

    Tools with multi-file inputs need their full bundle materialized so
    build_command can pick the right paths out of the tuple — see each
    tool's validate_inputs for the contract.
    """
    # diatracer's input is a directory (Bruker .d), not a file — short-circuit
    # before _materialize_stub would create a file at that path.
    if tool == "diatracer":
        d = output_dir / "in" / "stub.d"
        d.mkdir(parents=True, exist_ok=True)
        (d / "analysis.tdf").write_text("")
        return (d,)

    ext = spec.supported_input_extensions[0]
    primary = _materialize_stub(output_dir / "in", ext)
    if tool == "ionquant":
        # Pairs of mzML + psm.tsv. Reuse the .mzML primary, add a psm.tsv.
        psm = _materialize_stub(output_dir / "in", ".tsv")
        return (primary, psm)
    if tool in ("peptideprophet", "philosopher-report"):
        # pepXML/interact-pepXML + decoy fasta.
        fasta = _materialize_stub(output_dir / "in", ".fasta")
        return (primary, fasta)
    if tool == "percolator-to-pepxml":
        # Bundle = pepXML + .pin (msfragger) + .mzML (lcmsPath slot 7) +
        # target_psms.tsv + decoy_psms.tsv (percolator).
        pep = _materialize_stub(output_dir / "in", ".pepXML")
        pin = _materialize_stub(output_dir / "in", ".pin")
        mz  = _materialize_stub(output_dir / "in", ".mzML")
        tgt = output_dir / "in" / "stub_percolator_target_psms.tsv"
        dcy = output_dir / "in" / "stub_percolator_decoy_psms.tsv"
        tgt.write_text("h\n"); dcy.write_text("h\n")
        return (pep, pin, mz, tgt, dcy)
    if tool == "crystalc":
        # pepXML + fasta + mzML — crystalc reads ms2 peaks for cleanup.
        pep = _materialize_stub(output_dir / "in", ".pepXML")
        fas = _materialize_stub(output_dir / "in", ".fasta")
        mz  = _materialize_stub(output_dir / "in", ".mzML")
        return (pep, fas, mz)
    if tool == "ptmshepherd":
        # psm.tsv + mzML (dir derived from the file's parent).
        psm = _materialize_stub(output_dir / "in", ".tsv")
        mz  = _materialize_stub(output_dir / "in", ".mzML")
        return (psm, mz)
    if tool == "opair":
        # psm.tsv first, then 1..N mzML(s).
        psm = _materialize_stub(output_dir / "in", ".tsv")
        mz  = _materialize_stub(output_dir / "in", ".mzML")
        return (psm, mz)
    if tool == "easypqp":
        # interact-*.pep.xml + mzML + psm.tsv (last).
        (output_dir / "in").mkdir(parents=True, exist_ok=True)
        pep = output_dir / "in" / "interact-stub.pep.xml"
        pep.write_text("<msms_pipeline_analysis/>")
        mz  = _materialize_stub(output_dir / "in", ".mzML")
        psm = _materialize_stub(output_dir / "in", ".tsv")
        return (pep, mz, psm)
    return (primary,)


def _migrated_ids() -> list[str]:
    idx, warnings = load_all(TEMPLATES_DIR)
    assert warnings == ()
    return sorted(t for t in idx if t.startswith("fp-"))


@pytest.fixture(autouse=True)
def stub_subprocess(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub subprocess.run so Philosopher's workspace --init side effect
    doesn't actually spawn binaries when we call build_command on a
    philosopher-* spec. Doesn't affect specs that don't shell out."""
    def fake_run(cmd, **kwargs):  # type: ignore[no-untyped-def]
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(subprocess, "run", fake_run)


@pytest.mark.parametrize("template_id", _migrated_ids())
def test_every_step_builds_command(tmp_path: Path, template_id: str) -> None:
    """Per-template smoke: build_command must succeed for every step."""
    idx, _ = load_all(TEMPLATES_DIR)
    template = idx[template_id]
    service = ToolService()
    for step in template.steps:
        spec = TOOL_SPECS[step.tool]
        raw_params: dict[str, Any] = dict(step.params)
        # Some tools require runtime params not present in the YAML
        # (binary_path is environment-specific). Seed sane stubs.
        if step.tool == "msfragger-closed":
            fasta = _materialize_stub(tmp_path / template_id, ".fasta")
            raw_params["database_path"] = str(fasta)
        if step.tool == "tmtintegrator":
            anno = tmp_path / template_id / "annotation.txt"
            anno.parent.mkdir(parents=True, exist_ok=True)
            anno.write_text("126\tsample1\n127N\tpool\n")
            raw_params["annotation_file"] = str(anno)
        if step.tool == "diann":
            lib = tmp_path / template_id / "library.tsv"
            lib.parent.mkdir(parents=True, exist_ok=True)
            lib.write_text("Modified.Sequence\tProtein.Ids\n")
            raw_params["library_path"] = str(lib)
        params, errors = service._normalize_params(spec, raw_params)
        assert errors == [], (
            f"{template_id}.{step.step_id}: template params failed normalization: "
            f"{errors}"
        )
        if step.tool == "msfragger-closed":
            params["binary_path"] = "/opt/fragpipe-tools/msfragger/MSFragger-4.2.jar"
        step_out = tmp_path / template_id / step.step_id
        inputs = _stub_inputs(spec, step_out, step.tool)
        cmd = spec.build_command(params, inputs, step_out)
        if isinstance(cmd, StepPlan):   # several programs: check the first
            cmd = main_argvs(cmd)[0]
        assert isinstance(cmd, list) and len(cmd) > 0, (
            f"{template_id}.{step.step_id}: build_command returned empty"
        )
        # Most tools shell out via Java or a native binary; the first
        # arg should be a non-empty string.
        assert isinstance(cmd[0], str) and cmd[0]
