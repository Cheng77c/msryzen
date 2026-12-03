"""Topology driven by FragPipe's own dry-run execution graph.

Reverse-engineering which nodes FragPipe runs from the `.workflow` run-flags is
fragile — `ionquant.run-ionquant=true` does not mean IonQuant actually runs (it
also needs label-free or isobaric quant enabled), and the rules differ across
iTRAQ/TMT/DIA. FragPipe already computes the answer: `fragpipe --dry-run` prints
the exact execution order. The migrator parses that and builds the DAG node set
from it, so topology is copied from FragPipe rather than guessed.

See docs/fragpipe/GROUND-TRUTH-METHOD.md §1.1.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _load_migrator():
    spec = importlib.util.spec_from_file_location(
        "migrate_fragpipe_workflows", REPO_ROOT / "scripts" / "migrate_fragpipe_workflows.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


migrator = _load_migrator()


_ITRAQ_LOG = """
some preamble
~~~~~~~~~~~~~~~~~~~~~~

Execution order:

    Cmd: [START], Work dir: [/wd]
    Cmd: [CheckCentroid], Work dir: [/wd]
    Cmd: [WorkspaceCleanInit], Work dir: [/wd]
    Cmd: [MSFragger], Work dir: [/wd]
    Cmd: [Percolator], Work dir: [/wd]
    Cmd: [ProteinProphet], Work dir: [/wd]
    Cmd: [PhilosopherDbAnnotate], Work dir: [/wd]
    Cmd: [PhilosopherFilter], Work dir: [/wd]
    Cmd: [PhilosopherReport], Work dir: [/wd]
    Cmd: [WorkspaceClean], Work dir: [/wd]
    Cmd: [IonQuant], Work dir: [/wd]
    Cmd: [IonQuant], Work dir: [/wd]
    Cmd: [TmtIntegrator], Work dir: [/wd]

~~~~~~~~~~~~~~~~~~~~~~
"""

_GLYCO_LOG = """
Execution order:

    Cmd: [START], Work dir: [/wd]
    Cmd: [MSFragger], Work dir: [/wd]
    Cmd: [PeptideProphet], Work dir: [/wd]
    Cmd: [ProteinProphet], Work dir: [/wd]
    Cmd: [PhilosopherReport], Work dir: [/wd]
    Cmd: [PTMShepherd], Work dir: [/wd]

~~~~~~~~~~~~~~~~~~~~~~
"""


def test_parses_isobaric_execution_into_canonical_nodes():
    nodes = migrator.dryrun_execution_nodes(_ITRAQ_LOG)
    # ProteinProphet / Filter / DbAnnotate fold into philosopher-report;
    # the two IonQuant calls collapse to one node; bookkeeping is dropped.
    assert nodes == {
        "msfragger", "percolator", "philosopher-report", "ionquant", "tmtintegrator",
    }


def test_glyco_runs_ptmshepherd_not_ionquant():
    nodes = migrator.dryrun_execution_nodes(_GLYCO_LOG)
    assert "ptmshepherd" in nodes
    assert "ionquant" not in nodes
    assert nodes == {"msfragger", "peptideprophet", "philosopher-report", "ptmshepherd"}


def test_returns_none_when_no_execution_order_present():
    assert migrator.dryrun_execution_nodes("a run that errored out, no graph") is None
