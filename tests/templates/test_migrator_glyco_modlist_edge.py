"""The glyco chain's PTM-Shepherd → IonQuant dependency.

FragPipe's execution graph for `glyco-N-TMT` / `glyco-N-LFQ` contains an
`AppendFile` command between PTMShepherd and IonQuant (truth logs in
/share/jubao/fp-dryrun/truth/):

    AppendToFile <wd>/modmasses_ionquant.txt <wd>/ptm-shepherd-output/glyco_masses_list.txt

`AppendFile` was missing from the migrator's command vocabulary, so the only
evidence that IonQuant depends on PTMShepherd was dropped and the two ended up
as independent branches off `report`. IonQuant then ran without the glycan
delta masses — the observable damage is `fp-glyco-n-tmt`'s abundance report
coming out with no data rows.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
MIGRATED = REPO_ROOT / "templates" / "official" / "migrated"
_WF = Path("/opt/fragpipe-tools/fragpipe-24.0/workflows/glyco-N-TMT.workflow")


def _load_migrator():
    spec = importlib.util.spec_from_file_location(
        "migrate_fragpipe_workflows",
        REPO_ROOT / "scripts" / "migrate_fragpipe_workflows.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


migrator = _load_migrator()


_GLYCO_TMT_LOG = """
Execution order:

    Cmd: [START], Work dir: [/wd]
    Cmd: [MSFragger], Work dir: [/wd]
    Cmd: [PeptideProphet], Work dir: [/wd]
    Cmd: [ProteinProphet], Work dir: [/wd]
    Cmd: [PhilosopherReport], Work dir: [/wd]
    Cmd: [PTMShepherd], Work dir: [/wd]
    Cmd: [AppendFile], Work dir: [/wd]
    Cmd: [IonQuant], Work dir: [/wd]
    Cmd: [IonQuant], Work dir: [/wd]
    Cmd: [TmtIntegrator], Work dir: [/wd]

~~~~~~~~~~~~~~~~~~~~~~
"""


def test_appendfile_is_part_of_the_node_vocabulary():
    nodes = migrator.dryrun_execution_nodes(_GLYCO_TMT_LOG)
    assert "appendfile" in nodes


def _edges(template) -> set[tuple[str, str]]:
    return {(e["from"], e["to"]) for e in template["edges"]}


def test_appendfile_wires_ptmshepherd_into_ionquant():
    nodes = migrator.dryrun_execution_nodes(_GLYCO_TMT_LOG)
    tpl = migrator.build_template(
        "fp-glyco-probe", "glyco-N-TMT.workflow",
        migrator.parse_workflow(_WF),
        set(), set(), nodes=nodes,
    )
    assert ("ptm_summary", "quant") in _edges(tpl)


def test_no_appendfile_still_wires_ptms_before_ionquant():
    """DEC-039: without AppendFile the edge is still there. FragPipe runs
    PTM-Shepherd before IonQuant and IonQuant reads the annotated psm.tsv (it was
    "independent branches" only while the annotation reached IonQuant by
    PTM-Shepherd rewriting the report's psm.tsv in place)."""
    log = _GLYCO_TMT_LOG.replace("    Cmd: [AppendFile], Work dir: [/wd]\n", "")
    nodes = migrator.dryrun_execution_nodes(log)
    assert "appendfile" not in nodes
    tpl = migrator.build_template(
        "fp-glyco-probe", "glyco-N-TMT.workflow",
        migrator.parse_workflow(_WF),
        set(), set(), nodes=nodes,
    )
    assert ("ptm_summary", "quant") in _edges(tpl)


def test_checked_in_glyco_templates_carry_the_edge():
    for name in ("fp-glyco-n-tmt", "fp-glyco-n-lfq", "fp-chemprot-pal", "fp-tmt10-open"):
        tpl = yaml.safe_load((MIGRATED / f"{name}.yaml").read_text())
        edges = {(e["from"], e["to"]) for e in tpl["edges"]}
        assert ("ptm_summary", "quant") in edges, name
