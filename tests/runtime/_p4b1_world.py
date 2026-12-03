"""A conversation with two tabs whose results come from the real fact extractors and from
real tool output (P4-B1).

The products are rows of real files — a philosopher ``psm.tsv`` and a pepXML
(``tests/data/micro/bu-dda``), a TopPIC table (``tests/fixtures/seed_cases``) — kept by a rule
that depends on a parameter, standing in for the tool that would have filtered them. The facts
are computed by ``compute_facts`` from those files, as ``runner`` does. Nothing here is a
hand-written table, and no expected number is read from the code under test: tests count the
files with awk / comm.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

from tests.helpers.state import seed_thread
from topdown_agent.runtime import identity, run_records
from topdown_agent.runtime.models import NodeFact
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS

REPO = Path(__file__).resolve().parents[2]
PSM = REPO / "tests/data/micro/bu-dda/psm.tsv"
PEPXML = REPO / "tests/data/micro/bu-dda/pxd000001.pepXML"
TOPPIC = REPO / "tests/fixtures/seed_cases/toppic-index-race/reference/healthy_prsm.tsv"
THREAD = "t1"
PANEL = "bottom-up"


def report_rows(path: Path, peptide_fdr: float) -> Path:
    """What philosopher filter would have kept, by parameter: 0.01 keeps Expectation <= 0.002,
    anything else Hyperscore >= 21 (two different, partly overlapping subsets of real rows)."""
    lines = PSM.read_text().splitlines()
    head = lines[0].split("\t")
    e, h = head.index("Expectation"), head.index("Hyperscore")
    keep = [ln for ln in lines[1:] if ln and (
        float(ln.split("\t")[e]) <= 0.002 if peptide_fdr == 0.01 else float(ln.split("\t")[h]) >= 21)]
    path.write_text("\n".join([lines[0], *keep]) + "\n")
    return path


def toppic_tables(directory: Path, proteoform_cutoff: float, *, fdr: bool = False) -> list[Path]:
    """The PrSM and multi-row tables whole, the _single proteoform table cut at ``proteoform_cutoff``."""
    lines = TOPPIC.read_text().splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("Data file name\t"))
    head = lines[start].split("\t")
    ev = head.index("E-value")
    pre = list(lines[:start])
    pre = [f"Proteoform-level cutoff value:                \t{proteoform_cutoff}"
           if ln.startswith("Proteoform-level cutoff value") else ln for ln in pre]
    if fdr:   # the table says it was cut by FDR on a target+decoy search
        pre = [ln.replace("EVALUE", "FDR") if "cutoff type" in ln else ln for ln in pre]
    rows = [ln for ln in lines[start + 1:] if ln and float(ln.split("\t")[ev]) <= proteoform_cutoff]
    prsm_pre = [ln.replace("EVALUE", "FDR") if fdr and "cutoff type" in ln else ln for ln in lines[:start]]
    prsm = directory / "s_toppic_prsm.tsv"
    prsm.write_text("\n".join([*prsm_pre, *lines[start:]]) + "\n")
    pf = directory / "s_toppic_proteoform.tsv"
    pf.write_text("\n".join([*pre, *lines[start:]]) + "\n")
    pf_single = directory / "s_toppic_proteoform_single.tsv"
    pf_single.write_text("\n".join([*pre, lines[start], *rows]) + "\n")
    return [prsm, pf, pf_single]


class World:
    def __init__(self, store, tmp: Path) -> None:
        self.store, self.tmp = store, tmp
        self.nodes: dict[str, NodeFact] = {}
        self.group_dirs: dict[str, Path] = {}

    def group_dir(self, group: str) -> Path:
        d = self.tmp / "jobs" / "seg" / "td" / "run-1" / group
        d.mkdir(parents=True, exist_ok=True)
        self.group_dirs[group] = d
        return d

    async def add_node(self, node_id: str, group: str, label: str, tool: str, files: list[Path],
                       params: dict, *, status: str = "COMPLETED", facts_params: dict | None = None,
                       with_identity: bool = True, patch=None) -> NodeFact:
        spec = TOOL_SPECS[tool]
        out = self.group_dir(group) / label
        out.mkdir(parents=True, exist_ok=True)
        moved = []
        for f in files:
            dst = out / f.name
            if f.resolve() != dst.resolve():
                shutil.copy(f, dst)
            moved.append(str(dst))
        facts = compute_facts(spec, output_files=tuple(moved), input_paths=(), params=dict(facts_params or params))
        if patch is not None:
            patch(facts)
        run_records.write_facts(out, facts)
        meta: dict = {"workflow_step_id": label,
                      "execution": {"facts": facts, "params_effective": dict(params)}}
        if with_identity:
            meta["identity"] = identity.build_identity(
                spec, dict(params), [], identity.Runtime(sys.executable, None, "1.0"))
        n = NodeFact(node_id=node_id, root_id="root", parent_node_id=None, job_group_id=group,
                     tool=tool, status=status, output_dir=str(out), output_files=moved, metadata=meta)
        await self.store.insert_node(n)
        self.nodes[node_id] = n
        return n

    async def add_run(self, run_id: str, tab: str, group: str, *, plan: dict | None = None,
                      final: str | None = "COMPLETED") -> None:
        await seed_thread(self.store, THREAD)
        await self.store.create_run(
            run_id=run_id, thread_id=THREAD, panel=PANEL, tab_id=tab, job_group_id=group,
            plan=plan or {})
        if final:
            from topdown_agent.runtime import run_table
            await self.store.transition_run(run_id=run_id, to=run_table.RUNNING)
            await self.store.finish_run(run_id, aggregate_status=final)

    async def save_tabs(self, tabs: list[dict]) -> None:
        doc = {"schema_version": 3, "active_tab_id": None, "panel_active": {"top-down": None, "bottom-up": None},
               "tabs": tabs, "updated_at": "2026-10-06T00:00:00Z"}
        await self.store.save_graph_doc(THREAD, doc)


def tab(tab_id: str, steps: list[tuple[str, str]], *, variant_of: str | None = None,
        raw_paths: list[str] | None = None) -> dict:
    t = {"tab_id": tab_id, "title": f"Tab {tab_id}", "panel": PANEL, "origin": "user",
         "created_at": "2026-10-06T00:00:00Z", "updated_at": "2026-10-06T00:00:00Z",
         "steps": [{"step_id": s, "tool": tool, "params": {}} for s, tool in steps],
         "edges": [], "positions": {}, "runs": [], "selection": [],
         "raw_paths": raw_paths if raw_paths is not None else ["/data/a.mzML", "/data/b.mzML"]}
    if variant_of:
        t["variant_of"] = {"tab_id": variant_of, "at": "2026-10-06T00:00:00Z"}
    return t


STEPS = [("search", "msfragger-closed"), ("report", "philosopher-report"), ("td", "toppic")]


async def make_world(store, tmp_path: Path, *, pinned: bool = True, patch: dict | None = None,
                     final_a: str | None = "COMPLETED", with_identity: bool = True,
                     batches: bool = False) -> World:
    """Tab A ran search, report, td. Tab B (a variant of A) shares A's search (pinned, or as an
    alias node), changes the report's peptide_fdr and the TopPIC proteoform cut, and runs both."""
    w = World(store, tmp_path)
    patch = patch or {}
    await seed_thread(store, THREAD)
    await store.ensure_lineage_root("root", "/data/a.mzML", thread_id=THREAD)
    src = tmp_path / "src"
    src.mkdir()
    await w.save_tabs([tab("tab_a", STEPS), tab("tab_b", STEPS, variant_of="tab_a")])
    # A
    await w.add_node("a-search", "gA", "search", "msfragger-closed", [PEPXML], {"precursor_tolerance_ppm": 20})
    (src / "ar").mkdir()
    await w.add_node("a-report", "gA", "report", "philosopher-report", [report_rows(src / "ar" / "psm.tsv", 0.01)],
                     {"psm_fdr": 0.01, "peptide_fdr": 0.01}, patch=patch.get("a-report"))
    (src / "a").mkdir()
    await w.add_node("a-td", "gA", "td", "toppic", toppic_tables(src / "a", 0.01),
                     {"spectrum_cutoff_value": 0.01, "proteoform_cutoff_value": 0.01, "thread_number": 8})
    await w.add_run("run-a", "tab_a", "gA", final=final_a, plan={
        "samples": {"manifest_id": "m1", "version": 3, "excluded": []},
        "params": {"steps": {"report": {"by": {"peptide_fdr": "template", "psm_fdr": "template"}},
                             "td": {"by": {"proteoform_cutoff_value": "template"}}}}})
    # B
    reused = {"search": {"node_id": "a-search", "source": "pinned"}} if pinned else {}
    (src / "br").mkdir()
    await w.add_node("b-report", "gB", "report", "philosopher-report", [report_rows(src / "br" / "psm.tsv", 0.05)],
                     {"psm_fdr": 0.01, "peptide_fdr": 0.05},
                     with_identity=with_identity, patch=patch.get("b-report"))
    (src / "b").mkdir()
    await w.add_node("b-td", "gB", "td", "toppic", toppic_tables(src / "b", 0.005),
                     {"spectrum_cutoff_value": 0.01, "proteoform_cutoff_value": 0.005, "thread_number": 16})
    await w.add_run("run-b", "tab_b", "gB", plan={
        "reused": reused,
        "samples": {"manifest_id": "m1", "version": 3, "excluded": []},
        "params": {"steps": {"report": {"by": {"peptide_fdr": "agent", "psm_fdr": "template"}},
                             "td": {"by": {"proteoform_cutoff_value": "agent"}}}}})
    if batches:                                         # what a finished run leaves (P4-A2)
        from topdown_agent.runtime import facts_batch
        for g in ("gA", "gB"):
            await facts_batch.write_facts_batch(store, g, w.group_dirs[g])
    return w


def ns(**kw) -> SimpleNamespace:
    return SimpleNamespace(**kw)
