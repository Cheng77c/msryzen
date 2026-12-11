"""Typed edge validation, suggests_next invariants, and backend/frontend parity."""
from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from topdown_agent.service import binding, packs
from topdown_agent.service.packs import schema as tool_schema
from topdown_agent.service.specs import TOOL_SPECS, InputRole, OutputDecl
from topdown_agent.templates.loader import TemplateValidationError, validate

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OFFICIAL = REPO_ROOT / "templates" / "official"
FE_TYPE_COMPAT_TEST = (
    REPO_ROOT
    / "agent-chat-ui"
    / "src"
    / "components"
    / "thread"
    / "panels"
    / "workbench"
    / "lib"
    / "typeCompat.test.ts"
)


def _official_yamls() -> list[Path]:
    return sorted(OFFICIAL.rglob("*.yaml"))


def _edges_with_tools(doc: dict) -> list[tuple[str, str]]:
    """Return [(from_tool, to_tool)] for every tool-to-tool edge in a template doc."""
    tool_of = {
        s["step_id"]: s["tool"]
        for s in (doc.get("steps") or [])
        if isinstance(s, dict) and "step_id" in s and "tool" in s and s.get("kind", "tool") == "tool"
    }
    out: list[tuple[str, str]] = []
    for edge in doc.get("edges") or []:
        if not isinstance(edge, dict):
            continue
        src = edge.get("from") or edge.get("src")
        dst = edge.get("to") or edge.get("dst")
        if src in tool_of and dst in tool_of:
            out.append((tool_of[src], tool_of[dst]))
    return out


def _load_fe_parity_cases() -> list[tuple[str, str, bool]]:
    text = FE_TYPE_COMPAT_TEST.read_text(encoding="utf-8")
    match = re.search(
        r"// PARITY_CASES_START\s*const PARITY_CASES[^=]*=\s*(\[.*?\]);\s*// PARITY_CASES_END",
        text,
        re.DOTALL,
    )
    assert match is not None, f"PARITY_CASES block not found in {FE_TYPE_COMPAT_TEST}"
    # Strip trailing commas before closing brackets for JSON parsing.
    cleaned = re.sub(r",(\s*[\]}])", r"\1", match.group(1))
    rows = json.loads(cleaned)
    return [(str(a), str(b), bool(ok)) for a, b, ok in rows]


def test_legacy_whitelist_files_removed() -> None:
    assert not (REPO_ROOT / "topdown_agent" / "service" / "connection_rules.py").exists()
    assert not (REPO_ROOT / "topdown_agent" / "schemas" / "dag-connections.json").exists()
    assert not (
        REPO_ROOT
        / "agent-chat-ui"
        / "src"
        / "components"
        / "thread"
        / "panels"
        / "bottom-up"
        / "plugins"
        / "connectionRules.ts"
    ).exists()


def test_official_templates_exist() -> None:
    assert len(_official_yamls()) >= 83, f"expected >= 83 official templates under {OFFICIAL}"


def test_typed_edges_accept_all_official_template_edges() -> None:
    """Every historical edge in the official templates satisfies typed matching."""
    violations: list[str] = []
    for path in _official_yamls():
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            continue
        for ft, tt in _edges_with_tools(doc):
            if not binding.can_connect(TOOL_SPECS.get(ft), TOOL_SPECS.get(tt)):
                violations.append(f"{path.name}: {ft} -> {tt}")
    assert not violations, "Type matching rejected official template edges:\n" + "\n".join(sorted(set(violations)))


def test_loader_accepts_every_official_template() -> None:
    failed: list[str] = []
    for path in _official_yamls():
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            continue
        try:
            validate(doc, origin="official")
        except TemplateValidationError as exc:
            failed.append(f"{path.name}: {exc}")
    assert not failed, "Template validation failed:\n" + "\n".join(failed)


@pytest.mark.parametrize("ft,tt", [
    ("peptideprophet", "philosopher-report"),  # pepxml.interact -> pepxml
    ("percolator-to-pepxml", "philosopher-report"),  # pepxml.interact -> pepxml
    ("peptideprophet", "crystalc"),  # pepxml.interact -> pepxml
    ("ptmprophet", "philosopher-report"),  # pepxml.mod -> pepxml
    ("philosopher-database", "msfragger-closed"),  # fasta.target_decoy -> fasta
    ("ionquant", "abacus"),  # psm_tsv.quant -> psm_tsv
    ("sage", "ionquant"),  # psm_tsv.sage -> psm_tsv
])
def test_subtype_satisfies_parent_type(ft: str, tt: str) -> None:
    assert binding.can_connect(TOOL_SPECS[ft], TOOL_SPECS[tt])


@pytest.mark.parametrize("ft,tt", [
    ("philosopher-report", "tmtintegrator"),  # psm_tsv does not satisfy psm_tsv.quant
    ("opair", "tmtintegrator"),  # psm_tsv does not satisfy psm_tsv.quant
    ("philosopher-database", "maxquant"),  # reject_types blocks fasta.target_decoy
    ("decoy-database", "maxquant"),  # reject_types blocks fasta.target_decoy
    ("msfragger-closed", "ptmprophet"),  # pepxml does not satisfy pepxml.interact
    ("msconvert", "tmtintegrator"),  # mzml does not satisfy psm_tsv.quant
    ("diann", "philosopher-database"),  # no fasta output
    ("proteinprophet", "philosopher-report"),  # protxml does not satisfy pepxml/fasta
    ("toppic", "topfd"),  # top-down reverse edge rejected by types
])
def test_incompatible_or_reverse_subtype_rejected(ft: str, tt: str) -> None:
    assert not binding.can_connect(TOOL_SPECS[ft], TOOL_SPECS[tt])


def test_philosopher_report_into_tmtintegrator_refused_in_loader_and_binding() -> None:
    """Plain psm_tsv from philosopher-report must not satisfy tmtintegrator's psm_tsv.quant slot."""
    doc = {
        "id": "report-tmt-bad",
        "label": "report-tmt-bad",
        "description": "plain psm_tsv into tmtintegrator",
        "steps": [
            {"step_id": "report", "tool": "philosopher-report"},
            {"step_id": "tmt", "tool": "tmtintegrator"},
        ],
        "edges": [{"from": "report", "to": "tmt"}],
    }
    with pytest.raises(TemplateValidationError, match="incompatible artifact types"):
        validate(doc)

    tpl = SimpleNamespace(
        steps=(
            SimpleNamespace(step_id="report", tool="philosopher-report", params={}, inputs=()),
            SimpleNamespace(step_id="tmt", tool="tmtintegrator", params={}, inputs=()),
        ),
        edges=(SimpleNamespace(src="report", dst="tmt"),),
    )
    res = binding.resolve(
        tpl,
        tpl.steps[1],
        produced={"report": ["/o/report/psm.tsv", "/o/report/peptide.tsv"]},
        workflow_inputs={"raw": [], "fasta": [], "annotation": ["/w/annotation.tsv"]},
        specs=TOOL_SPECS,
    )
    assert any(m["role"] == "psms" and m["code"] == binding.MISSING_INPUT for m in res.missing)


@pytest.mark.parametrize("db_tool", ["philosopher-database", "decoy-database"])
def test_maxquant_rejects_target_decoy_fasta_in_loader_and_binding(db_tool: str) -> None:
    """MaxQuant builds decoys internally and must reject fasta.target_decoy edges and scans."""
    doc = {
        "id": "mq-decoy-bad",
        "label": "mq-decoy-bad",
        "description": "decoy db into maxquant",
        "steps": [
            {"step_id": "db", "tool": db_tool},
            {"step_id": "mq", "tool": "maxquant"},
        ],
        "edges": [{"from": "db", "to": "mq"}],
    }
    with pytest.raises(TemplateValidationError, match="incompatible artifact types"):
        validate(doc)

    # Even unlinked in the same graph, whole-graph decoy scan must not inject into maxquant.
    tpl = SimpleNamespace(
        steps=(
            SimpleNamespace(step_id="db", tool=db_tool, params={}, inputs=()),
            SimpleNamespace(step_id="mq", tool="maxquant", params={}, inputs=()),
        ),
        edges=(),
    )
    decoy_file = "/o/db/2026-decoys-x.fas" if db_tool == "philosopher-database" else "/o/db/x_target_decoy.fasta"
    res = binding.resolve(
        tpl,
        tpl.steps[1],
        produced={"db": [decoy_file]},
        workflow_inputs={"raw": ["/w/a.raw"], "fasta": ["/w/target.fasta"], "annotation": []},
        specs=TOOL_SPECS,
    )
    assert res.param_values == {"fasta_path": "/w/target.fasta"}
    assert res.synthetic_edges == []
    assert res.missing == []


def test_optional_input_slot_allows_connection() -> None:
    """An edge feeding only an optional input slot is still valid."""
    assert binding.can_connect(TOOL_SPECS["easypqp"], TOOL_SPECS["diann"])
    assert binding.can_connect(TOOL_SPECS["topfd"], TOOL_SPECS["toppic"])
    assert binding.can_connect(TOOL_SPECS["peptideprophet"], TOOL_SPECS["abacus"])

    producer = SimpleNamespace(outputs=(OutputDecl(pattern="*.ms1ft", type="ms1ft"),))
    consumer = SimpleNamespace(
        inputs=(
            InputRole(role="spectra", extensions=(".pbf",), required=True, type="pbf"),
            InputRole(role="feature", extensions=(".ms1ft",), required=False, type="ms1ft"),
        )
    )
    assert binding.can_connect(producer, consumer)


def test_multi_parent_dag_validates_all_incoming_edges() -> None:
    """Multi-parent merge steps accept multiple type-compatible parents and reject any bad one."""
    good_doc = {
        "id": "multi-parent-ok",
        "label": "multi-parent-ok",
        "description": "multi-parent valid",
        "steps": [
            {"step_id": "conv", "tool": "msconvert"},
            {"step_id": "search", "tool": "msfragger-closed"},
            {"step_id": "perc", "tool": "percolator"},
            {"step_id": "p2p", "tool": "percolator-to-pepxml"},
            {"step_id": "rep", "tool": "philosopher-report"},
            {"step_id": "quant", "tool": "ionquant"},
        ],
        "edges": [
            {"from": "conv", "to": "search"},
            {"from": "search", "to": "perc"},
            {"from": "conv", "to": "p2p"},
            {"from": "search", "to": "p2p"},
            {"from": "perc", "to": "p2p"},
            {"from": "p2p", "to": "rep"},
            {"from": "conv", "to": "quant"},
            {"from": "rep", "to": "quant"},
        ],
    }
    tpl = validate(good_doc)
    assert len(tpl.edges) == 8

    bad_doc = {
        **good_doc,
        "id": "multi-parent-bad",
        "steps": [*good_doc["steps"], {"step_id": "prot", "tool": "proteinprophet"}],
        "edges": [*good_doc["edges"], {"from": "p2p", "to": "prot"}, {"from": "prot", "to": "quant"}],
    }
    with pytest.raises(TemplateValidationError, match="incompatible artifact types"):
        validate(bad_doc)


def test_loader_rejects_illegal_bu_and_td_edges() -> None:
    bu_bad = {
        "id": "bu-bad",
        "label": "bu-bad",
        "description": "bu-bad",
        "steps": [
            {"step_id": "c", "tool": "msconvert"},
            {"step_id": "q", "tool": "tmtintegrator"},
        ],
        "edges": [{"from": "c", "to": "q"}],
    }
    with pytest.raises(TemplateValidationError, match="incompatible artifact types"):
        validate(bu_bad)

    td_bad = {
        "id": "td-bad",
        "label": "td-bad",
        "description": "td-bad",
        "steps": [
            {"step_id": "search", "tool": "toppic"},
            {"step_id": "deconv", "tool": "topfd"},
        ],
        "edges": [{"from": "search", "to": "deconv"}],
    }
    with pytest.raises(TemplateValidationError, match="incompatible artifact types"):
        validate(td_bad)


def test_every_suggests_next_edge_is_registered_and_type_compatible() -> None:
    """Invariant: every declared suggests_next target exists and is type-connectable."""
    violations: list[str] = []
    for name, spec in sorted(TOOL_SPECS.items()):
        for target in spec.suggests_next:
            if target not in TOOL_SPECS:
                violations.append(f"{name} -> {target}: unknown tool id")
            elif not binding.can_connect(spec, TOOL_SPECS[target]):
                violations.append(f"{name} -> {target}: not type-compatible")
    assert not violations, "Invalid suggests_next entries:\n" + "\n".join(violations)


    # Sanity: bottom-up recommendations were populated from the legacy workflow graph.
    assert "percolator-to-pepxml" in TOOL_SPECS["percolator"].suggests_next
    # D8 (2026-12-08): TMT-Integrator needs IonQuant's quantified PSMs, so it is suggested after ionquant only.
    assert "tmtintegrator" not in TOOL_SPECS["philosopher-report"].suggests_next
    assert "tmtintegrator" in TOOL_SPECS["ionquant"].suggests_next


def test_schema_and_loader_reject_unknown_tool_in_suggests_next(tmp_path: Path) -> None:
    from tests.helpers.tool_dirs import tool_decl
    from tests.helpers.user_pack import write_user_pack

    data = tool_decl("percolator")
    assert data is not None
    data["suggests_next"] = ["nonexistent-tool-xyz"]
    errs = tool_schema.meta_problems(data, origin="builtin", known_tools=TOOL_SPECS.keys())
    assert any("nonexistent-tool-xyz" in e for e in errs), errs

    # Non-builtin tool with unknown suggests_next target must also fail at load time.
    suite_dir = write_user_pack(
        tmp_path,
        "demo-tool",
        "1.0.0",
        tools={
            "demo-tool": {
                "family": ["bottom-up"],
                "binary": {"program": "demo"},
                "supported_input_extensions": [".mzML"],
                "inputs": [{"role": "spectra", "extensions": [".mzML"], "type": "mzml"}],
                "outputs": [{"pattern": "*.tsv", "type": "psm_tsv", "required": True}],
                "params": [{"name": "threads", "type": "int", "default": 1, "core": True}],
                "run": {"kind": "argv", "argv": {"param_style": "gnu", "inputs": [{"role": "spectra"}]}},
                "suggests_next": ["ghost-downstream-tool"],
            },
        },
    )
    with pytest.raises(Exception, match="ghost-downstream-tool"):
        packs.load_suite(suite_dir, origin="user", strict=True)


def test_frontend_declared_fixture_matches_tool_specs() -> None:
    """Prevent drift between FE typeCompat.test.ts DECLARED fixture and backend TOOL_SPECS."""
    text = FE_TYPE_COMPAT_TEST.read_text(encoding="utf-8")
    match = re.search(
        r"// DECLARED_START\s*const DECLARED[^=]*=\s*(\{.*?\});\s*// DECLARED_END",
        text,
        re.DOTALL,
    )
    assert match is not None, f"DECLARED block not found in {FE_TYPE_COMPAT_TEST}"
    cleaned = re.sub(r",(\s*[\]}])", r"\1", match.group(1))
    fe_declared = json.loads(cleaned)
    expected = {
        name: {
            "out": sorted({o.type for o in (spec.outputs or ())}),
            "in": sorted(
                [
                    [s.role, s.type, bool(s.required), list(getattr(s, "reject_types", ()) or ())]
                    for s in (spec.inputs or ())
                ],
                key=lambda row: row[0],
            ),
        }
        for name, spec in sorted(TOOL_SPECS.items())
    }
    assert fe_declared == expected


def test_backend_frontend_type_compat_parity() -> None:
    """Backend binding.can_connect matches the exact parity matrix tested in frontend typeCompat.test.ts."""
    cases = _load_fe_parity_cases()
    assert len(cases) >= 20
    mismatches: list[str] = []
    for ft, tt, expected in cases:
        got = binding.can_connect(TOOL_SPECS.get(ft), TOOL_SPECS.get(tt))
        if got != expected:
            mismatches.append(f"{ft} -> {tt}: backend={got}, expected={expected}")
    assert not mismatches, "Backend/frontend parity mismatches:\n" + "\n".join(mismatches)


@pytest.mark.parametrize(
    "from_spec,to_spec",
    [
        (SimpleNamespace(outputs=(), inputs=()), SimpleNamespace(outputs=(), inputs=())),
        (
            SimpleNamespace(outputs=(OutputDecl("*.out", type="file"),), inputs=()),
            SimpleNamespace(outputs=(), inputs=(InputRole("table", (".tsv",), type="file"),)),
        ),
        (
            SimpleNamespace(outputs=(), inputs=()),
            SimpleNamespace(outputs=(), inputs=(InputRole("spectra", (".mzML",), type="mzml"),)),
        ),
        (
            SimpleNamespace(outputs=(OutputDecl("*.mzML", type="mzml"),), inputs=()),
            SimpleNamespace(outputs=(), inputs=(InputRole("table", (".tsv",), type="file"),)),
        ),
        (
            SimpleNamespace(outputs=(OutputDecl("*.mzML", type="mzml"),), inputs=()),
            SimpleNamespace(outputs=(), inputs=()),
        ),
    ],
    ids=[
        "both-empty",
        "both-untyped-file",
        "empty-producer-concrete-consumer",
        "concrete-producer-untyped-file-consumer",
        "concrete-producer-empty-consumer",
    ],
)
def test_untyped_or_empty_specs_can_connect_and_validate(from_spec: SimpleNamespace, to_spec: SimpleNamespace) -> None:
    """When either endpoint declares no concrete types, edge validation defers to binding/runtime."""
    from_spec.param_defs = {}
    to_spec.param_defs = {}
    assert binding.can_connect(from_spec, to_spec) is True
    doc = {
        "id": "untyped-edge",
        "label": "untyped-edge",
        "description": "untyped edge passes loader",
        "steps": [
            {"step_id": "a", "tool": "syn_a"},
            {"step_id": "b", "tool": "syn_b"},
        ],
        "edges": [{"from": "a", "to": "b"}],
    }
    tpl = validate(doc, origin="user", specs={"syn_a": from_spec, "syn_b": to_spec})
    assert [(e.src, e.dst) for e in tpl.edges] == [("a", "b")]


def test_concrete_incompatible_and_missing_specs_still_rejected() -> None:
    """Concrete incompatible pairs and missing specs remain rejected even alongside untyped file outputs."""
    assert binding.can_connect(None, TOOL_SPECS["msfragger-closed"]) is False
    assert binding.can_connect(TOOL_SPECS["msconvert"], None) is False
    assert binding.can_connect(TOOL_SPECS["philosopher-report"], TOOL_SPECS["tmtintegrator"]) is False
    assert binding.can_connect(TOOL_SPECS["philosopher-database"], TOOL_SPECS["maxquant"]) is False
    assert binding.can_connect(TOOL_SPECS["toppic"], TOOL_SPECS["topfd"]) is False
    assert binding.can_connect(TOOL_SPECS["topfd"], TOOL_SPECS["msconvert"]) is False
