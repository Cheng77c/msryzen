"""TopPIC decoy search defaults unset cutoffs to 1% FDR and official templates enable decoy."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from tests import _trust_doubles
from tests.helpers.state import make_job_store, seed_thread
from tests.service.test_toppic import _MSALIGN_BLOCK, _defaults, _seed_inputs
from topdown_agent.agent.adapter import AgentAdapter, ReuseMismatchError, _param_changes, _system_set
from topdown_agent.agent.tools._shared import _recorded_key_parameters
from topdown_agent.runtime import param_record as pr
from topdown_agent.runtime.dag_runner import submit_workflow
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import _utcnow
from topdown_agent.service import checks
from topdown_agent.service import service as service_mod
from topdown_agent.service.models import ToolBinaryConfig, ToolResult, ToolServiceConfig
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.tooldefs import hooks_module
from topdown_agent.templates import load_all
from topdown_agent.templates.models import TemplateEdge

ROOT = Path(__file__).resolve().parents[2]
SPEC = TOOL_SPECS["toppic"]


def _normalized(params: dict) -> dict:
    out, errors = ToolService()._normalize_params(SPEC, params)
    assert errors == []
    return out


def _flag_pairs(cmd: list[str]) -> dict[str, str]:
    flags: dict[str, str] = {}
    i = 0
    while i + 1 < len(cmd):
        if cmd[i].startswith("-") and not cmd[i + 1].startswith("-"):
            flags[cmd[i]] = cmd[i + 1]
            i += 2
        else:
            i += 1
    return flags


def test_decoy_without_cutoff_type_normalizes_to_one_percent_fdr() -> None:
    norm = _normalized({"decoy": True})
    assert (norm["spectrum_cutoff_type"], norm["spectrum_cutoff_value"]) == ("FDR", 0.01)
    assert (norm["proteoform_cutoff_type"], norm["proteoform_cutoff_value"]) == ("FDR", 0.01)


def test_decoy_without_cutoff_type_emits_fdr_flags_in_command(tmp_path: Path) -> None:
    msalign, fasta = _seed_inputs(tmp_path, with_feature=False)
    out = tmp_path / "out"
    out.mkdir()
    raw = {"decoy": True}
    assert hooks_module("toppic").effective_cutoffs(raw) == {
        "spectrum_cutoff_type": "FDR",
        "spectrum_cutoff_value": 0.01,
        "proteoform_cutoff_type": "FDR",
        "proteoform_cutoff_value": 0.01,
    }
    cmd_direct = SPEC.build_command(raw, (msalign, fasta), out)
    flags_direct = _flag_pairs(cmd_direct)
    assert "-d" in cmd_direct
    assert (flags_direct.get("-t"), flags_direct.get("-v")) == ("FDR", "0.01")
    assert (flags_direct.get("-T"), flags_direct.get("-V")) == ("FDR", "0.01")
    assert raw["spectrum_cutoff_type"] == "FDR" and raw["proteoform_cutoff_type"] == "FDR"

    cmd_norm = SPEC.build_command(_normalized({"decoy": True}), (msalign, fasta), out)
    flags_norm = _flag_pairs(cmd_norm)
    assert (flags_norm.get("-t"), flags_norm.get("-v")) == ("FDR", "0.01")
    assert (flags_norm.get("-T"), flags_norm.get("-V")) == ("FDR", "0.01")


def test_explicit_evalue_cutoff_is_kept_with_decoy(tmp_path: Path) -> None:
    msalign, fasta = _seed_inputs(tmp_path, with_feature=False)
    out = tmp_path / "out"
    out.mkdir()
    params = {
        "decoy": True,
        "spectrum_cutoff_type": "EVALUE",
        "spectrum_cutoff_value": 0.001,
        "proteoform_cutoff_type": "EVALUE",
        "proteoform_cutoff_value": 0.005,
    }
    norm = _normalized(params)
    assert (norm["spectrum_cutoff_type"], norm["spectrum_cutoff_value"]) == ("EVALUE", 0.001)
    assert (norm["proteoform_cutoff_type"], norm["proteoform_cutoff_value"]) == ("EVALUE", 0.005)
    flags = _flag_pairs(SPEC.build_command(dict(params), (msalign, fasta), out))
    assert (flags.get("-t"), flags.get("-v")) == ("EVALUE", "0.001")
    assert (flags.get("-T"), flags.get("-V")) == ("EVALUE", "0.005")


def test_set_cutoff_type_without_value_keeps_value_unset() -> None:
    norm = _normalized({"decoy": True, "spectrum_cutoff_type": "FDR"})
    assert norm["spectrum_cutoff_type"] == "FDR"
    assert norm.get("spectrum_cutoff_value") is None
    assert (norm["proteoform_cutoff_type"], norm["proteoform_cutoff_value"]) == ("FDR", 0.01)


@pytest.mark.parametrize("params", [{}, {"decoy": False}])
def test_without_decoy_no_cutoff_is_derived(params: dict, tmp_path: Path) -> None:
    msalign, fasta = _seed_inputs(tmp_path, with_feature=False)
    out = tmp_path / "out"
    out.mkdir()
    norm = _normalized(params)
    assert norm.get("spectrum_cutoff_type") is None
    assert norm.get("proteoform_cutoff_type") is None
    cmd = SPEC.build_command(dict(norm), (msalign, fasta), out)
    for flag in ("-d", "-t", "-v", "-T", "-V"):
        assert flag not in cmd


@pytest.mark.parametrize(
    ("extra", "want_spec", "want_prot"),
    [
        ("-t EVALUE -v 0.001", False, True),
        ("-T EVALUE -V 0.002", True, False),
        ("-t EVALUE -T EVALUE", False, False),
        ("--spectrum-cutoff-type=EVALUE --proteoform-cutoff-type EVALUE", False, False),
        ("-tFDR -TFDR", False, False),
    ],
)
def test_extra_cmdline_cutoff_flags_prevent_duplicate_flags(
    extra: str, want_spec: bool, want_prot: bool, tmp_path: Path,
) -> None:
    msalign, fasta = _seed_inputs(tmp_path, with_feature=False)
    out = tmp_path / "out"
    out.mkdir()
    params = {"decoy": True, "extra_cmdline": extra}
    norm = _normalized(params)
    assert ("spectrum_cutoff_type" in norm) is want_spec
    assert ("proteoform_cutoff_type" in norm) is want_prot
    cmd = SPEC.build_command(dict(params), (msalign, fasta), out)
    assert cmd.count("-t") + sum(a.startswith(("-t", "--spectrum-cutoff-type")) for a in cmd if a != "-t") <= 1
    assert cmd.count("-T") + sum(a.startswith(("-T", "--proteoform-cutoff-type")) for a in cmd if a != "-T") <= 1
    if want_spec:
        assert "-t" in cmd and "-v" in cmd
    if want_prot:
        assert "-T" in cmd and "-V" in cmd


def test_extra_cmdline_value_flag_without_type_flag_skips_duplicate_value(tmp_path: Path) -> None:
    msalign, fasta = _seed_inputs(tmp_path, with_feature=False)
    out = tmp_path / "out"
    out.mkdir()
    params = {"decoy": True, "extra_cmdline": "-v 0.05"}
    norm = _normalized(params)
    assert norm["spectrum_cutoff_type"] == "FDR"
    assert norm.get("spectrum_cutoff_value") is None
    cmd = SPEC.build_command(dict(params), (msalign, fasta), out)
    assert cmd.count("-v") == 1
    assert "-t" in cmd and cmd[cmd.index("-t") + 1] == "FDR"


@pytest.mark.parametrize("bad", [1, 1.0, 0, -0.01])
@pytest.mark.parametrize(
    ("extra_params", "value_key"),
    [
        ({"spectrum_cutoff_type": "FDR"}, "spectrum_cutoff_value"),
        ({}, "spectrum_cutoff_value"),
        ({"proteoform_cutoff_type": "FDR"}, "proteoform_cutoff_value"),
        ({}, "proteoform_cutoff_value"),
    ],
)
def test_invalid_fdr_cutoff_with_decoy_is_rejected_by_validate_inputs(
    tmp_path: Path, extra_params: dict, value_key: str, bad: float,
) -> None:
    msalign, fasta = _seed_inputs(tmp_path)
    params = _defaults({"decoy": True, **extra_params, value_key: bad})
    with pytest.raises(ValueError, match="fraction") as err:
        checks.validate_inputs(SPEC, (msalign, fasta), params)
    assert value_key in str(err.value)


@pytest.mark.parametrize("template_id", ["topdown-topfd", "topdown-flashdeconv"])
def test_official_topdown_templates_enable_decoy_on_toppic_step(template_id: str) -> None:
    templates, warnings = load_all(ROOT / "templates")
    assert warnings == ()
    tpl = templates[template_id]
    search = next(step for step in tpl.steps if step.tool == "toppic")
    assert search.params.get("decoy") is True


@pytest.mark.parametrize("template_id", ["topdown-topfd", "topdown-flashdeconv"])
def test_param_record_and_effective_view_show_derived_fdr_cutoffs_for_official_templates(
    template_id: str,
) -> None:
    templates, _ = load_all(ROOT / "templates")
    tpl = templates[template_id]
    steps = [{"step_id": s.step_id, "tool": s.tool, "params": dict(s.params)} for s in tpl.steps]
    search_step = next(s for s in steps if s["tool"] == "toppic")
    plan = pr.plan_params(steps, overrides={}, templates=templates, template_id=template_id, specs=TOOL_SPECS, total=8)
    entry = plan["steps"][search_step["step_id"]]
    planned = entry["planned"]
    assert planned["decoy"] is True
    assert (planned["spectrum_cutoff_type"], planned["spectrum_cutoff_value"]) == ("FDR", 0.01)
    assert (planned["proteoform_cutoff_type"], planned["proteoform_cutoff_value"]) == ("FDR", 0.01)
    overrides = {o["k"]: o for o in entry["planned_overrides"]}
    for key in ("spectrum_cutoff_type", "spectrum_cutoff_value", "proteoform_cutoff_type", "proteoform_cutoff_value"):
        assert overrides[key]["reason"] == pr.TOOL_ADJUSTED
        assert overrides[key]["by"] == pr.BY_SYSTEM

    view = pr.effective_view(SPEC, search_step, total=8)
    assert view["spectrum_cutoff_type"] == {"value": "FDR", "by": "system"}
    assert view["spectrum_cutoff_value"] == {"value": 0.01, "by": "system"}
    assert view["proteoform_cutoff_type"] == {"value": "FDR", "by": "system"}
    assert view["proteoform_cutoff_value"] == {"value": 0.01, "by": "system"}

    reported = _recorded_key_parameters(SPEC, planned)
    assert (reported["spectrum_cutoff_type"], reported["spectrum_cutoff_value"]) == ("FDR", 0.01)
    assert (reported["proteoform_cutoff_type"], reported["proteoform_cutoff_value"]) == ("FDR", 0.01)


def test_run_echo_and_assemble_run_view_show_derived_cutoffs() -> None:
    eff = pr.effective(SPEC, graph={"decoy": True}, params={"decoy": True}, total=8)
    assert eff.run_params == {"decoy": True}
    plan_steps = {
        "search": {
            "tool": "toppic",
            "template": {"decoy": True},
            "graph": {"decoy": True},
            "planned": dict(eff.values),
            "source": {"decoy": "template"},
            "by": {"decoy": "template"},
            "diff_tg": [],
            "planned_overrides": list(eff.trace),
        }
    }
    used = {k: v for k, v in _normalized(dict(eff.run_params)).items() if k != "threads"}
    adjusted = pr.tool_adjustments(eff.values, used, set(SPEC.param_defs), eff.trace)
    assert adjusted == []
    view = pr.assemble_run_view(plan_steps, [{
        "node_id": "n-toppic",
        "step": "search",
        "shard": None,
        "reused": False,
        "source_node_id": None,
        "recorded": True,
        "effective": dict(eff.values),
        "overrides": list(eff.trace) + adjusted,
    }])
    rows = {r["k"]: r for r in view["search"]["keys"]}
    assert rows["spectrum_cutoff_type"]["effective"] == "FDR"
    assert rows["spectrum_cutoff_value"]["effective"] == 0.01
    assert rows["proteoform_cutoff_type"]["effective"] == "FDR"
    assert rows["proteoform_cutoff_value"]["effective"] == 0.01
    assert rows["spectrum_cutoff_type"]["reason"] == pr.TOOL_ADJUSTED
    assert rows["spectrum_cutoff_type"]["override_by"] == pr.BY_SYSTEM


@pytest.mark.asyncio
async def test_service_validate_derives_fdr_preview_and_rejects_invalid_fdr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _trust_doubles.confirm(monkeypatch, tmp_path / "trust-records", _trust_doubles.STAND_IN)
    svc = ToolService(ToolServiceConfig(binaries={"toppic": ToolBinaryConfig(binary=_trust_doubles.STAND_IN)}))
    msalign, fasta = _seed_inputs(tmp_path)

    ok_res = await svc.validate("toppic", [str(msalign), str(fasta)], {"decoy": True})
    assert ok_res.valid is True, ok_res.errors
    assert (ok_res.normalized_params["spectrum_cutoff_type"],
            ok_res.normalized_params["spectrum_cutoff_value"]) == ("FDR", 0.01)
    assert (ok_res.normalized_params["proteoform_cutoff_type"],
            ok_res.normalized_params["proteoform_cutoff_value"]) == ("FDR", 0.01)
    preview_flags = _flag_pairs(list(ok_res.command_preview))
    assert (preview_flags.get("-t"), preview_flags.get("-v")) == ("FDR", "0.01")
    assert (preview_flags.get("-T"), preview_flags.get("-V")) == ("FDR", "0.01")

    bad_res = await svc.validate("toppic", [str(msalign), str(fasta)], {"decoy": True, "spectrum_cutoff_value": 1.0})
    assert bad_res.valid is False
    assert any(e.code == "INVALID_INPUT" and "fraction" in e.message for e in bad_res.errors)


def _setup_fake_toppic_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, binary_params: dict | None = None,
) -> tuple[ToolService, list[dict], Path, Path, Path]:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    _trust_doubles.confirm(monkeypatch, tmp_path / "trust-records", _trust_doubles.STAND_IN)
    svc = ToolService(ToolServiceConfig(binaries={
        "topfd": ToolBinaryConfig(binary=_trust_doubles.STAND_IN),
        "toppic": ToolBinaryConfig(binary=_trust_doubles.STAND_IN, params=dict(binary_params or {})),
    }))
    captured: list[dict] = []

    async def _fake_run(spec, input_specs, output_dir, params, config, **kw):
        used = dict(params)
        cmd = spec.build_command(used, tuple(Path(s.path) for s in input_specs), Path(output_dir))
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if spec.name == "topfd":
            msalign_out = out_dir / "sample_ms2.msalign"
            feat_out = out_dir / "sample_ms2.feature"
            msalign_out.write_text(_MSALIGN_BLOCK, encoding="utf-8")
            feat_out.write_text("Sample_ID\tID\n0\t0\n", encoding="utf-8")
            outs: tuple[str, ...] = (str(msalign_out), str(feat_out))
        else:
            captured.append({"params": dict(used), "cmd": cmd})
            prsm = out_dir / "sample_toppic_prsm.tsv"
            prsm.write_text("PrSM\n", encoding="utf-8")
            outs = (str(prsm),)
        now = _utcnow()
        return ToolResult(
            tool=spec.name, run_id=str(params.get("run_id", "")), status="completed",
            output_dir=str(output_dir), output_files=outs,
            params_used={k: v for k, v in used.items() if k not in {"binary_path", "run_id"} and not k.startswith("_")},
            exit_code=0, started_at=now, finished_at=now, duration_seconds=0.01,
        )

    monkeypatch.setattr(service_mod, "run_tool_process", _fake_run)
    msalign, fasta = _seed_inputs(ws)
    mzml = ws / "raw" / "sample.mzML"
    mzml.write_text("<mzML/>", encoding="utf-8")
    return svc, captured, mzml, msalign, fasta


def _official_topdown_subtemplate():
    tpl = load_all(ROOT / "templates")[0]["topdown-topfd"]
    return SimpleNamespace(id="topdown-topfd", steps=list(tpl.steps[1:]), edges=[TemplateEdge("deconv", "search")])


@pytest.mark.asyncio
async def test_untouched_official_toppic_step_reuses_without_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc, captured, mzml, _msalign, fasta = _setup_fake_toppic_runner(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    store = await make_job_store(tmp_path / "db")
    try:
        tid, tab_id = "thr-qn1-reuse", "tab-qn1"
        await seed_thread(store, tid)
        jm = JobManager(service=svc, workspace_root=ws, store=store, lineage_store=LineageStore())
        ref = await submit_workflow(
            jm, template=_official_topdown_subtemplate(), raw_files=[str(mzml)],
            fasta_path=str(fasta), output_root=ws, thread_id=tid, tab_id=tab_id,
        )
        assert ref.ok, ref
        search_step_ref = next(s for s in ref.steps if s.step_id == "search")
        node = await store.get_node(search_step_ref.node_id)
        assert node is not None
        assert node.params == {"decoy": True}
        eff = node.metadata["param_record"]["effective"]
        assert (eff["spectrum_cutoff_type"], eff["spectrum_cutoff_value"]) == ("FDR", 0.01)
        assert (eff["proteoform_cutoff_type"], eff["proteoform_cutoff_value"]) == ("FDR", 0.01)
        ident = await store.get_node_identity(node.node_id)
        assert ident is not None
        ident_params = ident["params"]
        assert (ident_params["spectrum_cutoff_type"], ident_params["spectrum_cutoff_value"]) == ("FDR", 0.01)
        assert (ident_params["proteoform_cutoff_type"], ident_params["proteoform_cutoff_value"]) == ("FDR", 0.01)
        flags = _flag_pairs(captured[0]["cmd"])
        assert (flags.get("-t"), flags.get("-v")) == ("FDR", "0.01")
        assert _param_changes({"decoy": True}, node.params, SPEC, _system_set(node)) == []

        steps = [{"step_id": "deconv", "tool": "topfd", "params": {}},
                 {"step_id": "search", "tool": "toppic", "params": {"decoy": True}},
                 {"step_id": "after", "tool": "toppic", "params": {"decoy": True}}]
        edges = [{"from": "deconv", "to": "search"}, {"from": "search", "to": "after"}]
        adapter = AgentAdapter(jm, svc, ws)
        scoped = await adapter.preview_scoped_run(
            steps, edges, thread_id=tid, panel="top-down", tab_id=tab_id, target_step_id="after", scope="forward",
        )
        assert scoped["reused"] == {"deconv": "latest", "search": "latest"}
        with pytest.raises(ReuseMismatchError, match="spectrum_cutoff_type"):
            edited = [steps[0], {"step_id": "search", "tool": "toppic",
                                "params": {"decoy": True, "spectrum_cutoff_type": "EVALUE"}}, steps[2]]
            await adapter.preview_scoped_run(
                edited, edges, thread_id=tid, panel="top-down", tab_id=tab_id,
                target_step_id="after", scope="forward",
            )
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_decoy_overridden_to_false_leaves_no_derived_fdr_cutoffs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc, captured, mzml, msalign, fasta = _setup_fake_toppic_runner(
        tmp_path, monkeypatch, binary_params={"decoy": False},
    )
    ws = tmp_path / "ws"
    val = await svc.validate("toppic", [str(msalign), str(fasta)], {"decoy": True})
    assert val.valid is True, val.errors
    for flag in ("-d", "-t", "-v", "-T", "-V"):
        assert flag not in val.command_preview

    store = await make_job_store(tmp_path / "db")
    try:
        tid = "thr-qn1-override"
        await seed_thread(store, tid)
        jm = JobManager(service=svc, workspace_root=ws, store=store, lineage_store=LineageStore())
        tpl = _official_topdown_subtemplate()
        ref = await submit_workflow(
            jm, template=tpl, raw_files=[str(mzml)], fasta_path=str(fasta), output_root=ws, thread_id=tid,
        )
        assert ref.ok, ref
        node = await store.get_node(next(s for s in ref.steps if s.step_id == "search").node_id)
        assert node is not None and node.params == {"decoy": True}
        ident = await store.get_node_identity(node.node_id)
        assert ident is not None
        for key in ("spectrum_cutoff_type", "spectrum_cutoff_value",
                    "proteoform_cutoff_type", "proteoform_cutoff_value"):
            assert key not in node.metadata["param_record"]["effective"]
            assert key not in ident["params"]
            assert key not in captured[0]["params"]
        assert node.metadata["param_record"]["overrides"] == []
        assert ident["params"]["decoy"] is False
        for flag in ("-d", "-t", "-v", "-T", "-V"):
            assert flag not in captured[0]["cmd"]

        ref_ov = await submit_workflow(
            jm, template=tpl, raw_files=[str(mzml)], fasta_path=str(fasta),
            output_root=ws, thread_id=tid, overrides={"search": {"decoy": False}},
        )
        assert ref_ov.ok, ref_ov
        node_ov = await store.get_node(next(s for s in ref_ov.steps if s.step_id == "search").node_id)
        assert node_ov is not None and node_ov.params == {"decoy": False}
        ident_ov = await store.get_node_identity(node_ov.node_id)
        assert "spectrum_cutoff_type" not in node_ov.metadata["param_record"]["effective"]
        assert ident_ov is not None and "spectrum_cutoff_type" not in ident_ov["params"]
    finally:
        await store.close()


@pytest.mark.parametrize(
    "extra",
    [
        "-v 1.5", "-v 1", "-v 0", "-v -0.01", "-v1.5", "-v=1.5",
        "--spectrum-cutoff-value 1.5", "--spectrum-cutoff-value=1.5",
        "-V 1.5", "-V 1", "-V 0", "-V -0.01", "-V1.5", "-V=1.5",
        "--proteoform-cutoff-value 1.5", "--proteoform-cutoff-value=1.5",
        "-t FDR -v 1.5", "-T FDR -V 1.5", "-v bad",
    ],
)
def test_invalid_extra_cmdline_fdr_value_with_derived_cutoff_type_is_rejected(
    tmp_path: Path, extra: str,
) -> None:
    msalign, fasta = _seed_inputs(tmp_path)
    params = _defaults({"decoy": True, "extra_cmdline": extra})
    with pytest.raises(ValueError, match="fraction"):
        checks.validate_inputs(SPEC, (msalign, fasta), params)


@pytest.mark.asyncio
async def test_service_validate_rejects_invalid_extra_cmdline_fdr_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _trust_doubles.confirm(monkeypatch, tmp_path / "trust-records", _trust_doubles.STAND_IN)
    svc = ToolService(ToolServiceConfig(binaries={"toppic": ToolBinaryConfig(binary=_trust_doubles.STAND_IN)}))
    msalign, fasta = _seed_inputs(tmp_path)
    res = await svc.validate("toppic", [str(msalign), str(fasta)], {"decoy": True, "extra_cmdline": "-v 1.5"})
    assert res.valid is False
    assert any(e.code == "INVALID_INPUT" and "fraction" in e.message for e in res.errors)


@pytest.mark.parametrize(
    "params",
    [
        {"decoy": True, "extra_cmdline": "-v 0.05 -V 0.02"},
        {"decoy": True, "extra_cmdline": "-t EVALUE -v 1.5"},
        {"decoy": True, "spectrum_cutoff_type": "EVALUE", "extra_cmdline": "-v 1.5"},
        {"decoy": False, "extra_cmdline": "-v 1.5"},
    ],
)
def test_valid_or_evalue_extra_cmdline_cutoff_values_are_allowed(tmp_path: Path, params: dict) -> None:
    msalign, fasta = _seed_inputs(tmp_path)
    checks.validate_inputs(SPEC, (msalign, fasta), _defaults(params))

