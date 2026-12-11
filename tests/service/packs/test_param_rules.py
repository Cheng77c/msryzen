"""Tests for declarative default_when and param_rules (requires/conflicts/required_alt_when)."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime import param_record as pr
from topdown_agent.runtime.draft_manager import DraftManager, ParamValidationError, _validate_params
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import InputSpec, InputType, NodeFact, _utcnow
from topdown_agent.service import checks, claiming, packs
from topdown_agent.service.models import ParamError, ToolResult
from topdown_agent.service.packs import param_rules
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.toolpacks import ToolpackError


def _suite_doc(suite_id: str = "rules-suite", version: str = "1.0.0") -> dict[str, Any]:
    return {
        "pack_schema": 1,
        "id": suite_id,
        "version": version,
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {
            "linux-64": {"source": "link"},
            "win-64": {"source": "link"},
        },
        "requires_types": ["_formats>=1"],
    }


def _meta_doc(
    tool_id: str = "demo-rules",
    *,
    params: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "id": tool_id,
        "label": "Demo Rules Tool",
        "summary": "Synthetic pack for param_rules tests",
        "family": ["top-down", "convert"],
        "binary": {"program": "demo-rules-bin"},
        "supported_input_extensions": [".mzML"],
        "inputs": [{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
        "outputs": [{"pattern": "out.tsv", "type": "file", "required": True}],
        "params": params,
        "run": {
            "form": "command",
            "kind": "argv",
            "argv": {
                "param_style": "gnu",
                "inputs": [{"role": "spectra", "extensions": [".mzML"]}],
                "output": {"name": "out.tsv"},
            },
        },
    }
    if extra:
        doc.update(extra)
    return doc


def _load_synth_spec(
    tmp_path: Path,
    *,
    tool_id: str = "demo-rules",
    params: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
) -> Any:
    suite = _suite_doc()
    suite_dir = tmp_path / suite["id"] / suite["version"]
    tdir = suite_dir / "tools" / tool_id
    tdir.mkdir(parents=True, exist_ok=True)
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(suite, sort_keys=False), encoding="utf-8")
    meta = _meta_doc(tool_id, params=params, extra=extra)
    (tdir / "meta.yml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    return packs.load_builtin(tmp_path, platform="linux-64")[tool_id]


# ── Equivalence with real tool hooks ─────────────────────────────────────────


def _toppic_cutoff_params() -> list[dict[str, Any]]:
    return [
        {"name": "decoy", "type": "bool", "default": False, "core": True},
        {
            "name": "spectrum_cutoff_value",
            "type": "float",
            "core": True,
            "default_when": {"decoy": True, "spectrum_cutoff_type": None, "value": 0.01},
        },
        {
            "name": "spectrum_cutoff_type",
            "type": "enum",
            "core": True,
            "enum_values": ["EVALUE", "FDR"],
            "default_when": {"decoy": True, "value": "FDR"},
        },
        {
            "name": "proteoform_cutoff_value",
            "type": "float",
            "core": True,
            "default_when": {"decoy": True, "proteoform_cutoff_type": None, "value": 0.01},
        },
        {
            "name": "proteoform_cutoff_type",
            "type": "enum",
            "core": True,
            "enum_values": ["EVALUE", "FDR"],
            "default_when": {"decoy": True, "value": "FDR"},
        },
    ]


@pytest.mark.parametrize(
    ("raw_params", "hook_derived"),
    [
        ({}, {}),
        ({"decoy": False}, {}),
        (
            {"decoy": True},
            {
                "spectrum_cutoff_type": "FDR",
                "spectrum_cutoff_value": 0.01,
                "proteoform_cutoff_type": "FDR",
                "proteoform_cutoff_value": 0.01,
            },
        ),
        (
            {
                "decoy": True,
                "spectrum_cutoff_type": "EVALUE",
                "spectrum_cutoff_value": 0.001,
                "proteoform_cutoff_type": "EVALUE",
                "proteoform_cutoff_value": 0.005,
            },
            {},
        ),
        (
            {"decoy": True, "spectrum_cutoff_type": "FDR"},
            {"proteoform_cutoff_type": "FDR", "proteoform_cutoff_value": 0.01},
        ),
        (
            {"decoy": True, "spectrum_cutoff_value": 0.05},
            {
                "spectrum_cutoff_type": "FDR",
                "proteoform_cutoff_type": "FDR",
                "proteoform_cutoff_value": 0.01,
            },
        ),
        (
            {"decoy": True, "proteoform_cutoff_type": "EVALUE"},
            {"spectrum_cutoff_type": "FDR", "spectrum_cutoff_value": 0.01},
        ),
    ],
)
def test_default_when_matches_toppic_hook_effective_cutoffs(
    tmp_path: Path, raw_params: dict[str, Any], hook_derived: dict[str, Any],
) -> None:
    """Declarative default_when produces the exact same derived cutoffs as former toppic hooks.py."""
    spec = _load_synth_spec(tmp_path, tool_id="synth-toppic", params=_toppic_cutoff_params())
    resolved = checks.apply_default_when(spec, raw_params)

    assert resolved.applied == hook_derived
    assert checks.apply_default_when(TOOL_SPECS["toppic"], raw_params).applied == hook_derived
    for key, val in raw_params.items():
        assert resolved.params[key] == val
    for key, val in hook_derived.items():
        assert resolved.params[key] == val
    assert {entry["k"] for entry in resolved.trace} == set(hook_derived)
    for entry in resolved.trace:
        assert entry["reason"] == pr.TOOL_ADJUSTED
        assert entry["by"] == pr.BY_SYSTEM


@pytest.mark.parametrize(
    "raw_params",
    [
        {},
        {"perform_ms1quant": False},
        {"perform_isoquant": True},
        {"perform_ms1quant": False, "perform_isoquant": True},
    ],
)
def test_required_alt_when_matches_ionquant_hook(
    tmp_path: Path, raw_params: dict[str, Any],
) -> None:
    """Declarative required_alt_when matches ionquant hooks.py across all combinations."""
    spec = _load_synth_spec(
        tmp_path,
        tool_id="synth-quant",
        params=[
            {"name": "perform_ms1quant", "type": "bool", "default": True, "core": True},
            {"name": "perform_isoquant", "type": "bool", "default": False, "core": True},
        ],
        extra={
            "param_rules": {
                "required_alt_when": [
                    {
                        "when": {"perform_ms1quant": False, "perform_isoquant": True},
                        "patterns": ["psm.tsv", "*/psm.tsv"],
                    },
                ],
            },
        },
    )
    expected = checks.required_alt_patterns(TOOL_SPECS["ionquant"], raw_params)
    assert checks.required_alt_patterns(spec, raw_params) == expected
    assert claiming.alt_patterns(spec, raw_params) == expected


def test_claiming_honors_declared_required_alt_when_and_legacy_hook_fallback(tmp_path: Path) -> None:
    """claiming.alt_patterns applies declared param_rules.required_alt_when and falls back to legacy hooks."""
    spec = _load_synth_spec(
        tmp_path,
        tool_id="synth-quant",
        params=[
            {"name": "perform_ms1quant", "type": "bool", "default": True, "core": True},
            {"name": "perform_isoquant", "type": "bool", "default": False, "core": True},
        ],
        extra={
            "outputs": [
                {"pattern": "ion.tsv", "type": "file"},
                {"pattern": "psm.tsv", "type": "file"},
            ],
            "required_any": [["ion.tsv"]],
            "param_rules": {
                "required_alt_when": [
                    {
                        "when": {"perform_ms1quant": False, "perform_isoquant": True},
                        "patterns": ["psm.tsv", "*/psm.tsv"],
                    },
                ],
            },
        },
    )
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    psm = out_dir / "psm.tsv"
    psm.write_text("col\n1\n", encoding="utf-8")

    # Condition met: psm.tsv satisfies required_any via claiming.alt_patterns + claiming.with_alt.
    alt_on = claiming.alt_patterns(spec, {"perform_ms1quant": False, "perform_isoquant": True})
    assert alt_on == ("psm.tsv", "*/psm.tsv")
    assert claiming.missing_required(claiming.with_alt(spec, alt_on), (str(psm),), out_dir) == []

    # Condition not met: psm.tsv alone does not satisfy required_any.
    alt_off = claiming.alt_patterns(spec, {"perform_ms1quant": True, "perform_isoquant": True})
    assert alt_off == ()
    assert claiming.missing_required(claiming.with_alt(spec, alt_off), (str(psm),), out_dir) != []

    # Builtin pack declares param_rules.required_alt_when natively.
    assert claiming.alt_patterns(
        TOOL_SPECS["ionquant"], {"perform_ms1quant": False, "perform_isoquant": True},
    ) == ("psm.tsv", "*/psm.tsv")


# ── default_when behavior and boundary cases ─────────────────────────────────


def test_default_when_preserves_explicit_falsy_values(tmp_path: Path) -> None:
    """Explicit 0, False, and '' are treated as set and must never be overwritten."""
    spec = _load_synth_spec(
        tmp_path,
        params=[
            {"name": "trigger", "type": "bool", "default": False, "core": True},
            {"name": "count", "type": "int", "default_when": {"trigger": True, "value": 10}},
            {"name": "flag", "type": "bool", "default_when": {"trigger": True, "value": True}},
            {"name": "label", "type": "str", "default_when": {"trigger": True, "value": "auto"}},
        ],
    )
    explicit = {"trigger": True, "count": 0, "flag": False, "label": ""}
    res = checks.apply_default_when(spec, explicit)
    assert res.applied == {}
    assert res.trace == ()
    assert res.params == explicit

    # None or missing keys are unset and receive defaults.
    unset = checks.apply_default_when(spec, {"trigger": True, "count": None})
    assert unset.applied == {"count": 10, "flag": True, "label": "auto"}
    assert unset.params["count"] == 10
    assert unset.params["flag"] is True
    assert unset.params["label"] == "auto"


def test_default_when_list_first_match_and_static_default_override(tmp_path: Path) -> None:
    """Ordered default_when list picks the first matching branch and overrides static defaults when unset."""
    spec = _load_synth_spec(
        tmp_path,
        params=[
            {"name": "mode", "type": "enum", "enum_values": ["fast", "deep", "raw"], "default": "raw", "core": True},
            {
                "name": "cutoff",
                "type": "float",
                "default": 0.5,
                "default_when": [
                    {"mode": "fast", "value": 0.05},
                    {"mode": "deep", "value": 0.01},
                ],
            },
        ],
    )
    fast = checks.apply_default_when(spec, {"mode": "fast"})
    assert fast.applied == {"cutoff": 0.05}
    assert fast.trace[0]["from"] == 0.5
    assert fast.trace[0]["to"] == 0.05

    deep = checks.apply_default_when(spec, {"mode": "deep"})
    assert deep.applied == {"cutoff": 0.01}

    # Explicit value equal to static default is still respected and not overwritten.
    explicit = checks.apply_default_when(spec, {"mode": "fast", "cutoff": 0.5})
    assert explicit.applied == {}
    assert explicit.params["cutoff"] == 0.5


def test_default_when_chained_single_pass_no_cycle(tmp_path: Path) -> None:
    """Chained default_when evaluates once in declaration order; mutual triggers never loop."""
    chain_spec = _load_synth_spec(
        tmp_path / "chain",
        params=[
            {"name": "seed", "type": "bool", "default": False, "core": True},
            {"name": "stage_a", "type": "str", "default_when": {"seed": True, "value": "A"}},
            {"name": "stage_b", "type": "str", "default_when": {"stage_a": "A", "value": "B"}},
            {"name": "stage_c", "type": "int", "default_when": {"stage_b": "B", "value": 3}},
        ],
    )
    chained = checks.apply_default_when(chain_spec, {"seed": True})
    assert chained.applied == {"stage_a": "A", "stage_b": "B", "stage_c": 3}

    # Mutual cycle: A depends on B, B depends on A, plus B also triggers on seed.
    # Single pass: A sees B unset -> stays unset; B sees seed -> sets B; does not loop back to A.
    cycle_spec = _load_synth_spec(
        tmp_path / "cycle",
        params=[
            {"name": "seed", "type": "bool", "default": False, "core": True},
            {"name": "alpha", "type": "str", "default_when": {"beta": "on", "value": "from_beta"}},
            {
                "name": "beta",
                "type": "str",
                "default_when": [
                    {"alpha": "from_beta", "value": "from_alpha"},
                    {"seed": True, "value": "on"},
                ],
            },
        ],
    )
    cycled = checks.apply_default_when(cycle_spec, {"seed": True})
    assert cycled.applied == {"beta": "on"}
    assert "alpha" not in cycled.applied


# ── Inter-param rules: requires and conflicts ────────────────────────────────


def test_conflicts_both_filled_by_default_when_raises_error(tmp_path: Path) -> None:
    """Attack: when default_when fills both sides of a conflicts rule, preflight fails closed."""
    spec = _load_synth_spec(
        tmp_path,
        params=[
            {"name": "preset", "type": "str", "core": True},
            {"name": "opt_a", "type": "bool", "default_when": {"preset": "clash", "value": True}},
            {"name": "opt_b", "type": "bool", "default_when": {"preset": "clash", "value": True}},
        ],
        extra={
            "param_rules": {
                "conflicts": [
                    {
                        "params": ["opt_a", "opt_b"],
                        "code": "PARAM_CONFLICT",
                        "message": "opt_a and opt_b cannot both be enabled",
                    },
                ],
            },
        },
    )
    violations = checks.evaluate_param_rules(spec, {"preset": "clash"}, step="step1")
    assert len(violations) == 1
    assert violations[0].code == "PARAM_CONFLICT"
    assert "opt_a and opt_b" in violations[0].message

    with pytest.raises(ParamValidationError) as exc_info:
        _validate_params(spec.name, {"preset": "clash"}, spec=spec)
    assert any(err.get("code") == "PARAM_CONFLICT" for err in exc_info.value.field_errors)

    fake_mzml = tmp_path / "sample.mzML"
    fake_mzml.write_text("<mzML/>", encoding="utf-8")
    with pytest.raises(ParamError, match="opt_a and opt_b"):
        checks.validate_inputs(spec, (fake_mzml,), {"preset": "clash"})

    # Explicitly setting opt_a=False resolves the conflict.
    _validate_params(spec.name, {"preset": "clash", "opt_a": False}, spec=spec)


def test_requires_and_conditional_conflicts_match_checks_style(tmp_path: Path) -> None:
    """requires (with when, at: submit, run_input) and conditional conflicts (with unset) behave like checks.py."""
    spec = _load_synth_spec(
        tmp_path,
        params=[
            {"name": "perform_isoquant", "type": "bool", "default": False, "core": True},
            {"name": "annotation_file", "type": "str"},
            {"name": "labile_mode", "type": "enum", "enum_values": ["off", "nglycan"], "default": "off"},
            {"name": "y_masses", "type": "str", "default": ""},
        ],
        extra={
            "param_rules": {
                "requires": [
                    {
                        "params": ["annotation_file"],
                        "when": {"perform_isoquant": True},
                        "run_input": "annotation",
                        "at": "submit",
                        "code": "MISSING_ANNOTATION",
                        "message": "Step {step} needs an annotation file (labeling: {context.labeling})",
                    },
                ],
                "conflicts": [
                    {
                        "params": ["y_masses"],
                        "when": {"labile_mode": "off"},
                        "unset": ["", "0"],
                        "code": "LABILE_Y_ION_CONTRADICTION",
                        "message": "y_masses ({y_masses}) conflicts with labile_mode=off",
                    },
                ],
            },
        },
    )
    # at: submit is skipped when submitting=False, enforced when submitting=True.
    assert checks.evaluate_param_rules(spec, {"perform_isoquant": True}, step="s1", submitting=False) == []
    sub_v = checks.evaluate_param_rules(
        spec, {"perform_isoquant": True}, step="s1", context={"labeling": "TMT10"}, submitting=True,
    )
    assert len(sub_v) == 1
    assert sub_v[0].code == "MISSING_ANNOTATION"
    assert "Step s1" in sub_v[0].message and "TMT10" in sub_v[0].message

    # Satisfied by run_input or explicit param.
    assert checks.evaluate_param_rules(
        spec, {"perform_isoquant": True}, step="s1", run_inputs={"annotation": "/a.tsv"}, submitting=True,
    ) == []
    assert checks.evaluate_param_rules(
        spec, {"perform_isoquant": True, "annotation_file": "/a.tsv"}, step="s1", submitting=True,
    ) == []

    # Conditional conflict respects unset=['', '0'].
    assert checks.evaluate_param_rules(spec, {"labile_mode": "off", "y_masses": "0"}) == []
    assert checks.evaluate_param_rules(spec, {"labile_mode": "nglycan", "y_masses": "204.08"}) == []
    conf = checks.evaluate_param_rules(spec, {"labile_mode": "off", "y_masses": "204.08"})
    assert len(conf) == 1
    assert conf[0].code == "LABILE_Y_ION_CONTRADICTION"
    assert "204.08" in conf[0].message


# ── Load-time rejection attacks ──────────────────────────────────────────────


@pytest.mark.parametrize(
    ("params_override", "extra_override", "match"),
    [
        (
            [
                {"name": "decoy", "type": "bool", "default": False, "core": True},
                {"name": "cutoff", "type": "float", "default_when": {"ghost_param": True, "value": 0.01}},
            ],
            {},
            "ghost_param",
        ),
        (
            [
                {"name": "decoy", "type": "bool", "default": False, "core": True},
                {"name": "cutoff", "type": "float", "default_when": {"value": 0.01}},
            ],
            {},
            "default_when",
        ),
        (
            [
                {"name": "decoy", "type": "bool", "default": False, "core": True},
                {"name": "cutoff", "type": "float", "default_when": {"decoy": True}},
            ],
            {},
            "value",
        ),
        (
            [{"name": "opt_a", "type": "bool", "default": False, "core": True}],
            {
                "param_rules": {
                    "requires": [
                        {"params": ["missing_target"], "code": "REQ_ERR", "message": "missing"},
                    ],
                },
            },
            "missing_target",
        ),
        (
            [{"name": "opt_a", "type": "bool", "default": False, "core": True}],
            {
                "param_rules": {
                    "requires": [
                        {
                            "params": ["opt_a"],
                            "when": {"no_such_when": True},
                            "code": "REQ_ERR",
                            "message": "missing",
                        },
                    ],
                },
            },
            "no_such_when",
        ),
        (
            [{"name": "opt_a", "type": "bool", "default": False, "core": True}],
            {
                "param_rules": {
                    "conflicts": [
                        {"params": ["opt_a", "no_such_b"], "code": "CONF_ERR", "message": "conflict"},
                    ],
                },
            },
            "no_such_b",
        ),
        (
            [{"name": "opt_a", "type": "bool", "default": False, "core": True}],
            {
                "param_rules": {
                    "conflicts": [
                        {"params": ["opt_a"], "code": "CONF_ERR", "message": "needs two"},
                    ],
                },
            },
            "conflicts",
        ),
        (
            [{"name": "opt_a", "type": "bool", "default": False, "core": True}],
            {
                "param_rules": {
                    "required_alt_when": [
                        {"when": {"ghost_flag": True}, "patterns": ["alt.tsv"]},
                    ],
                },
            },
            "ghost_flag",
        ),
    ],
)
def test_invalid_param_rule_references_rejected_at_load_time(
    tmp_path: Path,
    params_override: list[dict[str, Any]],
    extra_override: dict[str, Any],
    match: str,
) -> None:
    """Attack: referencing undeclared params or malformed rule shapes fails closed at load time."""
    with pytest.raises(ToolpackError, match=match):
        _load_synth_spec(tmp_path, params=params_override, extra=extra_override)


# ── DraftManager pre-submit preflight & visible default recording ────────────


class _CapturingHandle:
    def __init__(self, run_id: str, out_dir: Path) -> None:
        self.run_id = run_id
        self.log_file: str | None = None
        self._out_dir = out_dir
        self._event = asyncio.Event()
        self._event.set()

    @property
    def done(self) -> bool:
        return True

    @property
    def status(self) -> str:
        return "completed"

    async def wait(self, timeout: float | None = None) -> ToolResult:
        now = _utcnow()
        return ToolResult(
            tool="synth-toppic",
            run_id=self.run_id,
            status="completed",
            output_dir=str(self._out_dir),
            output_files=(str(self._out_dir / "out.tsv"),),
            params_used={},
            exit_code=0,
            started_at=now,
            finished_at=now,
            duration_seconds=0.01,
        )

    def cancel(self) -> bool:
        return False

    def get_progress(self) -> None:
        return None


class _CapturingSvc:
    def __init__(self, out_dir: Path) -> None:
        self._out_dir = out_dir
        self.submitted: list[dict[str, Any]] = []

    async def submit(
        self, tool: str, specs: list[Any], out: str, params: dict[str, Any], **kw: Any,
    ) -> _CapturingHandle:
        self.submitted.append({"tool": tool, "params": dict(params)})
        return _CapturingHandle(f"run-{len(self.submitted)}", self._out_dir)

    def list_tools(self) -> list[str]:
        return ["synth-toppic"]


@pytest.mark.asyncio
async def test_draft_manager_preview_and_submit_do_not_persist_default_when(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Conditional defaults stay derived: changing the condition param retracts them cleanly."""
    spec = _load_synth_spec(tmp_path / "packs", tool_id="synth-toppic", params=_toppic_cutoff_params())
    monkeypatch.setitem(TOOL_SPECS, "synth-toppic", spec)
    out_dir = tmp_path / "run-out"
    out_dir.mkdir()
    svc = _CapturingSvc(out_dir)
    store = await make_job_store(tmp_path / "db")
    try:
        tid = "thr-param-rules"
        await seed_thread(store, tid)
        in_file = tmp_path / "in.mzML"
        in_file.write_text("<mzML></mzML>\n", encoding="utf-8")
        parent_id = await store.ensure_dataset_node(str(in_file), tid)
        jm = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
        dm = DraftManager(store=store, job_manager=jm)

        first = await dm.create_draft(
            parent_node_id=parent_id,
            tool="synth-toppic",
            input_specs=[InputSpec(path=str(in_file), input_type=InputType.PRIMARY, name="spectra")],
            params={"decoy": True},
            output_dir=str(out_dir),
            thread_id=tid,
        )
        second = await dm.create_draft(
            parent_node_id=first.node_id,
            tool="synth-toppic",
            input_specs=[],
            params={"decoy": True},
            output_dir=str(out_dir / "step2"),
            thread_id=tid,
        )
        # Pre-submit preview shows conditional defaults without writing them to node.params.
        preview = await dm.preview_run(second.node_id, "to_target")
        assert [s["valid"] for s in preview] == [True, True]
        assert preview[0]["display_params"]["spectrum_cutoff_type"] == "FDR"
        assert preview[0]["display_params"]["spectrum_cutoff_value"] == 0.01

        # run_to_target validates the chain but never persists derived defaults onto either draft.
        report = await dm.run_to_target(second.node_id)
        assert report.blocked_at is None
        node1 = await store.get_node(first.node_id)
        node2 = await store.get_node(second.node_id)
        assert node1 is not None and node1.params == {"decoy": True}
        assert node2 is not None and node2.params == {"decoy": True}

        # Changing the condition param on the remaining DRAFT retracts derived defaults.
        await dm.edit_draft_params(second.node_id, {"decoy": False})
        preview_after = await dm.preview_run(second.node_id, "single")
        assert preview_after[0]["display_params"] == {"decoy": False}
        assert "spectrum_cutoff_type" not in preview_after[0]["display_params"]
        assert "spectrum_cutoff_value" not in preview_after[0]["display_params"]
    finally:
        await store.close()


def test_param_record_and_service_apply_default_when_and_retract_on_change(tmp_path: Path) -> None:
    """param_record.effective and ToolService._normalize_params apply default_when and retract when condition flips."""
    spec = _load_synth_spec(tmp_path, tool_id="synth-toppic", params=_toppic_cutoff_params())

    eff_on = pr.effective(spec, graph={"decoy": True}, params={"decoy": True}, total=8)
    assert eff_on.values["spectrum_cutoff_type"] == "FDR"
    assert eff_on.values["spectrum_cutoff_value"] == 0.01
    assert eff_on.values["proteoform_cutoff_type"] == "FDR"
    assert eff_on.values["proteoform_cutoff_value"] == 0.01
    assert eff_on.run_params == {"decoy": True}
    rec = eff_on.record()
    overrides = {o["k"]: o for o in rec["overrides"]}
    assert set(overrides) == {
        "spectrum_cutoff_type",
        "spectrum_cutoff_value",
        "proteoform_cutoff_type",
        "proteoform_cutoff_value",
    }
    assert overrides["spectrum_cutoff_type"]["reason"] == pr.TOOL_ADJUSTED
    assert overrides["spectrum_cutoff_type"]["by"] == pr.BY_SYSTEM

    # Flipping decoy to False retracts derived cutoffs cleanly.
    eff_off = pr.effective(spec, graph={"decoy": False}, params={"decoy": False}, total=8)
    assert "spectrum_cutoff_type" not in eff_off.values
    assert "spectrum_cutoff_value" not in eff_off.values
    assert eff_off.trace == []

    # Service normalization applies default_when at submit/build time and retracts when False.
    svc = ToolService()
    norm_on, errs_on = svc._normalize_params(spec, {"decoy": True})
    assert errs_on == []
    assert (norm_on["spectrum_cutoff_type"], norm_on["spectrum_cutoff_value"]) == ("FDR", 0.01)
    norm_off, errs_off = svc._normalize_params(spec, {"decoy": False})
    assert errs_off == []
    assert "spectrum_cutoff_type" not in norm_off


@pytest.mark.asyncio
async def test_run_draft_keeps_legacy_behavior_for_undeclared_tools_and_enforces_declared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_draft skips new preflight for tools without default_when/param_rules and enforces it for declared packs."""
    req_spec = _load_synth_spec(
        tmp_path / "packs",
        tool_id="synth-req",
        params=[
            {"name": "enable", "type": "bool", "default": False, "core": True},
            {"name": "token", "type": "str"},
        ],
        extra={
            "param_rules": {
                "requires": [
                    {
                        "params": ["token"],
                        "when": {"enable": True},
                        "at": "submit",
                        "code": "MISSING_TOKEN",
                        "message": "token is required when enable=true",
                    },
                ],
            },
        },
    )
    monkeypatch.setitem(TOOL_SPECS, "synth-req", req_spec)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    svc = _CapturingSvc(out_dir)
    store = await make_job_store(tmp_path / "db")
    try:
        tid = "thr-run-draft-compat"
        await seed_thread(store, tid)
        in_file = tmp_path / "in.mzML"
        in_file.write_text("<mzML></mzML>\n", encoding="utf-8")
        parent_id = await store.ensure_dataset_node(str(in_file), tid)
        jm = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
        dm = DraftManager(store=store, job_manager=jm)

        # Undeclared tool (topfd): legacy DRAFT with schema-invalid params still submits without ParamValidationError.
        legacy_bad = NodeFact(
            node_id="legacy-bad-1",
            root_id=parent_id,
            parent_node_id=parent_id,
            job_group_id=None,
            tool="topfd",
            inputs=[InputSpec(path=str(in_file), input_type=InputType.PRIMARY, name="spectra")],
            params={"max_charge": "not-an-int"},
            status="DRAFT",
            output_dir=str(out_dir / "legacy"),
        )
        await store.insert_node(legacy_bad)
        ref = await dm.run_draft(legacy_bad.node_id)
        assert ref.node_id == legacy_bad.node_id

        # Declared pack with at: submit requires rule: create_draft succeeds, run_draft raises ParamValidationError.
        declared_draft = await dm.create_draft(
            parent_node_id=parent_id,
            tool="synth-req",
            input_specs=[InputSpec(path=str(in_file), input_type=InputType.PRIMARY, name="spectra")],
            params={"enable": True},
            output_dir=str(out_dir / "declared"),
            thread_id=tid,
        )
        with pytest.raises(ParamValidationError) as exc_info:
            await dm.run_draft(declared_draft.node_id)
        assert any(err.get("code") == "MISSING_TOKEN" for err in exc_info.value.field_errors)
    finally:
        await store.close()


def test_pack_without_param_rules_is_noop(tmp_path: Path) -> None:
    """Packs declaring no default_when or param_rules produce zero defaults, violations, or alts."""
    spec = _load_synth_spec(
        tmp_path,
        params=[{"name": "threads", "type": "int", "default": 2, "core": True}],
    )
    res = param_rules.apply_default_when(spec, {"threads": 4})
    assert res.applied == {}
    assert res.trace == ()
    assert res.params == {"threads": 4}
    assert checks.evaluate_param_rules(spec, {"threads": 4}) == []
    assert checks.required_alt_patterns(spec, {"threads": 4}) == ()
