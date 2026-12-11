"""Per-suite tests split from tests/runtime/test_p2q4_fix1.py."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from tests.packs.msfragger.test_wrapper import JAR, load_wrapper_module
from topdown_agent.runtime import param_record as pr
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import toolsandbox
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import TOOL_SPECS


def _fragger_file(params: dict) -> dict[str, str]:
    """What MSFragger's parameter file says, as the product renders it."""
    text = load_wrapper_module().render_params(params, "/db.fasta", int(params.get("threads", 8)))
    return {k.strip(): v.strip() for k, v in (l.split("=", 1) for l in text.splitlines() if "=" in l)}


async def _run_fake_msfragger(tmp_path: Path, extra_params: dict) -> tuple[object, dict[str, str]]:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    db = in_dir / "db.fasta"
    db.write_text(">sp|P1|T\nACDEFGHIK\n>rev_sp|P1|D\nKIHGFEDCA\n", encoding="utf-8")
    mzml = in_dir / "a.mzML"
    mzml.write_text("<mzML/>", encoding="utf-8")
    fake_java = tmp_path / "fake-java.sh"
    fake_java.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        "params_file = pathlib.Path(sys.argv[sys.argv.index('-jar') + 2])\n"
        "(params_file.parent / 'a.pepXML').write_text('<msms_pipeline_analysis/>')\n"
        "(params_file.parent / 'a.pin').write_text('SpecId\\n')\n",
        encoding="utf-8",
    )
    fake_java.chmod(0o755)
    cfg = ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)
    res = await run_tool_process(
        TOOL_SPECS["msfragger-closed"],
        (InputSpec(path=str(mzml), input_type=InputType.PRIMARY, name="spectra"),),
        out_dir,
        {
            "binary_path": JAR,
            "launcher_path": str(fake_java),
            "database_path": str(db),
            "ram_gb": 8,
            "run_id": "msf-p2q4",
            "_workspace_root": str(tmp_path),
            **extra_params,
        },
        cfg,
    )
    rendered = {
        k.strip(): v.strip()
        for line in (out_dir / "fragger.params").read_text(encoding="utf-8").splitlines()
        if "=" in line
        for k, v in (line.split("=", 1),)
    }
    return res, rendered

def test_extra_params_cannot_raise_a_thread_count_above_the_cap_behind_the_records_back() -> None:
    spec = TOOL_SPECS["msfragger-closed"]
    graph = {"threads": 4, "extra_params": "num_threads = 99"}
    eff = pr.effective(spec, graph=graph, params=dict(graph), total=8)
    assert eff.values["threads"] == 8
    assert _fragger_file(eff.run_params)["num_threads"] == "8"             # the file agrees
    caps = [o for o in eff.trace if o["reason"] == "RESOURCE_CAP"]
    assert [(o["k"], o["from"], o["to"]) for o in caps] == [("threads", 99, 8)]

def test_extra_params_that_rewrite_a_declared_parameter_are_the_effective_value_with_their_reason() -> None:
    spec = TOOL_SPECS["msfragger-closed"]
    graph = {"calibrate_mass": 2, "extra_params": "calibrate_mass = 0"}
    eff = pr.effective(spec, graph=graph, params=dict(graph), total=8)
    assert eff.values["calibrate_mass"] == 0
    assert _fragger_file(eff.run_params)["calibrate_mass"] == "0"
    o = next(o for o in eff.trace if o["k"] == "calibrate_mass")
    assert (o["from"], o["to"], o["reason"], o["by"]) == (2, 0, "EXTRA_PARAMS", "user")

def test_the_dia_rewrite_of_isotope_error_reaches_params_used_so_the_record_can_say_it() -> None:
    """The renderer forces isotope_error to 0 for DIA unless extra_params sets isotope_error."""
    params = {"data_type": 1, "isotope_error": "0/1/2"}
    _fragger_file(params)
    assert params["isotope_error"] == "0"

    kept = {"data_type": 1, "isotope_error": "0/1/2", "extra_params": "isotope_error = 0/1"}
    rendered = _fragger_file(kept)
    assert rendered["isotope_error"] == "0/1"
    assert kept["isotope_error"] == "0/1/2"


@pytest.mark.asyncio
async def test_dia_run_tool_process_records_tool_adjusted_isotope_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real run_tool_process propagates the DIA isotope_error rewrite into params_used and TOOL_ADJUSTED."""
    monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    spec = TOOL_SPECS["msfragger-closed"]
    graph = {"data_type": 1, "isotope_error": "0/1/2", "extra_params": "calibrate_mass = 0"}
    eff = pr.effective(spec, graph=graph, params=dict(graph), total=64)
    res, rendered = await _run_fake_msfragger(tmp_path, dict(eff.run_params))
    assert res.status == "completed", res.error_message
    assert rendered["isotope_error"] == "0"
    assert res.params_used["isotope_error"] == "0"
    adj = pr.tool_adjustments(eff.values, res.params_used, declared=spec.param_defs, overrides=eff.trace)
    assert any(o["k"] == "isotope_error" and o["to"] == "0" and o["reason"] == "TOOL_ADJUSTED" for o in adj), adj


@pytest.mark.asyncio
async def test_dia_run_tool_process_preserves_extra_params_isotope_error_and_dda_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real run_tool_process does not emit TOOL_ADJUSTED when extra_params sets isotope_error or data_type=0."""
    monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    spec = TOOL_SPECS["msfragger-closed"]

    graph_iso = {"data_type": 1, "isotope_error": "0/1/2", "extra_params": "isotope_error = 0/1"}
    eff_iso = pr.effective(spec, graph=graph_iso, params=dict(graph_iso), total=64)
    res_iso, rendered_iso = await _run_fake_msfragger(tmp_path / "iso", dict(eff_iso.run_params))
    assert res_iso.status == "completed", res_iso.error_message
    assert rendered_iso["isotope_error"] == "0/1"
    assert res_iso.params_used["isotope_error"] == "0/1/2"
    adj_iso = pr.tool_adjustments(
        eff_iso.values, res_iso.params_used, declared=spec.param_defs, overrides=eff_iso.trace,
    )
    assert not any(o["k"] == "isotope_error" for o in adj_iso), adj_iso

    graph_dda = {"data_type": 1, "isotope_error": "0/1/2", "extra_params": "data_type = 0"}
    eff_dda = pr.effective(spec, graph=graph_dda, params=dict(graph_dda), total=64)
    res_dda, rendered_dda = await _run_fake_msfragger(tmp_path / "dda", dict(eff_dda.run_params))
    assert res_dda.status == "completed", res_dda.error_message
    assert rendered_dda["isotope_error"] == "0/1/2"
    assert res_dda.params_used["isotope_error"] == "0/1/2"
    adj_dda = pr.tool_adjustments(
        eff_dda.values, res_dda.params_used, declared=spec.param_defs, overrides=eff_dda.trace,
    )
    assert not any(o["k"] == "isotope_error" for o in adj_dda), adj_dda

def test_the_effective_values_are_normalised_the_way_the_service_does_it() -> None:
    spec = TOOL_SPECS["msfragger-closed"]
    eff = pr.effective(spec, graph={"threads": "4"}, params={"threads": "4"}, total=8)
    assert eff.values["threads"] == 4 and isinstance(eff.values["threads"], int)
