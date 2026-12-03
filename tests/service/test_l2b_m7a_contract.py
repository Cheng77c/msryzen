"""L2b-M7a contract tests: unified threads, default_threads, enums, and peptideprophet prefix."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service import observation
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS

ROOT = Path(__file__).resolve().parents[2]

THREAD_TOOLS = frozenset({
    "crystalc",
    "decoy-database",
    "diann",
    "diatracer",
    "diaumpire",
    "flashdeconv",
    "ionquant",
    "iprophet",
    "maxquant",
    "msbooster",
    "msfragger-closed",
    "mspathfindert",
    "opair",
    "percolator",
    "promex",
    "ptmprophet",
    "ptmshepherd",
    "topfd",
    "toppic",
})
OLD_THREAD_NAMES = ("num_threads", "thread_number", "max_threads", "maxthreads")


def test_tool_service_config_defaults_and_toml_loading(tmp_path: Path) -> None:
    assert ToolServiceConfig().default_threads == 4
    repo_svc = ToolService.from_config_file(ROOT / "tool_service.toml")
    assert repo_svc.config.default_threads == 4

    cfg_path = tmp_path / "custom.toml"
    cfg_path.write_text("[process]\ndefault_threads = 6\n", encoding="utf-8")
    custom_svc = ToolService.from_config_file(cfg_path)
    assert custom_svc.config.default_threads == 6


def test_all_19_thread_tools_unify_on_threads_param() -> None:
    found = {
        name for name, spec in TOOL_SPECS.items()
        if spec.origin == "builtin" and "threads" in spec.param_defs
    }
    assert found == THREAD_TOOLS
    for name in sorted(THREAD_TOOLS):
        spec = TOOL_SPECS[name]
        pdef = spec.param_defs["threads"]
        assert pdef.type == "int", name
        assert pdef.default is None, name
        assert pdef.min_value == 1, name
        assert pdef.effect == "resource", name
        assert pdef.primary is True, (name, pdef.primary)
    for name, spec in TOOL_SPECS.items():
        if spec.origin == "builtin":
            for old_key in OLD_THREAD_NAMES:
                assert old_key not in spec.param_defs, (name, old_key)


@pytest.mark.parametrize("tool_name", sorted(THREAD_TOOLS))
def test_normalize_params_injects_default_threads_and_enforces_min_1(tool_name: str) -> None:
    spec = TOOL_SPECS[tool_name]
    svc_default = ToolService(ToolServiceConfig())
    norm, errors = svc_default._normalize_params(spec, {})
    assert not [e for e in errors if e.field == "threads"], errors
    assert norm["threads"] == 4

    norm_none, errors_none = svc_default._normalize_params(spec, {"threads": None})
    assert not [e for e in errors_none if e.field == "threads"], errors_none
    assert norm_none["threads"] == 4

    svc_six = ToolService(ToolServiceConfig(default_threads=6))
    norm_six, _ = svc_six._normalize_params(spec, {})
    assert norm_six["threads"] == 6

    _, err_zero = svc_default._normalize_params(spec, {"threads": 0})
    assert any(e.field == "threads" and e.code == "INVALID_PARAM" for e in err_zero), err_zero


def test_promex_observation_and_escape_hatch_aliases_use_threads(tmp_path: Path) -> None:
    raw = tmp_path / "run.raw"
    raw.write_bytes(b"x")
    argv = list(TOOL_SPECS["promex"].build_command(
        {"binary_path": "promex", "threads": 5},
        (raw,),
        tmp_path / "out",
    ))
    assert argv[argv.index("-MaxThreads") + 1] == "5"

    assert dict(TOOL_SPECS["msbooster"].escape_hatches[0].aliases)["numThreads"] == "threads"
    assert dict(TOOL_SPECS["msfragger-closed"].escape_hatches[0].aliases)["num_threads"] == "threads"

    assert observation._env("toppic", None, {"threads": 6}, None)["threads"] == 6
    assert "threads" not in observation._env("toppic", None, {"thread_number": 6, "num_threads": 6}, None)


def test_enum_type_fixes_and_peptideprophet_output_prefix(tmp_path: Path) -> None:
    assert TOOL_SPECS["msfragger-closed"].param_defs["output_format"].type == "enum"
    assert TOOL_SPECS["philosopher-database"].param_defs["enzyme"].type == "enum"

    pp = TOOL_SPECS["peptideprophet"]
    assert pp.param_defs["output_prefix"].default == "interact"
    pep = tmp_path / "r1.pepXML"
    pep.write_text("<msms_pipeline_analysis/>", encoding="utf-8")
    fas = tmp_path / "db.fasta"
    fas.write_text(">rev_x\nPEPTIDE\n", encoding="utf-8")
    plan = pp.build_command({"binary_path": "/opt/philosopher"}, (pep, fas), tmp_path / "out")
    argv = list(plan.main[1].argv)
    assert argv[argv.index("--output") + 1] == "interact"
