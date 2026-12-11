"""Regression guards for AutoSearch v1 tool role resolution, disabled tools, and FDR fail-closed."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from topdown_agent.runtime.experimentalist import fdr, tool_roles
from topdown_agent.runtime.experimentalist.config import RunConfig
from topdown_agent.service import tool_settings
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.workspace import layout

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _write_disabled_settings(ws: Path, disabled: list[str]) -> Path:
    reg = ws / layout.REGISTRY_DIR
    reg.mkdir(parents=True, exist_ok=True)
    (reg / tool_settings.SETTINGS_FILE).write_text(
        json.dumps({"schema_version": 1, "disabled": disabled}),
        encoding="utf-8",
    )
    return reg


def _subproc_env(ws: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["STUDIO_WORKSPACE"] = str(ws)
    env["PYTHONPATH"] = str(_REPO_ROOT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _write_user_converter_pack(ws: Path, name: str = "aaa-conv") -> None:
    reg = ws / layout.REGISTRY_DIR
    suite_dir = reg / tool_settings.USER_PACKS_SUBDIR / name / "1.0.0"
    tool_dir = suite_dir / "tools" / name
    tool_dir.mkdir(parents=True, exist_ok=True)
    suite_doc = {
        "pack_schema": 1,
        "id": name,
        "version": "1.0.0",
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {"linux-64": {"source": "link"}, "win-64": {"source": "link"}},
        "requires_types": ["_formats>=1"],
    }
    meta_doc = {
        "id": name,
        "label": "AAA Conv",
        "summary": "Synthetic user converter pack",
        "family": ["convert", "top-down"],
        "capabilities": ["format_converter"],
        "binary": {"program": name},
        "supported_input_extensions": [".raw"],
        "inputs": [{"role": "raw", "type": "raw", "extensions": [".raw"]}],
        "outputs": [{"pattern": "*.mzML", "type": "mzml", "required": True}],
        "params": [
            {"name": "threads", "type": "int", "default": 1, "core": True, "min": 1, "description": "Threads"},
        ],
        "run": {
            "form": "steps",
            "kind": "steps",
            "steps": {
                "inputs": {"raw": {"suffixes": [".raw"], "required": True}},
                "steps": [{"args": ["binary", "present:-t=str:threads", "input_rel:raw"]}],
                "chain": "none",
            },
        },
    }
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(suite_doc, sort_keys=False), encoding="utf-8")
    (tool_dir / "meta.yml").write_text(yaml.safe_dump(meta_doc, sort_keys=False), encoding="utf-8")


def _minimal_v1_config_dict(tmp_path: Path, *, mode: str) -> dict[str, Any]:
    fasta = tmp_path / "db.fasta"
    fasta.write_text(">sp|P00001|TEST\nMSEQ\n", encoding="utf-8")
    data: dict[str, Any] = {
        "fasta_path": str(fasta),
        "mode": mode,
        "budget": {"max_cpu_hours": 1.0, "max_wall_clock_hours": 1.0, "max_disk_gb": 1.0},
    }
    if mode == "toppic":
        msalign = tmp_path / "sample_ms2.msalign"
        msalign.write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")
        data["dataset_path"] = str(msalign)
    else:
        mzml = tmp_path / "sample.mzML"
        mzml.write_text("<mzML/>", encoding="utf-8")
        data["mzml_path"] = str(mzml)
    return data


def test_importing_tool_roles_is_lazy_and_does_not_call_registry_view(tmp_path: Path) -> None:
    code = (
        "import topdown_agent.service.registry as reg\n"
        "def _boom(*a, **kw): raise AssertionError('registry.view called on import')\n"
        "reg.view = _boom\n"
        "import topdown_agent.runtime.experimentalist.tool_roles as tr\n"
        "assert tr._resolve_roles.cache_info().currsize == 0\n"
        "print('OK')\n"
    )
    res = subprocess.run([sys.executable, "-c", code], env=_subproc_env(tmp_path), capture_output=True, text=True)
    assert res.returncode == 0, f"stderr:\n{res.stderr}"
    assert res.stdout.strip() == "OK"


@pytest.mark.parametrize("disabled", [["toppic"], ["msconvert"], ["toppic", "msconvert"]])
def test_disabled_toppic_or_msconvert_does_not_crash_agent_tools_import(
    tmp_path: Path, disabled: list[str],
) -> None:
    _write_disabled_settings(tmp_path, disabled)
    code = (
        "import topdown_agent.agent.tools\n"
        "from topdown_agent.runtime.experimentalist import tool_roles, knobs\n"
        "print(tool_roles.SEARCH_TOOL, tool_roles.DECONV_TOOL, tool_roles.CONVERTER_TOOL, len(knobs.KNOBS))\n"
    )
    res = subprocess.run([sys.executable, "-c", code], env=_subproc_env(tmp_path), capture_output=True, text=True)
    assert res.returncode == 0, f"import crashed when disabled={disabled}:\n{res.stderr}"
    assert res.stdout.strip() == "toppic topfd msconvert 24"


@pytest.mark.parametrize(
    ("disabled", "mode"),
    [(["toppic"], "toppic"), (["toppic"], "joint"), (["topfd"], "joint"), (["topfd"], "topfd")],
)
def test_submitting_autosearch_rejects_disabled_pipeline_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disabled: list[str], mode: str,
) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    _write_disabled_settings(tmp_path, disabled)
    data = _minimal_v1_config_dict(tmp_path, mode=mode)
    with pytest.raises(ValueError, match=r"停用|disabled|not available"):
        RunConfig.from_dict(data)


def test_disabled_topfd_does_not_fallback_to_flashdeconv_and_missing_deconv_fails_closed(tmp_path: Path) -> None:
    _write_disabled_settings(tmp_path, ["topfd"])
    code = (
        "from topdown_agent.runtime.experimentalist import tool_roles, knobs\n"
        "print(tool_roles.DECONV_TOOL, len(knobs.TOPFD_KNOBS))\n"
    )
    res = subprocess.run([sys.executable, "-c", code], env=_subproc_env(tmp_path), capture_output=True, text=True)
    assert res.returncode == 0, f"stderr:\n{res.stderr}"
    assert res.stdout.strip() == "topfd 18"

    specs_without_topfd = {k: v for k, v in TOOL_SPECS.items() if k != "topfd"}
    assert "flashdeconv" in specs_without_topfd
    with pytest.raises(LookupError):
        tool_roles._find_deconv_tool(specs_without_topfd, None)


def test_user_pack_aaa_conv_cannot_hijack_converter_or_pipeline_roles(tmp_path: Path) -> None:
    _write_user_converter_pack(tmp_path, "aaa-conv")
    code = (
        "from topdown_agent.service import registry\n"
        "from topdown_agent.runtime.experimentalist import tool_roles\n"
        "v = registry.view(None)\n"
        "assert 'aaa-conv' in v.tools, f'user pack not loaded: {v.invalid}'\n"
        "print(tool_roles.CONVERTER_TOOL)\n"
    )
    res = subprocess.run([sys.executable, "-c", code], env=_subproc_env(tmp_path), capture_output=True, text=True)
    assert res.returncode == 0, f"stderr:\n{res.stderr}"
    assert res.stdout.strip() == "msconvert"

    fake_user_conv = SimpleNamespace(
        origin="user",
        capabilities=("format_converter",),
        outputs=(SimpleNamespace(type="mzml"),),
    )
    merged = {"aaa-conv": fake_user_conv, **TOOL_SPECS}
    conv_id, _spec = tool_roles._find_converter_tool(merged)
    assert conv_id == "msconvert"


@pytest.mark.parametrize("bad_tuning", [{}, {"comparability_locks": {"locked": []}}])
def test_fdr_policy_fails_closed_when_tuning_or_locks_missing(
    monkeypatch: pytest.MonkeyPatch, bad_tuning: dict[str, Any],
) -> None:
    monkeypatch.setattr(fdr, "pack_tuning", lambda _tid: bad_tuning)
    with pytest.raises(RuntimeError, match="comparability_locks"):
        fdr._forced_flags_from_tuning()
