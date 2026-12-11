"""R2 review red tests for ME: platform-reserved directories in stage_as and real staging."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import staging
from topdown_agent.service.execution import stage
from topdown_agent.service.execution.staging_io import _prepare_inputs
from topdown_agent.service.packs import loader as pack_loader
from topdown_agent.service.specs import InputRole, ToolSpec
from topdown_agent.service.toolpacks import ToolpackError


def _write_file(path: Path, text: str = "payload\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _make_suite(root: Path, inputs: list[dict[str, Any]]) -> Path:
    suite_dir = root / "synth-r2" / "1.0.0"
    tool_dir = suite_dir / "tools" / "r2-tool"
    scripts_dir = tool_dir / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    suite = {
        "pack_schema": 1,
        "id": "synth-r2",
        "version": "1.0.0",
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {"linux-64": {"source": "link"}, "win-64": {"source": "link"}},
    }
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(suite, sort_keys=False), encoding="utf-8")
    meta = {
        "id": "r2-tool",
        "label": "R2 Reserved Dir Test",
        "summary": "Synthetic pack testing reserved output directories in stage_as",
        "family": ["convert"],
        "binary": {"program": "python"},
        "supported_input_extensions": [".dat"],
        "inputs": inputs,
        "outputs": [{"pattern": "out.json", "type": "file", "required": True}],
        "params": [{"name": "db_path", "type": "str", "required": False, "core": True, "description": "db"}],
        "run": {"form": "wrapper", "script": "scripts/run.py"},
    }
    (tool_dir / "meta.yml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    (scripts_dir / "run.py").write_text("import sys; sys.exit(0)\n", encoding="utf-8")
    return suite_dir


@pytest.mark.parametrize(
    "bad_stage_as",
    [
        ".run/staged-fake.json",
        ".run/staging-created.json",
        ".run",
        "./.run/readonly.json",
        ".RUN/fake.json",
        ".staging-legacy/old.dat",
        ".staging-inputs/hijack.dat",
    ],
)
@pytest.mark.parametrize("slot_kind", ["param", "positional"])
def test_r2_p0_load_refuses_reserved_platform_dirs_in_stage_as(
    tmp_path: Path, bad_stage_as: str, slot_kind: str,
) -> None:
    if slot_kind == "param":
        inputs = [
            {"role": "spectra", "type": "file", "extensions": [".dat"], "place": "real"},
            {
                "role": "database", "type": "file", "extensions": [],
                "as": "param:db_path", "place": "real", "stage_as": bad_stage_as,
            },
        ]
    else:
        inputs = [
            {"role": "spectra", "type": "file", "extensions": [".dat"], "place": "real", "stage_as": bad_stage_as},
        ]
    suite_dir = _make_suite(tmp_path / "packs", inputs)
    with pytest.raises(ToolpackError, match="(?i)reserved"):
        pack_loader.load_suite(suite_dir, origin="workspace", strict=True)


@pytest.mark.parametrize(
    "bad_name",
    [
        ".run/staged-fake.json",
        ".run/staging-created.json",
        ".run",
        ".RUN/fake.json",
        ".staging-legacy/old.dat",
        ".staging-inputs/hijack.dat",
    ],
)
def test_r2_p0_runtime_refuses_reserved_platform_dirs_in_real_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_name: str,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    src = _write_file(ws / "in" / "evil.dat", "FORGED")
    out = ws / ".msryzen" / "runs" / "node1"
    out.mkdir(parents=True)

    with pytest.raises(staging.RemovalRefused, match="(?i)reserved"):
        stage.stage_real_input(src, out, name=bad_name)
    assert not (out / ".run").exists()
    assert not (out / ".staging-legacy").exists()
    assert not (out / ".staging-inputs").exists()

    spec = ToolSpec(
        name="r2-tool",
        default_binary="python",
        version="1.0",
        supported_input_extensions=(".dat",),
        inputs=(InputRole(role="spectra", extensions=(".dat",), place="real"),),
        param_defs={},
        expected_output_patterns=(),
        build_command=lambda *a: [],
    )
    ispec = InputSpec(path=str(src), input_type=InputType.PRIMARY, name=src.name, staged_as=bad_name)
    with pytest.raises(staging.RemovalRefused, match="(?i)reserved"):
        _prepare_inputs(spec, (ispec,), out, workspace_root=ws)
    assert not (out / ".run").exists()
