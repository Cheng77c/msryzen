"""D148: what a pack names on disk stays in the run directory, and the preview
writes nothing and runs nothing.

The preview (`ToolService.validate`) runs before any approval, for packs the
agent wrote into its own workspace. Measured before the fix: a pack whose
`config.filename` was `../../escape.txt` or an absolute path got that file
written by the service process during the preview, and a `steps` pack's
`prepare: [init_workspace]` ran the binary the pack declared.
"""
from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import uuid
from pathlib import Path

import pytest
import yaml

from tests import _trust_doubles
from topdown_agent.service import hookkit, trust
from topdown_agent.service.declarative import DeclarationError, contained_path, render_config
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.execution.staging_io import _stage_with_name
from topdown_agent.service.service import ToolService
from tests._links import symlink_or_skip
from topdown_agent.service.toolpacks import ToolpackError, load_workspace_pack

from .preview_spy import forbid_side_effects
from tests.service._toolyaml import write_tool_yaml


def _manifest(name: str, *, command: dict | None = None, adapter: dict | None = None,
              binary: str = _trust_doubles.STAND_IN, inputs: list | None = None) -> dict:
    data = {
        "schema_version": 1, "name": name, "version": "1.0",
        "default_binary": binary,
        "supported_input_extensions": [".fasta"],
        "expected_output_patterns": ["*.out"],
        "params": [{"name": "threads", "type": "int", "default": 1,
                    "primary": True, "description": "threads"}],
    }
    if command is not None:
        data["command"] = command
    if adapter is not None:
        data["adapter"] = adapter
    if inputs is not None:
        data["inputs"] = inputs
    return data


def _write(ws: Path, data: dict) -> None:
    d = ws / ".msryzen" / "toolpacks" / data["name"]
    d.mkdir(parents=True, exist_ok=True)
    write_tool_yaml(d, yaml.safe_dump(data, sort_keys=False))


def _config_cmd(filename: str, *, output: str = "{stem}.out", fmt: str = "json") -> dict:
    return {
        "inputs": [{"role": "database", "extensions": [".fasta"], "config_only": True}],
        "output": {"name": output, "flag": "-o"},
        "config": {"filename": filename, "flag": "-c", "format": fmt,
                   "fields": [{"key": "db", "from": "input:database"},
                              {"key": "tag", "from": "param:tag"}]},
    }


@pytest.fixture(autouse=True)
def _confirmed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The packs' program exists and is confirmed, as on a user's Windows machine
    (§5.1 rule 1; tests/_trust_doubles.py). The matrix itself stays on there."""
    _trust_doubles.confirm(monkeypatch, tmp_path / "trust-records", _trust_doubles.STAND_IN)


def _fake_binary(tmp_path: Path) -> tuple[Path, Path]:
    """A program that appends its arguments to a marker file, confirmed.

    Windows runs no `#!` script; a batch file is its program of that kind. It
    and its marker sit in a directory made the product's way, not in pytest's
    0o700 tree: under an elevated caller that tree belongs to Administrators,
    which the launcher's restricted token cannot use (see
    tests/service/test_runner_step_plan.py, `tmp_path`)."""
    if sys.platform == "win32":
        home = Path(tempfile.gettempdir()) / "td-fakebin" / f"{tmp_path.name}-{uuid.uuid4().hex[:6]}"
        os.makedirs(home)
        marker = home / "binary-ran.txt"
        fake = home / "fakebin.cmd"
        fake.write_text(f'@echo %*>> "{marker}"\r\n')
    else:
        marker = tmp_path / "binary-ran.txt"
        fake = tmp_path / "fakebin.sh"
        fake.write_text(f"#!/bin/sh\necho \"$@\" >> {marker}\n")
        fake.chmod(0o755)
    trust.confirm(str(fake))
    return fake, marker


# ── load time ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("filename", [
    "../../escape.txt", "sub/../../escape.txt", "/tmp/escape.txt",
    "C:escape.txt", "C:\\escape.txt", "\\\\host\\share\\x", "..\\escape.txt",
    "", ".", "a\nb.json",
])
def test_a_config_filename_that_leaves_the_run_directory_never_loads(tmp_path, filename):
    _write(tmp_path, _manifest("p", command=_config_cmd(filename)))
    with pytest.raises(ToolpackError, match="command.config.filename"):
        load_workspace_pack(tmp_path, "p")


@pytest.mark.parametrize("filename", ["conf.json", "sub/conf.json", "a.b.params"])
def test_a_relative_config_filename_still_loads(tmp_path, filename):
    _write(tmp_path, _manifest("p", command=_config_cmd(filename)))
    assert load_workspace_pack(tmp_path, "p") is not None


@pytest.mark.parametrize("name", ["../{stem}.out", "/tmp/{stem}.out", "..\\{stem}.out"])
def test_an_output_name_that_leaves_the_run_directory_never_loads(tmp_path, name):
    _write(tmp_path, _manifest("p", command=_config_cmd("conf.json", output=name)))
    with pytest.raises(ToolpackError, match="command.output.name"):
        load_workspace_pack(tmp_path, "p")


def test_a_stage_as_that_leaves_the_run_directory_never_loads(tmp_path):
    cmd = {"inputs": [{"role": "database", "extensions": [".fasta"]}],
           "output": {"name": "{stem}.out", "flag": "-o"}}
    _write(tmp_path, _manifest("p", command=cmd, inputs=[
        {"role": "database", "extensions": [".fasta"], "stage_as": "../{stem:database}.x"}]))
    with pytest.raises(ToolpackError, match="stage_as"):
        load_workspace_pack(tmp_path, "p")


def test_a_config_key_with_a_line_break_never_loads(tmp_path):
    cmd = _config_cmd("conf.params", fmt="keyvalue")
    cmd["config"]["fields"][0]["key"] = "db\nextra_setting"
    _write(tmp_path, _manifest("p", command=cmd))
    with pytest.raises(ToolpackError, match="line break"):
        load_workspace_pack(tmp_path, "p")


# ── write time (the second check) ───────────────────────────────────────────

def test_a_symlink_in_the_run_directory_does_not_carry_the_config_out(tmp_path):
    """The textual check cannot see a link already in the directory."""
    run, outside = tmp_path / "run", tmp_path / "outside"
    run.mkdir(), outside.mkdir()
    symlink_or_skip(run / "link", outside)
    cfg = {"filename": "link/conf.json", "fields": [{"key": "a", "from": "const:1"}]}
    with pytest.raises(DeclarationError, match="resolves outside"):
        render_config(cfg, {}, {}, run)
    assert list(outside.iterdir()) == []


def test_contained_path_returns_the_unresolved_path(tmp_path):
    """The argv must keep showing the path it always showed."""
    assert contained_path(tmp_path, "sub/x.json", "w") == tmp_path / "sub" / "x.json"


def test_a_staged_name_that_leaves_the_run_directory_is_refused(tmp_path):
    src = tmp_path / "in.fasta"
    src.write_text(">a\nA\n")
    run = tmp_path / "run"
    run.mkdir()
    with pytest.raises(DeclarationError, match="staged_as"):
        _stage_with_name(src, run, "../escape.fasta")
    assert not (tmp_path / "escape.fasta").exists()


@pytest.mark.parametrize("value", ["a\nevil = 1", "a\revil = 1"])
def test_a_value_with_a_line_break_cannot_add_config_lines(tmp_path, value):
    cfg = {"filename": "c.params", "format": "keyvalue",
           "fields": [{"key": "tag", "from": "param:tag"}]}
    with pytest.raises(DeclarationError, match="line break"):
        render_config(cfg, {}, {"tag": value}, tmp_path)
    assert not (tmp_path / "c.params").exists()


def test_a_template_value_with_a_line_break_cannot_add_config_lines(tmp_path):
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "t.params").write_text("tag = x\nother = 2\n")
    cfg = {"filename": "c.params", "template": "t.params",
           "fields": [{"key": "tag", "from": "param:tag"}]}
    with pytest.raises(DeclarationError, match="line break"):
        render_config(cfg, {}, {"tag": "y\nother = 3"}, tmp_path / "run", pack)


def test_a_plain_value_still_renders(tmp_path):
    cfg = {"filename": "c.params", "format": "keyvalue",
           "fields": [{"key": "tag", "from": "param:tag"}]}
    out = render_config(cfg, {}, {"tag": "rev_"}, tmp_path)
    assert out.read_text() == "tag = rev_\n"


# ── the preview writes nothing and runs nothing ─────────────────────────────

def _listing(d: Path) -> set[str]:
    return {str(p.relative_to(d)) for p in d.rglob("*")}


def test_previewing_a_config_pack_writes_no_file(tmp_path):
    ws = tmp_path / "ws"
    (ws / ".msryzen" / "toolpacks").mkdir(parents=True)
    fasta = ws / "db.fasta"
    fasta.write_text(">p\nPEPTIDE\n")
    _write(ws, _manifest("legit", command=_config_cmd("conf.json")))
    before = _listing(tmp_path)
    with forbid_side_effects() as events:
        r = asyncio.run(ToolService().validate("legit", [str(fasta)], {}, workspace=ws))
    assert r.valid, r.errors
    out = Path("__output_dir__")
    assert list(r.command_preview)[1:] == ["-c", str(out / "conf.json"),
                                           "-o", str(out / "db.out")]
    assert events == []
    assert _listing(tmp_path) == before


def test_the_same_pack_still_writes_its_config_when_it_runs(tmp_path):
    """Positive control: the preview switch, not a broken renderer, is what
    kept the file off the disk above."""
    _write(tmp_path, _manifest("legit", command=_config_cmd("conf.json")))
    spec = load_workspace_pack(tmp_path, "legit")
    fasta = tmp_path / "db.fasta"
    fasta.write_text(">p\nPEPTIDE\n")
    run = tmp_path / "run"
    run.mkdir()
    spec.build_command({"binary_path": "/bin/true"}, (fasta,), run)
    assert (run / "conf.json").is_file()
    with hookkit.preview():
        run2 = tmp_path / "run2"
        run2.mkdir()
        spec.build_command({"binary_path": "/bin/true"}, (fasta,), run2)
    assert list(run2.iterdir()) == []


def test_previewing_a_steps_pack_does_not_run_its_binary(tmp_path):
    fake, marker = _fake_binary(tmp_path)
    ws = tmp_path / "ws"
    (ws / ".msryzen" / "toolpacks").mkdir(parents=True)
    fasta = ws / "db.fasta"
    fasta.write_text(">p\nPEPTIDE\n")
    _write(ws, _manifest("steps-init", binary=str(fake), adapter={
        "kind": "steps", "inputs": {"fasta": {"suffixes": [".fasta"]}},
        "prepare": ["init_workspace", {"stage": "fasta"}],
        "steps": [{"args": ["binary", "input:fasta"]}]}))
    with forbid_side_effects() as events:
        r = asyncio.run(ToolService().validate("steps-init", [str(fasta)], {}, workspace=ws))
    assert r.valid, r.errors
    assert not marker.exists()
    assert events == []
    # Positive control: the same prepare step does run — when the plan runs.
    # Building it (preview or not) starts nothing; the runner executes it.
    from topdown_agent.service import stepplan

    spec = load_workspace_pack(ws, "steps-init")
    run = tmp_path / "run"
    run.mkdir()
    plan = spec.build_command({"binary_path": str(fake)}, (fasta,), run)
    assert not marker.exists()
    for step in plan.steps:
        if isinstance(step, stepplan.Run) and step.prepare:
            hookkit.run_step_now(step)
        elif not isinstance(step, stepplan.Run):
            stepplan.do_local(step)
    assert marker.read_text().startswith("workspace --init")


@pytest.mark.parametrize("tool,names", [
    ("philosopher-database", ["db.fasta"]),
    ("peptideprophet", ["x.pepXML", "db.fasta"]),
    ("philosopher-report", ["interact-x.pep.xml", "db.fasta"]),
])
def test_previewing_an_in_tree_philosopher_step_starts_no_process(tmp_path, tool, names):
    """specs.py guarded these with `output_dir.exists()`, believing the preview
    hands over a directory that does not exist; validate's mkdtemp does exist."""
    fake, marker = _fake_binary(tmp_path)
    ws = tmp_path / "ws"
    ws.mkdir()
    fasta = ">p\nPEPTIDE\n" if tool == "philosopher-database" else ">p\nPEPTIDE\n>rev_p\nEDITPEP\n"
    (ws / "db.fasta").write_text(fasta)
    for n in names:
        if n != "db.fasta":
            (ws / n).write_text("<msms_pipeline_analysis></msms_pipeline_analysis>\n")
    svc = ToolService(ToolServiceConfig(binaries={tool: ToolBinaryConfig(binary=str(fake))}))
    with forbid_side_effects() as events:
        r = asyncio.run(svc.validate(tool, [str(ws / n) for n in names], {}))
    assert r.valid, r.errors
    assert r.command_preview
    assert not marker.exists(), marker.read_text()
    assert events == []
