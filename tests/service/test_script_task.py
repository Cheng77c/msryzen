"""Script tasks (design §10.3): a workspace toolpack runs a script it carries.

The script sits under the pack's `scripts/`, is named by a `script:` piece in
a steps adapter, and only ever runs as a subprocess inside the sandbox — the
registry never imports it. The pack directory is mounted read-only so the
interpreter can reach the script; nothing else about the sandbox changes.
"""
from __future__ import annotations


from pathlib import Path

import pytest
import yaml

from topdown_agent.runtime.models import InputSpec, InputType
from tests._links import symlink_or_skip
from topdown_agent.service import toolsandbox
from topdown_agent.service.service import ToolService
from topdown_agent.service.toolpacks import ToolpackError, load_workspace_pack
from tests.service._toolyaml import write_tool_yaml

needs_bwrap = pytest.mark.skipif(not toolsandbox.available(), reason="bubblewrap not installed")

QC = (
    "import sys\n"
    "from pathlib import Path\n"
    "src, out = Path(sys.argv[1]), Path(sys.argv[2])\n"
    "rows = src.read_text().splitlines()\n"
    "(out / 'qc.tsv').write_text(f'rows\\t{len(rows) - 1}\\n')\n"
)


def _manifest(script: str = "script:scripts/qc.py", **extra) -> dict:
    return {
        "schema_version": 1,
        "name": "pg-demo",
        "version": "0.1",
        "default_binary": "python3",
        "supported_input_extensions": [".tsv"],
        "expected_output_patterns": ["qc.tsv"],
        "params": [{"name": "min_valid", "type": "float", "default": 0.5, "primary": True,
                    "description": "minimum fraction of valid values"}],
        "adapter": {
            "kind": "steps",
            "inputs": {"tables": {"suffixes": [".tsv"]}},
            "steps": [{"args": ["binary", script, "input:tables", "output_dir"]}],
        },
        **extra,
    }


def _pack(ws: Path, data: dict | None = None) -> Path:
    d = ws / ".msryzen" / "toolpacks" / "pg-demo"
    (d / "scripts").mkdir(parents=True)
    write_tool_yaml(d, yaml.safe_dump(data or _manifest(), sort_keys=False))
    (d / "scripts" / "qc.py").write_text(QC)
    return d


def _table(tmp_path: Path) -> Path:
    t = tmp_path / "data" / "proteinGroups.tsv"
    t.parent.mkdir()
    t.write_text("protein\tintensity\nP1\t10\nP2\t0\n")
    return t


class TestTheDeclaration:
    def test_the_script_resolves_to_its_file_in_the_pack(self, tmp_path):
        d = _pack(tmp_path)
        spec = load_workspace_pack(tmp_path, "pg-demo")
        table, out = _table(tmp_path), tmp_path / "out"
        cmd = spec.build_command({"binary_path": "python3"}, (table,), out)
        assert cmd == ["python3", str((d / "scripts" / "qc.py").resolve()), str(table), str(out)]

    @pytest.mark.parametrize("script", [
        "script:../x.py", "script:/etc/passwd", "script:scripts/missing.py",
        "script:scripts/../../../x.py", "script:"])
    def test_a_script_outside_scripts_or_missing_is_refused(self, tmp_path, script):
        _pack(tmp_path, _manifest(script))
        with pytest.raises(ToolpackError, match="script:"):
            load_workspace_pack(tmp_path, "pg-demo")

    def test_a_symlink_out_of_scripts_is_refused(self, tmp_path):
        d = _pack(tmp_path, _manifest("script:scripts/evil"))
        symlink_or_skip(d / "scripts" / "evil", "/etc/passwd")
        with pytest.raises(ToolpackError, match="script:"):
            load_workspace_pack(tmp_path, "pg-demo")

    def test_one_run_declaration(self, tmp_path):
        """A steps run carries no argv section: which one runs is never a question."""
        _pack(tmp_path, _manifest())
        f = tmp_path / ".msryzen" / "toolpacks" / "pg-demo" / "tool.yaml"
        data = yaml.safe_load(f.read_text())
        data["run"]["argv"] = {"inputs": [{"role": "t", "extensions": [".tsv"]}], "output": {"name": "qc.tsv"}}
        f.write_text(yaml.safe_dump(data, sort_keys=False))
        with pytest.raises(ToolpackError, match="run"):
            load_workspace_pack(tmp_path, "pg-demo")

    def test_an_unknown_executor_kind_is_refused(self, tmp_path):
        data = _manifest()
        data["adapter"]["kind"] = "shell"
        _pack(tmp_path, data)
        with pytest.raises(ToolpackError, match="'shell' is not one of"):
            load_workspace_pack(tmp_path, "pg-demo")


async def _submit(tmp_path: Path, monkeypatch) -> tuple[Path, object, list[list[str]]]:
    seen: list[list[str]] = []
    real = toolsandbox.build_argv

    def spy(command, **kw):
        argv = real(command, **kw)
        seen.append(argv)
        return argv

    monkeypatch.setattr(toolsandbox, "build_argv", spy)
    ws = tmp_path / "ws"
    d = _pack(ws)
    table = _table(tmp_path)
    handle = await ToolService().submit(
        "pg-demo",
        [InputSpec(path=str(table), input_type=InputType.PRIMARY, name="tables")],
        str(tmp_path / "out"), {}, workspace=ws)
    return d, await handle.wait(), seen


@needs_bwrap
class TestItRuns:
    @pytest.mark.asyncio
    async def test_it_runs_through_submit_and_its_output_is_claimed(self, tmp_path, monkeypatch):
        _d, result, _ = await _submit(tmp_path, monkeypatch)
        out = tmp_path / "out" / "qc.tsv"
        assert result.status == "completed", result
        assert result.output_files == (str(out),)
        assert out.read_text() == "rows\t2\n"

    @pytest.mark.asyncio
    async def test_the_pack_is_mounted_read_only_in_the_sandbox(self, tmp_path, monkeypatch):
        d, _result, seen = await _submit(tmp_path, monkeypatch)
        (argv,) = seen
        pack = str(d.resolve())
        binds = [argv[i:i + 3] for i, a in enumerate(argv) if a in ("--ro-bind", "--bind")]
        assert ["--ro-bind", pack, pack] in binds
        assert ["--bind", pack, pack] not in binds
