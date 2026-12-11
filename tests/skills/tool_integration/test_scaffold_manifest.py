"""scaffold_manifest.py drafts a declarative pack manifest the platform loader accepts (L5S 2.5)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from topdown_agent.service.packs import loader as pack_loader
from topdown_agent.service.packs import schema as pack_schema

SCRIPT = Path(__file__).resolve().parents[3] / "topdown_agent/skills/tool-integration/scripts/scaffold_manifest.py"
INI = Path(__file__).resolve().parent / "fixtures" / "DecoyDemo.ini"
DRAFT = Path(".msryzen/toolpacks/decoy-demo/3.5.0")
META = DRAFT / "tools/decoy-demo/meta.yml"


def _run(ws: Path, *args: str) -> tuple[int, dict]:
    proc = subprocess.run([sys.executable, str(SCRIPT), *args], cwd=ws, capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin", "PYTHONPATH": ""})
    return proc.returncode, json.loads(proc.stdout) if proc.stdout.strip() else {}


def _draft(ws: Path, *extra: str) -> tuple[int, dict]:
    return _run(ws, "--openms-ini", str(INI), "--binary", "/usr/bin/DecoyDemo", *extra)


def test_the_draft_lands_in_the_workspace_and_loads_strictly(tmp_path: Path) -> None:
    rc, env = _draft(tmp_path)
    assert rc == 0 and env["ok"], env
    assert env["data"]["pack_dir"] == str(DRAFT)
    spec = pack_loader.load_suite(tmp_path / DRAFT, origin="workspace", strict=True)["decoy-demo"]
    assert spec.name == "decoy-demo" and spec.origin == "workspace"
    assert spec.param_defs["shuffle_mode"].default == "off"        # a string, not YAML 1.1 False
    assert spec.param_defs["only_decoy"].default is False
    assert {n for n, p in spec.param_defs.items() if p.primary} == {"decoy_string", "only_decoy",
                                                                     "method", "threads"}
    argv = spec.build_command({"binary_path": "/usr/bin/DecoyDemo", "only_decoy": True},
                              (tmp_path / "db.fasta",), tmp_path)
    assert argv[:3] == ["/usr/bin/DecoyDemo", "-in", str(tmp_path / "db.fasta")]
    assert "-only_decoy" in argv and "false" not in argv


def test_the_draft_has_no_hooks(tmp_path: Path) -> None:
    _draft(tmp_path)
    assert sorted(p.name for p in (tmp_path / DRAFT).iterdir()) == ["suite.yml", "tools"]
    assert not list(tmp_path.rglob("*.py"))
    assert "hooks:" not in (tmp_path / META).read_text()


def test_an_existing_draft_is_kept_unless_forced(tmp_path: Path) -> None:
    _draft(tmp_path)
    target = tmp_path / META
    edited = target.read_text() + "# edited by the model\n"
    target.write_text(edited)
    rc, env = _draft(tmp_path)
    assert rc == 1 and env["error_code"] == "PACK_EXISTS"
    assert target.read_text() == edited
    rc, env = _draft(tmp_path, "--force")
    assert rc == 0 and "# edited by the model" not in target.read_text()


def _strip_desc(node):
    if isinstance(node, dict):
        return {k: _strip_desc(v) for k, v in node.items() if k != "description"}
    if isinstance(node, list):
        return [_strip_desc(x) for x in node]
    return node


def test_the_schema_is_the_platform_schema(tmp_path: Path) -> None:
    rc, env = _run(tmp_path, "--schema")
    assert rc == 0
    assert env["data"]["schema"]["suite"] == pack_schema.suite_json_schema()
    assert _strip_desc(env["data"]["schema"]["meta"]) == _strip_desc(pack_schema.published_meta_json_schema())
    assert not (tmp_path / ".msryzen").exists()


def test_an_unreadable_ini_is_named(tmp_path: Path) -> None:
    bad = tmp_path / "t.ini"
    bad.write_text("<PARAMETERS>")
    rc, env = _run(tmp_path, "--openms-ini", str(bad), "--binary", "/bin/true")
    assert rc == 1 and env["error_code"] == "INI_PARSE_FAILED" and env["field"] == "openms_ini"


def test_scaffold_next_instructs_lint_pack_before_check(tmp_path: Path) -> None:
    rc, env = _draft(tmp_path)
    assert rc == 0 and env["ok"], env
    nxt = env["next"]
    lint_path = str((SCRIPT.parent / "lint_pack.py").resolve())
    assert lint_path in nxt
    assert "register_toolpack(action='check'" in nxt
    assert nxt.index("lint_pack.py") < nxt.index("register_toolpack(action='check'")
