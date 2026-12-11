"""Progressive contract enforcement for non-vendored skill scripts (L5S section 1.3 & 5.4)."""
from __future__ import annotations

import ast
import importlib.util
import json
import re
from pathlib import Path

import pytest
import yaml

from tests.skills.conftest import (
    SKILLS_ROOT,
    TESTS_SKILLS_ROOT,
    run_python_script,
    write_skill_card,
    write_skill_script,
)

# Registered failure-input CLI arguments per "<skill>/<script.py>".
# Per-card test directories may also supply ``contract_cases.py`` with ``FAIL_CASES``.
FAIL_CASES: dict[str, list[str]] = {}

_CODE_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")


def _card_type_of(skill_dir: Path) -> str | None:
    skill_md = skill_dir / "SKILL.md"
    if not skill_md.is_file():
        return None
    text = skill_md.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        return None
    end = text.find("\n---", 4)
    if end == -1:
        return None
    data = yaml.safe_load(text[4:end]) or {}
    if not isinstance(data, dict):
        return None
    meta = data.get("metadata")
    if not isinstance(meta, dict):
        return None
    value = meta.get("card-type")
    return str(value) if value is not None else None


def uses_scriptkit(source: str) -> bool:
    """Return True when ``source`` imports ``_scriptkit``."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return "_scriptkit" in source
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name == "_scriptkit" or alias.name.startswith("_scriptkit.") for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "_scriptkit" or mod.startswith("_scriptkit."):
                return True
    return False


def in_scope_scripts(skills_root: Path = SKILLS_ROOT) -> list[Path]:
    """Return non-vendored entry scripts that opted in via ``card-type`` or ``_scriptkit``."""
    found: list[Path] = []
    for skill_dir in sorted(p for p in skills_root.iterdir() if p.is_dir()):
        if skill_dir.name.startswith("_"):
            continue
        card_type = _card_type_of(skill_dir)
        if card_type == "vendored":
            continue
        scripts_dir = skill_dir / "scripts"
        if not scripts_dir.is_dir():
            continue
        for script in sorted(scripts_dir.glob("*.py")):
            if script.name.startswith("_"):
                continue
            source = script.read_text(encoding="utf-8")
            if card_type is not None or uses_scriptkit(source):
                found.append(script)
    return found


def load_fail_cases(tests_skills_root: Path = TESTS_SKILLS_ROOT) -> dict[str, list[str]]:
    """Merge built-in ``FAIL_CASES`` with per-card ``contract_cases.py`` definitions."""
    merged = dict(FAIL_CASES)
    for mod_path in sorted(tests_skills_root.glob("*/contract_cases.py")):
        spec = importlib.util.spec_from_file_location(f"_contract_{mod_path.parent.name}", mod_path)
        if spec is None or spec.loader is None:
            continue
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        extra = getattr(mod, "FAIL_CASES", {})
        if isinstance(extra, dict):
            merged.update(extra)
    return merged


def _is_topdown_agent_name(name: str | None) -> bool:
    return bool(name and (name == "topdown_agent" or name.startswith("topdown_agent.")))


def topdown_agent_imports(source: str) -> list[str]:
    """Return AST-level imports referencing ``topdown_agent``."""
    tree = ast.parse(source)
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            hits.extend(a.name for a in node.names if _is_topdown_agent_name(a.name))
        elif isinstance(node, ast.ImportFrom) and _is_topdown_agent_name(node.module):
            hits.append(node.module or "")
        elif isinstance(node, ast.Call) and _is_dynamic_topdown_import(node):
            hits.append("dynamic topdown_agent import")
    return hits


def _is_dynamic_topdown_import(node: ast.Call) -> bool:
    if not node.args or not isinstance(node.args[0], ast.Constant) or not isinstance(node.args[0].value, str):
        return False
    if not _is_topdown_agent_name(node.args[0].value):
        return False
    if isinstance(node.func, ast.Name):
        return node.func.id == "__import__"
    return isinstance(node.func, ast.Attribute) and node.func.attr == "import_module"


def _validate_error_json(stdout: str) -> str | None:
    text = stdout.strip()
    if not text:
        return "failing run produced empty stdout"
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        return f"failing stdout is not valid JSON: {exc}"
    if not isinstance(payload, dict):
        return "failing stdout JSON must be an object"
    if payload.get("ok") is not False:
        return f"expected ok=False, got {payload.get('ok')!r}"
    code = payload.get("error_code")
    if not isinstance(code, str) or not _CODE_RE.fullmatch(code):
        return f"invalid error_code {code!r}"
    for key in ("message", "next_step"):
        val = payload.get(key)
        if not isinstance(val, str) or not val.strip():
            return f"missing non-empty {key!r} in error JSON"
    return None


def check_script_contract(script: Path, fail_argv: list[str] | None, *, cwd: Path) -> list[str]:
    """Run all L5S section 5.4 script contract checks and return failure messages."""
    errors: list[str] = []
    source = script.read_text(encoding="utf-8")
    bad_imports = topdown_agent_imports(source)
    if bad_imports:
        errors.append(f"{script.name}: forbidden host import(s): {', '.join(bad_imports)}")

    help_proc = run_python_script(script, ["--help"], cwd=cwd, pythonpath="")
    if help_proc.returncode != 0:
        errors.append(f"{script.name}: --help exited {help_proc.returncode}: {help_proc.stderr}")

    noargs_proc = run_python_script(script, [], cwd=cwd, pythonpath="")
    if noargs_proc.returncode != 2:
        errors.append(f"{script.name}: no-arg run exited {noargs_proc.returncode}, expected 2")

    if fail_argv is None:
        errors.append(f"{script.name}: missing FAIL_CASES entry for failing-input contract check")
        return errors

    fail_proc = run_python_script(script, fail_argv, cwd=cwd, pythonpath="")
    if fail_proc.returncode != 1:
        errors.append(f"{script.name}: failing input exited {fail_proc.returncode}, expected 1")
    json_err = _validate_error_json(fail_proc.stdout)
    if json_err is not None:
        errors.append(f"{script.name}: {json_err}")
    return errors


def test_progressive_discovery_excludes_unmigrated_legacy_and_vendored(tmp_path: Path) -> None:
    shipped = {p.name for p in in_scope_scripts(SKILLS_ROOT)}
    for migrated in ("fdr_count.py", "diagnose_ms_acquisition.py", "targeted_eic.py", "proteoform_match.py"):
        assert migrated in shipped

    skills_dir = tmp_path / "skills"
    vend = write_skill_card(
        skills_dir,
        "vend-card",
        "name: vend-card\ndescription: v\nmetadata:\n  card-type: vendored\n",
        "# v\n",
    )
    write_skill_script(vend, "helper.py", "import argparse\n")
    proc = write_skill_card(
        skills_dir,
        "proc-card",
        "name: proc-card\ndescription: p\nmetadata:\n  card-type: procedure\n",
        "# p\n",
    )
    write_skill_script(proc, "do_work.py", "print('hi')\n")
    plain = write_skill_card(skills_dir, "plain-card", "name: plain-card\ndescription: x\n", "# x\n")
    write_skill_script(plain, "opted_in.py", "from _scriptkit.envelope import emit_ok\n")
    write_skill_script(plain, "legacy.py", "print('legacy')\n")

    found = {p.name for p in in_scope_scripts(skills_dir)}
    assert found == {"do_work.py", "opted_in.py"}


def _pack_in_scope_scripts(exclude_root: Path) -> list[Path]:
    from topdown_agent.runtime import skills

    found: list[Path] = []
    for manifest in skills.discover().values():
        if manifest.dir.parent == exclude_root or manifest.metadata.get("card-type") == "vendored":
            continue
        scripts_dir = manifest.dir / "scripts"
        if not scripts_dir.is_dir():
            continue
        for script in sorted(scripts_dir.glob("*.py")):
            if not script.name.startswith("_") and (
                "card-type" in manifest.metadata or uses_scriptkit(script.read_text(encoding="utf-8"))
            ):
                found.append(script)
    return found


def test_in_scope_shipped_scripts_satisfy_contract(tmp_path: Path) -> None:
    cases = load_fail_cases(TESTS_SKILLS_ROOT)
    scripts = [*in_scope_scripts(SKILLS_ROOT), *_pack_in_scope_scripts(SKILLS_ROOT)]
    for script in scripts:
        key = f"{script.parent.parent.name}/{script.name}"
        errors = check_script_contract(script, cases.get(key), cwd=tmp_path)
        assert errors == [], "\n".join(errors)


def _compliant_script_source() -> str:
    return (
        "import argparse\n"
        "import sys\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(SKILLS_ROOT)!r})\n"
        "from _scriptkit.envelope import emit_error, emit_ok\n"
        "def main() -> int:\n"
        "    parser = argparse.ArgumentParser()\n"
        "    parser.add_argument('--input', required=True)\n"
        "    args = parser.parse_args()\n"
        "    if not Path(args.input).is_file():\n"
        "        return emit_error('INPUT_NOT_FOUND', f'missing {args.input}', 'Pass an existing file.')\n"
        "    return emit_ok({'input': args.input}, next='done')\n"
        "if __name__ == '__main__':\n"
        "    raise SystemExit(main())\n"
    )


def test_contract_accepts_compliant_script_using_scriptkit(tmp_path: Path) -> None:
    script = tmp_path / "ok_tool.py"
    script.write_text(_compliant_script_source(), encoding="utf-8")
    errors = check_script_contract(script, ["--input", "/nonexistent_file_xyz"], cwd=tmp_path)
    assert errors == []


def _try_except_fallback_source() -> str:
    return (
        "try:\n"
        "    from topdown_agent.analysis.ms_acquisition import diagnose_ms_acquisition\n"
        "except ImportError:\n"
        "    diagnose_ms_acquisition = None\n"
        + _compliant_script_source()
    )


@pytest.mark.parametrize(
    ("defect", "source", "fail_argv", "expected_substr"),
    [
        (
            "bad_help",
            "import sys\nif '--help' in sys.argv:\n    raise SystemExit(1)\n" + _compliant_script_source(),
            ["--input", "/nonexistent_file_xyz"],
            "--help exited 1",
        ),
        (
            "bad_no_args",
            "import sys\nif len(sys.argv) == 1:\n    raise SystemExit(0)\n" + _compliant_script_source(),
            ["--input", "/nonexistent_file_xyz"],
            "no-arg run exited 0, expected 2",
        ),
        (
            "missing_fail_cases",
            _compliant_script_source(),
            None,
            "missing FAIL_CASES entry",
        ),
        (
            "plain_text_error",
            "import argparse, sys\np = argparse.ArgumentParser()\np.add_argument('--input', required=True)\n"
            "p.parse_args()\nprint('ERROR: bad input')\nsys.exit(1)\n",
            ["--input", "/nonexistent_file_xyz"],
            "not valid JSON",
        ),
        (
            "wrong_fail_exit_code",
            "import argparse, json, sys\np = argparse.ArgumentParser()\np.add_argument('--input', required=True)\n"
            "p.parse_args()\nprint(json.dumps({'ok': False, 'error_code': 'BAD', 'message': 'm', 'next_step': 'n'}))\n"
            "sys.exit(2)\n",
            ["--input", "/nonexistent_file_xyz"],
            "failing input exited 2, expected 1",
        ),
        (
            "missing_next_step",
            "import argparse, json, sys\np = argparse.ArgumentParser()\np.add_argument('--input', required=True)\n"
            "p.parse_args()\nprint(json.dumps({'ok': False, 'error_code': 'BAD', 'message': 'm'}))\nsys.exit(1)\n",
            ["--input", "/nonexistent_file_xyz"],
            "missing non-empty 'next_step'",
        ),
        (
            "fallback_imports_topdown_agent",
            _try_except_fallback_source(),
            ["--input", "/nonexistent_file_xyz"],
            "forbidden host import(s): topdown_agent.analysis.ms_acquisition",
        ),
    ],
)
def test_contract_check_fails_on_injected_defects(
    tmp_path: Path,
    defect: str,
    source: str,
    fail_argv: list[str] | None,
    expected_substr: str,
) -> None:
    script = tmp_path / f"{defect}.py"
    script.write_text(source, encoding="utf-8")
    errors = check_script_contract(script, fail_argv, cwd=tmp_path)
    assert len(errors) == 1, f"{defect}: expected 1 error, got {errors}"
    assert expected_substr in errors[0], errors
