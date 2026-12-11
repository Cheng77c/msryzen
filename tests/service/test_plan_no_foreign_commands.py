"""No tool's plan calls a command Windows does not have (P0-8, DEC-059).

`["mkdir", "-p", d]` as easypqp's first step failed on Windows (no mkdir.exe);
`test -s psm.tsv` would have failed the same way. Two nets:

* static: every argv-shaped list in topdown_agent/ (and every `const:` program
  in the adapter declarations) whose program is one of the POSIX commands below
  is a finding unless it is on ALLOWED with a reason;
* dynamic: the plan each golden case builds starts none of them (this one sees
  an argv the static scan cannot, e.g. a program name held in a variable).
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pytest

from topdown_agent.service import stepplan

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "topdown_agent"

FOREIGN = frozenset({
    "mkdir", "cp", "mv", "rm", "sh", "bash", "ln", "cat", "touch", "chmod", "tar", "ls",
    "echo", "sed", "awk", "grep", "head", "tail", "sort", "find", "test", "rmdir", "zcat",
    "gunzip", "gzip", "wc", "cut", "tee", "env", "true", "false", "dash", "zsh",
})

#: (file relative to topdown_agent/, program as written) -> why it may stay
ALLOWED = {
    ("service/sandbox.py", "env"): "tuple of launcher names for the Linux bash sandbox, never run on Windows",
    ("service/seccomp/__init__.py", "/bin/sh"): "Linux-only seccomp launcher",
    ("service/toolsandbox.py", "/bin/sh"): "Linux-only network-bridge launcher (bwrap sandbox)",
    ("runtime/compare.py", "cut"): "(basis field, reason code) pair in the comparison's same-basis table, not an argv",
}


#: spellings of a boolean value; a tuple made only of these is a value table, not an argv
BOOL_WORDS = {"true", "false", "yes", "no", "on", "off", "1", "0"}


def scan(root: Path = PKG, *, packs_root: Path | None = None) -> list[tuple[str, int, str]]:
    """(file, line, program) of every argv-shaped list/tuple led by a foreign command."""
    found: list[tuple[str, int, str]] = []
    p_root = packs_root if packs_root is not None else (ROOT / "packs" if root == PKG else None)
    base_root = p_root.parent if p_root is not None else ROOT
    py_files = [(f.relative_to(root).as_posix(), f) for f in sorted(root.rglob("*.py"))]
    if p_root is not None and p_root.is_dir():
        py_files.extend((f.relative_to(base_root).as_posix(), f) for f in sorted(p_root.rglob("*.py")))
    for rel, f in py_files:
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            if isinstance(n, (ast.List, ast.Tuple)) and len(n.elts) >= 2:
                if all(isinstance(e, ast.Constant) and e.value in BOOL_WORDS for e in n.elts):
                    continue
                e0 = n.elts[0]
                if (isinstance(e0, ast.Constant) and isinstance(e0.value, str)
                        and Path(e0.value).name in FOREIGN):
                    found.append((rel, n.lineno, e0.value))
    yaml_files: list[tuple[str, Path]] = []
    if p_root is not None and p_root.is_dir():
        yaml_files.extend(
            (f.relative_to(base_root).as_posix(), f)
            for f in sorted(p_root.glob("*/*/tools/*/meta.yml"))
        )
    for rel, f in yaml_files:
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            for m in re.finditer(r"const:([^\s,\]'\"]+)", line):
                if Path(m.group(1)).name in FOREIGN:
                    found.append((rel, i, m.group(1)))
    return found


def test_every_allowed_entry_is_still_needed():
    seen = {(f, p) for f, _, p in scan()}
    assert set(ALLOWED) <= seen, f"stale whitelist entries: {set(ALLOWED) - seen}"


def test_the_scan_catches_a_mkdir_put_back(tmp_path):
    """Rule 17: the scanner must go red on the very line P0-8 removed, and on a
    yaml adapter step, and a path-qualified spelling."""
    pkg = tmp_path / "pkg"
    (pkg / "service").mkdir(parents=True)
    meta = tmp_path / "packs" / "demo" / "1.0" / "tools" / "t" / "meta.yml"
    meta.parent.mkdir(parents=True)
    (pkg / "service" / "specs.py").write_text(
        'a = ["mkdir", "-p", str(d)]\nb = ("/bin/cp", x, y)\ncmds = [["rm", "-rf", d]]\n')
    meta.write_text("steps:\n  - const:mv\n")
    got = {(f, p) for f, _, p in scan(pkg, packs_root=tmp_path / "packs")}
    assert got == {("service/specs.py", "mkdir"), ("service/specs.py", "/bin/cp"),
                   ("service/specs.py", "rm"), ("packs/demo/1.0/tools/t/meta.yml", "mv")}


def _golden_cases():
    sys.path.insert(0, str(Path(__file__).resolve().parent / "stepplan_golden"))
    from cases import CASES
    return sorted(CASES)


@pytest.mark.parametrize("case", _golden_cases())
def test_built_plans_start_no_foreign_program(case, tmp_path, monkeypatch):
    from tests.service.test_stepplan_equivalence import _build
    plan, _rec = _build(case, tmp_path, monkeypatch)
    for s in plan.steps:
        if isinstance(s, stepplan.Run):
            assert Path(s.argv[0]).name not in FOREIGN, (case, s.argv)
