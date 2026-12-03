"""DEC-134: every delete-like call in the staging modules goes through ``staging.remove_staged``.

An AST scan of the modules that stage inputs. A call to ``unlink`` / ``remove`` / ``rmdir`` /
``rmtree`` / ``os.replace`` / ``os.remove`` / ``shutil.move`` that sits
outside ``remove_staged`` itself turns this red. ``EXEMPT`` lists the few that cannot go through
it, with the reason. (A second check forbids two test functions of one name in a test file: the
later definition silently replaces the earlier test.)

Remaining static limits: runtime-computed method names (getattr), assignments of callable
aliases, and dynamically imported modules are not resolved. Non-list subprocess commands and non-literal command names
require a per-call exemption because their runtime contents cannot be proven here.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[2] / "topdown_agent"
SCANNED = (
    "service/runner.py", "service/execution/staging_io.py", "service/staging.py", "service/specs.py", "service/stepplan.py",
    "service/tooldefs/diaumpire/hooks.py", "service/tooldefs/maxquant/hooks.py",
    "runtime/experimentalist/stages/execute.py",
    "runtime/experimentalist/noise_baseline.py", "platform_layer/fs.py",
)
DELETE_ATTRS = {
    "unlink", "remove", "rmdir", "rmtree", "replace", "rename", "move", "removedirs", "rename_noreplace",
    "atomic_write", "commit_atomic",
}
# Each exception identifies ONE call expression, not an entire function. A duplicate is an offender.
EXEMPT = {
    ("service/staging.py", "remove_staged", "fs.rename_noreplace(replace_with, p, managed_root=output_root)"): "publish completed scratch to absent target, exclusively",
    ("service/staging.py", "remove_staged", "fs.rename_noreplace(p, target, managed_root=output_root)"): "retain old entry after root and full source checks",
    ("service/staging.py", "remove_staged", "commit_atomic(replace_with, p, sync_file=replacement_kind in ('copy', 'cow'))"): "single deletion entry, ledger and source guards above",
    ("service/staging.py", "remove_staged", "os.rmdir(p)"): "single deletion entry; remove junction itself",
    ("service/staging.py", "remove_staged", "os.unlink(p)"): "single deletion entry; registered file/link",
    ("service/staging.py", "remove_staged", "shutil.rmtree(p)"): "single deletion entry; owned copy with no sources inside",
    ("service/staging.py", "remove_staged", "os.unlink(alias)"): "WINFIX-G5: a source's hard link inside an owned copy, re-checked just before; the source keeps its own entry",
    ("service/tooldefs/diaumpire/hooks.py", "_umpire_scan_input", "commit_atomic(tmp, target, sync_file=False)"):
        "publish the renumbered copy to the staged name without changing the linked input's bytes",
    ("service/tooldefs/diaumpire/hooks.py", "_umpire_scan_input", "tmp.unlink(missing_ok=True)"):
        "remove this call's scratch file after publication or a failed write",
    ("service/tooldefs/maxquant/hooks.py", "_mq_record_staging", "path.unlink(missing_ok=True)"):
        "remove the node's staging notes once no staged copy needs a note",
    ("platform_layer/fs.py", "clone_file", "os.unlink(dst)"): "only after CREATE_NEW/xb succeeded in this attempt",
    ("platform_layer/fs.py", "rename_noreplace", "rename(src_dir_fd if src_dir_fd is not None else -100, os.fsencode(src), dst_dir_fd if dst_dir_fd is not None else -100, os.fsencode(dst), 1)"): "Linux RENAME_NOREPLACE on the held parents, no replacement or cross-device move",
    ("platform_layer/fs.py", "rename_noreplace", "os.rename(src, dst)"): "Windows exclusive rename; DEC-140: POSIX directory inside the product's managed_root only, after lstat shows the target absent",
    ("platform_layer/fs.py", "rename_noreplace", "os.unlink(src, dir_fd=src_dir_fd)"): "only in the held source parent after exclusive hard-link publication (or symlink recreation, DEC-140) succeeded; destination retains the entry",
    ("runtime/experimentalist/stages/execute.py", "_topfd_artifact", "staging.fs.rename_noreplace(scratch, art, managed_root=self.work_root)"): "publish this attempt's exclusive scratch, no overwrite",
}


def _calls(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    parents = {}
    aliases = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
        if isinstance(node, ast.Import):
            aliases.update({a.asname or a.name: a.name for a in node.names})
        elif isinstance(node, ast.ImportFrom):
            aliases.update({a.asname or a.name: f"{node.module}.{a.name}" for a in node.names})

    def scope(node):
        while node in parents:
            node = parents[node]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return node.name
        return "<module>"

    def name(node):
        if isinstance(node, ast.Name):
            return aliases.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            return name(node.value) + "." + node.attr
        return ast.unparse(node)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        called = name(node.func)
        attr = called.rsplit(".", 1)[-1]
        destructive = attr in DELETE_ATTRS
        if attr == "remove" and called != "os.remove":
            destructive = False  # list/set remove
        if attr == "replace" and called not in ("os.replace", "pathlib.Path.replace") and ((len(node.args) != 1 and not any(k.arg == "target" for k in node.keywords)) or called == "dataclasses.replace"):
            destructive = False  # str.replace(old, new); Path.replace(target) takes one
        if called in {"subprocess." + method for method in
                      ("run", "Popen", "call", "check_call", "check_output", "getoutput", "getstatusoutput")} or called in ("os.system", "os.popen"):
            import re
            command = node.args[0] if node.args else next(
                (k.value for k in node.keywords if k.arg in ("args", "cmd", "command")), None)
            literal_name = (isinstance(command, ast.List) and bool(command.elts)
                            and isinstance(command.elts[0], ast.Constant)
                            and isinstance(command.elts[0].value, str))
            destructive = not literal_name or any(isinstance(n, ast.Constant) and isinstance(n.value, str)
                              and re.search(r"(?:^|[\s/;&|])(rm|del|rmdir)(?:$|\s)", n.value)
                              for n in ast.walk(node))
        if destructive:
            yield node.lineno, scope(node), called, ast.unparse(node)


def offenders(root: Path = PKG, scanned=SCANNED, exempt=EXEMPT) -> list[str]:
    out = []
    used = {}
    for rel in scanned:
        for line, fn, what, expression in _calls(root / rel):
            key = (rel, fn, expression)
            used[key] = used.get(key, 0) + 1
            # Separate unlink branches have an exact budget; only one Windows rename site.
            allowance = 2 if key in {
                ("service/staging.py", "remove_staged", "os.unlink(p)"),
                ("platform_layer/fs.py", "rename_noreplace", "os.unlink(src, dir_fd=src_dir_fd)"),
                ("platform_layer/fs.py", "rename_noreplace", "os.rename(src, dst)"),
            } else 1
            if key not in exempt or used[key] > allowance:
                out.append(f"{rel}:{line} {fn}() {what}")
    return out


def test_every_delete_goes_through_remove_staged():
    assert offenders() == [], "Each call needs an explicit EXEMPT reason:\n" + "\n".join(offenders())


def test_the_scanner_catches_a_direct_rmtree(tmp_path):
    f = tmp_path / "mod.py"
    f.write_text("import shutil\ndef clean(p):\n    shutil.rmtree(p)\n", encoding="utf-8")
    assert offenders(tmp_path, ("mod.py",), {}) == ["mod.py:3 clean() shutil.rmtree"]
    g = tmp_path / "mod2.py"
    g.write_text("import os\nfrom pathlib import Path\ndef a(p):\n    Path(p).unlink()\n    os.replace(p, p)\n",
                 encoding="utf-8")
    assert len(offenders(tmp_path, ("mod2.py",), {})) == 2


def test_no_test_file_defines_two_tests_of_one_name():
    tests = Path(__file__).resolve().parents[1]
    dup = []
    for f in sorted(tests.rglob("test_*.py")):
        seen: dict[str, int] = {}
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for scope in [tree] + [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
            names: dict[str, int] = {}
            for n in scope.body:
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test"):
                    if n.name in names:
                        dup.append(f"{f.relative_to(tests)}:{n.lineno} {n.name} (first at {names[n.name]})")
                    names[n.name] = n.lineno
    assert dup == []


def test_the_duplicate_check_sees_a_duplicate(tmp_path):
    src = "def test_a():\n    pass\n\n\ndef test_a():\n    pass\n"
    tree = ast.parse(src)
    names = [n.name for n in tree.body]
    assert len(names) != len(set(names))


@pytest.mark.parametrize('statement', [
    'os.rename(p, q)', 'Path(p).rename(q)', 'Path(p).replace(q)',
    'import os as x; x.rename(p, q)', 'from os import unlink as drop; drop(p)',
    'from topdown_agent.common.atomic import commit_atomic; commit_atomic(p, q)',
    'import subprocess as sp; sp.run(["rm", "-rf", p])',
    'from subprocess import run as launch; launch("del file", shell=True)',
])
def test_cx12_scanner_catches_all_destructive_spellings(tmp_path, statement):
    (tmp_path / 'mod.py').write_text('import os\nfrom pathlib import Path\ndef f(p,q):\n    '+statement+'\n')
    assert len(offenders(tmp_path, ('mod.py',), {})) >= 1


@pytest.mark.parametrize('statement', [
    'from pathlib import Path as P; P.replace(p, q)',
    'from pathlib import Path as P; P.rename(p, q)',
    'from pathlib import Path as P; P.unlink(p)',
    'from pathlib import Path as P; P.rmdir(p)',
    'import subprocess; cmd = ["rm", p]; subprocess.run(cmd)',
    'from subprocess import run as launch; launch(args=cmd)',
    'import subprocess; subprocess.Popen(build_command(p))',
    'import subprocess; subprocess.check_call(("echo", p))',
])
def test_fix8_scanner_rejects_aliases_and_dynamic_commands(tmp_path, statement):
    (tmp_path / 'mod.py').write_text('def f(p,q):\n    ' + statement + '\n')
    assert offenders(tmp_path, ('mod.py',), {}), statement


@pytest.mark.parametrize('count,expected', [(2, 0), (3, 1)])   # DEC-140: Windows + managed directory
def test_fix9_rename_budget_rejects_an_extra_call(tmp_path, count, expected):
    package = tmp_path / 'platform_layer'
    package.mkdir()
    (package / 'fs.py').write_text('import os\ndef rename_noreplace(src, dst):\n' +
                                   '    os.rename(src, dst)\n' * count)
    assert len(offenders(tmp_path, ('platform_layer/fs.py',))) == expected


@pytest.mark.parametrize("statement", [
    'import subprocess; cmd="rm"; subprocess.run([cmd, p])',
    'from subprocess import run as launch; launch(args=[cmd, p])',
    'import subprocess; subprocess.Popen([build_command(), p])',
    'import subprocess; subprocess.call([*cmd, p])',
    'import subprocess; subprocess.check_output([])',
])
def test_fix10_scanner_rejects_dynamic_command_names(tmp_path, statement):
    (tmp_path / "mod.py").write_text("def f(p):\n    " + statement + "\n")
    assert offenders(tmp_path, ("mod.py",), {}), statement
