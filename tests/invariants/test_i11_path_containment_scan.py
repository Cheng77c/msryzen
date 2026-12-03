"""I11 / PF-10: no hand-written "is this path under that root" test outside ``path_bounds``.

A source scan (AST, not regex over text) of every module in ``topdown_agent``. It reports
the idioms people reach for instead of ``path_bounds.is_within`` / ``contains_resolved`` /
``str_within``:

* ``<x>.is_relative_to(...)``
* ``<x>.relative_to(...)`` inside ``try: ... except ValueError`` (or ``suppress(ValueError)``)
* ``os.path.commonpath(...)``
* ``<a> in <b>.parents`` / ``not in``
* ``<s>.startswith(<expr> + <separator>)`` where the separator is ``os.sep``, ``os.path.sep``,
  ``"/"``, ``"\\\\"`` or a ``*sep*`` name/call

``path_bounds.py`` itself is the one place allowed to do these. Skill-script code
(``skills/_scriptkit/`` and ``skills/<name>/scripts/``) is not scanned: it must check its own
output paths and must not import ``topdown_agent`` (L5-skills-scripting.md section 1.3). A file that still holds
hand-written checks is listed in ``PENDING`` with the exact number of hits and why; a NEW
hit in any file (or in a file not listed) turns this test red, and so does a stale entry
(fewer hits than listed: shrink the number, or delete the line).
"""
from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import pytest

PKG = Path(__file__).resolve().parents[2] / "topdown_agent"
LIBRARY = "path_bounds.py"

#: file (relative to topdown_agent) -> (reason, [(scope, kind, expression), ...]). Registered by LOCATION, not by count:
#: scope is the enclosing function (``Class.method``, ``<module>``), expression is the source text of the check. Deleting
#: one check and adding another in the same file therefore turns the test red twice (a new one, a stale one), where a
#: per-file count netted to zero. api/ and runtime/ were converted in PF-10 batch 1; the ones left there are not access
#: decisions (reason given). The rest is the later batches.
PENDING: dict[str, tuple[str, list[tuple[str, str, str]]]] = {
    'agent/bash_rules.py': (
        'PF-10 later batch: agent/ tool-side check, not converted yet',
        [
            ('_inside', 'relative_to in try/except ValueError', 'p.resolve().relative_to(Path(workspace_root).resolve())'),
        ]),
    'agent/hooks/user_hooks.py': (
        'PF-10 later batch: agent/ tool-side check, not converted yet',
        [
            ('unpinned_note', 'startswith(<prefix> + separator)', 'p.startswith(protected + os.sep)'),
        ]),
    'agent/permissions.py': (
        'PF-10 later batch: agent/ tool-side check, not converted yet',
        [
            ('_protected_subpath_denial', 'relative_to in try/except ValueError', 'target.relative_to(root)'),
            ('_write_grant_root.too_broad', 'in .parents', 'p in ws.parents'),
            ('_write_grant_root.too_broad', 'in .parents', 'p in home.parents'),
        ]),
    'agent/review_snapshot.py': (
        'Placement, not access control: a lexical PurePath test that chooses whether the snapshot is stored beside the state DB or in the local state directory. It follows no symlinks and grants or denies nothing.',
        [
            ('creatable_storage_directories', 'is_relative_to', 'db.parent.is_relative_to(ws)'),
            ('path_for', 'is_relative_to', 'db.parent.is_relative_to(ws)'),
        ]),
    'agent/sensitive_paths.py': (
        'PF-10 later batch: agent/ tool-side check, not converted yet',
        [
            ('_within', 'commonpath', 'os.path.commonpath([path, root])'),
        ]),
    'agent/tools/bash_ops.py': (
        'PF-10 later batch: agent/ tool-side check, not converted yet (a log-tail read added with the background-launch receipt; read-only, inside the workspace)',
        [
            ('_log_tail', 'relative_to in try/except ValueError', 'cand.relative_to(root)'),
        ]),
    'agent/tools/task_subagent_job.py': (
        'Not a path: an id-prefix test. raw_id is a tool_call_id and scope names a sub-agent call; '
        '"scope/" and "scope-" are two spellings of one id prefix. Nothing is opened or granted from it.',
        [
            ('ainvoke_with_demo_plan', 'startswith(<prefix> + separator)',
             "raw_id.startswith((f'{scope}/', f'{scope}-'))"),
        ]),
    'agent/tools/toolpack.py': (
        'PF-10 later batch: agent/ tool-side check, not converted yet',
        [
            ('locate_draft', 'in .parents', 'base in norm.parents'),
            ('locate_draft', 'in .parents', 'root not in target.parents'),
        ]),
    'api/threads.py': (
        'WIN-PATH-3 in flight on this file (workspace-setting section); the check is the wide-directory warning, not an access decision. Convert after it merges.',
        [
            ('_wide_directory_warning', 'in .parents', 'p in home.parents'),
        ]),
    'platform_layer/sacprobe.py': (
        'PF-10 later batch: platform_layer/ check, not converted yet',
        [
            ('_inside_root', 'commonpath', 'os.path.commonpath([base, target])'),
        ]),
    'runtime/provenance.py': (
        'computes the crate-relative name and falls back to a file:// URI; not an access decision (no root is enforced).',
        [
            ('_file_id', 'relative_to in try/except ValueError', 'p.relative_to(base)'),
        ]),
    'runtime/experimentalist/stages/execute.py': (
        "Policy choice, not an enforced boundary: a lexical test that picks run_root or the caller's own work directory as the trial root; either result is a directory the caller already controls.",
        [
            ('_trial_root', 'relative_to in try/except ValueError', 'Path(os.path.abspath(work)).relative_to(Path(os.path.abspath(run_root)))'),
        ]),
    'service/declarative.py': (
        'PF-10 later batch: service/ check, not converted yet',
        [
            ('contained_path', 'relative_to in try/except ValueError', 'target.resolve().relative_to(root.resolve())'),
            ('_render_from_template', 'in .parents', 'pack_dir.resolve() not in src.parents'),
            ('template_problems', 'in .parents', 'pack_dir.resolve() not in src.parents'),
        ]),
    'service/executors/steps.py': (
        'PF-10 later batch: service/ check, not converted yet',
        [
            ('_script', 'in .parents', 'scripts not in full.parents'),
        ]),
    'service/gitbash.py': (
        'PF-10 later batch: service/ check, not converted yet',
        [
            ('_under', 'startswith(<prefix> + separator)', "p.startswith(r.rstrip('\\\\') + '\\\\')"),
        ]),
    'service/observation.py': (
        'PF-10 later batch: service/ check, not converted yet',
        [
            ('_unclaimed', 'startswith(<prefix> + separator)', 'ap.startswith(d + os.sep)'),
        ]),
    'service/pack_check.py': (
        'PF-10 later batch: service/ check, not converted yet',
        [
            ('_read_example', 'in .parents', 'root not in p.parents'),
        ]),
    'service/sandbox.py': (
        'PF-10 later batch: service/ check, not converted yet',
        [
            ('_within', 'startswith(<prefix> + separator)', 'path.startswith(r.rstrip(os.sep) + os.sep)'),
            ('_path_for', 'startswith(<prefix> + separator)', 'os.path.realpath(d).startswith(ws + os.sep)'),
        ]),
    'service/toolpacks.py': (
        'PF-10 later batch: service/ check, not converted yet',
        [
            ('_resolve_binary', 'in .parents', 'pack.resolve() not in src.parents'),
            ('_load_unreviewed_pack', 'in .parents', 'root not in d.parents'),
        ]),
}


def _is_sep(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant):
        return node.value in ("/", "\\")
    if isinstance(node, ast.Attribute):
        return node.attr == "sep" or "sep" in node.attr.lower()
    if isinstance(node, ast.Name):
        return "sep" in node.id.lower()
    if isinstance(node, ast.Call):
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
        return "sep" in name.lower()
    return False


def _is_prefix_expr(node: ast.expr) -> bool:
    """An expression that builds "<root> + separator": the thing a startswith() is given.

    ``root + os.sep``; ``f"{root}/"`` / ``f"{root}{os.sep}"``; ``os.path.join(root, "")``.
    """
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _is_sep(node.right) or _is_sep(node.left)
    if isinstance(node, ast.JoinedStr) and node.values:
        last = node.values[-1]
        if isinstance(last, ast.Constant):
            return isinstance(last.value, str) and last.value.endswith(("/", "\\"))
        return isinstance(last, ast.FormattedValue) and _is_sep(last.value)
    if isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) == "join":
        a = node.args
        return len(a) >= 2 and isinstance(a[-1], ast.Constant) and a[-1].value == ""
    return False


def _catches_value_error(handler: ast.ExceptHandler) -> bool:
    t = handler.type
    names = []
    if isinstance(t, ast.Tuple):
        names = [getattr(e, "id", getattr(e, "attr", "")) for e in t.elts]
    elif t is not None:
        names = [getattr(t, "id", getattr(t, "attr", ""))]
    return "ValueError" in names


def _calls(root: ast.AST, attr: str):
    for n in ast.walk(root):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == attr:
            yield n


class Hit(NamedTuple):
    """One hand-written check. ``scope`` + ``kind`` + ``expr`` is its identity (the line is only for the message):
    it survives edits elsewhere in the file, and swapping one check for another changes it."""
    line: int
    kind: str
    scope: str
    expr: str

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.scope, self.kind, self.expr)


def _prefix_names(scope_node: ast.AST) -> set[str]:
    """Names assigned a "<root> + separator" expression in this scope (nested functions/classes are their own scope)."""
    names: set[str] = set()
    todo = list(ast.iter_child_nodes(scope_node))
    while todo:
        n = todo.pop()
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None and _is_prefix_expr(n.value):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            names.update(t.id for t in targets if isinstance(t, ast.Name))
        todo.extend(ast.iter_child_nodes(n))
    return names


def scan_source(text: str, filename: str = "<src>") -> list[Hit]:
    tree = ast.parse(text, filename)
    hits: set[Hit] = set()

    def add(n: ast.AST, kind: str, scope: list[str], expr: ast.AST | None = None) -> None:
        hits.add(Hit(n.lineno, kind, ".".join(scope) or "<module>", ast.unparse(expr if expr is not None else n)))

    def is_prefix_arg(arg: ast.expr, prefix_names: list[set[str]]) -> bool:
        if isinstance(arg, ast.Tuple):
            return any(is_prefix_arg(e, prefix_names) for e in arg.elts)
        if isinstance(arg, ast.Name):
            return any(arg.id in names for names in prefix_names)
        return _is_prefix_expr(arg)

    def visit(node: ast.AST, scope: list[str], prefix_names: list[set[str]]) -> None:
        for n in ast.iter_child_nodes(node):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                visit(n, scope + [n.name], prefix_names + [_prefix_names(n)])
                continue
            _check(n, scope, prefix_names)
            visit(n, scope, prefix_names)

    def _check(n: ast.AST, scope: list[str], prefix_names: list[set[str]]) -> None:
        if isinstance(n, ast.Try) and any(_catches_value_error(h) for h in n.handlers):
            for stmt in n.body:
                for c in _calls(stmt, "relative_to"):
                    add(c, "relative_to in try/except ValueError", scope)
        elif isinstance(n, ast.With):
            for item in n.items:
                ctx = item.context_expr
                if (isinstance(ctx, ast.Call) and getattr(ctx.func, "attr", getattr(ctx.func, "id", "")) == "suppress"
                        and any(getattr(a, "id", getattr(a, "attr", "")) == "ValueError" for a in ctx.args)):
                    for stmt in n.body:
                        for c in _calls(stmt, "relative_to"):
                            add(c, "relative_to under suppress(ValueError)", scope)
        elif isinstance(n, ast.Compare):
            for op, comp in zip(n.ops, n.comparators):
                if isinstance(op, (ast.In, ast.NotIn)) and isinstance(comp, ast.Attribute) and comp.attr == "parents":
                    add(n, "in .parents", scope)
        elif isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Attribute) and f.attr == "is_relative_to":
                add(n, "is_relative_to", scope)
            elif getattr(f, "attr", getattr(f, "id", "")) == "commonpath":
                # os.path.commonpath(...) and, after ``from os.path import commonpath``, a bare commonpath(...)
                add(n, "commonpath", scope)
            elif isinstance(f, ast.Attribute) and f.attr == "startswith" and n.args:
                if is_prefix_arg(n.args[0], prefix_names):
                    add(n, "startswith(<prefix> + separator)", scope)

    # ast.walk in the old scan also saw the module's own statements: visit() starts at the module
    visit(tree, [], [_prefix_names(tree)])
    return sorted(hits)


def is_skill_script_code(rel: str) -> bool:
    """``skills/_scriptkit/**`` or ``skills/<name>/scripts/**``: code that runs in the sandbox without the product
    package, so it writes its own output-path check (L5-skills-scripting.md section 1.3: no ``topdown_agent`` import)."""
    parts = rel.split("/")
    return parts[0] == "skills" and ((len(parts) > 2 and parts[1] == "_scriptkit")
                                     or (len(parts) > 3 and parts[2] == "scripts"))


def scan_package(pkg: Path = PKG) -> dict[str, list[Hit]]:
    found = {}
    for f in sorted(pkg.rglob("*.py")):
        rel = f.relative_to(pkg).as_posix()
        if (f.name == LIBRARY and rel == LIBRARY) or is_skill_script_code(rel):
            continue
        hits = scan_source(f.read_text(encoding="utf-8"), rel)
        if hits:
            found[rel] = hits
    return found


def diff_against_pending(found: dict[str, list[Hit]],
                         pending: dict[str, tuple[str, list[tuple[str, str, str]]]]) -> list[str]:
    problems = []
    for rel in sorted(set(found) | set(pending)):
        got = Counter(h.key for h in found.get(rel, []))
        reason, locs = pending.get(rel, ("", []))
        want = Counter(locs)
        if rel in pending and not reason.strip():
            problems.append(f"{rel}: PENDING entry has no reason")
        lines = {h.key: h.line for h in found.get(rel, [])}
        for key in sorted((got - want).elements()):
            problems.append(f"{rel}: new hand-written containment check in {key[0]} ({key[1]}): {key[2]}  "
                            f"[line {lines[key]}]  -> use path_bounds.is_within / contains_resolved / str_within")
        for key in sorted((want - got).elements()):
            problems.append(f"{rel}: PENDING lists a check that is no longer there: {key} (delete the entry)")
    return problems


def test_no_new_hand_written_containment_checks():
    problems = diff_against_pending(scan_package(), PENDING)
    assert not problems, "\n" + "\n".join(problems)


# ── rule 17: the scan must catch the idioms, in more than one spelling ──────────

BAD_SNIPPETS = {
    "is_relative_to": "def f(p, r):\n    return p.is_relative_to(r)\n",
    "relative_to try": "def f(p, r):\n    try:\n        p.relative_to(r)\n        return True\n    except ValueError:\n        return False\n",
    "relative_to try tuple": "def f(p, r):\n    try:\n        p.relative_to(r)\n    except (OSError, ValueError):\n        pass\n",
    "relative_to suppress": "import contextlib\ndef f(p, r):\n    with contextlib.suppress(ValueError):\n        p.relative_to(r)\n",
    "commonpath": "import os\ndef f(p, r):\n    return os.path.commonpath([p, r]) == r\n",
    "parents": "def f(p, r):\n    return r in p.parents\n",
    "not in parents": "def f(p, r):\n    return r not in p.parents\n",
    "startswith os.sep": "import os\ndef f(p, r):\n    return p.startswith(r + os.sep)\n",
    "startswith os.path.sep": "import os\ndef f(p, r):\n    return p.startswith(r.rstrip('/') + os.path.sep)\n",
    "startswith literal": "def f(p, r):\n    return p.startswith(r + '/')\n",
    "startswith backslash": "def f(p, r):\n    return p.startswith(r + '\\\\')\n",
    "startswith sep call": "def f(p, r, w):\n    return p.startswith(r.rstrip('/') + _sep(w))\n",
    "startswith swapped": "import os\ndef f(p, r):\n    return str(p).startswith(os.sep + r)\n",
    # S7: the three spellings the first scan missed (cx review)
    "prefix kept in a variable": "import os\ndef f(p, r):\n    prefix = r + os.sep\n    return p.startswith(prefix)\n",
    "prefix variable, literal separator": "def f(p, r):\n    prefix = r.rstrip('/') + '/'\n    return p.startswith(prefix)\n",
    "prefix variable in an outer scope": "import os\nPREFIX = ROOT + os.sep\ndef f(p):\n    return p.startswith(PREFIX)\n",
    "prefix variable inside a tuple": "def f(p, a, b):\n    pa = a + '/'\n    return p.startswith((pa, b + '/'))\n",
    "f-string prefix literal": "def f(p, r):\n    return p.startswith(f'{r}/')\n",
    "f-string prefix backslash": "def f(p, r):\n    return p.startswith(f'{r}\\\\')\n",
    "f-string prefix os.sep": "import os\ndef f(p, r):\n    return p.startswith(f'{r}{os.sep}')\n",
    "f-string prefix in a variable": "def f(p, r):\n    prefix = f'{r}/'\n    return p.startswith(prefix)\n",
    "commonpath imported directly": "from os.path import commonpath\ndef f(p, r):\n    return commonpath([p, r]) == r\n",
    "commonpath via posixpath": "import posixpath\ndef f(p, r):\n    return posixpath.commonpath([p, r]) == r\n",
    "join with empty tail as prefix": "import os\ndef f(p, r):\n    return p.startswith(os.path.join(r, ''))\n",
}

OK_SNIPPETS = {
    "library call": "from topdown_agent.path_bounds import is_within\ndef f(p, r):\n    return is_within(r, p)\n",
    "plain startswith": "def f(name):\n    return name.startswith('custom-')\n",
    "relative_to for a name": "def f(p, r):\n    return p.relative_to(r).as_posix()\n",
    "parents index": "from pathlib import Path\nROOT = Path(__file__).resolve().parents[2]\n",
    "iterate parents": "def f(p):\n    for q in p.parents:\n        print(q)\n",
    "prefix variable that is a name prefix": "def f(name):\n    prefix = 'custom-'\n    return name.startswith(prefix)\n",
    "f-string that is not a separator prefix": "def f(a, b):\n    return a.startswith(f'{b}-x')\n",
    "same name, different scope": "import os\ndef g(r):\n    prefix = r + os.sep\n    return prefix\ndef f(p, prefix):\n    return p.startswith(prefix)\n",
}


def test_scan_flags_every_spelling():
    missed = [k for k, src in BAD_SNIPPETS.items() if not scan_source(src)]
    assert not missed, f"scan did not flag: {missed}"


def test_scan_leaves_the_library_and_plain_code_alone():
    noisy = [k for k, src in OK_SNIPPETS.items() if scan_source(src)]
    assert not noisy, f"scan flagged innocent code: {noisy}"


def test_scan_flags_a_check_written_back_into_a_converted_file():
    """Exercise the scanner with substituted containment checks in a real module."""
    src = (PKG / "api" / "logs.py").read_text(encoding="utf-8")
    check = "str_within(str(base), str(real))"
    assert check in src
    assert scan_source(src) == []
    broken = src.replace(check, "real.is_relative_to(base)")
    assert [h.kind for h in scan_source(broken)] == ["is_relative_to"]
    broken2 = src.replace(check, "str(real).startswith(str(base) + os.sep)")
    assert [h.kind for h in scan_source(broken2)] == ["startswith(<prefix> + separator)"]


def test_swapping_one_check_for_another_in_the_same_file_is_red():
    """The old per-file count let "delete the old check, write a new one" net to zero."""
    rel = "service/gitbash.py"
    found = scan_package()
    assert diff_against_pending(found, PENDING) == []
    old = found[rel][0]
    swapped = {**found, rel: [Hit(old.line, old.kind, old.scope, "p.startswith(other + os.sep)")]}
    problems = diff_against_pending(swapped, PENDING)
    assert len(problems) == 2, problems
    assert "new hand-written containment check" in problems[0] + problems[1]
    assert "no longer there" in problems[0] + problems[1]


def test_a_new_check_in_a_listed_function_is_red_even_with_the_same_kind():
    rel = "service/gitbash.py"
    found = scan_package()
    extra = Hit(1, found[rel][0].kind, found[rel][0].scope, "q.startswith(root + os.sep)")
    problems = diff_against_pending({**found, rel: found[rel] + [extra]}, PENDING)
    assert len(problems) == 1 and "new hand-written containment check" in problems[0]


# ── skill-script code: exempt from the scan, and nothing else is ────────────────

ENVELOPE = PKG / "skills" / "_scriptkit" / "envelope.py"


def _tree_with_envelope_at(root: Path, rel: str) -> Path:
    """A package tree holding one file: the real _scriptkit envelope (it has two checks) copied to ``rel``."""
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(ENVELOPE.read_text(encoding="utf-8"), encoding="utf-8")
    return root


def test_the_envelope_holds_hand_written_checks():
    """The copies below only mean something if the file being copied is flagged on its own."""
    assert [h.kind for h in scan_source(ENVELOPE.read_text(encoding="utf-8"))] == ["is_relative_to"] * 2


@pytest.mark.parametrize("rel", [
    "skills/_scriptkit/envelope.py",
    "skills/ms-parameter-diagnosis/scripts/diagnose_ms_acquisition.py",
    "skills/topfd/scripts/_inner/helper.py",
])
def test_skill_script_code_is_not_scanned(tmp_path, rel):
    assert scan_package(_tree_with_envelope_at(tmp_path, rel)) == {}


@pytest.mark.parametrize("rel", [
    "agent/tools/envelope.py",                 # product code
    "skills/topfd/envelope.py",                # a skill module outside scripts/
    "skills/topfd/references/envelope.py",     # a skill folder that is not scripts/
    "skills/scripts/envelope.py",              # "scripts" as a skill name, not a skill's scripts/
    "skills/_scriptkit_extra/envelope.py",     # a sibling of _scriptkit, not _scriptkit
    "skills/_scriptkit.py",                    # a module named like the folder
])
def test_a_check_outside_skill_script_code_is_red(tmp_path, rel):
    found = scan_package(_tree_with_envelope_at(tmp_path, rel))
    assert list(found) == [rel]
    problems = diff_against_pending(found, {})
    assert len(problems) == 2 and all("new hand-written containment check" in p for p in problems), problems
