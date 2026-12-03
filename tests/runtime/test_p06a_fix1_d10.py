"""P0-6a fix round 1, DEC-043 s1 and s4: D10 all the way down, and the tab patch.

Written against names that exist before the fix (JobStore, AgentAdapter.set_tab_raw_paths,
DELETE /dag-tab-runs), so on the old
code they fail on the assertion.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store
from topdown_agent.runtime.graph_doc import empty_doc
from topdown_agent.runtime.store import JobStore

CLOSED = "2026-10-03T08:00:00+00:00"
T = "t1"
SRC = Path(__file__).resolve().parents[2] / "topdown_agent"


def _tab(tab_id, **extra):
    return {"tab_id": tab_id, "panel": "bottom-up", "title": tab_id, "origin": "user",
            "steps": [{"step_id": "a", "tool": "msconvert", "params": {"k": tab_id}}],
            "edges": [], "positions": {}, "runs": [], "selection": [], **extra}


def _doc(*tabs):
    return {**empty_doc(), "active_tab_id": "tab-1",
            "panel_active": {"top-down": None, "bottom-up": "tab-1"}, "tabs": list(tabs)}


@pytest_asyncio.fixture
async def store(tmp_path: Path):
    s = await make_job_store(tmp_path)
    yield s
    await s.close()


def _marks(doc):
    return {t["tab_id"]: t.get("closed_at") for t in doc["tabs"]}


# ── DEC-043 s1 / fix round 2 (G1): nothing but session deletion deletes these ─
#
# Static guard over every production .py file (AST, not grep):
#   * SQL that deletes from / drops runs (the run history), dag_tab_runs or graph_docs:
#     string constants,
#     f-strings and `+` concatenations; the table may be quoted, schema-prefixed,
#     or a variable (an f-string `DELETE FROM {table}` can name anything);
#   * calls of the functions that carry such a delete, and of the unversioned
#     draft writers (DEPRECATED), outside the places allowed to make them.
# The allow-lists are by DEFINITION site for SQL and by CALL site for the
# functions: allowing a function must never allow its callers.

_TABLE = r"(?:runs|dag_tab_runs|graph_docs)"
_QUOTE = r"[\"'`\[]?"
_NAME = _QUOTE + r"(?:\w+" + _QUOTE + r"\s*\.\s*" + _QUOTE + r")?"
_HOLE = "\x00"                       # a non-constant piece of a built string
_SQL = re.compile(
    r"\b(?:delete\s+from|drop\s+table(?:\s+if\s+exists)?)\s+(?:" + _HOLE + r"|" + _NAME + _TABLE + _QUOTE + r"\b)",
    re.I,
)
#: (file, function) allowed to hold the DELETE: the one session-delete building
#: block. The session-delete module (P0-11) goes here when it lands.
_SQL_ALLOWED = {
    ("runtime/store.py", "delete_dag_tab_runs_for_tab"),
    ("runtime/session_data.py", "delete_rows"),      # P0-11: the session-delete building block
}
#: functions that delete a protected table; callable only from these modules
#: (none yet: session deletion does not exist, so no production call at all).
_DELETERS = {"delete_dag_tab_runs_for_tab"}
_DELETER_MODULES: set[str] = set()
#: DEPRECATED unversioned whole-panel writers: no production caller, except each
#: other inside adapter.py
_DEPRECATED = {"save_draft_dag", "save_draft_dag_v2", "load_template_to_canvas",
               "undo_agent_canvas_edit", "edit_canvas_node"}


_PCT = re.compile(r"%(?:\([^)]*\))?[#0\- +]*[\d*]*(?:\.[\d*]+)?[sdrfiu]")
_BRACE = re.compile(r"\{[^{}]*\}")


def _text(node: ast.AST, env: dict[str, str] | None = None) -> str | None:
    """The static text of a string expression, with a hole for each non-constant
    piece; None when ``node`` is not string-building at all. ``env`` holds the text
    of variables assigned a string earlier in the same function."""
    env = env if env is not None else {}
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value if isinstance(v, ast.Constant) else _HOLE for v in node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _text(node.left, env), _text(node.right, env)
        if left is not None or right is not None:
            return (left if left is not None else _HOLE) + (right if right is not None else _HOLE)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        left = _text(node.left, env)               # "... %s ..." % anything
        if left is not None:
            return _PCT.sub(_HOLE, left)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "format"):
        left = _text(node.func.value, env)         # "... {} ...".format(anything)
        if left is not None:
            return _BRACE.sub(_HOLE, left)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "join" and len(node.args) == 1
            and isinstance(node.args[0], (ast.List, ast.Tuple))):
        sep = _text(node.func.value, env)          # "sep".join([...])
        if sep is not None:
            return sep.join(_text(e, env) if _text(e, env) is not None else _HOLE
                            for e in node.args[0].elts)
    return None


def _names_a_deleter(text: str | None) -> bool:
    """A static (or partly static) string that spells one of the deleters."""
    if not text or text == _HOLE:
        return False
    pattern = re.escape(text).replace(re.escape(_HOLE), ".*")
    return any(re.fullmatch(pattern, name) for name in _DELETERS)


def _violations(path: str, source: str) -> list[tuple[str, str, str]]:
    """``(path, function, what)`` for every breach in one file."""
    tree = ast.parse(source)
    out: set[tuple[str, str, str]] = set()

    def sql(text: str | None, func: str) -> None:
        if text is not None and _SQL.search(text) and (path, func) not in _SQL_ALLOWED:
            out.add((path, func, "sql"))

    def walk(node: ast.AST, func: str, env: dict[str, str]) -> None:
        for child in ast.iter_child_nodes(node):
            is_def = isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            name = child.name if is_def else func
            scope = {} if is_def else env              # variables are per function
            sql(_text(child, scope), func)
            # A string kept in a variable and extended with `+=` is built piece by piece.
            if isinstance(child, ast.Assign) and len(child.targets) == 1 \
                    and isinstance(child.targets[0], ast.Name):
                value = _text(child.value, scope)
                if value is not None:
                    scope[child.targets[0].id] = value
            elif isinstance(child, ast.AugAssign) and isinstance(child.op, ast.Add) \
                    and isinstance(child.target, ast.Name):
                piece = _text(child.value, scope)
                built = scope.get(child.target.id, _HOLE) + (piece if piece is not None else _HOLE)
                scope[child.target.id] = built
                sql(built, func)
            # Any mention of a deleter: a call, an alias, an import under another
            # name, a getattr with its name spelled out (or joined from constants).
            mentioned = (child.attr if isinstance(child, ast.Attribute)
                         else child.id if isinstance(child, ast.Name)
                         else child.name if isinstance(child, ast.alias) else "")
            if mentioned in _DELETERS and path not in _DELETER_MODULES:
                out.add((path, func, f"call:{mentioned}"))
            if isinstance(child, ast.Call):
                fn = child.func
                called = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
                if called in _DEPRECATED and func not in _DEPRECATED:
                    out.add((path, func, f"call:{called}"))
                if called == "getattr" and len(child.args) >= 2 and path not in _DELETER_MODULES:
                    spelled = _text(child.args[1], scope)
                    if _names_a_deleter(spelled):
                        hit = next(n for n in _DELETERS
                                   if re.fullmatch(re.escape(spelled).replace(re.escape(_HOLE), ".*"), n))
                        out.add((path, func, f"call:{hit}"))
            walk(child, name, scope)

    walk(tree, "<module>", {})
    return sorted(out)


def test_no_code_path_but_session_delete_deletes_tab_runs_or_graph_docs() -> None:
    found: list[tuple[str, str, str]] = []
    for py in SRC.rglob("*.py"):
        found += _violations(py.relative_to(SRC).as_posix(), py.read_text(encoding="utf-8"))
    sql = [p.relative_to(SRC).as_posix() for p in SRC.rglob("*.sql")
           if _SQL.search(p.read_text(encoding="utf-8"))]
    assert not found and not sql, f"breaches of D10 (only session delete may do these): {found + sql}"


_E10_API = (
    "async def upsert_snapshot_v2(body):\n"
    "    store = get_job_store()\n"
    "    await store.delete_dag_tab_runs_for_tab(thread_id=body.thread_id, panel='p', tab_id='t')\n"
)
_E10_LOOP = (
    "class S:\n"
    "    async def sweep(self, db):\n"
    "        for t in ('graph_docs', 'dag_tab_runs'):\n"
    "            await db.execute(f\"DELETE FROM {t} WHERE a = 1\")\n"
)


@pytest.mark.parametrize("label,path,source,expect", [
    ("literal", "runtime/other.py",
     'async def sweep(db):\n    await db.execute("DELETE FROM graph_docs WHERE x < ?", (1,))\n',
     [("runtime/other.py", "sweep", "sql")]),
    ("multi-line", "x.py", 'def f():\n    q = """\n    DELETE\n    FROM dag_tab_runs\n    WHERE a"""\n',
     [("x.py", "f", "sql")]),
    ("f-string table (E10 loop, verbatim)", "runtime/e10.py", _E10_LOOP,
     [("runtime/e10.py", "sweep", "sql")]),
    ("concatenation", "x.py", 'def f(t):\n    return "DELETE FROM " + t\n', [("x.py", "f", "sql")]),
    ("concatenation, constant table", "x.py", 'def f():\n    return "DELETE FROM " + "graph_docs"\n',
     [("x.py", "f", "sql")]),
    ("quoted name", "x.py", 'def f():\n    return \'DELETE FROM "graph_docs"\'\n', [("x.py", "f", "sql")]),
    ("schema prefix", "x.py", 'def f():\n    return "DELETE FROM main.dag_tab_runs"\n', [("x.py", "f", "sql")]),
    ("quoted schema prefix", "x.py", 'def f():\n    return \'DELETE FROM "main"."graph_docs"\'\n',
     [("x.py", "f", "sql")]),
    ("drop table", "x.py", 'def f():\n    return "DROP TABLE IF EXISTS graph_docs"\n', [("x.py", "f", "sql")]),
    ("call of the whitelisted deleter (E10 api call, verbatim)", "api/dag.py", _E10_API,
     [("api/dag.py", "upsert_snapshot_v2", "call:delete_dag_tab_runs_for_tab")]),
    ("percent formatting", "x.py", 'def f(t):\n    return "DELETE FROM %s WHERE a" % t\n', [("x.py", "f", "sql")]),
    ("percent formatting, constant table", "x.py",
     'def f():\n    return "DELETE FROM %s" % "graph_docs"\n', [("x.py", "f", "sql")]),
    (".format()", "x.py", 'def f(t):\n    return "DELETE FROM {} WHERE a".format(t)\n', [("x.py", "f", "sql")]),
    (".format() named", "x.py", 'def f(t):\n    return "DELETE FROM {t}".format(t=t)\n', [("x.py", "f", "sql")]),
    ("+= building", "x.py", 'def f(t):\n    q = "DELETE FROM "\n    q += t\n    return q\n',
     [("x.py", "f", "sql")]),
    ("+= with a constant table", "x.py",
     'def f():\n    q = "DELETE FROM "\n    q += "graph_docs"\n    return q\n', [("x.py", "f", "sql")]),
    ("variable on the left of +", "x.py",
     'def f(t):\n    head = "DELETE FROM "\n    return head + t\n', [("x.py", "f", "sql")]),
    ("join of a list", "x.py", 'def f(t):\n    return " ".join(["DELETE", "FROM", t])\n',
     [("x.py", "f", "sql")]),
    ("join, constant table", "x.py", 'def f():\n    return " ".join(("DELETE FROM", "dag_tab_runs"))\n',
     [("x.py", "f", "sql")]),
    ("deleter reached through an alias", "api/dag.py",
     "async def go(store):\n    d = store.delete_dag_tab_runs_for_tab\n    await d(thread_id=1)\n",
     [("api/dag.py", "go", "call:delete_dag_tab_runs_for_tab")]),
    ("deleter imported under another name", "api/dag.py",
     "from topdown_agent.runtime.store import delete_dag_tab_runs_for_tab as gone\n",
     [("api/dag.py", "<module>", "call:delete_dag_tab_runs_for_tab")]),
    ("deleter called through getattr", "api/dag.py",
     "async def go(store):\n    await getattr(store, 'delete_dag_tab_runs_for_tab')(thread_id=1)\n",
     [("api/dag.py", "go", "call:delete_dag_tab_runs_for_tab")]),
    ("getattr with a built name", "api/dag.py",
     "async def go(store):\n    await getattr(store, 'delete_dag_' + 'tab_runs_for_tab')(1)\n",
     [("api/dag.py", "go", "call:delete_dag_tab_runs_for_tab")]),
    ("call of a deprecated writer", "agent/other.py",
     "async def go(adapter):\n    await adapter.edit_canvas_node(1)\n",
     [("agent/other.py", "go", "call:edit_canvas_node")]),
])
def test_the_guard_goes_red_on_every_way_to_breach_it(label, path, source, expect) -> None:
    """Rule 17: each shape the guard claims to stop, made once, must be reported."""
    assert _violations(path, source) == expect, label


def test_the_guard_lets_the_allowed_things_through() -> None:
    ok_def = 'async def delete_dag_tab_runs_for_tab(db):\n    return "DELETE FROM dag_tab_runs WHERE a"\n'
    assert _violations("runtime/store.py", ok_def) == []
    assert _violations("x.py", 'def f():\n    return "DELETE FROM nodes WHERE a"\n') == []
    assert _violations("x.py", 'def f():\n    return "SELECT * FROM graph_docs"\n') == []
    own = "async def save_draft_dag_v2(self):\n    return await self.save_draft_dag(1)\n"
    assert _violations("agent/adapter.py", own) == []


# ── DEC-043 s4: set_tab_raw_paths is one transaction on one tab ───────────────


@pytest_asyncio.fixture
async def adapter(tmp_path: Path):
    from topdown_agent.agent.adapter import AgentAdapter
    from topdown_agent.runtime.job_manager import JobManager
    from topdown_agent.runtime.lineage import LineageStore

    s = await make_job_store(tmp_path)
    svc = SimpleNamespace(list_tools=lambda: [], locate=lambda spec: ("/bin/true", None))
    jm = JobManager(service=svc, workspace_root=tmp_path, store=s, lineage_store=LineageStore())
    yield AgentAdapter(jm, svc, tmp_path)
    await s.close()


def _race_after_legacy_read(store: JobStore, user_write):
    """What the old read-modify-write was exposed to: a user write landing between
    its read of the panel and its write. Fires once, only if the code reads the
    panel through the legacy view at all."""
    real = store.get_draft_dag_snapshot
    state = {"fired": False}

    async def read_then_user_writes(thread_id, panel):
        view = await real(thread_id, panel)
        state["fired"] = True
        cur, ver = await store.get_graph_doc_with_version(thread_id)
        user_write(cur)
        await store.save_graph_doc(thread_id, cur, base_version=ver)
        return view

    store.get_draft_dag_snapshot = read_then_user_writes  # type: ignore[method-assign]
    return state


@pytest.mark.asyncio
async def test_e1a_a_close_landing_during_set_tab_raw_paths_is_not_undone(adapter) -> None:
    store = adapter._jm._store
    await store.save_graph_doc(T, _doc(_tab("tab-1"), _tab("tab-2")))

    def close(doc):
        next(t for t in doc["tabs"] if t["tab_id"] == "tab-2")["closed_at"] = CLOSED
    state = _race_after_legacy_read(store, close)
    ok = await adapter.set_tab_raw_paths(thread_id=T, panel="bottom-up", tab_id="tab-1",
                                         raw_paths=["/data/x.raw"])
    if not state["fired"]:                       # the new code never reads the panel back
        cur, ver = await store.get_graph_doc_with_version(T)
        close(cur)
        await store.save_graph_doc(T, cur, base_version=ver)

    doc = await store.get_graph_doc(T)
    assert ok is True
    assert _marks(doc)["tab-2"] == CLOSED, "the closed tab came back"
    assert next(t for t in doc["tabs"] if t["tab_id"] == "tab-1")["raw_paths"] == ["/data/x.raw"]


@pytest.mark.asyncio
async def test_e1b_a_reopen_landing_during_set_tab_raw_paths_keeps_the_tab(adapter) -> None:
    store = adapter._jm._store
    await store.save_graph_doc(T, _doc(_tab("tab-1"), _tab("tab-2", closed_at=CLOSED)))

    def reopen(doc):
        next(t for t in doc["tabs"] if t["tab_id"] == "tab-2").pop("closed_at", None)
    state = _race_after_legacy_read(store, reopen)
    await adapter.set_tab_raw_paths(thread_id=T, panel="bottom-up", tab_id="tab-1",
                                    raw_paths=["/data/x.raw"])
    if not state["fired"]:
        cur, ver = await store.get_graph_doc_with_version(T)
        reopen(cur)
        await store.save_graph_doc(T, cur, base_version=ver)

    assert _marks(await store.get_graph_doc(T)) == {"tab-1": None, "tab-2": None}


@pytest.mark.asyncio
async def test_set_tab_raw_paths_patches_only_its_tab_and_mirrors_the_legacy_row(adapter) -> None:
    store = adapter._jm._store
    await store.save_graph_doc(T, _doc(_tab("tab-1"), _tab("tab-2")))
    _, v0 = await store.get_graph_doc_with_version(T)

    assert await adapter.set_tab_raw_paths(thread_id=T, panel="bottom-up", tab_id="tab-1",
                                           raw_paths=["/a.raw"], fasta_path="/db.fasta") is True
    doc, v1 = await store.get_graph_doc_with_version(T)
    t1 = next(t for t in doc["tabs"] if t["tab_id"] == "tab-1")
    t2 = next(t for t in doc["tabs"] if t["tab_id"] == "tab-2")
    assert (t1["raw_paths"], t1["fasta_path"]) == (["/a.raw"], "/db.fasta") and v1 == v0 + 1
    assert "raw_paths" not in t2
    legacy = await store.get_draft_dag_snapshot(T, "bottom-up")
    assert next(t for t in legacy["tabs"] if t["tab_id"] == "tab-1")["raw_paths"] == ["/a.raw"]
    # nothing to change: no write, no version bump; unknown / closed tab: False
    assert await adapter.set_tab_raw_paths(thread_id=T, panel="bottom-up", tab_id="tab-1",
                                           raw_paths=["/a.raw"]) is True
    assert (await store.get_graph_doc_with_version(T))[1] == v1
    assert await adapter.set_tab_raw_paths(thread_id=T, panel="bottom-up", tab_id="nope",
                                           raw_paths=["/a.raw"]) is False
