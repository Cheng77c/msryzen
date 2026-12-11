"""Only JobStore (runtime/store.py) may drive the shared jobs.db connection by hand.

Writers go through ``JobStore.transaction()`` (lock + BEGIN IMMEDIATE + commit),
readers through ``JobStore.read()`` (lock), or JobStore's own locked methods in
store.py. Anywhere else the scanner forbids:

* ``.commit()`` / ``.rollback()``: a bare commit reintroduces "cannot start a
  transaction within a transaction" (see test_nested_txn_repro.py);
* ``.executescript()``: it issues an implicit COMMIT first;
* hand-written transaction statements (BEGIN / COMMIT / ROLLBACK / SAVEPOINT /
  RELEASE) in string literals;
* ``.get_connection()``: it hands out the shared connection and then lets the
  caller use it outside the lock (P0-12b). Use ``read()`` / ``transaction()``.
"""
import ast
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "topdown_agent"
SCRIPTS = REPO / "scripts"

# Files allowed to do any of the above: JobStore itself, plus modules that own a
# different database connection (not jobs.db's shared one). Nothing else.
ALLOWED = {
    "db/connection.py",  # single-writer connection and transaction boundary
    "agent/checkpointer.py",  # checkpoint DB
}
# Non-DB modules whose string literals intentionally name shell/git subcommands (e.g. "commit");
# method-call checks (.commit/.rollback/.get_connection/._db) still apply to them.
_SQL_LITERAL_ALLOWED = {
    "agent/bash_command_guards.py",
    "service/packs/schema_checks.py",  # pack meta.yml L4 check schema: "begin"/"end" section field names
    "service/result_checks/l4.py",  # reads that "begin" field from the declared check
}

_METHODS = {"commit", "rollback", "executescript", "get_connection", "_db"}
# scripts/ also hold their own sqlite3 files, so only the calls that reach for the
# JobStore's shared connection (public or the stores' former private accessor) count.
_SCRIPT_METHODS = {"get_connection", "_db"}
# A string that is, statement by statement, a transaction-control command.
_TXN_STMT = re.compile(
    r"(?:BEGIN(?:\s+(?:DEFERRED|IMMEDIATE|EXCLUSIVE))?(?:\s+TRANSACTION)?"
    r"|COMMIT(?:\s+TRANSACTION)?"
    r"|ROLLBACK(?:\s+TRANSACTION)?(?:\s+TO(?:\s+SAVEPOINT)?\s+\w+)?"
    r"|SAVEPOINT\s+\w+"
    r"|RELEASE(?:\s+SAVEPOINT)?\s+\w+)",
    re.IGNORECASE,
)


def _txn_keyword(text: str) -> str | None:
    for stmt in text.split(";"):
        stmt = stmt.strip()
        if stmt and _TXN_STMT.fullmatch(stmt):
            return stmt.split()[0].upper()
    return None


def violations(
    root: Path = ROOT,
    allowed: set[str] = ALLOWED,
    methods: set[str] = _METHODS,
    sql: bool = True,
    sql_allowed: set[str] = _SQL_LITERAL_ALLOWED,
) -> list[str]:
    found = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if rel in allowed:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in methods
            ):
                found.append(f"{rel}:{node.lineno} .{node.func.attr}()")
            elif (
                sql
                and rel not in sql_allowed
                and isinstance(node, ast.Constant)
                and isinstance(node.value, str)
            ):
                kw = _txn_keyword(node.value)
                if kw:
                    found.append(f"{rel}:{node.lineno} SQL {kw}")
    return found


def test_no_manual_connection_handling_outside_jobstore() -> None:
    assert violations() == []


def script_violations(root: Path = SCRIPTS) -> list[str]:
    return violations(root, set(), _SCRIPT_METHODS, sql=False)


def test_no_shared_connection_access_in_scripts() -> None:
    assert script_violations() == []


def test_script_scanner_catches_the_pre_fix_calls(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("async def f(exp):\n    db = await exp._db()\n")
    (tmp_path / "b.py").write_text("async def f(s):\n    db = await s.get_connection()\n")
    (tmp_path / "c.py").write_text("def f(cx):\n    cx.commit()\n")  # own sqlite3: fine
    assert script_violations(tmp_path) == ["a.py:2 ._db()", "b.py:2 .get_connection()"]


# Scanner self-tests: one sample per class of violation must turn the scan red.
def _scan(tmp_path: Path, src: str) -> list[str]:
    (tmp_path / "bad.py").write_text(src)
    return violations(tmp_path, set())


def test_scanner_catches_commit(tmp_path: Path) -> None:
    assert _scan(tmp_path, "async def f(db):\n    await db.commit()\n") == [
        "bad.py:2 .commit()"
    ]


def test_scanner_catches_rollback(tmp_path: Path) -> None:
    assert _scan(tmp_path, "async def f(db):\n    await db.rollback()\n") == [
        "bad.py:2 .rollback()"
    ]


def test_scanner_catches_executescript(tmp_path: Path) -> None:
    assert _scan(tmp_path, "async def f(db):\n    await db.executescript('x')\n") == [
        "bad.py:2 .executescript()"
    ]


def test_scanner_catches_get_connection(tmp_path: Path) -> None:
    assert _scan(tmp_path, "async def f(s):\n    db = await s.get_connection()\n") == [
        "bad.py:2 .get_connection()"
    ]


def test_scanner_catches_hand_written_txn_sql(tmp_path: Path) -> None:
    for stmt in ("BEGIN IMMEDIATE", "commit", "ROLLBACK", "SAVEPOINT sp1",
                 "RELEASE sp1", "  begin;", "ROLLBACK TO SAVEPOINT sp1"):
        got = _scan(tmp_path, f"async def f(db):\n    await db.execute({stmt!r})\n")
        assert len(got) == 1 and got[0].startswith("bad.py:2 SQL "), (stmt, got)
    # a txn statement hiding after another statement in one script
    got = _scan(tmp_path, "S = 'INSERT INTO t VALUES (1); COMMIT;'\n")
    assert got == ["bad.py:1 SQL COMMIT"]


def test_scanner_ignores_prose_and_ordinary_sql(tmp_path: Path) -> None:
    src = (
        "A = 'Begin the run; then commit later'\n"
        "B = 'SELECT * FROM t WHERE x = 1'\n"
        "C = 'rollback happens on error'\n"
    )
    assert _scan(tmp_path, src) == []


def test_scanner_allowlist_is_honoured(tmp_path: Path) -> None:
    (tmp_path / "own.py").write_text("async def f(db):\n    await db.commit()\n")
    assert violations(tmp_path, {"own.py"}) == []
