"""Keep each state table's writes in the repository named by the table registry.

The scan sees SQL literals, literal concatenations and the literal parts of f-strings.
A table name assembled from variables is outside its view. The inventory-driven DELETE
and the triggers in the schema are the explicit exceptions.
"""
from __future__ import annotations

import ast
import re
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.invariants.test_run_table_single_writer import ADVERSARIAL, INNOCENT, _text
from topdown_agent.db.tables import TABLES, TableSpec

PACKAGE = Path(__file__).resolve().parents[2] / "topdown_agent"
DIRECT_CONNECTIONS = {
    "db/connection.py": "Owns the state database connection.",
    "db/bootstrap.py": "Validates and bootstraps the schema.",
    "db/backup.py": "Opens the snapshot destination for SQLite's online backup API.",
    "db/legacy_data.py": "Builds its mode=ro URI from connection options.",
    "agent/checkpointer.py": "Owns the LangGraph checkpoint database.",
    "service/library_conversion.py": "Opens a data file for library conversion.",
}

_IDENTIFIER = r"(?:[a-z_]\w*|\"\w+\"|`\w+`|\[\w+\]|'\w+')"
_SCHEMA = rf"(?:{_IDENTIFIER}\s*\.\s*)?"
_CONFLICT = r"(?:\s+OR\s+(?:ROLLBACK|ABORT|FAIL|IGNORE|REPLACE))?"
_WRITE = re.compile(
    rf"\b(?:INSERT{_CONFLICT}|REPLACE)\s+INTO\s+{_SCHEMA}(?P<insert>{_IDENTIFIER})"
    r"\s*(?=\(|VALUES\b|SELECT\b|DEFAULT\b)"
    rf"|\bUPDATE{_CONFLICT}\s+{_SCHEMA}(?P<update>{_IDENTIFIER})\s+(?:AS\s+{_IDENTIFIER}\s+)?SET\b"
    rf"|\bDELETE\s+FROM\s+{_SCHEMA}(?P<delete>{_IDENTIFIER})(?=\s|;|$)",
    re.IGNORECASE,
)
_TRIGGER = re.compile(r"^CREATE\s+TRIGGER\b.*?^END;[^\S\n]*$", re.IGNORECASE | re.MULTILINE | re.DOTALL)
_DYNAMIC_DELETE = re.compile(r"\bDELETE\s+FROM\s+\{\}", re.IGNORECASE)
_INVENTORY_DELETE = ("runtime/session_data.py", "delete_rows")
_SQLITE_MODULES = {"sqlite3", "aiosqlite"}


def _writes_in_text(sql: str) -> Iterator[tuple[str, int]]:
    """Yield the written table and the offset of each statement in a literal."""
    for match in _WRITE.finditer(sql):
        name = match["insert"] or match["update"] or match["delete"]
        yield name.strip("\"`[]'").casefold(), match.start()


def _sql_literals(tree: ast.AST) -> Iterator[tuple[int, str]]:
    for node in ast.walk(tree):
        value = _text(node)
        if value is not None:
            yield node.lineno, value


def _writes_in_python(source: str) -> Iterator[tuple[str, int]]:
    for line, sql in _sql_literals(ast.parse(source)):
        for table, _ in _writes_in_text(sql):
            yield table, line


def _writers_of_sql(sql: str, path: str) -> Iterator[tuple[str, int]]:
    if path == "db/schema.sql":
        sql = _TRIGGER.sub(lambda match: "\n" * match[0].count("\n"), sql)
    sql = re.sub(r"--[^\n]*", "", sql)
    for table, offset in _writes_in_text(sql):
        yield table, sql.count("\n", 0, offset) + 1


def _dynamic_delete_violations(tree: ast.Module, path: str) -> set[int]:
    allowed_path, allowed_name = _INVENTORY_DELETE
    allowed = set()
    if path == allowed_path:
        for function in tree.body:
            if isinstance(function, ast.AsyncFunctionDef) and function.name == allowed_name:
                allowed.update(range(function.lineno, function.end_lineno + 1))
    return {line for line, sql in _sql_literals(tree) if line not in allowed and _DYNAMIC_DELETE.search(sql)}


@pytest.fixture(scope="module")
def writers() -> dict[str, dict[str, set[int]]]:
    """Index all write sites by table and package-relative source path."""
    index: dict[str, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
    for suffix, extract in (("*.py", lambda source, _: _writes_in_python(source)), ("*.sql", _writers_of_sql)):
        for path in PACKAGE.rglob(suffix):
            rel = path.relative_to(PACKAGE).as_posix()
            for table, line in extract(path.read_text(encoding="utf-8"), rel):
                index[table][rel].add(line)
    return index


@pytest.mark.parametrize("table", TABLES, ids=lambda table: table.name)
def test_registered_table_has_single_writer(table: TableSpec, writers: dict[str, dict[str, set[int]]]) -> None:
    sites = writers.get(table.name, {})
    unregistered = {path: sorted(lines) for path, lines in sites.items() if path != table.writer}
    assert not unregistered, f"{table.name} is written outside {table.writer}: {unregistered}"
    assert sites.get(table.writer), f"{table.writer} has no write to {table.name}"


def test_only_inventory_can_delete_a_table_named_by_a_variable() -> None:
    offenders = {}
    for path in PACKAGE.rglob("*.py"):
        rel = path.relative_to(PACKAGE).as_posix()
        if lines := _dynamic_delete_violations(ast.parse(path.read_text(encoding="utf-8")), rel):
            offenders[rel] = sorted(lines)
    assert not offenders, offenders


def _sqlite_imports(tree: ast.Module) -> tuple[set[str], set[str]]:
    modules, functions = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.asname or alias.name for alias in node.names if alias.name in _SQLITE_MODULES)
        elif isinstance(node, ast.ImportFrom) and node.module in _SQLITE_MODULES:
            functions.update(alias.asname or alias.name for alias in node.names if alias.name == "connect")
    return modules, functions


def _is_connect(function: ast.expr, modules: set[str], functions: set[str]) -> bool:
    if isinstance(function, ast.Name):
        return function.id in functions
    return (isinstance(function, ast.Attribute) and function.attr == "connect"
            and isinstance(function.value, ast.Name) and function.value.id in modules)


def _starts_with_as_uri(database: ast.expr | None) -> bool:
    if not isinstance(database, ast.JoinedStr) or not isinstance(database.values[0], ast.FormattedValue):
        return False
    value = database.values[0].value
    return isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and value.func.attr == "as_uri"


def _read_only_uri(call: ast.Call) -> bool:
    keywords = {kw.arg: kw.value for kw in call.keywords}
    uri = keywords.get("uri")
    if not isinstance(uri, ast.Constant) or uri.value is not True:
        return False
    database = call.args[0] if call.args else keywords.get("database")
    literal = _text(database) if database is not None else None
    if not literal or not (literal.startswith("file:") or _starts_with_as_uri(database)):
        return False
    return re.findall(r"[?&]mode=([^&#]*)", literal) == ["ro"]


def unlisted_connects(source: str, path: str) -> list[int]:
    """Find unlisted direct connection calls without a statically read-only URI."""
    if path in DIRECT_CONNECTIONS:
        return []
    tree = ast.parse(source)
    modules, functions = _sqlite_imports(tree)
    return sorted(node.lineno for node in ast.walk(tree)
                  if isinstance(node, ast.Call) and _is_connect(node.func, modules, functions)
                  and not _read_only_uri(node))


def test_no_unlisted_sqlite_connect() -> None:
    offenders = {}
    for path in PACKAGE.rglob("*.py"):
        rel = path.relative_to(PACKAGE).as_posix()
        if lines := unlisted_connects(path.read_text(encoding="utf-8"), rel):
            offenders[rel] = lines
    assert not offenders, offenders


_OTHER_WRITES = {
    "delete all": 'db.execute("DELETE FROM runs")',
    "delete with predicate": 'db.execute("delete from [main].[runs] where run_id = ?", params)',
    "delete with returning": 'db.execute("DELETE FROM `runs` RETURNING state")',
    "quoted schema": 'db.execute(\'UPDATE "main" . "runs" SET state = 1\')',
    "update or fail with alias": 'db.execute("UPDATE OR FAIL runs AS r SET state = 1")',
    "replace from select": 'db.execute("REPLACE INTO runs SELECT * FROM staging")',
    "insert default values": 'db.execute("INSERT INTO runs DEFAULT VALUES")',
}


@pytest.mark.parametrize("source", {**ADVERSARIAL, **_OTHER_WRITES}.values(), ids=[*ADVERSARIAL, *_OTHER_WRITES])
def test_rogue_writer_detected(source: str) -> None:
    assert {table for table, _ in _writes_in_python(source)} == {"runs"}


@pytest.mark.parametrize("source", INNOCENT.values(), ids=INNOCENT)
def test_sql_scan_leaves_reads_and_other_tables_alone(source: str) -> None:
    assert "runs" not in {table for table, _ in _writes_in_python(source)}


def test_dynamic_delete_exception_is_limited_to_inventory() -> None:
    source = 'async def delete_rows(db, table):\n    await db.execute(f"DELETE FROM {table}")\n'
    tree = ast.parse(source)
    assert _dynamic_delete_violations(tree, "runtime/session_data.py") == set()
    assert _dynamic_delete_violations(tree, "repos/lineage.py") == {2}
    other = ast.parse(source.replace("delete_rows", "other"))
    assert _dynamic_delete_violations(other, "runtime/session_data.py") == {2}


def test_schema_exemption_is_limited_to_trigger_bodies() -> None:
    trigger = "CREATE TRIGGER t AFTER INSERT ON threads BEGIN\nUPDATE threads SET panel_type = 'top-down';\nEND;\n"
    write = "DELETE FROM threads;\n"
    assert list(_writers_of_sql(trigger + write, "db/schema.sql")) == [("threads", 4)]
    assert list(_writers_of_sql(trigger, "extra.sql")) == [("threads", 2)]


@pytest.mark.parametrize("source", [
    'import sqlite3\nsqlite3.connect("jobs.db")',
    'import aiosqlite as sql\nawait sql.connect(path)',
    'from sqlite3 import connect as open_db\nopen_db("checkpoints.db")',
    'import sqlite3\nsqlite3.connect("file:jobs.db?mode=ro")',
    'import sqlite3\nsqlite3.connect("jobs.db?mode=ro", uri=True)',
    'import sqlite3\nsqlite3.connect("file:jobs.db?mode=ro&mode=rw", uri=True)',
])
def test_rogue_connect_detected(source: str) -> None:
    assert unlisted_connects(source, "runtime/unlisted.py") == [2]


@pytest.mark.parametrize("source", [
    'import sqlite3\nsqlite3.connect("file:jobs.db?mode=ro", uri=True)',
    'import sqlite3\nsqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)',
    'from aiosqlite import connect\nawait connect(database="file:checkpoints.db?mode=ro", uri=True)',
])
def test_read_only_connections_are_allowed(source: str) -> None:
    assert unlisted_connects(source, "runtime/readers.py") == []
