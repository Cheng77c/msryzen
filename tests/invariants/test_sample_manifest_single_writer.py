"""P3-A1: the sample manifest tables are written in one place, ``runtime/sample_manifest.py``, and a
stored version is never rewritten.

An AST scan of every module in ``topdown_agent``: no string (a literal, a concatenation of literals, the
literal parts of an f-string) may INSERT, UPDATE, REPLACE or DELETE the two tables outside the owner;
and inside the owner an UPDATE of a version may set only ``status``, ``confirmed_at``, ``decided_by``
(and nothing deletes). A string that is just a table's name, outside the owner and the session-delete
registry, is flagged too: it is how a statement built with a variable table name would get past the
text scan.

Rule 17: the scanner is first run on sources written the ways someone would sidestep it, and must find
every one of them. The database triggers of migration 021 are the second line (see
``tests/runtime/test_sample_manifest.py``).
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

PKG = Path(__file__).resolve().parents[2] / "topdown_agent"
OWNER = "repos/sample_manifests.py"
#: names the tables for the session-delete inventory (they are *not* deleted there)
REGISTRY = {"runtime/session_data.py", "db/tables.py"}

_TABLE = r"[\"`\[]?(?:\w+\.)?sample_manifest(?:s|_versions)[\"`\]]?"
_WRITE = re.compile(
    rf"\bupdate\s+(?:or\s+\w+\s+)?{_TABLE}\s+(?:as\s+\w+\s+)?set\b"
    rf"|\b(?:insert\s+(?:or\s+\w+\s+)?|replace\s+)into\s+{_TABLE}\s*(?:\(|values\b|select\b|default\b)"
    rf"|\bdelete\s+from\s+{_TABLE}",
    re.I)
_BARE = re.compile(r"^\s*(?:\w+\.)?sample_manifest(?:s|_versions)\s*$", re.I)
_UPDATE_SET = re.compile(r"\bupdate\s+(?:or\s+\w+\s+)?" + _TABLE + r"\s+set\s+(.*?)(?:\bwhere\b|$)", re.I | re.S)
_ALLOWED_SET = {"status", "confirmed_at", "decided_by"}


def _text(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value if isinstance(v, ast.Constant) and isinstance(v.value, str) else "{}"
                       for v in node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _text(node.left), _text(node.right)
        if left is not None and right is not None:
            return left + right
    return None


def _strings(source: str):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Constant, ast.JoinedStr, ast.BinOp)):
            t = _text(node)
            if t is not None:
                yield node.lineno, t


def writes_in(source: str) -> list[int]:
    return sorted({n for n, t in _strings(source) if _WRITE.search(t)})


def bare_names_in(source: str) -> list[int]:
    return sorted({n for n, t in _strings(source) if _BARE.match(t)})


def widened_updates_in(source: str) -> list[int]:
    """UPDATEs that set a column other than the three a decision may touch."""
    out = []
    for n, t in _strings(source):
        for m in _UPDATE_SET.finditer(t):
            cols = {c.split("=")[0].strip().lower() for c in m.group(1).split(",") if "=" in c}
            if cols - _ALLOWED_SET:
                out.append(n)
    return sorted(set(out))


ADVERSARIAL = {
    "one line": 'db.execute("UPDATE sample_manifest_versions SET rows_json = ?")',
    "lower case": 'db.execute("update sample_manifest_versions set status = 1")',
    "multi line": 'db.execute("""\n  UPDATE\n   sample_manifests\n SET name = 1""")',
    "concatenated": 'db.execute("UPDATE " + "sample_manifest_versions SET x = 1")',
    "f-string": 'x = 1\ndb.execute(f"INSERT INTO sample_manifest_versions (manifest_id) VALUES ({x})")',
    "insert or replace": 'db.execute("INSERT OR REPLACE INTO sample_manifests (manifest_id) VALUES (1)")',
    "replace into": 'db.execute("REPLACE INTO sample_manifest_versions (manifest_id) VALUES (1)")',
    "delete": 'db.execute("DELETE FROM sample_manifest_versions WHERE 1")',
    "quoted name": 'db.execute(\'UPDATE "sample_manifests" SET name = 1\')',
    "schema qualified": 'db.execute("UPDATE main.sample_manifest_versions SET status = 1")',
    "executemany": 'db.executemany("INSERT INTO sample_manifest_versions(manifest_id) VALUES (?)", rows)',
}
#: the table named by a variable: the text scan cannot see the statement, the bare name is the tell
BARE_ADVERSARIAL = {
    "variable table": 'T = "sample_manifest_versions"\ndb.execute(f"UPDATE {T} SET rows_json = 1")',
    "constant in a call": 'run("sample_manifests")',
}
INNOCENT = {
    "a read": 'db.execute("SELECT * FROM sample_manifest_versions WHERE manifest_id = ?")',
    "other table": 'db.execute("UPDATE sweep_runs SET x = 1")',
    "a word": 'x = "the sample manifest versions are immutable"',
}


def test_the_scanner_finds_every_way_of_writing_the_tables() -> None:
    missed = [n for n, src in ADVERSARIAL.items() if not writes_in(src)]
    assert missed == [], f"the scan does not see: {missed}"
    assert [n for n, src in BARE_ADVERSARIAL.items() if not bare_names_in(src)] == []


def test_the_scanner_leaves_other_statements_alone() -> None:
    assert [n for n, src in INNOCENT.items() if writes_in(src) or bare_names_in(src)] == []


def test_the_widening_check_sees_a_second_column() -> None:
    assert widened_updates_in('db.execute("UPDATE sample_manifest_versions SET status = ?, rows_json = ? WHERE a=1")')
    assert not widened_updates_in(
        'db.execute("UPDATE sample_manifest_versions SET status = ?, confirmed_at = ?, decided_by = ? WHERE a=1")')


def test_only_the_owner_writes_the_manifest_tables() -> None:
    found: dict[str, list[int]] = {}
    for path in sorted(PKG.rglob("*.py")):
        rel = path.relative_to(PKG).as_posix()
        if rel == OWNER:
            continue
        src = path.read_text(encoding="utf-8")
        hits = writes_in(src) + ([] if rel in REGISTRY else bare_names_in(src))
        if hits:
            found[rel] = sorted(hits)
    assert found == {}, f"these modules touch the manifest tables: {found}; go through sample_manifest"


def test_the_owner_writes_and_only_widens_nothing() -> None:
    src = (PKG / OWNER).read_text(encoding="utf-8")
    assert len(writes_in(src)) >= 3, "a scan that sees no write in the owner proves nothing"
    assert widened_updates_in(src) == [], "an UPDATE in the owner sets more than status/confirmed_at/decided_by"
    assert not re.search(r"delete\s+from", src, re.I)
