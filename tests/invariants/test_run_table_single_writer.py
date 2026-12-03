"""P2-M1: the ``runs`` table is written in one place, ``runtime/run_table.py``.

An AST scan of every module in ``topdown_agent``: no string (a literal, a concatenation of
literals, or the literal parts of an f-string) may contain ``INSERT INTO runs``,
``INSERT OR <x> INTO runs``, ``REPLACE INTO runs`` or ``UPDATE runs`` outside ``run_table.py``.
Reading, and ``DELETE`` by the session-delete inventory, are not writes of state.

Limit, stated: a statement whose table name is a variable (``f"UPDATE {t} SET ..."``) is not seen;
the scan reads text, it does not follow data.

Rule 17: the scanner is first run on sources written the ways someone would sidestep it, and must
find every one of them.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

PKG = Path(__file__).resolve().parents[2] / "topdown_agent"
OWNER = "runtime/run_table.py"

_TABLE = r"[\"`\[]?(?:\w+\.)?runs[\"`\]]?"
_WRITE = re.compile(
    rf"\bupdate\s+(?:or\s+\w+\s+)?{_TABLE}\s+(?:as\s+\w+\s+)?set\b"
    rf"|\b(?:insert\s+(?:or\s+\w+\s+)?|replace\s+)into\s+{_TABLE}\s*(?:\(|values\b|select\b|default\b)",
    re.I)


def _text(node: ast.AST) -> str | None:
    """The literal text of a node, with {} for what an f-string fills in; None if not literal."""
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


def writes_in(source: str) -> list[int]:
    """Line numbers of strings in ``source`` that write the runs table."""
    hits: list[int] = []
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Constant, ast.JoinedStr, ast.BinOp)):
            t = _text(node)
            if t is not None and _WRITE.search(t):
                hits.append(node.lineno)
    return sorted(set(hits))


ADVERSARIAL = {
    "one line": 'db.execute("UPDATE runs SET state = ?")',
    "lower case": 'db.execute("update runs set state = 1")',
    "multi line": 'db.execute("""\n    UPDATE\n      runs\n    SET state = 1""")',
    "concatenated": 'db.execute("UPDATE " + "runs SET state = 1")',
    "f-string": 'x = 1\ndb.execute(f"INSERT INTO runs (run_id) VALUES ({x})")',
    "insert or replace": 'db.execute("INSERT OR REPLACE INTO runs (run_id) VALUES (1)")',
    "replace into": 'db.execute("REPLACE INTO runs (run_id) VALUES (1)")',
    "quoted name": 'db.execute(\'UPDATE "runs" SET state = 1\')',
    "schema qualified": 'db.execute("UPDATE main.runs SET state = 1")',
    "executemany": 'db.executemany("INSERT INTO runs(run_id) VALUES (?)", rows)',
}
INNOCENT = {
    "other table": 'db.execute("UPDATE sweep_runs SET x = 1")',
    "node runs": 'db.execute("INSERT INTO node_runs (a) VALUES (1)")',
    "a read": 'db.execute("SELECT state FROM runs WHERE run_id = ?")',
    "a word": 'x = "the tests update runs of the sweep"[:0]',
    "dag_tab_runs": 'db.execute("UPDATE dag_tab_runs SET finished_at = ?")',
}


def test_the_scanner_finds_every_way_of_writing_the_table() -> None:
    missed = [name for name, src in ADVERSARIAL.items() if not writes_in(src)]
    assert missed == [], f"the scan does not see: {missed}"


def test_the_scanner_leaves_other_statements_alone() -> None:
    flagged = [name for name, src in INNOCENT.items() if writes_in(src)]
    assert flagged == [], flagged


def test_only_run_table_writes_the_runs_table() -> None:
    found: dict[str, list[int]] = {}
    for path in sorted(PKG.rglob("*.py")):
        rel = path.relative_to(PKG).as_posix()
        if rel == OWNER:
            continue
        hits = writes_in(path.read_text(encoding="utf-8"))
        if hits:
            found[rel] = hits
    assert found == {}, f"these modules write the runs table: {found}; go through run_table"


def test_run_table_does_write_it() -> None:
    """The scan must see the owner's own writes (a scan that sees nothing proves nothing)."""
    assert len(writes_in((PKG / OWNER).read_text(encoding="utf-8"))) >= 2


# L3-S2: the run history reads these columns of ``runs``; there is no other copy of a run.
HISTORY_COLUMNS = ("tab_snapshot_json", "end_reason", "step_errors_json")


def columns_written(source: str) -> set[str]:
    """The history columns named in the statements of ``source`` that write the runs table."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Constant, ast.JoinedStr, ast.BinOp)):
            t = _text(node)
            if t is not None and _WRITE.search(t):
                found |= {c for c in HISTORY_COLUMNS if re.search(rf"\b{c}\b", t)}
    return found


def test_the_single_writer_writes_the_columns_the_run_history_reads() -> None:
    assert columns_written((PKG / OWNER).read_text(encoding="utf-8")) == set(HISTORY_COLUMNS)
    # T-5: a writer that leaves them out is seen as such
    assert columns_written('db.execute("UPDATE runs SET state = ? WHERE run_id = ?")') == set()
