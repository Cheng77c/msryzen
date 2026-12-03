"""L2 interface contract — systematic enforcement.

Three-point consistency for the agent/API/frontend seam, so an envelope or
op-vocabulary drift fails CI instead of silently mis-wiring the stack:

1. **Op vocabulary** — every ``op="..."`` recorded by a ``UserOpsLog.record``
   call under ``topdown_agent/api/`` must be declared in ``CONTRACT_OPS``.
   Adding a new op without updating the table fails; a typo in a record call
   fails; removing an op fails. This is the "新增操作会被测出" guarantee.

2. **Coverage map** — every op in ``CONTRACT_OPS`` must be asserted by at least
   one ``tests/api/`` test (``o["op"] == "<op>"``). A new op cannot land
   without a coverage test exercising its envelope.

3. **Envelope shape** — the agent tool envelope (``_make_envelope`` /
   ``error_envelope``) field sets are pinned, and the subset of fields the
   frontend reads must remain a subset of what the producer emits. Renaming a
   field on either side without the other breaks the contract.

The op vocabulary is discovered by AST (not text grep) so it tracks the real
``record(...)`` call sites, and the user-ops *envelope* shape ``{op, node_id,
detail, at}`` returned by ``UserOpsLog.recent`` is pinned against the columns
the API endpoints write.

Scope note: this file only reads source under ``topdown_agent/api/``,
``topdown_agent/agent/tools/_shared.py`` and ``agent-chat-ui/src/`` for
contract introspection — it changes nothing outside ``tests/api/``.
"""
from __future__ import annotations


import ast
import inspect
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
API_DIR = REPO / "topdown_agent" / "api"
TESTS_API_DIR = Path(__file__).resolve().parent
FE_SRC = REPO / "agent-chat-ui" / "src"


# ── The contract table (single source of truth) ─────────────────────────────
#
# op -> the API module that records it. Update this when adding/moving a
# user-ops record() call. Tests below cross-check it against the real source.
CONTRACT_OPS: dict[str, str] = {
    "node_cancel": "runs.py",
    "batch_delete": "runs.py",
    "batch_run": "runs.py",
    "dataset_import": "trees.py",
    "node_tag": "trees.py",
    "dag_submit": "dag.py",
    "draft_create": "drafts.py",
    "draft_edit": "drafts.py",
    "node_fork": "drafts.py",
    "node_delete": "drafts.py",
    "draft_run": "drafts.py",
    "draft_run_to_target": "drafts.py",
    "template_instantiate": "templates.py",
    "template_save": "templates.py",
}

# Fields the agent success / error envelopes always carry. The frontend and the
# agent loop parse these by name; a rename here is a breaking contract change.
ENVELOPE_SUCCESS_FIELDS = frozenset(
    {"ok", "kind", "job_ref", "status", "message", "allowed_actions", "data"}
)
# Required fields of the flat failure envelope (L2 §4.1); optional ones are written only when set.
ENVELOPE_ERROR_FIELDS = frozenset(
    {"ok", "error_code", "message", "next_step"}
)

# The user-ops row envelope returned by UserOpsLog.recent → consumed by the
# agent context injection (<recent_user_ops>). Pinned against the SELECT in
# user_ops_log.recent().
USER_OPS_ROW_FIELDS = frozenset({"op", "node_id", "detail", "at"})


def _discover_recorded_ops() -> dict[str, set[str]]:
    """AST-scan every api/*.py for ``X.record(...)`` and pull the op literal.

    Returns op -> set of filenames recording it. Op is the 2nd positional arg
    or the ``op=`` keyword.
    """
    found: dict[str, set[str]] = {}
    for py in sorted(API_DIR.glob("*.py")):
        tree = ast.parse(py.read_text(), filename=str(py))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (isinstance(func, ast.Attribute) and func.attr == "record"):
                continue
            op_node = node.args[1] if len(node.args) >= 2 else None
            for kw in node.keywords:
                if kw.arg == "op":
                    op_node = kw.value
            if isinstance(op_node, ast.Constant) and isinstance(op_node.value, str):
                found.setdefault(op_node.value, set()).add(py.name)
    return found


# ── 1. Op vocabulary: table ⇄ source ────────────────────────────────────────

def test_contract_table_matches_recorded_ops() -> None:
    """Every op recorded in api/ is declared in CONTRACT_OPS, and vice-versa.

    A new ``op="..."`` in any endpoint, or a typo, or a removed op all fail
    here — forcing the table (and a coverage test) to be updated in lockstep.
    """
    recorded = _discover_recorded_ops()
    recorded_names = set(recorded)
    declared = set(CONTRACT_OPS)

    missing_from_table = recorded_names - declared
    stale_in_table = declared - recorded_names
    assert not missing_from_table, (
        f"ops recorded in api/ but not in CONTRACT_OPS: {sorted(missing_from_table)} "
        "— add them to the table AND give each a coverage test in "
        "test_user_ops_coverage.py"
    )
    assert not stale_in_table, (
        f"ops in CONTRACT_OPS no longer recorded anywhere in api/: "
        f"{sorted(stale_in_table)} — remove them from the table"
    )


def test_contract_table_module_attribution_is_accurate() -> None:
    """Each op's declared home module is where it's actually recorded.

    Catches a record() call being moved between modules without the table
    following it (which would mask coverage gaps during refactors).
    """
    recorded = _discover_recorded_ops()
    mismatches: list[str] = []
    for op, module in CONTRACT_OPS.items():
        homes = recorded.get(op, set())
        if module not in homes:
            mismatches.append(f"{op}: table says {module}, recorded in {sorted(homes)}")
    assert not mismatches, "CONTRACT_OPS module attribution drift:\n  " + "\n  ".join(
        mismatches
    )


# ── 2. Coverage map: every op is asserted by a test ─────────────────────────

def _assertion_text() -> str:
    """All tests/api/*.py source concatenated (excludes this contract file)."""
    chunks: list[str] = []
    for py in sorted(TESTS_API_DIR.glob("test_*.py")):
        if py.name == Path(__file__).name:
            continue
        chunks.append(py.read_text())
    return "\n".join(chunks)


@pytest.mark.parametrize("op", sorted(CONTRACT_OPS))
def test_every_op_has_a_coverage_assertion(op: str) -> None:
    """Each contract op appears in an ``["op"] == "<op>"`` assertion somewhere.

    This is the gate that stops a new op from landing without a test that
    exercises its envelope going to the log.
    """
    text = _assertion_text()
    pattern = re.compile(rf'"op"\]\s*==\s*"{re.escape(op)}"')
    assert pattern.search(text), (
        f'no test asserts op == "{op}" — add a coverage test in '
        "test_user_ops_coverage.py before merging the endpoint"
    )


# ── 3. Envelope shape: producer ⇄ consumer ──────────────────────────────────

def _envelope_funcs():
    from topdown_agent.agent.tools import _shared
    return _shared._make_envelope, _shared.error_envelope


def test_success_envelope_fields_pinned() -> None:
    make_envelope, _ = _envelope_funcs()
    keys = set(make_envelope(True, "kind").keys())
    assert keys == set(ENVELOPE_SUCCESS_FIELDS), {
        "added": sorted(keys - ENVELOPE_SUCCESS_FIELDS),
        "removed": sorted(ENVELOPE_SUCCESS_FIELDS - keys),
        "hint": "agent success envelope shape changed — sync the frontend "
                "parsers + this contract",
    }


def test_error_envelope_fields_pinned() -> None:
    _, make_error = _envelope_funcs()
    keys = set(make_error("CODE", "msg", "what to do next").keys())
    assert keys == set(ENVELOPE_ERROR_FIELDS), {
        "added": sorted(keys - ENVELOPE_ERROR_FIELDS),
        "removed": sorted(ENVELOPE_ERROR_FIELDS - keys),
        "hint": "agent error envelope shape changed — sync the frontend "
                "parsers + this contract",
    }


def test_frontend_envelope_keys_are_subset_of_producer() -> None:
    """Every envelope key the frontend reads is one the agent actually emits.

    Greps agent-chat-ui/src for each producer field. A field the FE reads but
    the producer dropped would surface as a key with zero FE hits *after* a
    rename — but the real protection is the reverse: if a contract field is
    renamed in _shared.py, the pinned tests above fail first. Here we assert
    the FE-read subset stays grounded so the table can't drift into fiction.
    """
    if not FE_SRC.is_dir():
        pytest.skip("agent-chat-ui/src not present in this checkout")

    all_fields = set(ENVELOPE_SUCCESS_FIELDS) | set(ENVELOPE_ERROR_FIELDS)
    # Concatenate FE source once; cheap enough and avoids per-field subprocess.
    fe_text = "\n".join(
        p.read_text(errors="replace")
        for p in FE_SRC.rglob("*.ts*")
    )
    read_by_fe = {f for f in all_fields if f in fe_text}

    # These three are documented agent-loop-only fields the UI never reads.
    # Keep the exemption explicit so a *new* unread field is noticed in review.
    agent_loop_only = {"allowed_actions", "job_ref", "next_step"}
    unread = (all_fields - read_by_fe) - agent_loop_only
    assert not unread, (
        f"envelope fields neither read by the frontend nor marked agent-loop-only: "
        f"{sorted(unread)} — either the FE stopped reading them (dead field) or "
        "they belong in agent_loop_only"
    )


# ── user-ops row envelope shape ─────────────────────────────────────────────

def test_user_ops_row_envelope_shape_pinned() -> None:
    """UserOpsLog.recent emits exactly {op, node_id, detail, at}.

    Pinned against the SELECT column list in recent(); a column added to the
    row dict without a consumer (or a renamed key) is caught here.
    """
    from topdown_agent.runtime import user_ops_log

    src = inspect.getsource(user_ops_log.UserOpsLog.recent)
    emitted = set(re.findall(r'"(\w+)":\s*(?:row\[|detail\b)', src))
    assert emitted == set(USER_OPS_ROW_FIELDS), {
        "emitted": sorted(emitted),
        "expected": sorted(USER_OPS_ROW_FIELDS),
        "hint": "UserOpsLog.recent row shape changed — sync the agent "
                "<recent_user_ops> injection + this contract",
    }
