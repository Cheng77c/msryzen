"""Phase 4 INT-1: cross-stack schema consistency guard.

The JSON Schemas live in ``topdown_agent/schemas/tool-params/`` and are
read directly by the backend ``jsonschema`` validator. The frontend's
ajv validator reads the SAME files after a build-time sync into
``agent-chat-ui/src/generated/tool-params/``.

This test ensures the two locations stay byte-identical so a dev who
edits a schema but forgets to resync the frontend bundle gets caught
before merge. Uses the read-only --check entry point; generation is an explicit prerequisite.
"""
from __future__ import annotations


import hashlib
import json
import subprocess
import shutil
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent.parent
SOURCE = REPO / "topdown_agent" / "schemas" / "tool-params"
SYNC_SCRIPT = REPO / "agent-chat-ui" / "scripts" / "sync-tool-schemas.mjs"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_generated(repo_root: Path) -> None:
    script = repo_root / "agent-chat-ui" / "scripts" / "sync-tool-schemas.mjs"
    result = subprocess.run(
        ["node", str(script), "--check"], capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_source_dir_has_every_tool() -> None:
    """Single source of truth: every tool ships exactly one schema file."""
    from topdown_agent.service.specs import TOOL_SPECS

    on_disk = {p.stem for p in SOURCE.glob("*.json")}
    expected = set(TOOL_SPECS)
    assert on_disk == expected, {
        "missing": expected - on_disk,
        "extra": on_disk - expected,
    }


def test_generated_mirror_is_byte_identical_to_source(generated_frontend_schemas: Path) -> None:
    """The sync script must mirror every backend schema file byte-identically in an isolated workspace."""
    _check_generated(generated_frontend_schemas)
    generated = generated_frontend_schemas / "agent-chat-ui" / "src" / "generated" / "tool-params"
    src_files = {p.name: p for p in SOURCE.glob("*.json")}
    gen_files = {p.name: p for p in generated.glob("*.json")}

    missing_in_gen = set(src_files) - set(gen_files)
    extra_in_gen = set(gen_files) - set(src_files)
    assert not missing_in_gen, (
        f"{missing_in_gen} present in source but not in frontend bundle — "
        "run `npm run sync-schemas` in agent-chat-ui"
    )
    assert not extra_in_gen, (
        f"{extra_in_gen} in frontend bundle without a backend source — "
        "stale generated files"
    )

    drifted: list[tuple[str, str, str]] = []
    for name, src in src_files.items():
        src_hash = _sha256(src)
        gen_hash = _sha256(gen_files[name])
        if src_hash != gen_hash:
            drifted.append((name, src_hash[:12], gen_hash[:12]))
    assert not drifted, (
        "schema drift detected:\n" + "\n".join(
            f"  {name}: src={sh} gen={gh}" for name, sh, gh in drifted
        ) + "\nRun `npm run sync-schemas` inside agent-chat-ui/."
    )


def test_every_schema_is_valid_draft_2020_12() -> None:
    """Sanity check — bad JSON or malformed Schema would have surfaced in
    test_tool_param_schemas already, but re-assert here at the boundary
    so the cross-stack guarantee doesn't silently rot."""
    from jsonschema import Draft202012Validator

    for p in SOURCE.glob("*.json"):
        schema = json.loads(p.read_text())
        # Raises SchemaError on malformed schema
        Draft202012Validator.check_schema(schema)


def test_generated_schemas_load_in_same_validator_shape(generated_frontend_schemas: Path) -> None:
    """Both sides must use the same Draft identifier so ajv vs. jsonschema
    interpret keywords identically. Mismatched $schema would silently
    accept/reject different payloads."""
    _check_generated(generated_frontend_schemas)
    generated = generated_frontend_schemas / "agent-chat-ui" / "src" / "generated" / "tool-params"
    for gen in generated.glob("*.json"):
        schema = json.loads(gen.read_text())
        assert schema.get("$schema") == \
            "https://json-schema.org/draft/2020-12/schema", (
            f"{gen.name} carries wrong $schema: {schema.get('$schema')}"
        )


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node on PATH")
@pytest.mark.parametrize("mutation", ["changed", "orphan", "missing"])
def test_check_detects_drift_without_repairing(tmp_path: Path, mutation: str) -> None:
    repo = tmp_path / "repo"
    script = repo / "agent-chat-ui/scripts/sync-tool-schemas.mjs"
    script.parent.mkdir(parents=True)
    shutil.copyfile(SYNC_SCRIPT, script)
    shutil.copytree(REPO / "topdown_agent/schemas", repo / "topdown_agent/schemas")
    subprocess.run(["node", str(script)], check=True, capture_output=True, timeout=30)
    generated = repo / "agent-chat-ui/src/generated/contracts"
    target = generated / ("orphan.txt" if mutation == "orphan" else "api-tools.json")
    if mutation == "missing":
        assert target.resolve().is_relative_to(tmp_path.resolve())
        target.unlink()
    else:
        target.write_text("manual change", encoding="utf-8")
    result = subprocess.run(["node", str(script), "--check"], capture_output=True, text=True, timeout=30)
    assert result.returncode != 0, "--check silently repaired drift"
    assert target.name in result.stderr
    if mutation == "missing":
        assert not target.exists()
    else:
        assert target.read_text("utf-8") == "manual change"
