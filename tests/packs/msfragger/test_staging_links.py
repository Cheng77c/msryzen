"""Per-suite tests split from tests/service/test_staging_links.py."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from tests.service.test_staging_links import (
    _inp,
    _isolated_workspace,  # noqa: F401  reason: pytest autouse fixture
    _sha256,
)
from topdown_agent.service.execution import staging_io
from topdown_agent.service.specs import TOOL_SPECS

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlinks and /bin/sh stubs")


def test_msfragger_database_staged_as_real_copy_with_ledger(tmp_path: Path) -> None:
    """Platform ME staging places param:database_path as a real copy recorded in .run/."""
    spec = TOOL_SPECS["msfragger-closed"]
    assert spec.copy_reason == "writes_beside_inputs"
    db_slot = next(s for s in spec.inputs if s.role == "database")
    assert db_slot.place == "real" and db_slot.as_ == "param:database_path"
    db_dir = tmp_path / "db"
    db_dir.mkdir()
    db = db_dir / "target.fasta"
    db.write_text(">sp|P1|A\nMKWVTFIS\n>rev_sp|P1|A\nSIFTVWKM\n", encoding="utf-8")
    orig_sha = _sha256(db)
    mz = tmp_path / "in" / "a.mzML"
    mz.parent.mkdir()
    mz.write_text("<mzML/>\n", encoding="utf-8")
    out = tmp_path / "mf_out"
    out.mkdir()
    _prepared, staged = staging_io._prepare_inputs(
        spec,
        (_inp(mz),),
        out,
        run_id="msf-real",
        workspace_root=tmp_path,
        runtime_params={"database_path": str(db), "binary_path": "x.jar"},
    )
    staged_db = out / "target.fasta"
    assert staged.param_overrides == {"database_path": str(staged_db)}
    assert staged_db.is_file() and not staged_db.is_symlink()
    assert staged_db.stat().st_ino != db.stat().st_ino
    assert (out / ".run" / "staging-created.json").is_file()
    staged_db.write_text("MUTATED\n", encoding="utf-8")
    assert _sha256(db) == orig_sha
    staging_io._clean_staged(staged)
    assert not staged_db.exists()
