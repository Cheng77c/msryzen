"""Per-suite tests split from tests/service/test_staging_links.py."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from tests.invariants.conftest import (
    run_stubbed,
    stubbed_spec,
)
from tests.service.test_staging_links import (
    _dir_inventory,
    _isolated_workspace,  # noqa: F401  reason: pytest autouse fixture
)
from topdown_agent.service.specs import TOOL_SPECS

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlinks and /bin/sh stubs")


async def test_toppic_database_symlinked_and_idx_in_step_dir(tmp_path: Path) -> None:
    """TopPIC links its database into the step dir and writes <db>_idx beside the symlink."""
    spec_real = TOOL_SPECS["toppic"]
    db_slot = next(s for s in spec_real.inputs if s.role == "database")
    assert db_slot.place == "link"
    assert spec_real.copy_reason == "writes_beside_inputs"

    db_dir = tmp_path / "db_src"
    db_dir.mkdir()
    db = db_dir / "target.fasta"
    db.write_text(">p\nMEYP\n", encoding="utf-8")
    ms_dir = tmp_path / "ms_src"
    ms_dir.mkdir()
    ms = ms_dir / "s_ms2.msalign"
    ms.write_text("BEGIN IONS\nSPECTRUM_ID=1\nEND IONS\n", encoding="utf-8")
    before_db = _dir_inventory(db_dir)

    seen_db: list[tuple[Path, bool]] = []
    idx_script = (
        "import pathlib, sys\n"
        "db = pathlib.Path(sys.argv[1])\n"
        "idx = pathlib.Path(str(db) + '_idx')\n"
        "idx.mkdir()\n"
        "(idx / 'sa.bin').write_text('idx')\n"
        "pathlib.Path('stub_ran.txt').write_text('ok\\n')\n"
    )

    def stub(argv: list[str], _p: dict, ins: tuple[Path, ...], _out: Path) -> list[str]:
        db_in = next(p for p in ins if p.suffix == ".fasta")
        seen_db.append((db_in, db_in.is_symlink()))
        return [sys.executable, "-c", idx_script, argv[-2]]

    spec, _probe = stubbed_spec(spec_real, stub)
    out = tmp_path / "toppic_node"
    await run_stubbed(
        spec,
        (ms, db),
        {"binary_path": sys.executable, "run_id": "tp1", "no_topfd_feature": True},
        out,
    )
    assert (out / "stub_ran.txt").is_file()
    assert len(seen_db) == 1
    assert seen_db[0][0].parent == out and seen_db[0][1] is True
    assert (out / "target.fasta_idx" / "sa.bin").is_file()
    assert _dir_inventory(db_dir) == before_db
