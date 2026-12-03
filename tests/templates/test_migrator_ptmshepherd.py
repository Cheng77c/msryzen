"""PTM-Shepherd glyco migration — the glycan database is load-bearing.

`run_glyco_mode = true` without a `glycodatabase` line makes PTM-Shepherd fall
back to the glycan list bundled inside its jar, which it resolves with
`Paths.get(<jar URI>)` and dies on:

    java.nio.file.FileSystemNotFoundException
      at jdk.nio.zipfs.ZipFileSystemProvider.getFileSystem
      at PTMShepherd.parseGlycoParams(PTMShepherd.java:1340)

FragPipe never hits it because every glyco workflow ships the composition list
explicitly (`ptmshepherd.glycodatabase=HexNAc(1),HexNAc(2)Hex(1),…`).
"""
from __future__ import annotations

import glob
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
MIGRATED = sorted(glob.glob(str(REPO_ROOT / "templates/official/migrated/*.yaml")))


def _glyco_steps(path: str):
    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return [
        s for s in doc.get("steps", [])
        if s.get("tool") == "ptmshepherd" and (s.get("params") or {}).get("glyco_mode")
    ]


@pytest.mark.parametrize("path", MIGRATED, ids=lambda p: Path(p).stem)
def test_glyco_mode_carries_a_glycan_database(path: str):
    for step in _glyco_steps(path):
        db = str((step.get("params") or {}).get("glycodatabase") or "").strip()
        assert db, (
            f"{Path(path).stem}/{step['step_id']}: glyco_mode is on but no "
            f"glycodatabase — PTM-Shepherd crashes reading its in-jar default"
        )
        assert "HexNAc" in db, f"{Path(path).stem}: glycodatabase looks wrong: {db[:60]}"
