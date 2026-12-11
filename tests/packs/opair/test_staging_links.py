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
    _inp,
    _isolated_workspace,  # noqa: F401  reason: pytest autouse fixture
    _sha256,
)
from topdown_agent.service.execution import staging_io
from topdown_agent.service.specs import TOOL_SPECS

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlinks and /bin/sh stubs")


async def test_opair_symlink_would_modify_original_so_copied(tmp_path: Path) -> None:
    """opair copies psm.tsv (slot modifies_inputs) while symlinking mzML."""
    src_dir = tmp_path / "in"
    src_dir.mkdir()
    orig_psm = src_dir / "psm.tsv"
    orig_psm.write_text("Spectrum\tPeptide\ns1\tPEP\n", encoding="utf-8")
    orig_mz = src_dir / "sample.mzML"
    orig_mz.write_text("<mzML/>\n", encoding="utf-8")
    orig_sha = _sha256(orig_psm)

    # First show directly why symlinking psm.tsv fails: writing through a symlink mutates customer data.
    naive_link = tmp_path / "naive" / "psm.tsv"
    naive_link.parent.mkdir()
    naive_link.symlink_to(orig_psm)
    with naive_link.open("a", encoding="utf-8") as fh:
        fh.write("SYMLINK_LEAK\n")
    assert _sha256(orig_psm) != orig_sha
    orig_psm.write_text("Spectrum\tPeptide\ns1\tPEP\n", encoding="utf-8")
    orig_sha = _sha256(orig_psm)

    out = tmp_path / "opair_node"
    out.mkdir()
    spec_real = TOOL_SPECS["opair"]
    psms_slot = next(s for s in spec_real.inputs if s.role == "psms")
    assert psms_slot.place == "copy" and psms_slot.copy_reason == "modifies_inputs"

    prepared, staged = staging_io._prepare_inputs(spec_real, (_inp(orig_psm), _inp(orig_mz)), out, run_id="op1")
    staged_psm, staged_mz = prepared
    assert staged_psm.parent == out and not staged_psm.is_symlink()
    assert staged_psm.stat().st_ino != orig_psm.stat().st_ino
    assert staged_mz.parent == out and staged_mz.is_symlink()
    assert staged_mz.samefile(orig_mz)
    staging_io._clean_staged(staged)

    seen_flags: list[tuple[bool, bool]] = []

    def stub(_argv: list[str], _p: dict, ins: tuple[Path, ...], _out: Path) -> list[str]:
        seen_flags.append((ins[0].is_symlink(), ins[1].is_symlink()))
        code = (
            "import pathlib, sys\n"
            "with open(sys.argv[1], 'a') as fh: fh.write('LOCALIZED\\n')\n"
            "pathlib.Path('stub_ran.txt').write_text('ok\\n')\n"
        )
        return [sys.executable, "-c", code, str(ins[0])]

    spec, _probe = stubbed_spec(spec_real, stub)
    run_out = tmp_path / "opair_run"
    await run_stubbed(spec, (orig_psm, orig_mz), {"binary_path": sys.executable, "run_id": "op2"}, run_out)
    assert (run_out / "stub_ran.txt").is_file()
    assert seen_flags == [(False, True)]
    assert _sha256(orig_psm) == orig_sha
