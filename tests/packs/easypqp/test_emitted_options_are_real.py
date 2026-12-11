"""Per-suite tests split from tests/service/test_emitted_options_are_real.py."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.service.test_emitted_options_are_real import (
    _assert_cli_flags,
    _defaults,
    _emitted_flags,
    _out,
    _surface,
)
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.specs import TOOL_SPECS

pytestmark = pytest.mark.usefixtures("roomy_host_memory")


class TestCliFlagsExist:
    def _assert(self, tool: str, argv: list[str], surface_file: str, stage_index: int | None = None) -> None:
        _assert_cli_flags(tool, argv, surface_file, stage_index)

    def test_easypqp_flags_are_real(self, tmp_path: Path) -> None:
        src = tmp_path / "in"; src.mkdir(exist_ok=True)
        pep = src / "interact.pep.xml"; pep.write_text("x")
        psm = src / "psm.tsv"; psm.write_text("x")
        (src / "peptide.tsv").write_text("x")
        mz = src / "run.mzML"; mz.write_text("x")
        params = _defaults("easypqp", {
            "enable_specific_losses": True, "enable_unspecific_losses": True,
            "enable_unannotated": True, "enable_massdiff": True,
            "unimod_xml": str(src / "unimod.xml"), "exclude_range": "-1.5,3.5",
            "precision_digits": 4, "rt_reference": str(src / "irt.tsv"),
            "rt_filter": "QC", "im_reference": str(src / "im.tsv"), "im_filter": "QC",
            "rt_psm_fdr_threshold": 0.001, "im_psm_fdr_threshold": 0.001,
            "min_peptides": 5, "pi0_lambda": "0.1 0.5 0.05", "proteotypic": False,
            "consensus": False, "nofdr": True, "diannpqp": True,
        })
        dry = wrapper_exec.dry_run(
            TOOL_SPECS["easypqp"], params, (pep, mz, psm), _out(tmp_path),  # type: ignore[index]  reason: dynamic spec lookup
        )
        for step in dry.steps:
            if "run" not in step:
                continue
            stage = list(step["run"])
            if stage and stage[-1].endswith("psm.tsv") and "easypqp_lib_export.py" in " ".join(stage):
                continue
            surface = ("easypqp-convert.flags" if "convert" in stage
                       else "easypqp-library.flags")
            unknown = sorted(_emitted_flags(stage) - _surface(surface))
            assert not unknown, f"{surface} stage emits unknown flags: {unknown}"

    def test_easypqp_convertpsm_flags_are_real(self, tmp_path: Path) -> None:
        """`speclibgen.convert-psm=true` swaps in a different subcommand whose
        option surface is NOT a superset of `convert`'s (it has --psm,
        --decoy_prefix, --labile_mods, --max_glycan_q; it has no --pepxml)."""
        src = tmp_path / "in"; src.mkdir(exist_ok=True)
        psm = src / "psm.tsv"; psm.write_text("x")
        (src / "peptide.tsv").write_text("x")
        mz = src / "run.mzML"; mz.write_text("x")
        params = _defaults("easypqp", {
            "convert_from_psm": True, "labile_mods": "nglyc+",
            "max_glycan_q": 0.01, "decoy_prefix": "rev_",
            "enable_specific_losses": True, "enable_unspecific_losses": True,
            "enable_unannotated": True, "enable_massdiff": True,
            "unimod_xml": str(src / "unimod.xml"), "exclude_range": "-1.5,3.5",
            "precision_digits": 4,
        })
        dry = wrapper_exec.dry_run(
            TOOL_SPECS["easypqp"], params, (mz, psm), _out(tmp_path),  # type: ignore[index]  reason: dynamic spec lookup
        )
        stages = [
            list(step["run"]) for step in dry.steps
            if "run" in step and not any("easypqp_lib_export.py" in str(t) for t in step["run"])
        ]
        assert any("convertpsm" in s for s in stages)
        for stage in stages:
            surface = ("easypqp-convertpsm.flags" if "convertpsm" in stage
                       else "easypqp-library.flags")
            unknown = sorted(_emitted_flags(stage) - _surface(surface))
            assert not unknown, f"{surface} stage emits unknown flags: {unknown}"
