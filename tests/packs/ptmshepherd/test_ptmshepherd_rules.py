"""Exact-message refusal and wrapper contract tests for ptmshepherd."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service import checks, toolsandbox
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.models import InputError, ParamError
from topdown_agent.service.specs import TOOL_SPECS

pytestmark = pytest.mark.usefixtures("roomy_host_memory")


def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: pd.default
        for name, pd in TOOL_SPECS["ptmshepherd"].param_defs.items()
        if pd.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


def _seed(tmp_path: Path) -> tuple[Path, Path]:
    rep = tmp_path / "rep"
    rep.mkdir()
    psm = rep / "psm.tsv"
    psm.write_text("Spectrum\tPeptide\nr1.1.1.2\tPEPTIDEK\n", encoding="utf-8")
    spec = tmp_path / "spec"
    spec.mkdir()
    mz = spec / "a.mzML"
    mz.write_text("<mzML/>", encoding="utf-8")
    return psm, mz


class TestValidateMessages:
    """Former validate_inputs refusals keep exact hook wording under the step/rule prefix."""

    def test_no_inputs_lists_both_missing_labels(self) -> None:
        spec = TOOL_SPECS["ptmshepherd"]
        with pytest.raises(InputError) as exc:
            checks.validate_inputs(spec, (), _defaults())
        assert str(exc.value) == (
            "step 'ptmshepherd' [inputs.groups.psms]: ptmshepherd requires "
            "['psm.tsv (from philosopher-report)', 'mzML (from msconvert)'] among inputs, got []"
        )

    def test_no_mzml_lists_spectra_label(self, tmp_path: Path) -> None:
        psm, _ = _seed(tmp_path)
        with pytest.raises(InputError) as exc:
            checks.validate_inputs(TOOL_SPECS["ptmshepherd"], (psm,), _defaults())
        assert str(exc.value) == (
            "step 'ptmshepherd' [inputs.groups.spectra]: ptmshepherd requires "
            "['mzML (from msconvert)'] among inputs, got ['psm.tsv']"
        )

    def test_no_psm_rejects_non_psm_tsv_with_all_names(self, tmp_path: Path) -> None:
        _, mz = _seed(tmp_path)
        pep = mz.parent.parent / "rep" / "peptide.tsv"
        pep.write_text("Peptide\nPEPTIDEK\n", encoding="utf-8")
        with pytest.raises(InputError) as exc:
            checks.validate_inputs(TOOL_SPECS["ptmshepherd"], (mz, pep), _defaults())
        assert str(exc.value) == (
            "step 'ptmshepherd' [inputs.groups.psms]: ptmshepherd requires "
            "['psm.tsv (from philosopher-report)'] among inputs, got ['a.mzML', 'peptide.tsv']"
        )

    def test_missing_psm_file_reports_path(self, tmp_path: Path) -> None:
        _, mz = _seed(tmp_path)
        missing = tmp_path / "rep" / "psm.tsv"
        missing.unlink()
        with pytest.raises(InputError) as exc:
            checks.validate_inputs(TOOL_SPECS["ptmshepherd"], (missing, mz), _defaults())
        assert str(exc.value) == f"step 'ptmshepherd' [inputs.psms.exists]: input does not exist: {missing}"

    def test_missing_optional_fasta_reports_path(self, tmp_path: Path) -> None:
        psm, mz = _seed(tmp_path)
        gone = tmp_path / "db" / "gone.fasta"
        with pytest.raises(InputError) as exc:
            checks.validate_inputs(TOOL_SPECS["ptmshepherd"], (psm, mz, gone), _defaults())
        assert str(exc.value) == f"step 'ptmshepherd' [inputs.exists]: input does not exist: {gone}"


class TestWrapperContract:
    """PTM-Shepherd executes as a wrapper pack with C1 typed refusals and jvm_heap lease."""

    def test_spec_is_wrapper_pack(self) -> None:
        assert toolsandbox.is_wrapper_pack(TOOL_SPECS["ptmshepherd"])

    def test_wrapper_dry_run_leases_heap_env(self, tmp_path: Path) -> None:
        psm, mz = _seed(tmp_path)
        out = tmp_path / "out"
        out.mkdir()
        res = wrapper_exec.dry_run(TOOL_SPECS["ptmshepherd"], _defaults({"ram_gb": 12}), (psm, mz), out)
        assert "-Xmx12G" in res.inner_argv
        assert res.env["MSRYZEN_HEAP_MB"] == str(12 * 1024)

    def test_wrapper_refuses_missing_psm_as_input_error(self, tmp_path: Path) -> None:
        _, mz = _seed(tmp_path)
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(InputError) as exc:
            wrapper_exec.dry_run(TOOL_SPECS["ptmshepherd"], _defaults(), (mz,), out)
        assert str(exc.value) == "ptmshepherd requires a psm.tsv input"

    def test_wrapper_refuses_missing_spectra_as_input_error(self, tmp_path: Path) -> None:
        psm, _ = _seed(tmp_path)
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(InputError) as exc:
            wrapper_exec.dry_run(TOOL_SPECS["ptmshepherd"], _defaults(), (psm,), out)
        assert str(exc.value) == "ptmshepherd requires an mzML/mzXML input (spectra source)"

    def test_wrapper_refuses_duplicate_spectra_basename(self, tmp_path: Path) -> None:
        psm, mz = _seed(tmp_path)
        d2 = tmp_path / "spec2"
        d2.mkdir()
        mz2 = d2 / "a.mzML"
        mz2.write_text("<mzML><!-- 2 --></mzML>", encoding="utf-8")
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(InputError) as exc:
            wrapper_exec.dry_run(TOOL_SPECS["ptmshepherd"], _defaults(), (psm, mz, mz2), out)
        assert str(exc.value) == (
            f"ptmshepherd: two spectra inputs share the name 'a.mzML' "
            f"({mz} vs {mz2}); runs are told apart by file name, rename one"
        )

    def test_wrapper_refuses_space_in_spectra_dir(self, tmp_path: Path) -> None:
        psm, _ = _seed(tmp_path)
        bad_dir = tmp_path / "my spec"
        bad_dir.mkdir()
        mz = bad_dir / "a.mzML"
        mz.write_text("<mzML/>", encoding="utf-8")
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(InputError) as exc:
            wrapper_exec.dry_run(TOOL_SPECS["ptmshepherd"], _defaults(), (psm, mz), out)
        assert str(exc.value) == (
            f"ptmshepherd cannot read the spectra directory path {str(bad_dir)!r}: "
            "PTM-Shepherd splits its dataset line on whitespace, so the path must not contain spaces. "
            "Rename the folder or file (or move the workspace) to a path without spaces."
        )

    @pytest.mark.parametrize(("extra_params", "expected"), [
        ("threads 7", "extra_params entry must be 'key = value', got: 'threads 7'"),
        (" = 7", "extra_params entry has an empty key: '= 7'"),
    ])
    def test_wrapper_refuses_malformed_extra_params_as_param_error(
        self, tmp_path: Path, extra_params: str, expected: str,
    ) -> None:
        psm, mz = _seed(tmp_path)
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(ParamError) as exc:
            wrapper_exec.dry_run(
                TOOL_SPECS["ptmshepherd"],
                _defaults({"extra_params": extra_params}),
                (psm, mz),
                out,
            )
        assert str(exc.value) == expected

    @pytest.mark.parametrize(("param", "expected"), [
        ("annotation_tol", "float() argument must be a string or a real number, not 'NoneType'"),
        ("histo_bindivs", "int() argument must be a string, a bytes-like object or a real number, not 'NoneType'"),
    ])
    def test_wrapper_refuses_null_numeric_param_as_param_error(
        self, tmp_path: Path, param: str, expected: str,
    ) -> None:
        psm, mz = _seed(tmp_path)
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(ParamError) as exc:
            wrapper_exec.dry_run(TOOL_SPECS["ptmshepherd"], _defaults({param: None}), (psm, mz), out)
        assert str(exc.value) == expected
