"""Exact-message declarative refusal and wrapper contract tests for ionquant."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service import checks, toolsandbox
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.models import InputError, ParamError
from topdown_agent.service.specs import TOOL_SPECS

pytestmark = pytest.mark.usefixtures("roomy_host_memory")

_PLAIN_MZML = (
    '<?xml version="1.0" encoding="utf-8"?>\n'
    '<indexedmzML xmlns="http://psi.hupo.org/ms/mzml">\n<mzML>\n'
    '<run id="r1"><spectrumList count="1">'
    '<spectrum index="0" id="controllerType=0 controllerNumber=1 scan=1" defaultArrayLength="0">'
    '<cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="1"/>'
    "</spectrum></spectrumList></run>\n</mzML>\n</indexedmzML>\n"
)


def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: pd.default
        for name, pd in TOOL_SPECS["ionquant"].param_defs.items()
        if pd.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


def _seed(tmp_path: Path) -> tuple[Path, Path]:
    rep = tmp_path / "rep"
    rep.mkdir()
    psm = rep / "psm.tsv"
    psm.write_text("Spectrum\tPeptide\tAssigned Modifications\nr1.1.1.2\tPEPTIDEK\t\n", encoding="utf-8")
    spec = tmp_path / "spec"
    spec.mkdir()
    mz = spec / "a.mzML"
    mz.write_text(_PLAIN_MZML, encoding="utf-8")
    return psm, mz


class TestValidateMessages:
    """Every former validate_inputs refusal keeps its exact body under the step/rule prefix."""

    def test_no_inputs_requires_mzml(self) -> None:
        with pytest.raises(InputError) as exc:
            checks.validate_inputs(TOOL_SPECS["ionquant"], (), _defaults())
        assert str(exc.value) == (
            "step 'ionquant' [inputs.groups.spectra]: ionquant requires at least one .mzML spectral input"
        )

    def test_no_mzml_requires_mzml(self, tmp_path: Path) -> None:
        psm, _ = _seed(tmp_path)
        with pytest.raises(InputError) as exc:
            checks.validate_inputs(TOOL_SPECS["ionquant"], (psm,), _defaults())
        assert str(exc.value) == (
            "step 'ionquant' [inputs.groups.spectra]: ionquant requires at least one .mzML spectral input"
        )

    def test_no_psm_rejects_other_tsv(self, tmp_path: Path) -> None:
        _, mz = _seed(tmp_path)
        pep = tmp_path / "rep" / "peptide.tsv"
        pep.write_text("Peptide\nPEPTIDEK\n", encoding="utf-8")
        with pytest.raises(InputError) as exc:
            checks.validate_inputs(TOOL_SPECS["ionquant"], (mz, pep), _defaults())
        assert str(exc.value) == (
            "step 'ionquant' [inputs.groups.psms]: ionquant requires at least one psm.tsv (from philosopher-report)"
        )

    def test_missing_input_reports_path(self, tmp_path: Path) -> None:
        psm, _ = _seed(tmp_path)
        gone = tmp_path / "spec" / "gone.mzML"
        with pytest.raises(InputError) as exc:
            checks.validate_inputs(TOOL_SPECS["ionquant"], (psm, gone), _defaults())
        assert str(exc.value) == f"step 'ionquant' [inputs.spectra.exists]: ionquant input does not exist: {gone}"

    def test_annotation_missing_reports_exact_message_without_relative_note(self, tmp_path: Path) -> None:
        psm, mz = _seed(tmp_path)
        gone = tmp_path / "ann" / "gone.txt"
        params = _defaults({
            "perform_isoquant": True,
            "annotation_file": str(gone),
            "_workspace_root": str(tmp_path),
        })
        with pytest.raises(InputError) as exc:
            checks.validate_inputs(TOOL_SPECS["ionquant"], (psm, mz), params)
        assert str(exc.value) == (
            f"step 'ionquant' [path_params.annotation_file]: ionquant annotation_file does not exist: {gone}"
            "；请改用 run_workflow 的 annotation_path，或给出存在的文件路径"
        )

    def test_annotation_relative_missing_appends_workspace_note(self, tmp_path: Path) -> None:
        psm, mz = _seed(tmp_path)
        ws = tmp_path / "ws"
        ws.mkdir()
        params = _defaults({
            "perform_isoquant": True,
            "annotation_file": "ann/gone.txt",
            "_workspace_root": str(ws),
        })
        with pytest.raises(InputError) as exc:
            checks.validate_inputs(TOOL_SPECS["ionquant"], (psm, mz), params)
        expected = ws / "ann" / "gone.txt"
        assert str(exc.value) == (
            "step 'ionquant' [path_params.annotation_file]: "
            f"ionquant annotation_file does not exist: {expected}"
            "（参数值为 ann/gone.txt，相对路径按工作区解析）"
            "；请改用 run_workflow 的 annotation_path，或给出存在的文件路径"
        )

    def test_group_bad_entry_reports_exact_message(self, tmp_path: Path) -> None:
        psm, mz = _seed(tmp_path)
        params = _defaults({
            "perform_isoquant": True,
            "annotation_by_group": ["rep"],
            "_workspace_root": str(tmp_path),
        })
        with pytest.raises(InputError) as exc:
            checks.validate_inputs(TOOL_SPECS["ionquant"], (psm, mz), params)
        assert str(exc.value) == (
            "step 'ionquant' [path_params.annotation_by_group.format]: "
            "ionquant annotation_by_group entry 'rep': expected '<group>=<file>'"
        )

    def test_group_file_missing_reports_exact_message(self, tmp_path: Path) -> None:
        psm, mz = _seed(tmp_path)
        gone = tmp_path / "ann" / "gone.txt"
        params = _defaults({
            "perform_isoquant": True,
            "annotation_by_group": [f"rep={gone}"],
            "_workspace_root": str(tmp_path),
        })
        with pytest.raises(InputError) as exc:
            checks.validate_inputs(TOOL_SPECS["ionquant"], (psm, mz), params)
        assert str(exc.value) == (
            "step 'ionquant' [path_params.annotation_by_group]: "
            f"ionquant annotation_by_group: the file of group 'rep' does not exist: {gone}"
        )

    def test_duplicate_sample_names_across_groups_reports_exact_message(self, tmp_path: Path) -> None:
        psm, mz = _seed(tmp_path)
        ann = tmp_path / "ann"
        ann.mkdir()
        p1 = ann / "p1.txt"
        p2 = ann / "p2.txt"
        p1.write_text("126 a\n127N b\n", encoding="utf-8")
        p2.write_text("126 a\n127N c\n", encoding="utf-8")
        params = _defaults({
            "perform_isoquant": True,
            "annotation_by_group": [f"rep={p1}", f"other={p2}"],
            "_workspace_root": str(tmp_path),
        })
        with pytest.raises(InputError) as exc:
            checks.validate_inputs(TOOL_SPECS["ionquant"], (psm, mz), params)
        assert str(exc.value) == (
            "step 'ionquant' [path_params.annotation_by_group.unique_column]: "
            f"ionquant annotation_by_group: sample name 'a' is in both {p1} and {p2}; "
            "FragPipe requires annotation sample names to be unique across plexes"
        )

    def test_ionmobility_without_mobility_lists_all_files(self, tmp_path: Path) -> None:
        psm, mz1 = _seed(tmp_path)
        mz2 = mz1.parent / "b.mzML"
        mz2.write_text(_PLAIN_MZML, encoding="utf-8")
        with pytest.raises(InputError) as exc:
            checks.validate_inputs(TOOL_SPECS["ionquant"], (psm, mz1, mz2), _defaults({"ionmobility": True}))
        assert str(exc.value) == (
            "step 'ionquant' [mzml.ion_mobility]: "
            "ionquant: ionmobility=true, but these mzML files carry no ion mobility "
            "(no ion mobility array or 1/K0 value in their first spectra): a.mzML, b.mzML. "
            "IonQuant would crash loading them. Set ionmobility=false for this data."
        )


class TestWrapperContract:
    """IonQuant runs as a wrapper pack with no hooks.py, jvm_heap lease, and C1 typed refusals."""

    def test_pack_is_wrapper_without_hooks_py(self) -> None:
        spec = TOOL_SPECS["ionquant"]
        assert toolsandbox.is_wrapper_pack(spec)
        assert spec.pack is not None
        assert not (spec.pack.tool_dir / "hooks.py").exists()
        assert (spec.pack.tool_dir / "scripts" / "run.py").is_file()
        run = spec.pack.meta["run"]
        assert run["mount_roots"] == [{"root": "fragpipe"}]
        assert set(run["mount_siblings"]["psms"]) == {"peptide.tsv", "protein.tsv", "ptmshepherd_source.txt"}

    def test_wrapper_dry_run_leases_heap_env(self, tmp_path: Path) -> None:
        psm, mz = _seed(tmp_path)
        out = tmp_path / "out"
        out.mkdir()
        res = wrapper_exec.dry_run(TOOL_SPECS["ionquant"], _defaults({"ram_gb": 12}), (psm, mz), out)
        assert "-Xmx12G" in res.inner_argv
        assert res.env["MSRYZEN_HEAP_MB"] == str(12 * 1024)

    def test_wrapper_refuses_unbalanced_extra_cmdline_as_param_error(self, tmp_path: Path) -> None:
        psm, mz = _seed(tmp_path)
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(ParamError) as exc:
            wrapper_exec.dry_run(
                TOOL_SPECS["ionquant"],
                _defaults({"extra_cmdline": "--filelist 'oops"}),
                (psm, mz),
                out,
            )
        assert str(exc.value) == "extra_cmdline is not shell-parsable: No closing quotation"

    def test_wrapper_refuses_missing_group_annotation_as_input_error(self, tmp_path: Path) -> None:
        psm1, mz = _seed(tmp_path)
        rep2 = tmp_path / "rep2"
        rep2.mkdir()
        psm2 = rep2 / "psm.tsv"
        psm2.write_text("Spectrum\tPeptide\nr2.1.1.2\tOTHERK\n", encoding="utf-8")
        ann = tmp_path / "ann.txt"
        ann.write_text("126 s1\n", encoding="utf-8")
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(InputError) as exc:
            wrapper_exec.dry_run(
                TOOL_SPECS["ionquant"],
                _defaults({
                    "perform_isoquant": True,
                    "perform_ms1quant": False,
                    "annotation_by_group": [f"rep={ann}"],
                }),
                (psm1, psm2, mz),
                out,
            )
        assert str(exc.value) == (
            "ionquant: no annotation for experiment group 'rep2' "
            "(annotation_by_group has ['rep']); another group's file is not used"
        )
