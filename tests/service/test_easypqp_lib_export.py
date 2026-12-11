"""A library.tsv that DIA-NN *loads* is not a library.tsv DIA-NN can *use*.

FragPipe never hands easypqp's raw output to DIA-NN. `gen_con_spec_lib.py`
(fragpipe-24.0/tools/speclib/, lines 357-402) runs `easypqp library --out
easypqp_lib_openswath.tsv` and then post-processes that 11-column table into
the 19-column `library.tsv` DIA-NN actually consumes: it parses the
`Annotation` string into FragmentType/FragmentCharge/FragmentSeriesNumber/
FragmentLossType, back-interpolates AverageExperimentalRetentionTime from the
RT-alignment pickles, joins AllMappedProteins/AllMappedGenes/Proteotypic off
psm.tsv, drops rows with no ProteinId, and strips the '+' out of
ModifiedPeptideSequence.

We skipped all of it and shipped easypqp's raw 11 columns. Nothing in the
harness noticed:

    * `easypqp library` exits 0 and writes a well-formed TSV;
    * validate_output only looked for *a* fragment m/z column and ≥1 row —
      both present;
    * DIA-NN then *loads* the library and prints its precursor count, so even
      a log-tail check looks healthy.

The damage only shows up two lines later, and only in a real run:

    fp-chemprot-abpp-diatop   WARNING: no fragment charge information found in
                              the library ... ERROR: unknown modification:
                              +280.18991  → exit -11 (SIGSEGV)
    fp-nonspecific-hla-dia    same warning → ERROR: unknown modification:
                              UniMod:312  → exit -11 (SIGSEGV)

Isolated empirically (2026-07-28, PXD027578 / PXD005573): adding *only* the
four fragment columns to the otherwise-untouched library removes both the
charge warning and the unknown-modification error. Without fragment
annotations DIA-NN has to regenerate every transition from the modified
sequence, which forces it to resolve every modification name; with them it
uses the tabulated m/z and never looks. So the "unknown modification" crash
was never a modification-naming bug — it was the missing annotation columns.

These tests pin the export contract at the two seams a unit test can reach:
the argv the spec builds, and the table the exporter writes.
"""
from __future__ import annotations

import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.specs import TOOL_SPECS


def _export_script() -> Path:
    pack = TOOL_SPECS["easypqp"].pack
    assert pack is not None
    return pack.tool_dir / "resources" / "easypqp_lib_export.py"


def _chain(params: dict, inputs: tuple[Path, ...], out: Path) -> str:
    out.mkdir(parents=True, exist_ok=True)
    dry = wrapper_exec.dry_run(TOOL_SPECS["easypqp"], params, inputs, out)
    return " && ".join(shlex.join(step["run"]) for step in dry.steps if "run" in step)

pd = pytest.importorskip("pandas")


def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: p.default
        for name, p in TOOL_SPECS["easypqp"].param_defs.items()
        if p.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


def _make_inputs(tmp_path: Path, n_mzml: int = 1) -> tuple[Path, ...]:
    pep = tmp_path / "interact-stub.pep.xml"
    pep.write_text("<msms_pipeline_analysis/>")
    mzmls = []
    for i in range(n_mzml):
        m = tmp_path / f"run{i}.mzML"
        m.write_text("<mzML/>")
        mzmls.append(m)
    psm = tmp_path / "psm.tsv"
    psm.write_text("PSMId\tPeptide\n")
    return (pep, *mzmls, psm)


# FragPipe's column set and order (gen_con_spec_lib.py easypqp_lib_export):
# base 11 + 4 fragment + AverageExperimentalRetentionTime + the 3 psm.tsv joins.
FRAGPIPE_COLUMNS = [
    "PrecursorMz", "ProductMz", "Annotation", "ProteinId", "GeneName",
    "PeptideSequence", "ModifiedPeptideSequence", "PrecursorCharge",
    "LibraryIntensity", "NormalizedRetentionTime", "PrecursorIonMobility",
    "FragmentType", "FragmentCharge", "FragmentSeriesNumber", "FragmentLossType",
    "AverageExperimentalRetentionTime", "AllMappedProteins", "AllMappedGenes",
    "Proteotypic",
]


class TestBuildCommand:
    def test_library_writes_the_openswath_intermediate_not_library_tsv(
        self, tmp_path: Path
    ) -> None:
        """`easypqp library --out` must target the intermediate; library.tsv is
        the exporter's product, not easypqp's."""
        out = tmp_path / "out"
        chain = _chain(_defaults(), _make_inputs(tmp_path), out)
        assert f"--out {out / 'easypqp_lib_openswath.tsv'}" in chain
        assert f"--out {out / 'library.tsv'}" not in chain

    def test_chain_ends_with_the_fragpipe_export(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        inputs = _make_inputs(tmp_path)
        chain = _chain(_defaults(), inputs, out)
        psm = inputs[-1]
        assert chain.rstrip().endswith(
            f"{_export_script()} {out} {psm}"
        ), chain[-200:]

    def test_single_run_no_longer_disables_rt_calibration(
        self, tmp_path: Path
    ) -> None:
        """The export back-interpolates AverageExperimentalRetentionTime from
        `easypqp_rt_alignment_*.alignment_pkl`, which only exists when RT
        calibration runs. A previous workaround forced it off whenever there
        was exactly one mzML, on the theory that self-alignment is degenerate.
        It is not: on PXD027578 (1 run) the self-merge finds all 14207 peptides
        and alignment succeeds. FragPipe never passes the flag at all."""
        out = tmp_path / "out"
        chain = _chain(_defaults(), _make_inputs(tmp_path, n_mzml=1), out)
        assert "--perform_rt_calibration True" in chain
        assert "--perform_im_calibration True" in chain

    def test_explicit_opt_out_still_honoured(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        chain = _chain(
            _defaults({"perform_rt_calibration": False,
                       "perform_im_calibration": False}),
            _make_inputs(tmp_path, n_mzml=2), out,
        )
        assert "--perform_rt_calibration False" in chain
        assert "--perform_im_calibration False" in chain


def _seed_export_inputs(d: Path) -> Path:
    """Minimal but structurally real easypqp output + RT alignment + psm.tsv."""
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "PrecursorMz": [500.1, 500.1, 600.2, 700.3],
        "ProductMz": [242.1, 244.1, 301.2, 401.3],
        # b/y with and without a neutral loss, charges 1 and 2
        "Annotation": ["b2^1", "y2^2", "y7-H2O^1", "b3^1"],
        "ProteinId": ["P1", "P1", "P2", None],
        "GeneName": ["G1", "G1", "G2", None],
        "PeptideSequence": ["PEPTIDEK", "PEPTIDEK", "SHAREDK", "ORPHANK"],
        "ModifiedPeptideSequence": [
            "PEPC[+280.18991]TIDEK", "PEPC[+280.18991]TIDEK",
            ".(UniMod:1)SHAREDK", "ORPHANK",
        ],
        "PrecursorCharge": [2, 2, 3, 2],
        "LibraryIntensity": [1000.0, 2000.0, 3000.0, 4000.0],
        "NormalizedRetentionTime": [10.0, 10.0, 50.0, 90.0],
        "PrecursorIonMobility": [None, None, None, None],
    }).to_csv(d / "easypqp_lib_openswath.tsv", sep="\t", index=False)

    # alignment pkl: column 0 = experimental RT, column 1 = normalized (irt)
    pd.DataFrame({
        "retention_time": [100.0, 500.0, 900.0],
        "irt": [10.0, 50.0, 90.0],
    }).to_pickle(d / "easypqp_rt_alignment_run0.alignment_pkl")

    psm = d / "psm.tsv"
    pd.DataFrame({
        "Peptide": ["PEPTIDEK", "SHAREDK", "ORPHANK"],
        "Protein": ["sp|P1|", "sp|P2|", "sp|P3|"],
        "Mapped Proteins": [None, "sp|P9|", None],
        "Gene": ["G1", "G2", "G3"],
        "Mapped Genes": [None, "G9", None],
    }).to_csv(psm, sep="\t", index=False)
    return psm


def _run_export(d: Path, psm: Path) -> pd.DataFrame:
    proc = subprocess.run(
        [sys.executable, str(_export_script()), str(d), str(psm)],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    return pd.read_csv(d / "library.tsv", sep="\t")


class TestExport:
    def test_produces_fragpipes_column_set_in_order(self, tmp_path: Path) -> None:
        psm = _seed_export_inputs(tmp_path)
        assert list(_run_export(tmp_path, psm).columns) == FRAGPIPE_COLUMNS

    def test_annotation_is_split_into_fragment_fields(self, tmp_path: Path) -> None:
        """The missing FragmentCharge column is what made DIA-NN fall back to
        regenerating transitions — the actual cause of both crashes."""
        psm = _seed_export_inputs(tmp_path)
        lib = _run_export(tmp_path, psm).set_index("Annotation")
        assert lib.loc["b2^1", ["FragmentType", "FragmentCharge",
                                "FragmentSeriesNumber"]].tolist() == ["b", 1, 2]
        assert lib.loc["y2^2", "FragmentCharge"] == 2
        assert lib.loc["y7-H2O^1", "FragmentLossType"] == "H2O"
        assert pd.isna(lib.loc["b2^1", "FragmentLossType"])

    def test_modified_sequence_is_normalised(self, tmp_path: Path) -> None:
        psm = _seed_export_inputs(tmp_path)
        seqs = set(_run_export(tmp_path, psm)["ModifiedPeptideSequence"])
        assert "PEPC[280.18991]TIDEK" in seqs   # '+' stripped
        assert "(UniMod:1)SHAREDK" in seqs      # leading '.' collapsed
        assert not any("+" in s or s.startswith(".") for s in seqs)

    def test_average_experimental_rt_is_back_interpolated(
        self, tmp_path: Path
    ) -> None:
        psm = _seed_export_inputs(tmp_path)
        lib = _run_export(tmp_path, psm)
        rt = dict(zip(lib["NormalizedRetentionTime"],
                      lib["AverageExperimentalRetentionTime"]))
        assert rt[10.0] == pytest.approx(100.0)
        assert rt[50.0] == pytest.approx(500.0)

    def test_psm_mapping_columns_are_joined(self, tmp_path: Path) -> None:
        psm = _seed_export_inputs(tmp_path)
        lib = _run_export(tmp_path, psm).set_index("PeptideSequence")
        assert lib.loc["SHAREDK", "AllMappedProteins"] == "sp|P2|;sp|P9|"
        assert lib.loc["SHAREDK", "AllMappedGenes"] == "G2;G9"
        # shared peptide → not proteotypic; unshared → proteotypic
        assert lib.loc["SHAREDK", "Proteotypic"] == 0
        assert set(lib.loc["PEPTIDEK", "Proteotypic"]) == {1}

    def test_rows_without_protein_id_are_dropped(self, tmp_path: Path) -> None:
        psm = _seed_export_inputs(tmp_path)
        lib = _run_export(tmp_path, psm)
        assert "ORPHANK" not in set(lib["PeptideSequence"])
        assert len(lib) == 3

    def test_missing_alignment_pickle_is_a_hard_error(self, tmp_path: Path) -> None:
        """Silently emitting a library without AverageExperimentalRetentionTime
        is exactly the class of failure this whole file is about."""
        psm = _seed_export_inputs(tmp_path)
        (tmp_path / "easypqp_rt_alignment_run0.alignment_pkl").unlink()
        proc = subprocess.run(
            [sys.executable, str(_export_script()), str(tmp_path), str(psm)],
            capture_output=True, text=True,
        )
        assert proc.returncode != 0
        assert "alignment_pkl" in proc.stderr


