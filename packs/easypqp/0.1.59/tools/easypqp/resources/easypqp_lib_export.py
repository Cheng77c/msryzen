"""Post-process `easypqp library` output into FragPipe's `library.tsv`.

FragPipe does NOT hand easypqp's raw output to DIA-NN. `gen_con_spec_lib.py`
(FragPipe 24.0, tools/speclib/) calls `easypqp library --out
easypqp_lib_openswath.tsv` and then runs `easypqp_lib_export('Spectronaut', …)`
(lines 357-402), which rewrites that 11-column table into the 19-column
`library.tsv` DIA-NN actually consumes. This module is a faithful port of that
function; the only deviations are that paths are explicit instead of
process-cwd, and that a missing RT-alignment pickle is a hard error instead of
a numpy warning.

Usage: easypqp_lib_export.py <lib_dir> <psm_tsv>
  <lib_dir>  directory holding easypqp_lib_openswath.tsv and the
             easypqp_rt_alignment_*.alignment_pkl files; library.tsv is
             written here.
  <psm_tsv>  Philosopher psm.tsv, source of the protein/gene mapping columns.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
import scipy.interpolate


def _compute_avg_rt(lib_dir: pathlib.Path, rt: pd.Series) -> pd.Series:
    align_files = sorted(lib_dir.glob("easypqp_rt_alignment_*.alignment_pkl"))
    if not align_files:
        raise SystemExit(
            "easypqp_lib_export: no easypqp_rt_alignment_*.alignment_pkl under "
            f"{lib_dir} — AverageExperimentalRetentionTime cannot be computed. "
            "Run `easypqp library` with --perform_rt_calibration True."
        )

    def interp(t: pd.DataFrame):
        return scipy.interpolate.interp1d(t.iloc[:, 1], t.iloc[:, 0], bounds_error=False)

    avg_experimental_rt0 = np.nanmean([interp(pd.read_pickle(f))(rt) for f in align_files], axis=0)
    return pd.Series(avg_experimental_rt0, name="AverageExperimentalRetentionTime")


def _annotate_psm_columns(df_lib: pd.DataFrame, psm_tsv: pathlib.Path) -> pd.DataFrame:
    df_psm = pd.read_csv(psm_tsv, sep="\t", na_values="")

    df_psm["AllMappedProteins"] = df_psm.apply(
        lambda x: f"{x['Protein']};{x['Mapped Proteins']}"
        if pd.notna(x["Mapped Proteins"])
        else x["Protein"],
        axis=1,
    )
    t = dict(zip(df_psm["Peptide"], df_psm["AllMappedProteins"], strict=True))
    df_lib["AllMappedProteins"] = df_lib["PeptideSequence"].map(t)

    df_lib = df_lib.dropna(axis="rows", subset="ProteinId")

    df_psm["AllMappedGenes"] = df_psm.apply(
        lambda x: f"{x['Gene']};{x['Mapped Genes']}"
        if pd.notna(x["Mapped Genes"])
        else x["Gene"],
        axis=1,
    )
    t = dict(zip(df_psm["Peptide"], df_psm["AllMappedGenes"], strict=True))
    df_lib["AllMappedGenes"] = df_lib["PeptideSequence"].map(t)

    tt = df_psm.apply(lambda x: 1 if pd.isna(x["Mapped Genes"]) else 0, axis=1)
    ttt = dict(zip(df_psm["Peptide"], tt, strict=True))

    df_lib["Proteotypic"] = df_lib["PeptideSequence"].map(ttt)
    df_lib["Proteotypic"] = df_lib["Proteotypic"].fillna(0)
    df_lib["Proteotypic"] = df_lib["Proteotypic"].astype(int)
    return df_lib


def export(lib_dir: pathlib.Path, psm_tsv: pathlib.Path) -> None:
    openswath = lib_dir / "easypqp_lib_openswath.tsv"
    if not openswath.exists():
        raise SystemExit(f"easypqp_lib_export: {openswath} not found")
    easypqp_lib = pd.read_csv(openswath, sep="\t")

    # Annotation ("y7-H2O^2") → the four fragment columns DIA-NN needs. Without
    # them DIA-NN warns "no fragment charge information found in the library -
    # assuming fragments with charge 1".
    frag_df = easypqp_lib["Annotation"].str.extract(
        r"^([abcxyz])(\d{1,2})(?:-(.*))?\^(\d+)$"
    )
    frag_df.columns = (
        "FragmentType",
        "FragmentSeriesNumber",
        "FragmentLossType",
        "FragmentCharge",
    )
    frag_df = frag_df.reindex(
        columns=[
            "FragmentType",
            "FragmentCharge",
            "FragmentSeriesNumber",
            "FragmentLossType",
        ],
        copy=False,
    )

    rt = easypqp_lib["NormalizedRetentionTime"].squeeze()
    avg_experimental_rt = _compute_avg_rt(lib_dir, rt)

    # FragPipe always exports as 'Spectronaut' (gen_con_spec_lib.py:578).
    easypqp_lib["ModifiedPeptideSequence"] = easypqp_lib[
        "ModifiedPeptideSequence"
    ].str.replace(".(UniMod:", "(UniMod:", regex=False)
    easypqp_lib["ModifiedPeptideSequence"] = easypqp_lib[
        "ModifiedPeptideSequence"
    ].str.replace("+", "", regex=False)

    df_lib = pd.concat([easypqp_lib, frag_df, avg_experimental_rt], axis=1)
    df_lib = _annotate_psm_columns(df_lib, psm_tsv)
    df_lib.to_csv(lib_dir / "library.tsv", sep="\t", index=False)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    export(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
