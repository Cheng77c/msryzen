"""Regression tests for L2b-F24: full -B PTM dictionary, ppm PTM tolerance, and 0.02 Da guards."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from topdown_agent.runtime import ptm_format
from topdown_agent.runtime.experimentalist import ptm_evidence, sav_table
from topdown_agent.runtime.experimentalist.ptm_protocol import load_dictionary
from topdown_agent.runtime.experimentalist.stages.execute_io import _build_args

_TSV_HEADER = (
    "Data file name\tPrsm ID\tSpectrum ID\tFragmentation\tScan(s)\tRetention time\t"
    "# Masses\tCharge\tPrecursor mass\tAdjusted precursor mass\tProteoform ID\t"
    "Feature intensity\tFeature score\tFeature apex time\t# Protein hits\t"
    "Protein accession\tProtein description\tFirst residue\tLast residue\t"
    "Special amino acids\tDatabase protein sequence\tPrevious amino acid\t"
    "Proteoform\tNext amino acid\tProteoform mass\tProtein N-terminal form\t"
    "Fixed PTMs\t# Unexpected modifications\tUnexpected modifications\t"
    "# Variable PTMs\tVariable PTMs\tMIScore\t# Matched masses\t"
    "# Matched fragments\tE-value\tSpectrum-level Q-value\tProteoform-level Q-value\n"
)


def _write_mass_shift_tsv(path: Path, rows_spec: list[tuple[str, str]]) -> None:
    """Write passing proteoform rows keyed by (proteoform_mass_cell, unexpected_mod_cell)."""
    lines = [_TSV_HEADER]
    for i, (pmass_cell, shift_cell) in enumerate(rows_spec):
        n_unexp = len(ptm_evidence.parse_shift_column(shift_cell))
        lines.append(
            f"d\t{i}\t{i}\tCID\t{i}\t10\t100\t10\t1000.0\t1000.0\tp{i}\t\t\t\t1\t"
            f"ACC{i}\tx\t1\t10\t\tSEQ\t-\tM.ABCDEF.G\t-\t{pmass_cell}\tNONE\t\t"
            f"{n_unexp}\t{shift_cell}\t0\t\t-\t10\t10\t0.001\t0.005\t0.005\n"
        )
    path.write_text("".join(lines), encoding="utf-8")


def test_build_args_uses_full_local_ptm_dictionary_for_b_trials(tmp_path: Path) -> None:
    """When -b is passed, -B must write and pass local_ptm_mod.txt with the full PTM dictionary."""
    d_var = tmp_path / "var"
    d_var.mkdir()
    args_var = _build_args({"num_shift": 1, "variable_ptms": "oxidation"}, work_dir=d_var)
    assert args_var[args_var.index("--variable-ptm-file-name") + 1] == "ptm_mod.txt"
    assert args_var[args_var.index("--local-ptm-file-name") + 1] == "local_ptm_mod.txt"
    assert args_var[args_var.index("--miscore-threshold") + 1] == "0.15"

    local_path = d_var / "local_ptm_mod.txt"
    assert local_path.is_file()
    local_text = local_path.read_text(encoding="utf-8")
    parsed = ptm_format.parse_modifications(local_text)
    names = {m["name"] for m in parsed}
    assert {
        "Acetylation any",
        "Acetylation N-term",
        "Phosphorylation",
        "Oxidation",
        "Succinylation",
        "Deamidation",
        "Carbamidomethyl",
        "GG remnant",
        "SUMO remnant",
        "PyroGlu from Q",
        "Formylation any",
    } <= names
    keys = [(round(float(m["mass"]), 6), str(m["residues"]), str(m["position"])) for m in parsed]
    assert len(keys) == len(set(keys))

    d_strat = tmp_path / "strat"
    d_strat.mkdir()
    args_strat = _build_args({"ptm_strategy": "histone_hybrid"}, work_dir=d_strat)
    assert args_strat[args_strat.index("--local-ptm-file-name") + 1] == "local_ptm_mod.txt"
    assert args_strat[args_strat.index("--miscore-threshold") + 1] == "0.15"
    assert (d_strat / "local_ptm_mod.txt").is_file()


def test_local_ptm_mod_text_covers_all_atomic_ptms() -> None:
    """Default local_ptm_mod_text emits every representable atomic PTM entry cleanly."""
    atomic = load_dictionary()["atomic_ptms"]
    text = ptm_evidence.local_ptm_mod_text()
    parsed = ptm_format.parse_modifications(text)
    emitted_keys = {(round(float(m["mass"]), 6), str(m["residues"]), str(m["position"])) for m in parsed}
    expected_keys = {
        (round(float(m["mass"]), 6), str(m["residues"]), str(m["position"]))
        for p in atomic.values()
        for m in ptm_format.modifications_for_sites(p["name"], p["mass"], p["residues"], unimod_id=-1)
        if "-" not in str(m.get("residues", ""))
    }
    assert emitted_keys == expected_keys
    assert len(parsed) == len(emitted_keys)


def test_num_shift_gte_1_binds_local_ptm_and_zero_stays_unchanged(tmp_path: Path) -> None:
    """Unknown-shift searches with num_shift >= 1 bind -B and -H; num_shift=0 without -b stays unchanged."""
    for idx, cfg in enumerate(({"num_shift": 0}, {"ptm_strategy": "unknown_only", "num_shift": 0})):
        d = tmp_path / f"zero_{idx}"
        d.mkdir()
        args = _build_args(cfg, work_dir=d)
        assert args == ["--num-shift", "0"]
        assert not (d / "local_ptm_mod.txt").exists()

    for idx, cfg in enumerate(({}, {"num_shift": 1}, {"num_shift": 2})):
        d = tmp_path / f"shift_{idx}"
        d.mkdir()
        args = _build_args(cfg, work_dir=d)
        assert args[args.index("--local-ptm-file-name") + 1] == "local_ptm_mod.txt"
        assert args[args.index("--miscore-threshold") + 1] == "0.15"
        assert (d / "local_ptm_mod.txt").is_file()
        if "num_shift" in cfg:
            assert args[args.index("--num-shift") + 1] == str(cfg["num_shift"])


def test_ptm_match_tolerance_scales_by_proteoform_mass_and_clamps() -> None:
    """Tolerance uses clamp(proteoform_mass * 10e-6, 0.05, 0.15) with 0.05 Da fallback."""
    assert ptm_evidence.ptm_match_tolerance(None) == pytest.approx(0.05)
    assert ptm_evidence.ptm_match_tolerance(0.0) == pytest.approx(0.05)
    assert ptm_evidence.ptm_match_tolerance(-12000.0) == pytest.approx(0.05)
    assert ptm_evidence.ptm_match_tolerance(float("nan")) == pytest.approx(0.05)
    assert ptm_evidence.ptm_match_tolerance(float("inf")) == pytest.approx(0.05)
    assert ptm_evidence.ptm_match_tolerance(1000.0) == pytest.approx(0.05)
    assert ptm_evidence.ptm_match_tolerance(5000.0) == pytest.approx(0.05)
    assert ptm_evidence.ptm_match_tolerance(14000.0) == pytest.approx(0.14)
    assert ptm_evidence.ptm_match_tolerance(15000.0) == pytest.approx(0.15)
    assert ptm_evidence.ptm_match_tolerance(30000.0) == pytest.approx(0.15)


def test_mass_scaled_tolerance_and_tied_nearest_neighbor_order(tmp_path: Path) -> None:
    """Proteoform-mass scaling widens PTM matching to <=0.15 Da and keeps tied candidates sorted."""
    # +16.08 is 0.085 Da from oxidation (15.994915): inside 14 kDa tol (0.14), outside 1 kDa/missing (0.05).
    tsv_14k = tmp_path / "pf14k_toppic_proteoform.tsv"
    _write_mass_shift_tsv(tsv_14k, [("14000.0", "+16.08:[2]")] * 3)
    masses_14k = ptm_evidence.parse_proteoform_tsv(tsv_14k, roots=(tmp_path,))
    assert len(masses_14k) == 3
    assert all(isinstance(m, float) and math.isclose(m, 16.08) for m in masses_14k)
    copied = copy.deepcopy(masses_14k)
    assert json.loads(json.dumps(copied)) == [16.08, 16.08, 16.08]
    ev_14k = ptm_evidence.summarize_by_trial({"t1": masses_14k})
    assert ptm_evidence.recommend(ev_14k) == ["oxidation"]

    tsv_small = tmp_path / "pfsmall_toppic_proteoform.tsv"
    _write_mass_shift_tsv(tsv_small, [("1000.0", "+16.08:[2]"), ("", "+16.08:[2]"), ("-", "+16.08:[2]")])
    ev_small = ptm_evidence.summarize(ptm_evidence.parse_proteoform_tsv(tsv_small, roots=(tmp_path,)))
    assert "oxidation" not in ev_small.matched
    assert ptm_evidence.recommend(ev_small) == []

    # 30 kDa clamps at 0.15 Da: +16.14 (0.145 Da) matches oxidation, +16.16 (0.165 Da) does not.
    tsv_30k = tmp_path / "pf30k_toppic_proteoform.tsv"
    _write_mass_shift_tsv(tsv_30k, [("30000.0", "+16.14:[2]")] * 3 + [("30000.0", "+16.16:[2]")] * 3)
    ev_30k = ptm_evidence.summarize(ptm_evidence.parse_proteoform_tsv(tsv_30k, roots=(tmp_path,)))
    assert ev_30k.matched.get("oxidation") == 3

    # Tied near-isobaric candidates within tol are all retained and sorted by nearest neighbor.
    assert ptm_evidence.match_dictionary(42.05, 14000.0) == ["trimethyl", "acetyl", "nterm_acetyl"]
    assert ptm_evidence.match_dictionary(42.01, 14000.0) == ["acetyl", "nterm_acetyl", "trimethyl"]

    tsv_42 = tmp_path / "pf42_toppic_proteoform.tsv"
    _write_mass_shift_tsv(tsv_42, [("14000.0", "+42.05:[3]")] * 3)
    ev_42 = ptm_evidence.summarize(ptm_evidence.parse_proteoform_tsv(tsv_42, roots=(tmp_path,)))
    assert {"trimethyl", "acetyl"} <= set(ev_42.matched)
    assert ptm_evidence.recommend(ev_42) == ["trimethyl", "acetyl"]

    tsv_42b = tmp_path / "pf42b_toppic_proteoform.tsv"
    _write_mass_shift_tsv(tsv_42b, [("14000.0", "+42.01:[3]")] * 3)
    ev_42b = ptm_evidence.summarize(ptm_evidence.parse_proteoform_tsv(tsv_42b, roots=(tmp_path,)))
    assert ptm_evidence.recommend(ev_42b) == ["acetyl", "trimethyl"]

    # +42.08 is 0.069 Da from acetyl (42.0106) and 0.033 Da from trimethyl: 14 kDa includes both, 1 kDa excludes acetyl.
    assert "acetyl" in ptm_evidence.match_dictionary(42.08, 14000.0)
    assert "acetyl" not in ptm_evidence.match_dictionary(42.08, 1000.0)


def test_isotope_shift_and_sav_matching_stay_at_0_02_da() -> None:
    """Isotope exclusion and SAV substitution lookup must keep 0.02 Da tolerance unchanged."""
    assert ptm_evidence.MATCH_TOLERANCE_DA == 0.02
    assert ptm_evidence.is_isotope_shift(1.02) is True
    assert ptm_evidence.is_isotope_shift(1.035) is False

    assert sav_table.match_substitutions(30.0106)
    assert sav_table.match_substitutions(30.04) == ()


@pytest.mark.asyncio
async def test_execute_stage_and_verify_split_b_bind_local_ptm_for_num_shift_gte_1(tmp_path: Path) -> None:
    """Internal trials and holdout split-B verification bind -B/-H when num_shift >= 1, omit when 0."""
    from topdown_agent.runtime.experimentalist import trials as T
    from topdown_agent.runtime.experimentalist.checkpoint import RunState
    from topdown_agent.runtime.experimentalist.stages.execute import ExecuteStage, ToppicRunResult

    fasta = tmp_path / "db.fasta"
    fasta.write_text(">P1\nMAKDEFGHIK\n", encoding="utf-8")
    msalign = tmp_path / "sample_ms2.msalign"
    blocks = "".join(
        f"BEGIN IONS\nSPECTRUM_ID={i}\nSCANS={i + 10}\nPRECURSOR_MASS=14000.0\n"
        f"PRECURSOR_FEATURE_ID={i}\n100.1 10 1 0.9\nEND IONS\n\n"
        for i in range(12)
    )
    msalign.write_text(f"#TopFD 1.8.1\n\n{blocks}", encoding="utf-8")

    class _RecRunner:
        def __init__(self) -> None:
            self.calls: list[tuple[list[str], Path]] = []

        def run(self, cmd: list[str], cwd: Path, timeout: int) -> ToppicRunResult:
            self.calls.append((list(cmd), Path(cwd)))
            stem = Path(cmd[-1]).stem
            _write_mass_shift_tsv(Path(cwd) / f"{stem}_toppic_proteoform.tsv", [("14000.0", "+16.08:[2]")] * 3)
            return ToppicRunResult(returncode=0, stdout="ok", stderr="")

    work = tmp_path / "work"
    runner = _RecRunner()
    stage = ExecuteStage(
        fasta_path=fasta, msalign_path=msalign, work_root=work,
        runner=runner, timeout_seconds=30, validation="holdout", depth_gate=0,
    )
    state = RunState(run_id="r-bind", cycle_id=0)
    await stage.bootstrap(state)
    with stage._exec_scope():
        _, t_s2 = stage._run_trial({"toppic": {"num_shift": 2}}, "A", work / "c1" / "s2", 1, "p-s2", within_run=True)
        _, t_s0 = stage._run_trial({"toppic": {"num_shift": 0}}, "A", work / "c1" / "s0", 1, "p-s0", within_run=True)
        T.Ledger(state.trials).add(t_s2)
        vb = await stage._verify(state, T.Ledger(state.trials).get(state.baseline_id), "baseline")
        vi = await stage._verify(state, t_s2, "incumbent")

    assert len(runner.calls) == 5
    for idx in (0, 1, 3, 4):
        cmd, cwd = runner.calls[idx]
        assert "--local-ptm-file-name" in cmd and cmd[cmd.index("--local-ptm-file-name") + 1] == "local_ptm_mod.txt"
        assert "--miscore-threshold" in cmd and cmd[cmd.index("--miscore-threshold") + 1] == "0.15"
        assert (cwd / "local_ptm_mod.txt").is_file()
    cmd_zero, cwd_zero = runner.calls[2]
    assert "--local-ptm-file-name" not in cmd_zero and "--miscore-threshold" not in cmd_zero
    assert not (cwd_zero / "local_ptm_mod.txt").exists()
    for tr, wd in ((t_s2, work / "c1" / "s2"), (vb, work / "verify" / f"baseline-{state.baseline_id}"),
                   (vi, work / "verify" / f"incumbent-{t_s2.trial_id}")):
        assert "--local-ptm-file-name local_ptm_mod.txt" in tr.artifact["toppic_args"]
        assert "--miscore-threshold 0.15" in tr.artifact["toppic_args"]
        cfg_json = json.loads((wd / "config.json").read_text(encoding="utf-8"))
        assert "--local-ptm-file-name" in cfg_json["toppic_args"]
        assert "--miscore-threshold" in cfg_json["toppic_args"]
    assert "--local-ptm-file-name" not in t_s0.artifact["toppic_args"]


def test_shift_mass_checkpoint_roundtrip_and_legacy_fallback(tmp_path: Path) -> None:
    """ShiftMass preserves proteoform_mass across checkpoint JSON; legacy floats fall back to 0.05 Da."""
    from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager, RunState
    from topdown_agent.runtime.experimentalist.stages.execute import ExecuteStage, ToppicResult

    sm = ptm_evidence.ShiftMass(16.08, proteoform_mass=14000.0)
    raw = json.loads(json.dumps(sm.to_dict()))
    restored = ptm_evidence.ShiftMass.from_raw(raw)
    assert restored == pytest.approx(16.08) and restored.proteoform_mass == pytest.approx(14000.0)
    legacy = ptm_evidence.ShiftMass.from_raw(json.loads(json.dumps({"mass": 16.08})))
    assert legacy.proteoform_mass is None
    assert ptm_evidence.ptm_match_tolerance(legacy.proteoform_mass) == pytest.approx(0.05)

    fasta = tmp_path / "db.fasta"
    fasta.write_text(">P1\nMAK\n", encoding="utf-8")
    msalign = tmp_path / "sample_ms2.msalign"
    msalign.write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")
    work = tmp_path / "work"
    t1_tsv = work / "cycle_00001" / "p1" / "sample_ms2_toppic_proteoform.tsv"
    t2_tsv = work / "cycle_00002" / "p2" / "sample_ms2_toppic_proteoform.tsv"
    t1_tsv.parent.mkdir(parents=True)
    t2_tsv.parent.mkdir(parents=True)
    _write_mass_shift_tsv(t1_tsv, [("14000.0", "+16.08:[2]")] * 3)
    _write_mass_shift_tsv(t2_tsv, [("1000.0", "+123.45:[1]")])

    cp = CheckpointManager(tmp_path / "cp")
    stage = ExecuteStage(fasta_path=fasta, msalign_path=msalign, work_root=work, validation="none")
    st1 = RunState(run_id="r-cp", cycle_id=1)
    res1 = ToppicResult("p1", 1, 0, "", 3, t1_tsv.parent, trial_id="t1", result_tsv=str(t1_tsv))
    res2 = ToppicResult("p2", 2, 0, "", 1, t2_tsv.parent, trial_id="t2", result_tsv=str(t2_tsv))
    with stage._exec_scope():
        stage._read_shift_evidence(st1, [res1])
    cp.save(st1)

    reloaded = cp.load_latest()
    assert reloaded is not None
    with stage._exec_scope():
        stage._read_shift_evidence(reloaded, [res2])
    assert "oxidation" in (reloaded.metric_history.get("_shift_ptm_candidates") or [])

    cp_legacy = CheckpointManager(tmp_path / "cp_legacy")
    st_legacy = RunState(run_id="r-leg", cycle_id=1, metric_history={
        "_shift_masses_by_trial": {"t-old": [16.08, 16.08, 16.08, 15.995, 15.995, 15.995]},
    })
    cp_legacy.save(st_legacy)
    reloaded_leg = cp_legacy.load_latest()
    assert reloaded_leg is not None
    with stage._exec_scope():
        stage._read_shift_evidence(reloaded_leg, [res2])
    assert "oxidation" in (reloaded_leg.metric_history.get("_shift_ptm_candidates") or [])
    ev_leg = ptm_evidence.summarize_by_trial(reloaded_leg.metric_history["_shift_masses_by_trial"])
    assert ev_leg.matched.get("oxidation") == 3


_REAL_TOPPIC_HEADER = (
    "********************** Parameters **********************\n"
    "Search type:                                  \tTARGET+DECOY\n"
    "Localization with MIScore:                    \t{miscore_enabled}\n"
    "{var_block}"
    "{local_block}"
    "********************** Parameters **********************\n\n"
)

_LOCAL_BLOCK_SAMPLE = (
    "MIScore threshold:                            \t0.15\n"
    "Localization modification file name:          \tlocal_ptm_mod.txt\n"
    "Localization modifications BEGIN              \n"
    "Acetylation any                               \t42.010565\tK\n"
    "Phosphorylation                               \t79.966331\tSTY\n"
    "GG remnant                                    \t114.042927\tK\n"
    "Oxidation                                     \t15.994915\tM\n"
    "Glycation (Hex) any                           \t162.052824\tK\n"
    "Localization modifications END                \n"
)

_VAR_OX_BLOCK = (
    "Variable modifications file name:             \tptm_mod.txt\n"
    "Variable modifications BEGIN                  \n"
    "Oxidation                                     \t15.994915\tM\n"
    "Variable modifications END                    \n"
)


def _write_toppic_ptm_tsv(
    path: Path,
    rows_spec: list[tuple[str, str, str, str, str]],
    *,
    miscore_enabled: str | None = "True",
    with_var_ox: bool = False,
    with_local_block: bool = True,
) -> None:
    """Write proteoform/prsm TSV rows from (pmass, unexp_cell, var_ptm_cell, miscore_cell, acc)."""
    header = ""
    if miscore_enabled is not None:
        header = _REAL_TOPPIC_HEADER.format(
            miscore_enabled=miscore_enabled,
            var_block=_VAR_OX_BLOCK if with_var_ox else "",
            local_block=_LOCAL_BLOCK_SAMPLE if with_local_block else "",
        )
    lines = [header, _TSV_HEADER]
    for i, (pmass_cell, unexp_cell, var_cell, miscore_cell, acc) in enumerate(rows_spec):
        n_unexp = len(ptm_evidence.parse_shift_column(unexp_cell))
        n_var = len([p for p in var_cell.split(";") if p.strip()]) if var_cell else 0
        lines.append(
            f"d\t{i}\t{i}\tHCD\t{i + 100}\t10.0\t148\t8\t{pmass_cell}\t{pmass_cell}\t{i}\t-1\t-\t-\t1\t"
            f"{acc}\tSynthetic or D1 sample\t1\t75\t\tSEQ\t-\tM.ABCDEF.G\t-\t{pmass_cell}\tNONE\t\t"
            f"{n_unexp}\t{unexp_cell}\t{n_var}\t{var_cell}\t{miscore_cell}\t148\t148\t1e-10\t0.0\t0.0\n"
        )
    path.write_text("".join(lines), encoding="utf-8")


def test_parse_localized_variable_ptms_from_real_toppic_proteoform_and_prsm(tmp_path: Path) -> None:
    """Real TopPIC 1.8.1 -B localized rows enter PTM evidence identically to unexpected shifts."""
    # Sample rows taken verbatim from local TopPIC 1.8.1 synthetic runs and A100 D1_ms2.msalign.
    real_rows = [
        ("8392.560676", "", "Oxidation:[60]", "Oxidation[M60:99.9%]", "sp|P00001|TEST_SYN"),
        ("8392.560676", "", "Oxidation:[60-63]", "Oxidation[M60:50.0%;M63:50.0%]", "sp|P00001|TEST_SYN"),
        ("14000.0", "+15.9935:[13-19]", "", "-", "sp|P62807|H2B1C_HUMAN"),
        ("8456.532092", "", "Phosphorylation:[37]", "Phosphorylation[S37:99.8%]", "sp|P00001|TEST_SYN"),
        ("8418.576329", "", "Acetylation any:[21]", "Acetylation any[K21:99.9%]", "sp|P00001|TEST_SYN"),
        ("8538.618588", "", "Glycation (Hex) any:[21]", "Glycation (Hex) any[K21:99.9%]", "sp|P00001|TEST_SYN"),
        ("8490.608691", "", "GG remnant:[21]", "GG remnant[K21:99.9%]", "sp|P00001|TEST_SYN"),
    ]
    pf_tsv = tmp_path / "sample_toppic_proteoform.tsv"
    prsm_tsv = tmp_path / "sample_toppic_prsm.tsv"
    _write_toppic_ptm_tsv(pf_tsv, real_rows, miscore_enabled="True")
    _write_toppic_ptm_tsv(prsm_tsv, real_rows, miscore_enabled="True")

    for tsv in (pf_tsv, prsm_tsv):
        masses = ptm_evidence.parse_proteoform_tsv(tsv, roots=(tmp_path,))
        assert len(masses) == 7
        ev = ptm_evidence.summarize(masses)
        assert ev.matched["oxidation"] == 3
        assert ev.matched["phospho"] == 1
        assert ev.matched["acetyl"] == 1
        assert ev.matched["glycation"] == 1
        assert ev.matched["ubiquitin"] == 1
        assert ptm_evidence.recommend(ev) == ["oxidation"]

    # Card fixture case: Variable PTMs = Oxidation[M25:99.9%] with empty Unexpected modifications.
    card_tsv = tmp_path / "card_fixture_toppic_proteoform.tsv"
    _write_toppic_ptm_tsv(
        card_tsv,
        [
            ("8392.56", "", "Oxidation[M25:99.9%]", "-", "sp|P1|A"),
            ("8392.56", "", "Oxidation[M25:99.9%]", "Oxidation[M25:99.9%]", "sp|P1|B"),
            ("8392.56", "+15.9949:[25]", "", "-", "sp|P1|C"),
        ],
        miscore_enabled=None,
        with_local_block=False,
    )
    card_masses = ptm_evidence.parse_proteoform_tsv(card_tsv, roots=(tmp_path,))
    assert len(card_masses) == 3
    card_ev = ptm_evidence.summarize(card_masses)
    assert card_ev.matched["oxidation"] == 3
    assert ptm_evidence.recommend(card_ev) == ["oxidation"]


def test_b_variable_ptms_not_double_counted_and_no_B_unchanged(tmp_path: Path) -> None:
    """-b matches (MIScore='-') do not count or double-count; without -B behavior is unchanged."""
    # Real A100 D1_ms2.msalign -b oxidation rows (MIScore='-') alongside one -B localized row.
    with_b_tsv = tmp_path / "with_b_ox_toppic_proteoform.tsv"
    _write_toppic_ptm_tsv(
        with_b_tsv,
        [
            ("14000.0", "", "Oxidation:[62]", "-", "sp|P62807|H2B1C_HUMAN"),
            ("14000.0", "", "Oxidation:[3-21];Oxidation:[22-24]", "-", "sp|P62807|H2B1C_HUMAN"),
            ("14000.0", "", "Oxidation:[62];Phosphorylation:[37]", "Phosphorylation[S37:99.8%]", "sp|P1|MIX"),
            ("8392.560676", "", "Oxidation[M25:99.9%]", "-", "sp|P00001|TEST_SYN"),
        ],
        miscore_enabled="True",
        with_var_ox=True,
    )
    masses_with_b = ptm_evidence.parse_proteoform_tsv(with_b_tsv, roots=(tmp_path,))
    assert len(masses_with_b) == 2
    ev_with_b = ptm_evidence.summarize(masses_with_b)
    assert ev_with_b.matched["oxidation"] == 1
    assert ev_with_b.matched["phospho"] == 1

    # Without -B (Localization with MIScore: False): -b rows yield 0 shifts, unchanged from baseline.
    no_b_tsv = tmp_path / "no_B_toppic_proteoform.tsv"
    _write_toppic_ptm_tsv(
        no_b_tsv,
        [
            ("14000.0", "", "Oxidation:[62]", "-", "sp|P62807|H2B1C_HUMAN"),
            ("14000.0", "+42.0106:[3]", "", "-", "sp|P62807|H2B1C_HUMAN"),
        ],
        miscore_enabled="False",
        with_var_ox=True,
        with_local_block=False,
    )
    masses_no_b = ptm_evidence.parse_proteoform_tsv(no_b_tsv, roots=(tmp_path,))
    assert masses_no_b == [pytest.approx(42.0106)]


@pytest.mark.asyncio
async def test_execute_stage_reads_localized_ptms_and_skips_compat_writes(tmp_path: Path) -> None:
    """ExecuteStage feeds -B localized entries to _shift_ptm_candidates; skipped trials write no mod files."""
    from topdown_agent.runtime.experimentalist.checkpoint import RunState
    from topdown_agent.runtime.experimentalist.stages.execute import ExecuteStage, ToppicRunResult

    fasta = tmp_path / "db.fasta"
    fasta.write_text(">P1\nMAK\n", encoding="utf-8")
    msalign = tmp_path / "sample_ms2.msalign"
    msalign.write_text("BEGIN IONS\nSPECTRUM_ID=0\nPRECURSOR_MASS=1000\nEND IONS\n", encoding="utf-8")
    work = tmp_path / "work"

    class _LocRunner:
        supported_options = {
            "--decoy", "--keep-decoy-ids", "--spectrum-cutoff-type", "--spectrum-cutoff-value",
            "--proteoform-cutoff-type", "--proteoform-cutoff-value", "--no-topfd-feature",
            "--skip-html-folder", "--thread-number", "--local-ptm-file-name", "--miscore-threshold",
            "--num-shift",
        }

        def run(self, cmd: list[str], cwd: Path, timeout: float) -> ToppicRunResult:
            stem = Path(cmd[-1]).stem
            _write_toppic_ptm_tsv(
                Path(cwd) / f"{stem}_toppic_proteoform.tsv",
                [
                    ("8392.56", "", "Oxidation:[60]", "Oxidation[M60:99.9%]", "sp|P1|A"),
                    ("8392.56", "", "Oxidation:[60-63]", "Oxidation[M60:50.0%;M63:50.0%]", "sp|P1|B"),
                    ("8392.56", "+15.9935:[13-19]", "", "-", "sp|P1|C"),
                ],
                miscore_enabled="True",
            )
            return ToppicRunResult(returncode=0, stdout="ok", stderr="")

    stage = ExecuteStage(
        fasta_path=fasta, msalign_path=msalign, work_root=work,
        runner=_LocRunner(), timeout_seconds=30, validation="none", depth_gate=0,
    )
    state = RunState(run_id="r-loc-ev", cycle_id=0)
    await stage.bootstrap(state)
    assert "oxidation" in (state.metric_history.get("_shift_ptm_candidates") or [])

    with stage._exec_scope():
        _, skipped_trial = stage._run_trial(
            {"toppic": {"variable_ptms": "oxidation"}}, "full", work / "c1" / "skipped", 1, "p-skip", within_run=True,
        )
    assert skipped_trial.status == "skipped"
    assert not (work / "c1" / "skipped" / "ptm_mod.txt").exists()
    assert not (work / "c1" / "skipped" / "local_ptm_mod.txt").exists()
