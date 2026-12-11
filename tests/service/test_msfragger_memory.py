"""MSFragger memory plan: -Xmx under the job cap, database split, written refusal.

DEC-057 / MSF-MEM. Windows baseline (48 GiB clone, job cap 38.37 GiB): templates
asked for -Xmx48G/64G/96G, the JVM grew past the watchdog's cap and the run was
killed (8 pairs); two nonspecific searches died of MSFragger's own "Not enough
memory allocated" because no heap under the cap holds their index.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.packs.msfragger.test_wrapper import load_wrapper_module
from topdown_agent.service import checks, jvm_heap
from topdown_agent.service import msfragger_memory as mm
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.specs import TOOL_SPECS

MSF = load_wrapper_module()


@pytest.fixture(autouse=True)
def _plenty_free_memory(monkeypatch):
    """这里模拟的是机器总量；启动时刻的可用内存另有测试（test_jvm_available_memory）。"""
    from topdown_agent.service import limits
    monkeypatch.setattr(limits, "available_mem_bytes", lambda: 10**13)

GIB = 1024**3
CAP_48 = int(48 * GIB * 0.8)          # the 38.37 GiB the Windows baseline reported


def _fasta(path: Path, n: int = 40) -> Path:
    seqs = []
    for i in range(n):
        body = "MKAAGLLKRPEPTIDESEQKCDEFGHIKLMNPQRSTVWYKAAAR" * 3 + "LMNK" * (i % 5)
        seqs.append(f">sp|P{i:05d}|T{i}\n{body}\n>rev_sp|P{i:05d}|T{i}\n{body[::-1]}\n")
    path.write_text("".join(seqs))
    return path


def _params(db: Path, **over) -> dict:
    base = {n: d.default for n, d in TOOL_SPECS["msfragger-closed"].param_defs.items() if d.default is not None}
    base.update(
        database_path=str(db),
        binary_path="/opt/fragpipe-tools/msfragger/MSFragger-4.4.jar",
        _workspace_root=str(db.parent),
    )
    base.update(over)
    return base


def _mzml(tmp_path: Path) -> Path:
    mz = tmp_path / "a.mzML"
    mz.write_text("<mzML/>", encoding="utf-8")
    return mz


def _plan_in_proc(
    params: dict,
    mzml: Path,
    out_dir: Path,
    *,
    heap_gb: int = 34,
    roots_map: dict[str, str] | None = None,
    dry_run: bool = False,
) -> tuple[list[str], str]:
    import os
    ctx = {
        "all_inputs": [str(mzml)],
        "output_dir": str(out_dir),
        "params": params,
        "binary": params["binary_path"],
        "launcher": params.get("launcher_path") or "java",
        "roots": roots_map or {},
        "golden_pins": {},
    }
    old = os.environ.get("MSRYZEN_HEAP_MB")
    os.environ["MSRYZEN_HEAP_MB"] = str(heap_gb * 1024)
    try:
        argv, text = MSF.build_plan(ctx, dry_run=dry_run)
        return argv, text
    finally:
        if old is None:
            os.environ.pop("MSRYZEN_HEAP_MB", None)
        else:
            os.environ["MSRYZEN_HEAP_MB"] = old


@pytest.fixture
def out_dir(tmp_path):
    d = tmp_path / "out"
    d.mkdir()
    return d


@pytest.fixture
def cap48(monkeypatch):
    monkeypatch.setattr(mm, "job_budget_bytes", lambda *a, **k: CAP_48)
    monkeypatch.setattr(jvm_heap, "job_budget_bytes", lambda *a, **k: CAP_48)


# -- heap ceiling ------------------------------------------------------------

def test_ceiling_leaves_offheap_room_under_the_38gib_cap():
    ceiling = mm.heap_ceiling_gb(CAP_48)
    assert ceiling == 34
    assert ceiling < CAP_48 / GIB - mm.OVERHEAD_MIN_GIB + 1e-9


def test_job_budget_follows_rss_percent_of_physical_memory(monkeypatch, tmp_path):
    cfg = tmp_path / "tool_service.toml"
    cfg.write_text("[process.limits]\nrss_percent = 80\n[tools.msfragger-closed.limits]\nrss_percent = 50\n")
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg))
    assert mm.job_budget_bytes("msfragger-closed", total_mem_bytes=48 * GIB) == 24 * GIB
    assert mm.job_budget_bytes("other", total_mem_bytes=48 * GIB) == int(48 * GIB * 0.8)


def test_default_jvm_search_tool_resolves_builtin_wrapper_launched_search():
    assert mm._default_jvm_search_tool() == "msfragger-closed"


def test_default_job_budget_honors_per_tool_limits_section(monkeypatch, tmp_path):
    cfg = tmp_path / "tool_service.toml"
    cfg.write_text('[process.limits]\nrss_percent = 80\n[tools."msfragger-closed".limits]\nrss_percent = 10\n')
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg))
    assert mm.job_budget_bytes(total_mem_bytes=100 * GIB) == 10 * GIB


# -- -Xmx on the real command path --------------------------------------------

@pytest.mark.parametrize("asked", [48, 64, 96])
def test_template_heap_above_the_cap_is_lowered(asked, tmp_path, out_dir, cap48):
    res = wrapper_exec.dry_run(
        TOOL_SPECS["msfragger-closed"],
        _params(_fasta(tmp_path / "db.fasta"), ram_gb=asked),
        (_mzml(tmp_path),),
        out_dir,
    )
    xmx = next(a for a in res.inner_argv if a.startswith("-Xmx"))
    assert xmx == "-Xmx34G", res.inner_argv


def test_heap_below_the_cap_is_kept(tmp_path, out_dir, cap48):
    res = wrapper_exec.dry_run(
        TOOL_SPECS["msfragger-closed"],
        _params(_fasta(tmp_path / "db.fasta"), ram_gb=20),
        (_mzml(tmp_path),),
        out_dir,
    )
    assert "-Xmx20G" in res.inner_argv


# -- estimate ----------------------------------------------------------------

def test_estimate_counts_tryptic_peptides_of_a_known_protein(tmp_path):
    db = tmp_path / "one.fasta"
    # cut after K/R: AAAAAAK | AAAAAAK | AAAAAAAAR  -> 0 missed: 3, 1 missed: +2, 2 missed: +1
    db.write_text(">p\nAAAAAAKAAAAAAKAAAAAAAAR\n")
    text = ("database_name = %s\nsearch_enzyme_cut_1 = KR\nnum_enzyme_termini = 2\n"
            "allowed_missed_cleavage_1 = 2\ndigest_min_length = 5\ndigest_max_length = 50\n"
            "digest_mass_range = 100 9000\n" % db)
    est = mm.estimate_index(mm.parse_params(text), db)
    assert est.peptides == 6
    assert est.modified_peptides == 6


def test_estimate_counts_modification_patterns_and_residue_competition(tmp_path):
    db = tmp_path / "one.fasta"
    db.write_text(">p\nAAAAKAAAAAK\n")           # one peptide, two K
    base = ("database_name = %s\nsearch_enzyme_cut_1 = @\nnum_enzyme_termini = 0\n"
            "allowed_missed_cleavage_1 = 0\ndigest_min_length = 11\ndigest_max_length = 11\n"
            "digest_mass_range = 100 9000\nmax_variable_mods_per_peptide = 2\n" % db)
    one = mm.estimate_index(mm.parse_params(base + "variable_mod_01 = 42.0 K 2\n"), db)
    assert one.modified_peptides == 4              # 1 + 2 + 1 placements on 2 K
    two = mm.estimate_index(mm.parse_params(
        base + "variable_mod_01 = 42.0 K 2\nvariable_mod_02 = 43.0 K 2\n"), db)
    # a K carries at most one mod: each of the 2 K is bare, mod 1 or mod 2 -> 3 x 3
    assert two.modified_peptides == 9


# -- plan --------------------------------------------------------------------

def _est(peptides, mod):
    return mm.IndexEstimate(peptides=peptides, modified_peptides=mod, sampled_peptides=1000)


def test_plan_small_database_keeps_the_requested_heap_under_the_cap():
    plan = mm.plan_memory(requested_gb=96, floor_gb=16, budget_bytes=CAP_48,
                          estimate=_est(5_000_000, 40_000_000), split_available=True)
    assert plan.feasible and plan.slices == 1 and plan.heap_gb == 34
    assert "lowered" in plan.message


def test_plan_splits_when_one_part_cannot_fit():
    plan = mm.plan_memory(requested_gb=96, floor_gb=16, budget_bytes=CAP_48,
                          estimate=_est(155_000_000, 770_000_000), split_available=True)
    assert plan.feasible and plan.slices >= 2 and plan.heap_gb == 34
    need_one = mm.heap_needed_gb(155_000_000 // plan.slices, 770_000_000 // plan.slices)
    assert need_one <= plan.ceiling_gb
    assert mm.heap_needed_gb(155_000_000 // (plan.slices - 1), 770_000_000 // (plan.slices - 1)) > plan.ceiling_gb \
        or plan.slices == 2
    assert "split" in plan.message


def test_plan_without_split_support_refuses_in_writing_with_numbers():
    plan = mm.plan_memory(requested_gb=96, floor_gb=16, budget_bytes=CAP_48,
                          estimate=_est(155_000_000, 770_000_000), split_available=False)
    assert not plan.feasible
    assert "GB of heap" in plan.message and "34 GB" in plan.message and "Split database" in plan.message
    assert "lowered" not in plan.message          # a refusal says only why


def test_plan_borderline_without_split_still_runs_with_all_the_heap():
    # padded need 37 GB > 34, unpadded 29.6 GB <= 34: within the estimate's margin, so try
    peps, mods = 8_263_338, 730_314_566
    need = mm.heap_needed_gb(peps, mods)
    assert 34 < need and need / mm.ESTIMATE_SAFETY <= 34
    plan = mm.plan_memory(requested_gb=96, floor_gb=16, budget_bytes=CAP_48,
                          estimate=_est(peps, mods), split_available=False)
    assert plan.feasible and plan.heap_gb == 34 and plan.slices == 1


def test_plan_hopeless_database_refuses_even_with_split():
    plan = mm.plan_memory(requested_gb=None, floor_gb=16, budget_bytes=CAP_48,
                          estimate=_est(10**11, 10**12), split_available=True)
    assert not plan.feasible and "more memory" in plan.message


def test_plan_without_estimate_never_gates():
    plan = mm.plan_memory(requested_gb=96, floor_gb=16, budget_bytes=CAP_48,
                          estimate=None, split_available=False)
    assert plan.feasible and plan.heap_gb == 34


def test_estimator_failure_means_no_gate(tmp_path):
    assert mm.estimate_index(mm.parse_params("database_name = x\n"), tmp_path / "missing.fasta") is None
    assert mm.parse_params("not a params file") is None


# -- the real command / preflight path ----------------------------------------

def _huge(monkeypatch):
    huge = MSF.memory_plan.IndexEstimate(peptides=155_000_000, modified_peptides=770_000_000, sampled_peptides=1000)
    monkeypatch.setattr(MSF.memory_plan, "estimate_index", lambda s, f: huge)


def test_command_splits_a_database_that_cannot_fit(tmp_path, out_dir, cap48, monkeypatch):
    _huge(monkeypatch)
    monkeypatch.setattr(MSF, "_split_support",
                        lambda ctx, java, *, dry_run: (("/py/python", "/t/msfragger_pep_split.py", java), ""))
    cmd, _ = _plan_in_proc(_params(_fasta(tmp_path / "db.fasta"), ram_gb=96), _mzml(tmp_path), out_dir, heap_gb=34)
    assert cmd[:2] == ["/py/python", "/t/msfragger_pep_split.py"]
    assert int(cmd[2]) >= 2
    assert cmd[3].endswith("-Xmx34G -jar") and "Xmx96" not in " ".join(cmd)


def test_runtime_refuses_when_no_split_is_possible(tmp_path, out_dir, cap48, monkeypatch):
    _huge(monkeypatch)
    monkeypatch.setattr(MSF, "_split_support", lambda ctx, java, *, dry_run: (None, "msfragger_pep_split.py"))
    mz = _mzml(tmp_path)
    params = _params(_fasta(tmp_path / "db.fasta"))
    # Memory feasibility is evaluated at runtime rather than declarative preflight.
    checks.validate_inputs(TOOL_SPECS["msfragger-closed"], (mz,), params)
    with pytest.raises(MSF.ParamRefused, match=r"cannot run on this machine.*GB of heap.*Split database"):
        _plan_in_proc(params, mz, out_dir, heap_gb=34)


def test_preflight_passes_a_database_that_fits(tmp_path, cap48):
    mz = _mzml(tmp_path)
    checks.validate_inputs(TOOL_SPECS["msfragger-closed"], (mz,), _params(_fasta(tmp_path / "db.fasta")))


# -- fix round 1 (cx review) -----------------------------------------------------

def test_budget_takes_the_lower_of_percent_and_absolute_cap(monkeypatch, tmp_path):
    cfg = tmp_path / "tool_service.toml"
    cfg.write_text("[process.limits]\nrss_percent = 80\nrss_bytes_abs = %d\n" % (10 * GIB))
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg))
    # the runner's watchdog uses rss_bytes_abs when set (limits.resolve_limits)
    assert mm.job_budget_bytes("msfragger-closed", total_mem_bytes=48 * GIB) == 10 * GIB
    assert mm.heap_ceiling_gb(mm.job_budget_bytes("msfragger-closed", total_mem_bytes=48 * GIB)) == 7


def test_budget_matches_the_runner_for_the_same_config(monkeypatch, tmp_path):
    from topdown_agent.service.limits import resolve_limits
    cfg = tmp_path / "tool_service.toml"
    cfg.write_text("[process.limits]\nrss_percent = 80\n[tools.msfragger-closed.limits]\nrss_bytes_abs = %d\n" % (12 * GIB))
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg))
    runner = resolve_limits("msfragger-closed", {"rss_percent": 80},
                            {"msfragger-closed": {"rss_bytes_abs": 12 * GIB}},
                            total_mem_bytes=48 * GIB).rss_bytes
    assert mm.job_budget_bytes("msfragger-closed", total_mem_bytes=48 * GIB) == runner


def _brute_semi(seq, s, sites):
    out = set()
    siteset = set(sites)
    for a in range(len(seq)):
        for b in range(a + s.min_len, min(len(seq), a + s.max_len) + 1):
            if a in siteset or b in siteset:
                # missed-cleavage rule: sites strictly inside the peptide
                inner = sum(1 for x in sites if a < x < b)
                if inner <= s.missed:
                    out.add((a, b))
    return out


def test_semispecific_digest_yields_each_interval_once():
    seq = "AAKAAAARAAAAKAAAAAAKAAARAAAAAAAAKAAAA"
    s = mm.parse_params("database_name = x\nsearch_enzyme_cut_1 = KR\nnum_enzyme_termini = 1\n"
                        "allowed_missed_cleavage_1 = 1\ndigest_min_length = 4\ndigest_max_length = 12\n")
    got = list(mm._candidates(seq, s))
    assert len(got) == len(set(got)), "duplicate intervals counted"
    sites = mm._enzyme_sites(seq, "KR", "", "C")
    assert set(got) == _brute_semi(seq, s, sites)


def test_split_java_path_with_spaces_is_not_passed_as_a_cut_string():
    win_java = "C:\\Program Files\\Java\\bin\\java.exe"
    assert MSF._java_arg_for_split("java") == "java"
    assert MSF._java_arg_for_split(win_java) is None          # Linux: nothing to shorten with


def test_split_unavailable_for_spaced_java_names_the_java_path(monkeypatch):
    ctx = {"roots": {"fragpipe": "/opt/fragpipe-tools"}, "golden_pins": {}}
    wrapper, why = MSF._split_support(ctx, "C:\\Program Files\\Java\\bin\\java.exe", dry_run=False)
    if Path("/opt/fragpipe-tools/fragpipe-24.0/tools/msfragger_pep_split.py").is_file():
        assert wrapper is None and "java path without spaces" in why


def test_split_missing_dependency_is_named_not_blamed_on_the_script(monkeypatch, tmp_path):
    tools = tmp_path / "fragpipe-24.0" / "tools"
    tools.mkdir(parents=True)
    (tools / "msfragger_pep_split.py").write_text("")
    import importlib.util
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda m, *a: None if m == "pandas" else real(m, *a))
    wrapper, why = MSF._split_support({"roots": {"fragpipe": str(tmp_path)}, "golden_pins": {}}, "java", dry_run=False)
    assert wrapper is None and "python package(s) pandas" in why and "msfragger_pep_split.py" not in why


def test_split_search_runs_without_calibration(tmp_path, out_dir, cap48, monkeypatch):
    _huge(monkeypatch)
    monkeypatch.setattr(MSF, "_split_support",
                        lambda ctx, java, *, dry_run: (("/py/python", "/t/split.py", java), ""))
    _plan_in_proc(_params(_fasta(tmp_path / "db.fasta"), calibrate_mass=2), _mzml(tmp_path), out_dir, heap_gb=34)
    assert "calibrate_mass = 0" in (out_dir / "fragger.params").read_text()


def test_unsplit_search_keeps_its_calibration(tmp_path, out_dir, cap48):
    _plan_in_proc(_params(_fasta(tmp_path / "db.fasta"), calibrate_mass=2), _mzml(tmp_path), out_dir, heap_gb=34)
    assert "calibrate_mass = 2" in (out_dir / "fragger.params").read_text()


def test_one_value_mass_range_does_not_break_the_estimate_or_the_command(tmp_path, out_dir, cap48):
    db = _fasta(tmp_path / "db.fasta")
    assert mm.parse_params("database_name = x\ndigest_mass_range = 500\n") is None
    params = _params(db, extra_params="digest_mass_range = 500")
    mz = _mzml(tmp_path)
    res = wrapper_exec.dry_run(TOOL_SPECS["msfragger-closed"], params, (mz,), out_dir)
    assert res.inner_argv[0] == "java"
    checks.validate_inputs(TOOL_SPECS["msfragger-closed"], (mz,), params)


def test_estimator_exception_never_stops_the_search(tmp_path, out_dir, cap48, monkeypatch):
    assert mm.estimate_index(mm.parse_params("database_name = x\n"), None) is None   # real one, own catch
    def boom(*a, **k):
        raise RuntimeError("estimator bug")
    monkeypatch.setattr(MSF.memory_plan, "estimate_index", boom)
    cmd, _ = _plan_in_proc(_params(_fasta(tmp_path / "db.fasta"), ram_gb=96), _mzml(tmp_path), out_dir, heap_gb=34)
    assert "-Xmx34G" in cmd


def test_extra_params_cannot_turn_calibration_back_on_for_a_split_search(tmp_path, out_dir, cap48, monkeypatch):
    _huge(monkeypatch)
    monkeypatch.setattr(MSF, "_split_support",
                        lambda ctx, java, *, dry_run: (("/py/python", "/t/split.py", java), ""))
    cmd, _ = _plan_in_proc(
        _params(_fasta(tmp_path / "db.fasta"), extra_params="calibrate_mass = 2"),
        _mzml(tmp_path), out_dir, heap_gb=34,
    )
    assert int(cmd[2]) >= 2
    lines = [l for l in (out_dir / "fragger.params").read_text().splitlines() if l.startswith("calibrate_mass")]
    assert lines == ["calibrate_mass = 0"]


def test_split_plan_says_calibration_is_off_and_may_cost_ids():
    plan = mm.plan_memory(requested_gb=96, floor_gb=16, budget_bytes=CAP_48,
                          estimate=_est(155_000_000, 770_000_000), split_available=True)
    assert "calibration is switched off" in plan.message and "identifications" in plan.message


# -- fragger.params must keep LF on Windows ----------------------------------
# FragPipe's msfragger_pep_split.py reads the file as bytes and takes the database
# path with `^database_name\s*=\s*(.+?)(?:\s*#.+)?$` (MULTILINE): on CRLF text the
# captured path ends in "\r" and Windows refuses it (OSError 22, WIN-FIX-A).
_PEP_SPLIT_DB_RE = r"^database_name\s*=\s*(.+?)(?:\s*#.+)?$"


def _as_windows_text_mode(monkeypatch):
    """Path.write_text as Windows does it: newline=None turns \\n into \\r\\n."""
    real = Path.write_text

    def write_text(self, data, encoding=None, errors=None, newline=None):
        if newline is None:
            data = data.replace("\n", "\r\n")
        return real(self, data, encoding=encoding, errors=errors, newline="")
    monkeypatch.setattr(Path, "write_text", write_text)


@pytest.mark.parametrize("split", [False, True])
def test_fragger_params_has_no_carriage_return_on_windows(tmp_path, out_dir, cap48, monkeypatch, split):
    import re
    db = _fasta(tmp_path / "db.fasta")
    if split:
        _huge(monkeypatch)
        monkeypatch.setattr(MSF, "_split_support",
                            lambda ctx, java, *, dry_run: (("/py/python", "/t/msfragger_pep_split.py", java), ""))
    _as_windows_text_mode(monkeypatch)
    _plan_in_proc(
        _params(db, ram_gb=96 if split else None), _mzml(tmp_path), out_dir, heap_gb=34,
    )
    raw = (out_dir / "fragger.params").read_bytes().decode()
    assert "\r" not in raw
    [found] = re.compile(_PEP_SPLIT_DB_RE, re.MULTILINE).findall(raw)
    assert found == str(out_dir / "db.fasta")
