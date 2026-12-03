"""Hooks of the builtin tool msfragger-closed (see tool.yaml `hooks:`)."""
from __future__ import annotations

import hashlib
import re
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from topdown_agent.service import limits, roots
from topdown_agent.service import msfragger_memory as _msf_mem
from topdown_agent.service import staging as _staging
from topdown_agent.service.hookkit import fasta_has_decoys as _fasta_has_decoys
from topdown_agent.service.hookkit import java_bin as _java_bin
from topdown_agent.service.hookkit import merge_config_lines as _merge_config_lines
from topdown_agent.service.hookkit import parse_extra_params as _parse_extra_params
from topdown_agent.service.hookkit import previewing as _previewing
from topdown_agent.service.limits import (
    HeapDecision,
    default_ram_gb,
    free_for_new_jvm,
    require_fit,
    safe_usable_mem_bytes,
)
from topdown_agent.service.models import ExecutionError, InputError, ParamError, ToolProgress
from topdown_agent.service.specs import _stash_heap, logger
from topdown_agent.service.tooldefs.graph import GraphView, Issue, StepView


def _java_arg_for_split(java: str) -> str | None:
    """The java program as the split wrapper can take it, or None.

    msfragger_pep_split.py receives the JVM command as ONE string and cuts it
    with ``shlex.split(posix=False)``, which keeps quote characters inside the
    tokens; Windows then cannot start a program whose name carries literal
    quotes, and unquoted ``C:\\Program Files\\...`` is cut in two. So a path with
    whitespace is handed over in its 8.3 short form, and without one the split
    cannot be used."""
    if not any(c.isspace() for c in java):
        return java
    return None


def _msfragger_split_support(java: str) -> tuple[tuple[str, str, str] | None, str]:
    """((python, msfragger_pep_split.py, java as one token), "") when a database split
    can run here, else (None, what is missing).

    FragPipe's own wrapper runs MSFragger once per database part and merges the
    results; it needs numpy and pandas in the interpreter that runs it."""
    script_str = roots.resolve_ref("fragpipe", "fragpipe-24.0/tools/msfragger_pep_split.py")
    script = Path(script_str) if script_str else Path("fragpipe-24.0/tools/msfragger_pep_split.py")
    if not script.is_file():
        return None, f"msfragger_pep_split.py ({script})"
    import importlib.util
    missing = [m for m in ("numpy", "pandas") if importlib.util.find_spec(m) is None]
    if missing:
        return None, f"the python package(s) {' and '.join(missing)} for {sys.executable}"
    java_arg = _java_arg_for_split(java)
    if java_arg is None:
        return None, f"a java path without spaces (got {java!r})"
    return (sys.executable, str(script), java_arg), ""


_MSF_PLAN_CACHE: dict[tuple, Any] = {}


def _fasta_fingerprint(path: Path, size: int, window: int = 1 << 20) -> str:
    """Digest of the first and last MiB: the same bytes under another path (the
    node's copy of the database) hit the same cache entry, different content
    with equal size and timestamp does not."""
    h = hashlib.sha1()
    with open(path, "rb") as f:
        h.update(f.read(window))
        if size > 2 * window:
            f.seek(size - window)
            h.update(f.read(window))
    return h.hexdigest()


def _msfragger_memory_plan(params: dict[str, Any], fragger_params: str, src_db: Path,
                           requested_ram_gb: Any, *, live: bool = True) -> "_msf_mem.MemoryPlan":
    """Heap and database split for this search (see service.msfragger_memory).

    Nothing in the estimate may stop a search: any failure there is "no estimate".
    ``live``: also bound the heap by the memory free now and refuse when too little is free
    for the least this search can run with (``MemoryPlan.min_gb``; without an estimate, half
    of the 16 GB floor). Off for the approval-time check and for previews: nothing starts."""
    whole = budget = _msf_mem.job_budget_bytes("msfragger-closed")
    free = None
    held = 0
    if live and not _previewing():
        releases = limits.lease_releases()
        held = limits.leased_bytes()
        free = free_for_new_jvm()
        budget = min(budget, free)
    floor = default_ram_gb(16, tool="msfragger-closed",
                           total_mem_bytes=safe_usable_mem_bytes())
    estimate = None
    try:
        st = src_db.stat()
        settings = _msf_mem.parse_params(fragger_params)
        if settings is not None:
            # keyed by the database's content identity, not its path: preflight
            # sees the original, the command builder a copy in the output dir
            key = (st.st_size, _fasta_fingerprint(src_db, st.st_size), replace(settings, database=""))
            if key not in _MSF_PLAN_CACHE:
                if len(_MSF_PLAN_CACHE) > 32:
                    _MSF_PLAN_CACHE.clear()
                _MSF_PLAN_CACHE[key] = _msf_mem.estimate_index(settings, src_db)
            estimate = _MSF_PLAN_CACHE[key]
    except Exception:       # noqa: BLE001 - see docstring
        logger.info("msfragger-closed memory estimate skipped", exc_info=True)
    wrapper, missing = _msfragger_split_support(_java_bin(params))
    def planned(budget_bytes: int) -> "_msf_mem.MemoryPlan":
        return _msf_mem.plan_memory(
            requested_gb=int(requested_ram_gb) if requested_ram_gb else None,
            floor_gb=floor, budget_bytes=budget_bytes, estimate=estimate,
            split_available=wrapper is not None, split_missing=missing)

    plan = planned(budget)
    if free is not None and held:
        # Short only because running JVM jobs hold their heaps -> wait for one to end
        # (the runner does) rather than fail; free plus held is the most there can be then.
        try:
            refusal = plan.message if not plan.feasible else None
            if plan.feasible:
                require_fit("msfragger-closed", plan.min_gb or 8, free)
        except limits.InsufficientMemoryError as exc:
            refusal = str(exc)
        if refusal is not None:
            once = planned(min(whole, free + held))
            if once.feasible and limits.heap_cap_from_available_gb(free + held) >= (once.min_gb or 8):
                raise limits.HeapsHeld(f"msfragger-closed cannot run on this machine now: {refusal}", releases)
    if free is not None and plan.feasible:
        require_fit("msfragger-closed", plan.min_gb or 8, free)
    return plan


def build_command(
    params: dict[str, Any], inputs: tuple[Path, ...], output_dir: Path
) -> list[str]:
    """Not declarable: it writes fragger.params and copies the FASTA, then sizes the heap (or splits the database).

    MSFragger requires a params file as its first CLI argument; we write it into
    ``output_dir/fragger.params`` so the run is reproducible from the node's output directory alone.
    """
    jar_path = str(params.get("binary_path") or params.get("jar_path", ""))
    if not jar_path:
        raise ExecutionError(
            "Cannot run msfragger-closed: binary_path (jar location) not provided"
        )

    # Floor is 16, this tool's historical default; 8 is the value ParamDef's own
    # description calls out as OOM-prone. `ram_gb` must have NO ParamDef default
    # — one would be filled in by _normalize_params and short-circuit this `or`,
    # which is how machine-sizing is bypassed while a large host runs a
    # small default heap. See test_normalization_must_not_fill_ram_gb.
    #
    # To read the heap a real job used: MSFragger prints it itself, first line of
    # stdout — `JVM started with N GB memory`. Writing the decision into
    # fragger.params as a comment does NOT work; MSFragger reparses the file and
    # drops comments.
    requested_ram_gb = params.get("ram_gb")
    threads = int(v) if (v := params.get("threads")) is not None else 8
    db_path = str(params["database_path"])  # required, validated upstream

    # MSFragger writes its peptide index (<db>.<n>.pepindex) beside the FASTA it
    # is given, so the FASTA is never handed over where it lives: the tool gets
    # a REAL copy under this node's directory and the index lands there. Skipped
    # during validation preview: nothing is written, the params name the copy.
    from topdown_agent.service import beneath_io

    src_db = Path(db_path)
    own_db = output_dir / src_db.name
    if not _previewing() and output_dir.exists():
        beneath_io.ensure_root_dir(output_dir)
    if not (_previewing() or not output_dir.exists()) and src_db.is_file():
        if not own_db.parent.samefile(src_db.parent):
            if own_db.is_symlink() or own_db.exists():
                _staging.remove_leftover(own_db, src_db, root=output_dir)
            _staging.link_or_copy(src_db, own_db, mode="link")
    if src_db.name:
        db_path = str(own_db)

    # Render fragger.params from the param dict.
    fragger_params = _render_msfragger_closed_params(params, db_path, threads)
    params_file = output_dir / "fragger.params"
    if not _previewing():
        beneath_io.ensure_root_dir(output_dir)
        # bytes, not text mode: Windows text mode writes CRLF, and FragPipe's split
        # wrapper then reads "<db>\r" as the database path.
        beneath_io.write_bytes_atomic(output_dir, "fragger.params", fragger_params.encode("utf-8"), mkdir_parents=False)

    # -Xmx never above what the job may use, and a database too big for any heap
    # under that is cut into parts (FragPipe's "Split database"). The decision is
    # made on the rendered params, the same text MSFragger reads.
    plan = _msfragger_memory_plan(params, fragger_params, src_db, requested_ram_gb)
    if not plan.feasible:
        raise ParamError(f"msfragger-closed cannot run on this machine: {plan.message}")
    if plan.message:
        logger.info("msfragger-closed memory plan: %s", plan.message)
    if not _previewing():
        # what the job's own budget alone would give, so a heap that free memory cut is on record
        unbounded = _msfragger_memory_plan(params, fragger_params, src_db, requested_ram_gb, live=False)
        _stash_heap(HeapDecision("msfragger-closed", plan.heap_gb, plan.min_gb or 8,
                                 int(requested_ram_gb) if requested_ram_gb else None,
                                 unbounded.heap_gb if unbounded.feasible and unbounded.heap_gb != plan.heap_gb
                                 else None))
    java = _java_bin(params)
    if plan.slices > 1:
        wrapper, _ = _msfragger_split_support(java)
        assert wrapper is not None          # the plan only splits when it is available
        python, script, java_arg = wrapper
        # The wrapper calibrates on the WHOLE database (it passes min(parts, 1) to its
        # sampler) before it searches the parts, so the calibration pass needs the heap
        # of an unsplit search - exactly what the split is avoiding. FragPipe's known
        # remedy is to run split searches without calibration.
        # Forced AFTER extra_params are merged: that escape hatch can set the key too.
        if not _previewing():
            text = _render_msfragger_closed_params(params, db_path, threads)
            text, n = re.subn(r"(?m)^calibrate_mass\s*=.*$", "calibrate_mass = 0", text)
            beneath_io.write_bytes_atomic(
                output_dir, "fragger.params",
                (text if n else text + "\ncalibrate_mass = 0\n").encode("utf-8"),
                mkdir_parents=False,
            )
        return [python, script, str(plan.slices), f"{java_arg} -Xmx{plan.heap_gb}G -jar", jar_path,
                str(params_file), *[str(p) for p in inputs]]
    return [java, f"-Xmx{plan.heap_gb}G", "-jar", jar_path,
            str(params_file), *[str(p) for p in inputs]]


def _slash_list(value: Any) -> str:
    """MSFragger's list-valued params are slash-separated; FragPipe's .workflow
    spells them with spaces. Normalise (no-op on an already-slashed value)."""
    return "/".join(str(value or "").replace("/", " ").split())


def _render_msfragger_closed_params(p: dict[str, Any], db: str, threads: int) -> str:
    """Translate our high-level param dict into MSFragger's fragger.params format."""
    da_lo = p.get("precursor_mass_lower_da")
    da_hi = p.get("precursor_mass_upper_da")
    if da_lo is not None and da_hi is not None:
        # Open-search style: asymmetric Da window.
        precursor_lo, precursor_hi, precursor_units = float(da_lo), float(da_hi), 0
    else:
        precursor_lo = -float(p.get("precursor_tolerance_ppm", 20.0))
        precursor_hi = float(p.get("precursor_tolerance_ppm", 20.0))
        precursor_units = 1
    precursor_true_tol = float(p.get("precursor_true_tolerance_ppm", 20.0))
    frag_tol = float(p.get("fragment_tolerance_ppm", 20.0))
    calibrate = int(p.get("calibrate_mass", 2))
    isotope_err = str(p.get("isotope_error", "0/1/2"))
    # MSFragger rejects a non-zero isotope_error in DIA / GPF-DIA modes at
    # startup ("data_type > 0 and isotope_error != 0. Change isotope_error to
    # 0."). data_type is a first-class knob now, so honor the cross-parameter
    # constraint here instead of letting the run abort — the default
    # isotope_error (0/1/2) would otherwise break every DIA search.
    # The file's data_type is the one `extra_params` leaves (the merge below lets it win), so the
    # derivation reads that one: the identity (P2-M2) is computed from the same effective values.
    extra = _parse_extra_params(p.get("extra_params"))
    file_data_type = int(p.get("data_type", 0))
    try:
        file_data_type = int(str(extra["data_type"]).split()[0]) if "data_type" in extra else file_data_type
    except ValueError:
        pass                        # an unreadable entry is the tool's to refuse, as before
    if file_data_type > 0 and isotope_err not in ("0", ""):
        isotope_err = "0"
        # `extra_params` may still set the key (the merge below lets it win); only a rewrite
        # that stands is shown in params_used, which is what the run's record reads back.
        if "isotope_error" not in extra:
            p["isotope_error"] = "0"
    enzyme = str(p.get("enzyme_name", "stricttrypsin"))
    enz_cut = str(p.get("enzyme_cut", "KR"))
    enz_nocut = str(p.get("enzyme_nocut", ""))
    termini = int(p.get("num_enzyme_termini", 2))
    missed = int(p.get("allowed_missed_cleavage", 2))
    min_len = int(p.get("digest_min_length", 7))
    max_len = int(p.get("digest_max_length", 50))
    min_mass = float(p.get("digest_min_mass", 500.0))
    max_mass = float(p.get("digest_max_mass", 5000.0))
    max_var_mods = int(p.get("max_variable_mods_per_peptide", 3))
    decoy = str(p.get("decoy_prefix", "rev_"))
    out_fmt = str(p.get("output_format", "pepXML_pin"))

    lines: list[str] = [
        f"database_name = {db}",
        f"num_threads = {threads}",
        "",
        f"precursor_mass_lower = {precursor_lo}",
        f"precursor_mass_upper = {precursor_hi}",
        f"precursor_mass_units = {precursor_units}",  # 0=Da, 1=ppm
        f"precursor_true_tolerance = {precursor_true_tol}",
        "precursor_true_units = 1",
        f"fragment_mass_tolerance = {frag_tol}",
        "fragment_mass_units = 1",
        f"calibrate_mass = {calibrate}",
        f"isotope_error = {isotope_err}",
        f"deisotope = {int(p.get('deisotope', 1))}",
        f"deneutralloss = {int(p.get('deneutralloss', 1))}",
        # MSFragger expects mass_offsets slash-separated (0/203.07/365.13...).
        # FragPipe .workflow sources store them space-separated, so normalize
        # any whitespace to '/' (robust to both formats; no-op if already slashed).
        f"mass_offsets = {_slash_list(p.get('mass_offsets', '0')) or '0'}",
        f"mass_offsets_detailed = {p.get('mass_offsets_detailed', '')}",
        f"use_detailed_offsets = {1 if p.get('mass_offsets_detailed') else 0}",
        f"mass_diff_to_variable_mod = {int(p.get('mass_diff_to_variable_mod', 0))}",
        f"localize_delta_mass = {int(p.get('localize_delta_mass', 0))}",
        # `delta_mass_exclude_ranges` controls which fragment masses are
        # excluded from delta-mass localization. Open searches use a wide
        # exclude (-1.5,3.5); closed searches use a near-zero exclude.
        # Without this line MSFragger 4.4 skips emission of localization
        # columns in pepXML, breaking PTMShepherd 3.0.11 (which reads the
        # "MSFragger Localization" column to decide if it can run).
        f"delta_mass_exclude_ranges = {str(p.get('delta_mass_exclude_ranges') or '').strip() or ('(-1.5,3.5)' if int(p.get('localize_delta_mass', 0)) else '(-0.00001,0.00001)')}",
        f"labile_search_mode = {p.get('labile_search_mode', 'off')}",
        f"labile_fragment_ion_series = {p.get('labile_fragment_ion_series', 'b,y')}",
        # Same slash rule as mass_offsets above, and not cosmetic: MSFragger
        # splits these three on '/' ALONE, and a space-separated value makes it
        # drop the whole list *and the feature with it* —
        #   "Invalid string '0 203.07937 …' provided to Y_type_masses was ignored
        #    No valid (positive number) values for Y ions parsed from input.
        #    Y ions disabled"
        #   "No valid diagnostic fragments parsed from input. Diagnostic
        #    fragment checking disabled"
        # (real stdout of an fp-glyco-n-hcd run). The .workflow spelling is
        # space-separated, so every glyco/labile template searched without Y
        # ions and without the oxonium filter, at exit 0.
        f"Y_type_masses = {_slash_list(p.get('Y_type_masses'))}",
        f"diagnostic_fragments = {_slash_list(p.get('diagnostic_fragments'))}",
        f"diagnostic_intensity_filter = {float(p.get('diagnostic_intensity_filter', 0.0))}",
        f"remainder_fragment_masses = {_slash_list(p.get('remainder_fragment_masses'))}",
        f"restrict_deltamass_to = {p.get('restrict_deltamass_to', 'all') or 'all'}",
        f"precursor_mass_mode = {p.get('precursor_mass_mode', 'corrected')}",
        f"data_type = {int(p.get('data_type', 0))}",
        f"activation_types = {p.get('activation_types', 'all') or 'all'}",
        f"analyzer_types = {p.get('analyzer_types', 'all') or 'all'}",
        f"decoy_prefix = {decoy}",
        f"remove_precursor_peak = {int(p.get('remove_precursor_peak', 1))}",
        f"remove_precursor_range = {p.get('remove_precursor_range', '-1.5,1.5')}",
        f"intensity_transform = {int(p.get('intensity_transform', 0))}",
        f"require_precursor = {int(p.get('require_precursor', 1))}",
        f"reuse_dia_fragment_peaks = {int(p.get('reuse_dia_fragment_peaks', 0))}",
        f"check_spectral_files = {int(p.get('check_spectral_files', 1))}",
        "",
        f"search_enzyme_name_1 = {enzyme}",
        f"search_enzyme_cut_1 = {enz_cut}",
        f"search_enzyme_nocut_1 = {enz_nocut}",
        f"num_enzyme_termini = {termini}",
        f"allowed_missed_cleavage_1 = {missed}",
        f"search_enzyme_sense_1 = {p.get('enzyme_sense', 'C') or 'C'}",
        f"clip_nTerm_M = {int(p.get('clip_nTerm_M', 1))}",
        "",
        f"digest_min_length = {min_len}",
        f"digest_max_length = {max_len}",
        f"digest_mass_range = {min_mass} {max_mass}",
        f"max_variable_mods_per_peptide = {max_var_mods}",
        f"max_variable_mods_combinations = {int(p.get('max_variable_mods_combinations', 5000))}",
        f"allow_multiple_variable_mods_on_residue = {int(bool(p.get('allow_multiple_variable_mods_on_residue', False)))}",
        "",
        f"output_format = {out_fmt}",
        f"output_report_topN = {int(p.get('output_report_topN', 1))}",
        f"output_max_expect = {float(p.get('output_max_expect', 50.0))}",
        f"report_alternative_proteins = {int(p.get('report_alternative_proteins', 1))}",
        f"write_calibrated_mzml = {int(p.get('write_calibrated_mzml', 0))}",
        f"write_uncalibrated_mzml = {int(p.get('write_uncalibrated_mzml', 1))}",
        f"write_mzbin_all = {int(p.get('write_mzbin_all', 0))}",
        f"precursor_charge = {p.get('precursor_charge', '1 4')}",
        f"override_charge = {int(p.get('override_charge', 0))}",
        f"max_fragment_charge = {int(p.get('max_fragment_charge', 2))}",
        f"fragment_ion_series = {p.get('fragment_ion_series', 'b,y') or 'b,y'}",
        f"ion_series_definitions = {p.get('ion_series_definitions', '')}",
        f"use_topN_peaks = {int(p.get('use_topN_peaks', 150))}",
        f"clear_mz_range = {p.get('clear_mz_range', '0.0 0.0')}",
        f"group_variable = {int(p.get('group_variable', 0))}",
        f"use_all_mods_in_first_search = {int(p.get('use_all_mods_in_first_search', 0))}",
        f"track_zero_topN = {int(p.get('track_zero_topN', 0))}",
        f"zero_bin_accept_expect = {float(p.get('zero_bin_accept_expect', 0.0))}",
        f"zero_bin_mult_expect = {float(p.get('zero_bin_mult_expect', 1.0))}",
        # MSFragger scoring thresholds — defaults at FragPipe-compatible
        # values. Without these MSFragger uses different (older) defaults
        # that yield fewer / different PSMs.
        f"min_matched_fragments = {int(p.get('min_matched_fragments', 4))}",
        f"min_sequence_matches = {int(p.get('min_sequence_matches', 2))}",
        f"minimum_peaks = {int(p.get('minimum_peaks', 15))}",
        f"minimum_ratio = {float(p.get('minimum_ratio', 0.01))}",
        f"min_fragments_modelling = {int(p.get('min_fragments_modelling', 2))}",
        "",
    ]

    # Second enzyme (dual-enzyme digests). `null` is MSFragger's "unused" name.
    enzyme_2 = str(p.get("enzyme_name_2", "") or "").strip()
    lines += [
        f"search_enzyme_name_2 = {enzyme_2 or 'null'}",
        f"search_enzyme_cut_2 = {p.get('enzyme_cut_2', '')}",
        f"search_enzyme_nocut_2 = {p.get('enzyme_nocut_2', '')}",
        f"search_enzyme_sense_2 = {p.get('enzyme_sense_2', 'C') or 'C'}",
        f"allowed_missed_cleavage_2 = {int(p.get('allowed_missed_cleavage_2', 2))}",
        "",
    ]

    # Variable modifications.
    var_idx = 1
    if p.get("var_mod_oxidation_M", True):
        lines.append(f"variable_mod_0{var_idx} = 15.9949 M 3")
        var_idx += 1
    if p.get("var_mod_acetyl_nterm", True):
        lines.append(f"variable_mod_0{var_idx} = 42.0106 [^ 1")
        var_idx += 1
    # Extra variable mods (phospho/ubiquitin/acetyl-K/...) supplied as
    # semicolon-separated `<mass> <residues> <max>` triples. MSFragger
    # caps variable_mod indices at 7, so honor that.
    for entry in str(p.get("variable_mods", "") or "").split(";"):
        spec_str = entry.strip()
        if not spec_str or var_idx > 7:
            continue
        lines.append(f"variable_mod_0{var_idx} = {spec_str}")
        var_idx += 1
    lines.append("")

    # Fixed modifications.
    if p.get("fixed_mod_C_carbamidomethyl", True):
        lines.append("add_C_cysteine = 57.02146")
    tmt = p.get("tmt_label_mass")
    if tmt is not None:
        # TMT labels K side-chain + peptide N-term. For acetyl/ubiquitin
        # workflows K must instead carry a *variable* label (TMT vs acetyl/GG),
        # so tmt_kside_variable suppresses the fixed K mod — the template's
        # variable_mods then provides `229.16293 K 2` alongside the PTM.
        if not p.get("tmt_kside_variable", False):
            lines.append(f"add_K_lysine = {float(tmt)}")
        lines.append(f"add_Nterm_peptide = {float(tmt)}")

    # Any other fixed modification (every residue + protein/peptide termini).
    for key, value in _parse_extra_params(p.get("fixed_mods")).items():
        if not key.startswith("add_"):
            raise ParamError(
                f"fixed_mods entries must be MSFragger `add_*` keys, got {key!r} "
                "(e.g. `add_S_serine = 79.96633`)"
            )
    # An explicit fixed mod replaces the same key written above by the Cys toggle
    # or tmt_label_mass instead of repeating it: MSFragger 4.4 stops with "There are
    # multiple entries for the parameter" if add_K_lysine is written twice.
    lines = _merge_config_lines(lines, p.get("fixed_mods"))

    lines = _merge_config_lines(lines, p.get("extra_params"))
    return "\n".join(lines) + "\n"


def parse_progress(
    line: str, params: dict[str, Any], status: str, elapsed: float
) -> ToolProgress | None:
    """Best-effort progress parser. MSFragger logs `[progress: X/Y (Z%)]` lines
    during the main search; surface those to the UI."""
    del params
    # Look for "progress: 6103/6103 (100%)" style snippets.
    m = re.search(r"progress:\s*(\d+)\s*/\s*(\d+)\s*\((\d+(?:\.\d+)?)%\)", line)
    if not m:
        return None
    cur, total, pct = int(m.group(1)), int(m.group(2)), float(m.group(3))
    return ToolProgress(
        tool="msfragger-closed",
        status="running" if pct < 100 else "completed",
        message=f"searched {cur}/{total} spectra",
        timestamp="",
        elapsed_seconds=elapsed,
        current=cur,
        total=total,
        percent=pct,
        last_log_line=line.strip()[:200],
    )


def validate_inputs(
    inputs: tuple[Path, ...], params: dict[str, Any]
) -> None:
    if not inputs:
        raise InputError("msfragger-closed requires at least one spectra input (mzML)")
    for p in inputs:
        if p.suffix.lower() not in (".mzml", ".mzxml"):
            raise InputError(
                f"msfragger-closed input must be mzML/mzXML, got {p.name}"
            )
        if not p.exists():
            raise InputError(f"spectra input does not exist: {p}")

    db = params.get("database_path")
    if not db:
        raise ParamError("database_path is required (Philosopher decoy FASTA)")
    if not Path(db).exists():
        raise ParamError(f"database_path does not exist: {db}")
    # A target-only DB makes MSFragger emit 0 decoys → downstream FDR is silently
    # meaningless. This gate runs on the FINAL resolved database_path, so it
    # catches both a direct agent value AND dag_runner's fill-when-empty
    # injection (a philosopher-database override already carries decoys).
    if not _fasta_has_decoys(Path(db), str(params.get("decoy_prefix") or "rev_")):
        raise ParamError(
            f"database_path '{Path(db).name}' has no decoy sequences: MSFragger "
            "closed search needs a target+decoy database or the downstream FDR is "
            "meaningless (0 decoys → PeptideProphet/Percolator emit garbage "
            "q-values). Add a step that builds a decoy database to the workflow and "
            "connect it to this search step, or supply a pre-built target+decoy FASTA."
        )
    # Memory: say so before anything starts when no heap this machine allows
    # (and no database split) can hold the search.
    try:
        plan = _msfragger_memory_plan(
            params, _render_msfragger_closed_params(params, str(db), int(v) if (v := params.get("threads")) is not None else 8),
            Path(db), params.get("ram_gb"), live=False)
    except (TypeError, ValueError, KeyError):   # a sizing hiccup must not be what refuses a search
        logger.info("msfragger-closed memory preflight skipped", exc_info=True)
        return
    if not plan.feasible:
        raise ParamError(f"msfragger-closed cannot run on this machine: {plan.message}")


_OVERRIDDEN = "已由扩展参数覆盖，见运行参数"


def key_parameters(values: dict[str, Any], parameters: dict[str, Any]) -> dict[str, Any]:
    """The reported key settings with the precursor and fragment windows in their units.

    Not declarable: MSFragger's windows are spelled by two params or by extra_params keys
    (precursor_mass_lower/upper/units, fragment_mass_units), and which one is in force
    decides the unit.
    """
    try:
        extra = _parse_extra_params(values.get("extra_params"))
    except ParamError:
        extra = {}
    parameters = dict(parameters)
    da = values.get("precursor_mass_lower_da"), values.get("precursor_mass_upper_da")
    if all(v is not None for v in da) or any(
        k in extra for k in ("precursor_mass_lower", "precursor_mass_upper", "precursor_mass_units")
    ):
        for k in ("precursor_tolerance_ppm", "precursor_mass_lower_da", "precursor_mass_upper_da"):
            parameters.pop(k, None)
        try:
            if all(v is not None for v in da):
                lower, upper, unit = float(da[0]), float(da[1]), "0"
            else:
                tolerance = float(values["precursor_tolerance_ppm"])
                lower, upper, unit = -tolerance, tolerance, "1"
            parameters["precursor_window"] = {
                "lower": float(extra.get("precursor_mass_lower", lower)),
                "upper": float(extra.get("precursor_mass_upper", upper)),
                "unit": {"0": "Da", "1": "ppm"}[extra.get("precursor_mass_units", unit)],
            }
        except (KeyError, TypeError, ValueError):
            parameters["precursor_window"] = _OVERRIDDEN
    if "fragment_mass_units" in extra:
        parameters.pop("fragment_tolerance_ppm", None)
        try:
            parameters["fragment_tolerance"] = {
                "value": float(extra.get("fragment_mass_tolerance", values.get("fragment_tolerance_ppm"))),
                "unit": {"0": "Da", "1": "ppm"}[extra["fragment_mass_units"]],
            }
        except (KeyError, TypeError, ValueError):
            parameters["fragment_tolerance"] = _OVERRIDDEN
    return parameters


def preflight(step: StepView, graph: GraphView) -> list[Issue]:
    """Not declarable: an edge from the decoy-database step needs typed spectra on the search
    step itself (a rule over the edges, not over this step's params)."""
    out: list[Issue] = []
    database_parents = {p for p in graph.parents(step.step_id)
                        if graph.capable(p, "decoy_database_producer")}
    if database_parents:
        # The database role may come from the decoy step (that is the point of
        # the edge); it is the spectra that must be bound to something typed.
        spectra = [b for b in step.inputs if b.name != "database"]
        if not spectra or any(b.step_source in database_parents for b in spectra):
            out.append(Issue(
                "error", "DATABASE_EDGE_REQUIRES_TYPED_SPECTRA", f"steps.{step.step_id}.inputs",
                "an explicit database → MSFragger dependency requires a "
                "typed spectra binding (for example workflow.raw or convert.mzML): "
                f"add bind_input(step_id='{step.step_id}', role='spectra', "
                "source='workflow.raw') on the search step itself; the decoy step "
                "takes only the FASTA"))
    return out
