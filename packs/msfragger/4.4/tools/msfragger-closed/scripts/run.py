"""Wrapper script for MSFragger 4.4 closed search (run.form: wrapper).

Renders ``fragger.params`` into ``output_dir``, plans database splitting strictly
within the host-leased ``MSRYZEN_HEAP_MB`` budget (forcing ``calibrate_mass = 0``
on split runs), and launches either ``java -jar MSFragger`` or FragPipe's
``msfragger_pep_split.py`` wrapper.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import memory_plan
import script_io

_SPLIT_SCRIPT_REL = "fragpipe-24.0/tools/msfragger_pep_split.py"


class WrapperError(ValueError):
    """Refusal raised before launching MSFragger."""


class ParamRefused(WrapperError):
    """Parameter refusal reported through the C1 stderr protocol as ParamError."""

    error_type = "ParamError"


def _slash_list(value: Any) -> str:
    """Normalize whitespace/slash-separated MSFragger list values to '/' delimiters."""
    return "/".join(str(value or "").replace("/", " ").split())


def _parse_extra_params(extra: Any) -> dict[str, str]:
    text = str(extra or "").strip()
    if not text:
        return {}
    out: dict[str, str] = {}
    for raw in re.split(r"[\n;]+", text):
        item = raw.strip()
        if not item or item.startswith("#"):
            continue
        if "=" not in item:
            raise ParamRefused(f"extra_params entry must be 'key = value', got: {item!r}")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ParamRefused(f"extra_params entry has an empty key: {item!r}")
        out[key] = value.strip()
    return out


def _merge_config_lines(lines: list[str], extra: Any) -> list[str]:
    entries = _parse_extra_params(extra)
    if not entries:
        return lines
    out = list(lines)
    for key, value in entries.items():
        for idx, line in enumerate(out):
            if "=" in line and line.split("=", 1)[0].strip() == key:
                out[idx] = f"{key} = {value}"
                break
        else:
            out.append(f"{key} = {value}")
    return out


def _precursor_window(p: Mapping[str, Any]) -> tuple[float, float, int]:
    da_lo = p.get("precursor_mass_lower_da")
    da_hi = p.get("precursor_mass_upper_da")
    if da_lo is not None and da_hi is not None:
        return float(da_lo), float(da_hi), 0
    tol = float(p.get("precursor_tolerance_ppm", 20.0))
    return -tol, tol, 1


def _effective_isotope_error(p: Mapping[str, Any], extra: Mapping[str, str]) -> str:
    isotope_err = str(p.get("isotope_error", "0/1/2"))
    file_data_type = int(p.get("data_type", 0))
    if "data_type" in extra:
        try:
            file_data_type = int(str(extra["data_type"]).split()[0])
        except ValueError:
            pass
    if file_data_type > 0 and isotope_err not in ("0", ""):
        if isinstance(p, dict) and "isotope_error" not in extra:
            p["isotope_error"] = "0"
        return "0"
    return isotope_err


def _search_core_lines(p: Mapping[str, Any], db: str, threads: int, extra: Mapping[str, str]) -> list[str]:
    precursor_lo, precursor_hi, precursor_units = _precursor_window(p)
    isotope_err = _effective_isotope_error(p, extra)
    localize = int(p.get("localize_delta_mass", 0))
    default_excl = "(-1.5,3.5)" if localize else "(-0.00001,0.00001)"
    excl = str(p.get("delta_mass_exclude_ranges") or "").strip() or default_excl
    return [
        f"database_name = {db}",
        f"num_threads = {threads}",
        "",
        f"precursor_mass_lower = {precursor_lo}",
        f"precursor_mass_upper = {precursor_hi}",
        f"precursor_mass_units = {precursor_units}",
        f"precursor_true_tolerance = {float(p.get('precursor_true_tolerance_ppm', 20.0))}",
        "precursor_true_units = 1",
        f"fragment_mass_tolerance = {float(p.get('fragment_tolerance_ppm', 20.0))}",
        "fragment_mass_units = 1",
        f"calibrate_mass = {int(p.get('calibrate_mass', 2))}",
        f"isotope_error = {isotope_err}",
        f"deisotope = {int(p.get('deisotope', 1))}",
        f"deneutralloss = {int(p.get('deneutralloss', 1))}",
        f"mass_offsets = {_slash_list(p.get('mass_offsets', '0')) or '0'}",
        f"mass_offsets_detailed = {p.get('mass_offsets_detailed', '')}",
        f"use_detailed_offsets = {1 if p.get('mass_offsets_detailed') else 0}",
        f"mass_diff_to_variable_mod = {int(p.get('mass_diff_to_variable_mod', 0))}",
        f"localize_delta_mass = {localize}",
        f"delta_mass_exclude_ranges = {excl}",
        f"labile_search_mode = {p.get('labile_search_mode', 'off')}",
        f"labile_fragment_ion_series = {p.get('labile_fragment_ion_series', 'b,y')}",
        f"Y_type_masses = {_slash_list(p.get('Y_type_masses'))}",
        f"diagnostic_fragments = {_slash_list(p.get('diagnostic_fragments'))}",
        f"diagnostic_intensity_filter = {float(p.get('diagnostic_intensity_filter', 0.0))}",
        f"remainder_fragment_masses = {_slash_list(p.get('remainder_fragment_masses'))}",
        f"restrict_deltamass_to = {p.get('restrict_deltamass_to', 'all') or 'all'}",
        f"precursor_mass_mode = {p.get('precursor_mass_mode', 'corrected')}",
        f"data_type = {int(p.get('data_type', 0))}",
        f"activation_types = {p.get('activation_types', 'all') or 'all'}",
        f"analyzer_types = {p.get('analyzer_types', 'all') or 'all'}",
        f"decoy_prefix = {str(p.get('decoy_prefix', 'rev_'))}",
        f"remove_precursor_peak = {int(p.get('remove_precursor_peak', 1))}",
        f"remove_precursor_range = {p.get('remove_precursor_range', '-1.5,1.5')}",
        f"intensity_transform = {int(p.get('intensity_transform', 0))}",
        f"require_precursor = {int(p.get('require_precursor', 1))}",
        f"reuse_dia_fragment_peaks = {int(p.get('reuse_dia_fragment_peaks', 0))}",
        f"check_spectral_files = {int(p.get('check_spectral_files', 1))}",
        "",
    ]


def _digest_and_output_lines(p: Mapping[str, Any]) -> list[str]:
    enzyme_2 = str(p.get("enzyme_name_2", "") or "").strip()
    return [
        f"search_enzyme_name_1 = {str(p.get('enzyme_name', 'stricttrypsin'))}",
        f"search_enzyme_cut_1 = {str(p.get('enzyme_cut', 'KR'))}",
        f"search_enzyme_nocut_1 = {str(p.get('enzyme_nocut', ''))}",
        f"num_enzyme_termini = {int(p.get('num_enzyme_termini', 2))}",
        f"allowed_missed_cleavage_1 = {int(p.get('allowed_missed_cleavage', 2))}",
        f"search_enzyme_sense_1 = {p.get('enzyme_sense', 'C') or 'C'}",
        f"clip_nTerm_M = {int(p.get('clip_nTerm_M', 1))}",
        "",
        f"digest_min_length = {int(p.get('digest_min_length', 7))}",
        f"digest_max_length = {int(p.get('digest_max_length', 50))}",
        f"digest_mass_range = {float(p.get('digest_min_mass', 500.0))} {float(p.get('digest_max_mass', 5000.0))}",
        f"max_variable_mods_per_peptide = {int(p.get('max_variable_mods_per_peptide', 3))}",
        f"max_variable_mods_combinations = {int(p.get('max_variable_mods_combinations', 5000))}",
        "allow_multiple_variable_mods_on_residue = "
        f"{int(bool(p.get('allow_multiple_variable_mods_on_residue', False)))}",
        "",
        f"output_format = {str(p.get('output_format', 'pepXML_pin'))}",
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
        f"min_matched_fragments = {int(p.get('min_matched_fragments', 4))}",
        f"min_sequence_matches = {int(p.get('min_sequence_matches', 2))}",
        f"minimum_peaks = {int(p.get('minimum_peaks', 15))}",
        f"minimum_ratio = {float(p.get('minimum_ratio', 0.01))}",
        f"min_fragments_modelling = {int(p.get('min_fragments_modelling', 2))}",
        "",
        f"search_enzyme_name_2 = {enzyme_2 or 'null'}",
        f"search_enzyme_cut_2 = {p.get('enzyme_cut_2', '')}",
        f"search_enzyme_nocut_2 = {p.get('enzyme_nocut_2', '')}",
        f"search_enzyme_sense_2 = {p.get('enzyme_sense_2', 'C') or 'C'}",
        f"allowed_missed_cleavage_2 = {int(p.get('allowed_missed_cleavage_2', 2))}",
        "",
    ]


def _mod_lines(p: Mapping[str, Any]) -> list[str]:
    lines: list[str] = []
    var_idx = 1
    if p.get("var_mod_oxidation_M", True):
        lines.append(f"variable_mod_0{var_idx} = 15.9949 M 3")
        var_idx += 1
    if p.get("var_mod_acetyl_nterm", True):
        lines.append(f"variable_mod_0{var_idx} = 42.0106 [^ 1")
        var_idx += 1
    for entry in str(p.get("variable_mods", "") or "").split(";"):
        spec_str = entry.strip()
        if not spec_str or var_idx > 7:
            continue
        lines.append(f"variable_mod_0{var_idx} = {spec_str}")
        var_idx += 1
    lines.append("")
    if p.get("fixed_mod_C_carbamidomethyl", True):
        lines.append("add_C_cysteine = 57.02146")
    tmt = p.get("tmt_label_mass")
    if tmt is not None:
        if not p.get("tmt_kside_variable", False):
            lines.append(f"add_K_lysine = {float(tmt)}")
        lines.append(f"add_Nterm_peptide = {float(tmt)}")
    for key in _parse_extra_params(p.get("fixed_mods")):
        if not key.startswith("add_"):
            raise ParamRefused(
                f"fixed_mods entries must be MSFragger `add_*` keys, got {key!r} "
                "(e.g. `add_S_serine = 79.96633`)",
            )
    return lines


def render_params(p: Mapping[str, Any], db: str, threads: int) -> str:
    """Translate MSFragger closed-search parameters into ``fragger.params`` text."""
    try:
        extra = _parse_extra_params(p.get("extra_params"))
        lines = [
            *_search_core_lines(p, db, threads, extra),
            *_digest_and_output_lines(p),
            *_mod_lines(p),
        ]
    except TypeError as exc:
        raise ParamRefused(str(exc)) from exc
    lines = _merge_config_lines(lines, p.get("fixed_mods"))
    lines = _merge_config_lines(lines, p.get("extra_params"))
    return "\n".join(lines) + "\n"


def _java_arg_for_split(java: str) -> str | None:
    if not any(c.isspace() for c in java):
        return java
    return None


def _split_tools(ctx: Mapping[str, Any], *, dry_run: bool) -> tuple[tuple[str, str] | None, str]:
    if dry_run:
        pins = ctx.get("golden_pins")
        pinned = pins.get("split_tools") if isinstance(pins, Mapping) else None
        if isinstance(pinned, list) and len(pinned) == 2 and all(isinstance(x, str) for x in pinned):
            return (pinned[0], pinned[1]), ""
    roots = ctx.get("roots") if isinstance(ctx.get("roots"), Mapping) else {}
    fp_root = str(roots.get("fragpipe") or "").strip()
    script = Path(fp_root) / _SPLIT_SCRIPT_REL if fp_root else Path(_SPLIT_SCRIPT_REL)
    if not script.is_file():
        return None, f"msfragger_pep_split.py ({script})"
    missing = [m for m in ("numpy", "pandas") if importlib.util.find_spec(m) is None]
    if missing:
        return None, f"the python package(s) {' and '.join(missing)} for {sys.executable}"
    return (sys.executable, str(script)), ""


def _split_support(ctx: Mapping[str, Any], java: str, *, dry_run: bool) -> tuple[tuple[str, str, str] | None, str]:
    tools, missing = _split_tools(ctx, dry_run=dry_run)
    if tools is None:
        return None, missing
    java_arg = _java_arg_for_split(java)
    if java_arg is None:
        return None, f"a java path without spaces (got {java!r})"
    return (tools[0], tools[1], java_arg), ""


def _leased_heap_bounds_gb(params: Mapping[str, Any]) -> tuple[int, int]:
    raw_env = os.environ.get("MSRYZEN_HEAP_MB", "").strip()  # noqa: TID251  reason: wrapper reads host-leased heap env
    if raw_env:
        base_gb = max(1, int(raw_env) // 1024)
    else:
        raw_gb = params.get("ram_gb")
        base_gb = max(1, int(raw_gb)) if raw_gb is not None else 16
    raw_max = os.environ.get("MSRYZEN_HEAP_MAX_MB", "").strip()  # noqa: TID251  reason: wrapper reads host-leased elastic ceiling env
    max_gb = max(base_gb, int(raw_max) // 1024) if raw_max else base_gb
    return base_gb, max_gb


def _same_dir(a: Path, b: Path) -> bool:
    try:
        return a.samefile(b)
    except OSError:
        return False


def _force_calibrate_zero(text: str) -> str:
    updated, n = re.subn(r"(?m)^calibrate_mass\s*=.*$", "calibrate_mass = 0", text)
    return updated if n else text + "\ncalibrate_mass = 0\n"


def _resolve_db_paths(
    params: Mapping[str, Any], output_dir: Path, *, dry_run: bool,
) -> tuple[Path, str]:
    raw_db = str(params["database_path"])
    src_db = Path(raw_db)
    own_db = output_dir / src_db.name if src_db.name else src_db
    # Platform ME staging (place: real) stages database_path into output_dir before real runs;
    # fall back to a private copy only if invoked outside execution/stage.py.
    if not dry_run and src_db.name and src_db.is_file() and not _same_dir(own_db.parent, src_db.parent):
        script_io.copy_file_beneath(src_db, output_dir, src_db.name, replace_symlink=False)
    return src_db, str(own_db)


def build_plan(ctx: Mapping[str, Any], *, dry_run: bool) -> tuple[list[str], str]:
    """Write ``fragger.params``, plan heap/split within ``MSRYZEN_HEAP_MB``, and return ``(argv, params_text)``."""
    params = dict(ctx.get("params") or {})
    output_dir = Path(str(ctx["output_dir"]))
    all_inputs = [Path(p) for p in (ctx.get("all_inputs") or ())]
    jar_path = str(ctx.get("binary") or params.get("binary_path") or params.get("jar_path", ""))
    if not jar_path:
        raise RuntimeError("Cannot run msfragger-closed: binary_path (jar location) not provided")

    threads = int(v) if (v := params.get("threads")) is not None else 8
    src_db, db_for_params = _resolve_db_paths(params, output_dir, dry_run=dry_run)
    params_text = render_params(params, db_for_params, threads)
    # Write bytes directly so Windows never emits CRLF (FragPipe's split script fails on '\r').
    params_file = script_io.write_bytes_beneath(
        output_dir, "fragger.params", params_text.encode("utf-8"), mkdir_parents=False,
    )

    base_gb, max_gb = _leased_heap_bounds_gb(params)
    settings = memory_plan.parse_params(params_text)
    estimate = None
    if settings is not None and src_db.is_file():
        try:
            estimate = memory_plan.estimate_index(settings, src_db)
        except Exception:  # noqa: BLE001  # isolation point: estimator is advisory; unexpected failure must not block search
            estimate = None
    java = str(ctx.get("launcher") or "java")
    wrapper, missing = _split_support(ctx, java, dry_run=dry_run)
    plan = memory_plan.plan_from_elastic_heap(
        base_gb, max_gb, estimate, split_available=wrapper is not None, split_missing=missing,
    )
    if not plan.feasible:
        raise ParamRefused(f"msfragger-closed cannot run on this machine: {plan.message}")
    if plan.slices > 1:
        assert wrapper is not None
        python, script, java_arg = wrapper
        params_text = _force_calibrate_zero(params_text)
        params_file = script_io.write_bytes_beneath(
            output_dir, "fragger.params", params_text.encode("utf-8"), mkdir_parents=False,
        )
        argv = [
            python, script, str(plan.slices), f"{java_arg} -Xmx{plan.heap_gb}G -jar",
            jar_path, str(params_file), *[str(p) for p in all_inputs],
        ]
        return argv, params_text
    argv = [java, f"-Xmx{plan.heap_gb}G", "-jar", jar_path, str(params_file), *[str(p) for p in all_inputs]]
    return argv, params_text


def main(cli_args: list[str] | None = None) -> int:
    """Entrypoint supporting ``--context <json>`` and optional ``--dry-run <json>``."""
    parser = argparse.ArgumentParser(description="MSFragger closed-search wrapper script")
    parser.add_argument("--context", required=True)
    parser.add_argument("--dry-run", dest="dry_run", default=None)
    ns = parser.parse_args(cli_args)

    try:
        ctx = json.loads(Path(ns.context).read_text(encoding="utf-8"))
        inner_argv, params_text = build_plan(ctx, dry_run=bool(ns.dry_run))
    except WrapperError as exc:
        err_type = getattr(exc, "error_type", None)
        if err_type is None:
            print(str(exc), file=sys.stderr)
            return 1
        print(json.dumps({"error": {"type": err_type, "message": str(exc)}}, ensure_ascii=False), file=sys.stderr)
        return 2
    except (ValueError, TypeError, OSError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if ns.dry_run:
        payload = {"kind": "list", "inner_argv": inner_argv, "files": {"fragger.params": params_text}}
        dry_p = Path(ns.dry_run)
        script_io.write_text_beneath(dry_p.parent, dry_p.name, json.dumps(payload, ensure_ascii=False))
        return 0

    return subprocess.run(inner_argv, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
