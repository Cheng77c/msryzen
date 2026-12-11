"""Helper utilities and typed exceptions for ms-parameter-diagnosis CLI."""
from __future__ import annotations

import json
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

_SKILLS_ROOT = str(Path(__file__).resolve().parents[2])
if _SKILLS_ROOT not in sys.path:
    sys.path.insert(0, _SKILLS_ROOT)

from _scriptkit.envelope import OutPathError, resolve_out_dir

DEFAULT_OUT_DIR = str(Path(tempfile.gettempdir()) / "ms-parameter-diagnosis")

_NUMERIC_METHOD_KEYS = frozenset({
    "ms1_resolution",
    "ms2_resolution",
    "ms1_max_it_ms",
    "ms2_max_it_ms",
    "isolation_width_mz",
    "hcd_nce",
    "dynamic_exclusion_s",
    "microscans_ms2",
})

AXIS_MECHANISMS: dict[str, str] = {
    "ion_accumulation": (
        "When ion injection hits Max IT before reaching the AGC target, low ion packet "
        "statistics limit fragment signal-to-noise; overly long Max IT conversely inflates cycle time."
    ),
    "isolation_window": (
        "Quadrupole isolation width balances isotopic envelope completeness against co-isolation "
        "of neighboring precursors that dilute fragment purity (PIF)."
    ),
    "fragmentation_energy": (
        "Dissociation energy controls backbone cleavage efficiency: insufficient activation leaves "
        "unfragmented precursor, whereas excessive energy drives secondary fragmentation of sequence ions."
    ),
    "resolution_and_calibration": (
        "Effective resolving power must separate adjacent isotopic peaks at target charge states, "
        "while calibration drift or monoisotopic offset shifts precursor mass matching."
    ),
    "dynamic_exclusion_and_sampling": (
        "Dynamic exclusion duration relative to chromatographic peak width and MS1 cycle time governs "
        "the balance between redundant resampling of abundant peaks and depth across co-eluting features."
    ),
}

AXIS_EVIDENCE: dict[str, tuple[str, ...]] = {
    "ion_accumulation": (
        "ms1_iit_ms_quantiles",
        "ms2_iit_ms_quantiles",
        "effective_ms2_max_it_ms",
        "ms2_ceiling_hit_rate",
        "ceiling_id_rate",
        "non_ceiling_id_rate",
    ),
    "isolation_window": (
        "isolation_width_mz_quantiles",
        "pif_median",
        "low_pif_fraction",
        "clipped_envelope_fraction",
        "multi_feature_spectrum_ratio",
    ),
    "fragmentation_energy": (
        "activation_methods",
        "collision_energy_quantiles",
        "residual_precursor_ratio_median",
        "high_residual_fraction",
        "low_to_high_mz_ratio_quantiles",
        "fragment_count_quantiles",
    ),
    "resolution_and_calibration": (
        "ms1_resolution_median",
        "ms2_resolution_median",
        "effective_ms2_resolution_at_mz800",
        "deconv_coverage",
        "isotope_error_fraction",
        "mass_error_ppm_median",
    ),
    "dynamic_exclusion_and_sampling": (
        "cycle_time_s_quantiles",
        "feature_elution_span_s_median",
        "ms1_to_ms2_apex_offset_s_quantiles",
        "oversampling_ratio",
        "untargeted_high_intensity_feature_ratio",
    ),
}


class DiagError(Exception):
    """Structured error mapped by main() to emit_error()."""

    def __init__(
        self,
        error_code: str,
        message: str,
        next_step: str,
        *,
        field: str | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.next_step = next_step
        self.field = field


class MzmlNotFoundError(DiagError):
    """Input mzML file was not found."""


class MzmlUnreadableError(DiagError):
    """Input mzML file could not be parsed."""


class NoMs2ScansError(DiagError):
    """Input mzML file contains zero MS2 scans."""


class MethodJsonInvalidError(DiagError):
    """Declared method JSON file or inline JSON is invalid."""


class ResultTableUnreadableError(DiagError):
    """Explicit downstream result table is missing or unreadable."""


class OutPathOutsideWorkspaceError(DiagError):
    """Requested output directory lies outside the workspace and /tmp."""


class OutputPathConflictError(DiagError):
    """An output report path resolves to an input file."""


def enrich_axes_with_mechanisms(axes_out: dict[str, dict[str, Any]]) -> None:
    """Attach a concise mechanism string and metric-key evidence list to each axis."""
    for name, axis in axes_out.items():
        metrics = axis.get("metrics") or {}
        axis["mechanism"] = AXIS_MECHANISMS.get(name, axis.get("summary", ""))
        axis["evidence"] = [k for k in AXIS_EVIDENCE.get(name, ()) if k in metrics]


def _parse_json_object(raw_text: str, field_name: str, source_label: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise MethodJsonInvalidError(
            "METHOD_JSON_INVALID",
            f"Invalid JSON in {source_label}: {exc}",
            f"Pass a valid JSON object via --{field_name.replace('_', '-')}.",
            field=field_name,
        ) from exc
    if not isinstance(parsed, dict):
        raise MethodJsonInvalidError(
            "METHOD_JSON_INVALID",
            f"Expected JSON object for {source_label}, got {type(parsed).__name__}.",
            f"Pass a JSON object (key-value mapping) via --{field_name.replace('_', '-')}.",
            field=field_name,
        )
    return parsed


def parse_method_args(method_json: str | None, method_inline: str | None) -> dict[str, Any] | None:
    """Load and validate declared method parameters from --method-json and/or --method."""
    params: dict[str, Any] | None = None
    if method_json is not None:
        try:
            raw_file = Path(method_json).read_text(encoding="utf-8")
        except OSError as exc:
            raise MethodJsonInvalidError(
                "METHOD_JSON_INVALID",
                f"Cannot read --method-json file {method_json}: {exc}",
                "Pass a readable JSON file path to --method-json.",
                field="method_json",
            ) from exc
        params = _parse_json_object(raw_file, "method_json", f"--method-json ({method_json})")
    if method_inline is not None:
        inline_obj = _parse_json_object(method_inline, "method", "--method")
        params = {**(params or {}), **inline_obj}
    if params is not None:
        for key in _NUMERIC_METHOD_KEYS:
            val = params.get(key)
            if val is None:
                continue
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise MethodJsonInvalidError(
                    "METHOD_JSON_INVALID",
                    f"Method parameter {key!r} must be numeric, got {val!r}.",
                    f"Provide a numeric value for {key} or omit it.",
                    field=key,
                )
    return params


def resolve_and_validate_out_dir(
    raw_out_dir: str,
    workspace: Path,
    inputs: list[str | Path],
) -> Path:
    """Resolve --out-dir via _scriptkit containment rules and block input overwrites."""
    try:
        out_dir = resolve_out_dir(raw_out_dir, workspace=workspace)
    except OutPathError as exc:
        raise OutPathOutsideWorkspaceError(
            "OUT_PATH_OUTSIDE_WORKSPACE",
            str(exc),
            "Pass --out-dir inside the workspace or /tmp.",
            field="out_dir",
        ) from exc
    check_output_conflicts(out_dir, inputs)
    return out_dir


def _paths_collide(output: Path, input_path: Path) -> bool:
    if output.resolve() == input_path.resolve():
        return True
    try:
        return output.samefile(input_path)
    except OSError:
        return False


def check_output_conflicts(out_dir: Path, inputs: list[str | Path]) -> None:
    """Reject output directories where fixed report filenames collide with input files."""
    for name in ("ms_diagnosis.json", "ms_diagnosis_report.md", "ms_diagnosis_report.html"):
        output = out_dir / name
        for input_path in map(Path, inputs):
            if _paths_collide(output, input_path):
                raise OutputPathConflictError(
                    "OUTPUT_PATH_CONFLICT",
                    f"Report path matches an input file: {input_path}",
                    "Choose a separate --out-dir that does not contain input files.",
                    field="out_dir",
                )


_MS2_FEAT_COL_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"Scans", "Scan", "Spectrum_ID"}),
    frozenset({
        "Fraction_feature_ID",
        "Feature_ID",
        "Fraction_feature_apex_time",
        "Fraction_feature_time_apex",
        "Apex_time",
        "Precursor_neutral_monoisotopic_mass",
        "Mass",
    }),
)
_MS1_FEAT_COL_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({
        "Min_time", "Max_time", "Time_start", "Time_end",
        "Apex_time", "Time_apex", "rtStart", "rtEnd", "rtApex",
    }),
    frozenset({"Feature_ID", "FeatureID", "Mass", "Monoisotopic_mass", "Intensity", "Apex_intensity"}),
)


def _check_readable_text_table(path: Path, label: str) -> str:
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ResultTableUnreadableError(
            "RESULT_TABLE_UNREADABLE",
            f"Cannot read explicit {label} table {path}: {exc}",
            f"Provide a valid UTF-8 file for --{label.replace('_', '-')}.",
            field=label,
        ) from exc
    if not content.strip():
        raise ResultTableUnreadableError(
            "RESULT_TABLE_UNREADABLE",
            f"Explicit {label} table is empty: {path}",
            f"Provide a non-empty file for --{label.replace('_', '-')}.",
            field=label,
        )
    return content


def _validate_explicit_msalign(path: Path, info: dict[str, Any], content: str) -> None:
    has_markers = "BEGIN IONS" in content and "END IONS" in content
    if not has_markers or (not info.get("by_scan") and not info.get("by_spec_id")):
        raise ResultTableUnreadableError(
            "RESULT_TABLE_UNREADABLE",
            f"Explicit msalign file contains no valid BEGIN IONS/END IONS scan blocks: {path}",
            "Provide a valid *_ms2.msalign file to --msalign.",
            field="msalign",
        )


def _validate_explicit_tsv_columns(
    path: Path,
    label: str,
    content: str,
    required_groups: tuple[frozenset[str], ...],
) -> None:
    first_line = next((ln for ln in content.splitlines() if ln.strip()), "")
    cols = set(first_line.split("\t"))
    if any(not (cols & group) for group in required_groups):
        raise ResultTableUnreadableError(
            "RESULT_TABLE_UNREADABLE",
            f"Explicit {label} table lacks required columns: {path}",
            f"Provide a valid {label} TSV to --{label.replace('_', '-')}.",
            field=label,
        )


def _load_explicit_table(
    loader: Callable[[], Any],
    label: str,
    path: Path,
) -> Any:
    content = _check_readable_text_table(path, label)
    if label == "ms2_feature":
        _validate_explicit_tsv_columns(path, label, content, _MS2_FEAT_COL_GROUPS)
    elif label == "ms1_feature":
        _validate_explicit_tsv_columns(path, label, content, _MS1_FEAT_COL_GROUPS)
    try:
        parsed = loader()
    except (ValueError, OSError, UnicodeDecodeError) as exc:
        msg = (
            f"无法计算鉴定率：{path}：{exc}"
            if label in ("prsm_tsv", "psm_tsv")
            else f"Failed to parse {label}: {exc}"
        )
        raise ResultTableUnreadableError(
            "RESULT_TABLE_UNREADABLE",
            msg,
            f"Pass a valid readable file for --{label.replace('_', '-')}.",
            field=label,
        ) from exc
    if label == "msalign":
        _validate_explicit_msalign(path, parsed, content)
    return parsed


def load_downstream_tables(
    paths: dict[str, Path | None],
    explicit_flags: dict[str, bool],
    mzml_max_rt_s: float,
    fdr_cutoff: float,
    parsers: dict[str, Callable[..., Any]],
) -> tuple[Any, Any, list[dict[str, Any]], Any, Any, str | None]:
    """Parse downstream tables; fail on bad explicit tables, warn only on auto-discovered IDs."""
    msalign_info = (
        _load_explicit_table(lambda: parsers["msalign"](paths["msalign"]), "msalign", paths["msalign"])
        if explicit_flags["msalign"] and paths["msalign"]
        else (parsers["msalign"](paths["msalign"]) if paths["msalign"] else None)
    )
    ms2_feat_info = (
        _load_explicit_table(
            lambda: parsers["ms2_feature"](paths["ms2_feature"], mzml_max_rt_s),
            "ms2_feature",
            paths["ms2_feature"],
        )
        if explicit_flags["ms2_feature"] and paths["ms2_feature"]
        else (parsers["ms2_feature"](paths["ms2_feature"], mzml_max_rt_s) if paths["ms2_feature"] else None)
    )
    ms1_features = (
        _load_explicit_table(
            lambda: parsers["ms1_feature"](paths["ms1_feature"], mzml_max_rt_s),
            "ms1_feature",
            paths["ms1_feature"],
        )
        if explicit_flags["ms1_feature"] and paths["ms1_feature"]
        else (parsers["ms1_feature"](paths["ms1_feature"], mzml_max_rt_s) if paths["ms1_feature"] else [])
    )
    if explicit_flags["proteoform_tsv"] and paths["proteoform_tsv"]:
        _check_readable_text_table(paths["proteoform_tsv"], "proteoform_tsv")

    prsm_info, bu_psm_by_scan, id_error = _load_identification_table(
        paths["prsm_tsv"],
        paths["psm_tsv"],
        explicit_flags["prsm_tsv"],
        explicit_flags["psm_tsv"],
        fdr_cutoff,
        parsers,
    )
    return msalign_info, ms2_feat_info, ms1_features, prsm_info, bu_psm_by_scan, id_error


def _load_identification_table(
    p_prsm: Path | None,
    p_psm: Path | None,
    explicit_prsm: bool,
    explicit_psm: bool,
    fdr_cutoff: float,
    parsers: dict[str, Callable[..., Any]],
) -> tuple[Any, Any, str | None]:
    if p_prsm:
        if explicit_prsm:
            return _load_explicit_table(
                lambda: parsers["prsm_tsv"](p_prsm, default_fdr=fdr_cutoff),
                "prsm_tsv",
                p_prsm,
            ), None, None
        try:
            return parsers["prsm_tsv"](p_prsm, default_fdr=fdr_cutoff), None, None
        except ValueError as exc:
            return None, None, f"无法计算鉴定率：{p_prsm}：{exc}"
    if p_psm:
        if explicit_psm:
            return None, _load_explicit_table(
                lambda: parsers["psm_tsv"](p_psm, fdr_cutoff=fdr_cutoff),
                "psm_tsv",
                p_psm,
            ), None
        try:
            return None, parsers["psm_tsv"](p_psm, fdr_cutoff=fdr_cutoff), None
        except ValueError as exc:
            return None, None, f"无法计算鉴定率：{p_psm}：{exc}"
    return None, None, None


def write_diagnosis_outputs(
    out_dir: Path,
    payload: dict[str, Any],
    *,
    write_html: bool = True,
    render_md_fn: Callable[[dict[str, Any]], str],
    render_html_fn: Callable[[dict[str, Any]], str],
) -> dict[str, Any]:
    """Write JSON/Markdown reports and optional HTML report, returning emit_ok data."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "ms_diagnosis.json"
    md_path = out_dir / "ms_diagnosis_report.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_md_fn(payload), encoding="utf-8")

    html_out: str | None = None
    if write_html:
        html_path = out_dir / "ms_diagnosis_report.html"
        html_path.write_text(render_html_fn(payload), encoding="utf-8")
        html_out = str(html_path)

    counts = payload["cohorts"]["counts"]
    return {
        "out_dir": str(out_dir),
        "json_report": str(json_path),
        "markdown_report": str(md_path),
        "html_report": html_out,
        "workflow_mode": payload["workflow_mode"],
        "cohorts_counts": counts,
        "id_rate": payload["cohorts"]["rates"].get("id_rate"),
        "axes_status": {k: v["status"] for k, v in payload["axes"].items()},
    }
