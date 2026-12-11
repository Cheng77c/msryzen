"""RunConfig + ResourceBudget for Auto-Sweep Runner.

See docs/superpowers/specs/2026-05-17-auto-sweep-runner-design.md (removed in X-TIDY1; see git history) §3.1, §3.3.
"""
from __future__ import annotations

import json
import logging
import os
import stat
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import yaml

from topdown_agent.config import settings
from topdown_agent.path_bounds import check_ident, is_within, is_within_nofollow, str_within
from topdown_agent.runtime import run_io
from topdown_agent.service import beneath_io, toolsandbox_host
from topdown_agent.service.sandbox import THREAD_WORKSPACE_SHARED, thread_workspace_root
from topdown_agent.workspace import layout

from .goal_dsl import Goal, parse_goal
from .objective import DEFAULT_OBJECTIVE
from .ptm_evidence import MIN_OCCURRENCES, resolve_min_occurrences
from .tool_roles import (
    CONVERTER_TOOL,
    DECONV_LABEL,
    DECONV_TOOL,
    MODES,
    PIPELINE_TOOLS,
    SEARCH_TOOL,
    TUNED_TOOLS,
    disabled_pipeline_tools,
)

logger = logging.getLogger(__name__)


NotificationChannelType = Literal["file", "slack"]

#: What a sweep tunes: search-only on a given msalign, deconvolution-only with
#: search held at fixed parameters as the scorer, or joint tuning of both.
#: Deconvolution-only and joint start from a raw mzML and deconvolute it.
SweepMode = str


_RAW_SPECTRUM_SUFFIXES: tuple[str, ...] = (".raw", ".d", ".wiff")


class ConfigInputError(ValueError):
    """Input validation error carrying a stable tool error code."""

    def __init__(self, message: str, error_code: str, field: str | None = None) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.field = field


def _input_error(message: str, *, fasta: bool) -> ValueError:
    if fasta:
        return ConfigInputError(message, "FASTA_PATH_NOT_FASTA", field="fasta_path")
    return ValueError(message)


def _spectrum_format_error(field: str, suffix: str, message: str) -> ConfigInputError:
    return ConfigInputError(
        message,
        "INPUT_NEEDS_CONVERSION" if suffix in _RAW_SPECTRUM_SUFFIXES else "INVALID_ARGUMENT",
        field=field,
    )


@dataclass(frozen=True, slots=True)
class InputReadScope:
    """Host read boundary context for sweep config input paths."""

    workspace_root: Path | None
    output_root: Path | None = None
    registered_roots: tuple[str, ...] | None = None
    registered_workspaces: frozenset[str] = frozenset()
    require_existing_scope: bool = False


_INPUT_READ_SCOPE: ContextVar[InputReadScope | None] = ContextVar("exp_config_input_read_scope", default=None)
_UNSET = object()


@contextmanager
def input_read_scope(
    workspace_root: Path | str | None = None,
    *,
    output_root: Path | str | None = None,
    registered_roots: Iterable[str | Path] | None = None,
    registered_workspaces: Iterable[str | Path] = (),
    require_existing_scope: bool = False,
) -> Iterator[None]:
    """Bind host read validation bounds for RunConfig parsing and input verification."""
    ws_p = Path(os.path.abspath(os.fspath(workspace_root))) if workspace_root is not None else None
    out_p = Path(os.path.abspath(os.fspath(output_root))) if output_root is not None else None
    reg_r = tuple(os.path.realpath(os.fspath(r)) for r in registered_roots) if registered_roots is not None else None
    reg_w = frozenset(os.path.realpath(os.fspath(w)) for w in registered_workspaces)
    tok = _INPUT_READ_SCOPE.set(InputReadScope(ws_p, out_p, reg_r, reg_w, require_existing_scope))
    try:
        yield
    finally:
        _INPUT_READ_SCOPE.reset(tok)


@contextmanager
def bind_fact_registered_roots(registered_roots: Iterable[str | Path] | None) -> Iterator[None]:
    """Override active fact-read policy registered_roots when sourced from an explicit DB."""
    if registered_roots is None or (scope := toolsandbox_host._FACT_READ_SCOPE.get()) is None:
        yield
        return
    norm_roots = tuple(dict.fromkeys(os.path.realpath(os.fspath(r)) for r in registered_roots))
    tok = toolsandbox_host._FACT_READ_SCOPE.set(
        replace(scope, policy=replace(scope.policy, registered_roots=norm_roots)),
    )
    try:
        yield
    finally:
        toolsandbox_host._FACT_READ_SCOPE.reset(tok)


def _ws_from_msryzen(path: Path) -> Path | None:
    for p in (path, *path.parents):
        if p.name == layout.PRODUCT_DIR and p.parent != p:
            return p.parent
    return None


def _is_msryzen_run_config(path: Path) -> bool:
    abs_p = Path(os.path.abspath(os.fspath(path)))
    ws = _ws_from_msryzen(abs_p)
    return ws is not None and abs_p.parent.parent == ws / layout.PRODUCT_RUNS_DIR


def _infer_workspace_for_path(path: Path) -> Path | None:
    abs_p = Path(os.path.abspath(os.fspath(path)))
    if (ws := _ws_from_msryzen(abs_p)) is not None:
        return ws
    if (raw_ws := settings.studio_workspace()):
        ws_abs = os.path.abspath(raw_ws)
        if str_within(ws_abs, str(abs_p)):
            return Path(ws_abs)
    if settings.has_thread_workspace_root() and (raw_twr := thread_workspace_root()):
        twr_abs = os.path.abspath(raw_twr)
        if str_within(twr_abs, str(abs_p)) and str(abs_p) != twr_abs:
            first = abs_p.relative_to(twr_abs).parts[0]
            if first not in THREAD_WORKSPACE_SHARED:
                return Path(twr_abs) / first
    return None


class ScopedInputRefused(toolsandbox_host.ProgramLocationRefused, ValueError):
    """Host read boundary violation matching both ProgramLocationRefused and ValueError."""


def _check_host_read_path(
    raw_s: str, policy: toolsandbox_host.HostPathPolicy, eff_out: Path | None,
) -> None:
    try:
        toolsandbox_host.validate_host_read_path(raw_s, policy, output_root=eff_out)
    except toolsandbox_host.ProgramLocationRefused as exc:
        raise ScopedInputRefused(str(exc)) from exc


def validate_input_read_path(raw_path: Path | str, *, field: str = "input") -> Path:
    """Validate a config input path against active host_read_scope and workspace bounds."""
    raw_s = os.fspath(raw_path)
    if not raw_s or "\x00" in raw_s:
        raise ScopedInputRefused(f"{field} refused: invalid path")
    abs_p = os.path.abspath(raw_s)
    scope = _INPUT_READ_SCOPE.get() or InputReadScope(_infer_workspace_for_path(Path(abs_p)))
    bounded = (scope.workspace_root is not None or scope.output_root is not None
               or bool(scope.registered_workspaces) or scope.require_existing_scope)
    if ".." in Path(raw_s).parts:
        raise ScopedInputRefused(f"{field} refused: '..' segment not allowed")
    if not os.path.isabs(raw_s):
        if bounded:
            raise ScopedInputRefused(f"{field} refused: path must be absolute")
        return Path(raw_s)
    ws_real = os.path.realpath(scope.workspace_root) if scope.workspace_root is not None else None
    real_p = os.path.realpath(raw_s)
    if any((str_within(w, abs_p) or str_within(w, real_p))
           and (ws_real is None or not str_within(w, ws_real))
           for w in scope.registered_workspaces):
        raise ScopedInputRefused(f"{field} refused: crosses another workspace")
    eff_out = scope.output_root if (os.path.lexists(raw_s) or scope.require_existing_scope) else None
    policy = toolsandbox_host.build_host_policy(
        scope.workspace_root, output_root=eff_out, registered_roots=scope.registered_roots,
    )
    _check_host_read_path(raw_s, policy, eff_out)
    return Path(raw_s)


def _read_fasta_header(path: Path) -> None:
    with toolsandbox_host.open_host_fact_file(path, mode="rb", input_only=True) as handle:
        while chunk := handle.read(65536):
            if not (first := chunk.lstrip(b" \t\r\n\v\f")):
                continue
            if first[:1] != b">":
                raise _input_error(f"FASTA input must start with a '>' header: {path}", fasta=True)
            return
    raise _input_error(f"FASTA input must contain a '>' header: {path}", fasta=True)


def _stat_and_read_input(path: Path, *, fasta: bool) -> None:
    label = "FASTA" if fasta else "Spectrum"
    st = toolsandbox_host.stat_host_fact_file(path, input_only=True)
    if not stat.S_ISREG(st.st_mode) or st.st_size == 0:
        raise _input_error(f"{label} input must be an existing non-empty regular file: {path}", fasta=fasta)
    if fasta:
        _read_fasta_header(path)


def validate_input_file(path: Path, *, fasta: bool = False) -> None:
    """Validate a real input before launching a runner."""
    label = "FASTA" if fasta else "Spectrum"
    active = _INPUT_READ_SCOPE.get()
    scope = active if active is not None else InputReadScope(_infer_workspace_for_path(path))
    try:
        with (nullcontext() if active is not None else
              toolsandbox_host.host_read_scope(scope.output_root, scope.workspace_root)):
            validate_input_read_path(path, field="fasta_path" if fasta else "input")
            _stat_and_read_input(path, fasta=fasta)
    except toolsandbox_host.ProgramLocationRefused as exc:
        raise ScopedInputRefused(str(exc)) from exc
    except OSError as exc:
        raise _input_error(f"Cannot read {label} input {path}: {exc}", fasta=fasta) from exc


def _resolve_v2_fields(data: dict[str, Any]) -> tuple[
    str | None,
    Literal["v1", "v2"] | None,
    str,
    dict[str, Any] | None,
    str | None,
    list[dict[str, Any]] | None,
]:
    from topdown_agent.runtime.search_harness.custom_phases import resolve_v2_scenario_fields

    return resolve_v2_scenario_fields(data)


def _validate_v2_confined_path(raw_path: Path | str, *, field: str = "input") -> Path:
    checked = validate_input_read_path(raw_path, field=field)
    scope = _INPUT_READ_SCOPE.get()
    if scope is not None and (scope.workspace_root is not None or scope.output_root is not None):
        allowed = [r for r in (scope.workspace_root, scope.output_root) if r is not None]
        if scope.registered_roots:
            allowed.extend(Path(r) for r in scope.registered_roots)
        raw_s = os.fspath(checked)
        if not any(is_within_nofollow(root, raw_s) and is_within(root, raw_s) for root in allowed):
            raise ScopedInputRefused(f"{field} refused: path escapes workspace ({raw_s})")
    return checked


def _parse_variant_table_path(raw: Any) -> Path | None:
    if raw is None or raw == "":
        return None
    return _validate_v2_confined_path(raw, field="variant_table_path")


def _validate_v1_submission(mode: str, fixed: dict[str, Any]) -> dict[str, dict[str, Any]]:
    from topdown_agent.service import tool_settings

    from .search_space import validate_fixed

    scope = _INPUT_READ_SCOPE.get()
    ws = scope.workspace_root if scope is not None else None
    if blocked := disabled_pipeline_tools(PIPELINE_TOOLS[mode], workspace=ws):
        tid, spec = blocked[0]
        msg = (
            tool_settings.disabled_message(spec)
            if spec is not None
            else f"Required AutoSearch tool {tid!r} is not available in the active registry"
        )
        raise ValueError(msg)
    return validate_fixed(fixed, PIPELINE_TOOLS[mode])


def _validate_input_formats(mode: str, data: dict[str, Any], fasta: Path, *, harness: str | None = None) -> None:
    fasta = validate_input_read_path(data["fasta_path"], field="fasta_path")
    for key in ("mzml_path", "dataset_path", "feature_path"):
        if data.get(key):
            checked = validate_input_read_path(data[key], field=key)
            if key in ("mzml_path", "dataset_path") and (
                os.path.normcase(os.path.realpath(fasta)) == os.path.normcase(os.path.realpath(checked))
            ):
                raise ValueError(f"FASTA and {key} cannot refer to the same path")
    if mode in (DECONV_TOOL, "joint"):
        mzml_suffix = Path(data["mzml_path"]).suffix.lower()
        if mzml_suffix not in (".mzml", ".mzxml"):
            raise _spectrum_format_error(
                "mzml_path",
                mzml_suffix,
                f"Spectrum input must be .mzML or .mzXML; convert raw files with the {CONVERTER_TOOL} workflow "
                "to .mzML and confirm its output before starting AutoSearch",
            )
    if mode == SEARCH_TOOL:
        ds_suffix = Path(data["dataset_path"]).suffix.lower()
        allowed_ds = (".msalign", ".pbf", ".mzml", ".mzxml") if harness == "v2" else (".msalign",)
        if ds_suffix not in allowed_ds:
            raise _spectrum_format_error("dataset_path", ds_suffix, f"mode={SEARCH_TOOL} requires a .msalign dataset")
    if fasta.suffix.lower() not in (".fasta", ".fa", ".fas", ".faa"):
        raise ConfigInputError(
            "FASTA input must have a .fasta, .fa, .fas or .faa suffix",
            "FASTA_PATH_NOT_FASTA",
            field="fasta_path",
        )
    if os.path.lexists(fasta):
        validate_input_file(fasta, fasta=True)


def _stat_regular_input(key: str, path: Path) -> None:
    try:
        st = toolsandbox_host.stat_host_fact_file(path, input_only=True)
    except toolsandbox_host.ProgramLocationRefused as exc:
        raise ScopedInputRefused(str(exc)) from exc
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"{key} must be a regular file: {path}")


def validate_config_inputs(cfg: RunConfig) -> None:
    """Validate all configured input paths under the active host read scope."""
    paths = (
        ("fasta_path", cfg.fasta_path),
        ("dataset_path", cfg.dataset_path),
        ("mzml_path", cfg.mzml_path),
        ("feature_path", cfg.feature_path),
        ("variant_table_path", cfg.variant_table_path),
    )
    for key, p in paths:
        if p is None:
            continue
        if key == "variant_table_path":
            _parse_variant_table_path(p)
        else:
            validate_input_read_path(p, field=key)
        if not os.path.lexists(p):
            continue
        if key == "fasta_path":
            validate_input_file(p, fasta=True)
        else:
            _stat_regular_input(key, p)


def _refuse_resume(msg: str) -> None:
    logger.warning("refusing resume: %s", msg)
    raise ValueError(msg)


def _parse_stored_config_json(raw_config_json: object) -> dict[str, Any] | None:
    if not raw_config_json:
        return None
    if isinstance(raw_config_json, str):
        try:
            parsed = json.loads(raw_config_json)
        except ValueError as exc:
            raise ValueError("stored run config_json is invalid JSON") from exc
    elif isinstance(raw_config_json, dict):
        parsed = raw_config_json
    else:
        return None
    return parsed if isinstance(parsed, dict) and "fasta_path" in parsed else None


def _norm_compare_path(raw: object) -> str:
    s = str(raw or "").strip()
    return os.path.normcase(os.path.realpath(os.path.normpath(s))) if s else ""


def _parse_ptm_min_occurrences(raw: object) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or (isinstance(raw, float) and not raw.is_integer()):
        raise ValueError(f"ptm_min_occurrences must be an integer >= 1, got {raw!r}")
    if not isinstance(raw, (int, float, str)):
        raise ValueError(f"ptm_min_occurrences must be an integer >= 1, got {raw!r}")
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"ptm_min_occurrences must be an integer >= 1, got {raw!r}") from exc
    return resolve_min_occurrences(val)


def _effective_ptm_min_occurrences(raw: object) -> int:
    parsed = _parse_ptm_min_occurrences(raw)
    return MIN_OCCURRENCES if parsed is None else parsed


def verify_resume_config_json(cfg: RunConfig, raw_config_json: object) -> None:
    """Verify workspace config.yaml identity and path fields match stored DB config_json on resume."""
    if (stored := _parse_stored_config_json(raw_config_json)) is None:
        return
    if stored.get("run_id") and str(stored["run_id"]) != cfg.run_id:
        _refuse_resume(f"config.yaml run_id {cfg.run_id!r} disagrees with DB run_id {stored['run_id']!r}")
    if stored.get("thread_id") and cfg.thread_id is not None and str(stored["thread_id"]) != cfg.thread_id:
        _refuse_resume(f"config.yaml thread_id {cfg.thread_id!r} disagrees with DB thread_id {stored['thread_id']!r}")
    for key in ("fasta_path", "dataset_path", "mzml_path", "feature_path", "variant_table_path"):
        if _norm_compare_path(stored.get(key)) != _norm_compare_path(getattr(cfg, key)):
            _refuse_resume(f"config.yaml {key} disagrees with DB config_json")
    if infer_mode(stored) != cfg.mode:
        _refuse_resume("config.yaml mode disagrees with DB config_json")
    if (stored.get("split_salt") or None) != (cfg.split_salt or None):
        _refuse_resume("config.yaml split_salt disagrees with DB config_json")
    if _effective_ptm_min_occurrences(stored.get("ptm_min_occurrences")) != cfg.effective_ptm_min_occurrences:
        _refuse_resume("config.yaml ptm_min_occurrences disagrees with DB config_json")
    s_prog, s_harness, s_obj, s_pipe, s_tpl, s_phases = _resolve_v2_fields(stored)
    if (s_prog, s_harness, s_obj, s_pipe, s_tpl, s_phases) != (
        cfg.program_name, cfg.harness, cfg.objective, cfg.pipeline, cfg.template, cfg.phases,
    ):
        _refuse_resume(
            "config.yaml program_name, harness, pipeline, template, phases, or objective "
            "disagrees with DB config_json"
        )


def verify_resume_record(
    cfg: RunConfig, run_id: str, row: dict[str, Any], outputs: Path, *, explicit_run_id: object = _UNSET,
) -> RunConfig:
    """Validate resumed run identity, outputs alignment, and DB config_json before state changes."""
    if row.get("outputs_dir") and os.path.realpath(outputs) != os.path.realpath(row["outputs_dir"]):
        _refuse_resume(f"outputs {outputs} disagrees with recorded outputs_dir")
    has_explicit_id = explicit_run_id is _UNSET or (explicit_run_id is not None and explicit_run_id != "")
    if has_explicit_id:
        if cfg.run_id != run_id:
            _refuse_resume(f"config.yaml run_id {cfg.run_id!r} != {run_id!r}")
    elif cfg.run_id != run_id:
        cfg = replace(cfg, run_id=run_id)
    if rec_thread := row.get("thread_id"):
        if cfg.thread_id is not None and cfg.thread_id != rec_thread:
            _refuse_resume(f"config.yaml thread_id {cfg.thread_id!r} != {rec_thread!r}")
        cfg = replace(cfg, thread_id=rec_thread)
    verify_resume_config_json(cfg, row.get("config_json"))
    return cfg


def config_in_workspace(config_path: Path | str, ws: Path | None) -> bool:
    """Return whether *config_path* lies inside *ws* or any ``.msryzen`` subtree."""
    cfg_abs = os.path.abspath(os.fspath(config_path))
    if _ws_from_msryzen(Path(cfg_abs)) is not None:
        return True
    if ws is None:
        return False
    return str_within(os.path.realpath(ws), os.path.realpath(cfg_abs)) or str_within(os.path.abspath(str(ws)), cfg_abs)


def scope_ws_for_run(ws: Path | None, anchor: Path | None) -> Path | None:
    """Pick lexical anchor matching *ws* when aligned so symlinked workspace roots open cleanly."""
    if ws is None:
        return None
    return anchor if anchor is not None and os.path.realpath(anchor) == os.path.realpath(ws) else ws


Validation = Literal["holdout", "none"]

#: Tuning a sample that carries few identifications selects on noise: the
#: autosearch v2 benchmark lost 9.5% held out on samples with ~4 IDs while
#: gaining on samples with ~34. Measured on the selection split, so the holdout
#: default is half the full-data threshold that benchmark used (20).
DEFAULT_DEPTH_GATE: dict[str, int] = {"holdout": 10, "none": 20}

#: Default wall-clock cap for a single search trial (seconds). Full-data
#: searches (`validation="none"`) against ~20k-protein Human Swiss-Prot with
#: `num_shift=2` (`max_shift=2000`) exceed 1800 s.
TOPPIC_TIMEOUT_SECONDS: int = 2 * 3600


def infer_mode(data: dict[str, Any]) -> str:
    """Explicit `mode` wins. Without one, a config that names an msalign keeps
    search-only behaviour (deconvolution never runs even when an mzML was also
    given), and an mzML alone means joint tuning."""
    mode = data.get("mode")
    if mode:
        return str(mode)
    if data.get("dataset_path"):
        return SEARCH_TOOL
    if data.get("mzml_path"):
        return "joint"
    return SEARCH_TOOL


@dataclass(frozen=True, slots=True)
class NotificationChannel:
    type: NotificationChannelType
    # For "slack": webhook_url required. For "file": no extra config (path derived from run_id).
    webhook_url: str | None = None


@dataclass(slots=True)
class ResourceBudget:
    """Mutable container — runner increments used_* during execution."""
    max_cpu_hours: float
    max_wall_clock_hours: float
    max_disk_gb: float
    used_cpu_hours: float = 0.0
    used_wall_clock_hours: float = 0.0
    used_disk_gb: float = 0.0

    @property
    def cpu_used_pct(self) -> float:
        return 0.0 if self.max_cpu_hours == 0 else min(1.0, self.used_cpu_hours / self.max_cpu_hours)

    @property
    def wall_used_pct(self) -> float:
        return (
            0.0 if self.max_wall_clock_hours == 0
            else min(1.0, self.used_wall_clock_hours / self.max_wall_clock_hours)
        )

    @property
    def any_hard_wall_hit(self) -> bool:
        """Either CPU-hours or wall-clock hours used up ends the exploration."""
        return (self.used_cpu_hours >= self.max_cpu_hours
                or self.used_wall_clock_hours >= self.max_wall_clock_hours)

    @property
    def wall_remaining_hours(self) -> float:
        return self.max_wall_clock_hours - self.used_wall_clock_hours


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Immutable configuration for an experimentalist run.

    Constructed via from_yaml(); run_id auto-generated if absent.
    """
    run_id: str
    dataset_path: Path | None         # deconvoluted *_ms2.msalign (search-only mode)
    fasta_path: Path
    goal: Goal
    budget_max_cpu_hours: float
    budget_max_wall_clock_hours: float
    budget_max_disk_gb: float
    feature_path: Path | None = None  # optional deconvolution-emitted MS1 feature file
    mzml_path: Path | None = None     # raw mzML (deconv-only or joint mode)
    mode: SweepMode = SEARCH_TOOL
    #: Per-tool parameters applied to every trial and never tuned, e.g. the
    #: search configuration that scores a deconvolution-only sweep.
    fixed_params: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: `holdout` selects on half A of the spectra and adopts the result only if
    #: it also beats the baseline on half B; `none` selects and reports on all
    #: spectra (a maximum over noise — kept for comparison with older runs).
    validation: Validation = "holdout"
    #: Minimum baseline count on the selection split before tuning is attempted;
    #: below it the run keeps the defaults. None → DEFAULT_DEPTH_GATE[validation].
    depth_gate: int | None = None
    #: After verification, run the adopted configuration once on all spectra so
    #: the run leaves a complete identification result behind.
    final_full_run: bool = True
    #: `hybrid`: model and classical proposer share the candidate pool.
    #: `classic`: no model call — the control arm that measures what the model adds.
    proposer: Literal["hybrid", "classic"] = "hybrid"
    #: Seed of the A/B split (default: the run id). Two runs given the same salt
    #: over the same spectra select and verify on identical halves — how a
    #: search-only arm and a joint arm are made comparable.
    split_salt: str | None = None
    confirmation_runs: int = 1
    confirmation_subsample: float = 0.9   # FR-3: spectrum fraction per confirmation rep
    unattended_max_hours: int = 24
    hard_wall_hours: int = 72
    max_concurrent_jobs: int | None = None
    allow_knowledge_write: bool = False
    notification_channels: tuple[NotificationChannel, ...] = ()
    aggregate: Literal["sum", "median", "min", "max"] = "median"
    risk_overrides: tuple[tuple[str, str], ...] = ()  # ((op_type, risk_tag), ...)
    # Spec §5: tag for L3 knowledge filter (7 families: bacteria_archaea, eukaryote_standard,
    # histone, phospho, antibody, disease, unknown)
    dataset_family: Literal[
        "bacteria_archaea", "eukaryote_standard", "histone", "phospho",
        "antibody", "disease", "unknown",
    ] = "unknown"
    # Chat thread that owns this run; persisted to sweep_runs.thread_id so the
    # panel scopes runs per-thread (NULL = visible to all threads).
    thread_id: str | None = None
    #: Per-trial search wall-clock timeout in seconds (default 7200 s).
    toppic_timeout_seconds: int = TOPPIC_TIMEOUT_SECONDS
    #: Optional experimental PTM evidence occurrence cutoff (None -> MIN_OCCURRENCES).
    ptm_min_occurrences: int | None = None
    #: Per-run optimization objective fixed at start (validated against program or v1 objectives).
    objective: str = DEFAULT_OBJECTIVE
    #: Optional Search Harness v2 program name; when set, harness defaults to "v2".
    program_name: str | None = None
    #: Execution engine selector ("v1" experimentalist controller or "v2" search_harness).
    harness: Literal["v1", "v2"] | None = None
    #: Optional explicit declarative PipelineSpec dictionary for v2 runs.
    pipeline: dict[str, Any] | None = None
    #: Optional official template name for v2 runs (mutually exclusive with pipeline).
    template: str | None = None
    #: Optional custom multi-phase PhaseSpec list for v2 runs (mutually exclusive with program_name).
    phases: list[dict[str, Any]] | None = None
    #: Optional confined local variant table (VCF/TSV/CSV) for SAV verification.
    variant_table_path: Path | None = None

    @property
    def effective_ptm_min_occurrences(self) -> int:
        return self.ptm_min_occurrences if self.ptm_min_occurrences is not None else MIN_OCCURRENCES

    @property
    def tuned_tools(self) -> tuple[str, ...]:
        return TUNED_TOOLS[self.mode]

    @property
    def pipeline_tools(self) -> tuple[str, ...]:
        return PIPELINE_TOOLS[self.mode]

    @property
    def deconv_only_mode(self) -> bool:
        """True when mode tunes only deconvolution and holds search steps fixed."""
        return self.mode == DECONV_TOOL

    @property
    def effective_depth_gate(self) -> int:
        return self.depth_gate if self.depth_gate is not None else DEFAULT_DEPTH_GATE[self.validation]

    def make_budget(self) -> ResourceBudget:
        return ResourceBudget(
            max_cpu_hours=self.budget_max_cpu_hours,
            max_wall_clock_hours=self.budget_max_wall_clock_hours,
            max_disk_gb=self.budget_max_disk_gb,
        )

    @classmethod
    def from_yaml(cls, path: Path | str, *, workspace_root: Path | str | None = None) -> RunConfig:
        with beneath_io.anchor_scope(workspace_root):
            root, rel = run_io.beneath_loc(path)
            text = run_io.read_text_beneath(root, rel)
        data = yaml.safe_load(text)
        if _INPUT_READ_SCOPE.get() is not None:
            return cls.from_dict(data)
        abs_p = Path(os.path.abspath(os.fspath(path)))
        ws = workspace_root if workspace_root is not None else _ws_from_msryzen(abs_p)
        out = abs_p.parent if _is_msryzen_run_config(abs_p) else None
        with (toolsandbox_host.host_read_scope(output_root=out, workspace_root=ws),
              input_read_scope(ws, output_root=out, require_existing_scope=bool(out))):
            return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunConfig:
        if not isinstance(data, dict):
            raise ValueError(f"Run config root must be a dict, got {type(data).__name__}")

        # Required fields
        for k in ("fasta_path", "budget"):
            if k not in data:
                raise ValueError(f"Run config missing required key: {k!r}")
        mode = infer_mode(data)
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if mode == SEARCH_TOOL and not data.get("dataset_path"):
            raise ValueError(
                "Run config missing required key: 'dataset_path' "
                f"(mode={SEARCH_TOOL} searches a deconvoluted *_ms2.msalign; give mzml_path "
                f"with mode={DECONV_TOOL} or joint to deconvolute in the loop)"
            )
        if mode in (DECONV_TOOL, "joint"):
            if not data.get("mzml_path"):
                raise ValueError(f"mode={mode} requires mzml_path (the raw mzML {DECONV_LABEL} deconvolutes)")
            if data.get("dataset_path"):
                raise ValueError(
                    f"mode={mode} deconvolutes its own baseline with default {DECONV_LABEL} "
                    "parameters; do not also give dataset_path — an msalign from an "
                    f"unknown {DECONV_LABEL} configuration is not comparable with the loop's own"
                )
        if not data.get("fasta_path"):
            raise ValueError("Run config requires fasta_path")
        prog_name, harness_ver, eff_objective, pipeline_doc, template_name, phases_doc = _resolve_v2_fields(data)
        variant_path = _parse_variant_table_path(data.get("variant_table_path"))
        _validate_input_formats(mode, data, Path(data["fasta_path"]), harness=harness_ver)
        fixed = data.get("fixed_params") or {}
        if not isinstance(fixed, dict):
            raise ValueError(f"fixed_params must map tools of this mode {PIPELINE_TOOLS[mode]} to parameter dicts")
        if harness_ver != "v2":
            fixed = _validate_v1_submission(mode, fixed)
        else:
            from topdown_agent.runtime.search_harness.runner_bridge import validate_v2_pipeline_and_fixed

            raw_inputs = tuple(
                str(data[k]) for k in ("mzml_path", "dataset_path", "feature_path", "fasta_path") if data.get(k)
            )
            validate_v2_pipeline_and_fixed(
                pipeline_doc, fixed, raw_inputs, _validate_v2_confined_path, template_name=template_name,
            )
        validation = data.get("validation", "holdout")
        if validation not in ("holdout", "none"):
            raise ValueError(f"validation must be holdout/none, got {validation!r}")
        proposer = data.get("proposer", "hybrid")
        if proposer not in ("hybrid", "classic"):
            raise ValueError(f"proposer must be hybrid/classic, got {proposer!r}")
        depth_gate = data.get("depth_gate")
        if depth_gate is not None and int(depth_gate) < 0:
            raise ValueError(f"depth_gate must be >= 0, got {depth_gate}")

        budget = data["budget"]
        for k in ("max_cpu_hours", "max_wall_clock_hours", "max_disk_gb"):
            if k not in budget:
                raise ValueError(f"budget missing required key: {k!r}")
        channels: list[NotificationChannel] = [NotificationChannel(type="file")]
        for ch in data.get("notification_channels", []):
            ch_type = ch.get("type")
            if ch_type == "file":
                continue
            if ch_type == "slack":
                url = ch.get("webhook_url")
                if not url:
                    raise ValueError("slack notification channel requires webhook_url")
                channels.append(NotificationChannel(type="slack", webhook_url=url))
            else:
                raise ValueError(f"Unknown notification channel type: {ch_type!r}")
        risk_overrides: list[tuple[str, str]] = []
        for op, tag in (data.get("risk_overrides") or {}).items():
            if tag not in ("safe", "medium", "high"):
                raise ValueError(f"risk_overrides[{op!r}] must be safe/medium/high, got {tag!r}")
            risk_overrides.append((op, tag))
        aggregate = data.get("aggregate", "median")
        if aggregate not in ("sum", "median", "min", "max"):
            raise ValueError(f"aggregate must be sum/median/min/max, got {aggregate!r}")
        family = data.get("dataset_family", "unknown")
        _VALID_FAMILIES = {"bacteria_archaea", "eukaryote_standard", "histone",
                           "phospho", "antibody", "disease", "unknown"}
        if family not in _VALID_FAMILIES:
            raise ValueError(f"dataset_family must be one of {_VALID_FAMILIES}, got {family!r}")
        conf_runs = int(data.get("confirmation_runs", 1))
        if conf_runs < 1:
            raise ValueError(f"confirmation_runs must be >= 1, got {conf_runs}")
        toppic_timeout_raw = data.get("toppic_timeout_seconds")
        toppic_timeout = int(toppic_timeout_raw) if toppic_timeout_raw is not None else TOPPIC_TIMEOUT_SECONDS
        if toppic_timeout <= 0:
            raise ValueError(f"toppic_timeout_seconds must be > 0, got {toppic_timeout_raw}")
        feature_path_raw, mzml_path_raw = data.get("feature_path"), data.get("mzml_path")
        return cls(
            run_id=_validated_run_id(data.get("run_id")),
            dataset_path=Path(data["dataset_path"]) if data.get("dataset_path") else None,
            fasta_path=Path(data["fasta_path"]),
            feature_path=Path(feature_path_raw) if feature_path_raw else None,
            mzml_path=Path(mzml_path_raw) if mzml_path_raw else None,
            mode=mode,  # type: ignore[arg-type]  # validated against MODES tuple
            fixed_params={t: dict(p) for t, p in fixed.items()},
            validation=validation,
            depth_gate=int(depth_gate) if depth_gate is not None else None,
            final_full_run=bool(data.get("final_full_run", True)),
            proposer=proposer,
            split_salt=str(data["split_salt"]) if data.get("split_salt") else None,
            goal=parse_goal(data.get("goal")),
            budget_max_cpu_hours=float(budget["max_cpu_hours"]),
            budget_max_wall_clock_hours=float(budget["max_wall_clock_hours"]),
            budget_max_disk_gb=float(budget["max_disk_gb"]),
            confirmation_runs=conf_runs,
            confirmation_subsample=float(data.get("confirmation_subsample", 0.9)),
            unattended_max_hours=int(data.get("unattended_max_hours", 24)),
            hard_wall_hours=int(data.get("hard_wall_hours", 72)),
            max_concurrent_jobs=int(data["max_concurrent_jobs"]) if "max_concurrent_jobs" in data else None,
            allow_knowledge_write=bool(data.get("allow_knowledge_write", False)),
            notification_channels=tuple(channels),
            aggregate=aggregate,
            risk_overrides=tuple(risk_overrides),
            dataset_family=family,
            thread_id=data.get("thread_id") or None,
            toppic_timeout_seconds=toppic_timeout,
            ptm_min_occurrences=_parse_ptm_min_occurrences(data.get("ptm_min_occurrences")),
            objective=eff_objective,
            program_name=prog_name,
            harness=harness_ver,
            pipeline=pipeline_doc,
            template=template_name,
            phases=phases_doc,
            variant_table_path=variant_path,
        )

    def to_serializable_dict(self) -> dict[str, Any]:
        """Round-trippable JSON-safe dict for SQLite storage."""
        d = asdict(self)
        d["dataset_path"] = str(self.dataset_path) if self.dataset_path else None
        d["fasta_path"] = str(self.fasta_path)
        d["feature_path"] = str(self.feature_path) if self.feature_path else None
        d["mzml_path"] = str(self.mzml_path) if self.mzml_path else None
        d["variant_table_path"] = str(self.variant_table_path) if self.variant_table_path else None
        d["goal_type"] = type(self.goal).__name__
        return d


def _validated_run_id(raw: object) -> str:
    if raw is None or raw == "":
        return _gen_run_id()
    return check_ident(raw, "run_id")


def _gen_run_id() -> str:
    return "run-" + uuid.uuid4().hex[:12]
