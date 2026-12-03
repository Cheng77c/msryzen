"""(5) Execute stage — runs trials of the TopFD → TopPIC pipeline.

Each proposal is one configuration `{"topfd": {...}, "toppic": {...}}`, run on
one split of the spectra and scored at a fixed 1% target-decoy FDR. What runs
depends on the sweep mode:

- `toppic`: TopPIC searches the given msalign.
- `topfd` / `joint`: TopFD deconvolutes the raw mzML first. Its output is an
  artifact keyed by the normalized TopFD parameters and kept on disk, so a
  deconvolution is computed once per distinct TopFD configuration for the whole
  run (and survives a resume) — changing only TopPIC knobs never re-runs TopFD.

With holdout validation the selection trials see half A of the spectra; the
finalize step scores the incumbent and the baseline on half B, which no
selection ever looked at, and adopts the incumbent only if it wins there.

Every trial is recorded in the run's ledger (`trials.Ledger`) with the
configuration it actually ran with, so a knob the executor could not run never
appears as a knob that was tested.
"""
from __future__ import annotations

import asyncio
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
import json
import logging
import os
import random
import re
import shlex
# Only for `subprocess.TimeoutExpired`: the ToppicRunner protocol reports a
# timeout with it (callers below and the test runners catch/raise it).
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from fnmatch import fnmatchcase
from pathlib import Path, PurePath
from statistics import pstdev
from typing import Any, Protocol

logger = logging.getLogger(__name__)

from topdown_agent.platform_layer import proc
from topdown_agent.runtime import run_io
from topdown_agent.service import beneath_io, staging
from topdown_agent.analysis.ptm_discovery import analyze_proteoform_tsv, OpenSearchAccumulator
from topdown_agent.runtime.experimentalist import evidence as E, ptm_evidence as ptm_ev, scheduler, trials as T
from topdown_agent.runtime.experimentalist.capabilities import ObservedOptions as _ObservedOptions, read_help_options
from topdown_agent.runtime.experimentalist.checkpoint import RunState
from topdown_agent.runtime.experimentalist.config import (
    DEFAULT_DEPTH_GATE,
    PIPELINE_TOOLS,
    TOPPIC_TIMEOUT_SECONDS,
    TUNED_TOOLS,
)
from topdown_agent.runtime.experimentalist.controller import StageOutput, WallBudgetExhausted
from topdown_agent.runtime.experimentalist.controller import record_cycle_best
from topdown_agent.runtime.experimentalist.fdr import FdrScore, apply_fdr_policy, score_at_fixed_fdr, score_fdr_stream
from topdown_agent.runtime.experimentalist.search_space import effective_config
from topdown_agent.runtime.experimentalist.splits import group_map, split_msalign
from topdown_agent.runtime.experimentalist.stages.execute_io import (
    _build_args,
    _build_topfd_args,
    _find_proteoform_tsv,
    _flat,
    _normalize_param_keys,
    _parse_all_metrics,
    _read_done,
    _spectra_sha,
    _subsample_msalign,
    _suspect_topfd_gain,
    _topfd_diagnostics,
    _topfd_output_problem,
    active_workspace_anchor,
    anchor_scopes,
    anchors_for_dir,
    ensure_dir_beneath,
    existing_file_beneath,
    file_identity,
    flat_params,
    host_input_scope,
    is_internal_path,
    list_matching_paths,
    open_confined_fd_path,
    parse_all_metrics_path,
    read_diag_json_bytes,
    resolve_run_anchors,
    resolve_trusted_input,
    stage_or_verify_link,
    stage_trial_inputs,
    stat_customer_input,
    tool_identity,
    topfd_idempotency_key,
)
from topdown_agent.runtime.experimentalist.stages.llm._metric import OPTIMIZE_METRIC


METRIC_NAME = "proteoform_pass_count"

#: Proposal op types the executor runs. `submit_toppic` is the historical name
#: and is kept for callers that still emit it.
TRIAL_OPS = frozenset({"submit_trial", "submit_toppic"})

_PROGRESS_RE = re.compile(r"(\d{1,3}(?:\.\d+)?)%(?: finished)?\.?\s*$")
_OPTION_RE = re.compile(r"(?<![\w-])(?:--[A-Za-z][\w-]*|-[A-Za-z])(?![\w-])")
_OPTION_REJECTION_RE = re.compile(
    r"\b(?:unsupported|unknown|unrecognized|invalid)\s+(?:options?|arguments?)\b"
    r"\s*:?\s*['\"`‘’“”]?(?P<option>--[A-Za-z][\w-]*|-[A-Za-z])(?![\w-]|\.\w)",
    re.I,
)


def _validate_if_lexists(path: Path | None) -> None:
    if path is not None and os.path.lexists(path):
        stat_customer_input(path)


def _option_rejected(returncode: int, command: list[str], stdout: str, stderr: str) -> bool:
    if returncode <= 0:
        return False
    options = {arg.split("=", 1)[0] for arg in command[1:]
               if _OPTION_RE.fullmatch(arg.split("=", 1)[0])}
    return any(match.group("option") in options
               for stream in (stdout, stderr) for match in _OPTION_REJECTION_RE.finditer(stream))


def _missing_options(runner: Any, args: list[str]) -> set[str]:
    declared = getattr(runner, "supported_options", None)
    try:
        supported = declared() if callable(declared) else declared
    except Exception as exc:  # an unknown capability leaves execution to the program
        logger.warning("option capability declaration unavailable: %s", exc)
        return set()
    if supported is None or isinstance(supported, _ObservedOptions):
        return set()
    requested = {arg.split("=", 1)[0] for arg in args
                 if _OPTION_RE.fullmatch(arg.split("=", 1)[0])}
    return requested - set(supported)

#: Default wall-clock cap for a single TopPIC search trial (seconds). Full-data
#: searches (validation="none") against ~20k-protein Human Swiss-Prot with
#: num_shift=2 (max_shift=2000) exceed 1800 s.
TOPPIC_TIMEOUT_SECONDS = 2 * 3600
#: TopFD's limits in the sweep. It used to inherit the 1800 s TopPIC search
#: limit, and a 5760-MS1-scan input needs at least 2400 s on four physical
#: cores (g6diagT, 2026-11-04): the limit, not the tool, failed those runs. A
#: deconvolution that keeps reporting progress (a line on stdout, or an output
#: file growing) is left alone; one with no progress for TOPFD_STALL_SECONDS is
#: ended, and TOPFD_TIMEOUT_SECONDS caps it regardless.
TOPFD_TIMEOUT_SECONDS = 6 * 3600
TOPFD_STALL_SECONDS = 20 * 60
#: Seconds of TopFD per MS1 scan, measured by g6diagT (2026-11-04) on four
#: physical cores: the lower bound is MS1 deconvolution plus feature detection
#: in isolation at two threads (2320 s / 5760 scans); the upper bound is
#: complete runs, MS/MS deconvolution included, of the same build on the same
#: host (2283 s / 2477 scans). An estimate for the operator, not a limit.
TOPFD_SECONDS_PER_MS1_SCAN = (0.40, 0.92)


def topfd_estimate_seconds(ms1_scans: int) -> tuple[float, float]:
    """(low, high) seconds a TopFD run of ``ms1_scans`` MS1 scans is expected to take."""
    lo, hi = TOPFD_SECONDS_PER_MS1_SCAN
    return (round(lo * ms1_scans, 1), round(hi * ms1_scans, 1))


def _physical_cores_from_cpuinfo(text: str, allowed: set[int] | None) -> int:
    """Distinct (physical id, core id) pairs in ``/proc/cpuinfo``, over the
    processors in ``allowed`` (all of them when None); 0 when it lists none."""
    cores: set[tuple[str, str]] = set()
    cpu, pkg, core = None, "0", None
    for line in text.splitlines() + [""]:
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if key == "processor":
            cpu, pkg, core = int(value), "0", None
        elif key == "physical id":
            pkg = value
        elif key == "core id":
            core = value
        elif not line.strip() and cpu is not None:
            if core is not None and (allowed is None or cpu in allowed):
                cores.add((pkg, core))
            cpu, core = None, None
    return len(cores)


def physical_cpu_count() -> int:
    """Physical cores this process may run on, SMT siblings counted once.

    TopFD's feature detection and TopPIC's filtering run no faster on a core's
    second hardware thread (g6diagT: eight threads on four cores cost 1.8× the
    CPU time of two for a 1.47× gain in one phase and a loss in the next), so
    threads are dealt out per physical core. Linux reads the core ids of the
    processors in this process's affinity set; elsewhere (Windows, macOS) the
    logical count is halved, the usual SMT ratio, as there is no equivalent
    reading in the standard library.
    """
    logical = (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
               else (os.cpu_count() or 1))
    try:
        with open("/proc/cpuinfo", encoding="ascii", errors="replace") as fh:
            allowed = set(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
            cores = _physical_cores_from_cpuinfo(fh.read(), allowed)
    except OSError:
        cores = 0
    return max(1, cores or logical // 2)


def _thread_args(args: list[str], physical_cores: int, concurrency: int) -> list[str]:
    """``--thread-number`` for one tool process, unless the caller set one: the
    physical cores dealt out among the processes this stage runs at once, so a
    single process (the baseline, a verification, the final run) gets them all."""
    if "--thread-number" in args or "-u" in args:
        return []
    return ["--thread-number", str(max(1, physical_cores // max(1, concurrency)))]


class StageTimedOut(subprocess.TimeoutExpired):
    """A stage ended by its limits: the wall-clock cap, or (``idle_seconds``
    set) no progress for that long. ``phase`` is the tool's last line that was
    not a percentage (TopFD announces each phase), ``last_progress`` its last
    line of all, ``elapsed`` how long it had run."""

    def __init__(self, cmd, timeout, *, elapsed: float, phase: str, last_progress: str,
                 idle_seconds: float | None = None, output=None):
        super().__init__(cmd, timeout, output=output)
        self.elapsed = elapsed
        self.phase = phase
        self.last_progress = last_progress
        self.idle_seconds = idle_seconds

    def describe(self) -> str:
        if self.idle_seconds is not None:
            how = f"stopped: no progress for {self.idle_seconds:.0f} s, after {self.elapsed:.0f} s"
        else:
            how = f"timeout after {self.timeout} seconds"
        return (f"{how} (phase: {self.phase or 'none'}; "
                f"last progress: {self.last_progress or 'none'})")


class _NoProgress(Exception):
    def __init__(self, idle: float):
        self.idle = idle


def _newest_mtime(root: Path, anchors: tuple[Path, ...] = ()) -> float:
    newest = 0.0
    try:
        with anchor_scopes(anchors):
            for _dfd, _rel, entries in beneath_io.walk_fd(root):
                m = max(
                    (e.stat(follow_symlinks=False).st_mtime for e in entries if e.is_file(follow_symlinks=False)),
                    default=0.0,
                )
                newest = max(newest, m)
    except (OSError, beneath_io.BeneathPathError):
        return newest
    return newest


def _write_stage_diag(
    resources: Any, cwd: Path, tag: str, timeout: float, outcome: Any, anchors: tuple[Path, ...],
) -> None:
    with anchor_scopes(anchors):
        resources.write(cwd / "stage-diagnostics.json", tool=tag, timeout=timeout, outcome=outcome)

#: One-sided exact McNemar p at or below which a challenger replaces the
#: incumbent during selection. A search heuristic, not a claim: +2/−0 passes,
#: +1/−0 (p = 0.5) and +3/−1 (p = 0.31) do not. See _replaces_incumbent.
REPLACE_P = 0.25
#: Exploratory low-depth selection rules, active ONLY when validation="none",
#: depth_gate=0, and baseline PFM < LOW_DEPTH_EXPLORATORY_MAX_PFM (20): allows
#: +1/−0 (p = 0.50) and +3/−1 (p = 0.3125) hill-climbing steps on trace/single-cell
#: runs while keeping _suspect_topfd_gain and parsimony tie-breaking enforced.
LOW_DEPTH_EXPLORATORY_MAX_PFM = DEFAULT_DEPTH_GATE["none"]
LOW_DEPTH_REPLACE_P = 0.50
#: One-sided exact p on the held-out half at or below which the run adopts the
#: incumbent (see finalize). Pre-specified; a positive count alone is not enough.
ADOPT_HELDOUT_P = 0.10


class ToppicRunner(Protocol):
    """Subprocess runner — overridable for tests. Runs TopFD as well as TopPIC."""

    def run(
        self,
        cmd: list[str],
        cwd: Path,
        timeout: float,
    ) -> "ToppicRunResult": ...


@dataclass(frozen=True, slots=True)
class ToppicRunResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""


class SubprocessToppicRunner:
    """Default runner — the actual binary.

    Streams the tool's stdout (stderr merged) line-by-line into our logger so
    the runner.log shows real-time tool output, while still capturing the
    full text for caller-side parsing/diagnostics.

    A one-off TASK of ``platform_layer.proc``: the timeout is the launcher's
    wall clock, which ends the whole tree whether or not the tool prints —
    the old check only ran when a line arrived, so a silent TopPIC was never
    timed out.

    With ``stall_seconds`` the run is also ended once nothing counts as
    progress for that long: no new line on stdout (a "\\r" redraw of a different
    line counts, the same line again does not) and no file written under
    ``cwd``. The deconvolution of a large input is hours of progress lines; the
    cap is for one that stopped reporting.
    """

    def __init__(self, binary: str = "toppic", env: dict[str, str] | None = None,
                 stall_seconds: int | None = None) -> None:
        self._binary = binary
        # Full environment for the child, or None to inherit. topfd needs the
        # suite's lib dir on LD_LIBRARY_PATH (tool_service.toml [env]); the sweep
        # process does not otherwise have it, and topfd then dies at load time.
        self._env = env
        self._stall_seconds = stall_seconds
        self._options_loaded = False
        self._options: frozenset[str] | None = None
        self._options_lock = threading.Lock()

    def supported_options(self) -> frozenset[str] | None:
        """Cache advertised options without treating unlisted options as unsupported."""
        with self._options_lock:
            if not self._options_loaded:
                try:
                    self._options = read_help_options(self._binary, self._env)
                except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
                    logger.warning("option capability probe unavailable for %s: %s", self._binary, exc)
                self._options_loaded = True
            return self._options

    def run(self, cmd: list[str], cwd: Path, timeout: float) -> ToppicRunResult:
        from topdown_agent.service.limits import ResourceLimits
        from topdown_agent.runtime.experimentalist.stage_resources import StageResources

        resources = StageResources()
        full_cmd = [self._binary, *cmd[1:]]  # ignore caller's binary, use ours
        tag = Path(self._binary).name
        captured: list[str] = []
        last_pct = [-100.0]
        last_line, phase = [""], [""]
        # Progress, for the stall window: the monotonic clock says how long we
        # have waited, the wall clock is what an output file's mtime compares to.
        progress_mono, progress_wall = [time.monotonic()], [time.time()]
        stall = self._stall_seconds or 0
        anchors = anchors_for_dir(cwd)

        def on_line(raw: bytes) -> None:
            # TopFD/TopPIC redraw a progress line per scan with "\r" (the launcher
            # delivers each redraw as a line); thousands of them would bury the
            # runner log's tail. Keep every tenth percent.
            for part in raw.decode("utf-8", errors="replace").split("\r"):
                line = part.rstrip()
                if not line:
                    continue
                if line != last_line[0]:
                    # A line that differs from the last one is progress; the same
                    # line redrawn is a tool that has stopped advancing.
                    progress_mono[0], progress_wall[0] = time.monotonic(), time.time()
                last_line[0] = line
                m = _PROGRESS_RE.search(line)
                if m:
                    pct = float(m.group(1))
                    if pct < last_pct[0]:          # a new phase restarts at 0%
                        last_pct[0] = -100.0
                    if pct == last_pct[0] or (pct - last_pct[0] < 10 and pct != 100):
                        continue
                    last_pct[0] = pct
                else:
                    phase[0] = line
                captured.append(line)
                logger.info("    %s | %s", tag, line)

        def on_poll(pid: int) -> None:
            resources.sample(pid)
            if not stall:
                return
            idle = time.monotonic() - progress_mono[0]
            if idle < stall:
                return
            # stdout has been silent for the whole window; the output directory
            # is the tiebreak, walked once a window rather than on every poll.
            newest = _newest_mtime(cwd, anchors)
            if newest > progress_wall[0]:
                progress_mono[0], progress_wall[0] = time.monotonic(), newest
                return
            raise _NoProgress(idle)        # run_sync ends the tree and re-raises

        started = time.monotonic()
        try:
            outcome, _out, _err = proc.run_sync(
                full_cmd, env=dict(self._env if self._env is not None else os.environ), cwd=cwd,
                limits=ResourceLimits(wall_seconds=timeout), merge_stderr=True, on_line=on_line,
                on_poll=on_poll)
        except _NoProgress as stalled:
            elapsed = time.monotonic() - started
            outcome = proc.Outcome(reason="stalled", exit_code=None, wall_seconds=elapsed)
            _write_stage_diag(resources, cwd, tag, timeout, outcome, anchors)
            raise StageTimedOut(full_cmd, timeout, elapsed=elapsed, phase=phase[0],
                                last_progress=last_line[0], idle_seconds=stalled.idle,
                                output="\n".join(captured)) from None
        _write_stage_diag(resources, cwd, tag, timeout, outcome, anchors)
        if outcome.limit == "WALL":
            raise StageTimedOut(full_cmd, timeout, elapsed=outcome.wall_seconds, phase=phase[0],
                                last_progress=last_line[0], output="\n".join(captured))
        if outcome.reason != proc.EXITED:
            raise RuntimeError(f"{full_cmd[0]} ended with {outcome.reason}"
                               + (f": {outcome.error}" if outcome.error else ""))
        return ToppicRunResult(
            returncode=outcome.exit_code, stdout="\n".join(captured), stderr="",
        )


@dataclass(slots=True)
class _Deconv:
    """A TopFD artifact: where its msalign is, and what producing it cost."""
    msalign: Path | None
    seconds: float = 0.0
    cached: bool = False
    diagnostics: dict[str, float] = field(default_factory=dict)
    error: str = ""
    key: str = ""
    sha: str = ""
    #: Where a failed run's partial output was kept, for diagnosis.
    partial_dir: str = ""
    returncode: int | None = None
    option_rejected: bool = False


def _sanitize_arg_token(token: str) -> str:
    if "/" not in token and "\\" not in token:
        return token
    # A glued short option is `-X` (or `-X=`) followed directly by the path; `-ab/c/d` is not one.
    m = re.match(r"-(?:-[^=]*=|[A-Za-z]=?(?=[/\\])|[A-Za-z]=)", token)
    if token.startswith("-") and not m:
        return token
    head = m.group() if m else ""
    name = PurePath(token[len(head):].replace("\\", "/")).name
    return head + name if name else (head.rstrip("=") or token)


def _sanitize_toppic_args(args: Sequence[str]) -> list[str]:
    return [_sanitize_arg_token(tok) for tok in args]


def _write_trial_config(
    work: Path,
    config: T.Config,
    split: str,
    toppic_args: Sequence[str] | None = None,
) -> None:
    payload: dict[str, Any] = {"config": config, "split": split}
    if toppic_args is not None:
        payload["toppic_args"] = list(toppic_args)
    beneath_io.write_text_atomic(
        work,
        "config.json",
        json.dumps(payload, indent=2, sort_keys=True),
        mode=0o644,
    )


def _record_trial_toppic_args(
    work: Path,
    config: T.Config,
    split: str,
    trial: T.Trial,
    recorded_args: Sequence[str],
) -> None:
    """Persist sanitized TopPIC CLI arguments to the trial record and config.json."""
    args_list = list(recorded_args)
    trial.artifact["toppic_args"] = shlex.join(args_list)
    _write_trial_config(work, config, split, toppic_args=args_list)


def _trial_root(run_root: Path, work: Path) -> Path:
    """Internal trials stay within the run; explicit standalone work dirs remain usable."""
    try:
        Path(os.path.abspath(work)).relative_to(Path(os.path.abspath(run_root)))
    except ValueError:
        return work
    return run_root


@dataclass(slots=True)
class ExecuteStage:
    LOW_DEPTH_EXPLORATORY_MAX_PFM = LOW_DEPTH_EXPLORATORY_MAX_PFM
    LOW_DEPTH_REPLACE_P = LOW_DEPTH_REPLACE_P

    name: str = "execute"
    fasta_path: Path = Path("")
    msalign_path: Path | None = Path("")   # mode=toppic input
    work_root: Path = Path("")             # outputs/<run-id>/
    feature_path: Path | None = None       # auto-detected if None
    timeout_seconds: int = TOPPIC_TIMEOUT_SECONDS
    runner: ToppicRunner = field(default_factory=SubprocessToppicRunner)
    mzml_path: Path | None = None
    topfd_runner: ToppicRunner | None = None   # SubprocessToppicRunner(binary="topfd")
    # FR-3: confirmation_runs>1 adds searches on seeded spectrum SUBSAMPLES
    # (fraction below) for a noise band (pfm_std). The score is always the
    # whole-input search. (TopPIC is deterministic, so re-running identical
    # input gives no variance; subsampling is the real noise source.)
    # Default 1 = single run (std 0).
    confirmation_runs: int = 1
    confirmation_subsample: float = 0.9
    # Extra toppic flags appended to every run (e.g. a thread count).
    extra_args: tuple[str, ...] = ()
    topfd_extra_args: tuple[str, ...] = ()
    topfd_timeout_seconds: int = TOPFD_TIMEOUT_SECONDS
    #: Dealt out as `--thread-number` among the processes a stage runs at once,
    #: unless extra_args / the configuration carry one (see _thread_args).
    physical_cores: int = field(default_factory=physical_cpu_count)
    #: toppic | topfd | joint — which tools run (config.PIPELINE_TOOLS).
    mode: str = "toppic"
    #: holdout → selection on half A, verification on half B; none → all spectra.
    validation: str = "none"
    split_salt: str = "autosearch"
    #: Applied to every trial, never tuned: {"toppic": {...}} etc.
    fixed_params: dict[str, dict[str, Any]] = field(default_factory=dict)
    depth_gate: int = 0
    final_full_run: bool = True
    ptm_min_occurrences: int | None = None
    # Last cycle's results (for Reflect to consume)
    last_results: list["ToppicResult"] = field(default_factory=list)
    # Cross-cycle blind open-search accumulation (FR-6).
    open_search: OpenSearchAccumulator = field(default_factory=OpenSearchAccumulator)
    # In-memory index of TopFD artifacts; the on-disk marker is authoritative.
    _deconv_cache: dict[str, Path] = field(default_factory=dict)
    _identity_cache: dict[str, Any] | None = None
    _ms1_scans_cache: int | None = None
    _locks: dict[str, threading.Lock] = field(default_factory=dict)
    _locks_guard: threading.Lock = field(default_factory=threading.Lock)
    _finalize_guard: Any = None
    _finalize_checkpoint: Any = None
    _wall_budget: Any = None

    def set_wall_budget(self, remaining_seconds: Any) -> None:
        self._wall_budget = remaining_seconds

    def set_finalize_guard(self, guard: Any) -> None:
        self._finalize_guard = guard

    def set_finalize_checkpoint(self, checkpoint: Any) -> None:
        self._finalize_checkpoint = checkpoint

    # ------------------------------------------------------------------ helpers
    @property
    def pipeline_tools(self) -> tuple[str, ...]:
        return PIPELINE_TOOLS.get(self.mode, ("toppic",))

    @property
    def selection_split(self) -> str:
        return "A" if self.validation == "holdout" else "full"

    @property
    def effective_ptm_min_occurrences(self) -> int:
        from topdown_agent.runtime.experimentalist.ptm_evidence import resolve_min_occurrences

        return resolve_min_occurrences(self.ptm_min_occurrences)

    def baseline_config(self) -> T.Config:
        """The tool defaults plus whatever the run pins — trial zero."""
        return self._clean({t: dict(self.fixed_params.get(t, {})) for t in self.pipeline_tools})

    def _clean(self, config: T.Config) -> T.Config:
        """Restrict to this mode's tools, apply the pinned parameters, drop unset."""
        out: T.Config = {}
        for tool in self.pipeline_tools:
            params = dict(config.get(tool) or {})
            params.update(self.fixed_params.get(tool, {}))
            out[tool] = {k: v for k, v in sorted(params.items())
                         if v is not None and not k.startswith("_")}
        return out

    def config_of(self, prop: dict[str, Any]) -> T.Config:
        """A proposal's configuration. Proposals from the historical flat form
        (`op_args` = TopPIC params + nested `topfd_params`) are converted here."""
        if isinstance(prop.get("config"), dict):
            return self._clean(prop["config"])
        raw = dict(prop.get("op_args") or {})
        topfd = raw.pop("topfd_params", None) or {}
        return self._clean({"toppic": _normalize_param_keys(raw), "topfd": dict(topfd)})

    def _lock_for(self, key: str) -> threading.Lock:
        with self._locks_guard:
            return self._locks.setdefault(key, threading.Lock())

    def _option_compatibility(self, config: T.Config, work: Path, skip_html: bool | None,
                              concurrency: int) -> tuple[str, str] | None:
        """Reject a whole proposal if the actual program cannot execute it."""
        base = self.baseline_config()
        for tool in self.pipeline_tools:
            runner = self.topfd_runner if tool == "topfd" else self.runner
            if runner is None:
                continue
            if tool == "topfd":
                def build(params):
                    norm = T.normalize({"topfd": params}, ("topfd",))["topfd"]
                    args = [*_build_topfd_args(norm), "--skip-html-folder", *self.topfd_extra_args]
                    return args + _thread_args(args, self.physical_cores, concurrency)
            else:
                def build(params):
                    args = _build_args(apply_fdr_policy(dict(params)), work_dir=work, write_files=False)
                    if skip_html is not False:
                        args.append("--skip-html-folder")
                    args.extend(a for a in self.extra_args
                                if not (a in ("--skip-html-folder", "-g") and "--skip-html-folder" in args))
                    return args + _thread_args(args, self.physical_cores, concurrency)
            required = _missing_options(runner, build(base.get(tool, {})))
            if required:
                return "failed", f"{tool}: required options unsupported: {', '.join(sorted(required))}"
            missing = _missing_options(runner, build(config.get(tool, {})))
            if missing:
                return "skipped", f"{tool}: candidate skipped; options unsupported: {', '.join(sorted(missing))}"
        return None

    # --------------------------------------------------------------- the stage
    def _run_roots(self) -> tuple[Path, ...]:
        return (self.work_root,) if self.work_root and os.fspath(self.work_root).strip() not in ("", ".") else ()

    @contextmanager
    def _exec_scope(self, extra_root: Path | None = None) -> Iterator[None]:
        roots = self._run_roots()
        if extra_root is not None and os.fspath(extra_root).strip() not in ("", ".") and extra_root not in roots:
            roots = (*roots, extra_root)
        target = extra_root if extra_root is not None else (self.work_root if self._run_roots() else None)
        ws = active_workspace_anchor(target=target) if target is not None else None
        ancs = resolve_run_anchors(None, target) if target is not None and ws is None else ()
        if ws is None and target is not None:
            ws = active_workspace_anchor(ancs, target=target)
        with anchor_scopes(ancs), E.run_roots_scope(roots), host_input_scope(ws):
            yield

    def _record_outcomes(
        self,
        state: RunState,
        ledger: T.Ledger,
        props: list[dict[str, Any]],
        outcomes: list[tuple[ToppicResult, T.Trial]],
        jobs: list[tuple[dict[str, Any], T.Config, Path]],
    ) -> None:
        self._read_shift_evidence(state, [r for r, _ in outcomes])
        incumbent_before = state.incumbent_id
        roots = self._run_roots()
        for (prop, _cfg, _w), (res, trial) in zip(jobs, outcomes):
            trial.role = str(prop.get("role") or (prop.get("op_args") or {}).get("_plan_kind") or "candidate")
            trial.block = prop.get("block")
            trial.source = str(prop.get("source") or "")
            trial.parent_id = prop.get("parent_id") or incumbent_before
            trial.hypothesis_id = prop.get("hypothesis_id")
            parent = ledger.get(trial.parent_id)
            if parent is not None and parent.split == trial.split and trial.status == "ok":
                trial.paired = {"ref": parent.trial_id, **E.mcnemar(
                    E.passing_keys(parent.result_tsv, roots=roots),
                    E.passing_keys(trial.result_tsv, roots=roots),
                )}
                sha = trial.artifact.get("msalign_sha")
                if (sha and trial.artifact.get("topfd_key") != parent.artifact.get("topfd_key")
                        and sha == parent.artifact.get("msalign_sha")):
                    trial.note = "TopFD output identical to the parent's: the change was inert here"
            ledger.add(trial)
            self._fold(state, res, trial)
        blocks = {p.get("block") for p in props if p.get("block")}
        if len(blocks) == 1:
            scheduler.record_cycle(state, TUNED_TOOLS.get(self.mode, ("toppic",)),
                                   blocks.pop(), improved=state.incumbent_id != incumbent_before)

    async def _dispatch_trial_jobs(
        self, state: RunState, cycle_dir: Path, split: str, props: list[dict[str, Any]],
    ) -> tuple[list[tuple[dict[str, Any], T.Config, Path]], list[tuple[ToppicResult, T.Trial]]]:
        jobs = [
            (prop, self.config_of(prop), cycle_dir / str(prop.get("proposal_id", f"p{i}")))
            for i, prop in enumerate(props)
        ]
        if len(jobs) == 1:
            outcomes = [
                self._run_trial(cfg, split, work, state.cycle_id, prop.get("proposal_id", "p?"), within_run=True)
                for prop, cfg, work in jobs
            ]
            return jobs, outcomes
        gathered = list(await asyncio.gather(*(
            asyncio.to_thread(
                self._run_trial, cfg, split, work, state.cycle_id,
                prop.get("proposal_id", "p?"), concurrency=len(jobs), within_run=True,
            )
            for prop, cfg, work in jobs
        ), return_exceptions=True))
        for outcome in gathered:
            if isinstance(outcome, BaseException):
                raise outcome
        return jobs, gathered

    async def run(self, state: RunState, prior_output: Any) -> StageOutput:
        proposals = getattr(prior_output, "proposals", []) if prior_output else []
        props = [p for p in proposals if p.get("op_type") in TRIAL_OPS]
        if not props:
            return StageOutput(summary="execute: no toppic proposals")

        with self._exec_scope():
            cycle_dir = self.work_root / f"cycle_{state.cycle_id:05d}"
            ensure_dir_beneath(self.work_root, cycle_dir.name)
            split = self.selection_split
            ledger = T.Ledger(state.trials)
            # Each candidate is a minutes-long CPU-bound search; run concurrently, fold in order.
            jobs, outcomes = await self._dispatch_trial_jobs(state, cycle_dir, split, props)
            results = [r for r, _ in outcomes]
            self._record_outcomes(state, ledger, props, outcomes, jobs)

        self.last_results = results
        # One value per cycle for the plateau goal — recorded here because this is
        # where the cycle's candidate count is known.
        record_cycle_best(
            state, OPTIMIZE_METRIC,
            candidates=sum(1 for r in results if r.metrics.get(OPTIMIZE_METRIC) is not None),
        )

        failures = [result for result, trial in outcomes if trial.status != "skipped"]
        rejected_options = failures and all(result.option_rejected for result in failures)
        if (results and all(r.proteoform_pass_count is None for r in results)
                and failures and not rejected_options):
            details = "; ".join(f"{r.proposal_id}:rc={r.returncode} {r.stderr[-300:]}" for r in results)
            raise RuntimeError(f"execute: all toppic proposals failed ({details})")
        summary = "execute: " + "; ".join(
            f"{r.proposal_id}={r.stderr if r.returncode == -2 else r.proteoform_pass_count}" for r in results
        )
        return StageOutput(
            proposals=[],
            summary=summary,
            metadata={"results": [r.to_dict() for r in results], "split": split},
        )

    def _fold(self, state: RunState, res: "ToppicResult", trial: T.Trial) -> None:
        """Fold one finished trial into the run state."""
        for mname, mval in res.metrics.items():
            if mval is None:
                continue
            state.metric_history.setdefault(mname, []).append(float(mval))
        if self._replaces_incumbent(state, trial):
            state.best_metric_values[OPTIMIZE_METRIC] = float(trial.score(OPTIMIZE_METRIC))
            state.best_config = {t: dict(p) for t, p in trial.config.items()}
            state.best_params = flat_params(state.best_config)
            state.incumbent_id = trial.trial_id
            for row in state.trials:
                if row.get("trial_id") == trial.trial_id:
                    row["incumbent"] = True
        # Full diagnostic metric set (FR-11) — steering signals, not targets.
        for dname, dval in res.diagnostic_metrics.items():
            state.diagnostic_metrics.setdefault(dname, []).append(float(dval))
        state.cpu_hours_used += res.cpu_seconds / 3600.0
        if res.fdr_anomaly:
            state.comparability_uncertain = True
            logger.warning(
                "    ⚠ effective-FDR anomaly (proposal %s) — marking run "
                "comparability_uncertain", res.proposal_id,
            )

    def _baseline_pfm(self, ledger: T.Ledger, state: RunState) -> float | None:
        base = ledger.get(state.baseline_id) if state.baseline_id else None
        if base is None:
            base = next(
                (t for t in ledger.all() if t.role == "baseline" and t.split == self.selection_split),
                None,
            )
        return base.pfm if base is not None else None

    def _is_low_depth_exploratory(self, state: RunState, ledger: T.Ledger | None = None) -> bool:
        if self.validation != "none" or self.depth_gate != 0:
            return False
        led = ledger if ledger is not None else T.Ledger(state.trials)
        base_pfm = self._baseline_pfm(led, state)
        return base_pfm is not None and base_pfm < self.LOW_DEPTH_EXPLORATORY_MAX_PFM

    def _replaces_incumbent(self, state: RunState, trial: T.Trial) -> bool:
        """Whether a scored trial becomes the incumbent.

        Not the raw maximum: a higher score must also be supported by the paired
        comparison on the same spectra (one-sided exact McNemar p ≤ REPLACE_P, or
        LOW_DEPTH_REPLACE_P in low-depth exploratory mode). Without both result
        tables there is no evidence, and no replacement. A TopFD change whose
        gain comes with a rise in isotope-shifted identifications is suspect and
        never replaces the incumbent. Equal scores go to the configuration with
        fewer changed knobs.
        """
        score = trial.score(OPTIMIZE_METRIC)
        if trial.status != "ok" or score is None:
            return False
        ledger = T.Ledger(state.trials)
        inc = ledger.get(state.incumbent_id)
        if inc is None or inc.split != trial.split or inc.score(OPTIMIZE_METRIC) is None:
            return True
        cur = inc.score(OPTIMIZE_METRIC)
        if score < cur:
            return False
        if _suspect_topfd_gain(inc, trial):
            trial.note = (trial.note + "; " if trial.note else "") + (
                "suspect: isotope-shift share "
                f"{inc.diagnostics.get('isotope_error_fraction', 0):.2f} → "
                f"{trial.diagnostics.get('isotope_error_fraction', 0):.2f}; not adopted as incumbent")
            return False
        if score == cur:
            return ptm_ev.replaces_on_tie(inc, trial, roots=self._run_roots())
        if OPTIMIZE_METRIC != METRIC_NAME:
            return True                       # the paired test is over proteoforms
        if not inc.result_tsv or not trial.result_tsv:
            logger.warning("    no result table to pair %s with %s: incumbent kept",
                           trial.trial_id, inc.trial_id)
            return False
        roots = self._run_roots()
        paired = E.mcnemar(
            E.passing_keys(inc.result_tsv, roots=roots),
            E.passing_keys(trial.result_tsv, roots=roots),
        )
        replace_p = (
            self.LOW_DEPTH_REPLACE_P
            if self._is_low_depth_exploratory(state, ledger)
            else REPLACE_P
        )
        if paired["delta"] > 0 and paired["p_gain"] <= replace_p:
            return True
        return ptm_ev.gains_named_ptms(inc, trial, roots=roots)

    def _shift_masses_in_dir(self, wdir: Path, ptm_evidence: Any) -> list[float]:
        if not self._run_roots():
            return []
        try:
            rel = beneath_io.rel_from_path(self.work_root, wdir, allow_root=True)
            entries = beneath_io.listdir(self.work_root, rel)
        except (beneath_io.BeneathPathError, FileNotFoundError, OSError):
            return []
        masses: list[float] = []
        for entry in sorted(entries, key=lambda e: e.name):
            if not fnmatchcase(entry.name, "*_toppic_proteoform.tsv"):
                continue
            try:
                masses.extend(ptm_evidence.parse_proteoform_tsv(wdir / entry.name, roots=(self.work_root,)))
            except (beneath_io.BeneathPathError, FileNotFoundError, OSError):
                continue
        return masses

    @staticmethod
    def _has_failed_outcome(item: Any) -> bool:
        rc = getattr(item, "returncode", None)
        status = getattr(item, "status", None)
        if (rc is not None and rc != 0) or (status is not None and status != "ok"):
            return True
        pfm = getattr(item, "proteoform_pass_count", getattr(item, "pfm", 1))
        return pfm is None or pfm <= 0

    @classmethod
    def _is_valid_shift_source(cls, item: Any) -> bool:
        """Return True only when a trial/result completed normally and is valid at 1% FDR."""
        if getattr(item, "fdr_anomaly", False) or cls._has_failed_outcome(item):
            return False
        diag = getattr(item, "diagnostic_metrics", None)
        eff_fdr = getattr(item, "effective_fdr", None)
        if eff_fdr is None and isinstance(diag, dict):
            eff_fdr = diag.get("effective_fdr")
        return eff_fdr is None or float(eff_fdr) <= 0.015

    def _extract_shift_masses(self, item: Any, ptm_evidence: Any) -> tuple[str, list[float]]:
        """Read unexpected shift masses for one Trial/ToppicResult alongside its trial_id."""
        tsv = getattr(item, "result_tsv", "") or ""
        wdir = getattr(item, "work_dir", None)
        tid = str(getattr(item, "trial_id", "") or (str(wdir) if wdir is not None else tsv))
        if not self._is_valid_shift_source(item):
            return tid, []
        if tsv and self._run_roots():
            try:
                return tid, ptm_evidence.parse_proteoform_tsv(Path(tsv), roots=(self.work_root,))
            except (beneath_io.BeneathPathError, FileNotFoundError, OSError):
                return tid, []
        if wdir is not None:
            return tid, self._shift_masses_in_dir(Path(wdir), ptm_evidence)
        return tid, []

    def _read_shift_evidence(self, state: RunState, results: list[Any]) -> None:
        """Read shift evidence per unique trial_id without cross-trial count stacking."""
        try:
            from topdown_agent.runtime.experimentalist import ptm_evidence

            min_occ = self.effective_ptm_min_occurrences
            if self.ptm_min_occurrences is not None:
                state.metric_history["_ptm_min_occurrences"] = min_occ
            by_trial = {
                tid: ptm_evidence.deserialize_shift_masses(vals)
                for tid, vals in (state.metric_history.get("_shift_masses_by_trial") or {}).items()
            }
            added = False
            for res in results:
                tid, masses = self._extract_shift_masses(res, ptm_evidence)
                if masses:
                    by_trial[tid], added = ptm_evidence.deserialize_shift_masses(masses), True
            if added:
                state.metric_history["_shift_masses_by_trial"] = {
                    tid: ptm_evidence.serialize_shift_masses(vals) for tid, vals in by_trial.items()
                }
                state.metric_history["_shift_masses"] = [float(m) for m in max(by_trial.values(), key=len)]
                ev = ptm_evidence.summarize_by_trial(by_trial, min_occurrences=min_occ)
                state.metric_history["_shift_evidence"] = ev.as_prompt_block(min_occurrences=min_occ)
                state.metric_history["_shift_ptm_candidates"] = ptm_evidence.recommend(ev, min_occurrences=min_occ)
        except Exception:  # evidence is advisory; never fail a cycle over it
            logger.warning("execute: shift-evidence readout failed", exc_info=True)

    # ------------------------------------------------------ bootstrap/finalize
    async def bootstrap(self, state: RunState) -> dict[str, Any]:
        """Measure the baseline before any reasoning stage runs.

        Every later result is compared against the same protocol's defaults, and
        the depth gate reads it: a sample with too few identifications at the
        defaults is not tuned at all.
        """
        with self._exec_scope():
            self._check_identity()
            ledger = T.Ledger(state.trials)
            split = self.selection_split
            base = self.baseline_config()
            existing = ledger.find(base, split)
            if existing is None:
                work = self.work_root / "cycle_00000" / f"baseline-{split}"
                res, trial = await asyncio.to_thread(
                    self._run_trial, base, split, work, 0, "p-baseline", within_run=True,
                )
                trial.role = "baseline"
                ledger.add(trial)
                if res.proteoform_pass_count is None:
                    raise RuntimeError(
                        f"baseline search failed (rc={res.returncode}): {res.stderr[-300:]}"
                    )
                self._fold(state, res, trial)
                existing = trial
            state.baseline_id = existing.trial_id
            tol = float(existing.config.get("toppic", {}).get("mass_error_tolerance", 10))
            state.evidence["mass_error"] = E.mass_error_evidence(
                existing.result_tsv, tol, roots=self._run_roots(),
            )
            if self.ptm_min_occurrences is not None:
                state.metric_history["_ptm_min_occurrences"] = self.effective_ptm_min_occurrences
            if existing.result_tsv:
                self._read_shift_evidence(state, [existing])
            self._load_ptm_prior(state)
            pfm = existing.pfm or 0.0
            state.depth_gate_tripped = self.depth_gate > 0 and pfm < self.depth_gate
            return {"baseline_pfm": pfm, "split": split, "depth_gate": self.depth_gate,
                    "depth_gate_tripped": state.depth_gate_tripped}

    def _load_ptm_prior(self, state: RunState) -> None:
        """Load an on-disk UniProt PTM prior snapshot into state.evidence when present."""
        if not self._run_roots():
            return
        from topdown_agent.runtime.experimentalist.ptm_prior import PtmPriorSnapshot
        snap = PtmPriorSnapshot.load_if_present(self.work_root)
        if snap is not None:
            ids = snap.variable_ptm_ids()
            if ids:
                state.evidence["ptm_prior"] = ids

    def _check_identity(self, *, require_existing: bool = False) -> None:
        """Refuse to resume a run whose inputs, binaries or protocol changed.

        The ledger's trials are compared with each other by pairing; a resumed
        run searching another FASTA, another input or with another binary would
        pair across them and never notice. Written on the first start.
        """
        ident = json.loads(json.dumps(self.run_identity(), sort_keys=True, default=str))
        try:
            before_text = run_io.read_text_beneath(self.work_root, "RUN_IDENTITY.json")
        except FileNotFoundError:
            before_text = None
        if before_text is not None:
            try:
                before = json.loads(before_text)
            except ValueError:
                before = None
            if before is not None and before != ident:
                changed = sorted(k for k in set(before) | set(ident) if before.get(k) != ident.get(k))
                raise RuntimeError(
                    "resume refused: this run's " + ", ".join(changed) + " differ from the "
                    "run it resumes (see RUN_IDENTITY.json); start a new run instead")
            if before is not None:
                return
        if require_existing:
            raise RuntimeError("run identity is missing or unreadable; verification cannot be compared")
        beneath_io.ensure_root_dir(self.work_root)
        beneath_io.write_text_atomic(
            self.work_root, "RUN_IDENTITY.json", json.dumps(ident, indent=2, sort_keys=True), mode=0o644,
        )

    async def _verify_holdout(
        self,
        state: RunState,
        base: T.Trial,
        inc: T.Trial,
        decision: dict[str, Any],
        guards: tuple[Any, Any],
    ) -> tuple[T.Trial | None, dict[str, Any] | None]:
        search_blocked, unverified = guards
        roots = self._run_roots()
        if reason := await search_blocked(base, "B"):
            return None, unverified(reason)
        vb = await self._verify(state, base, "baseline")
        decision["baseline_heldout"] = vb.pfm
        if reason := await search_blocked(inc, "B"):
            return None, unverified(reason)
        vi = await self._verify(state, inc, "incumbent")
        if (vb.split != "B" or vi.split != "B" or vb.fingerprint != base.fingerprint
                or vi.fingerprint != inc.fingerprint):
            raise RuntimeError("verification trials do not match the held-out configurations")
        decision.update(baseline_heldout=vb.pfm, incumbent_heldout=vi.pfm, adopt_p=ADOPT_HELDOUT_P)
        decision["baseline_heldout_result_tsv"] = existing_file_beneath(vb.result_tsv, roots=roots)
        decision["incumbent_heldout_result_tsv"] = existing_file_beneath(vi.result_tsv, roots=roots)
        hp, ann_ok, ann_hp = None, False, None
        if vb.pfm is not None and vi.pfm is not None and vb.result_tsv and vi.result_tsv:
            hp = E.mcnemar(E.passing_keys(vb.result_tsv, roots=roots), E.passing_keys(vi.result_tsv, roots=roots))
            ann_fields, ann_ok, ann_hp = ptm_ev.heldout_annotation_verdict(
                vb, vi, hp, roots=roots, adopt_p=ADOPT_HELDOUT_P,
            )
            decision.update(heldout_paired=hp, heldout_resolvable=E.resolvable(hp), **ann_fields)
        if vb.pfm is None or vi.pfm is None or hp is None:
            decision.update(decision="unverified", reason="a verification search failed")
            return base, None
        if _suspect_topfd_gain(vb, vi):
            decision.update(
                decision="default", heldout_gain=vi.pfm - vb.pfm, suspect=True,
                reason=("held-out gain came with a rise in isotope-shifted identifications "
                        f"({vb.diagnostics.get('isotope_error_fraction', 0):.2f} → "
                        f"{vi.diagnostics.get('isotope_error_fraction', 0):.2f}); not adopted"),
            )
            return base, None
        return self._apply_heldout_adoption(decision, (base, inc), (vb, vi), hp, (ann_ok, ann_hp)), None

    @staticmethod
    def _apply_heldout_adoption(
        decision: dict[str, Any], candidates: tuple[T.Trial, T.Trial], heldout: tuple[T.Trial, T.Trial],
        hp: dict[str, Any], ann: tuple[bool, dict[str, Any] | None],
    ) -> T.Trial:
        base, inc = candidates
        vb, vi = heldout
        ann_ok, ann_hp = ann
        assert vb.pfm is not None and vi.pfm is not None
        if vi.pfm > vb.pfm and hp["delta"] > 0 and hp["p_gain"] <= ADOPT_HELDOUT_P:
            adopted, msg = inc, (f"incumbent beat the baseline on the held-out half "
                                 f"(+{hp['gained']}/−{hp['lost']}, one-sided exact p={hp['p_gain']:.3g})")
        elif ann_ok and ann_hp is not None:
            adopted, msg = inc, (f"incumbent showed held-out annotation gain (+{ann_hp['gained']}/−{ann_hp['lost']} "
                                 f"dictionary named PTMs, one-sided exact p={ann_hp['p_gain']:.3g})")
        elif vi.pfm > vb.pfm:
            adopted, msg = base, (f"held-out gain not resolved (+{hp['gained']}/−{hp['lost']}, "
                                  f"p={hp['p_gain']:.3g} > {ADOPT_HELDOUT_P}): defaults kept")
        else:
            adopted, msg = base, "incumbent won on the selection half but not on the held-out half (selection bias)"
        decision.update(decision="tuned" if adopted is inc else "default", heldout_gain=vi.pfm - vb.pfm, reason=msg)
        return adopted

    async def _finalize_full_run(
        self,
        state: RunState,
        base: T.Trial,
        adopted: T.Trial,
        decision: dict[str, Any],
        guards: tuple[Any, Any],
    ) -> dict[str, Any] | None:
        search_blocked, unverified = guards
        ledger = T.Ledger(state.trials)
        roots = self._run_roots()
        final = ledger.find(adopted.config, "full")
        if final is None:
            if reason := await search_blocked(adopted, "full"):
                return unverified(reason)
            # One directory per adopted trial: a resumed run adopting another config won't reuse old TSVs.
            work = self.work_root / "final" / adopted.trial_id
            res, final = await asyncio.to_thread(
                self._run_trial, adopted.config, "full", work, state.cycle_id, "final",
                False, 1, within_run=True,
            )
            final.role = "final"
            ledger.add(final)
            state.cpu_hours_used += res.cpu_seconds / 3600.0
            if self._finalize_checkpoint is not None:
                self._finalize_checkpoint()
        decision["final_full_pfm"] = final.pfm
        decision["final_trial_id"] = final.trial_id
        decision["final_work_dir"] = final.work_dir
        decision["final_full_result_tsv"] = existing_file_beneath(final.result_tsv, roots=roots)
        default_full = ledger.find(base.config, "full")
        decision["default_full_result_tsv"] = (
            existing_file_beneath(default_full.result_tsv, roots=roots) if default_full is not None else None
        )
        return None

    async def finalize(self, state: RunState) -> dict[str, Any]:
        """Decide what the run adopts, then leave a full-data result behind.

        With holdout validation the incumbent must beat the baseline on half B —
        spectra no selection looked at. A tie keeps the defaults: a change that
        buys nothing out of sample is not worth its risk.
        """
        with self._exec_scope():
            # Recheck the input and executable identities before using earlier trials.
            self._identity_cache = None
            self._check_identity(require_existing=True)
            roots = self._run_roots()
            ledger = T.Ledger(state.trials)
            base = ledger.get(state.baseline_id)
            inc = ledger.get(state.incumbent_id) or base
            if base is None or inc is None:
                state.verification = {"decision": "none", "reason": "no baseline was measured"}
                return state.verification

            decision: dict[str, Any] = {
                "validation": self.validation,
                "baseline_selection": base.pfm, "incumbent_selection": inc.pfm,
                "incumbent_config": inc.config, "baseline_config": base.config,
                **ptm_ev.selection_annotation_fields(base, inc, roots=roots),
            }

            async def search_blocked(trial: T.Trial, split: str) -> str:
                if self._finalize_guard is None:
                    return ""
                existing = ledger.find(trial.config, split, include_failed=split == "B")
                if existing is not None and (split != "B" or existing.role == "verify"):
                    return ""
                estimate = sum(trial.cost_seconds.values()) / 3600.0
                return await self._finalize_guard(estimate * (2 if split == "full" else 1))

            def unverified(reason: str) -> dict[str, Any]:
                decision.update(decision="unverified", reason=reason, adopted_config=base.config)
                if self.final_full_run:
                    decision["final_skipped"] = "verification was incomplete"
                state.verify_allowed = False
                state.adopted_config = base.config
                state.verification = decision
                return decision

            low_depth_exploratory = self._is_low_depth_exploratory(state, ledger)
            if state.depth_gate_tripped:
                decision.update(decision="default", reason=(
                    f"baseline {base.pfm:.0f} < depth gate {self.depth_gate} on split "
                    f"{base.split}: tuning on this few identifications selects on noise"))
                adopted = base
            elif T.config_fingerprint(T.normalize(inc.config)) == T.config_fingerprint(T.normalize(base.config)):
                decision.update(decision="default", reason="no configuration beat the baseline during selection")
                if low_depth_exploratory:
                    decision["low_depth_exploratory"] = True
                adopted = base
            elif self.validation == "holdout" and not state.verify_allowed:
                # Too little wall budget is left for the held-out searches. Say so and keep
                # the defaults: an unverified winner is not adopted, and not reported as checked.
                decision.update(decision="unverified", reason=(
                    "not verified: the wall-clock budget left too little time for the held-out "
                    "verification; the best configuration found is reported but not adopted, "
                    "defaults kept"))
                adopted = base
            elif self.validation == "holdout":
                adopted_or_none, early = await self._verify_holdout(
                    state, base, inc, decision, (search_blocked, unverified),
                )
                if early is not None:
                    return early
                assert adopted_or_none is not None
                adopted = adopted_or_none
            elif low_depth_exploratory:
                decision.update(
                    decision="tuned",
                    low_depth_exploratory=True,
                    replace_p=self.LOW_DEPTH_REPLACE_P,
                    reason=(
                        f"validation=none (low-depth exploratory selection, "
                        f"p_gain <= {self.LOW_DEPTH_REPLACE_P:.2f}): selected and reported on "
                        f"all spectra, unverified on held-out spectra"
                    ),
                )
                adopted = inc
            else:
                b_n = decision.get("baseline_selection_named_ptm") or 0
                i_n = decision.get("incumbent_selection_named_ptm") or 0
                note = "annotation gain: " if (inc.pfm == base.pfm and i_n > b_n) else ""
                decision.update(decision="tuned", reason=f"validation=none: {note}selected and reported on all spectra")
                adopted = inc

            decision["adopted_config"] = adopted.config
            state.adopted_config = adopted.config
            if (self.final_full_run and self.validation == "holdout" and state.verify_allowed
                    and decision["decision"] != "unverified"):
                if early := await self._finalize_full_run(
                    state, base, adopted, decision, (search_blocked, unverified),
                ):
                    return early
            elif self.final_full_run and self.validation == "holdout":
                decision["final_skipped"] = ("verification was incomplete" if state.verify_allowed
                                             else "wall-clock budget left too little time for the full-data run")
            elif self.validation != "holdout":
                decision["final_full_pfm"] = adopted.pfm
                decision["final_trial_id"] = adopted.trial_id
                decision["final_work_dir"] = adopted.work_dir
                decision["final_full_result_tsv"] = existing_file_beneath(adopted.result_tsv, roots=roots)
                decision["default_full_result_tsv"] = (
                    existing_file_beneath(base.result_tsv, roots=roots) if base.split == adopted.split else None
                )
            state.verification = decision
            return decision

    async def _verify(self, state: RunState, trial: T.Trial, label: str) -> T.Trial:
        ledger = T.Ledger(state.trials)
        done = ledger.find(trial.config, "B", include_failed=True)
        if done is not None and done.role == "verify":
            return done
        work = self.work_root / "verify" / f"{label}-{trial.trial_id}"
        res, vt = await asyncio.to_thread(self._run_trial, trial.config, "B", work,
                                          state.cycle_id, f"verify-{label}", None, 1, within_run=True)
        vt.role = "verify"
        vt.parent_id = trial.trial_id
        ledger.add(vt)
        state.cpu_hours_used += res.cpu_seconds / 3600.0
        if self._finalize_checkpoint is not None:
            self._finalize_checkpoint()
        return vt

    # ------------------------------------------------------------ one trial
    @staticmethod
    def _record_trial_outcome(trial: T.Trial, res: "ToppicResult", trial_root: Path) -> None:
        trial.status = "ok" if res.proteoform_pass_count is not None else (
            "timeout" if res.stderr == "timeout" else "failed")
        trial.pfm = float(res.proteoform_pass_count) if res.proteoform_pass_count is not None else None
        trial.ptm_masses_recovered = res.ptm_masses_recovered
        trial.pfm_std = res.pfm_std
        diag = res.diagnostic_metrics
        trial.decoy_hits = int(diag["decoy_hits"]) if "decoy_hits" in diag else None
        trial.effective_fdr = diag.get("effective_fdr")
        trial.diagnostics = {k: float(v) for k, v in diag.items()}
        tsv = Path(res.result_tsv) if res.result_tsv else None
        if tsv is not None and trial.status == "ok":
            trial.result_tsv = str(tsv)
            iso = E.isotope_error_fraction(tsv, roots=(trial_root,))
            if iso is not None:
                trial.diagnostics["isotope_error_fraction"] = iso
        ptm_ev.populate_trial_annotations(trial, tsv, roots=(trial_root,))
        if trial.status != "ok":
            trial.note = res.stderr[-300:]

    def _run_trial(
        self, config: T.Config, split: str, work: Path, cycle_id: int,
        proposal_id: str, skip_html: bool | None = None, reps: int | None = None,
        concurrency: int = 1, *, within_run: bool = False,
    ) -> tuple[ToppicResult, T.Trial]:
        """Run one configuration on one split and record it in a Trial.

        The ledger gets the configuration TopPIC actually runs with: a PTM
        strategy that rewrites num_shift is resolved first, so the fingerprint,
        the attribution and the command line agree. A strategy that would
        override a pinned knob fails the trial instead of running something else.
        ``concurrency`` is how many trials run at once; the cores are shared out.
        """
        trial = T.Trial(
            trial_id=f"t-{uuid.uuid4().hex[:8]}", cycle_id=cycle_id,
            config=config, split=split, work_dir=str(work),
        )
        trial_root = self.work_root if within_run else _trial_root(self.work_root, work)
        with self._exec_scope(trial_root):
            if (staging._link(work) or not staging.is_within_nofollow(
                    trial_root, work / "config.json", allow_root=False)):
                trial.status, trial.note = "failed", f"trial directory escapes work root: {work}"
                return self._failed(proposal_id, cycle_id, config, work, trial.note, 0.0), trial
            ensure_dir_beneath(trial_root, beneath_io.rel_from_path(trial_root, work, allow_root=True))
            try:
                config = effective_config(config, self.fixed_params)
            except ValueError as exc:
                trial.status, trial.note = "failed", str(exc)
                return self._failed(proposal_id, cycle_id, config, work, str(exc), 0.0), trial
            trial.config = config
            _write_trial_config(work, config, split)
            incompatible = self._option_compatibility(config, work, skip_html, concurrency)
            if incompatible is not None:
                trial.status, trial.note = incompatible
                res = self._failed(proposal_id, cycle_id, config, work, trial.note, 0.0)
                return replace(res, returncode=-2 if trial.status == "skipped" else -1,
                               split=split, trial_id=trial.trial_id), trial
            res = self._run_one(config, split, work, cycle_id, proposal_id, trial, skip_html, reps,
                                concurrency)
            self._record_trial_outcome(trial, res, trial_root)
            return res, trial

    def _prepare_trial_input(
        self, source: Path, split: str, work: Path,
    ) -> tuple[Path, bool, tuple[Path | None, ...]]:
        topfd_mode = "topfd" in self.pipeline_tools
        explicit_feature = None if topfd_mode else (self.feature_path or self._guess_feature_path())
        allowed_inputs = (self.msalign_path, explicit_feature)
        if split in ("A", "B"):
            read_src = resolve_trusted_input(source, self.work_root, allowed_inputs)
            staged_feat = source.with_suffix(".feature")
            read_feat = None
            if not topfd_mode:
                read_feat = (
                    resolve_trusted_input(staged_feat, self.work_root, allowed_inputs)
                    if os.path.lexists(staged_feat) else explicit_feature
                )
            elif os.path.lexists(staged_feat):
                read_feat = resolve_trusted_input(staged_feat, self.work_root, allowed_inputs)
            ms_int = is_internal_path(read_src, roots=(self.work_root,))
            feat_int = read_feat is not None and is_internal_path(read_feat, roots=(self.work_root,))
            src_roots = (self.work_root,) if (ms_int or feat_int) else ()
            # Concurrent candidates split the same artifact; one writer at a time.
            with self._lock_for(f"split:{source}"):
                source = split_msalign(
                    read_src, source.parent / "split", self.split_salt,
                    self._split_groups(read_src, src_roots=src_roots),
                    feature_path=read_feat, src_roots=src_roots,
                ).paths[split]
        msalign_in_work = work / source.name
        stage_feat = (
            None if (topfd_mode or split in ("A", "B") or os.path.lexists(source.with_suffix(".feature")))
            else explicit_feature
        )
        has_feature = stage_trial_inputs(
            work, source, self.work_root, allowed_inputs, feature_path=stage_feat,
        )
        return msalign_in_work, has_feature, allowed_inputs

    def _score_and_analyze_proteoform(
        self, report_dir: Path, pf_file: Path | None, split: str,
    ) -> tuple[FdrScore | None, int | None, dict[str, float]]:
        if pf_file is None:
            return None, None, {}
        with open_confined_fd_path(report_dir, pf_file.name) as fd_path:
            with open(fd_path, encoding="utf-8", errors="replace") as fh:
                fdr_score = score_fdr_stream(fh)
                fh.seek(0)
                ann = ptm_ev.summarize_proteoform_annotations_stream(fh)
            report = None
            try:
                report = analyze_proteoform_tsv(fd_path)
            except Exception:  # noqa: BLE001 — discovery must never break execution
                report = None
            if report is not None and split != "B":
                self.open_search.add_report(report)
            diag = parse_all_metrics_path(fd_path)
            diag["named_ptm_proteoform_count"] = float(ann.named_ptm_proteoform_count)
            diag["unknown_shift_proteoform_count"] = float(ann.unknown_shift_proteoform_count)
        return fdr_score, (len(report.recovered) if report is not None else None), diag

    def _run_one(
        self, config: T.Config, split: str, work: Path, cycle_id: int,
        proposal_id: str, trial: T.Trial, skip_html: bool | None, reps: int | None = None,
        concurrency: int = 1,
    ) -> "ToppicResult":
        topfd_seconds = 0.0
        topfd_diag: dict[str, float] = {}
        _validate_if_lexists(self.fasta_path)
        # ---- resolve the spectra this trial searches
        if "topfd" in self.pipeline_tools:
            if self.mzml_path is None or self.topfd_runner is None:
                return self._failed(proposal_id, cycle_id, config, work,
                                    "mode needs mzml_path and a topfd runner", 0.0)
            deconv = self._topfd_artifact(config.get("topfd", {}), concurrency)
            topfd_seconds = deconv.seconds
            topfd_diag = deconv.diagnostics
            trial.cost_seconds["topfd"] = deconv.seconds
            trial.cached["topfd"] = deconv.cached
            trial.artifact = {"topfd_key": deconv.key, "msalign_sha": deconv.sha}
            if deconv.msalign is None:
                failed = self._failed(proposal_id, cycle_id, config, work,
                                      f"topfd produced no msalign: {deconv.error}", topfd_seconds)
                return (replace(failed, returncode=deconv.returncode, option_rejected=True)
                        if deconv.option_rejected else failed)
            source = deconv.msalign
        else:
            if self.msalign_path is None:
                return self._failed(proposal_id, cycle_id, config, work,
                                    "no msalign configured", 0.0)
            source = self._toppic_input()
        msalign_in_work, has_feature, allowed_inputs = self._prepare_trial_input(source, split, work)
        # ---- TopPIC
        op_args = apply_fdr_policy(dict(config.get("toppic", {})))
        built = _build_args(op_args, work_dir=work)
        # toppic aborts if no TopFD feature file exists unless told so explicitly.
        if not has_feature and "--no-topfd-feature" not in built:
            built.append("--no-topfd-feature")
        # Selection and verification searches are read by the sweep, not by a
        # person; only the final run of the adopted configuration keeps its pages.
        if skip_html is not False:
            built.append("--skip-html-folder")
        # The operator may skip pages for every search (TOPPIC_EXTRA_ARGS); the
        # flag given twice is a usage error that fails the search.
        built.extend(a for a in self.extra_args
                     if not (a in ("--skip-html-folder", "-g") and "--skip-html-folder" in built))
        built.extend(_thread_args(built, self.physical_cores, concurrency))
        missing = _missing_options(self.runner, built)
        if missing:
            return self._failed(proposal_id, cycle_id, config, work,
                                f"toppic: required execution options unsupported: {', '.join(sorted(missing))}",
                                topfd_seconds)
        recorded_args = _sanitize_toppic_args(built)
        # Confirmation protocol: search 0 always runs on the whole input of the
        # split — its count is the trial's score and its table is what paired
        # comparisons read. Searches 1..n-1 run on seeded spectrum subsamples
        # (the same spectrum ids for every configuration) and only give the
        # noise band. Verification and the final full-data search run once.
        n_reps = reps if reps is not None else max(1, self.confirmation_runs)
        subsample_ok = 0.0 < self.confirmation_subsample < 1.0
        msalign_name = msalign_in_work.name
        msalign_stem = msalign_in_work.stem
        pfm_values: list[int] = []
        fdr_scores: list = []
        toppic_seconds = 0.0
        report_dir = work
        first_run_res = None
        for i in range(n_reps if subsample_ok else 1):
            if i > 0:
                rwork = work / f"rep_{i:02d}"
                beneath_io.mkdir_p(work, rwork.name, mode=0o755)
                sub_src = resolve_trusted_input(msalign_in_work, self.work_root, allowed_inputs)
                _subsample_msalign(
                    sub_src, rwork / msalign_name, self.confirmation_subsample, seed=i,
                    src_roots=(self.work_root,) if sub_src == msalign_in_work else (),
                )
                for extra in (*list_matching_paths(work, "*.feature"), work / "ptm_mod.txt",
                              work / "local_ptm_mod.txt"):
                    if os.path.lexists(extra):
                        resolve_trusted_input(extra, self.work_root, allowed_inputs)
                        stage_or_verify_link(rwork / extra.name, extra, self.work_root, allowed_inputs)
            else:
                rwork = work
            # A restart may leave an incomplete index, and another trial may be
            # using the same source. Give this search a fresh database entry.
            context = staging.indexed_database_context(self.fasta_path, rwork)
            try:
                trial_root = _trial_root(self.work_root, work)
                _validate_if_lexists(self.fasta_path)
                with staging.run_scope(trial_root, (self.fasta_path,), None, {}):
                    staged_db = staging.stage_indexed_database(self.fasta_path, rwork, root=trial_root)
            except (OSError, staging.StagingNoSpace) as exc:
                logger.warning("    toppic database staging failed: %s | %s", exc, context)
                return self._failed(proposal_id, cycle_id, config, work,
                                    f"database staging failed: {exc} | {context}", topfd_seconds)
            cmd = ["toppic", *built, staged_db.name, msalign_in_work.name]
            logger.info("    toppic launch [%s/%s]: %s", proposal_id, split, " ".join(cmd))
            _t = time.monotonic()
            remaining = self._wall_budget() if self._wall_budget is not None else None
            budget_limited = remaining is not None and remaining <= self.timeout_seconds
            timeout = min(self.timeout_seconds, remaining) if remaining is not None else self.timeout_seconds
            if timeout <= 0:
                raise WallBudgetExhausted("wall-clock budget exhausted before search")
            if i == 0:
                _record_trial_toppic_args(work, config, split, trial, recorded_args)
            try:
                run_res = self._run_measured(self.runner, cmd, rwork, timeout, "toppic")
            except subprocess.TimeoutExpired as exc:
                if budget_limited and getattr(exc, "idle_seconds", None) is None:
                    raise WallBudgetExhausted("wall-clock budget exhausted during search") from exc
                logger.warning("    toppic TIMEOUT after %ds (rep %d)", timeout, i)
                if i == 0:
                    trial.cost_seconds["toppic"] = time.monotonic() - _t
                    return ToppicResult(
                        proposal_id=proposal_id, cycle_id=cycle_id, params=_flat(config),
                        returncode=-1, stderr="timeout",
                        proteoform_pass_count=None, ptm_masses_recovered=None,
                        work_dir=work, cpu_seconds=topfd_seconds + (time.monotonic() - _t),
                        config=config, split=split, trial_id=trial.trial_id,
                        toppic_args=tuple(recorded_args),
                    )
                break
            toppic_seconds += time.monotonic() - _t
            if run_res.returncode != 0:
                current_index = os.path.lexists(staged_db.with_name(staged_db.name + "_idx"))
                detail = f"{context}; current_index_exists={current_index}"
                logger.warning("    toppic index context: %s", detail)
                output = "\n".join(part for part in (run_res.stdout, run_res.stderr) if part)
                if "index" in output.lower() or "_idx" in output.lower():
                    fields = "; ".join(context.rsplit("; ", 5)[1:5])
                    run_res = replace(run_res, stderr=(f"{run_res.stderr}\n{output[-120:]}\n"
                                      f"index context: {fields}; current_index_exists={current_index}"))
            if i == 0:
                first_run_res = run_res
                report_dir = rwork
            pf_file_i = _find_proteoform_tsv(rwork, msalign_stem)
            if pf_file_i is not None:
                fdr_scores.append(score_at_fixed_fdr(pf_file_i, roots=(rwork,)))
                pfm_values.append(fdr_scores[-1].pfm_at_1pct)
        trial.cost_seconds["toppic"] = toppic_seconds

        run_res = first_run_res
        pf_file = _find_proteoform_tsv(report_dir, msalign_stem)
        if run_res is not None and run_res.returncode != 0:
            pf_file = None                      # a crashed search's table is not a result
        fdr_score, ptm_recovered, diag = self._score_and_analyze_proteoform(report_dir, pf_file, split)
        if pf_file is None:
            diag = _parse_all_metrics(report_dir, msalign_stem)
        pf_count = fdr_score.pfm_at_1pct if fdr_score is not None else None
        band = pfm_values[1:] if pf_count is not None else []
        pfm_std = pstdev(band) if len(band) >= 2 else 0.0
        # The authoritative PFM is the fixed-FDR count; drop the analyzer's
        # header-cutoff one to avoid two conflicting "proteoform_pass_count" values.
        diag.pop("proteoform_pass_count", None)
        diag.update({f"topfd.{k}": v for k, v in topfd_diag.items()})
        if fdr_score is not None:
            diag["effective_fdr"] = fdr_score.effective_fdr
            diag["decoy_hits"] = float(fdr_score.decoy_hits)
        if pfm_std:
            diag["pfm_std"] = pfm_std
        fdr_anomaly = fdr_score is not None and (
            fdr_score.near_zero_id or fdr_score.effective_fdr > 0.015
        )
        logger.info(
            "    toppic [%s/%s] rc=%s pfm@1%%fdr=%s±%s eff_fdr=%s ptm_recovered=%s%s%s",
            proposal_id, split, run_res.returncode if run_res else "n/a", pf_count, round(pfm_std, 1),
            f"{fdr_score.effective_fdr:.3f}" if fdr_score else "n/a", ptm_recovered,
            " ⚠FDR-anomaly" if fdr_anomaly else "",
            f" stderr_tail={run_res.stderr[-200:]!r}" if run_res and run_res.returncode != 0 else "",
        )
        return ToppicResult(
            proposal_id=proposal_id, cycle_id=cycle_id, params=_flat(config),
            returncode=run_res.returncode if run_res else -1,
            stderr=(("\n".join(part for part in (run_res.stdout, run_res.stderr) if part)
                     if run_res.returncode != 0 else run_res.stderr)[-2000:] if run_res else ""),
            proteoform_pass_count=pf_count,
            ptm_masses_recovered=ptm_recovered,
            work_dir=work,
            diagnostic_metrics=diag,
            pfm_std=pfm_std,
            fdr_anomaly=fdr_anomaly,
            cpu_seconds=topfd_seconds + toppic_seconds,
            config=config, split=split, trial_id=trial.trial_id,
            option_rejected=_option_rejected(run_res.returncode, cmd, run_res.stdout, run_res.stderr)
            if run_res else False,
            result_tsv=str(pf_file) if pf_file is not None else "",
            toppic_args=tuple(recorded_args),
        )

    def _failed(self, proposal_id: str, cycle_id: int, config: T.Config, work: Path,
                reason: str, seconds: float) -> "ToppicResult":
        logger.warning("    trial %s failed: %s", proposal_id, reason)
        return ToppicResult(
            proposal_id=proposal_id, cycle_id=cycle_id, params=_flat(config),
            returncode=-1, stderr=reason, proteoform_pass_count=None,
            ptm_masses_recovered=None, work_dir=work, cpu_seconds=seconds,
            config=config,
        )

    def _split_groups(self, reference: Path, *, src_roots: tuple[Path, ...] = ()) -> dict[str, str]:
        """The spectrum → precursor-group map every split of this run uses.

        Taken from the first msalign split — the baseline's, since bootstrap
        runs first — and kept on disk so a resumed run splits identically.
        """
        with self._lock_for("split_groups"):
            try:
                return json.loads(run_io.read_text_beneath(self.work_root, "split_groups.json"))
            except (FileNotFoundError, OSError, ValueError):
                pass
            groups = group_map(reference, src_roots=src_roots)
            beneath_io.ensure_root_dir(self.work_root)
            beneath_io.write_text_atomic(self.work_root, "split_groups.json", json.dumps(groups), mode=0o644)
            return groups

    def _toppic_input(self) -> Path:
        """The configured msalign, staged with its feature table under one name
        so TopPIC (and the splitter) find the sibling `X_ms2.feature`."""
        assert self.msalign_path is not None
        src = self.msalign_path
        stage = self.work_root / "inputs"
        staged = stage / src.name
        feature_src = self.feature_path or self._guess_feature_path()
        sources = (src, feature_src) if feature_src is not None else (src,)
        with self._lock_for("inputs"), staging.run_scope(self.work_root, sources, None, {}):
            if not staging.is_within_nofollow(self.work_root, staged, allow_root=False):
                raise staging.RemovalRefused(f"input staging escapes work root: {stage}")
            for source in sources:
                _validate_if_lexists(source)
            ensure_dir_beneath(self.work_root, "inputs")
            for source, target in ((src, staged), (feature_src, staged.with_suffix(".feature"))):
                if source is None or not os.path.lexists(source):
                    continue
                if os.path.lexists(target):
                    if target.is_symlink() and staging.pipeline_mode() != "copy" and target.samefile(source):
                        continue
                    staging.replace_staged(
                        target, source, lambda t, source=source: staging.copy_path(source.resolve(), t),
                        output_root=self.work_root, manifest=staging.created_manifest(self.work_root))
                else:
                    staging.pipeline_link_or_copy(source.resolve(), target)
        return staged

    def _guess_feature_path(self) -> Path | None:
        if not self.msalign_path or not self.msalign_path.name:
            return None
        guess = self.msalign_path.with_suffix(".feature")
        return guess if os.path.lexists(guess) else None

    # ---------------------------------------------------------------- TopFD
    def _topfd_artifact(self, topfd_params: dict[str, Any], concurrency: int = 1) -> _Deconv:
        """Deconvolute once per distinct TopFD configuration.

        The artifact directory is keyed by the normalized parameters and by the
        identity of what produced it (the mzML's content fingerprint, the TopFD
        binary, the extra flags), so two spellings of the same configuration
        share it, a resumed run finds it again, and a replaced input or binary
        does not. TopFD runs in a scratch directory; the output is published by
        renaming it into place only after it checks out: exit code 0, the
        `<stem>_ms2.msalign` and `_ms2.feature` TopFD 1.8 writes, and as many
        spectrum blocks as the header's MS/MS scan count. A cache hit is
        re-checked against the recorded identity and spectra hash. A run that
        is ended or whose output does not check out keeps its scratch directory
        (named in the error) so what it did write is there for diagnosis.
        """
        assert self.mzml_path is not None and self.topfd_runner is not None
        norm = T.normalize({"topfd": topfd_params}, ("topfd",))["topfd"]
        identity = self._topfd_identity()
        key = topfd_idempotency_key(json.dumps(identity, sort_keys=True), norm)
        art = self.work_root / "artifacts" / "topfd" / key
        with self._lock_for(key):
            done = _read_done(art, identity, verified=key in self._deconv_cache)
            if done is not None:
                self._deconv_cache[key] = done.msalign
                logger.info("    topfd cache HIT (%s) — reusing %s", key[:8], done.msalign.name)
                return _Deconv(msalign=done.msalign, cached=True, diagnostics=done.diagnostics,
                               key=key, sha=done.sha)
            self._deconv_cache.pop(key, None)
            if not staging.is_within_nofollow(self.work_root, art, allow_root=False):
                raise staging.RemovalRefused(f"artifact escapes work root: {art}")
            scratch = art.with_name(f"{key}.tmp-{uuid.uuid4().hex[:8]}")
            ensure_dir_beneath(self.work_root, f"artifacts/topfd/{scratch.name}")
            mzml_in = scratch / self.mzml_path.name
            staging.pipeline_link_or_copy(self.mzml_path.resolve(), mzml_in)
            args = [*_build_topfd_args(norm), "--skip-html-folder", *self.topfd_extra_args]
            cmd = ["topfd", *args, *_thread_args(args, self.physical_cores, concurrency), mzml_in.name]
            ms1_scans = self._ms1_scans()
            estimate = topfd_estimate_seconds(ms1_scans)
            expected = (f"{ms1_scans} MS1 scans, expected {estimate[0] / 60:.0f}-{estimate[1] / 60:.0f} min "
                        f"(rate measured on the reference host)")
            logger.info("    topfd launch [%s]: %s", key[:8], " ".join(cmd))
            logger.info("    topfd estimate [%s]: %s; ended after %s s without progress, "
                        "%s s in all", key[:8], expected, self.topfd_stall_seconds(),
                        self.topfd_timeout_seconds)
            t0 = time.monotonic()
            try:
                res = self._run_measured(self.topfd_runner, cmd, scratch, self.topfd_timeout_seconds,
                                         "topfd", ms1_scans=ms1_scans, estimated_seconds=list(estimate))
            except subprocess.TimeoutExpired as exc:
                how = exc.describe() if isinstance(exc, StageTimedOut) else (
                    f"timeout after {self.topfd_timeout_seconds} seconds")
                logger.error("topfd stage %s; %s; partial output kept in %s; resources: %s",
                             how, expected, scratch, self.work_root / "stage-diagnostics.jsonl")
                return _Deconv(msalign=None, seconds=time.monotonic() - t0, key=key,
                               partial_dir=str(scratch),
                               error=f"topfd {how}; {expected}; partial output kept in {scratch}")
            seconds = time.monotonic() - t0
            produced = scratch / f"{self.mzml_path.stem}_ms2.msalign"
            problem = _topfd_output_problem(res.returncode, produced)
            if problem:
                detail = "\n".join(part for part in (res.stdout, res.stderr) if part)
                return _Deconv(msalign=None, seconds=seconds, key=key, partial_dir=str(scratch),
                               error=f"{problem}; output kept in {scratch}; {detail[-2000:]}",
                               returncode=res.returncode,
                               option_rejected=_option_rejected(res.returncode, cmd, res.stdout, res.stderr))
            diag = _topfd_diagnostics(produced, mzml_path=self.mzml_path, roots=(scratch,))
            sha = _spectra_sha(produced, roots=(scratch,))
            beneath_io.write_text_atomic(scratch, "DONE.json", json.dumps({
                "params": norm, "mzml": str(self.mzml_path), "msalign": produced.name,
                "seconds": seconds, "diagnostics": diag, "msalign_sha": sha,
                "identity": identity,
            }, indent=2, sort_keys=True), mode=0o644)
            if os.path.lexists(art):
                staging.remove_leftover(art, self.mzml_path, root=self.work_root)    # retain an unknown old attempt
            beneath_io.mkdir_p(self.work_root, "artifacts/topfd", mode=0o755)
            staging.fs.rename_noreplace(scratch, art, managed_root=self.work_root)
            msalign = art / produced.name
            self._deconv_cache[key] = msalign
            return _Deconv(msalign=msalign, seconds=seconds, diagnostics=diag, key=key, sha=sha)

    def topfd_stall_seconds(self) -> int | None:
        """The TopFD runner's progress window, when it has one."""
        return getattr(self.topfd_runner, "_stall_seconds", None)

    def _ms1_scans(self) -> int:
        """MS1 scans in the mzML (streamed once per run), for the estimate."""
        if self._ms1_scans_cache is None:
            from topdown_agent.service.facts import count_ms_scans
            assert self.mzml_path is not None
            try:
                self._ms1_scans_cache = count_ms_scans(self.mzml_path, 1)
            except OSError:
                self._ms1_scans_cache = 0
        return self._ms1_scans_cache

    def _run_measured(self, runner, cmd, cwd: Path, timeout: float, stage: str, **fields: Any):
        previous = read_diag_json_bytes(cwd)
        try:
            return runner.run(cmd, cwd=cwd, timeout=timeout)
        finally:
            current = read_diag_json_bytes(cwd)
            if current is not None and current != previous:
                record = json.loads(current)
                record.update(stage=stage, work_dir=str(cwd), **fields)
                beneath_io.ensure_root_dir(self.work_root)
                # Trials can run concurrently. Keep each complete JSON line together.
                with self._lock_for("stage-diagnostics"):
                    run_io.append_text(
                        self.work_root, "stage-diagnostics.jsonl", json.dumps(record) + "\n", mode=0o644,
                    )

    def _topfd_identity(self) -> dict[str, Any]:
        """What besides the parameters decides a deconvolution's output."""
        if self._identity_cache is None:
            assert self.mzml_path is not None
            _validate_if_lexists(self.mzml_path)
            self._identity_cache = {
                "mzml": file_identity(self.mzml_path),
                "topfd": tool_identity(self.topfd_runner),
                "extra_args": list(self.topfd_extra_args),
            }
        return self._identity_cache

    def run_identity(self) -> dict[str, Any]:
        """Everything a resumed run must share with the run it resumes: inputs by
        content, tool binaries, and the evaluation protocol. Budgets and the
        proposer are not part of it — they may change between sessions."""
        with self._exec_scope():
            ident: dict[str, Any] = {
                "mode": self.mode, "validation": self.validation, "split_salt": self.split_salt,
                "fasta": file_identity(self.fasta_path),
                "toppic": tool_identity(self.runner),
                "fixed_params": self.fixed_params, "extra_args": list(self.extra_args),
                "confirmation_runs": self.confirmation_runs,
                "confirmation_subsample": self.confirmation_subsample,
            }
            # Absent key == default threshold, so identities of existing runs stay byte-identical.
            from topdown_agent.runtime.experimentalist.ptm_evidence import MIN_OCCURRENCES

            if self.effective_ptm_min_occurrences != MIN_OCCURRENCES:
                ident["ptm_min_occurrences"] = self.effective_ptm_min_occurrences
            if "topfd" in self.pipeline_tools and self.mzml_path is not None:
                ident["topfd_input"] = self._topfd_identity()
            elif self.msalign_path is not None and self.msalign_path.name:
                ident["msalign"] = file_identity(self.msalign_path)
                feature = self.feature_path or self._guess_feature_path()
                ident["feature"] = file_identity(feature) if feature is not None else None
            return ident


@dataclass(frozen=True, slots=True)
class ToppicResult:
    proposal_id: str
    cycle_id: int
    returncode: int
    stderr: str
    proteoform_pass_count: int | None
    work_dir: Path
    ptm_masses_recovered: int | None = None
    diagnostic_metrics: dict[str, float] = field(default_factory=dict)  # FR-11
    pfm_std: float = 0.0          # FR-3: std over confirmation_runs
    fdr_anomaly: bool = False     # FR-1 L2: near-0 ID / effFDR > 1.5%
    cpu_seconds: float = 0.0      # NFR-4: wall time for topfd+toppic this proposal
    # The parameters this search actually ran with (flat view). Reflect
    # attributes the cycle's effect to a knob, and without these it can only
    # guess a name.
    params: dict[str, Any] = field(default_factory=dict)
    config: dict[str, dict[str, Any]] = field(default_factory=dict)
    split: str = "full"
    trial_id: str = ""
    #: The proteoform table the count was read from (the whole-input search).
    result_tsv: str = ""
    option_rejected: bool = False
    toppic_args: tuple[str, ...] = ()

    @property
    def metrics(self) -> dict[str, int | None]:
        return {
            "proteoform_pass_count": self.proteoform_pass_count,
            "ptm_masses_recovered": self.ptm_masses_recovered,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "cycle_id": self.cycle_id,
            "returncode": self.returncode,
            "stderr": self.stderr,
            "proteoform_pass_count": self.proteoform_pass_count,
            "ptm_masses_recovered": self.ptm_masses_recovered,
            "work_dir": str(self.work_dir),
            "params": dict(self.params),
            "config": {t: dict(p) for t, p in self.config.items()},
            "split": self.split,
            "trial_id": self.trial_id,
            "pfm_std": self.pfm_std,
            "toppic_args": list(self.toppic_args),
        }
