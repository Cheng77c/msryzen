"""Auto-Sweep Runner CLI.

Usage:
    python -m topdown_agent.cli.run start --config <yaml> [--thread <id>] [--db <path>]
                                          [--outputs <dir>] [--max-cycles N]
    python -m topdown_agent.cli.run status <run-id> [--db <path>]
    python -m topdown_agent.cli.run pause <run-id> [--db <path>]
    python -m topdown_agent.cli.run resume <run-id> [--config <yaml>]
                                           [--db <path>] [--outputs <dir>]
    python -m topdown_agent.cli.run abort <run-id> [--db <path>]

The `start` and `resume` commands run the cycle loop in the foreground —
for 24h unattended runs use tmux/screen/systemd to detach.

`status`, `pause`, `abort` are quick SQLite queries / writes and exit fast
(< 200ms) so the running process can observe them at the next cycle boundary.

Where the store lives (design §2 — jobs.db has exactly one holding process):
  --backend URL  every store call goes to that backend (SweepManager always
                 spawns the runner this way; the backend holds jobs.db);
  --db PATH      the state database <state>/db-vN/jobs.db, opened here through
                 db.bootstrap — only when no backend holds its state directory;
                 otherwise refused with DataDirBusy. Without --db (and without
                 --backend) the deployment's state directory is used.

`start` runs for a conversation that has a workspace (--thread, else the
config's thread_id); without one it refuses before recording anything. Without
--outputs the run directory is in that workspace's .msryzen/runs/.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import yaml

from topdown_agent.db.bootstrap import SCHEMA_VERSION, open_state
from topdown_agent.path_bounds import PathBoundsError, check_ident, str_within
from topdown_agent.runtime import run_io, state_db
from topdown_agent.runtime.backend_lock import hold_data_dir
from topdown_agent.runtime.experimentalist import config as exp_config
from topdown_agent.runtime.experimentalist import runner_proc
from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager
from topdown_agent.runtime.experimentalist.config import RunConfig
from topdown_agent.runtime.experimentalist.controller import RunController, StubStage
from topdown_agent.runtime.experimentalist.factory import make_stages
from topdown_agent.runtime.experimentalist.heartbeat import heartbeat_thread
from topdown_agent.runtime.experimentalist.queue_gate import queue_directory, queue_slot, reserved_ticket
from topdown_agent.runtime.experimentalist.remote_store import RemoteExperimentalistStore
from topdown_agent.runtime.experimentalist.scratch import ScratchPad
from topdown_agent.runtime.experimentalist.stages.execute import (
    TOPFD_STALL_SECONDS,
    TOPFD_TIMEOUT_SECONDS,
    TOPPIC_TIMEOUT_SECONDS,
    SubprocessToppicRunner,
)
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore, RunState
from topdown_agent.runtime.store import JobStore
from topdown_agent.runtime.thread_store import ThreadStore
from topdown_agent.service import beneath_io
from topdown_agent.workspace import layout

logger = logging.getLogger(__name__)


#: Default wall-clock cap for a single search trial (7200 s = 2 h),
#: overridable per run via RunConfig.toppic_timeout_seconds or TOPPIC_TIMEOUT_SECONDS.
_DEFAULT_TOPPIC_TIMEOUT = TOPPIC_TIMEOUT_SECONDS


def _positive_seconds(env: dict[str, str] | None, name: str, default: int) -> int:
    """``env[name]`` as a positive number of seconds, else ``default``."""
    env = os.environ if env is None else env
    raw = env.get(name)
    if raw:
        try:
            value = int(raw)
        except ValueError:
            return default
        if value > 0:
            return value
    return default


def resolve_toppic_timeout(
    env: dict[str, str] | None = None,
    configured: int | None = None,
) -> int:
    """Seconds a single search trial may take before it is killed.

    Defaults to ``TOPPIC_TIMEOUT_SECONDS`` (7200 s) or ``configured`` from
    ``RunConfig.toppic_timeout_seconds``; ``TOPPIC_TIMEOUT_SECONDS`` in the
    environment overrides both when positive.
    """
    fallback = configured if configured is not None and configured > 0 else _DEFAULT_TOPPIC_TIMEOUT
    return _positive_seconds(env, "TOPPIC_TIMEOUT_SECONDS", fallback)


def resolve_topfd_timeout(env: dict[str, str] | None = None) -> int:
    """Seconds a deconvolution run may take in all (`TOPFD_TIMEOUT_SECONDS`, default six
    hours). Deconvolution used to share the search limit above, which a large mzML
    cannot meet on any thread count; its own limit is the progress window below."""
    return _positive_seconds(env, "TOPFD_TIMEOUT_SECONDS", TOPFD_TIMEOUT_SECONDS)


def resolve_topfd_stall_seconds(env: dict[str, str] | None = None) -> int:
    """Seconds a deconvolution run may go without progress — no line printed, no output
    file growing — before it is ended (`TOPFD_STALL_SECONDS`, default twenty minutes)."""
    return _positive_seconds(env, "TOPFD_STALL_SECONDS", TOPFD_STALL_SECONDS)


def resolve_tool_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """The environment the sweep's own tool subprocesses run with, merged with tool_service.toml [env]."""
    merged = dict(os.environ if env is None else env)
    try:
        from topdown_agent.service.service import ToolService

        for k, v in ToolService.auto().config.env.items():
            merged.setdefault(k, v)
    except Exception:
        pass
    return merged


def resolve_topfd_extra_args(env: dict[str, str] | None = None) -> tuple[str, ...]:
    """Operator thread count for the sweep's deconvolution runs (`TOPFD_THREADS`)."""
    env = os.environ if env is None else env
    override = env.get("TOPFD_THREADS")
    if override:
        try:
            return ("--thread-number", str(max(1, int(override))))
        except ValueError:
            pass
    return ()


def _configured_binary(tool: str) -> str | None:
    """The path the tool service would launch — ``tool_service.toml`` if one is
    discoverable, else the spec's shipped default."""
    try:
        from topdown_agent.service.service import ToolService

        return ToolService.auto().introspect(tool).binary
    except Exception:
        pass
    try:
        from topdown_agent.service.specs import TOOL_SPECS

        return TOOL_SPECS[tool].default_binary
    except Exception:
        return None


def resolve_tool_binary(tool: str, env: dict[str, str] | None = None) -> str:
    """Absolute path to launch ``tool`` with (env override, PATH, tool_service.toml, or bare name)."""
    env = os.environ if env is None else env
    if override := env.get(f"{tool.upper()}_BINARY"):
        return override
    if on_path := shutil.which(tool):
        return on_path
    if (configured := _configured_binary(tool)) and Path(configured).exists():
        return configured
    return tool


def resolve_toppic_extra_args(env: dict[str, str] | None = None) -> tuple[str, ...]:
    """Extra search-engine flags from TOPPIC_EXTRA_ARGS and TOPPIC_THREADS."""
    env = os.environ if env is None else env
    extra = tuple(env.get("TOPPIC_EXTRA_ARGS", "").split())
    if "--thread-number" in extra or "-u" in extra:
        return extra
    if override := env.get("TOPPIC_THREADS"):
        try:
            return (*extra, "--thread-number", str(max(1, int(override))))
        except ValueError:
            pass
    return extra


class CliError(Exception):
    """A command-line request the runner refuses; the message is printed."""


def _stub_mode() -> bool:
    return os.environ.get("STAGES_STUB") == "1" or os.environ.get("STAGES_MODE", "").lower() == "stub"


def _is_v2_harness(cfg: RunConfig) -> bool:
    return cfg.harness == "v2" or bool(cfg.program_name or cfg.pipeline or cfg.template or cfg.phases)


def _activate_models(args: argparse.Namespace):
    """Load and activate the state directory's models.yaml for the LLM stages.

    The runner is its own process, so the backend's activation does not reach it.
    No file leaves the models unconfigured (the stages degrade with
    ``not_configured``). Returns the ModelConfigError of an invalid file, else None.
    """
    if _stub_mode():
        return None
    from topdown_agent.config import preflight, settings
    from topdown_agent.models.config import ModelConfigError

    try:
        preflight.load_and_activate_models(_state_dir(args), env_getter=settings.secret_env)
    except ModelConfigError as exc:
        return exc
    return None


async def _end_for_invalid_models(
    store, cfg: RunConfig, outputs: Path, exc: Exception, *, insert: bool,
) -> None:
    """End the run visibly: results.json degradation, state INTERRUPTED, exit 2."""
    if insert:
        await store.insert_run(
            cfg.run_id, json.dumps(cfg.to_serializable_dict(), default=str), state="CREATED",
            outputs_dir=str(outputs), thread_id=cfg.thread_id,
        )
    beneath_io.ensure_root_dir(outputs)
    code = getattr(exc, "code", "MODEL_CONFIG_INVALID")
    payload = json.dumps({
        "run_id": cfg.run_id,
        "stop_reason": "model_config_invalid",
        "degradation": {"error_code": code, "error": str(exc)},
        "cycles": 0,
    }, indent=2)
    beneath_io.write_text_atomic(outputs, "results.json", payload, mkdir_parents=False)
    await store.update_run_state(cfg.run_id, "INTERRUPTED", expected_state="CREATED")
    raise CliError(str(exc))


def _make_stages(cfg: RunConfig, outputs_dir: Path) -> list:
    """Real 6-stage LLM pipeline bound to the run's dataset.

    STAGES_STUB=1 (or STAGES_MODE=stub) → no-op stubs for CI smoke/sanity.
    Otherwise the LLM pipeline (requires configured models in ``<state_dir>/config/models.yaml``).
    """
    if _stub_mode():
        return [StubStage(name=n) for n in
                ("gap", "hypothesize", "design", "acquire", "execute", "reflect")]
    scratch = ScratchPad(outputs_dir, cfg.run_id)
    extra = resolve_toppic_extra_args()
    tool_env = resolve_tool_env()
    # Inject the resolved binaries rather than letting the runners default to
    # the bare command — the sweep's subprocesses do not inherit the tool
    # service's binary configuration, only PATH.
    from topdown_agent.runtime.experimentalist import tool_roles

    search_tool = tool_roles.SEARCH_TOOL
    deconv_tool = tool_roles.DECONV_TOOL
    needs_topfd = deconv_tool in cfg.pipeline_tools
    return make_stages(
        fasta_path=cfg.fasta_path,
        msalign_path=cfg.dataset_path,
        feature_path=cfg.feature_path,
        work_root=outputs_dir,
        scratch=scratch,
        toppic_extra_args=extra,
        toppic_timeout_seconds=resolve_toppic_timeout(configured=cfg.toppic_timeout_seconds),
        toppic_runner=SubprocessToppicRunner(
            binary=resolve_tool_binary(search_tool), env=tool_env,
        ),
        topfd_runner=(
            SubprocessToppicRunner(binary=resolve_tool_binary(deconv_tool), env=tool_env,
                                   stall_seconds=resolve_topfd_stall_seconds())
            if needs_topfd else None
        ),
        topfd_extra_args=resolve_topfd_extra_args() if needs_topfd else (),
        topfd_timeout_seconds=resolve_topfd_timeout(),
        mzml_path=cfg.mzml_path if needs_topfd else None,
        confirmation_runs=cfg.confirmation_runs,  # FR-3
        confirmation_subsample=cfg.confirmation_subsample,
        mode=cfg.mode,
        validation=cfg.validation,
        split_salt=cfg.split_salt or cfg.run_id,
        fixed_params=cfg.fixed_params,
        depth_gate=cfg.effective_depth_gate,
        final_full_run=cfg.final_full_run,
        proposer=cfg.proposer, ptm_min_occurrences=cfg.ptm_min_occurrences, objective=cfg.objective,
    )


def _setup_runner_logging() -> None:
    """Stream INFO+ to stdout (Popen redirects → runner.log)."""
    import logging
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )


def _state_dir(args: argparse.Namespace) -> Path:
    """The state directory: the one holding ``--db``, else the deployment's."""
    if args.db is None:
        return state_db.state_dir()
    db = Path(args.db).expanduser()
    if db.name != "jobs.db" or db.parent.name != f"db-v{SCHEMA_VERSION}":
        raise CliError(f"--db must name the state database <state>/db-v{SCHEMA_VERSION}/jobs.db, got {db}")
    return db.parent.parent


@contextlib.asynccontextmanager
async def _open_store(args: argparse.Namespace):
    """The runner's store: the backend's (``--backend``), or the state opened here.

    Opening the state directly takes its one-holder lock first, so it is refused
    while a backend holds that directory.
    """
    if args.backend:
        yield RemoteExperimentalistStore(args.backend)
        return
    state = _state_dir(args)
    await asyncio.to_thread(hold_data_dir, state, role="sweep-cli")
    js = JobStore(await open_state(state))
    try:
        yield ExperimentalistStore(js)
    finally:
        await js.close()


def _heartbeat(args: argparse.Namespace, store: ExperimentalistStore | RemoteExperimentalistStore,
               run_id: str) -> contextlib.AbstractContextManager[None]:
    if args.backend:
        # One attempt per tick: a backend that is down just misses beats.
        hb = RemoteExperimentalistStore(args.backend, retry_s=0)
        return heartbeat_thread(run_id, beat=lambda: hb.call_sync("touch_heartbeat", run_id))
    # The runner's own store, on its loop: a wedged loop stops the beats, which is the signal.
    loop = asyncio.get_running_loop()
    return heartbeat_thread(run_id, beat=lambda: asyncio.run_coroutine_threadsafe(
        store.touch_heartbeat(run_id), loop).result(timeout=5.0))


def _ro_db_file(args: argparse.Namespace) -> Path | None:
    if getattr(args, "db", None) is not None:
        return Path(args.db).expanduser()
    cand = Path(state_db.state_dir()) / f"db-v{SCHEMA_VERSION}" / "jobs.db"
    return cand if cand.is_file() else None


async def _resolve_ws_for_thread(
    store: Any, ro_db: Path | None, thread_id: str | None,
) -> Path | None:
    if not thread_id:
        return None
    if isinstance(store, ExperimentalistStore):
        return await run_io.resolve_workspace_root(store, thread_id)
    if ro_db is not None and (ws_s := runner_proc.ro_lookup_thread_workspace(ro_db, thread_id)):
        return Path(ws_s)
    return None


async def _bound_thread(
    args: argparse.Namespace,
    cfg: RunConfig,
    store: ExperimentalistStore | RemoteExperimentalistStore,
) -> tuple[RunConfig, Path, Path | None]:
    """The config bound to its conversation, outputs root, and registered DB workspace."""
    arg_thread = getattr(args, "thread", None)
    if arg_thread and cfg.thread_id is not None and cfg.thread_id != arg_thread:
        logger.warning("refusing start: config thread_id %r != --thread %r", cfg.thread_id, arg_thread)
        raise CliError(f"config.yaml thread_id {cfg.thread_id!r} disagrees with --thread {arg_thread!r}")
    thread_id = arg_thread or cfg.thread_id
    if not thread_id:
        raise CliError("start needs the conversation the run belongs to: pass --thread or set thread_id")
    cfg = replace(cfg, thread_id=thread_id)
    workspace = await _resolve_ws_for_thread(store, _ro_db_file(args), thread_id)
    if workspace is not None:
        return cfg, (Path(args.outputs) if args.outputs is not None else workspace / layout.PRODUCT_RUNS_DIR), workspace
    if isinstance(store, (ExperimentalistStore, RemoteExperimentalistStore)) or args.outputs is None:
        raise CliError(f"conversation {thread_id} has no workspace; select one before starting")
    return cfg, Path(args.outputs), None


def _read_user_config_text(path: Path | str) -> str:
    root, rel = run_io.beneath_loc(path)
    return run_io.read_text_beneath(root, rel)


async def _run_slot_engine(
    args: argparse.Namespace, store: Any, cfg: RunConfig, outputs: Path,
    ctl: RunController | None, anchor: Path | None,
) -> tuple[str, int]:
    if ctl is not None:
        return await ctl.start(max_cycles=args.max_cycles), ctl.cycle_id
    from topdown_agent.runtime.search_harness import runner_bridge

    rep = await runner_bridge.run_harness_cli(
        cfg, store, outputs, anchor=anchor, max_cycles=args.max_cycles, stub_mode=_stub_mode(),
    )
    return rep.stop_reason.value, rep.cycles_completed


async def _execute_start_slot(args: argparse.Namespace, store: Any, cfg: RunConfig,
                              outputs: Path, ctl: RunController | None, *, anchor: Path | None = None) -> int:
    directory = queue_directory(args)
    with beneath_io.anchor_scope(_state_anchor(args)), reserved_ticket(directory) as ticket:
        if ctl is not None:
            await ctl.create()
        else:
            await store.insert_run(
                cfg.run_id, json.dumps(cfg.to_serializable_dict(), default=str),
                state="CREATED", outputs_dir=str(outputs), thread_id=cfg.thread_id,
            )
        merged_cfg = getattr(args, "_merged_config_yaml", None)
        raw_cfg = merged_cfg if merged_cfg is not None else _read_user_config_text(args.config)
        beneath_io.write_text_atomic(outputs, "config.yaml", raw_cfg, mkdir_parents=False)
        print(f"run_id={cfg.run_id}")
        async with queue_slot(store, cfg.run_id, outputs, directory, ticket=ticket) as admitted:
            if not admitted:
                print("stopped while waiting for a slot")
                return 0
            with _heartbeat(args, store, cfg.run_id):
                reason, cycles = await _run_slot_engine(args, store, cfg, outputs, ctl, anchor)
    print(f"stopped: {reason}; cycles={cycles}")
    return 0


def _state_anchor(args: argparse.Namespace) -> Path:
    return Path(os.path.abspath(_state_dir(args) if getattr(args, "db", None) is not None else state_db.state_dir()))


def _passed_anchors(args: argparse.Namespace) -> tuple[Path, ...]:
    return tuple(Path(os.path.abspath(a)) for a in (getattr(args, "anchor", None) or ()) if a)


def _normalize_cli_paths(args: argparse.Namespace) -> None:
    if getattr(args, "db", None) is not None and (s := os.fspath(args.db)) and "\x00" not in s:
        args.db = Path(os.path.abspath(os.path.expanduser(s)))
    for attr in ("config", "outputs"):
        if (val := getattr(args, attr, None)) is not None:
            if not (s := os.fspath(val)) or "\x00" in s:
                raise beneath_io.BeneathPathError(f"refusing unsafe --{attr} path")
            setattr(args, attr, Path(os.path.abspath(s)))
    if raw_anchors := getattr(args, "anchor", None):
        args.anchor = [os.path.abspath(s) if (s := os.fspath(a)) and "\x00" not in s else a for a in raw_anchors]


def _build_run_anchors(
    args: argparse.Namespace, ws_db: Path | None, *paths: Path | str | None,
    config_path: Path | str | None = None, registered_workspaces: set[str] | frozenset[str] = frozenset(),
) -> tuple[Path, ...]:
    cands = runner_proc.derive_workspace_candidates(
        ws_db, *paths, config_path, registered_workspaces=registered_workspaces)
    return tuple(dict.fromkeys((*_passed_anchors(args), *cands)))


async def _registered_workspaces(store: Any, args: argparse.Namespace | None = None) -> set[str]:
    if isinstance(store, ExperimentalistStore):
        ws_map = await ThreadStore(store.job_store.database).list_workspaces()
        return {os.path.realpath(p) for p in ws_map.values() if p} | await runner_proc.list_registered_workspaces(store)
    ro_db = _ro_db_file(args) if args is not None else None
    return runner_proc.ro_list_registered_workspaces(ro_db) if ro_db is not None else set()


async def _registered_ws_for_paths(store: Any, *paths: Path | str | None) -> Path | None:
    workspaces = await _registered_workspaces(store)
    return runner_proc.match_registered_workspace(workspaces, *paths) if workspaces else None


def _allow_explicit_outputs_anchor(args: argparse.Namespace, explicit_outputs: Path | str | None,
                                   ws_anchor: Path | None, reg: set[str] | frozenset[str]) -> Path | None:
    if explicit_outputs is None or _passed_anchors(args) or getattr(args, "backend", None):
        return None
    if ws_anchor is not None and exp_config.config_in_workspace(args.config, ws_anchor):
        return None
    raw = os.fspath(explicit_outputs)
    if not raw or "\x00" in raw or ".." in Path(raw).parts:
        return None
    abs_out = Path(os.path.abspath(raw))
    if (runner_proc._is_symlinked_path(abs_out) or runner_proc._candidate_ws_from_path(abs_out) is not None
            or layout.PRODUCT_DIR in abs_out.parts or str_within(str(_state_anchor(args)), str(abs_out))):
        return None
    db_real = os.path.realpath(ws_anchor) if ws_anchor is not None else None
    return None if runner_proc.crosses_other_workspace(abs_out, db_real, reg) else abs_out


def _verified_cfg_anchors(args: argparse.Namespace, ws: Path | None, registered: set[str],
                          *paths: Path | str | None) -> tuple[Path, ...]:
    runner_proc.verify_passed_anchors(_passed_anchors(args), ws, registered)
    cfg_abs = Path(os.path.abspath(os.fspath(args.config)))
    if runner_proc.crosses_other_workspace(cfg_abs, os.path.realpath(ws) if ws else None, registered):
        raise beneath_io.BeneathPathError(f"config crosses another workspace: {args.config}")
    return _build_run_anchors(
        args, ws, *paths, cfg_abs.parent, config_path=args.config, registered_workspaces=registered)


def _anchor_with_fallback(args: argparse.Namespace, outputs: Path, explicit_outputs: Path | str | None,
                          ws_anchor: Path | None, registered: set[str] | frozenset[str],
                          anchors: tuple[Path, ...]) -> tuple[tuple[Path, ...], Path | None]:
    anchor = runner_proc.matching_anchor(outputs, anchors)
    if anchor is None and (exp_a := _allow_explicit_outputs_anchor(args, explicit_outputs, ws_anchor, registered)):
        anchors = (*anchors, exp_a)
        anchor = runner_proc.matching_anchor(outputs, anchors)
    return anchors, anchor


def _verified_start_outputs(args: argparse.Namespace, cfg: RunConfig, explicit_outputs: Path | str | None,
                            ws_anchor: Path | None, registered_workspaces: set[str] | frozenset[str],
                            ) -> tuple[Path, tuple[Path, ...], Path]:
    try:
        check_ident(cfg.run_id, "run_id")
    except PathBoundsError as exc:
        logger.warning("refusing start: invalid run_id %r: %s", cfg.run_id, exc); raise
    raw_base = os.fspath(args.outputs)
    if not raw_base or "\x00" in raw_base or ".." in Path(raw_base).parts:
        logger.warning("refusing start: unsafe --outputs %r", raw_base)
        raise beneath_io.BeneathPathError("refusing start: unsafe outputs directory")
    outputs = Path(args.outputs) / cfg.run_id
    try:
        if beneath_io.rel_from_path(args.outputs, outputs) != cfg.run_id:
            raise beneath_io.BeneathPathError("not direct child")
    except beneath_io.BeneathPathError as exc:
        logger.warning("refusing start: run dir %s escapes --outputs %s", outputs, args.outputs)
        raise beneath_io.BeneathPathError("refusing start: run directory escapes --outputs") from exc
    anchors = _verified_cfg_anchors(args, ws_anchor, registered_workspaces, args.outputs, outputs)
    anchors, anchor = _anchor_with_fallback(args, outputs, explicit_outputs, ws_anchor, registered_workspaces, anchors)
    if anchor is None:
        logger.warning("refusing start for outputs %s: outside verified anchors", outputs)
        raise beneath_io.BeneathPathError("refusing start: outputs directory is outside verified anchors")
    return outputs, anchors, anchor


def _peek_yaml_dict(config_path: Path | str, anchors: tuple[Path, ...], action: str) -> dict[str, Any]:
    try:
        with runner_proc.multi_anchor_scope(anchors):
            loaded = yaml.safe_load(_read_user_config_text(config_path))
            return loaded if isinstance(loaded, dict) else {}
    except (FileNotFoundError, yaml.YAMLError):
        return {}
    except PathBoundsError as exc:
        logger.warning("refusing %s for config %s: %s", action, config_path, exc); raise


def _load_yaml_config(config_path: Path | str, anchors: tuple[Path, ...], action: str) -> RunConfig:
    try:
        with runner_proc.multi_anchor_scope(anchors):
            return RunConfig.from_yaml(config_path)
    except PathBoundsError as exc:
        logger.warning("refusing %s for config %s: %s", action, config_path, exc); raise


@contextlib.contextmanager
def _run_scopes(args: argparse.Namespace, anchors: tuple[Path, ...], scope_ws: Path | None,
                out_scope: Path | None, ro_db: Path | None, registered: set[str]) -> Any:
    with (runner_proc.multi_anchor_scope(anchors), runner_proc.host_read_scope_for_run(
        scope_ws, out_scope, db_path=ro_db, registered_workspaces=registered,
        require_existing_scope=exp_config.config_in_workspace(args.config, scope_ws),
    )):
        yield


async def _ws_and_cfg_anchors(args: argparse.Namespace, store: Any, ro_db: Path | None,
                                thread_id: str | None, registered: set[str]) -> tuple[Path | None, tuple[Path, ...]]:
    ws = await _resolve_ws_for_thread(store, ro_db, thread_id)
    if ws is None and registered:
        ws = runner_proc.match_registered_workspace(registered, args.outputs, args.config)
    return ws, _verified_cfg_anchors(args, ws, registered, args.outputs)


async def _resolve_start_context(args: argparse.Namespace, store: Any, registered: set[str],
                                 ro_db: Path | None) -> tuple[Path | None, tuple[Path, ...], Path | None, Path | None]:
    arg_th = getattr(args, "thread", None)
    ws_hint, anchors = await _ws_and_cfg_anchors(args, store, ro_db, arg_th, registered)
    cfg_th = _peek_yaml_dict(args.config, anchors, "start").get("thread_id") or None
    if arg_th and cfg_th is not None and str(cfg_th) != str(arg_th):
        logger.warning("refusing start: config thread_id %r != --thread %r", cfg_th, arg_th)
        raise CliError(f"config.yaml thread_id {cfg_th!r} disagrees with --thread {arg_th!r}")
    eff_th = arg_th or (str(cfg_th) if cfg_th is not None else None)
    if eff_th != arg_th:
        ws_hint, anchors = await _ws_and_cfg_anchors(args, store, ro_db, eff_th, registered)
    default_out = ws_hint / layout.PRODUCT_RUNS_DIR if ws_hint else None
    out_base = Path(args.outputs) if args.outputs is not None else default_out
    ws_anchor = runner_proc.matching_anchor(out_base, anchors) if out_base is not None else None
    return ws_hint, anchors, ws_anchor, (out_base if ws_anchor is not None else None)


def _verify_out_prefix(anchors: tuple[Path, ...], ws_anc: Path | None, out_base: Path | None) -> None:
    if ws_anc is None or out_base is None:
        return
    with runner_proc.multi_anchor_scope(anchors):
        rel = beneath_io.rel_from_path(ws_anc, out_base, allow_root=True)
        cur, parts = ws_anc, (() if rel == "." else Path(rel).parts)
        for i, part in enumerate(parts):
            if os.path.lexists(cur := cur / part):
                os.close(beneath_io.open_dir(ws_anc, "/".join(parts[:i + 1]), anchor=ws_anc))


async def _run_start_flow(args: argparse.Namespace, store: Any) -> int:
    from topdown_agent.cli._v2_args import load_start_config_with_v2_overrides

    registered, ro_db = await _registered_workspaces(store, args), _ro_db_file(args)
    ws_hint, pre_anchors, ws_anc, scope_out = await _resolve_start_context(args, store, registered, ro_db)
    _verify_out_prefix(pre_anchors, ws_anc, scope_out)
    with _run_scopes(args, pre_anchors, exp_config.scope_ws_for_run(ws_hint, ws_anc), scope_out, ro_db, registered):
        try:
            cfg, args._merged_config_yaml = load_start_config_with_v2_overrides(args, pre_anchors)
        except PathBoundsError as exc:
            logger.warning("refusing start for config %s: %s", args.config, exc); raise
    explicit_outputs = args.outputs
    cfg, args.outputs, ws = await _bound_thread(args, cfg, store)
    outputs, anchors, anchor = _verified_start_outputs(args, cfg, explicit_outputs, ws or ws_hint, registered)
    with _run_scopes(args, anchors, exp_config.scope_ws_for_run(ws, anchor), outputs, ro_db, registered):
        beneath_io.ensure_root_dir(outputs.parent, anchor=anchor)
        exp_config.validate_config_inputs(cfg)
        if _is_v2_harness(cfg):
            from topdown_agent.runtime.search_harness.runner_bridge import preflight_v2_run_config

            preflight_v2_run_config(cfg, anchor=anchor)
        beneath_io.ensure_root_dir(outputs, anchor=anchor)
        if (invalid := _activate_models(args)) is not None:
            await _end_for_invalid_models(store, cfg, outputs, invalid, insert=True)
        ctl = (
            None if _is_v2_harness(cfg)
            else RunController(cfg, store, CheckpointManager(outputs), _make_stages(cfg, outputs), output_dir=outputs)
        )
        return await _execute_start_slot(args, store, cfg, outputs, ctl, anchor=anchor)


async def cmd_start(args: argparse.Namespace) -> int:
    _normalize_cli_paths(args)
    _setup_runner_logging()
    async with _open_store(args) as store:
        return await _run_start_flow(args, store)


async def cmd_status(args: argparse.Namespace) -> int:
    _normalize_cli_paths(args)
    async with _open_store(args) as store:
        r = await store.get_run(args.run_id)
        if r is None:
            print(f"run not found: {args.run_id}", file=sys.stderr)
            return 1
        cycles = await store.get_cycles(args.run_id)
        latest = cycles[-1] if cycles else None
        pending = await store.list_pending_proposals(args.run_id)
        out = {
            "run_id": r["run_id"],
            "state": r["state"],
            "created_at": r["created_at"],
            "started_at": r["started_at"],
            "finished_at": r["finished_at"],
            "cycles_completed": len([c for c in cycles if c["finished_at"]]),
            "latest_cycle": latest["cycle_id"] if latest else None,
            "best_metric_value": latest["best_metric_value"] if latest else None,
            "pending_proposals": len(pending),
            "comparability_uncertain": bool(r["comparability_uncertain"]),
        }
        print(json.dumps(out, indent=2))
        return 0


async def cmd_pause(args: argparse.Namespace) -> int:
    return await _signal_state(args, target="PAUSED")


async def cmd_abort(args: argparse.Namespace) -> int:
    return await _signal_state(args, target="ABORTED", finished_at=True)


async def _signal_state(args: argparse.Namespace, target: str, finished_at: bool = False) -> int:
    _normalize_cli_paths(args)
    async with _open_store(args) as store:
        r = await store.get_run(args.run_id)
        if r is None:
            print(f"run not found: {args.run_id}", file=sys.stderr)
            return 1
        if r["state"] in ("COMPLETED", "ABORTED"):
            print(f"run already terminal: state={r['state']}", file=sys.stderr)
            return 1
        await store.update_run_state(
            args.run_id, cast(RunState, target), expected_state=r["state"], finished_at=finished_at,
        )
        print(f"state={target} (signal queued; running process will observe at next cycle boundary)")
        return 0


async def _execute_resume_slot(
    args: argparse.Namespace, store: Any, cfg: RunConfig, outputs: Path, *, anchor: Path | None = None,
) -> int:
    args.outputs = outputs.parent
    if (invalid := _activate_models(args)) is not None:
        await _end_for_invalid_models(store, cfg, outputs, invalid, insert=False)
    ctl = None
    if not _is_v2_harness(cfg):
        ctl = RunController(cfg, store, CheckpointManager(outputs), _make_stages(cfg, outputs), output_dir=outputs)
        await ctl.resume_from_checkpoint()
        print(f"resumed from cycle {ctl.cycle_id}")
    with beneath_io.anchor_scope(_state_anchor(args)):
        async with queue_slot(store, args.run_id, outputs, queue_directory(args)) as admitted:
            if not admitted:
                print("stopped while waiting for a slot")
                return 0
            with _heartbeat(args, store, args.run_id):
                reason, cycles = await _run_slot_engine(args, store, cfg, outputs, ctl, anchor)
    print(f"stopped: {reason}; cycles={cycles}")
    return 0


async def _resume_outputs_and_anchors(
    args: argparse.Namespace, store: Any, r: dict[str, Any], outputs: Path, registered: set[str], ro_db: Path | None,
) -> tuple[Path | None, tuple[Path, ...], Path | None]:
    ws_db = await _resolve_ws_for_thread(store, ro_db, r.get("thread_id"))
    if ws_db is None and not _passed_anchors(args) and r.get("outputs_dir"):
        cand = runner_proc._candidate_ws_from_path(r["outputs_dir"])
        if cand is not None and not runner_proc._is_symlinked_path(cand):
            ws_db = cand
    ws_real = os.path.realpath(ws_db) if ws_db is not None else None
    anchors = _verified_cfg_anchors(args, ws_db, registered, outputs.parent, outputs)
    anchors, anchor = _anchor_with_fallback(args, outputs, outputs.parent, ws_db, registered, anchors)
    if (ws_db is not None and anchor is None) or runner_proc.crosses_other_workspace(outputs, ws_real, registered):
        raise beneath_io.BeneathPathError(f"refusing resume: outputs {outputs} outside verified workspace")
    return ws_db, anchors, anchor


async def _run_resume_flow(args: argparse.Namespace, store: Any) -> int:
    r = await store.get_run(args.run_id)
    if r is None or (getattr(args, "from_bridge", False) and r["state"] != "CREATED"):
        msg = f"run not found: {args.run_id}" if r is None else f"resume cancelled while starting: state={r['state']}"
        print(msg, file=sys.stderr)
        return 1 if r is None else 0
    if r["state"] not in ("CREATED", "PAUSED", "RUNNING", "INTERRUPTED"):
        print(f"cannot resume from state={r['state']}", file=sys.stderr)
        return 1
    outputs = Path(args.outputs) / args.run_id if args.outputs is not None else (
        Path(r["outputs_dir"]) if r.get("outputs_dir") else None)
    if outputs is None:
        raise CliError(f"run {args.run_id} has no recorded output directory; pass --outputs")
    registered, ro_db = await _registered_workspaces(store, args), _ro_db_file(args)
    ws_db, anchors, anchor = await _resume_outputs_and_anchors(args, store, r, outputs, registered, ro_db)
    raw_data = _peek_yaml_dict(args.config, anchors, "resume")
    with _run_scopes(args, anchors, exp_config.scope_ws_for_run(ws_db, anchor), outputs, ro_db, registered):
        cfg = _load_yaml_config(args.config, anchors, "resume")
        cfg = exp_config.verify_resume_record(cfg, args.run_id, r, outputs, explicit_run_id=raw_data.get("run_id"))
        exp_config.validate_config_inputs(cfg)
        if r["state"] != "CREATED":
            await store.update_run_state(args.run_id, "CREATED", expected_state=r["state"], clear_finished_at=True)
        return await _execute_resume_slot(args, store, cfg, outputs, anchor=anchor)


async def cmd_resume(args: argparse.Namespace) -> int:
    _normalize_cli_paths(args)
    _setup_runner_logging()
    async with _open_store(args) as store:
        return await _run_resume_flow(args, store)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="topdown_agent.cli.run")
    p.add_argument("--db", type=Path, default=None)
    p.add_argument("--backend", default=None, help="backend base URL; store calls go there instead of --db")
    sub = p.add_subparsers(dest="cmd", required=True)
    from topdown_agent.cli._v2_args import add_v2_start_args

    pst = sub.add_parser("start")
    pst.add_argument("--thread", default=None,
                     help="conversation the run belongs to (default: the config's thread_id)")
    add_v2_start_args(pst)
    pst.set_defaults(func=cmd_start)
    for name, fn in (("status", cmd_status), ("pause", cmd_pause), ("abort", cmd_abort)):
        sp = sub.add_parser(name)
        sp.add_argument("run_id")
        sp.set_defaults(func=fn)
    pre = sub.add_parser("resume")
    pre.add_argument("run_id")
    pre.add_argument("--from-bridge", action="store_true", help=argparse.SUPPRESS)
    pre.set_defaults(func=cmd_resume)
    for sp in (pst, pre):
        sp.add_argument("--config", type=Path, required=True)
        sp.add_argument("--outputs", type=Path, default=None)
        sp.add_argument("--anchor", action="append", default=[], help=argparse.SUPPRESS)
        sp.add_argument("--max-cycles", type=int, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return asyncio.run(args.func(args))
    except CliError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
