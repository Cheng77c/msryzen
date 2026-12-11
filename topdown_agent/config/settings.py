"""Centralised, validated application settings (gap ⑤).

Plain pydantic models (pure declaration — no side effects). ``get_settings()``
reads ``os.environ`` explicitly (``.env.studio`` is already injected into the
environment by langgraph per langgraph.json) and returns a cached singleton.
Network/exit side effects live in ``preflight.py``, not here.
"""
from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    TypeAdapter,
    field_validator,
)

from topdown_agent.workspace import layout

#: Where the workspace lives when STUDIO_WORKSPACE is unset.
DEFAULT_WORKSPACE_ROOT = Path(layout.DEFAULT_WORKSPACE_ROOT)

CheckpointBackend = Literal["sqlite", "postgres"]
DEFAULT_RECURSION_LIMIT = 2_000
DEFAULT_BACKGROUND_THRESHOLD_S = 120.0
DEFAULT_BACKGROUND_BASH_MAX_CONCURRENT = 8
DEFAULT_AUTOSEARCH_RPC_RETRY_S = 1800.0


def studio_workspace() -> Path:
    """The deployment's workspace root: ``$STUDIO_WORKSPACE``, else the default above.

    Read on every call rather than through the cached ``get_settings()``: callers
    need it without the model settings, which refuse to load without a key.
    """
    return Path(os.environ.get("STUDIO_WORKSPACE", str(DEFAULT_WORKSPACE_ROOT)))


def has_thread_workspace_root() -> bool:
    """True when explicit multi-session workspace isolation is configured."""
    return bool(os.environ.get("STUDIO_THREAD_WORKSPACE_ROOT", "").strip())


def review_snapshots_enabled() -> bool:
    """True unless completion-review snapshot directories are explicitly disabled."""
    return os.environ.get("STUDIO_REVIEW_SNAPSHOTS", "1").strip().lower() not in {"0", "false", "off", "no"}


class AnomalySettings(BaseModel):
    """User-confirmed anomaly detection thresholds (U-047)."""

    model_config = ConfigDict(frozen=True)
    repeated_call: PositiveInt = 4
    ping_pong: Annotated[int, Field(ge=1, le=6)] = 6
    no_progress_minutes: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 30.0
    long_segment_minutes: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 120.0
    wake_idle: PositiveInt = 3
    token_heavy: PositiveInt = 35_000_000
    context_pressure: PositiveInt = 2
    model_unavailable: PositiveInt = 3


ANOMALY_THRESHOLD_ENV: tuple[tuple[str, str], ...] = (
    ("repeated_call", "STUDIO_ANOMALY_REPEATED_CALL"),
    ("ping_pong", "STUDIO_ANOMALY_PING_PONG"),
    ("no_progress_minutes", "STUDIO_ANOMALY_NO_PROGRESS_MINUTES"),
    ("long_segment_minutes", "STUDIO_ANOMALY_LONG_SEGMENT_MINUTES"),
    ("wake_idle", "STUDIO_ANOMALY_WAKE_IDLE"),
    ("token_heavy", "STUDIO_ANOMALY_TOKEN_HEAVY"),
    ("context_pressure", "STUDIO_ANOMALY_CONTEXT_PRESSURE"),
    ("model_unavailable", "STUDIO_ANOMALY_MODEL_UNAVAILABLE"),
)


class CompactionSettings(BaseModel):
    """Compaction thresholds and per-stage budgets (PY-4)."""

    model_config = ConfigDict(frozen=True)
    default_window_tokens: PositiveInt = 1_000_000
    clear_trigger_tokens: PositiveInt | None = None
    clear_at_least_tokens: Annotated[int, Field(ge=0)] = 0
    tail_tokens: PositiveInt = 10_000
    tail_min_messages: PositiveInt = 8
    trigger_ratio: Annotated[float, Field(gt=0, le=1.0, allow_inf_nan=False)] = 0.8
    trigger_cap_tokens: PositiveInt | None = 200_000
    target_ratio: Annotated[float, Field(gt=0, lt=1.0, allow_inf_nan=False)] = 0.20875
    user_verbatim_tokens: PositiveInt = 20_000
    max_summary_tokens: PositiveInt = 8_000
    bypass_ratio: Annotated[float, Field(gt=1.0, allow_inf_nan=False)] = 1.5


COMPACTION_ENV: tuple[tuple[str, str], ...] = (
    ("default_window_tokens", "STUDIO_COMPACTION_DEFAULT_WINDOW_TOKENS"),
    ("clear_trigger_tokens", "STUDIO_COMPACTION_CLEAR_TRIGGER_TOKENS"),
    ("clear_at_least_tokens", "STUDIO_COMPACTION_CLEAR_AT_LEAST_TOKENS"),
    ("tail_tokens", "STUDIO_COMPACTION_TAIL_TOKENS"),
    ("tail_min_messages", "STUDIO_COMPACTION_TAIL_MIN_MESSAGES"),
    ("trigger_ratio", "STUDIO_COMPACTION_TRIGGER_RATIO"),
    ("trigger_cap_tokens", "STUDIO_COMPACTION_TRIGGER_CAP_TOKENS"),
    ("target_ratio", "STUDIO_COMPACTION_TARGET_RATIO"),
    ("user_verbatim_tokens", "STUDIO_COMPACTION_USER_VERBATIM_TOKENS"),
    ("max_summary_tokens", "STUDIO_COMPACTION_MAX_SUMMARY_TOKENS"),
    ("bypass_ratio", "STUDIO_COMPACTION_BYPASS_RATIO"),
)

_OPTIONAL_COMPACTION_FIELDS = frozenset({"clear_trigger_tokens", "trigger_cap_tokens"})


def echoed_env() -> dict[str, str | None]:
    """The deployment variables the startup report echoes, as set (None when unset).

    Each one is read and interpreted by its own consumer (viewer client, API lifespan,
    langgraph_api, langsmith); the report only shows what the process was started with.
    """
    names = (
        "VIEWER_TD_URL", "VIEWER_TD_PUBLIC_BASE_URL", "JOB_MONITOR_ENABLED", "LANGSMITH_TRACING", "LOG_JSON",
        "STUDIO_CHECKPOINT_BACKEND", "STUDIO_RECURSION_LIMIT", "STUDIO_AUTOSEARCH_RPC_RETRY_S",
        "STUDIO_SANDBOX_DENY_READ_EXTRA", "STUDIO_SANDBOX_READONLY_EXTRA", "STUDIO_SANDBOX_EXEC_PREFIXES",
        "STUDIO_DESKTOP_PYTHON_BIN",
        *(env_name for _, env_name in ANOMALY_THRESHOLD_ENV),
        *(env_name for _, env_name in COMPACTION_ENV),
    )
    return {name: os.environ.get(name) for name in names}


def studio_state_dir() -> Path:
    """The state directory (``db-v{N}/``, ``config/models.yaml``, ``secrets/models/``, ``tmp/``, ``backend.lock``).

    ``$STUDIO_STATE_DIR`` when set. Otherwise the deployment workspace, except that a
    workspace on the ``/share`` network mount is redirected to a local directory keyed
    on the workspace path: SQLite must not run on a network file system, and each
    workspace keeps its own state. Read on every call, like ``studio_workspace``.
    """
    explicit = os.environ.get("STUDIO_STATE_DIR")
    if explicit:
        return Path(explicit)
    workspace = str(studio_workspace())
    if workspace.startswith("/share"):
        key = hashlib.sha256(os.path.abspath(workspace).encode("utf-8")).hexdigest()[:16]
        return Path.home() / ".local" / "state" / "topdown" / f"ws-{key}"
    return Path(workspace)


def studio_presets_dir() -> Path:
    """Return the global presets root: ``$STUDIO_PRESETS_DIR``, else ``<state_dir>/presets``."""
    explicit = os.environ.get("STUDIO_PRESETS_DIR")
    if explicit:
        return Path(explicit)
    return studio_state_dir() / "presets"


def app_config_path() -> Path:
    """Path to the application-level feature configuration YAML under ``state_dir``."""
    return studio_state_dir() / "config" / "app.yaml"


def plan_tool_setting() -> tuple[bool, str]:
    """Read ``features.plan_tool`` uncached from ``<state_dir>/config/app.yaml``.

    Returns ``(enabled, source)`` where ``source`` is ``"file"`` or ``"default"``.
    Raises ``ValueError`` (naming file and key) if the YAML or value is invalid.
    """
    path = app_config_path()
    if not path.exists():
        return False, "default"
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"{path}: failed to read features.plan_tool: {exc}") from exc
    if raw is None:
        return False, "default"
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top-level YAML must be a mapping for features.plan_tool")
    features = raw.get("features")
    if features is None:
        return False, "default"
    if not isinstance(features, dict):
        raise ValueError(f"{path}: 'features' must be a mapping for features.plan_tool")
    if "plan_tool" not in features:
        return False, "default"
    value = features["plan_tool"]
    if not isinstance(value, bool):
        raise ValueError(f"{path}: features.plan_tool must be a boolean, got {type(value).__name__} ({value!r})")
    return value, "file"


def plan_tool_enabled() -> bool:
    """Return whether ``features.plan_tool`` is enabled, evaluated uncached per call."""
    return plan_tool_setting()[0]


class WorkspaceSettings(BaseModel):
    model_config = ConfigDict(frozen=True)
    root: Path = DEFAULT_WORKSPACE_ROOT


def studio_checkpoint_backend() -> CheckpointBackend:
    """Read the checkpoint backend without loading model settings."""
    backend = os.environ.get("STUDIO_CHECKPOINT_BACKEND", "sqlite")
    if backend in ("sqlite", "postgres"):
        return backend
    raise ValueError("STUDIO_CHECKPOINT_BACKEND must be sqlite or postgres")


def _recursion_limit_input() -> str:
    return os.environ.get("STUDIO_RECURSION_LIMIT", str(DEFAULT_RECURSION_LIMIT))


def studio_recursion_limit() -> int:
    """Read the positive graph step limit independently of model settings."""
    return TypeAdapter(PositiveInt).validate_python(_recursion_limit_input())


def _non_negative_finite_float(env_name: str, default: float) -> float:
    import math

    raw = os.environ.get(env_name)
    if raw is None or not raw.strip():
        return default
    value = float(raw)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{env_name} must be non-negative and finite")
    return value


def background_threshold_s() -> float:
    """Read the foreground wait threshold in seconds without caching."""
    return _non_negative_finite_float("STUDIO_BACKGROUND_THRESHOLD_S", DEFAULT_BACKGROUND_THRESHOLD_S)


def autosearch_rpc_retry_s() -> float:
    """Read the autosearch runner RPC retry window in seconds without caching."""
    return _non_negative_finite_float("STUDIO_AUTOSEARCH_RPC_RETRY_S", DEFAULT_AUTOSEARCH_RPC_RETRY_S)


def background_bash_max_concurrent() -> int:
    """Read the per-request concurrency cap for backgrounded bash jobs without caching."""
    raw = os.environ.get("STUDIO_BACKGROUND_BASH_MAX_CONCURRENT")
    if raw is None or not raw.strip():
        return DEFAULT_BACKGROUND_BASH_MAX_CONCURRENT
    return TypeAdapter(PositiveInt).validate_python(raw)


def job_monitor_enabled() -> bool:
    """Read whether the orphan job monitor is enabled (default True; opt out with 0/false/no/off)."""
    raw = os.environ.get("JOB_MONITOR_ENABLED")
    if raw is None or not raw.strip():
        return True
    val = raw.strip().lower()
    if val in {"0", "false", "no", "off"}:
        return False
    if val in {"1", "true", "yes", "on"}:
        return True
    raise ValueError(f"invalid JOB_MONITOR_ENABLED value: {raw!r}")


_PATH_LIST_ADAPTER = TypeAdapter(list[str])


def _parse_path_list(raw: object) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return _PATH_LIST_ADAPTER.validate_python(raw)
    if isinstance(raw, str):
        if not raw.strip():
            return []
        return _PATH_LIST_ADAPTER.validate_json(raw)
    return _PATH_LIST_ADAPTER.validate_python(raw)


def studio_sandbox_deny_read_extra() -> list[str]:
    """Read additional sandbox deny-read paths as a JSON array independently of model settings."""
    return _parse_path_list(os.environ.get("STUDIO_SANDBOX_DENY_READ_EXTRA"))


def studio_sandbox_readonly_extra() -> list[str]:
    """Read additional sandbox read-only paths as a JSON array independently of model settings."""
    return _parse_path_list(os.environ.get("STUDIO_SANDBOX_READONLY_EXTRA"))


def studio_sandbox_exec_prefixes() -> list[str]:
    """Read allowed sandbox executable directories as a JSON array independently of model settings."""
    return _parse_path_list(os.environ.get("STUDIO_SANDBOX_EXEC_PREFIXES"))


def studio_desktop_python_bin() -> Path | None:
    """Return the configured private desktop python shim directory, or None when unset or relative."""
    return _abs_env_path("STUDIO_DESKTOP_PYTHON_BIN")


def _anomaly_env_overrides() -> dict[str, str]:
    return {
        field_name: raw
        for field_name, env_name in ANOMALY_THRESHOLD_ENV
        if (raw := os.environ.get(env_name)) is not None
    }


def studio_anomaly_thresholds() -> AnomalySettings:
    """Read anomaly detection thresholds independently of model settings."""
    return AnomalySettings(**_anomaly_env_overrides())


def _compaction_env_overrides() -> dict[str, str | None]:
    overrides: dict[str, str | None] = {}
    for field_name, env_name in COMPACTION_ENV:
        raw = os.environ.get(env_name)
        if raw is None:
            continue
        if field_name in _OPTIONAL_COMPACTION_FIELDS and not raw.strip():
            overrides[field_name] = None
        else:
            overrides[field_name] = raw
    return overrides


def studio_compaction_settings() -> CompactionSettings:
    """Read compaction parameters independently of full Settings."""
    return CompactionSettings(**_compaction_env_overrides())


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True)
    workspace: WorkspaceSettings
    state_dir: Path
    checkpoint_backend: CheckpointBackend = "sqlite"
    recursion_limit: PositiveInt = DEFAULT_RECURSION_LIMIT
    sandbox_deny_read_extra: list[str] = Field(default_factory=list)
    sandbox_readonly_extra: list[str] = Field(default_factory=list)
    sandbox_exec_prefixes: list[str] = Field(default_factory=list)
    desktop_python_bin: Path | None = None
    anomaly: AnomalySettings = Field(default_factory=AnomalySettings)
    compaction: CompactionSettings = Field(default_factory=CompactionSettings)
    secret_env = staticmethod(lambda name: secret_env(name))

    @field_validator("sandbox_deny_read_extra", "sandbox_readonly_extra", "sandbox_exec_prefixes", mode="before")
    @classmethod
    def _validate_sandbox_paths(cls, v: object) -> list[str]:
        return _parse_path_list(v)


def env_var(name: str) -> str | None:
    """Read a (non-secret) environment variable by name without caching (None when unset/empty)."""
    return os.environ.get(name) or None


def env_copy() -> dict[str, str]:
    """Return a shallow copy of the current process environment."""
    return os.environ.copy()


def secret_env(name: str) -> str | None:
    """Read a secret environment variable by name without caching (returns None when unset/empty)."""
    return os.environ.get(name) or None


PROXY_ENV_NAMES: tuple[str, ...] = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "all_proxy",
)


_TOOL_SERVICE_TOML = "tool_service.toml"


def tool_service_config_env() -> str | None:
    """Raw ``TOOL_SERVICE_CONFIG`` env var read on every call."""
    return os.environ.get("TOOL_SERVICE_CONFIG")


def tool_service_config_search_paths() -> list[Path]:
    """Candidate tool_service.toml paths in priority order, reading env on every call."""
    candidates: list[Path] = []
    if env := (tool_service_config_env() or "").strip():
        candidates.append(Path(env).expanduser())
    candidates.append(Path.cwd() / _TOOL_SERVICE_TOML)
    candidates.append(Path.home() / ".config" / "tool_service" / "config.toml")
    return candidates


def tool_service_config_paths() -> list[Path]:
    """Existing tool_service.toml files in priority order: env -> cwd -> ~/.config."""
    return [p for p in tool_service_config_search_paths() if p.exists()]


def tool_service_config_env_dir() -> Path | None:
    """Resolved parent directory of $TOOL_SERVICE_CONFIG when set, else None."""
    if env := (tool_service_config_env() or "").strip():
        return Path(env).expanduser().resolve().parent
    return None


def protected_tool_service_paths() -> list[Path]:
    """Resolved config files/dirs excluded from user browse and workspace scoping."""
    paths = [
        (Path.cwd() / _TOOL_SERVICE_TOML).resolve(),
        (Path.home() / ".config" / "tool_service").resolve(),
    ]
    if env_dir := tool_service_config_env_dir():
        paths.append(env_dir)
    return paths


def is_env_tool_service_config(path: Path | None) -> bool:
    """True when ``path`` came from $TOOL_SERVICE_CONFIG."""
    if path is None:
        return False
    env = (tool_service_config_env() or "").strip()
    return bool(env) and path == Path(env).expanduser()


def tool_service_config_path() -> Path | None:
    """First existing tool_service.toml in env -> cwd -> ~/.config order, else None."""
    paths = tool_service_config_paths()
    return paths[0] if paths else None


def tool_service_config_source() -> tuple[Path | None, str]:
    """(chosen existing path, 'env' | 'default'), evaluated dynamically."""
    chosen = tool_service_config_path()
    return chosen, ("env" if is_env_tool_service_config(chosen) else "default")


@lru_cache
def get_settings() -> Settings:
    """Construct + validate the settings singleton from the environment."""
    workspace = WorkspaceSettings(root=studio_workspace())
    return Settings(
        workspace=workspace,
        state_dir=studio_state_dir(),
        checkpoint_backend=studio_checkpoint_backend(),
        recursion_limit=_recursion_limit_input(),
        sandbox_deny_read_extra=os.environ.get("STUDIO_SANDBOX_DENY_READ_EXTRA", ""),
        sandbox_readonly_extra=os.environ.get("STUDIO_SANDBOX_READONLY_EXTRA", ""),
        sandbox_exec_prefixes=os.environ.get("STUDIO_SANDBOX_EXEC_PREFIXES", ""),
        desktop_python_bin=studio_desktop_python_bin(),
        anomaly=_anomaly_env_overrides(),
        compaction=_compaction_env_overrides(),
    )


class LauncherEnv(BaseModel):
    """Host environment inputs read by the msryzen launcher."""

    model_config = ConfigDict(frozen=True)
    xdg_data_home: Path | None = None
    xdg_state_home: Path | None = None
    xdg_runtime_dir: Path | None = None
    display: str | None = None
    wayland_display: str | None = None

    @property
    def has_graphical_session(self) -> bool:
        """Return True when a desktop display server is advertised in the environment."""
        return bool(self.display or self.wayland_display)


def _abs_env_path(name: str) -> Path | None:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return None
    candidate = Path(raw)
    return candidate if candidate.is_absolute() else None


def msryzen_data_dir_env() -> Path | None:
    """Read explicit managed launcher data dir from ``$MSRYZEN_DATA_DIR`` when absolute."""
    return _abs_env_path("MSRYZEN_DATA_DIR")


def studio_state_dir_env() -> Path | None:
    """Read explicit ``$STUDIO_STATE_DIR`` when set and absolute."""
    return _abs_env_path("STUDIO_STATE_DIR")


def studio_tools_root_env() -> Path | None:
    """Raw ``$STUDIO_TOOLS_ROOT`` (stripped) when set; ``launcher/tools_root.py`` validates and refuses it."""
    raw = (os.environ.get("STUDIO_TOOLS_ROOT") or "").strip()
    return Path(raw) if raw else None


def launcher_env() -> LauncherEnv:
    """Read XDG and display inputs for the launcher without caching."""
    return LauncherEnv(
        xdg_data_home=_abs_env_path("XDG_DATA_HOME"),
        xdg_state_home=_abs_env_path("XDG_STATE_HOME"),
        xdg_runtime_dir=_abs_env_path("XDG_RUNTIME_DIR"),
        display=(os.environ.get("DISPLAY") or "").strip() or None,
        wayland_display=(os.environ.get("WAYLAND_DISPLAY") or "").strip() or None,
    )
