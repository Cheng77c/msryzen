"""Filesystem layout and runtime discovery for the msryzen launcher."""
from __future__ import annotations

import hashlib
import tempfile
from dataclasses import dataclass
from pathlib import Path

from topdown_agent.common.jsonio import StateFileCorrupt, read_json
from topdown_agent.config.settings import LauncherEnv, launcher_env
from topdown_agent.launcher import tools_root
from topdown_agent.platform_layer.launcher_posix import current_uid

APP_DIR_NAME = "msryzen"
PG_SOCKET_FILENAME = ".s.PGSQL.5432"
PG_SOCKET_MAX_BYTES = 100


class LauncherError(RuntimeError):
    """Raised when the launcher encounters an unrecoverable configuration or runtime error."""


class InstallLockError(LauncherError):
    """Raised when another launcher install or import holds the exclusive install lock."""


@dataclass(frozen=True)
class LauncherPaths:
    """Resolved XDG data, state, run, and PostgreSQL socket locations."""

    data_dir: Path
    state_dir: Path
    run_dir: Path
    run_dir_from_xdg: bool
    pg_sock_dir: Path
    pg_sock_fallback: bool

    @property
    def logs_dir(self) -> Path:
        return self.state_dir / "logs"

    @property
    def pg_data_dir(self) -> Path:
        return self.state_dir / "pg" / "data"

    @property
    def trust_dir(self) -> Path:
        return self.state_dir / "trust"

    @property
    def memory_dir(self) -> Path:
        return self.state_dir / "memory"

    @property
    def viewer_data_dir(self) -> Path:
        return self.state_dir / "viewer-data"

    @property
    def wine_prefix_dir(self) -> Path:
        return self.state_dir / "wine"

    @property
    def agent_bin_dir(self) -> Path:
        return self.state_dir / "agent-bin"

    @property
    def tools_dir(self) -> Path:
        return tools_root.primary_tools_dir(self.data_dir)

    @property
    def lock_file(self) -> Path:
        return self.run_dir / "launcher.lock"

    @property
    def ports_file(self) -> Path:
        return self.run_dir / "ports.json"

    @property
    def status_file(self) -> Path:
        return self.run_dir / "status.json"

    @property
    def token_file(self) -> Path:
        return self.run_dir / "session.token"

    @property
    def langgraph_config_file(self) -> Path:
        return self.run_dir / "langgraph.generated.json"


@dataclass(frozen=True)
class RuntimeLayout:
    """Paths inside an installed ``runtime-<version>-<digest>`` directory."""

    name: str
    previous: str | None
    root: Path

    @property
    def core_bin(self) -> Path:
        return self.root / "core" / "bin"

    @property
    def core_python(self) -> Path:
        return self.core_bin / "python"

    @property
    def node_bin(self) -> Path:
        return self.core_bin / "node"

    @property
    def initdb_bin(self) -> Path:
        return self.core_bin / "initdb"

    @property
    def pg_ctl_bin(self) -> Path:
        return self.core_bin / "pg_ctl"

    @property
    def pg_isready_bin(self) -> Path:
        return self.core_bin / "pg_isready"

    @property
    def createdb_bin(self) -> Path:
        return self.core_bin / "createdb"

    @property
    def psql_bin(self) -> Path:
        return self.core_bin / "psql"

    @property
    def viewer_bin(self) -> Path:
        return self.root / "viewer-env" / "bin"

    @property
    def viewer_python(self) -> Path:
        return self.viewer_bin / "python"

    @property
    def app_dir(self) -> Path:
        return self.root / "app"

    @property
    def chatui_dir(self) -> Path:
        return self.root / "chatui"

    @property
    def viewer_back_dir(self) -> Path:
        return self.root / "viewer" / "back"

    @property
    def viewer_front_dist(self) -> Path:
        return self.root / "viewer" / "front" / "dist"

    @property
    def viewer_schema_sql(self) -> Path:
        return self.root / "viewer" / "schema.sql"

    @property
    def tool_service_toml(self) -> Path:
        return self.app_dir / "tool_service.toml"

    @property
    def files_sha256(self) -> Path:
        return self.root / "files.sha256"

    @property
    def packs_offline_dir(self) -> Path:
        direct = self.root / "packs-offline"
        return direct if direct.is_dir() else self.app_dir / "packs-offline"


def pg_socket_path(sock_dir: Path) -> Path:
    """Return the PostgreSQL Unix socket file path inside ``sock_dir``."""
    return sock_dir / PG_SOCKET_FILENAME


def pg_socket_path_bytes(sock_dir: Path) -> int:
    """Return the UTF-8 byte length of PostgreSQL's Unix socket path."""
    return len(str(pg_socket_path(sock_dir)).encode("utf-8"))


def resolve_pg_socket_dir(
    run_dir: Path,
    state_dir: Path,
    *,
    uid: int | None = None,
    tmp_root: Path | None = None,
) -> tuple[Path, bool]:
    """Choose ``<run_dir>/pg``, falling back to a short temp dir if the socket path reaches 100 bytes."""
    preferred = run_dir / "pg"
    if pg_socket_path_bytes(preferred) < PG_SOCKET_MAX_BYTES:
        return preferred, False
    digest = hashlib.sha256(str(state_dir.resolve()).encode("utf-8")).hexdigest()[:8]
    uid_val = current_uid() if uid is None else uid
    base_tmp = tmp_root if tmp_root is not None else Path(tempfile.gettempdir())
    return base_tmp / f"msryzen-pg-{uid_val}-{digest}", True


def resolve_paths(
    env: LauncherEnv | None = None,
    *,
    home: Path | None = None,
    uid: int | None = None,
    tmp_root: Path | None = None,
) -> LauncherPaths:
    """Resolve XDG directories and the PostgreSQL socket directory from launcher settings."""
    cfg = launcher_env() if env is None else env
    user_home = Path.home() if home is None else home
    data_base = cfg.xdg_data_home if cfg.xdg_data_home is not None else user_home / ".local" / "share"
    state_base = cfg.xdg_state_home if cfg.xdg_state_home is not None else user_home / ".local" / "state"
    data_dir = data_base / APP_DIR_NAME
    state_dir = state_base / APP_DIR_NAME
    if cfg.xdg_runtime_dir is not None:
        run_dir = cfg.xdg_runtime_dir / APP_DIR_NAME
        from_xdg = True
    else:
        run_dir = state_dir / "run"
        from_xdg = False
    pg_sock_dir, pg_fallback = resolve_pg_socket_dir(run_dir, state_dir, uid=uid, tmp_root=tmp_root)
    return LauncherPaths(
        data_dir=data_dir,
        state_dir=state_dir,
        run_dir=run_dir,
        run_dir_from_xdg=from_xdg,
        pg_sock_dir=pg_sock_dir,
        pg_sock_fallback=pg_fallback,
    )


def _validate_runtime_dir_name(name: object, field: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise LauncherError(f"current.json: '{field}' must be a non-empty directory name")
    if "/" in name or "\\" in name or name in {".", ".."}:
        raise LauncherError(f"current.json: '{field}' contains invalid path characters: {name!r}")
    return name


def load_current_runtime(data_dir: Path) -> RuntimeLayout:
    """Load and validate the active runtime directory from ``<data_dir>/current.json``."""
    pointer = data_dir / "current.json"
    try:
        payload = read_json(pointer, expected_type=dict, base_dir=data_dir)
    except FileNotFoundError as exc:
        raise LauncherError(f"runtime pointer not found: {pointer}") from exc
    except StateFileCorrupt as exc:
        raise LauncherError(f"invalid runtime pointer {pointer}: {exc.detail}") from exc
    current = _validate_runtime_dir_name(payload.get("current"), "current")
    prev_raw = payload.get("previous")
    previous: str | None = None
    if prev_raw is not None:
        previous = _validate_runtime_dir_name(prev_raw, "previous")
    root = data_dir / current
    if not root.is_dir():
        raise LauncherError(f"configured runtime directory does not exist: {root}")
    return RuntimeLayout(name=current, previous=previous, root=root)
