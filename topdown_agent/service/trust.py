"""Confirmation records for user-installed programs (settings control plane).

Records are written only by :func:`confirm` / :func:`revoke` (called via
``api/tools_meta.py``, ``/api/tool-trust``); no agent tool writes to them, and
the default directory sits under the protected registry
(``agent/permissions.py``, ``_protected_config_denial``).
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from topdown_agent.common.atomic import write_json_atomic, write_text_atomic
from topdown_agent.platform_layer import file_lock

from . import bounded_walk

SCHEMA_VERSION = 1

#: Where confirmation records live. Unset: ``<registry root>/trust``.
ENV_TRUST_DIR = "STUDIO_TRUST_DIR"

CONFIRMED = "confirmed"
STALE = "stale"
REVOKED = "revoked"
UNCONFIRMED = "unconfirmed"
MISSING = "missing"


def trust_root() -> Path:
    raw = os.environ.get(ENV_TRUST_DIR, "").strip()
    if raw:
        return Path(raw)
    from .tool_settings import registry_root
    return registry_root() / "trust"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ── program identity ─────────────────────────────────────────────────────

@dataclass(frozen=True)
class ProgramIdentity:
    path: str
    sha256: str
    size: int
    mtime_ns: int


_HASH_CACHE: dict[tuple[str, int, int, int], str] = {}
_HASH_LOCK = threading.Lock()


def _canonical(path: str | os.PathLike[str]) -> str:
    """The resolved path an identity is about. A link is followed, so a record
    about the target stops matching the moment the link points elsewhere."""
    return os.path.realpath(os.fspath(path))


def _key(real: str) -> str:
    return hashlib.sha256(os.path.normcase(real).encode("utf-8")).hexdigest()[:24]


class ReadStopped(Exception):
    """A long read was told to stop (a detection that ran out of time or was replaced)."""


def file_sha256(path: str | os.PathLike[str], stop: Callable[[], bool] | None = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            if stop is not None and stop():
                raise ReadStopped(os.fspath(path))
            h.update(chunk)
    return h.hexdigest()


def identify(path: str | os.PathLike[str], *, fresh: bool = False,
             stop: Callable[[], bool] | None = None) -> ProgramIdentity:
    """Path + sha256 + size + mtime of a regular file. Raises OSError otherwise."""
    real = _canonical(path)
    st = os.stat(real)
    if not os.path.isfile(real):
        raise IsADirectoryError(f"not a regular file: {real}")
    key = (real, st.st_size, st.st_mtime_ns, st.st_ino)
    digest = None if fresh else _HASH_CACHE.get(key)
    if digest is None:
        digest = file_sha256(real, stop)
        with _HASH_LOCK:
            _HASH_CACHE[key] = digest
    return ProgramIdentity(real, digest, st.st_size, st.st_mtime_ns)


# ── confirmation records ─────────────────────────────────────────────────

@dataclass(frozen=True)
class TrustRecord:
    path: str
    sha256: str
    size: int
    mtime_ns: int
    confirmed_at: str
    label: str | None = None
    revoked_at: str | None = None
    version: str | None = None

    def identity(self) -> ProgramIdentity:
        return ProgramIdentity(self.path, self.sha256, self.size, self.mtime_ns)


class TrustError(ValueError):
    """A confirm / revoke request that cannot be honoured."""


def _read(root: Path, key: str) -> TrustRecord | None:
    try:
        data = json.loads((root / f"{key}.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None
    try:
        return TrustRecord(**{k: data[k] for k in TrustRecord.__dataclass_fields__ if k in data})
    except TypeError:
        return None


_revision = 0


def revision() -> int:
    """Moves whenever a confirmation is written or revoked."""
    return _revision


def _write(root: Path, key: str, record: TrustRecord) -> None:
    global _revision
    write_json_atomic(root / f"{key}.json", {"schema_version": SCHEMA_VERSION, **asdict(record)})
    _revision += 1


def confirm(path: str, *, label: str | None = None, root: Path | None = None) -> TrustRecord:
    """Record the user's confirmation of the program at `path` as it is right now.

    Called by the settings endpoint only. A second confirmation replaces the
    first (and clears a revocation): the record is always about the bytes the
    user looked at last.
    """
    if not isinstance(path, str) or not os.path.isabs(path):
        raise TrustError(f"an absolute path to a program is required, got {path!r}")
    try:
        ident = identify(path, fresh=True)
    except OSError as exc:
        raise TrustError(f"{path} is not a readable file: {exc}") from exc
    base = root or trust_root()
    base.mkdir(parents=True, exist_ok=True)
    record = TrustRecord(ident.path, ident.sha256, ident.size, ident.mtime_ns,
                         confirmed_at=_now(), label=label or None)
    with file_lock.exclusive(base / ".lock"):
        _write(base, _key(ident.path), record)
        _revoked_content_forget(base, ident.sha256)
    return record


REVOKED_CONTENT_FILE = "revoked-content.lst"


def _revoked_content(base: Path) -> set[str]:
    try:
        return {ln.strip() for ln in (base / REVOKED_CONTENT_FILE).read_text(encoding="utf-8").splitlines()
                if ln.strip()}
    except OSError:
        return set()


def _revoked_content_save(base: Path, shas: set[str]) -> None:
    write_text_atomic(base / REVOKED_CONTENT_FILE, "".join(f"{sha}\n" for sha in sorted(shas)))


def _revoked_content_forget(base: Path, sha: str) -> None:
    shas = _revoked_content(base)
    if sha in shas:
        _revoked_content_save(base, shas - {sha})


def revoke(path: str, *, root: Path | None = None) -> TrustRecord:
    """Mark a confirmation revoked. Kept, not deleted: "revoked" and "never
    confirmed" are different answers and the settings page shows which."""
    base = root or trust_root()
    real = _canonical(path)
    if _read(base, _key(real)) is None:
        raise TrustError(f"no confirmation recorded for {path}")
    with file_lock.exclusive(base / ".lock"):
        record = _read(base, _key(real))
        if record is None:
            raise TrustError(f"no confirmation recorded for {path}")
        revoked = TrustRecord(**{**asdict(record), "revoked_at": _now()})
        _write(base, _key(real), revoked)
        shas = {record.sha256}
        try:
            shas.add(identify(real).sha256)
        except OSError:
            pass
        _revoked_content_save(base, _revoked_content(base) | shas)
    return revoked


def program_state(path: str | None, *, root: Path | None = None,
                  fresh: bool = False) -> tuple[str, TrustRecord | None]:
    """(state, record) for one program path: confirmed / stale / revoked / unconfirmed / missing."""
    if not path:
        return MISSING, None
    real = _canonical(path)
    record = _read(root or trust_root(), _key(real))
    if not os.path.isfile(real):
        return (STALE if record is not None else MISSING), record
    if record is None:
        return UNCONFIRMED, None
    if record.revoked_at:
        return REVOKED, record
    try:
        ident = identify(real, fresh=fresh)
    except OSError:
        return STALE, record
    if (ident.sha256, ident.size, ident.mtime_ns) != (record.sha256, record.size, record.mtime_ns):
        return STALE, record
    return CONFIRMED, record


def list_records(root: Path | None = None) -> list[dict[str, Any]]:
    """Every record with its current state, for the settings page."""
    base = root or trust_root()
    out: list[dict[str, Any]] = []
    if not base.is_dir():
        return out
    for f in sorted(bounded_walk.glob(base, "*.json")):
        record = _read(base, f.stem)
        if record is None:
            continue
        state, _ = program_state(record.path, root=base)
        out.append({**asdict(record), "state": state})
    return out


def pack_dir_for(spec: Any, workspace: str | Path | None) -> Path | None:
    """The directory a pack's manifest sits in, by origin. None for builtin specs."""
    origin = getattr(spec, "origin", "builtin")
    if origin == "workspace" and workspace is not None:
        from .toolpacks import workspace_pack_dir
        return workspace_pack_dir(workspace, spec.name)
    if origin == "user":
        from .tool_settings import user_packs_dir
        root = getattr(spec, "registry_root", None)
        return user_packs_dir(Path(root) if root else None) / spec.name
    return None
