"""API key references: ``secret:<name>`` files (0600) under the state dir, ``env:<VAR>``, or ``none``."""
from __future__ import annotations

import errno
import os
import re
import stat
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from topdown_agent import platform_layer
from topdown_agent.common.atomic import write_text_atomic
from topdown_agent.platform_layer import fd as fd_helpers

EnvGetter = Callable[[str], str | None]

_SECRET_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
ENV_VAR_UNSET_CODE = "MODEL_ENV_VAR_UNSET"


class SecretError(Exception):
    """A key reference cannot be resolved; the message never contains key material."""

    def __init__(self, message: str, *, code: str | None = None, env_var: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.env_var = env_var


@dataclass(frozen=True)
class KeyRef:
    """A parsed ``api_key`` reference; ``name`` is None only for ``none``."""

    kind: Literal["secret", "env", "none"]
    name: str | None = None


def parse_key_ref(ref: str) -> KeyRef:
    """Parse ``secret:<name>``, ``env:<VAR>`` or ``none``.

    Raises:
        ValueError: The reference has another shape or an invalid name.
    """
    if ref == "none":
        return KeyRef("none")
    kind, _, name = ref.partition(":")
    if kind == "secret" and _SECRET_NAME.fullmatch(name):
        return KeyRef("secret", name)
    if kind == "env" and _ENV_NAME.fullmatch(name):
        return KeyRef("env", name)
    raise ValueError("api_key must be secret:<name>, env:<VAR> or none")


def secrets_dir(state_dir: Path) -> Path:
    """Directory holding one file per named model secret."""
    return state_dir / "secrets" / "models"


def write_secret(state_dir: Path, name: str, value: str) -> None:
    """Store ``value`` as secret ``name``: directories 0700, file 0600, atomic replace.

    Raises:
        ValueError: ``name`` is not a valid secret name.
        topdown_agent.common.atomic.StateFileWriteError: The write failed.
    """
    if not _SECRET_NAME.fullmatch(name):
        raise ValueError("invalid secret name")
    directory = secrets_dir(state_dir)
    for path in (directory.parent, directory):
        path.mkdir(mode=0o700, exist_ok=True, parents=True)
        os.chmod(path, 0o700)
    # mkstemp creates the temp file 0600 and os.replace keeps that mode.
    write_text_atomic(directory / name, value)


def read_secret(state_dir: Path, name: str) -> str:
    """Return secret ``name`` after checking it is a regular 0600 file owned by this process's user.

    Raises:
        SecretError: Missing, symlinked, wrong mode or owner, or empty.
    """
    path = secrets_dir(state_dir) / name
    try:
        fd = fd_helpers.open_nofollow(path, os.O_RDONLY)
    except FileNotFoundError as exc:
        raise SecretError(f"secret {name!r} does not exist") from exc
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise SecretError(f"secret {name!r} is a symlink") from exc
        raise SecretError(f"secret {name!r} cannot be opened") from exc
    with os.fdopen(fd, encoding="utf-8") as fh:
        info = os.fstat(fh.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise SecretError(f"secret {name!r} must be a regular file with mode 0600")
        if not platform_layer.IS_WINDOWS and hasattr(os, "getuid"):
            if stat.S_IMODE(info.st_mode) != 0o600:
                raise SecretError(f"secret {name!r} must be a regular file with mode 0600")
            if info.st_uid != os.getuid():
                raise SecretError(f"secret {name!r} is not owned by the backend user")
        value = fh.read().strip()
    if not value:
        raise SecretError(f"secret {name!r} is empty")
    return value


def resolve_api_key(ref: KeyRef, *, state_dir: Path, env_getter: EnvGetter) -> str | None:
    """Key material for ``ref``; None means the reference is ``none`` (no key is sent).

    Raises:
        SecretError: The secret file or environment variable is unusable.
    """
    if ref.kind == "none" or ref.name is None:
        return None
    if ref.kind == "secret":
        return read_secret(state_dir, ref.name)
    value = env_getter(ref.name)
    if not value:
        raise SecretError(
            f"environment variable {ref.name!r} is not set or empty",
            code=ENV_VAR_UNSET_CODE,
            env_var=ref.name,
        )
    return value
