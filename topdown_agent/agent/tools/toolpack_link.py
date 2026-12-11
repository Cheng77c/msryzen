"""Link an existing program to a registered pack: path checks, version check, recorded program path.

Shared by the model's ``link`` action and the settings guided flow, so both refuse
the same paths and record the same setting. Detection never runs a candidate; the
declared version check runs here, after the user approved the link.
"""
from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from topdown_agent import path_bounds
from topdown_agent.service import beneath_io, sac, tool_settings, tool_status, tool_supply, trust

_CTRL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_FORBIDDEN_FIRST_PARTS = frozenset({"proc", "sys", "dev"})
_HASH_CHUNK = 1 << 20


class LinkError(ValueError):
    """A link request refused before or during verification; ``code`` is the envelope error code."""

    def __init__(self, code: str, message: str, *, next_step: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.next_step = next_step


@dataclass(frozen=True, slots=True)
class ProgramFile:
    """A validated program file: canonical path and content digest."""

    path: Path
    sha256: str


@dataclass(frozen=True, slots=True)
class LinkedTool:
    """One tool pointed at the program, with the version the declared check read."""

    tool: str
    path: str
    version: str | None
    trust_state: str


def _reject_link_ancestors(cand: Path) -> None:
    for cur in (cand, *cand.parents):
        if cur == cur.parent:
            return
        if path_bounds.is_link_or_junction(cur):
            raise LinkError("INVALID_PATH", f"{cand} goes through a symbolic link; name the real file instead")


def _digest_fd(fd: int) -> str:
    hasher = hashlib.sha256()
    with os.fdopen(os.dup(fd), "rb") as fh:
        for chunk in iter(lambda: fh.read(_HASH_CHUNK), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _open_checked(raw: str | None, field: str) -> tuple[Path, int]:
    """A normalized absolute regular file reached without links, opened beneath its parent (caller closes)."""
    text = (raw or "").strip()
    if not text or _CTRL_CHAR_RE.search(text):
        raise LinkError("INVALID_PATH", f"{field} must be a non-empty path without control characters")
    try:
        path_bounds.check_path_text(text, field)
    except path_bounds.PathBoundsError as exc:
        raise LinkError("INVALID_PATH", str(exc)) from exc
    cand = Path(text)
    if not cand.is_absolute() or ".." in cand.parts or Path(os.path.normpath(cand)) != cand:
        raise LinkError("INVALID_PATH", f"{field} must be a normalized absolute path without '..': {text}")
    if len(cand.parts) >= 2 and cand.parts[1].lower() in _FORBIDDEN_FIRST_PARTS:
        raise LinkError("INVALID_PATH", f"{field} points into a system directory: {text}")
    _reject_link_ancestors(cand)
    try:
        fd = beneath_io.open_read(cand.parent, cand.name)
    except (beneath_io.BeneathPathError, OSError) as exc:
        raise LinkError("INVALID_PATH", f"cannot open {text} without following links: {exc}") from exc
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise LinkError("INVALID_PATH", f"{text} is not a regular file")
    return cand, fd


def validate_program_file(raw: str | None, field: str = "program_path") -> ProgramFile:
    """A normalized absolute regular file reached without links, and its sha256.

    Sync (touches the filesystem): call through a worker thread.
    """
    cand, fd = _open_checked(raw, field)
    try:
        return ProgramFile(cand, _digest_fd(fd))
    finally:
        os.close(fd)


def copy_program_file(raw: str | None, dest: Path, field: str = "archive_path") -> ProgramFile:
    """Copy the checked file through the descriptor that was checked into ``dest`` (created new).

    The copy and the sha256 of exactly the bytes written are what later steps verify and use, so
    replacing the original afterwards changes nothing. Sync: call through a worker thread.
    """
    _cand, fd = _open_checked(raw, field)
    hasher = hashlib.sha256()
    try:
        with os.fdopen(os.dup(fd), "rb") as src, open(dest, "xb") as out:
            for chunk in iter(lambda: src.read(_HASH_CHUNK), b""):
                hasher.update(chunk)
                out.write(chunk)
    finally:
        os.close(fd)
    return ProgramFile(dest, hasher.hexdigest())


def suite_tool_specs(view_tools: Mapping[str, Any], suite_id: str) -> list[Any]:
    """The tool specs a suite declares, in name order."""
    return [
        spec for name, spec in sorted(view_tools.items())
        if getattr(getattr(spec, "pack", None), "suite_id", None) == suite_id
    ]


def link_tools_sync(
    pairs: Sequence[tuple[Any, ProgramFile]], *, root: Path | None = None, service: Any | None = None,
) -> list[LinkedTool]:
    """Check every (tool, program) pair, then record all paths (all or none).

    The declared version check runs in the tool sandbox through ``tool_supply``; a refusal
    for any pair leaves every setting untouched.
    """
    cfgs = getattr(getattr(service, "config", None), "binaries", {}) if service is not None else {}
    runtimes = service._runtimes() if service is not None and hasattr(service, "_runtimes") else None
    checked: list[tuple[Any, tool_supply.PathValidationResult]] = []
    probed: set[Path] = set()
    for spec, program in pairs:
        if program.path not in probed:
            try:
                sac.preflight_import([program.path], label=spec.name)
            except sac.SacPreflightError as exc:
                raise LinkError(exc.error_code, str(exc), next_step=exc.next_step) from exc
            probed.add(program.path)
        res = tool_supply.validate_path_result(spec, str(program.path), cfgs.get(spec.name), root=root,
                                               runtimes=runtimes)
        if not res.ok or res.path is None:
            raise LinkError(res.error_code or "INVALID_PATH",
                            f"{spec.name}: {res.message or 'the program was refused'}")
        checked.append((spec, res))
    for spec, res in checked:
        tool_settings.set_path(spec.name, str(res.path), root=root)
    tool_status.invalidate()
    return [
        LinkedTool(spec.name, str(res.path), res.version, trust.program_state(str(res.path), root=root)[0])
        for spec, res in checked
    ]
