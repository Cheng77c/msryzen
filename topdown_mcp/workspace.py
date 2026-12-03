"""The one path rule this server has: everything read lives under --workspace.

``realpath`` on both sides, deliberately. A symlink inside the workspace that
points outside it **is** outside it, and this server hands its bytes to an
external client that the approval chain never sees. The agent side has the
same rule and the same consequence (baseline mzML files are symlinks, and
``submit`` refuses them until the target is exposed) — the difference is only
that there the user can expose the target, and here they cannot.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class WorkspaceError(ValueError):
    """A path the server refuses to read. Carried to the client as the message."""


@dataclass(frozen=True)
class Workspace:
    """A resolved, existing directory that bounds every file read."""

    root: Path

    @classmethod
    def open(cls, raw: str | Path) -> "Workspace":
        root = Path(raw).expanduser()
        try:
            resolved = root.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise WorkspaceError(f"workspace {str(raw)!r} cannot be resolved: {exc}") from exc
        if not resolved.is_dir():
            raise WorkspaceError(f"workspace {str(raw)!r} is not a directory")
        return cls(resolved)

    def resolve_file(self, candidate: str) -> Path:
        """An existing regular file under the root, or ``WorkspaceError``.

        A relative path is taken relative to the root; an absolute one must
        already be inside it. Both are fully resolved before the containment
        check, so ``../`` and symlinks cannot walk out.
        """
        if not candidate or not str(candidate).strip():
            raise WorkspaceError("path is empty")
        raw = Path(str(candidate)).expanduser()
        target = raw if raw.is_absolute() else self.root / raw
        try:
            resolved = target.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise WorkspaceError(f"path {candidate!r} cannot be resolved: {exc}") from exc
        if not resolved.is_relative_to(self.root):
            # The resolved location is not echoed back: it is outside the
            # workspace, which is exactly the thing the caller may not learn.
            raise WorkspaceError(f"path {candidate!r} is outside the workspace")
        if not resolved.is_file():
            raise WorkspaceError(f"path {candidate!r} is not a regular file")
        return resolved

    def relative(self, path: Path) -> str:
        """How a resolved path is reported back — workspace-relative, never absolute."""
        return str(path.relative_to(self.root))
