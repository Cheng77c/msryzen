"""JSON serialization and strict fail-closed reading helpers."""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from topdown_agent.path_bounds import is_within


class StateFileCorrupt(RuntimeError):
    """Raised when a JSON state file cannot be read, parsed, or matched to its expected type."""

    code: str = "STATE_FILE_CORRUPT"

    def __init__(self, path: str | Path, detail: str) -> None:
        self.path = Path(path)
        self.detail = detail
        super().__init__(f"[{self.code}] {self.path}: {detail}")


def _display_path(path: Path, base_dir: Path | None) -> str:
    root = base_dir
    if root is None:
        if not path.is_absolute():
            return path.as_posix()
        root = Path.cwd()
    if is_within(root, path):
        return path.resolve().relative_to(root.resolve()).as_posix()
    return path.name


def dumps(
    obj: Any,
    *,
    indent: int | None = None,
    sort_keys: bool = False,
    ensure_ascii: bool = False,
    default: Callable[[Any], Any] | None = None,
) -> str:
    """Serialize ``obj`` to a JSON string, defaulting to ``ensure_ascii=False``.

    Args:
        obj: Value to serialize.
        indent: Optional indentation level passed to ``json.dumps``.
        sort_keys: Whether dictionary keys should be sorted.
        ensure_ascii: Escape non-ASCII characters when ``True``.
        default: Optional fallback serializer for non-JSON objects.

    Returns:
        JSON-encoded string.

    Raises:
        TypeError: If ``obj`` contains unserializable values and ``default`` is ``None``.
        ValueError: If serialization fails (e.g. circular references).
    """
    return json.dumps(
        obj,
        indent=indent,
        sort_keys=sort_keys,
        ensure_ascii=ensure_ascii,
        default=default,
    )


def read_json(
    path: str | Path,
    *,
    missing_ok: bool = False,
    expected_type: type[Any] | tuple[type[Any], ...] | None = None,
    base_dir: Path | None = None,
) -> Any:
    """Read and parse a JSON file, failing closed on corruption or I/O errors.

    Args:
        path: File path to read.
        missing_ok: Return ``None`` instead of raising ``FileNotFoundError`` when absent.
        expected_type: Optional root type (or tuple of types) enforced via ``isinstance``.
        base_dir: Optional root directory used to report relative paths in errors.

    Returns:
        Parsed JSON value, or ``None`` when the file is missing and ``missing_ok=True``.

    Raises:
        FileNotFoundError: If the file does not exist and ``missing_ok=False``.
        StateFileCorrupt: If the file is unreadable, invalid UTF-8/JSON, or fails ``expected_type``.
    """
    file_path = Path(path)
    shown = _display_path(file_path, base_dir)
    try:
        raw = file_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        if missing_ok:
            return None
        raise
    except (OSError, UnicodeDecodeError) as exc:
        raise StateFileCorrupt(shown, f"unreadable JSON file ({type(exc).__name__}): {exc}") from exc

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise StateFileCorrupt(shown, f"invalid JSON ({exc.msg})") from exc

    if expected_type is not None and not isinstance(data, expected_type):
        raise StateFileCorrupt(shown, f"unexpected JSON root type {type(data).__name__}")
    return data
