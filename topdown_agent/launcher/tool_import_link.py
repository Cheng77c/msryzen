"""Filesystem safety, tree traversal, and archive-type helpers for restricted tool import."""
from __future__ import annotations

import errno
import os
import shutil
import stat
from pathlib import Path

from topdown_agent.launcher.manifest import RestrictedToolSpec
from topdown_agent.launcher.paths import LauncherError
from topdown_agent.path_bounds import is_within

MAX_SCAN_DEPTH = 4
_TAR_SUFFIXES = (".tar.gz", ".tgz", ".tar")


def is_zip_archive(path: Path) -> bool:
    """Return True when ``path`` has a ``.zip`` filename suffix."""
    return path.name.lower().endswith(".zip")


def is_tar_archive(path: Path) -> bool:
    """Return True when ``path`` has a supported tar filename suffix."""
    low = path.name.lower()
    return any(low.endswith(sfx) for sfx in _TAR_SUFFIXES)


def is_archive_file(path: Path) -> bool:
    """Return True when ``path`` is a recognized zip or tar archive filename."""
    return is_zip_archive(path) or is_tar_archive(path)


def os_error_message(action: str, exc: OSError) -> str:
    """Format an OS error with a clearer disk-space message on ``ENOSPC``."""
    if exc.errno == errno.ENOSPC:
        return f"{action}: insufficient disk space ({exc})"
    return f"{action}: {exc}"


def check_regular_file(src_file: Path) -> None:
    """Reject symlinks and non-regular files via ``lstat``."""
    try:
        st = os.lstat(src_file)
    except OSError as exc:
        raise LauncherError(f"cannot inspect {src_file}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise LauncherError(f"symlink rejected inside import directory: {src_file}")
    if not stat.S_ISREG(st.st_mode):
        raise LauncherError(f"unsupported non-regular file inside import directory: {src_file}")


def copy_one_regular_file(src_file: Path, dst_file: Path) -> None:
    """Verify ``src_file`` is a regular file and copy it to ``dst_file``."""
    check_regular_file(src_file)
    try:
        shutil.copy2(src_file, dst_file)
    except OSError as exc:
        raise LauncherError(os_error_message(f"failed to copy {src_file.name}", exc)) from exc


def copy_dir_safe(src_dir: Path, dest_dir: Path) -> None:
    """Recursively copy ``src_dir`` to ``dest_dir`` while rejecting any symlink or special file."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    for root_str, dirnames, filenames in os.walk(src_dir, followlinks=False):
        root_path = Path(root_str)
        rel_root = root_path.relative_to(src_dir)
        out_root = dest_dir / rel_root
        out_root.mkdir(parents=True, exist_ok=True)
        for name in sorted(dirnames):
            candidate = root_path / name
            if candidate.is_symlink():
                raise LauncherError(f"symlink rejected inside import directory: {candidate}")
        for name in sorted(filenames):
            copy_one_regular_file(root_path / name, out_root / name)


def validate_dir_safe(src_dir: Path) -> None:
    """Verify every directory entry under ``src_dir`` is a regular file or non-symlink directory."""
    for root_str, dirnames, filenames in os.walk(src_dir, followlinks=False):
        root_path = Path(root_str)
        for name in sorted(dirnames):
            if (candidate := root_path / name).is_symlink():
                raise LauncherError(f"symlink rejected inside import directory: {candidate}")
        for name in sorted(filenames):
            check_regular_file(root_path / name)


def unwrap_single_root_dir(payload_dir: Path) -> Path:
    """Descend into a single non-symlink wrapper directory if one is present."""
    children = [p for p in payload_dir.iterdir() if p.name != "__MACOSX"]
    if len(children) == 1 and children[0].is_dir() and not children[0].is_symlink():
        return children[0]
    return payload_dir


def iter_tree_files(tree_root: Path) -> list[Path]:
    """Return sorted file paths under ``tree_root`` up to ``MAX_SCAN_DEPTH`` without following links."""
    found: list[Path] = []
    for root_str, dirnames, filenames in os.walk(tree_root, followlinks=False):
        root_path = Path(root_str)
        depth = len(root_path.relative_to(tree_root).parts)
        if depth >= MAX_SCAN_DEPTH:
            dirnames[:] = []
        dirnames.sort()
        for name in sorted(filenames):
            found.append(root_path / name)
    return found


def iter_regular_tree_files(tree_root: Path) -> list[Path]:
    """Return sorted regular (non-symlink) file paths under ``tree_root`` up to ``MAX_SCAN_DEPTH``."""
    regular: list[Path] = []
    for candidate in iter_tree_files(tree_root):
        try:
            st = os.lstat(candidate)
        except OSError:
            continue
        if stat.S_ISREG(st.st_mode):
            regular.append(candidate)
    return regular


def inspect_link_source(source_raw: Path) -> str:
    """Validate an in-place ``--link`` source via ``lstat`` and return ``'file'`` or ``'dir'``."""
    try:
        st = os.lstat(source_raw)
    except FileNotFoundError as exc:
        raise LauncherError(f"import source does not exist: {source_raw}") from exc
    except OSError as exc:
        raise LauncherError(f"cannot inspect link source {source_raw}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise LauncherError(f"symlink cannot be linked in place: {source_raw}")
    if stat.S_ISREG(st.st_mode):
        if is_archive_file(source_raw):
            raise LauncherError(
                f"cannot link archive in place (extract first or import without --link): {source_raw.name}"
            )
        return "file"
    if stat.S_ISDIR(st.st_mode):
        return "dir"
    raise LauncherError(f"link source must be a regular file or directory: {source_raw}")


def _check_link_entry(candidate: Path, dir_resolved: Path, *, is_file_entry: bool) -> None:
    try:
        st = os.lstat(candidate)
    except OSError as exc:
        raise LauncherError(f"cannot inspect {candidate}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        if not is_within(dir_resolved, candidate):
            raise LauncherError(
                f"escaping symlink rejected inside link directory: {candidate} "
                "(if the directory contains unrelated external symlinks, pass the verified "
                "tool binary file path directly to --link, such as the exact path reported by tool scan)"
            )
        return
    if is_file_entry and not stat.S_ISREG(st.st_mode):
        raise LauncherError(f"unsupported non-regular file inside link directory: {candidate}")


def validate_link_dir_safe(dir_resolved: Path) -> None:
    """Reject escaping symlinks and non-regular files inside a directory linked in place."""
    for root_str, dirnames, filenames in os.walk(dir_resolved, followlinks=False):
        root_path = Path(root_str)
        for name in sorted(dirnames):
            _check_link_entry(root_path / name, dir_resolved, is_file_entry=False)
        for name in sorted(filenames):
            _check_link_entry(root_path / name, dir_resolved, is_file_entry=True)


def assert_expected_tool(spec: RestrictedToolSpec, expected_tool: str | None) -> None:
    """Fail closed when the identified tool does not match ``expected_tool``."""
    if expected_tool is not None and spec.name != expected_tool:
        raise LauncherError(
            f"expected restricted tool {expected_tool!r}, but source matched {spec.name!r} ({spec.version})"
        )
