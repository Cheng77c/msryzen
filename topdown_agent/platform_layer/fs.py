"""Linux filesystem helpers for linking inputs, temporary directories, clones, and exclusive renames."""
from __future__ import annotations

import errno
import os
import stat
import tempfile


def link_or_copy(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> str:
    """Create a symbolic link at ``dst`` pointing to ``src`` and return ``"symlink"``.

    A relative ``src`` resolves relative to ``dst``'s directory; ``dst`` must not exist.
    """
    os.symlink(src, dst)
    return "symlink"


def mkdtemp(prefix: str = "tmp", dir: str | os.PathLike[str] | None = None) -> str:
    """Create a private temporary directory with mode ``0o700``."""
    return tempfile.mkdtemp(prefix=prefix, dir=dir)


_FICLONE = 0x40049409                 # linux/fs.h: _IOW(0x94, 9, int)


def clone_file(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> bool:
    """Make ``dst`` a copy-on-write clone of ``src`` via FICLONE; False when unsupported.

    Every failure (another volume, no support, a directory) returns False and leaves
    no ``dst`` behind; the caller then copies the bytes. ``dst`` must not exist. File
    attributes remain the caller's to copy (shutil.copystat).
    """
    created = []
    try:
        done = _clone_linux(src, dst, created)
    except Exception:                                  # noqa: BLE001 - "cannot clone" is any failure
        done = False
    if not done and created:
        try:
            os.unlink(dst)
        except FileNotFoundError:
            pass
    return done


def _clone_linux(src, dst, created=None) -> bool:
    import fcntl
    with open(src, "rb") as fi, open(dst, "xb") as fo:
        if created is not None:
            created.append(True)
        fcntl.ioctl(fo.fileno(), _FICLONE, fi.fileno())
    return True


class RenameNotSupported(OSError):
    """Safe exclusive rename is unavailable; no fallback name was created."""

    def __init__(self, src, dst, code, reason):
        super().__init__(code,
                         f"exclusive rename refused: {reason}; "
                         f"当前文件系统不支持安全改名，请手动移走：{os.fspath(src)}；"
                         f"预期目标：{os.fspath(dst)}",
                         os.fspath(src))


def _inside(root, path) -> bool:
    from topdown_agent.path_bounds import is_within
    return is_within(root, os.path.dirname(os.path.abspath(path)))


def rename_noreplace(src, dst, *, managed_root=None, src_dir_fd=None, dst_dir_fd=None) -> None:
    """Move a directory entry without replacing an existing destination.

    Uses ``renameat2(RENAME_NOREPLACE)``; an unsupported kernel/filesystem
    falls back to link + unlink for files and refuses directories.
    Refusal includes the source for manual recovery; callers propagate it as
    OSError and retain the original item. Optional directory descriptors keep
    file publication on already opened parents when those parents have been
    renamed.

    With ``managed_root`` (the product's own output directory) and a ``dst``
    inside it, a directory on a filesystem without RENAME_NOREPLACE is renamed
    after an lstat shows ``dst`` absent; one node never runs concurrently, so
    that window is accepted. Anywhere else the refusal stands.
    """
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    rename = getattr(libc, "renameat2", None)
    if rename is None:
        raise RenameNotSupported(src, dst, errno.ENOSYS, "renameat2 is unavailable")
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(src_dir_fd if src_dir_fd is not None else -100, os.fsencode(src),
              dst_dir_fd if dst_dir_fd is not None else -100, os.fsencode(dst), 1) != 0:
        code = ctypes.get_errno()
        if code not in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
            raise OSError(code, os.strerror(code), os.fspath(dst))
    else:
        return

    mode = os.stat(src, dir_fd=src_dir_fd, follow_symlinks=False).st_mode
    if stat.S_ISLNK(mode):
        # Hard links to symlinks lose their content on some NAS (EIO on readlink): recreate it.
        os.symlink(os.readlink(src, dir_fd=src_dir_fd), dst, dir_fd=dst_dir_fd)
        os.unlink(src, dir_fd=src_dir_fd)
        return
    if not stat.S_ISDIR(mode):
        try:
            os.link(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd, follow_symlinks=False)
        except FileExistsError:
            raise
        except OSError as exc:
            raise RenameNotSupported(src, dst, exc.errno,
                                     "hard links unavailable; "
                                     "requires hard links or RENAME_NOREPLACE") from exc
        os.unlink(src, dir_fd=src_dir_fd)
        return

    if managed_root is not None and src_dir_fd is None and dst_dir_fd is None and _inside(managed_root, dst):
        try:
            os.lstat(dst)
        except FileNotFoundError:
            os.rename(src, dst)
            return
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), os.fspath(dst))
    raise RenameNotSupported(src, dst, code,
                             "directories require atomic RENAME_NOREPLACE")
