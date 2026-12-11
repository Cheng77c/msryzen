"""Descriptor-relative conversion files and SQLite rollback-journal I/O.

SQLite's default VFS resolves directory links back to path strings. This small
private VFS keeps database, journal and temporary files on the same open
directory as the rest of a conversion. The caller holds an exclusive lock for
the entire connection lifetime; WAL, attached databases and shared connections
are deliberately unavailable here.
"""
from __future__ import annotations

from contextlib import contextmanager, suppress
import ctypes as C
import errno
import os
from pathlib import Path
import shutil
import stat
import struct
import time
import uuid

from topdown_agent.common.atomic import commit_atomic


class BoundedReadError(ValueError):
    stop_reason = "reader_unbounded"


def _reader_stop(detail):
    return BoundedReadError(
        "Row group cannot be read within the bounded page/record budget: " + detail +
        ". Ask the producer to export flat PLAIN/dictionary columns with smaller "
        "data and dictionary pages or smaller row groups, preserving values and unit metadata")


def _page_header(data):
    """Read only bounded CompactProtocol page headers, never page payloads."""
    pos = 0

    def take(count):
        nonlocal pos
        if count < 0 or pos + count > len(data):
            raise _reader_stop("page header is incomplete or exceeds 64 KiB")
        result = data[pos:pos + count]
        pos += count
        return result

    def integer():
        result = 0
        for shift in range(0, 70, 7):
            byte = take(1)[0]
            result |= (byte & 127) << shift
            if not byte & 128:
                return result
        raise _reader_stop("page header integer is too long")

    def value(kind, depth):
        if depth > 8:
            raise _reader_stop("page header nesting exceeds the reader budget")
        if kind in (1, 2):
            return kind == 1
        if kind == 3:
            return take(1)[0]
        if kind in (4, 5, 6):
            raw = integer()
            return (raw >> 1) ^ -(raw & 1)
        if kind == 7:
            take(8)
            return None
        if kind == 8:
            take(integer())
            return None
        if kind == 12:
            fields, field = {}, 0
            while True:
                byte = take(1)[0]
                if byte == 0:
                    return fields
                delta, kind = byte >> 4, byte & 15
                field = field + delta if delta else value(4, depth + 1)
                fields[field] = value(kind, depth + 1)
        raise _reader_stop("page header contains an unsupported field type")

    try:
        result = value(12, 0)
        return result, pos
    finally:
        # Drop the recursive closure before returning its captured input buffer.
        value = None


_LENGTH = struct.Struct("<i").unpack_from


def _string_width(payload, *, expected=None):
    """PLAIN byte-array lengths give an exact upper bound before Arrow expands rows."""
    pos = count = width = 0
    end = len(payload)
    while pos < end:
        if pos + 4 > end:
            raise _reader_stop("incomplete flat string length")
        size = _LENGTH(payload, pos)[0]
        pos += 4
        if size < 0 or pos + size > end:
            raise _reader_stop("incomplete flat string value")
        if size > width:
            width = size
        pos += size
        count += 1
    if expected is not None and count != expected:
        raise _reader_stop("dictionary entry count differs from its page header")
    return width


def _decompress_page(payload, size, compression):
    """Decode the Parquet block format, including legacy Hadoop LZ4 pages."""
    import pyarrow as pa

    # Arrow 20 names on-disk LZ4_RAW as LZ4, and legacy LZ4 as UNKNOWN.
    # The latter is the only native-reader codec without a display name.
    if compression in ("LZ4", "LZ4_RAW", "LZ4_HADOOP", "UNKNOWN"):
        codec = pa.Codec("lz4_raw")
        if compression != "LZ4_RAW":
            # Check all Hadoop block lengths before allocating or decoding.
            pos = total = 0
            while pos + 8 <= len(payload):
                raw = int.from_bytes(payload[pos:pos + 4], "big")
                compressed = int.from_bytes(payload[pos + 4:pos + 8], "big")
                if compressed > len(payload) - pos - 8 or raw > size - total:
                    break
                pos += 8 + compressed
                total += raw
            if pos == len(payload) and total == size:
                decoded = bytearray(size)
                pos = written = 0
                try:
                    while pos < len(payload):
                        raw = int.from_bytes(payload[pos:pos + 4], "big")
                        compressed = int.from_bytes(payload[pos + 4:pos + 8], "big")
                        pos += 8
                        block = codec.decompress(memoryview(payload)[pos:pos + compressed], raw)
                        if len(block) != raw:
                            break
                        decoded[written:written + raw] = block
                        del block
                        pos += compressed
                        written += raw
                    else:
                        return decoded
                except MemoryError:
                    raise
                except (ValueError, OSError, pa.ArrowException):
                    pass
                del decoded
            # Like the native reader, retain compatibility with early raw LZ4.
        return codec.decompress(payload, size)
    codec = {"SNAPPY": "snappy", "GZIP": "gzip", "ZSTD": "zstd", "BROTLI": "brotli"}.get(compression, compression.lower())
    return pa.Codec(codec).decompress(payload, size)


def parquet_batch_plan(source, reader, *, budget, batch_bytes, batch_rows, field_bytes, cancel=None):
    """Bound live column pages/dictionaries and expanded rows, independent of group size.

    A batch of rows needs one decoded page (plus the dictionary, if any) from each
    column at a time; pages are loaded one after another, so only one compressed
    input buffer is in flight beside them. The estimate is therefore the sum of the
    per-column resident page and dictionary plus the largest single load, not the
    sum of every column's load peak.

    Arrow buffered streams avoid whole-column ReadAt allocations. Preflight reads
    one page at a time; numeric pages need headers only. String PLAIN pages and
    dictionaries are inspected for their maximum value width. Other string
    encodings need a producer re-export until an equivalent bound is available.
    """
    import pyarrow as pa

    plans = []
    file_size = Path(source).stat().st_size
    with Path(source).open("rb") as stream:
        for group_index in range(reader.metadata.num_row_groups):
            group = reader.metadata.row_group(group_index)
            if not group.num_rows:
                plans.append(batch_rows)
                continue
            live = transient = row_width = 0
            for column_index in range(group.num_columns):
                column = group.column(column_index)
                descriptor = reader.schema.column(column_index)
                if descriptor.max_repetition_level or descriptor.max_definition_level > 1:
                    raise _reader_stop("column is not a flat scalar")
                offsets = [column.data_page_offset]
                if column.has_dictionary_page:
                    offsets.append(column.dictionary_page_offset)
                pos = min(offsets)
                end = pos + column.total_compressed_size
                if pos < 4 or end > file_size:
                    raise _reader_stop("column page range is inconsistent")
                page_raw = dictionary_peak = width = dictionary_width = loading = 0
                while pos < end:
                    if cancel is not None:
                        cancel()
                    stream.seek(pos)
                    header, size = _page_header(stream.read(min(65536, end - pos)))
                    page_type, raw, compressed = (header.get(k) for k in (1, 2, 3))
                    if (not all(isinstance(n, int) and n >= 0 for n in (page_type, raw, compressed))
                            or pos + size + compressed > end):
                        raise _reader_stop("page sizes are inconsistent")
                    if page_type not in (0, 2, 3):
                        raise _reader_stop("page kind is not supported")
                    page_raw = max(page_raw, raw)
                    loading = max(loading, compressed)
                    if page_type == 2:
                        dictionary_peak = max(dictionary_peak, raw * 6)
                    # Include fixed per-column input/header buffers and decoder state.
                    if (live + page_raw + dictionary_peak + 256 * 1024
                            + max(transient, loading) > budget):
                        raise _reader_stop("simultaneously live pages/dictionaries exceed the reader budget")
                    if descriptor.physical_type == "BYTE_ARRAY":
                        details = header.get({0: 5, 2: 7, 3: 8}[page_type], {})
                        encoding = details.get(2 if page_type in (0, 2) else 4)
                        if page_type != 2 and encoding in (2, 8):
                            if not column.has_dictionary_page:
                                raise _reader_stop("dictionary data has no dictionary page")
                            width = max(width, dictionary_width)
                        elif encoding == 0:
                            stream.seek(pos + size)
                            payload = stream.read(compressed)
                            prefix = details.get(5, 0) + details.get(6, 0) if page_type == 3 else 0
                            encoded = payload[prefix:]
                            if column.compression != "UNCOMPRESSED" and (page_type != 3 or details.get(7, True)):
                                try:
                                    encoded = _decompress_page(encoded, raw - prefix, column.compression)
                                except MemoryError:
                                    raise
                                except (ValueError, pa.ArrowException) as exc:
                                    raise _reader_stop("string-page codec cannot be bounded by this reader") from exc
                            if page_type == 0 and descriptor.max_definition_level:
                                if len(encoded) < 4:
                                    raise _reader_stop("incomplete definition levels")
                                skip = 4 + int.from_bytes(encoded[:4], "little")
                                if skip > len(encoded):
                                    raise _reader_stop("incomplete definition levels")
                                encoded = encoded[skip:]
                            current = _string_width(encoded, expected=details.get(1) if page_type == 2 else None)
                            if current > field_bytes:
                                raise _reader_stop("string value exceeds the bounded 16 MiB record limit")
                            width = max(width, current)
                            if page_type == 2:
                                dictionary_width = current
                            del payload, encoded
                        else:
                            raise _reader_stop("string-page encoding needs a bounded PLAIN/dictionary export")
                    pos += size + compressed
                live += page_raw + dictionary_peak + 256 * 1024
                transient = max(transient, loading)
                # Four bytes per Unicode code point plus Python/TSV object overhead.
                row_width += 4 * width + 256
            plans.append(max(1, min(batch_rows, batch_bytes // max(1, row_width))))
    return plans


def require_directory_io():
    if (os.name != "posix" or os.open not in os.supports_dir_fd
            or not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "pread")):
        raise ValueError("Conversion writes require descriptor-relative directory I/O; "
                         "this conversion writer is unavailable on Windows. Use a Linux "
                         "conversion host and transfer the verified TSV and receipt.")


class Directory:
    def __init__(self, path, *, parent=None):
        require_directory_io()
        self.path = Path(path)
        self.databases = []
        self.owned = None
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
        if parent is not None:
            self.fd = os.open(self.path.name, flags, dir_fd=parent.fd)
        else:
            self.fd = os.open(self.path.anchor, flags)
            try:
                for name in self.path.parts[1:]:
                    child = os.open(name, flags, dir_fd=self.fd)
                    os.close(self.fd)
                    self.fd = child
            except BaseException:
                os.close(self.fd)
                raise

    @classmethod
    def create(cls, path, *, parent):
        """Open a new empty directory and retain its creation identity."""
        path = Path(path)
        os.mkdir(path.name, mode=0o700, dir_fd=parent.fd)
        created = os.stat(path.name, dir_fd=parent.fd, follow_symlinks=False)
        directory = cls(path, parent=parent)
        try:
            opened = os.fstat(directory.fd)
            with os.scandir(directory.fd) as entries:
                empty = next(entries, None) is None
            if ((created.st_dev, created.st_ino) != (opened.st_dev, opened.st_ino)
                    or not empty):
                raise ValueError("New conversion directory changed or is not empty")
            directory.owned = {}
            if parent.owned is not None:
                parent.owned[path.name] = (opened.st_dev, opened.st_ino)
            return directory
        except BaseException:
            directory.__exit__()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            for database in reversed(self.databases):
                database.close()
        finally:
            os.close(self.fd)

    def __truediv__(self, name):
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("Conversion file name must be a single component")
        return File(self, name)

    @contextmanager
    def temporary(self, prefix):
        name = prefix + uuid.uuid4().hex
        with Directory.create(self.path / name, parent=self) as child:
            try:
                yield child
            finally:
                # Clean the held directory, never the possibly replaced name.
                for entry in os.listdir(child.fd):
                    if stat.S_ISDIR(os.stat(entry, dir_fd=child.fd, follow_symlinks=False).st_mode):
                        shutil.rmtree(entry, dir_fd=child.fd)
                    else:
                        os.unlink(entry, dir_fd=child.fd)
                try:
                    named = os.stat(name, dir_fd=self.fd, follow_symlinks=False)
                    opened = os.fstat(child.fd)
                    if (named.st_dev, named.st_ino) == (opened.st_dev, opened.st_ino):
                        os.rmdir(name, dir_fd=self.fd)
                except FileNotFoundError:
                    pass
                if self.owned is not None:
                    self.owned.pop(name, None)

    def replace(self, source: str, target: str) -> None:
        if self.owned is None:
            commit_atomic(source, target, dst_dir_fd=self.fd)
            return
        with (self / source).open("rb") as stream:
            (self / source).check_fd(stream.fileno())
            os.fsync(stream.fileno())
        if (self / target).exists():
            with (self / target).open("rb"):
                pass
        try:
            commit_atomic(source, target, dst_dir_fd=self.fd, sync_file=False)
        finally:
            # The rename may already have succeeded when directory sync fails.
            with suppress(OSError):
                info = (self / target).lstat()
                if (info.st_dev, info.st_ino) == self.owned[source]:
                    self.owned[target] = self.owned.pop(source)

    def publish(self, name, target):
        """The existing exclusive file publication protocol, using held parents."""
        from topdown_agent.platform_layer.fs import rename_noreplace
        source = self / name
        with source.open("rb") as stream:
            source.check_fd(stream.fileno())
            rename_noreplace(name, target.name, src_dir_fd=self.fd, dst_dir_fd=target.directory.fd)
        if self.owned is not None:
            self.owned.pop(name, None)
        os.fsync(self.fd)
        os.fsync(target.directory.fd)

    def validate(self):
        from .bounded_walk import TraversalIncomplete, WalkLimits
        limits, visited, started = WalkLimits(), 0, time.monotonic()

        def visit(directory, depth):
            nonlocal visited
            found = {}
            with os.scandir(directory.fd) as entries:
                for entry in entries:
                    visited += 1
                    if visited > limits.max_entries or time.monotonic() - started >= limits.max_seconds:
                        raise TraversalIncomplete("Conversion state inventory incomplete")
                    info = entry.stat(follow_symlinks=False)
                    identity = (info.st_dev, info.st_ino)
                    if directory.owned is not None:
                        expected = directory.owned.get(entry.name)
                        if expected != identity:
                            raise ValueError(f"Conversion state contains a changed or unowned entry: {entry.name}")
                    found[entry.name] = identity
                    if stat.S_ISDIR(info.st_mode):
                        if depth >= limits.max_depth:
                            raise TraversalIncomplete("Conversion state inventory depth exceeded")
                        with Directory(directory.path / entry.name, parent=directory) as child:
                            visit(child, depth + 1)
                    elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                        raise ValueError(f"Conversion state contains a linked or nonordinary path: {entry.name}")
            directory.owned = found

        visit(self, 0)

    @contextmanager
    def lock(self):
        from topdown_agent.platform_layer import file_lock
        deadline = time.monotonic() + 0.1
        thread_lock = file_lock._thread_lock(self.path / "lock")
        if not thread_lock.acquire(timeout=0.1):
            raise file_lock.LockTimeout("Conversion is already running")
        try:
            with (self / "lock").open("a+b") as stream:
                while not file_lock.lock_handle(stream, blocking=False):
                    if time.monotonic() >= deadline:
                        raise file_lock.LockTimeout("Conversion is already running")
                    time.sleep(0.01)
                try:
                    yield
                finally:
                    file_lock.unlock_handle(stream)
        finally:
            thread_lock.release()


class File:
    def __init__(self, directory, name):
        self.directory, self.name = directory, name

    def __fspath__(self):
        # Display/identity only. All I/O uses the directory descriptor.
        return os.fspath(self.directory.path / self.name)

    def __str__(self):
        return os.fspath(self)

    def lstat(self):
        return os.stat(self.name, dir_fd=self.directory.fd, follow_symlinks=False)

    def exists(self):
        try:
            self.lstat()
            return True
        except FileNotFoundError:
            return False

    def is_file(self):
        try:
            return stat.S_ISREG(self.lstat().st_mode)
        except FileNotFoundError:
            return False

    def check_fd(self, fd):
        info, named = os.fstat(fd), self.lstat()
        identity = (info.st_dev, info.st_ino)
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or identity != (named.st_dev, named.st_ino)
                or (self.directory.owned is not None and self.directory.owned.get(self.name) != identity)):
            raise ValueError(f"Conversion path must remain an ordinary unlinked file: {self}")

    def open_fd(self, flags):
        # Never truncate until the opened file and its directory entry agree.
        owned = self.directory.owned
        creating = False
        if owned is not None:
            if self.name in owned and not flags & os.O_EXCL:
                # Reopen only a file already checked for this conversion.
                flags &= ~os.O_CREAT
            elif flags & os.O_CREAT:
                flags |= os.O_EXCL
                creating = True
            else:
                raise ValueError(f"Conversion file is not owned by this attempt: {self.name}")
        fd = os.open(self.name, flags | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK,
                     0o600, dir_fd=self.directory.fd)
        try:
            if creating:
                info = os.fstat(fd)
                owned[self.name] = (info.st_dev, info.st_ino)
            self.check_fd(fd)
            return fd
        except BaseException:
            os.close(fd)
            raise

    def open(self, mode="r", **kwargs):
        flags = os.O_RDWR if "+" in mode else (os.O_RDONLY if "r" in mode else os.O_WRONLY)
        if "w" in mode or "a" in mode or "x" in mode:
            flags |= os.O_CREAT
        if "x" in mode:
            flags |= os.O_EXCL
        if "a" in mode:
            flags |= os.O_APPEND
        fd = self.open_fd(flags)
        try:
            if "w" in mode:
                self.check_fd(fd)
                os.ftruncate(fd, 0)
            return os.fdopen(fd, mode, **kwargs)
        except BaseException:
            os.close(fd)
            raise

    def read_text(self, *, encoding="utf-8"):
        with self.open(encoding=encoding) as stream:
            return stream.read()


# Public SQLite VFS ABI, version 1 (rollback journals; no shared-memory methods).
_P, _I, _Q = C.c_void_p, C.c_int, C.c_int64
_SIGNATURES = {
    "xClose": (_P,), "xRead": (_P, _P, _I, _Q), "xWrite": (_P, _P, _I, _Q),
    "xTruncate": (_P, _Q), "xSync": (_P, _I), "xFileSize": (_P, C.POINTER(_Q)),
    "xLock": (_P, _I), "xUnlock": (_P, _I),
    "xCheckReservedLock": (_P, C.POINTER(_I)), "xFileControl": (_P, _I, _P),
    "xSectorSize": (_P,), "xDeviceCharacteristics": (_P,),
    "xOpen": (_P, C.c_char_p, _P, _I, C.POINTER(_I)),
    "xDelete": (_P, C.c_char_p, _I),
    "xAccess": (_P, C.c_char_p, _I, C.POINTER(_I)),
    "xFullPathname": (_P, C.c_char_p, _I, _P),
}


class _Methods(C.Structure):
    _fields_ = [("version", _I)] + [(name, _P) for name in list(_SIGNATURES)[:12]]


class _Handle(C.Structure):
    _fields_ = [("methods", C.POINTER(_Methods))]


class _VFS(C.Structure):
    _fields_ = [("version", _I), ("szOsFile", _I), ("mxPathname", _I),
                ("pNext", _P), ("zName", C.c_char_p), ("pAppData", _P)] + [
        (name, _P) for name in ("xOpen", "xDelete", "xAccess", "xFullPathname",
            "xDlOpen", "xDlError", "xDlSym", "xDlClose", "xRandomness", "xSleep",
            "xCurrentTime", "xGetLastError")]


class SQLiteFiles:
    def __init__(self, file):
        import _sqlite3
        self.file, self.directory = file, file.directory
        self.handles, self.callbacks = {}, []
        self.api = C.CDLL(getattr(_sqlite3, "__file__", None))
        self.api.sqlite3_vfs_find.argtypes = [C.c_char_p]
        self.api.sqlite3_vfs_find.restype = C.POINTER(_VFS)
        self.api.sqlite3_vfs_register.argtypes = [C.POINTER(_VFS), _I]
        self.api.sqlite3_vfs_unregister.argtypes = [C.POINTER(_VFS)]
        base = self.api.sqlite3_vfs_find(None)
        if not base:
            raise ValueError("Conversion SQLite directory I/O is unavailable")
        self.vfs = _VFS.from_buffer_copy(base.contents)
        self.name = ("conversion_" + uuid.uuid4().hex).encode()
        self.vfs.version, self.vfs.szOsFile, self.vfs.zName = 1, C.sizeof(_Handle), self.name
        self.methods = _Methods(version=1)
        for name in list(_SIGNATURES)[:12]:
            setattr(self.methods, name, self._callback(name))
        for name in ("xOpen", "xDelete", "xAccess", "xFullPathname"):
            setattr(self.vfs, name, self._callback(name))
        if self.api.sqlite3_vfs_register(C.byref(self.vfs), 0):
            raise ValueError("Conversion SQLite directory I/O could not be registered")
        self.directory.databases.append(self)

    def _callback(self, name):
        def call(*args):
            try:
                return getattr(self, name)(*args)
            except OSError as exc:
                if exc.errno in (errno.ENOSPC, errno.EDQUOT, errno.EFBIG):
                    return 13  # SQLITE_FULL preserves output/index space failures.
                return 14 if name == "xOpen" else 10
            except MemoryError:
                return 7  # SQLITE_NOMEM
            except Exception:
                # Exceptions cannot cross the SQLite C ABI. The error reaches
                # the ordinary sqlite3 transaction/rollback path instead.
                return 14 if name == "xOpen" else 10  # CANTOPEN / IOERR
        callback = C.CFUNCTYPE(_I, *_SIGNATURES[name])(call)
        self.callbacks.append(callback)
        return C.cast(callback, _P).value

    def close(self):
        self.api.sqlite3_vfs_unregister(C.byref(self.vfs))
        # Normally SQLite has closed them all. Also release them if opening the
        # connection itself failed partway through initialization.
        for fd, _, _ in self.handles.values():
            os.close(fd)
        self.handles.clear()

    def _file(self, name):
        name = os.fsdecode(name)
        allowed = {str(self.file) + suffix for suffix in ("", "-journal", "-wal", "-shm")}
        if name not in allowed:
            raise ValueError("Unexpected conversion database file")
        return self.directory / Path(name).name

    def xFullPathname(self, vfs, name, size, target):
        encoded = os.fsencode(self._file(name)) + b"\0"
        if len(encoded) > size:
            return 14
        C.memmove(target, encoded, len(encoded))
        return 0

    def xOpen(self, vfs, name, handle, flags, out_flags):
        temporary = name is None
        file = self.directory / ("sqlite-temp-" + uuid.uuid4().hex) if temporary else self._file(name)
        if not temporary and file.name.endswith(("-wal", "-shm")):
            return 14  # This private connection supports rollback journals only.
        mode = os.O_RDWR if flags & 2 else os.O_RDONLY
        if flags & 4:
            mode |= os.O_CREAT
        if temporary or flags & 16:
            mode |= os.O_EXCL
        fd = file.open_fd(mode)
        if temporary:
            os.unlink(file.name, dir_fd=self.directory.fd)
        self.handles[handle] = (fd, file, temporary)
        C.cast(handle, C.POINTER(_Handle)).contents.methods = C.pointer(self.methods)
        if out_flags:
            out_flags[0] = flags
        return 0

    def xClose(self, handle):
        fd, _, _ = self.handles.pop(handle)
        os.close(fd)
        return 0

    def xRead(self, handle, target, size, offset):
        data = os.pread(self.handles[handle][0], size, offset)
        C.memmove(target, data, len(data))
        if len(data) != size:
            C.memset(target + len(data), 0, size - len(data))
            return 522  # SQLITE_IOERR_SHORT_READ
        return 0

    def _writable(self, handle):
        fd, file, temporary = self.handles[handle]
        if not temporary:
            file.check_fd(fd)
        return fd

    def xWrite(self, handle, source, size, offset):
        fd = self._writable(handle)
        data = C.string_at(source, size)
        while data:
            count = os.pwrite(fd, data, offset)
            if not count:
                return 10
            data, offset = data[count:], offset + count
        return 0

    def xTruncate(self, handle, size):
        os.ftruncate(self._writable(handle), size)
        return 0

    def xSync(self, handle, flags):
        os.fsync(self.handles[handle][0])
        os.fsync(self.directory.fd)
        return 0

    def xFileSize(self, handle, target):
        target[0] = os.fstat(self.handles[handle][0]).st_size
        return 0

    def xLock(self, handle, level):
        return 0  # The conversion's cross-process file lock spans the connection.

    xUnlock = xLock

    def xCheckReservedLock(self, handle, target):
        target[0] = 0
        return 0

    def xFileControl(self, handle, operation, _argument):
        return 12  # SQLITE_NOTFOUND: SQLite supplies its normal defaults.

    def xSectorSize(self, handle):
        return 4096

    def xDeviceCharacteristics(self, handle):
        return 0

    def xDelete(self, vfs, name, sync):
        file = self._file(name)
        try:
            with file.open("rb"):
                pass
            os.unlink(file.name, dir_fd=self.directory.fd)
        except FileNotFoundError:
            pass
        if self.directory.owned is not None:
            self.directory.owned.pop(file.name, None)
        if sync:
            os.fsync(self.directory.fd)
        return 0

    def xAccess(self, vfs, name, flags, target):
        file = self._file(name)
        try:
            info = file.lstat()
            target[0] = int(stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
        except FileNotFoundError:
            target[0] = 0
        return 0
