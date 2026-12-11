"""MaxQuant-specific mzML preprocessing helpers (domain preprocessing per design §12 #45).

Handles bounded zlib array inflation, leading orphan MS2 stripping, index
regeneration, and strict element/array/output size caps so hostile or malformed
mzML inputs fail closed before exhausting memory or disk.
"""
from __future__ import annotations

import base64
import binascii
import contextlib
import hashlib
import json
import os
import re
import stat
import zlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any, BinaryIO

DEFAULT_MAX_ELEMENT_BYTES = 64 << 20
DEFAULT_MAX_ARRAY_BYTES = 128 << 20
DEFAULT_MAX_TOTAL_BYTES = 64 << 30
MQ_STAGING_NOTES = "maxquant_staging_notes.json"
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_O_BINARY = getattr(os, "O_BINARY", 0)

_ZLIB = b'accession="MS:1000574"'
_ZLIB_PARAM = re.compile(rb'<cvParam[^>]*accession="MS:1000574"[^>]*/>')
_NO_COMPRESSION = b'<cvParam cvRef="MS" accession="MS:1000576" name="no compression" value=""/>'
_BINARY = re.compile(rb"<binary>(.*?)</binary>", re.S)
_ARRAY = re.compile(rb"<binaryDataArray\b.*?</binaryDataArray>", re.S)
_ENCLEN = re.compile(rb'(<binaryDataArray\b[^>]*\bencodedLength=")\d+(")')
_ID = re.compile(rb'\bid="([^"]*)"')
_SPECTRUM_TAG = re.compile(rb"<spectrum\b[^>]*>")
_INDEX_ATTR = re.compile(rb'(\bindex=")(\d+)(")')
_MS_LEVEL = re.compile(rb'accession="MS:1000511"[^>]*?\bvalue="(\d+)"')
_LIST_COUNT = re.compile(rb'(<spectrumList\b[^>]*\bcount=")(\d+)(")')
_OPENER = re.compile(rb"<(spectrum|chromatogram)[\s>]")
_MZML_HEADER = (
    b'<?xml version="1.0" encoding="utf-8"?>\n'
    b'<indexedmzML xmlns="http://psi.hupo.org/ms/mzml" '
    b'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
    b'xsi:schemaLocation="http://psi.hupo.org/ms/mzml '
    b'http://psidev.info/files/ms/mzML/xsd/mzML1.1.2_idx.xsd">\n'
)


class MzmlPrepError(ValueError):
    """Raised when an mzML input is malformed or breaches resource limits."""


def has_zlib_arrays(path: Path, probe_bytes: int = 4 << 20) -> bool:
    """Return True when the leading probe window declares zlib-compressed arrays."""
    with path.open("rb") as fh:
        return _ZLIB in fh.read(probe_bytes)


def _take_mzml_item(
    buf: bytes,
    eof: bool,
    path: Path,
    max_element_bytes: int,
) -> tuple[list[tuple[str, bytes]], bytes, bool, bool]:
    match = _OPENER.search(buf)
    if match is None:
        if eof:
            return ([("other", buf)] if buf else []), b"", False, True
        cut = buf.rfind(b">", 0, max(len(buf) - 16, 0)) + 1
        if not cut and len(buf) > max_element_bytes:
            raise MzmlPrepError(f"{path}: mzML element exceeds {max_element_bytes} byte limit")
        return ([("other", buf[:cut])] if cut else []), buf[cut:], True, False
    kind = match.group(1).decode()
    close = b"</" + match.group(1) + b">"
    at = buf.find(close, match.end())
    if at >= 0:
        end = at + len(close)
        if end - match.start() > max_element_bytes:
            raise MzmlPrepError(f"{path}: mzML {kind} element exceeds {max_element_bytes} byte limit")
        out: list[tuple[str, bytes]] = [("other", buf[: match.start()])] if match.start() else []
        out.append((kind, buf[match.start() : end]))
        return out, buf[end:], False, False
    if eof:
        raise MzmlPrepError(f"{path}: file ends inside a {kind}")
    if len(buf) - match.start() > max_element_bytes:
        raise MzmlPrepError(f"{path}: mzML {kind} element exceeds {max_element_bytes} byte limit")
    return [], buf, True, False


def iter_mzml_elements(
    path: Path,
    chunk: int = 1 << 20,
    max_element_bytes: int = DEFAULT_MAX_ELEMENT_BYTES,
) -> Iterator[tuple[str, bytes]]:
    """Stream mzML ``other`` / ``spectrum`` / ``chromatogram`` chunks with a per-element cap."""
    buf = b""
    eof = False
    with path.open("rb") as fh:
        while True:
            items, buf, need_more, done = _take_mzml_item(buf, eof, path, max_element_bytes)
            yield from items
            if done:
                return
            if need_more:
                more = fh.read(chunk)
                eof = not more
                buf += more


def leading_orphan_count(path: Path, max_element_bytes: int = DEFAULT_MAX_ELEMENT_BYTES) -> int:
    """Count MS2+ spectra appearing before the first MS1 spectrum (MaxQuant crashes on these)."""
    count = 0
    elements = iter_mzml_elements(path, max_element_bytes=max_element_bytes)
    try:
        for kind, data in elements:
            if kind != "spectrum":
                continue
            match = _MS_LEVEL.search(data)
            if match is None:
                return 0
            if int(match.group(1)) == 1:
                return count
            count += 1
    finally:
        elements.close()
    return 0


def _shift_index(block: bytes, by: int) -> bytes:
    match = _SPECTRUM_TAG.search(block)
    if match is None:
        return block
    tag = _INDEX_ATTR.sub(
        lambda g: g.group(1) + b"%d" % max(int(g.group(2)) - by, 0) + g.group(3),
        match.group(0),
        count=1,
    )
    return block[: match.start()] + tag + block[match.end() :]


def _decompress_bounded(encoded: bytes, max_array_bytes: int) -> bytes:
    if not encoded.strip():
        return b""
    try:
        compressed = base64.b64decode(encoded)
    except (binascii.Error, ValueError) as exc:
        raise MzmlPrepError(f"mzML binary array is not valid base64: {exc}") from exc
    decomp = zlib.decompressobj()
    try:
        # Request one byte past the cap so any overflow is caught without allocating unbounded RAM.
        raw = decomp.decompress(compressed, max_array_bytes + 1)
        if decomp.unconsumed_tail or len(raw) > max_array_bytes:
            raise MzmlPrepError(f"mzML binary array exceeds {max_array_bytes} byte decompression limit")
        tail = decomp.flush()
    except zlib.error as exc:
        raise MzmlPrepError(f"mzML binary array failed zlib decompression: {exc}") from exc
    if len(raw) + len(tail) > max_array_bytes:
        raise MzmlPrepError(f"mzML binary array exceeds {max_array_bytes} byte decompression limit")
    if not decomp.eof:
        raise MzmlPrepError("mzML binary array has a truncated zlib stream")
    return raw + tail


def _inflate_array(array: bytes, max_array_bytes: int) -> bytes:
    if _ZLIB not in array:
        return array
    match = _BINARY.search(array)
    if match is None:
        return array
    raw = _decompress_bounded(match.group(1), max_array_bytes)
    enc = base64.b64encode(raw)
    out = array[: match.start(1)] + enc + array[match.end(1) :]
    out = _ENCLEN.sub(rb"\g<1>" + str(len(enc)).encode() + rb"\g<2>", out, count=1)
    return _ZLIB_PARAM.sub(_NO_COMPRESSION, out)


def _consume_other_mzml(data: bytes, in_mzml: bool, drop_leading: int) -> tuple[bool, bytes | None, bool]:
    if not in_mzml:
        at = re.search(rb"<mzML[\s>]", data)
        if at is None:
            return False, None, False
        in_mzml, data = True, data[at.start() :]
    if drop_leading:
        data = _LIST_COUNT.sub(
            lambda g: g.group(1) + b"%d" % max(int(g.group(2)) - drop_leading, 0) + g.group(3),
            data,
            count=1,
        )
    end = data.find(b"</mzML>")
    if end >= 0:
        return True, data[: end + len(b"</mzML>")] + b"\n", True
    return in_mzml, data, False


class _BoundedWriter:
    """Write helper enforcing a total output byte ceiling while updating SHA-1."""

    def __init__(self, out: BinaryIO, src: Path, max_total_bytes: int) -> None:
        self._out = out
        self._src = src
        self._limit = max_total_bytes
        self._written = 0
        self.digest: Any = hashlib.sha1()

    def tell(self) -> int:
        return self._out.tell()

    def write(self, data: bytes, *, hashed: bool = True) -> None:
        if self._written + len(data) > self._limit:
            raise MzmlPrepError(f"{self._src}: rewritten mzML output exceeds {self._limit} byte limit")
        self._out.write(data)
        self._written += len(data)
        if hashed:
            self.digest.update(data)


def _write_mzml_index(writer: _BoundedWriter, offsets: dict[str, list[tuple[bytes, int]]]) -> None:
    index_at = writer.tell()
    names = [name for name in ("spectrum", "chromatogram") if offsets[name]]
    writer.write(b'<indexList count="%d">\n' % len(names))
    for name in names:
        writer.write(b'  <index name="%s">\n' % name.encode())
        for ident, pos in offsets[name]:
            writer.write(b'    <offset idRef="%s">%d</offset>\n' % (ident, pos))
        writer.write(b"  </index>\n")
    writer.write(b"</indexList>\n")
    writer.write(b"<indexListOffset>%d</indexListOffset>\n" % index_at)
    writer.write(b"<fileChecksum>")
    writer.write(writer.digest.hexdigest().encode() + b"</fileChecksum>\n</indexedmzML>\n", hashed=False)


def write_indexed_mzml(
    src: Path,
    out: BinaryIO,
    *,
    inflate: bool,
    drop_leading: int,
    max_array_bytes: int = DEFAULT_MAX_ARRAY_BYTES,
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
) -> None:
    """Rewrite ``src`` as an indexed mzML with bounded array inflation and output size."""
    offsets: dict[str, list[tuple[bytes, int]]] = {"spectrum": [], "chromatogram": []}
    writer = _BoundedWriter(out, src, max_total_bytes)
    in_mzml = False
    skipped = 0

    writer.write(_MZML_HEADER)
    for kind, data in iter_mzml_elements(src):
        if kind == "other":
            in_mzml, chunk_out, finished = _consume_other_mzml(data, in_mzml, drop_leading)
            if chunk_out is not None:
                writer.write(chunk_out)
            if finished:
                break
            continue
        if drop_leading and kind == "spectrum":
            if skipped < drop_leading:
                skipped += 1
                continue
            data = _shift_index(data, drop_leading)
        ident = _ID.search(data[:4096])
        offsets[kind].append((ident.group(1) if ident else b"", writer.tell()))
        if inflate:
            data = _ARRAY.sub(lambda m: _inflate_array(m.group(0), max_array_bytes), data)
        writer.write(data)
    _write_mzml_index(writer, offsets)


def same_file(a: Path, b: Path) -> bool:
    """Return True when ``a`` and ``b`` point to the same underlying filesystem entry."""
    try:
        return os.path.samefile(a, b)
    except OSError:
        return a.resolve() == b.resolve()


def _assert_regular_or_skip(is_regular: bool, name: str, *, strict: bool, io_mod: Any) -> bool:
    if is_regular:
        return True
    if strict:
        raise io_mod.BeneathIOError(f"refusing to unlink non-file: {name}")
    return False


def unlink_regular_beneath(output_dir: Path, name: str, *, strict: bool, io_mod: Any) -> None:
    """Unlink a regular file directly beneath ``output_dir`` without following symlinks."""
    if os.name != "nt" and os.unlink in os.supports_dir_fd and _NOFOLLOW:
        dir_fd = os.open(output_dir, os.O_RDONLY | _O_DIRECTORY | _NOFOLLOW)
        try:
            st = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
            if not _assert_regular_or_skip(stat.S_ISREG(st.st_mode), name, strict=strict, io_mod=io_mod):
                return
            os.unlink(name, dir_fd=dir_fd)
        except FileNotFoundError:
            return
        finally:
            os.close(dir_fd)
        return
    target = output_dir / name
    with contextlib.suppress(FileNotFoundError):
        is_reg = not target.is_symlink() and not target.is_dir()
        if not _assert_regular_or_skip(is_reg, name, strict=strict, io_mod=io_mod):
            return
        target.unlink()


def _read_staging_notes(output_dir: Path) -> dict[str, int]:
    flags = os.O_RDONLY | _NOFOLLOW | _O_NONBLOCK | _O_BINARY
    try:
        fd = os.open(output_dir / MQ_STAGING_NOTES, flags)
    except OSError:
        return {}
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return {}
        with os.fdopen(fd, "rb") as fh:
            raw = fh.read(65536)
            fd = -1
        data = json.loads(raw.decode("utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}
    finally:
        if fd >= 0:
            os.close(fd)


def _record_staging_note(output_dir: Path, name: str, dropped: int, io_mod: Any) -> None:
    notes = _read_staging_notes(output_dir)
    if dropped:
        notes[name] = dropped
    elif notes.pop(name, None) is None:
        return
    if notes:
        io_mod.write_text_beneath(
            output_dir, MQ_STAGING_NOTES, json.dumps(notes, ensure_ascii=False), replace_symlink=False,
        )
    else:
        unlink_regular_beneath(output_dir, MQ_STAGING_NOTES, strict=True, io_mod=io_mod)


def _pick_rewritten_mzml_name(output_dir: Path, src: Path) -> str:
    base = f"{src.stem}.msryzen"
    candidate = f"{base}.mzML"
    idx = 1
    while os.path.lexists(output_dir / candidate):
        candidate = f"{base}.{idx}.mzML"
        idx += 1
    return candidate


def stage_mzml(src: Path, output_dir: Path, created_files: list[str], io_mod: Any) -> Path:
    """Prepare one mzML input inside ``output_dir``, never modifying ``src`` in place."""
    zlib_arrays = has_zlib_arrays(src)
    orphans = leading_orphan_count(src)
    _record_staging_note(output_dir, src.name, orphans, io_mod)

    dst = output_dir / src.name
    in_place = os.path.lexists(dst) and not dst.is_symlink() and same_file(src, dst)
    if zlib_arrays or orphans:
        # Never overwrite an input .mzML that already resides in output_dir (I01).
        target_name = _pick_rewritten_mzml_name(output_dir, src) if in_place else src.name
        if not in_place and dst.is_symlink():
            raise io_mod.BeneathIOError(f"refusing to write through symlink: {src.name}")
        io_mod.atomic_write_beneath(
            output_dir,
            target_name,
            lambda fh: write_indexed_mzml(src, fh, inflate=zlib_arrays, drop_leading=orphans),
            replace_symlink=False,
        )
        created_files.append(target_name)
        return output_dir / target_name
    if in_place:
        return dst
    if dst.is_symlink():
        raise io_mod.BeneathIOError(f"refusing to write through symlink: {src.name}")
    io_mod.copy_file_beneath(src, output_dir, src.name, follow_src=True, replace_symlink=False)
    created_files.append(src.name)
    return dst
