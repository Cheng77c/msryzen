"""Rewrite an mzML with zlib-compressed arrays as an uncompressed, indexed one.

MaxQuant 2.8.1 on Linux cannot read zlib-compressed mzML: an indexed file
fails at once with ``InvalidDataException: ... unsupported compression method``
in ``MzMLRawFile.DecompressZlib``, an unindexed one spins without progress.
The same spectra uncompressed and indexed (e.g. Bruker mzML exports) load
normally. The arrays are standard zlib; Python inflates them.

Streaming and standard library only: one spectrum or chromatogram in memory at
a time. Everything outside the arrays is copied byte for byte; the old index
is dropped and a new one written with the new offsets and checksum.
"""
from __future__ import annotations

import base64
import hashlib
import re
import zlib
from pathlib import Path
from uuid import uuid4

from topdown_agent.common.atomic import commit_atomic

_ZLIB = b'accession="MS:1000574"'
_NO_COMPRESSION_ACC = b'accession="MS:1000576"'
_ZLIB_PARAM = re.compile(rb'<cvParam[^>]*accession="MS:1000574"[^>]*/>')
_NO_COMPRESSION = b'<cvParam cvRef="MS" accession="MS:1000576" name="no compression" value=""/>'
_BINARY = re.compile(rb"<binary>(.*?)</binary>", re.S)
_ARRAY = re.compile(rb"<binaryDataArray\b.*?</binaryDataArray>", re.S)
_ENCLEN = re.compile(rb'(<binaryDataArray\b[^>]*\bencodedLength=")\d+(")')
_ID = re.compile(rb'\bid="([^"]*)"')
_SPECTRUM_TAG = re.compile(rb"<spectrum\b[^>]*>")
_INDEX_ATTR = re.compile(rb'(\bindex=")(\d+)(")')
_SCAN = re.compile(rb"\bscan=(\d+)")
_REF = re.compile(rb'spectrumRef="[^"]*"')


_MS_LEVEL = re.compile(rb'accession="MS:1000511"[^>]*?\bvalue="(\d+)"')
_LIST_COUNT = re.compile(rb'(<spectrumList\b[^>]*\bcount=")(\d+)(")')


def leading_orphan_count(path: Path) -> int:
    """How many spectra precede the first MS1 and are MS2 or higher (0 if none).

    Only the head of the file up to the first MS1 is read. A file with no MS1 at
    all, or one whose first spectrum has no MS level, counts 0: nothing is ever
    dropped from it. (A file without any MS1 is read to its end to find that out.)
    """
    count = 0
    elements = _elements(path)
    try:
        for kind, data in elements:
            if kind != "spectrum":
                continue
            m = _MS_LEVEL.search(data)
            if m is None:
                return 0
            if int(m.group(1)) == 1:
                return count
            count += 1
    finally:
        elements.close()
    return 0


def has_zlib_arrays(path: Path, probe_bytes: int = 4 << 20) -> bool:
    """Whether the file declares zlib compression in its first few MB."""
    with open(path, "rb") as fh:
        return _ZLIB in fh.read(probe_bytes)


def has_uncompressed_arrays(path: Path, probe_bytes: int = 4 << 20) -> bool:
    """Whether the file declares "no compression" (MS:1000576) in its first few MB."""
    with open(path, "rb") as fh:
        return _NO_COMPRESSION_ACC in fh.read(probe_bytes)


def _tag_scan_shift(tag: bytes) -> tuple[int, int] | None:
    """(index, scan) of a <spectrum> tag whose id carries ``scan=N``, else None."""
    idx = _INDEX_ATTR.search(tag)
    ident = _ID.search(tag)
    scan = _SCAN.search(ident.group(1)) if ident else None
    if idx is None or scan is None:
        return None
    return int(idx.group(2)), int(scan.group(1))


def has_shifted_scan_index(path: Path, chunk: int = 1 << 20) -> bool:
    """Whether any spectrum's ``index`` attribute is not ``scan - 1``.

    philosopher (freequant / labelquant) finds a PSM's spectrum by that rule,
    which a Thermo conversion satisfies. A slice cut out of a run and
    renumbered from 0 (or a vendor file whose scan numbers skip) does not: the
    PSMs then match no spectrum, and labelquant ends with exit code 0 and
    all-zero reporter channels. Every spectrum tag of the whole file is read
    (a shift can start anywhere), streaming; an id with no ``scan=`` says
    nothing and counts as not shifted.
    """
    carry = b""
    with open(path, "rb") as fh:
        while data := fh.read(chunk):
            buf = carry + data
            end = 0
            for m in _SPECTRUM_TAG.finditer(buf):
                end = m.end()
                pair = _tag_scan_shift(m.group(0))
                if pair is not None and pair[0] != pair[1] - 1:
                    return True
            carry = buf[max(end, len(buf) - 4096):]
    return False


def scan_numbering(path: Path, chunk: int = 1 << 20) -> tuple[int, int, bool]:
    """(first scan, spectrum count, whether the scans are exactly 1..N in order).

    Streaming, every spectrum tag of the file. DIA-Umpire uses the scan number as an
    array position, so a slice that starts at scan 12000, or skips scans, reads as
    empty. A file whose spectra carry no ``scan=`` says nothing and counts as
    ordinary; a file where only some do raises ValueError.
    """
    first = last = count = bare = 0
    ordered = True
    carry = b""
    with open(path, "rb") as fh:
        while data := fh.read(chunk):
            buf = carry + data
            end = 0
            for m in _SPECTRUM_TAG.finditer(buf):
                end = m.end()
                ident = _ID.search(m.group(0))
                scan = _SCAN.search(ident.group(1)) if ident else None
                if scan is None:
                    bare += 1
                    continue
                n = int(scan.group(1))
                if count == 0:
                    first = n
                elif n != last + 1:
                    ordered = False
                last, count = n, count + 1
            carry = buf[max(end, len(buf) - 4096):]
    if bare and count:
        raise ValueError(f"{bare} spectra carry no scan number in their id, {count} do")
    return first, count, ordered and (count == 0 or first == 1)


_XSCAN_TAG = re.compile(rb"<scan\s[^>]*>")
_XNUM = re.compile(rb'\bnum="(\d+)"')


def mzxml_scan_numbers_ok(path: Path, chunk: int = 1 << 20) -> tuple[int, int, bool]:
    """As scan_numbering, for mzXML: the ``num`` of every ``<scan>`` in document order."""
    first = last = count = 0
    ordered = True
    carry = b""
    with open(path, "rb") as fh:
        while data := fh.read(chunk):
            buf = carry + data
            end = 0
            for m in _XSCAN_TAG.finditer(buf):
                end = m.end()
                num = _XNUM.search(m.group(0))
                if num is None:
                    continue
                n = int(num.group(1))
                if count == 0:
                    first = n
                elif n != last + 1:
                    ordered = False
                last, count = n, count + 1
            carry = buf[max(end, len(buf) - 4096):]
    return first, count, ordered and (count == 0 or first == 1)


def _renumber(block: bytes, k: int) -> bytes:
    """Spectrum element `block` as number `k` (1-based): id scan=k, index=k-1, spectrumRef emptied."""
    m = _SPECTRUM_TAG.search(block)
    if m is None:
        return block
    tag = _ID.sub(lambda g: b'id="' + _SCAN.sub(b"scan=%d" % k, g.group(1)) + b'"', m.group(0), count=1)
    tag = _INDEX_ATTR.sub(lambda g: g.group(1) + b"%d" % (k - 1) + g.group(3), tag, count=1)
    return _REF.sub(b'spectrumRef=""', block[:m.start()] + tag + block[m.end():])


def _shift_index(block: bytes, by: int) -> bytes:
    """Spectrum element `block` with its ``index`` attribute lowered by `by`."""
    m = _SPECTRUM_TAG.search(block)
    if m is None:
        return block
    tag = _INDEX_ATTR.sub(lambda g: g.group(1) + b"%d" % max(int(g.group(2)) - by, 0) + g.group(3),
                          m.group(0), count=1)
    return block[:m.start()] + tag + block[m.end():]


def _fix_scan_index(block: bytes) -> bytes:
    m = _SPECTRUM_TAG.search(block)
    pair = _tag_scan_shift(m.group(0)) if m else None
    if m is None or pair is None:
        return block
    tag = _INDEX_ATTR.sub(lambda g: g.group(1) + str(pair[1] - 1).encode() + g.group(3),
                          m.group(0), count=1)
    return block[:m.start()] + tag + block[m.end():]


def _inflate_array(array: bytes) -> bytes:
    if _ZLIB not in array:
        return array
    m = _BINARY.search(array)
    if m is None:
        return array
    raw = zlib.decompress(base64.b64decode(m.group(1))) if m.group(1).strip() else b""
    enc = base64.b64encode(raw)
    out = array[:m.start(1)] + enc + array[m.end(1):]
    out = _ENCLEN.sub(rb"\g<1>" + str(len(enc)).encode() + rb"\g<2>", out, count=1)
    return _ZLIB_PARAM.sub(_NO_COMPRESSION, out)


_OPENER = re.compile(rb"<(spectrum|chromatogram)[\s>]")


def _elements(path: Path, chunk: int = 1 << 20):
    """("other", bytes) outside spectra/chromatograms, ("spectrum"|"chromatogram", bytes).

    Split at XML element boundaries, not at line ends: a one-line file has the
    whole run on one line. "other" pieces end at a tag end; an element is exactly
    ``<spectrum ...>`` to ``</spectrum>``, no whitespace around it.
    """
    buf = b""
    eof = False
    with open(path, "rb") as fh:
        while True:
            m = _OPENER.search(buf)
            if m is None:
                if eof:
                    if buf:
                        yield "other", buf
                    return
                cut = buf.rfind(b">", 0, max(len(buf) - 16, 0)) + 1
                if cut:
                    yield "other", buf[:cut]
                    buf = buf[cut:]
            else:
                kind = m.group(1).decode()
                close = b"</" + m.group(1) + b">"
                at = buf.find(close, m.end())
                if at >= 0:
                    if m.start():
                        yield "other", buf[:m.start()]
                    end = at + len(close)
                    yield kind, buf[m.start():end]
                    buf = buf[end:]
                    continue
                if eof:
                    raise ValueError(f"{path}: file ends inside a {kind}")
            more = fh.read(chunk)
            if not more:
                eof = True
            buf += more


def scan_indexed_copy(src: Path, dst: Path) -> None:
    """Write `src` to `dst` as indexed mzML with every spectrum's ``index`` set
    to ``scan - 1``; arrays and everything else are copied as they are."""
    decompress_indexed_copy(src, dst, inflate=False, scan_index=True)


def renumbered_copy(src: Path, dst: Path) -> None:
    """Write `src` to `dst` as indexed mzML with spectra numbered scan=1..N (index 0..N-1),
    precursor ``spectrumRef`` emptied (the numbers they pointed at are gone); the old
    index is replaced by one for the bytes written. `src` is not touched."""
    decompress_indexed_copy(src, dst, inflate=False, renumber=True)


def decompress_indexed_copy(src: Path, dst: Path, *, inflate: bool = True,
                            scan_index: bool = False, renumber: bool = False,
                            drop_leading: int = 0) -> None:
    """Write `src` to `dst` with every zlib array inflated, as indexed mzML.

    ``drop_leading`` leaves out the first that many spectra (the caller found
    them with leading_orphan_count): the ``spectrumList`` count and the
    ``index`` of every later spectrum are lowered by that number so the file
    stays consistent; ids (native ids) are not changed.

    The offsets, ``indexListOffset`` and ``fileChecksum`` (SHA-1 of the file up
    to and including the ``<fileChecksum>`` tag, as the mzML schema says) are
    written for the bytes written here. A failed write leaves no ``.part``.
    """
    offsets: dict[str, list[tuple[bytes, int]]] = {"spectrum": [], "chromatogram": []}
    tmp = dst.with_name(f".mzml-{uuid4().hex}.part")
    try:
        _write_indexed(src, tmp, offsets, inflate, scan_index, renumber, drop_leading)
        commit_atomic(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _write_indexed(src: Path, tmp: Path, offsets: dict[str, list[tuple[bytes, int]]],
                   inflate: bool, scan_index: bool, renumber: bool = False,
                   drop_leading: int = 0) -> None:
    digest = hashlib.sha1()
    with open(tmp, "wb") as out:
        def put(data: bytes) -> None:
            out.write(data)
            digest.update(data)

        put(b'<?xml version="1.0" encoding="utf-8"?>\n'
            b'<indexedmzML xmlns="http://psi.hupo.org/ms/mzml" '
            b'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
            b'xsi:schemaLocation="http://psi.hupo.org/ms/mzml '
            b'http://psidev.info/files/ms/mzML/xsd/mzML1.1.2_idx.xsd">\n')
        in_mzml = False
        k = 0
        skipped = 0
        for kind, data in _elements(src):
            if kind == "other":
                if not in_mzml:
                    at = re.search(rb"<mzML[\s>]", data)
                    if at is None:
                        continue                   # xml declaration, <indexedmzML>
                    in_mzml, data = True, data[at.start():]
                if drop_leading:
                    data = _LIST_COUNT.sub(
                        lambda g: g.group(1) + b"%d" % max(int(g.group(2)) - drop_leading, 0)
                        + g.group(3), data, count=1)
                end = data.find(b"</mzML>")
                if end >= 0:
                    put(data[:end + len(b"</mzML>")] + b"\n")
                    break                          # the old index follows
                put(data)
                continue
            if drop_leading and kind == "spectrum":
                if skipped < drop_leading:
                    skipped += 1
                    continue
                data = _shift_index(data, drop_leading)
            if renumber and kind == "spectrum":
                k += 1
                data = _renumber(data, k)
            ident = _ID.search(data[:4096])
            offsets[kind].append((ident.group(1) if ident else b"", out.tell()))
            if inflate:
                data = _ARRAY.sub(lambda m: _inflate_array(m.group(0)), data)
            if scan_index and kind == "spectrum":
                data = _fix_scan_index(data)
            put(data)
        index_at = out.tell()
        names = [n for n in ("spectrum", "chromatogram") if offsets[n]]
        put(b'<indexList count="%d">\n' % len(names))
        for name in names:
            put(b'  <index name="%s">\n' % name.encode())
            for ident, at in offsets[name]:
                put(b'    <offset idRef="%s">%d</offset>\n' % (ident, at))
            put(b"  </index>\n")
        put(b"</indexList>\n")
        put(b"<indexListOffset>%d</indexListOffset>\n" % index_at)
        put(b"<fileChecksum>")
        out.write(digest.hexdigest().encode() + b"</fileChecksum>\n</indexedmzML>\n")
