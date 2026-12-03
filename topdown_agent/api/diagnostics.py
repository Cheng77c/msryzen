"""Node-scoped diagnostic exports. No client paths, recursive walks or product reads.

Every source is checked on the same handle used to read it. The only deletion
entry point owns one randomly created spool directory and its one zip file.
"""
from __future__ import annotations

import asyncio
import codecs
import hashlib
import json
import os
import re
import stat
import tempfile
import threading
import time
import unicodedata
from datetime import datetime, timezone
from urllib.parse import quote
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from fastapi import APIRouter, HTTPException, Request
from starlette.responses import FileResponse, Response

from topdown_agent.api import workspace_file
from topdown_agent.api.deps import get_job_store
from topdown_agent.path_bounds import (
    is_device_name, is_link_or_junction, is_within_nofollow, path_key, str_within,
)
from topdown_agent.runtime.node_origin import resolve_origin
from topdown_agent.runtime import deletion_gate
from topdown_agent.runtime.redaction import Redactor, decode_layers
from topdown_agent.runtime.secret_scan import (
    MASKED_SECRET as _MASKED,
    PEM_PRIVATE_KEY as _PEM,
    SECRET_KEY as _SECRET_KEY,
    SECRET_TEXT as _SECRET_TEXT,
)
from topdown_agent.runtime.state_db import state_dir
from topdown_agent.service import log_text
from topdown_agent.service.tool_text import windows_codepages

router = APIRouter()
HEAD_BYTES = 64 * 1024
TAIL_BYTES = 1024 * 1024
LOG_BYTES = int(1.1 * 1024 * 1024)
TEXT_BYTES = 2 * 1024 * 1024
READ_CHUNK_BYTES = 1024 * 1024
PACKAGE_BYTES = 20 * 1024 * 1024
MAX_ENTRIES = 512
MAX_JSON_ITEMS = 32768
MAX_JSON_DEPTH = 128
TIME_LIMIT = 60.0
DRAIN_LIMIT = 1.0
_background: set[asyncio.Task] = set()
_active: set[str] = set()
_owned_spools: set[Path] = set()
_active_lock = threading.Lock()

_PRIVATE_KEY = re.compile(r'^(?:providers?|settings)$')
# Environment-variable maps keep their names; the values never enter the package.
# Key names are judged normalised (lower case, letters and digits only), so
# environmentVariables, ENV_VARS and env-map are the same name.
_ENV_KEY = re.compile(r'^env')
# A record naming its own entry: {name|key|id|k: <label>, value|from|to: <value>}.
_LABEL_FIELDS = ('k', 'name', 'key', 'id')
_VALUE_FIELDS = {'from', 'to', 'value'}


def _norm(key) -> str:
    return re.sub(r'[^a-z0-9]', '', str(key).lower())
_ENV_PAIR = re.compile(r'^[A-Za-z_]\w*=')
_RESCAN_SECRET = _SECRET_TEXT
_TOKEN = re.compile(r'\S+')
# Windows directories may contain spaces; only a space-bearing match needs this pass.
_WIN_SPACED = re.compile(r'[A-Za-z]:\\+(?:[^\\/\r\n"\x27<>|:*?]+\\+)+[^\s"\x27<>|\\/]*')
_USER_MARK = 'user'
# The shared free-text redactor recognises common roots; diagnostics also
# treats arbitrary POSIX roots in tool output as private paths.
_POSIX_PATH = re.compile(r'''(?<![\w:<>~])/(?!/)[^\s"'<>|,;]+''')
_RUN_FILE = re.compile(r'(?:manifest|outputs|result)-[A-Za-z0-9_.-]+\.json\Z')


class Omitted(Exception):
    pass


class CollectionStopped(Exception):
    """An abandoned collector must unwind its source handle immediately."""


def _check_stop(stop):
    if stop is not None and stop.is_set():
        raise CollectionStopped()


def _open_source(path: Path):
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        import msvcrt

        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        create = kernel.CreateFileW
        create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                           ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p]
        create.restype = ctypes.c_void_p
        close = kernel.CloseHandle
        close.argtypes = [ctypes.c_void_p]
        close.restype = wintypes.BOOL
        # GENERIC_READ; SHARE_READ | SHARE_WRITE | SHARE_DELETE; OPEN_EXISTING.
        handle = create(str(path), 0x80000000, 0x7, None, 3, 0x80, None)
        if handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        except BaseException:
            close(handle)
            raise
    else:
        flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_BINARY', 0)
        fd = os.open(path, flags)
    try:
        return os.fdopen(fd, 'rb')
    except BaseException:
        os.close(fd)
        raise


def _read_chunks(stream, size, deadline, stop):
    chunks = []
    while size > 0:
        _check_stop(stop)
        if time.monotonic() >= deadline:
            raise Omitted('timeout')
        chunk = stream.read(min(size, READ_CHUNK_BYTES))
        _check_stop(stop)
        if not chunk:
            break
        chunks.append(chunk)
        size -= len(chunk)
    return b''.join(chunks)


def _encoding(head: bytes) -> str:
    """UTF-16 only on a BOM or a clear NUL pattern; any other NUL means binary.

    A stray NUL must not flip the whole file to UTF-16: the text would be
    decoded wrongly, the redaction rules would not match, and the bytes could be
    recovered. Undecidable content is left out of the package instead.
    """
    if head.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE, codecs.BOM_UTF8)) or b'\0' not in head:
        return log_text.detect_encoding(head[:4096])
    sample = head[:HEAD_BYTES]
    sample = sample[:len(sample) // 2 * 2]
    half = len(sample) // 2
    even, odd = sample[0::2].count(0), sample[1::2].count(0)
    high, low = max(even, odd), min(even, odd)
    if half >= 8 and high * 10 >= half * 3 and low * 50 <= half:
        return 'utf-16-be' if even > odd else 'utf-16-le'
    raise Omitted('binary_uncertain')


def _decode(raw: bytes, encoding: str, truncated: bool = False) -> str:
    """log_text.decode_text, except that a line whose GBK fallback swallowed an ASCII byte (a lead
    byte eats the next letter) is read as UTF-8 with replacement instead, when that line holds a
    secret pattern or a path: the redaction rules must see the ASCII that is really there."""
    if encoding.startswith('utf-16'):
        return log_text.decode_text(raw, encoding, truncated=truncated)
    lines = raw.splitlines(keepends=True)
    out = []
    for index, line in enumerate(lines):
        last = truncated and index == len(lines) - 1
        text = log_text.decode_text(line, encoding, truncated=last)
        if not line.isascii():
            ascii_raw = line.decode('ascii', 'ignore')
            if ascii_raw != text.encode('ascii', 'ignore').decode('ascii') and (
                    _SECRET_TEXT.search(ascii_raw) or any(c in ascii_raw for c in '/\\~')):
                text = log_text.decode_text(line, encoding, truncated=last, fallback=False)
        out.append(text)
    return ''.join(out)


def archive_name(raw: str) -> str:
    """A single portable component; callers, not input, choose zip directories."""
    original = unicodedata.normalize('NFC', raw)
    name = re.sub(r'[\\/:<>\x00-\x1f\x7f"|?*]', '_', original).replace('..', '_').rstrip(' .') or 'entry'
    if is_device_name(name):
        name = '_' + name
    if name != original or len(name) > 180:
        suffix = Path(name).suffix[:16]
        name = name[:170] + '~' + hashlib.sha256(original.encode()).hexdigest()[:6] + suffix
    return name


class Sanitizer:
    def __init__(self, root: str | None):
        self.redactor = Redactor.from_env(workspace=root)
        self.count = 0
        # Free text is not parsed into components, so user names are also replaced
        # at component boundaries (after / \ ~), spaces included, behind a marker
        # which the path rules treat as the user name.
        self.redactor._names.add(_USER_MARK)
        self.redactor._long_names.add(_USER_MARK)
        names = sorted(self.redactor._long_names - {_USER_MARK}, key=len, reverse=True)
        self.plain_names = {n.lower() for n in names}
        self.encoded_names = {quote(n, safe='').lower() for n in names if not n.isascii()}
        self._word = re.compile(r'(?<!\w)(?:%s)(?!\w)' % '|'.join(map(re.escape, names)), re.I) if names else None
        self.word = self._word
        self._user = re.compile(r'(?<=[\\/~])(?:%s)(?!\w)' % '|'.join(map(re.escape, names)), re.I) if names else None

    def _decoded(self, token: str) -> str:
        """A percent-encoded path-like token is decoded (4 layers at most) so the path rules see it."""
        if '%' not in token:
            return token
        decoded, settled = decode_layers(token)
        if not settled:
            self.count += 1
            return '<encoded>'
        return self.redactor._prep(decoded) if decoded != token and ('/' in decoded or '\\' in decoded) else token

    def text(self, value: str) -> str:
        value, count = _PEM.subn('***', value)
        value, more = _SECRET_TEXT.subn('***', value)
        self.count += count + more
        value = _TOKEN.sub(lambda match: self._decoded(match.group()), value)
        if self._user:
            value = self._user.sub(_USER_MARK, value)
        value = _WIN_SPACED.sub(lambda match: self.redactor.path(match.group()) if ' ' in match.group() else match.group(), value)
        value = _POSIX_PATH.sub(lambda match: self.redactor.path(match.group()), value)
        value = self.redactor.text(value).replace(_USER_MARK, '<user>')
        return self._word.sub('<user>', value) if self._word else value

    def _env(self, value):
        """Keep variable names only."""
        self.count += 1
        if isinstance(value, dict):
            return {self.text(str(key)): '***' for key in value}
        if isinstance(value, list):
            return [self.text(item.split('=', 1)[0]) + '=***' if isinstance(item, str) and '=' in item else '***' for item in value]
        return '***'

    def clean(self, value):
        if isinstance(value, dict):
            # Parameter override records use {k, from, to}; labels use {name, value}.
            # Every label field is checked, whatever else the record carries.
            secret_record = any(isinstance(value.get(f), str) and _SECRET_KEY.search(_norm(value[f])) for f in _LABEL_FIELDS)
            out = {}
            for key, item in value.items():
                norm = _norm(key)
                # A cleaned key can collide with another (user name -> <user>): keep both.
                new = self.text(str(key))
                suffix = 2
                while new in out:
                    new = f'{self.text(str(key))}~{suffix}'
                    suffix += 1
                if _ENV_KEY.match(norm):
                    out[new] = self._env(item)
                elif _SECRET_KEY.search(norm) or _PRIVATE_KEY.match(norm) or (secret_record and key in _VALUE_FIELDS):
                    out[new] = '***'
                    self.count += 1
                else:
                    out[new] = self.clean(item)
            return out
        if isinstance(value, list):
            if value and all(isinstance(item, str) and _ENV_PAIR.match(item) for item in value):
                return self._env(value)
            out, hide_next = [], False
            for item in value:
                if hide_next:
                    out.append('***')
                    self.count += 1
                    hide_next = False
                else:
                    out.append(self.clean(item))
                    hide_next = isinstance(item, str) and item.startswith('-') and '=' not in item and bool(_SECRET_KEY.search(_norm(item)))
            return out
        if isinstance(value, str):
            # Structured values are complete arguments/paths, not prose fragments.
            decoded = self.redactor._prep(value)
            return self.text(self.redactor.argv([decoded])[0])
        return value


def _mixed_lines(data: bytes) -> str:
    """UTF-8 per line, a line that is not UTF-8 read as GBK (what a log reader does)."""
    out = []
    for line in data.splitlines(keepends=True):
        try:
            out.append(line.decode('utf-8'))
        except UnicodeDecodeError:
            out.append(line.decode('gbk', 'replace'))
    return ''.join(out)


def _views(data: bytes):
    """The same final bytes as a reader could decode them: raw, UTF-8, both UTF-16 byte orders
    at both alignments, the UTF-8 text re-encoded as UTF-16 (which undoes a wrong UTF-16 decode)
    and as GBK / cp936 / the system code pages (which undoes a wrong GBK decode), line-mixed
    UTF-8/GBK, and ASCII projections of those."""
    yield data.replace(b'\0', b'').decode('latin-1')
    text = data.decode('utf-8', 'replace')
    yield text
    yield text.encode('ascii', 'ignore').decode('ascii')
    mixed = _mixed_lines(data)
    yield mixed
    yield mixed.encode('ascii', 'ignore').decode('ascii')
    for source in (text, mixed):
        for codec in dict.fromkeys(('gbk', 'cp936', *windows_codepages())):
            encoded = source.encode(codec, 'replace').replace(b'\0', b'')
            yield encoded.decode('latin-1')
            yield encoded.decode('ascii', 'ignore')
    for codec in ('utf-16-le', 'utf-16-be'):
        yield text.encode(codec, 'replace').replace(b'\0', b'').decode('latin-1')
        for start in (0, 1):
            part = data[start:]
            yield part[:len(part) // 2 * 2].decode(codec, 'replace')


_SECRET_WORDS = ('key', 'token', 'secret', 'pass', 'credential', 'license', 'authorization', 'cookie',
                 'bearer', 'sk-', 'ghp_', 'akia', 'private')


def _unmasked_secret(view: str) -> bool:
    lowered = view.lower()
    if not any(word in lowered for word in _SECRET_WORDS):
        return False  # every secret shape needs one of these literals; skip the costly regex
    if _PEM.search(view):
        return True
    # Only a value that is exactly *** (quoted or not) is a finished redaction, not a leak.
    return any(not _MASKED.match(match.group()) for match in _RESCAN_SECRET.finditer(view))


def _rescan(data: bytes, sanitizer: 'Sanitizer') -> bool:
    """Last gate on the final bytes: True when any view still shows a secret or the login name."""
    seen = set()
    for view in _views(data):
        if view in seen:
            continue
        seen.add(view)
        layers = [view]
        if '%' in view:
            decoded, _ = decode_layers(view)
            layers.append(decoded)
        for item in layers:
            lowered = item.lower()
            if _unmasked_secret(item):
                return True
            if sanitizer.word and any(name in lowered for name in sanitizer.plain_names) and sanitizer.word.search(item):
                return True
            if any(name in lowered for name in sanitizer.encoded_names):
                return True
    return False


def _placeholder(name: str, data: bytes) -> bytes:
    # No digest of the original: a small file with one weak secret could be matched offline.
    info = {'name': name, 'original_bytes': len(data),
            'note': '因无法确认已脱敏而略去'}
    if name.endswith('.json'):
        return _json({'omitted': True, **info})
    return ('；'.join(f'{k}={v}' for k, v in info.items()) + '\n').encode('utf-8')


def _identity(info):
    return info.st_dev, info.st_ino


def _boundary(root: Path, path: Path) -> None:
    if not is_within_nofollow(Path(path_key(root)), Path(path_key(path)), allow_root=True):
        raise Omitted('out_of_node_dir')
    # Check ALL lexical ancestors, including aliases above the registered root.
    for part in (path, *path.parents):
        if is_link_or_junction(part):
            raise Omitted('link_outside')


def _read(root: Path, path: Path, is_log: bool, deadline: float, stop=None):
    _check_stop(stop)
    _boundary(root, path)
    before = path.lstat()
    root_before = root.stat()
    with _open_source(path) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise Omitted('not_regular')
        if info.st_nlink > 1:
            raise Omitted('hardlink')
        real = workspace_file._handle_path(stream.fileno())
        if not str_within(path_key(root), path_key(real)) or path_key(real) != path_key(path):
            raise Omitted('out_of_node_dir')
        if _identity(before) != _identity(info) or _identity(root_before) != _identity(root.stat()):
            raise Omitted('changed')
        _boundary(root, real)
        if time.monotonic() >= deadline:
            raise Omitted('timeout')
        cap = HEAD_BYTES + TAIL_BYTES if is_log else TEXT_BYTES
        truncated = info.st_size > cap
        head = _read_chunks(stream, min(info.st_size, HEAD_BYTES if is_log and truncated else cap), deadline, stop)
        encoding = _encoding(head)
        text = _decode(head, encoding, truncated=truncated)
        if is_log and truncated:
            start = max(len(head), info.st_size - TAIL_BYTES)
            if encoding.startswith('utf-16'):
                start += start % 2
            stream.seek(start)
            tail = _read_chunks(stream, min(TAIL_BYTES, info.st_size - start), deadline, stop)
            # Drop the first partial line so a clipped secret/codepoint is not exposed.
            newline = '\n'.encode(encoding if encoding.startswith('utf-16') else 'ascii')
            end = tail.find(newline)
            tail = tail[end + len(newline):] if end >= 0 else b''
            text += f'\n…省略 {info.st_size - len(head) - len(tail)} 字节…\n'
            text += _decode(tail, encoding)
        if os.fstat(stream.fileno()).st_nlink > 1:
            raise Omitted('hardlink')
    if not is_log:
        if truncated:
            raise Omitted('text_too_large')  # do not export half a JSON secret value
        # Bound decoder allocations too: bytes alone do not bound Python objects.
        depth = items = 0
        quoted = escaped = False
        for char in text:
            if quoted:
                if escaped:
                    escaped = False
                elif char == '\\':
                    escaped = True
                elif char == '"':
                    quoted = False
            elif char == '"':
                quoted = True
            elif char in '[{':
                depth += 1
                items += 1
            elif char in ']}':
                depth -= 1
            elif char in ',:':
                items += 1
            if depth > MAX_JSON_DEPTH or items > MAX_JSON_ITEMS:
                raise Omitted('text_too_large')
        if time.monotonic() >= deadline:
            raise Omitted('timeout')
        try:
            text = json.loads(text)
        except (ValueError, RecursionError):
            raise Omitted('invalid_json')
    return text, encoding, truncated


def _candidates(root: Path, tool: str, deadline: float):
    # Tool names must be a component; never interpret a stored name as a path.
    if tool and '/' not in tool and '\\' not in tool and ':' not in tool and tool not in {'.', '..'}:
        for relative in (f'{tool}_stdout.log', f'attempt-01/{tool}_stdout.log', f'{tool}/attempt-01/{tool}_stdout.log'):
            yield root / relative, True
    run = root / '.run'
    try:
        _boundary(root, run)
        with os.scandir(run) as entries:
            for index, entry in enumerate(entries):
                if index >= MAX_ENTRIES or time.monotonic() >= deadline:
                    raise Omitted('enumeration_limit')
                if entry.name in {'status.json', 'execution.json', 'facts.json', 'env.json'} or _RUN_FILE.fullmatch(entry.name):
                    yield run / entry.name, False
    except FileNotFoundError:
        return


def _json(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), default=str).encode('utf-8')


def _check_raw_budget(value, limit: int) -> None:
    """Walk without copying/serializing the input; bound bytes, objects and depth."""
    size = items = 0

    def visit(item, depth=0):
        nonlocal size, items
        items += 1
        if items > MAX_JSON_ITEMS or depth > MAX_JSON_DEPTH:
            raise Omitted('text_too_large')
        size += 2
        if isinstance(item, (dict, list)):
            for key in item:
                visit(key, depth + 1)
                if isinstance(item, dict):
                    visit(item[key], depth + 1)
        else:
            text = item if isinstance(item, str) else str(item)
            if len(text) > limit - size:
                raise Omitted('text_too_large')
            size += len(text.encode('utf-8'))
            # JSON can expand controls sixfold; account for escapes before dumps
            # allocates its complete result. count() uses constant extra memory.
            if isinstance(item, str):
                size += text.count('"') + text.count('\\')
                size += sum(text.count(chr(c)) * (1 if c in (8, 9, 10, 12, 13) else 5)
                            for c in range(32))
        if size > limit:
            raise Omitted('text_too_large')

    visit(value)


def _cleanup(spool: Path) -> None:
    """Only delete our two exact owned paths, after response handles are closed."""
    with _active_lock:
        if spool not in _owned_spools:
            raise ValueError('diagnostic spool is not owned')
    parent = spool.parent.resolve(strict=True)
    assert parent.name.startswith('diag-') and parent.parent.name == 'tmp'
    assert spool.name == 'bundle.zip' and spool.resolve().parent == parent
    spool.unlink(missing_ok=True)
    parent.rmdir()
    with _active_lock:
        _owned_spools.discard(spool)


def _track(task):
    # Keep late workers alive and retrieve failures even after the request ends.
    _background.add(task)
    def finished(done):
        _background.discard(done)
        if not done.cancelled():
            done.exception()
    task.add_done_callback(finished)
    return task


async def _drain(task):
    """Bound cleanup waiting; shield the owner, but propagate request cancellation."""
    _track(task)
    try:
        return await asyncio.wait_for(asyncio.shield(task), DRAIN_LIMIT)
    except TimeoutError:
        return None


class DiagnosticResponse(FileResponse):
    def __init__(self, spool: Path, node_id: str, **kwargs):
        super().__init__(spool, **kwargs)
        self.spool, self.node_id = spool, node_id

    async def __call__(self, scope, receive, send):
        try:
            # Keep the response handle lifetime here, not in a server path-send job.
            scope = {**scope, 'extensions': {k: v for k, v in scope.get('extensions', {}).items()
                                            if k != 'http.response.pathsend'}}
            await super().__call__(scope, receive, send)
        finally:
            try:
                await _drain(asyncio.create_task(asyncio.to_thread(_cleanup, self.spool)))
            finally:
                with _active_lock:
                    _active.discard(self.node_id)


def _build(node, origin, metadata: dict, deadline: float, stop=None):
    _check_stop(stop)
    root = Path(os.path.abspath(origin.output_dir)) if origin and origin.output_dir else None
    sanitizer = Sanitizer(str(root) if root else None)
    tool_version = (node.metadata or {}).get('tool_version')
    version_omitted = False
    try:
        _check_raw_budget(tool_version, 4096)
    except Omitted:
        tool_version, version_omitted = None, True
    manifest = {'format_version': 1, 'created_at': datetime.now(timezone.utc).isoformat(),
                'node_id': sanitizer.text(node.node_id), 'origin_node_id': sanitizer.text(origin.node_id) if origin else None,
                'tool': sanitizer.text(str(node.tool)), 'tool_version': sanitizer.clean(tool_version),
                'entries': [], 'omitted': [], 'redaction_count': 0, 'truncated': False,
                'notice': '已脱敏；分享前请自行检查。密钥形态扫描为尽力而为。'}
    payloads = {}
    total = 0

    def omit(orig, reason):
        manifest['omitted'].append({'orig': sanitizer.text(orig), 'reason': reason,
                                    'status': '已跳过（无法可靠脱敏）' if reason == 'binary_uncertain' else '已跳过'})
        if reason in {'truncated', 'timeout', 'enumeration_limit', 'text_too_large', 'artifact_fields_omitted'}:
            manifest['truncated'] = True

    if version_omitted:
        omit('tool_version', 'text_too_large')

    def add(name, value, *, orig=None, encoding='utf-8', truncated=False, is_log=False):
        nonlocal total
        limit = LOG_BYTES if is_log else TEXT_BYTES
        if time.monotonic() >= deadline:
            omit(orig or name, 'timeout')
            return
        if is_log:
            # Clip before redaction, including encodings which expand in UTF-8.
            if len(value) > limit or len(value.encode('utf-8')) > limit:
                marker = '\n…已截断…\n'
                head = value[:HEAD_BYTES].encode('utf-8')[:HEAD_BYTES].decode('utf-8', 'ignore')
                tail_bytes = limit - len(head.encode('utf-8')) - len(marker.encode('utf-8'))
                tail = value[-tail_bytes:].encode('utf-8')[-tail_bytes:].decode('utf-8', 'ignore')
                value = head + marker + tail
                truncated = True
        else:
            try:
                _check_raw_budget(value, limit)
            except Omitted as exc:
                omit(orig or name, str(exc))
                return
        clean = sanitizer.text(value) if isinstance(value, str) else sanitizer.clean(value)
        data = clean.encode('utf-8') if isinstance(clean, str) else _json(clean)
        if time.monotonic() >= deadline:
            omit(orig or name, 'timeout')
            return
        if len(data) > limit:
            if is_log:
                marker = '\n…已截断…\n'.encode()
                data = data[:HEAD_BYTES].decode('utf-8', 'ignore').encode() + marker + data[-(limit - HEAD_BYTES - len(marker)):].decode('utf-8', 'ignore').encode()
                truncated = True
            else:
                omit(orig or name, 'text_too_large')
                return
        # Reserve ample room for a bounded manifest and ZIP headers. Stored bytes
        # are bounded too, independent of compressibility.
        if total + len(data) > PACKAGE_BYTES - 512 * 1024:
            def is_artifacts(entry_name):
                return entry_name == 'artifacts.json' or entry_name.startswith(('records/manifest-', 'records/outputs-'))

            # Reduce both the generated view and the stored manifest copies.
            # A later log/record may be the item that finally exhausts the budget.
            for entry in manifest['entries']:
                entry_name = entry['name']
                if not is_artifacts(entry_name):
                    continue
                old = payloads[entry_name]
                reduced = _json(_hashes_only(json.loads(old)))
                if len(reduced) < len(old):
                    payloads[entry_name] = reduced
                    total -= len(old) - len(reduced)
                    entry.update(bytes=len(reduced), sha256=hashlib.sha256(reduced).hexdigest(), truncated=True)
                    omit(entry['orig'], 'artifact_fields_omitted')
            if is_artifacts(name) and isinstance(clean, (dict, list)):
                data = _json(_hashes_only(clean))
                truncated = True
                omit(orig or name, 'artifact_fields_omitted')
            if total + len(data) > PACKAGE_BYTES - 512 * 1024:
                raise HTTPException(413, {'message': '包体过大，已省略日志中段及产物字段', 'omitted': manifest['omitted']})
        payloads[name] = data
        total += len(data)
        manifest['entries'].append({'name': name, 'orig': sanitizer.text(orig or name), 'bytes': len(data),
                                    'sha256': hashlib.sha256(data).hexdigest(), 'redacted': True,
                                    'truncated': truncated, 'encoding': encoding,
                                    'receipt': name.startswith('records/result-')})
        if truncated:
            omit(orig or name, 'truncated')

    for name, value in metadata.items():
        add(name, value)
    if root is None or not root.exists():
        omit('origin', 'origin_missing' if (node.metadata or {}).get('reused_from') else 'node_dir_missing')
    else:
        try:
            _boundary(root, root)
            for path, is_log in _candidates(root, str(origin.tool or ''), deadline):
                _check_stop(stop)
                if not str_within(str(root), str(path)):
                    raise ValueError('candidate outside the node directory')
                relative = Path(os.path.relpath(path, root)).as_posix()
                if time.monotonic() >= deadline:
                    omit(relative, 'timeout')
                    break
                try:
                    value, encoding, truncated = _read(root, path, is_log, deadline, stop)
                    if is_log:
                        name = 'logs/' + archive_name(sanitizer.text(relative.replace('/', '__')))
                    elif path.name in {'env.json', 'execution.json', 'facts.json'}:
                        name = path.name
                    else:
                        name = 'records/' + archive_name(sanitizer.text(path.name))
                    add(name, value, orig=relative, encoding=encoding, truncated=truncated, is_log=is_log)
                    if path.name.startswith('manifest-') and 'artifacts.json' not in payloads:
                        add('artifacts.json', value, orig=relative)
                except FileNotFoundError:
                    # Missing expected logs are normal for old nodes; still explicit.
                    omit(relative, 'missing')
                except Omitted as exc:
                    omit(relative, str(exc))
                except (OSError, ValueError, RuntimeError):
                    omit(relative, 'unreadable')
        except Omitted as exc:
            omit('.run', str(exc))
        except (OSError, ValueError, RuntimeError):
            omit('.run', 'unreadable')
    if 'artifacts.json' not in payloads:
        add('artifacts.json', {'status': '运行时未采集'})
    # Last gate: whatever the earlier layers did, a file whose final bytes still show a
    # secret or the login name in any view is replaced by a placeholder (fail closed).
    for name in list(payloads):
        data = payloads[name]
        if time.monotonic() >= deadline or _rescan(data, sanitizer) or _rescan(name.encode('utf-8'), sanitizer):
            shown = name if not _rescan(name.encode('utf-8'), sanitizer) else f'withheld-{hashlib.sha256(name.encode()).hexdigest()[:8]}'
            held = _placeholder(shown, data)
            total += len(held) - len(data)
            del payloads[name]
            payloads[shown] = held
            for entry in manifest['entries']:
                if entry['name'] == name:
                    entry.update(name=shown, bytes=len(held), sha256=hashlib.sha256(held).hexdigest(),
                                 redacted=False, withheld=True)
                    manifest['omitted'].append({'orig': sanitizer.text(entry['orig']), 'reason': 'output_rescan',
                                                'status': '已略去（无法确认已脱敏）'})
    manifest['redaction_count'] = sanitizer.count
    payloads['MANIFEST.json'] = _json(manifest)
    if _rescan(payloads['MANIFEST.json'], sanitizer):
        payloads['MANIFEST.json'] = _json({'format_version': 1, 'entries': [], 'truncated': True,
                                           'omitted': [{'orig': 'MANIFEST', 'reason': 'output_rescan', 'status': '已略去（无法确认已脱敏）'}],
                                           'notice': '清单因无法确认已脱敏而略去；分享前请自行检查。'})
    if len(payloads['MANIFEST.json']) > TEXT_BYTES or total + len(payloads['MANIFEST.json']) > PACKAGE_BYTES:
        raise HTTPException(413, '诊断清单过大，无法导出')
    _check_stop(stop)
    temp_root = state_dir().absolute() / 'tmp'
    # Refuse an attacker-controlled alias of the server spool as well.
    for component in (temp_root, *temp_root.parents):
        if is_link_or_junction(component):
            raise HTTPException(500, '诊断临时目录不可用')
    temp_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    spool = Path(tempfile.mkdtemp(prefix='diag-', dir=temp_root)) / 'bundle.zip'
    with _active_lock:
        _owned_spools.add(spool)
    try:
        with ZipFile(spool, 'w', ZIP_DEFLATED) as archive:
            for name, data in payloads.items():
                archive.writestr(name, data)
        if spool.stat().st_size > PACKAGE_BYTES:
            raise HTTPException(413, {'message': '包体过大，已省略部分内容', 'omitted': manifest['omitted']})
        return spool, len(manifest['omitted'])
    except BaseException:
        _cleanup(spool)
        raise


def _hashes_only(value):
    if isinstance(value, dict):
        return {k: v if k == 'sha256' else _hashes_only(v) for k, v in value.items()
                if k == 'sha256' or isinstance(v, (dict, list))}
    if isinstance(value, list):
        return [_hashes_only(item) for item in value if isinstance(item, (dict, list))]
    return None


async def _metadata(store, node):
    md = node.metadata or {}
    fields = ('node_id', 'status', 'tool', 'error_code', 'error_message', 'exit_code', 'started_at',
              'submitted_at', 'finished_at', 'duration_seconds', 'job_group_id', 'run_id', 'params_fingerprint')
    record = {key: getattr(node, key, None) for key in fields}
    record.update({key: md.get(key) for key in ('workflow_step_id', 'tab_id', 'panel', 'reused_from')})
    run = await store.snapshot_run(job_group_id=node.job_group_id) if node.job_group_id else None
    run_record = {'run': run, 'tab_run': None, 'plan_step': None, 'step_errors': None}
    if run:
        rid = run['run_id']
        tab = await store.get_tab_run(rid)
        if tab:
            run_record['tab_run'] = {k: tab.get(k) for k in ('run_id', 'panel', 'tab_id', 'job_group_id', 'submitted_at', 'finished_at', 'aggregate_status')}
            run_record['step_errors'] = tab.get('step_errors')
        plan = await store.get_run_plan(rid)
        step_id = str(md.get('workflow_step_id') or '').split('[', 1)[0]
        run_record['plan_step'] = [s for s in plan.get('steps', []) if isinstance(s, dict) and s.get('id', s.get('step_id')) == step_id]
    return {'node.json': record, 'run.json': run_record,
            'params.json': md.get('param_record') or {'status': '运行时未采集'},
            'exit.txt': f'退出码：{node.exit_code}；节点判定：{node.status}；按退出码与必需产物判定。'
                        'Windows TerminateProcess 类退出仅凭退出码不能归因。'}


async def _disconnected(request: Request) -> None:
    while (await request.receive())['type'] != 'http.disconnect':
        await asyncio.sleep(0.25)  # the body is already read; never spin on a stub receive


async def _has_body(request: Request) -> bool:
    """True when the request carries any body. Never buffers it: a declared length decides at
    once; a chunked body is read only until its first non-empty chunk, at most 1 KiB of
    empty chunks otherwise."""
    declared = request.headers.get('content-length')
    if declared is not None:
        try:
            return int(declared) > 0
        except ValueError:
            return True
    seen = 0
    async for chunk in request.stream():
        if chunk:
            return True
        seen += 1
        if seen > 1024:
            return True
    return False


@router.post('/nodes/{node_id}/diagnostics')
async def diagnostics(node_id: str, request: Request):
    if request.query_params or await _has_body(request):
        raise HTTPException(400, '只接受 node_id，不接受路径或导出选项')
    with _active_lock:
        if node_id in _active:
            raise HTTPException(429, '此节点正在导出诊断包')
        _active.add(node_id)
    handed_off = False
    leases = []
    leased_threads = set()

    async def lease_node(store, node):
        tid = await store.get_root_thread(node.root_id)
        if tid and tid not in leased_threads:
            try:
                leases.append(deletion_gate.acquire_diagnostic_read(tid))
            except deletion_gate.SessionDeletingError as exc:
                raise HTTPException(409, {'code': exc.error_code, 'message': str(exc)}) from exc
            leased_threads.add(tid)

    # Transfer spool ownership under a lock: either response or abandoned worker
    # cleans it, never both. No await separates abandonment from lease release.
    state_lock = threading.Lock()
    state = {'abandoned': False, 'spool': None}
    stop = threading.Event()

    def build_owned(*args):
        try:
            spool, omitted = _build(*args)
        except CollectionStopped:
            # Only the abandoned request sets stop; no response consumes this.
            return None
        with state_lock:
            abandoned = state['abandoned']
            if not abandoned:
                state['spool'] = spool
        if abandoned:
            _cleanup(spool)
        return spool, omitted

    try:
        deadline = time.monotonic() + TIME_LIMIT
        async with asyncio.timeout(TIME_LIMIT):
            store = get_job_store()
            node = await store.get_node(node_id)
            if node is None:
                raise HTTPException(404, '节点不存在')
            await lease_node(store, node)
            origin = (await resolve_origin(store, node)).node
            if origin:
                await lease_node(store, origin)
            metadata = await _metadata(store, node)
            worker = _track(asyncio.create_task(asyncio.to_thread(build_owned, node, origin, metadata, deadline, stop)))
            watcher = asyncio.create_task(_disconnected(request))
            try:
                done, _ = await asyncio.wait({worker, watcher}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                watcher.cancel()
            if worker not in done:
                # Client went away: the finally below sets stop and releases the leases now.
                return Response(status_code=499)
            spool, omitted = worker.result()
        filename = f'diagnostics-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{hashlib.sha256(node_id.encode()).hexdigest()[:8]}.zip'
        response = DiagnosticResponse(spool, node_id, media_type='application/zip', filename=filename,
                                      headers={'X-Diag-Omitted': str(omitted),
                                               'Content-Disposition': f"attachment; filename*=UTF-8''{filename}"})
        handed_off = True
        return response
    except TimeoutError as exc:
        raise HTTPException(504, '诊断包收集超时，已中止导出，请稍后重试。') from exc
    finally:
        if not handed_off:
            stop.set()
        for release in leases:
            release()
        if not handed_off:
            with state_lock:
                state['abandoned'] = True
                spool = state['spool']
            if spool is not None:
                _track(asyncio.create_task(asyncio.to_thread(_cleanup, spool)))
            with _active_lock:
                _active.discard(node_id)
