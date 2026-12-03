"""Search-oriented service helpers for UniProt data."""

import os
import secrets
import sys
import tempfile
import threading
import zlib
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

import requests as _requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from unipressed.dataset.search import SearchRequest as _SearchRequest

from topdown_agent.common.atomic import commit_atomic
from topdown_agent.uniprot.clients import get_client, validate_database
from topdown_agent.uniprot.exceptions import UniProtUpstreamError
from topdown_agent.uniprot.pagination import decode_cursor, paginate_results

# Maps each database to the field name that holds the entry's primary accession.
_ACCESSION_FIELD: dict[str, str] = {
    "uniprotkb": "primaryAccession",
    "uniparc": "uniParcId",
    "uniref": "id",
}

# ---------------------------------------------------------------------------
# Shared HTTP session — connection pool reused across all calls.
# ---------------------------------------------------------------------------
_SESSION_LOCK = threading.Lock()
_SHARED_SESSION: _requests.Session | None = None

_CONCURRENCY_LIMIT = 20
_SEMAPHORE = threading.Semaphore(_CONCURRENCY_LIMIT)


def configure_http_pool(
    pool_size: int = 20,
    max_retries: int = 3,
    backoff_factor: float = 0.5,
    concurrency_limit: int = 20,
) -> None:
    """Reconfigure the shared HTTP session and concurrency semaphore."""
    global _SHARED_SESSION, _SEMAPHORE, _CONCURRENCY_LIMIT
    retry = Retry(
        total=max_retries,
        backoff_factor=backoff_factor,
        status_forcelist={429, 500, 502, 503, 504},
        allowed_methods={"GET"},
        raise_on_status=False,
    )
    adapter = HTTPAdapter(
        max_retries=retry,
        pool_connections=pool_size,
        pool_maxsize=pool_size,
    )
    session = _requests.Session()
    session.trust_env = False
    session.mount("https://", adapter)
    session.mount("http://", adapter)

    _CONCURRENCY_LIMIT = concurrency_limit
    _SEMAPHORE = threading.Semaphore(concurrency_limit)
    _SHARED_SESSION = session


def _get_session() -> _requests.Session:
    """Return (or lazily create) the shared session."""
    global _SHARED_SESSION
    if _SHARED_SESSION is None:
        with _SESSION_LOCK:
            if _SHARED_SESSION is None:
                configure_http_pool()
    return _SHARED_SESSION  # type: ignore[return-value]


_REQUEST_TIMEOUT = 30
_FASTA_MAX_BYTES = 256 * 1024 * 1024


@contextmanager
def approved_output(root: Path, output_path: Path, *, expected_parent=None):
    """Hold the approved parent while a workspace download is in progress."""
    from topdown_agent.path_bounds import is_within
    from topdown_agent.platform_layer import IS_WINDOWS

    root = Path(root).resolve()
    parent = output_path.parent
    if not is_within(root, parent):
        raise ValueError("Output parent must be inside the workspace")
    fd = None
    try:
        if IS_WINDOWS:
            parent.mkdir(parents=True, exist_ok=True)
            identity = parent.stat()
        else:
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            fd = os.open(root, flags)
            for part in parent.relative_to(root).parts:
                try:
                    child = os.open(part, flags, dir_fd=fd)
                except FileNotFoundError:
                    try:
                        os.mkdir(part, dir_fd=fd)
                    except FileExistsError:
                        pass
                    child = os.open(part, flags, dir_fd=fd)
                os.close(fd)
                fd = child
            identity = os.fstat(fd)
        if expected_parent is not None and not os.path.samestat(expected_parent, identity):
            raise ValueError("Output parent changed after workspace approval")
        guard = (root, parent, identity, fd)
        _check_approved_output(guard)
        yield guard
    finally:
        if fd is not None:
            os.close(fd)


def _check_approved_output(guard) -> None:
    from topdown_agent.path_bounds import is_within

    root, parent, identity, _fd = guard
    try:
        if not is_within(root, parent) or not os.path.samestat(identity, parent.stat()):
            raise ValueError("Output parent changed after workspace approval")
    except (OSError, RuntimeError) as exc:
        raise ValueError("Output parent changed after workspace approval") from exc


def _windows_open_temp(path: Path):
    """Open a uniquely named temporary file with delete sharing and access."""
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    create.restype = wintypes.HANDLE
    handle = create(str(path), 0x40000000 | 0x00010000, 0x7, None, 1, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_WRONLY | os.O_BINARY)
    except BaseException:
        try:
            _windows_mark_delete(handle)
        finally:
            kernel.CloseHandle(wintypes.HANDLE(handle))
        raise
    try:
        return os.fdopen(fd, "wb")
    except BaseException:
        try:
            _windows_mark_delete(msvcrt.get_osfhandle(fd))
        finally:
            os.close(fd)
        raise


def _windows_mark_delete(handle) -> None:
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    dispose = kernel.SetFileInformationByHandle
    dispose.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    dispose.restype = wintypes.BOOL
    delete = ctypes.c_ubyte(1)
    if not dispose(handle, 4, ctypes.byref(delete), ctypes.sizeof(delete)):
        raise ctypes.WinError(ctypes.get_last_error())


def _windows_discard_temp(target) -> None:
    """Delete the opened temporary object even if its parent was moved."""
    import msvcrt
    _windows_mark_delete(msvcrt.get_osfhandle(target.fileno()))


def download_fasta(query: str, output_path: Path, database: str = "uniprotkb",
                   timeout: float = 120.0, *, output_guard=None) -> dict[str, Any]:
    """Stream a UniProt FASTA to a temporary file, then replace the target."""
    from urllib.parse import urlencode

    db = validate_database(database)
    if not query or not query.strip():
        raise ValueError("Query string cannot be empty")
    output_path = Path(output_path)
    if output_guard is None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://rest.uniprot.org/{db}/stream?" + urlencode(
        {"compressed": "true", "format": "fasta", "query": query})
    temporary = None
    temp_name = None
    target_file = None
    response = None
    count = size = 0
    first_seen = False
    previous = b""
    try:
        with _SEMAPHORE:
            if output_guard is not None:
                _check_approved_output(output_guard)
            parent_fd = output_guard[3] if output_guard else None
            if parent_fd is not None:
                candidate = f".{output_path.name}.{secrets.token_hex(16)}"
                temp_fd = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                                  0o600, dir_fd=parent_fd)
                temp_name = candidate
                try:
                    target_file = os.fdopen(temp_fd, "wb")
                except BaseException:
                    os.close(temp_fd)
                    raise
            elif output_guard is not None:
                temporary = output_path.parent / f".{output_path.name}.{secrets.token_hex(16)}"
                target_file = _windows_open_temp(temporary)
            else:
                target_file = tempfile.NamedTemporaryFile(mode="wb", dir=output_path.parent,
                                                          prefix=f".{output_path.name}.", delete=False)
                temporary = Path(target_file.name)
            response = _get_session().get(url, stream=True, timeout=timeout)
            response.raise_for_status()
            target = target_file

            def write(data: bytes) -> None:
                nonlocal size, count, first_seen, previous
                if not data:
                    return
                size += len(data)
                if size > _FASTA_MAX_BYTES:
                    raise ValueError("FASTA download exceeds the size limit")
                count += (previous + data).count(b"\n>")
                if not first_seen:
                    first = data.lstrip(b" \t\r\n\v\f")
                    if first:
                        first_seen = True
                        if first[:1] != b">":
                            raise ValueError("UniProt result is not FASTA: missing initial '>' header")
                        index = len(data) - len(first)
                        before = data[index - 1:index] if index else previous
                        if before != b"\n":
                            count += 1
                if output_guard is not None:
                    _check_approved_output(output_guard)
                target.write(data)
                previous = data[-1:]

            chunks = iter(response.iter_content(chunk_size=65536))
            prefix = b""
            while len(prefix) < 2:
                try:
                    prefix += next(chunks)
                except StopIteration:
                    break
            decoder = zlib.decompressobj(16 + zlib.MAX_WBITS) if prefix.startswith(b"\x1f\x8b") else None

            def consume(chunk: bytes) -> None:
                if decoder is None:
                    write(chunk)
                    return
                while chunk:
                    write(decoder.decompress(chunk, min(65536, _FASTA_MAX_BYTES - size + 1)))
                    chunk = decoder.unconsumed_tail

            consume(prefix)
            for chunk in chunks:
                consume(chunk)
            if decoder is not None:
                if not decoder.eof:
                    raise ValueError("UniProt FASTA download is incomplete")
                write(decoder.flush())
            if not first_seen or not count:
                raise ValueError("UniProt returned an empty FASTA result")
            if output_guard is not None:
                _check_approved_output(output_guard)
            target.flush()
            if output_guard is None:
                target.close()
            source = temp_name if parent_fd is not None else temporary
            commit_atomic(source, output_path, dst_dir_fd=parent_fd)
            temp_name = temporary = None
    except (ValueError, OSError):
        raise
    except Exception as exc:
        raise _upstream_error("FASTA download", exc) from exc
    finally:
        failure_in_flight = sys.exc_info()[0] is not None
        try:
            if response is not None:
                try:
                    response.close()
                except Exception:
                    if not failure_in_flight:
                        raise
        finally:
            try:
                if temporary is not None and output_guard is not None and target_file is not None:
                    _windows_discard_temp(target_file)
                elif temp_name is not None:
                    with suppress(FileNotFoundError):
                        os.unlink(temp_name, dir_fd=output_guard[3])
                elif temporary is not None and output_guard is None:
                    temporary.unlink(missing_ok=True)
            finally:
                if target_file is not None:
                    target_file.close()
    return {"fasta_path": str(output_path.resolve()), "entry_count": count, "bytes": size}


def _strip_compressed_param(prepared: _requests.PreparedRequest) -> None:
    """Remove ``compressed=True`` from the query string.

    ``unipressed`` adds this param which makes UniProt return raw gzip
    without a Content-Encoding header.  Removing the param lets
    ``requests`` negotiate gzip via Accept-Encoding on its own.
    """
    from urllib.parse import parse_qs, urlencode, urlsplit, urlunsplit

    parts = urlsplit(prepared.url)
    qs = parse_qs(parts.query, keep_blank_values=True)
    qs.pop("compressed", None)
    prepared.url = urlunsplit(parts._replace(query=urlencode(qs, doseq=True)))


def _execute_search_request(prepared: _requests.PreparedRequest) -> _requests.Response:
    """Send a prepared search request through the shared session."""
    _strip_compressed_param(prepared)
    with _SEMAPHORE:
        return _get_session().send(prepared, stream=False, timeout=_REQUEST_TIMEOUT)


#: How much of UniProt's error body to quote back. The reason is the first
#: line ("Invalid fields parameter value 'cc_complex'"); the rest is context.
_ERROR_BODY_CHARS = 600


def _upstream_error(what: str, exc: Exception) -> UniProtUpstreamError:
    """Wrap an upstream failure, keeping UniProt's own explanation.

    ``str(HTTPError)`` is only the status code and the URL. UniProt puts the
    actual reason in the response BODY, so dropping it left the caller with
    "400 Client Error" and nothing to act on.
    """
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    body = (getattr(response, "text", "") or "").strip()
    message = f"UniProt {what} failed: {exc}"
    if body:
        body = body[:_ERROR_BODY_CHARS] + ("…" if len(body) > _ERROR_BODY_CHARS else "")
        message = f"{message} — {body}"
    return UniProtUpstreamError(message, status_code=status)


def search_proteins(
    query: str,
    database: str = "uniprotkb",
    limit: int = 10,
    fields: list[str] | None = None,
    cursor: str | None = None,
) -> dict[str, Any]:
    """Search UniProt and return one page of results."""
    db = validate_database(database)

    if not query or not query.strip():
        raise ValueError("Query string cannot be empty")

    if limit < 1 or limit > 100:
        raise ValueError("Limit must be between 1 and 100")

    try:
        if cursor is not None:
            page_url = decode_cursor(cursor)
            prepared = _requests.Request("GET", page_url).prepare()
        else:
            search_kwargs: dict[str, Any] = {"query": query, "size": limit}
            if fields is not None:
                search_kwargs["fields"] = fields
            client = get_client(db)
            search_obj = client.search(**search_kwargs)
            prepared = _SearchRequest(high_level=search_obj).to_request()

        response = _execute_search_request(prepared)
        response.raise_for_status()

        total_str = response.headers.get("x-total-results")
        total = int(total_str) if total_str else None

        data = response.json()
        results: list[dict[str, Any]] = [dict(r) for r in data.get("results", [])]

        next_link = response.links.get("next")
        next_url = next_link["url"] if next_link else None

    except (ValueError, UniProtUpstreamError):
        raise
    except Exception as exc:
        raise _upstream_error("search", exc) from exc

    return paginate_results(results, next_url=next_url, total=total)


def _build_accession_query(ids: list[str]) -> str:
    """Build a UniProt accession query from one or more IDs."""
    if len(ids) == 1:
        return f"accession:{ids[0]}"
    accession_list = " OR ".join(ids)
    return f"accession:({accession_list})"


def _is_accession_lookup_error(exc: Exception) -> bool:
    """Return True when UniProt rejected an accession lookup as invalid or missing."""
    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) not in {400, 404}:
        return False

    response_text = (getattr(response, "text", "") or "").lower()
    if "accession" not in response_text:
        return False

    return any(
        phrase in response_text
        for phrase in (
            "invalid format",
            "not found",
            "does not exist",
            "missing",
            "invalid accession",
        )
    )


def _fetch_single_protein(
    client: Any,
    accession: str,
    fields: list[str] | None = None,
) -> dict[str, Any] | None:
    """Fetch one accession and ignore accession-specific lookup failures."""
    try:
        if fields is not None:
            query = _build_accession_query([accession])
            search_result = client.search(query=query, fields=fields, size=1)
            for record in search_result.each_record():
                return dict(record)
            return None

        record = client.fetch_one(accession)
        return dict(record) if record else None
    except Exception as exc:
        if _is_accession_lookup_error(exc):
            return None
        raise


def _fetch_multiple_proteins(
    client: Any,
    clean_ids: list[str],
    fields: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Fetch multiple accessions, falling back to per-ID lookups on invalid IDs."""
    try:
        if fields is not None:
            query = _build_accession_query(clean_ids)
            search_result = client.search(
                query=query,
                fields=fields,
                size=len(clean_ids),
            )
            results: list[dict[str, Any]] = []
            for record in search_result.each_record():
                results.append(dict(record))
                if len(results) >= len(clean_ids):
                    break
            return results

        return [dict(record) for record in client.fetch_many(clean_ids)]
    except Exception as exc:
        if not _is_accession_lookup_error(exc):
            raise

    results = []
    for accession in clean_ids:
        record = _fetch_single_protein(client, accession, fields=fields)
        if record is not None:
            results.append(record)
    return results


def fetch_proteins(
    ids: list[str],
    database: str = "uniprotkb",
    fields: list[str] | None = None,
) -> dict[str, Any]:
    """Fetch UniProt entries by accession ID and return plain dictionaries."""
    db = validate_database(database)

    if not ids:
        raise ValueError("IDs list cannot be empty")

    clean_ids = [id_.strip() for id_ in ids if id_ and id_.strip()]
    if not clean_ids:
        raise ValueError("No valid IDs provided")

    try:
        client = get_client(db)
        results = (
            [_fetch_single_protein(client, clean_ids[0], fields=fields)]
            if len(clean_ids) == 1
            else _fetch_multiple_proteins(client, clean_ids, fields=fields)
        )
    except Exception as exc:
        raise _upstream_error("fetch", exc) from exc

    results = [record for record in results if record is not None]

    acc_field = _ACCESSION_FIELD.get(db)
    if acc_field:
        found_ids = {r[acc_field] for r in results if acc_field in r}
        failed_ids = [id_ for id_ in clean_ids if id_ not in found_ids]
    else:
        failed_ids = []

    return {
        "results": results,
        "found": len(results),
        "requested": len(clean_ids),
        "failed_ids": failed_ids,
    }
