"""Shared helpers for tool hook implementations.

Extracted verbatim from ``specs.py`` so that out-of-tree toolpack hooks
(``toolpacks/<name>/hooks.py``) can build commands and validate artifacts
without importing ``specs`` — which would create a ``specs -> toolpacks ->
hooks -> specs`` self-reference.

This module is a LEAF: it may import stdlib and ``.models`` only. Importing
``.specs``, ``topdown_agent.service`` (package top level) or anything under
``topdown_agent.runtime`` would add a service->runtime edge and re-close the
import cycle guarded by ``tests/runtime/test_service_import_is_standalone.py``.

``specs.py`` re-imports these under their old private names, so its ~30
internal call sites (and the tests that reach for ``specs_mod._extra_argv``)
keep working unchanged.
"""
from __future__ import annotations

import contextlib
import contextvars
import re
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from topdown_agent.platform_layer import proc

# Re-exported so toolpack hooks can reach it: eight JVM tools size their -Xmx
# from the host's memory, and hooks may import only hookkit and models
# (tests/service/test_toolpack_isolation.py). The implementation stays in
# limits.py — it reads the machine it runs on, so it cannot become a manifest
# constant. limits imports stdlib + psutil only, so this keeps hookkit a leaf.
from .limits import default_ram_gb as default_ram_gb

from . import stepplan, tool_text
from .models import (
    FieldError,
    InputError,
    OutputError,
    ParamError,
    ToolName,
    ToolProgress,
)


_PREVIEW: contextvars.ContextVar[bool] = contextvars.ContextVar("tool_preview", default=False)
_WORKSPACE_ROOT: contextvars.ContextVar[str | None] = contextvars.ContextVar("tool_workspace_root", default=None)


@contextlib.contextmanager
def workspace_scope(workspace_root: str | Path | None) -> Iterator[None]:
    """Bind the active session workspace root while building a command plan."""
    token = _WORKSPACE_ROOT.set(None if workspace_root is None else str(workspace_root))
    try:
        yield
    finally:
        _WORKSPACE_ROOT.reset(token)


@contextlib.contextmanager
def preview() -> Iterator[None]:
    """Mark the build_command calls made inside as a validation preview.

    Every "skip this during the preview" guard in the builders used to read
    `output_dir.exists()`, on the belief that the preview hands them a
    placeholder that does not exist. `service.validate` hands them a real
    `mkdtemp` directory, so the guards never fired: `philosopher workspace
    --init` ran — with whatever binary a pack declared — before anyone had
    approved anything. A flag the preview sets says what those guards meant.

    `asyncio.to_thread` copies the context, so the flag reaches a builder
    that validate runs off the event loop.
    """
    token = _PREVIEW.set(True)
    try:
        yield
    finally:
        _PREVIEW.reset(token)


def previewing() -> bool:
    """True inside :func:`preview`: compute the argv, write nothing, run nothing."""
    return _PREVIEW.get()


def utcnow() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def extra_argv(extra: Any) -> list[str]:
    """Split an `extra_cmdline` string into argv items (shell quoting honored)."""
    text = str(extra or "").strip()
    if not text:
        return []
    try:
        return shlex.split(text)
    except ValueError as exc:  # unbalanced quotes
        raise ParamError(f"extra_cmdline is not shell-parsable: {exc}") from exc


def require_file(path: Path, field: str, errors: list[FieldError]) -> None:
    if not path.exists():
        errors.append(FieldError(field=field, code="FILE_NOT_FOUND", message=f"{path} does not exist"))
        return
    if not path.is_file():
        errors.append(FieldError(field=field, code="NOT_A_FILE", message=f"{path} is not a file"))
        return
    if path.stat().st_size <= 0:
        errors.append(FieldError(field=field, code="EMPTY_FILE", message=f"{path} is empty"))


def build_progress_snapshot(
    tool: ToolName,
    line: str,
    current: int | None,
    total: int | None,
    percent: float | None,
    elapsed_seconds: float,
) -> ToolProgress:
    return ToolProgress(
        tool=tool,
        status="running",
        message=line,
        timestamp=utcnow(),
        elapsed_seconds=round(elapsed_seconds, 3),
        current=current,
        total=total,
        percent=percent,
        last_log_line=line,
    )


def launcher_prefix(params: dict[str, Any]) -> list[str]:
    """Build [launcher, binary] prefix; mirrors the msconvert/wine pattern."""
    binary = str(params["binary_path"])
    launcher = params.get("launcher_path")
    return [str(launcher), binary] if launcher else [binary]


def java_bin(params: dict[str, Any]) -> str:
    """The `java` program for a jar-based tool: an explicit `java_bin` param
    when the spec declares one, else the bundle's launcher_path when the
    runner set one (when a runtime carries its own JRE without `java` on PATH),
    else the bare name resolved from the system PATH.

    `java_bin` (not `launcher_path`) is for a tool whose own launcher is a
    *different* program — opair's `launcher_path` is dotnet (CMD.dll's
    launcher), so its side java call (PairScans) would otherwise run dotnet
    as if it were java."""
    return str(params.get("java_bin") or params.get("launcher_path") or "java")


# ── Shared helpers extracted from specs.py (used by >=2 tool hooks) ──

def read_head(path: Path, size: int = 65536) -> str:
    with path.open("rb") as fh:
        return fh.read(size).decode("utf-8", errors="replace")

def count_data_rows(path: Path) -> int | None:
    """Data rows (excluding the header) in a TSV, or None if unreadable."""
    try:
        with path.open("r", errors="ignore") as fh:
            return max(0, sum(1 for _ in fh) - 1)
    except OSError:
        return None

def toppic_tsv_read(path: Path) -> tuple[int, set[str]]:
    """(rows, the set of protein accessions) in a TopPIC PrSM / proteoform TSV."""
    header_cols: list[str] = []
    protein_accession_idx: int | None = None
    row_count = 0
    unique_proteins: set[str] = set()
    with path.open(encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if not header_cols:
                if line.startswith("Data file name\t"):
                    header_cols = line.split("\t")
                    try:
                        protein_accession_idx = header_cols.index("Protein accession")
                    except ValueError:
                        protein_accession_idx = None
                continue
            if not line.strip():
                continue
            row_count += 1
            if protein_accession_idx is not None:
                parts = line.split("\t")
                if protein_accession_idx < len(parts):
                    acc = parts[protein_accession_idx].strip()
                    if acc:
                        unique_proteins.add(acc)
    if not header_cols:
        raise ValueError(f"TopPIC TSV missing column header: {path}")
    return row_count, unique_proteins


def toppic_tsv_counts(path: Path) -> tuple[int, int]:
    """(rows, unique protein accessions) in a TopPIC PrSM / proteoform TSV."""
    rows, proteins = toppic_tsv_read(path)
    return rows, len(proteins)

def fasta_has_decoys(path: Path, decoy_prefix: str = "rev_") -> bool:
    """True if the FASTA carries at least one decoy header (``>{prefix}…``).

    A target-only database makes MSFragger emit 0 decoys, which silently
    corrupts every downstream FDR estimate — the worst failure mode because it
    produces plausible-but-wrong q-values with no error. Callers reject at
    submit when this returns False.

    Philosopher appends decoys AFTER all targets, so a head-only scan misses
    them on a large DB; probe BOTH ends with a bounded read (cheap and
    event-loop-safe, same pattern as read_head). On an I/O hiccup we return
    True rather than block a submit on a transient read error.
    """
    tag = ">" + (decoy_prefix or "rev_")
    probe = 1 << 20  # 1 MiB per end
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            head = fh.read(probe)
            if size > probe:
                fh.seek(max(0, size - probe))
                tail = fh.read(probe)
            else:
                tail = b""
    except OSError:
        return True
    blob = (head + b"\n" + tail).decode("utf-8", errors="replace")
    return any(line.startswith(tag) for line in blob.splitlines())

def parse_extra_params(extra: Any) -> dict[str, str]:
    """Parse an `extra_params` block into an ordered key→value mapping.

    Entries are `key = value`, separated by newlines or `;`. Blank lines and
    `#` comments are ignored.
    """
    text = str(extra or "").strip()
    if not text:
        return {}
    out: dict[str, str] = {}
    for raw in re.split(r"[\n;]+", text):
        item = raw.strip()
        if not item or item.startswith("#"):
            continue
        if "=" not in item:
            raise ParamError(
                f"extra_params entry must be 'key = value', got: {item!r}"
            )
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ParamError(f"extra_params entry has an empty key: {item!r}")
        out[key] = value.strip()
    return out

def merge_config_lines(lines: list[str], extra: Any) -> list[str]:
    """Apply `extra_params` onto rendered `key = value` config lines.

    A key already rendered is overridden in place (so the escape hatch wins
    over our default); an unknown key is appended.
    """
    entries = parse_extra_params(extra)
    if not entries:
        return lines
    out = list(lines)
    for key, value in entries.items():
        for i, line in enumerate(out):
            if "=" in line and line.split("=", 1)[0].strip() == key:
                out[i] = f"{key} = {value}"
                break
        else:
            out.append(f"{key} = {value}")
    return out

SPECTRUM_COUNT_RE = re.compile(r'spectrumList\s+count=["\'](?P<count>\d+)["\']')

# ── mzML / mzXML integrity ──────────────────────────────────────────────────
# The header's `spectrumList count=` is written before the first spectrum, so a
# writer that dies halfway leaves a file that still claims every spectrum
# (msconvert: 57,041 declared, 1,816 written). Only the end of the file says
# whether it was finished.
_MZ_CLOSERS = (b"</indexedmzML>", b"</mzML>", b"</mzXML>")
_INDEX_LIST_OFFSET_RE = re.compile(rb"<indexListOffset>\s*(\d+)\s*</indexListOffset>")
_SPECTRUM_INDEX_RE = re.compile(rb'<index\s+name="spectrum"\s*>(.*?)</index>', re.S)
_MAX_INDEX_BYTES = 256 << 20


def _read_tail(path: Path, size: int) -> bytes:
    with path.open("rb") as fh:
        fh.seek(0, 2)
        fh.seek(max(0, fh.tell() - size))
        return fh.read()


def mz_file_closed(path: Path) -> bool:
    """Whether an mzML / mzXML ends in its closing root tag."""
    return _read_tail(path, 4096).rstrip().endswith(_MZ_CLOSERS)


def _count_tag(path: Path, tag: bytes, chunk: int = 8 << 20) -> int:
    """Occurrences of `tag` in the file, streamed. The carried-over tail is one
    byte shorter than the tag, so no occurrence is counted twice."""
    count, keep, carry = 0, len(tag) - 1, b""
    with path.open("rb") as fh:
        while buf := fh.read(chunk):
            data = carry + buf
            count += data.count(tag)
            carry = data[-keep:]
    return count


def _indexed_spectrum_count(path: Path, tail: bytes) -> int | None:
    """Entries in an indexedmzML's spectrum index, or None when it has none.

    The index is written after the last spectrum, so a closed file's index
    counts what is really there — at the cost of a few MB, not the whole file.
    """
    m = _INDEX_LIST_OFFSET_RE.search(tail)
    if m is None:
        return None
    offset = int(m.group(1))
    with path.open("rb") as fh:
        fh.seek(0, 2)
        size = fh.tell()
        if not 0 < offset < size or size - offset > _MAX_INDEX_BYTES:
            return None
        fh.seek(offset)
        index = _SPECTRUM_INDEX_RE.search(fh.read())
    return index.group(1).count(b"<offset") if index is not None else None


def count_mz_spectra(path: Path) -> tuple[int, bool]:
    """(spectra actually present, whether the file is closed).

    A closed indexedmzML is counted from its index; anything else — a truncated
    file, a non-indexed mzML, an mzXML — by streaming its closing tags, so a
    spectrum cut off halfway is not counted.
    """
    tail = _read_tail(path, 65536)
    closed = tail.rstrip().endswith(_MZ_CLOSERS)
    if closed and tail.rstrip().endswith(b"</indexedmzML>"):
        n = _indexed_spectrum_count(path, tail)
        if n is not None:
            return n, closed
    tag = b"</scan>" if path.suffix.lower() == ".mzxml" else b"</spectrum>"
    return _count_tag(path, tag), closed


_ION_MOBILITY_NAME_RE = re.compile(rb'name="[^"]*mobility[^"]*"', re.I)


def mzml_ion_mobility(path: Path, window: int = 8 << 20) -> bool | None:
    """Whether the first spectra of an mzML carry ion mobility.

    Any cvParam naming mobility counts — a per-peak array (`mean inverse reduced
    ion mobility array`, `raw ion mobility array`) or a per-scan value
    (`inverse reduced ion mobility`, `ion mobility drift time`). None when the
    window holds no spectrum at all, so no verdict is drawn.
    """
    with path.open("rb") as fh:
        head = fh.read(window)
    start = head.find(b"<spectrum ")
    if start < 0:
        return None
    return _ION_MOBILITY_NAME_RE.search(head, start) is not None

DIANN_LIB_FRAGMENT_MZ_COLS = frozenset({
    "productmz", "fragmentmz", "transitionmz", "ffrgmz",
})

# Spectra containers philosopher's --dir scans (mzML/mzXML by default, raw with
# --raw, .d is a Bruker directory).
PHILOSOPHER_SPECTRA_EXTS = (".mzml", ".mzxml", ".raw", ".d", ".mgf")

QUANT_REPORT_FILES = ("psm.tsv", "peptide.tsv", "ion.tsv")

def stage_into_output(src: Path, output_dir: Path, name: str | None = None) -> None:
    """Symlink `src` into output_dir under `name` (philosopher reads its cwd).

    Skips the no-op case where the file already sits in output_dir (which is
    what happens in unit tests that put inputs and outputs in one tmp dir).
    A builder puts :func:`stage_step` in its plan instead; this is for hooks.
    """
    if not output_dir.exists() or previewing():
        return
    stepplan.do_link(stage_step(src, output_dir, name))


def stage_step(src: Path, output_dir: Path, name: str | None = None,
               *, scan_index: bool = False) -> "stepplan.Link":
    """The plan step that stages `src` into output_dir (see `stage_into_output`)."""
    return stepplan.Link(str(src), str(output_dir / (name or src.name)), scan_index)

def philosopher_milestone(
    tool: str, milestones: tuple[str, ...], line: str, elapsed: float
) -> ToolProgress | None:
    """Shared `level=info msg="…"` milestone parser for philosopher nodes."""
    m = re.search(r'level=info msg="([^"]+)"', line)
    if not m:
        return None
    msg = m.group(1)
    if not any(needle in msg for needle in milestones):
        return None
    return ToolProgress(
        tool=tool,
        status="completed" if "Done" in msg else "running",
        message=msg,
        timestamp="",
        elapsed_seconds=elapsed,
        last_log_line=line.strip()[:200],
    )

def philosopher_init_step(binary: str, output_dir: Path) -> "stepplan.Run":
    """`philosopher workspace --init --nocheck` in output_dir, as a plan's
    preparation: it runs when the plan does, through the launcher, and a
    cancel reaches it. Building it touches nothing, preview or not."""
    return stepplan.run([binary, "workspace", "--init", "--nocheck"], output_dir, prepare=True)


def philosopher_seed_steps(
    binary: str, source_dir: Path, output_dir: Path, *, workspace_root: str | Path | None = None,
) -> list["stepplan.Step"]:
    """Init a workspace in output_dir and copy the upstream filter state into it.

    `meta.bin` is deliberately not copied (absolute Home path — see the module
    section comment above). Everything else in `.meta/` is result state:
    psm/pep/ion/pro/razor/protxml bins plus the db.bin shards. A source with
    no workspace copies nothing — `validate_inputs` is where a missing
    upstream workspace is reported to the user.
    """
    ws = _WORKSPACE_ROOT.get() if workspace_root is None else str(workspace_root)
    return [philosopher_init_step(binary, output_dir),
            stepplan.SeedMeta(str(source_dir), str(output_dir), workspace_root=ws)]


def run_step_now(step: "stepplan.Run") -> None:
    """Run one prepare step to its end, here and now, through the launcher.

    For hooks that call the helpers below from a builder; a builder in this
    package returns the steps in its plan instead. Raises on a non-zero exit,
    as the `subprocess.run(check=True)` this replaces did.
    """
    import os

    outcome, _out, err = proc.run_sync(step.argv, env=dict(os.environ), cwd=step.cwd or ".")
    if outcome.reason != proc.EXITED or outcome.exit_code != 0:
        tail = tool_text.decode_line(err, "utf-8", "replace").strip()[-500:]
        raise RuntimeError(
            f"Command {list(step.argv)!r} ended with {outcome.reason} "
            f"(exit status {outcome.exit_code}){': ' + tail if tail else ''}")


def validate_fasta(path: Path) -> None:
    errors: list[FieldError] = []
    require_file(path, "FASTA input", errors)
    if errors:
        raise ValueError("FASTA input validation failed: " + "; ".join(err.message for err in errors))
    if path.suffix.lower() not in (".fasta", ".fa", ".fas"):
        raise ValueError(f"FASTA input must be .fasta/.fa/.fas, got {path.name}")
    try:
        head = read_head(path, 4096)
    except OSError:
        return
    if ">" not in head:
        raise ValueError(f"FASTA input does not look like FASTA: {path.name}")

def ip_validate_spec_input(path: Path, field: str, errors: list[FieldError]) -> None:
    """ProMex and MSPathFinderT accept .pbf, .mzML, or .raw (under wine)."""
    suffix = path.suffix.lower()
    if suffix not in {".pbf", ".mzml", ".raw"}:
        errors.append(FieldError(field=field, code="UNSUPPORTED_EXTENSION",
                                 message=f"unsupported extension: {suffix}"))
        return
    require_file(path, field, errors)

def split_quant_inputs(
    tool: str, inputs: tuple[Path, ...]
) -> tuple[list[Path], list[Path]]:
    """Split a freequant/labelquant input bundle into (report TSVs, spectra)."""
    tsvs = [p for p in inputs if p.name.lower().endswith(".tsv")]
    spectra = [p for p in inputs
               if p.name.lower().endswith(PHILOSOPHER_SPECTRA_EXTS)]
    if not tsvs:
        raise InputError(
            f"{tool} requires the philosopher-report output (psm.tsv) so it can "
            f"find that step's workspace; got {[p.name for p in inputs]}"
        )
    if not spectra:
        raise InputError(
            f"{tool} requires at least one spectra file (mzML/mzXML/raw); "
            f"got {[p.name for p in inputs]}"
        )
    return tsvs, spectra

def validate_quant_inputs(tool: str, inputs: tuple[Path, ...]) -> None:
    """Shared input validation: report TSVs + spectra + an upstream workspace."""
    tsvs, spectra = split_quant_inputs(tool, inputs)
    for p in list(tsvs) + list(spectra):
        if not p.exists():
            raise InputError(f"{tool} input does not exist: {p}")
    # One node = one experiment: philosopher quantifies inside a single
    # workspace. Two philosopher-report parents would silently quantify only
    # whichever one happened to come first — reject instead (use one quant
    # node per experiment, then combine them with abacus).
    dirs = {p.parent for p in tsvs}
    if len(dirs) > 1:
        raise InputError(
            f"{tool} works on one experiment at a time, but its inputs come "
            f"from {len(dirs)} different report directories. Give each "
            f"philosopher-report step its own {tool} node."
        )
    workspace = tsvs[0].parent / ".meta"
    if not workspace.is_dir():
        raise InputError(
            f"{tool} needs the philosopher workspace of the upstream "
            f"philosopher-report step ({workspace} not found). Wire it to a "
            "philosopher-report node — a psm.tsv copied out of its directory "
            "carries no filter state, and philosopher would report nothing."
        )

def report_tsv_outputs(
    tool: str, output_dir: Path
) -> tuple[list[str], list[str]]:
    """Collect the psm/peptide/ion TSVs a re-run of `philosopher report` writes."""
    outputs: list[str] = []
    warnings: list[str] = []
    for name in QUANT_REPORT_FILES:
        p = output_dir / name
        if p.exists():
            outputs.append(str(p))
        else:
            warnings.append(f"{name} not found")
    if not outputs:
        raise OutputError(f"{tool} produced no report TSVs")
    return outputs, warnings


DECOY_PREFIXES: tuple[str, ...] = ("rev_", "decoy_", "reverse_", "xxx_")
FASTA_DECOY_SCAN_BYTES: int = 128 << 20
_FASTA_DECOY_CHUNK_BYTES: int = 4 << 20
_FASTA_SAMPLE_WINDOWS: int = 16
_FASTA_SAMPLE_WINDOW_BYTES: int = 1 << 20
_FASTA_BINARY_MAGICS: tuple[bytes, ...] = (b"\x1f\x8b", b"\xff\xfe", b"\xfe\xff", b"PK\x03\x04")


@dataclass(frozen=True, slots=True)
class FastaDecoySummary:
    """Header counts and recognized decoy prefixes from inspecting a FASTA file."""

    total: int
    decoys: int
    prefixes: dict[str, int]
    sampled: bool = False

    @property
    def ratio(self) -> float:
        return (self.decoys / self.total) if self.total else 0.0


def _parse_fasta_decoy_header(
    raw_after_gt: bytes, prefixes: tuple[str, ...], counts: dict[str, int]
) -> tuple[int, int] | None:
    """Parse one `>` header line; return (1, is_decoy) or None on corrupt accession bytes."""
    tokens = raw_after_gt.strip(b" \t\r").split(None, 1)
    if not tokens:
        return (0, 0)
    try:
        acc = tokens[0].decode("utf-8")
    except UnicodeDecodeError:
        return None
    low = acc.lower()
    for p in prefixes:
        if low.startswith(p):
            matched = acc[: len(p)]
            counts[matched] = counts.get(matched, 0) + 1
            return (1, 1)
    return (1, 0)


def _count_decoy_headers_in_block(
    body: bytes, prefixes: tuple[str, ...], counts: dict[str, int]
) -> tuple[int, int] | None:
    """Count total and decoy FASTA headers in a `\n`-delimited byte block."""
    total = decoys = pos = 0
    while (idx := body.find(b">", pos)) != -1:
        nl = body.find(b"\n", idx)
        if nl == -1:
            break
        ls = body.rfind(b"\n", pos, idx)
        start = pos if ls == -1 else ls + 1
        if not body[start:idx].strip(b" \t\r"):
            parsed = _parse_fasta_decoy_header(body[idx + 1 : nl], prefixes, counts)
            if parsed is None:
                return None
            total += parsed[0]
            decoys += parsed[1]
        pos = nl + 1
    return total, decoys


def _scan_full_fasta_decoys(
    fh: Any, prefixes: tuple[str, ...]
) -> FastaDecoySummary | None:
    """Scan all `>` headers sequentially in bounded chunks (constant memory)."""
    counts: dict[str, int] = {}
    total = decoys = 0
    rem = b""
    first = True
    while chunk := fh.read(_FASTA_DECOY_CHUNK_BYTES):
        if b"\x00" in chunk:
            return None
        data = rem + chunk
        if first:
            first = False
            if data.startswith(_FASTA_BINARY_MAGICS):
                return None
            if data.startswith(b"\xef\xbb\xbf"):
                data = data[3:]
        last_nl = data.rfind(b"\n")
        if last_nl == -1:
            rem = data
            continue
        rem = data[last_nl + 1 :]
        got = _count_decoy_headers_in_block(data[: last_nl + 1], prefixes, counts)
        if got is None:
            return None
        total += got[0]
        decoys += got[1]
    if rem.strip(b" \t\r").startswith(b">"):
        got = _count_decoy_headers_in_block(rem.lstrip(b" \t\r") + b"\n", prefixes, counts)
        if got is None:
            return None
        total += got[0]
        decoys += got[1]
    return FastaDecoySummary(total=total, decoys=decoys, prefixes=counts) if total > 0 else None


def _sample_large_fasta_decoys(
    fh: Any, size: int, prefixes: tuple[str, ...]
) -> FastaDecoySummary | None:
    """Sample evenly spaced windows across a huge FASTA so ratio spans head, middle, and tail."""
    counts: dict[str, int] = {}
    total = decoys = 0
    span = max(0, size - _FASTA_SAMPLE_WINDOW_BYTES)
    step = span // max(1, _FASTA_SAMPLE_WINDOWS - 1)
    for i in range(_FASTA_SAMPLE_WINDOWS):
        offset = span if i == _FASTA_SAMPLE_WINDOWS - 1 else i * step
        fh.seek(offset)
        block = fh.read(_FASTA_SAMPLE_WINDOW_BYTES)
        if b"\x00" in block:
            return None
        at_eof = offset + len(block) >= size
        if i == 0:
            if block.startswith(_FASTA_BINARY_MAGICS):
                return None
            if block.startswith(b"\xef\xbb\xbf"):
                block = block[3:]
        else:
            first_nl = block.find(b"\n")
            if first_nl == -1:
                continue
            block = block[first_nl + 1 :]
        if not at_eof:
            last_nl = block.rfind(b"\n")
            block = b"" if last_nl == -1 else block[: last_nl + 1]
        elif block and not block.endswith(b"\n"):
            block += b"\n"
        got = _count_decoy_headers_in_block(block, prefixes, counts)
        if got is None:
            return None
        total += got[0]
        decoys += got[1]
    return FastaDecoySummary(total=total, decoys=decoys, prefixes=counts, sampled=True) if total > 0 else None


def inspect_fasta_decoys(
    path: Path, prefixes: tuple[str, ...] = DECOY_PREFIXES
) -> FastaDecoySummary | None:
    """Count total and decoy FASTA headers across recognized prefixes; None if unreadable."""
    try:
        size = path.stat().st_size
        if size <= 0:
            return None
        with path.open("rb") as fh:
            if size <= FASTA_DECOY_SCAN_BYTES:
                return _scan_full_fasta_decoys(fh, prefixes)
            return _sample_large_fasta_decoys(fh, size, prefixes)
    except OSError:
        return None
