"""Output claiming and the run verdict.

A run's products are the files its declared ``outputs`` patterns match; whether
it succeeded is decided by the framework alone — the exit code, plus whether
every output declared ``required`` was produced *by this run* and is not empty.
File contents are never read: the numbers the model judges a
result by live in the result facts (facts.py).

"By this run": an output directory is reused when a node is rerun, so an earlier
run's file can still match a required pattern. The runner takes a snapshot of
the directory before it starts (`snapshot_outputs`: path -> inode, size,
mtime_ns, ctime_ns) and a file counts as this run's only if it was not there or
one of those attributes changed. Both sides are stat calls on the same file
system; the local clock is never compared with a file's time, and nothing is
moved or deleted.
"""
from __future__ import annotations

from . import bounded_walk

import dataclasses
import fnmatch
import hashlib
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from topdown_agent.platform_layer import fs

# Run records (.run/status.json while running, see runtime/run_records.py)
# are bookkeeping, not products.
_RUN_DIR = ".run"


# path relative to the output root -> (inode, size, mtime_ns, ctime_ns)
Snapshot = dict[str, tuple[int, int, int, int]]


def _key(path: str | os.PathLike[str], st: os.stat_result) -> tuple[int, int, int, int]:
    # Windows st_ctime_ns is CreationTime; read NTFS ChangeTime so in-place rewrites are detected.
    return (st.st_ino, st.st_size, st.st_mtime_ns, fs.lstat_change_time_ns(path, st))


def snapshot_outputs(output_root: str | Path) -> Snapshot:
    """Every file and directory under `output_root` (`.run/` skipped) with the
    attributes that change when it is written, replaced or removed and made again.
    Symbolic links are described, not followed. Sync: call through asyncio.to_thread."""
    root = str(output_root)
    snap: Snapshot = {}
    for dirpath, dirnames, filenames in bounded_walk.walk(root):
        if dirpath == root and _RUN_DIR in dirnames:
            dirnames.remove(_RUN_DIR)
        for name in (*dirnames, *filenames):
            full = os.path.join(dirpath, name)
            try:
                snap[Path(os.path.relpath(full, root)).as_posix()] = _key(full, os.lstat(full))
            except OSError:
                continue
    return snap


def is_fresh(before: Snapshot, output_root: str | Path, path: str) -> bool:
    """Whether `path` is new or changed since the snapshot (the claim's own test)."""
    try:
        return before.get(Path(os.path.relpath(path, output_root)).as_posix()) != _key(path, os.lstat(path))
    except OSError:
        return False


def entry_record(output_root: str | Path, path: str) -> dict[str, Any]:
    """One product as the outputs record lists it."""
    rel = Path(os.path.relpath(path, output_root)).as_posix()
    try:
        ino, size, mtime_ns, ctime_ns = _key(path, os.lstat(path))
    except OSError:
        return {"path": rel, "size": None, "inode": None, "mtime_ns": None, "ctime_ns": None}
    return {"path": rel, "size": size, "inode": ino, "mtime_ns": mtime_ns, "ctime_ns": ctime_ns}


@dataclass(frozen=True, slots=True)
class Claim:
    fresh: tuple[str, ...]      # matched a declared pattern: this run wrote it, or the declaration
                                # says an existing one stands (`reuse_ok`; also listed in `reused`)
    stale: tuple[str, ...]      # matched, but is exactly what was in the directory before the program ran
    reused: tuple[str, ...] = ()  # the `reuse_ok` files taken as they were


@dataclass(frozen=True, slots=True)
class Judgement:
    status: str  # "completed" | "failed"
    error_code: str | None = None
    message: str = ""
    warnings: tuple[str, ...] = ()


def _decls(spec: Any) -> tuple:
    """Declared outputs; a spec that declares none falls back to its
    expected_output_patterns, none of them required (design §5.1)."""
    if spec.outputs:
        return tuple(spec.outputs)
    from .specs import OutputDecl
    return tuple(OutputDecl(p) for p in spec.expected_output_patterns)


def claim(spec: Any, output_root: str | Path, before: Snapshot | None = None,
          reuse_stems: frozenset[str] | None = None) -> Claim:
    """Every file or directory under `output_root` a declared pattern matches,
    split into what this run produced and what an earlier run left.

    A pattern with ``/`` is matched as a relative path (e.g.
    ``*_file/*_ms1.msalign``); a directory a pattern names is a product too.
    Sorted, de-duplicated, `.run/` skipped. With no `before` snapshot every
    match is fresh. A `reuse_ok` file stands only when its stem is one of
    `reuse_stems` (the stems of this run's inputs: e.g. `x.pbf` for input `x.raw`);
    another input's cache is not this run's product. Sync: call through asyncio.to_thread.
    """
    root = Path(output_root)
    found: set[str] = set()
    cached: set[str] = set()     # matched by a declaration that lets an existing file stand
    built: set[str] = set()      # matched by a declaration for a file the builder writes
    for decl in _decls(spec):
        for p in bounded_walk.glob(root, decl.pattern):
            if _RUN_DIR not in p.relative_to(root).parts:
                found.add(str(p))
                if getattr(decl, "reuse_ok", False):
                    cached.add(str(p))
                if getattr(decl, "builder_written", False):
                    built.add(str(p))
    if before is None:
        return Claim(tuple(sorted(found)), ())
    fresh: list[str] = []
    stale: list[str] = []
    reused: list[str] = []
    for path in sorted(found):
        rel = Path(os.path.relpath(path, root)).as_posix()
        try:
            same = before.get(rel) == _key(path, os.lstat(path))
        except OSError:
            same = False
        if path in built:
            # Written by this run's builder, before the 'before' snapshot: always this run's.
            fresh.append(path)
        elif (same and path in cached and not _is_empty(path)
                and (reuse_stems is None or Path(path).stem in reuse_stems)):
            # A cache the tool keeps ("already exists; will not re-generate"): taken as it is.
            fresh.append(path)
            reused.append(path)
        else:
            (stale if same else fresh).append(path)
    return Claim(tuple(fresh), tuple(stale), tuple(reused))


def alt_patterns(spec: Any, params: dict[str, Any]) -> tuple[str, ...]:
    """The params-dependent `required_any` alternatives of a spec (`required_alt_when`)."""
    from . import checks

    return checks.required_alt_patterns(spec, params)


def digests(output_root: str | Path, patterns: tuple[str, ...]) -> dict[str, str]:
    """sha256 of every file under `output_root` the patterns match (relative path ->
    digest). Content only: no column names, no domain rules. Sync."""
    root = Path(output_root)
    out: dict[str, str] = {}
    for pat in patterns:
        for p in bounded_walk.glob(root, pat):
            if _RUN_DIR in p.relative_to(root).parts or not p.is_file():
                continue
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            out[p.relative_to(root).as_posix()] = h.hexdigest()
    return out


def with_alt(spec: Any, alt: tuple[str, ...]) -> Any:
    """`spec` with `alt` added to the first `required_any` group (unchanged when empty)."""
    if not alt:
        return spec
    groups = tuple(getattr(spec, "required_any", ()) or ())
    first = (groups[0] if groups else ()) + alt
    return dataclasses.replace(spec, required_any=(first, *groups[1:]))


def drop_unchanged(claimed: tuple[str, ...], output_root: str | Path, alt: tuple[str, ...],
                   before: dict[str, str]) -> tuple[str, ...]:
    """`claimed` without the `alt` files whose content is what it was before the run
    (touched, or rewritten byte for byte): those are not evidence the program worked."""
    if not alt:
        return claimed
    now = digests(output_root, alt)
    return tuple(c for c in claimed
                 if not (_rel(c, output_root) in now
                         and now[_rel(c, output_root)] == before.get(_rel(c, output_root))))


def claim_outputs(spec: Any, output_root: str | Path,
                  before: Snapshot | None = None) -> tuple[str, ...]:
    """The products of this run (`claim(...).fresh`)."""
    return claim(spec, output_root, before).fresh


def _hit(rel: str, pattern: str) -> bool:
    """Segment-wise match, so `*` never crosses a `/` (as in glob)."""
    parts, pats = rel.split("/"), pattern.split("/")
    return len(parts) == len(pats) and all(
        fnmatch.fnmatchcase(a, b) for a, b in zip(parts, pats))


def _rel(path: str, output_root: str | Path) -> str:
    return Path(os.path.relpath(path, output_root)).as_posix()


def _is_empty(path: str) -> bool:
    """A regular file (or the file a link points at) of 0 bytes. A directory is
    never "empty" here: it is a product by existing."""
    try:
        st = os.stat(path)
    except OSError:
        return os.path.islink(path)     # a link whose target is gone holds nothing
    return stat.S_ISREG(st.st_mode) and st.st_size == 0


def _hits(claimed: tuple[str, ...], output_root: str | Path, pattern: str) -> list[str]:
    return [c for c in claimed if _hit(_rel(c, output_root), pattern)]


def match_output_decl(spec: Any, path: str, output_root: str | Path) -> Any | None:
    """First declared output matching ``path`` under ``output_root``, or None."""
    rel = _rel(path, output_root)
    return next((d for d in _decls(spec) if _hit(rel, d.pattern)), None)


def required_products(spec: Any, claimed: tuple[str, ...],
                      output_root: str | Path) -> tuple[str, ...]:
    """The claimed paths a declaration marked ``required`` matches.

    `missing_required` answers "which requirement was not met"; this answers
    the other half — "which of these files is the run's required product" —
    which is what a check reporting on the products needs (pack_check).
    """
    rels = {c: _rel(c, output_root) for c in claimed}
    patterns = [d.pattern for d in _decls(spec) if d.required]
    patterns += [p for group in getattr(spec, "required_any", ()) or () for p in group]
    return tuple(c for c, rel in rels.items() if any(_hit(rel, p) for p in patterns))


def required_problems(spec: Any, claimed: tuple[str, ...],
                      output_root: str | Path) -> tuple[list[str], list[str]]:
    """``(missing, empty)``: the required patterns no claimed path matches, and
    those that only empty (0 byte) files match.

    A required output counts as produced when a claimed file matches it and has
    content, unless its declaration says ``allow_empty`` — set only where a
    tool writes that file empty on purpose. A
    ``required_any`` group counts as ONE requirement, met by any of its
    patterns with a non-empty file. A tool whose products move between run
    shapes cannot say this with the per-declaration flag: a grouped report tool
    writes its tables at the top level, or under ``<experiment>/`` when
    ``experiments`` is set, and ``_hit`` matches segment-wise, so requiring either
    pattern fails the other shape. Marking them all optional instead left that
    step with no required output at all, and a run that produced nothing judged
    completed.
    """
    missing: list[str] = []
    empty: list[str] = []
    for d in _decls(spec):
        if not d.required:
            continue
        hits = _hits(claimed, output_root, d.pattern)
        if not hits:
            missing.append(d.pattern)
        elif not getattr(d, "allow_empty", False) and all(_is_empty(h) for h in hits):
            empty.append(d.pattern)
    for group in getattr(spec, "required_any", ()) or ():
        hits = [h for p in group for h in _hits(claimed, output_root, p)]
        if not hits:
            missing.append(" or ".join(group))
        elif all(_is_empty(h) for h in hits):
            empty.append(" or ".join(group))
    return missing, empty


def missing_required(spec: Any, claimed: tuple[str, ...], output_root: str | Path) -> list[str]:
    """The required patterns this run did not satisfy: absent, or only empty."""
    missing, empty = required_problems(spec, claimed, output_root)
    return missing + empty


def _earlier_run_note(patterns: list[str], stale: tuple[str, ...],
                      output_root: str | Path) -> str:
    """For the patterns only a file left by an earlier run matches: say so, since
    "missing" next to a file the user can see in the directory reads as a bug."""
    left = []
    for pattern in patterns:
        for alt in pattern.split(" or "):
            left += [_rel(s, output_root) for s in stale if _hit(_rel(s, output_root), alt)]
    left = sorted(set(left))
    if not left:
        return ""
    return ("; only a file that was already in the directory before the program ran "
            "(left by an earlier run, or copied in while preparing this one) matched it ("
            + ", ".join(left[:3]) + "), the program did not write it")


def _ordinary_nonzero(spec: Any, exit_code: int, signal_as_exit_code: bool = False) -> bool:
    """A non-zero exit that is the program's own word, left to the product check.

    Not one: a negative code (POSIX signal death; the supervisor reports the raw
    wait status), 126/127 (the shell's "never ran"), a Windows crash status
    (NTSTATUS error range, >= 0xC0000000: access violation, stack overflow ...)
    and, where something between the supervisor and the program turns a signal
    into 128+n, 129..192: a JVM exits by itself with 143 on SIGTERM, and bwrap
    reports a signal death that way (`signal_as_exit_code`, set by the runner for
    java-launched and sandboxed runs). Everything else stays acceptable.

    Known limits, none of them tellable from the exit status alone:
    - Some .NET tools end with a hash of their error message
      (`spec.exit_code_is_hash`): any value is a plain failure for them, so the
      crash range is not excluded; a real crash of theirs is accepted when the
      products exist. Real baselines: 193 under Wine, 2203263403 on Windows.
      In a sandbox (`signal_as_exit_code`) the 129..192 rule is applied first, so
      there such a tool's hash landing in 129..192 is judged a failure.
    - Under Wine the status has 8 bits: no crash status is ever visible.
    - A Windows TerminateProcess shows as 1, a breakpoint as 0x80000003: both
      pass as the program's own code."""
    if exit_code <= 0 or exit_code in (126, 127):
        return False
    if signal_as_exit_code and 129 <= exit_code <= 192:
        return False
    return exit_code < _NTSTATUS_ERROR or bool(getattr(spec, "exit_code_is_hash", False))


_NTSTATUS_ERROR = 0xC0000000


def _note(spec: Any, exit_code: int, signal_as_exit_code: bool) -> str:
    from .failure_words import exit_note
    if signal_as_exit_code and 129 <= exit_code <= 192:
        return f"被信号 {exit_code - 128} 终止（退出码 128+n）"
    return exit_note(exit_code, nt_crash=not getattr(spec, "exit_code_is_hash", False))


def judge(spec: Any, exit_code: int, claimed: tuple[str, ...],
          output_root: str | Path, *, stale: tuple[str, ...] = (),
          interrupted: tuple[int, int] | None = None,
          signal_as_exit_code: bool = False) -> Judgement:
    """completed / failed from the exit code and the required outputs alone.

    `claimed` are this run's products (`claim(...).fresh`); `stale` what an earlier
    run left, used only to explain a miss. `interrupted` is ``(step, of)`` when a
    program step other than the last one exited non-zero: the plan stopped
    there, and a non-zero exit is accepted only from the last step.
    """
    if interrupted is not None and exit_code != 0:
        k, n = interrupted
        note = _note(spec, exit_code, signal_as_exit_code)
        return Judgement(
            "failed", "NON_ZERO_EXIT",
            f"{spec.name} step {k} of {n} failed with exit code {exit_code}"
            + (f" ({note})" if note else "") + "; the remaining steps did not run")
    if exit_code is None:
        # The process layer could not say how it ended: no verdict of "completed"
        # can rest on that, whatever the directory holds (recovery's LOST wording).
        return Judgement("failed", "LOST",
                         f"{spec.name} failed: its exit status is unknown (the process layer "
                         "could not report how it ended)")
    if exit_code != 0 and not (getattr(spec, "accept_nonzero_exit_if_output_valid", False)
                               and _ordinary_nonzero(spec, exit_code, signal_as_exit_code)):
        note = _note(spec, exit_code, signal_as_exit_code)
        return Judgement("failed", "NON_ZERO_EXIT",
                         f"{spec.name} failed with exit code {exit_code}"
                         + (f" ({note})" if note else ""))
    missing, empty = required_problems(spec, claimed, output_root)
    if missing or empty:
        parts = []
        if missing:
            parts.append(f"{spec.name} is missing required outputs: " + ", ".join(missing)
                         + _earlier_run_note(missing, stale, output_root))
        if empty:
            parts.append(f"{spec.name} wrote required outputs with no content (0 bytes): "
                         + ", ".join(empty))
        if exit_code != 0:
            note = _note(spec, exit_code, signal_as_exit_code)
            parts.append(f"{spec.name} exited with code {exit_code}" + (f" ({note})" if note else ""))
        return Judgement("failed", "OUTPUT_VALIDATION_FAILED", "; ".join(parts))
    warnings: list[str] = []
    if exit_code != 0:
        warnings.append(
            f"{spec.name} exited with code {exit_code} but produced usable outputs; "
            "treating as completed-with-warning. Check log_tail for the underlying message.")
    # Do not warn on declared non-required outputs that were not produced: optional
    # products mostly depend on parameters (per-experiment tables, exports, layouts);
    # listing them every run adds noise and hides real warnings. What was produced is
    # already clear from the claimed list and result facts (only required outputs gate success).
    return Judgement("completed", warnings=tuple(warnings))


# Failures that come from the runtime a tool runs on, not from its inputs or
# parameters, with what the log shows and what to do instead. Without the note
# the agent reads only "exit code 3" and retries with other parameters. A tool's
# own runtime failures are declared in its meta.yml (`exit.known_failures`);
# these hold for any tool.
_ANY_TOOL_FAILURES: tuple[tuple[re.Pattern[str], str], ...] = (
    # A rename or move refused because another program holds the file for a
    # moment. One line must carry both the rename/move word and the refusal, in
    # either order: a refusal to read an input carries no such word and is not this.
    (re.compile(
         r"(?im)^(?=.*(?:renam|\bmov(?:e|ed|ing)\b|重命名|移动))"
         r"(?=.*(?:permission denied|access is denied|拒绝访问|访问被拒绝|being used by another process"
         r"|另一个程序正在使用))"),
     "文件被其他程序临时占用（常见于杀毒软件扫描或同步盘），工具在重命名或移动文件时被拒绝。"
     "这不是数据或参数问题，可以重新运行该步骤；若频繁出现，请把工作区目录加入杀毒软件的排除项。"),
    (re.compile(r"(?i)\[WinError (?:5|32)\][^\n]*'[^'\n]*'\s*->\s*'"),
     "文件被其他程序临时占用（常见于杀毒软件扫描或同步盘），工具在重命名或移动文件时被拒绝。"
     "这不是数据或参数问题，可以重新运行该步骤；若频繁出现，请把工作区目录加入杀毒软件的排除项。"),
)


def known_runtime_failure(spec: Any, log_text: str | None) -> str | None:
    """A note for a failure known to come from the tool's runtime, if any: the tool's own
    declared ones first, then those of any tool."""
    if not log_text:
        return None
    own = tuple((re.compile(k.pattern), k.note) for k in getattr(spec, "known_failures", ()))
    for pattern, note in own + _ANY_TOOL_FAILURES:
        if pattern.search(log_text):
            return note
    return None

