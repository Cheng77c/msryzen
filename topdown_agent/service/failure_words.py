"""What a failed tool said, in its own words.

A run that fails with "exit code 1" gives the agent nothing to act on while the
tool's log usually names the cause on one of its last lines. The words are
pulled out here and appended to the run's ``error_message`` after the verdict:

- from the sources the tool's spec declares (``ToolSpec.failure_sources``, glob
  patterns under the run's directory — MaxQuant writes its errors to
  ``combined/proc/*.error.txt``, not to the log), then
- from the tail of the log by general rules: Java's ``Exception in thread`` /
  ``Caused by`` and ``pkg.SomeException:`` lines, a Python Traceback's last line,
  lines opening with ``ERROR`` / ``FATAL`` / ``Error:``, Go's ``level=error``,
  ``panic:`` and a C++ ``what():``.

Nothing here decides success or failure: it only reads text for a run the
framework already judged failed. Sync (reads files): call through
``asyncio.to_thread``.
"""
from __future__ import annotations

from . import bounded_walk

import os
import re
from pathlib import Path
from typing import Any, Callable, Iterable

from . import tool_text

#: Marks where the tool's words begin in an ``error_message``; ``concise_error``
#: looks for it, so it is one constant.
MARKER = "工具原话: "

LINE_MAX = 240          # one quoted line
TOTAL_MAX = 700         # all of the quote
_LINES_MAX = 5          # distinct lines kept (the last ones: the cause is at the end)
_SOURCE_FILES_MAX = 3
_SOURCE_LINES_MAX = 3
_SOURCE_READ_BYTES = 8192

# A timestamp or a "[" may precede the level word: `YYYY-MM-DD 18:53:01,100 ERROR [main] …`,
# `YYYY-MM-DD 18:55:20 [ERROR] - …`.
_LEAD = r"^\W*(?:\d[\d\-:,.TZ/ ]*\s+)?\[?"
_RULES: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*Exception in thread\b"),
    re.compile(r"^\s*Caused by:"),
    # java.lang.IllegalArgumentException: …, System.IO.IOException: …, ValueError: …
    re.compile(r"^\s*(?:[\w$]+\.)*[\w$]*(?:Exception|Error)\b:"),
    re.compile(r"^\s*Exception (?:caught|while)\b"),
    re.compile(_LEAD + r"(?:ERROR|FATAL)\b"),
    re.compile(r"^\s*(?:Error|Fatal)\b\s*:"),
    re.compile(r"^\s*(?:error|fatal)\s*[:\-]"),
    re.compile(r"^\s*LOG ERROR\b"),
    re.compile(r"\berr:\w+:"),                              # Wine: 0150:err:seh:…
    re.compile(r"No such file or directory|: not found\b"),  # a shell wrapper's own report
    re.compile(r"\blevel=(?:error|fatal)\b"),
    re.compile(r"\bBad (?:istream|alloc|file|data|input)\b"),   # case-sensitive: not a path called .../bad/
    re.compile(r"^\s*panic:"),
    re.compile(r"^\s*what\(\):"),
)
# Words that make a line worth quoting beside the strict shapes above: a tool that
# fails with "exit code 1" usually says why in plain prose just before it (e.g.
# "There are corrupted files", "did not find any PeptideProphet results").
_WORDS = re.compile(
    r"\b(?:error|errors|fail|failed|failure|cannot|can't|unable|could not|couldn't|invalid|"
    r"corrupt\w*|no such|not found|did not|does not|do not exist|denied|no data|illegal|"
    r"unexpected|abort\w*|exception|fatal|panic|too long|not supported|out of memory)\b",
    re.IGNORECASE)

# Lines that look like failure words and are not (Wine prints this on every start).
_NOISE = re.compile(r"XDG_RUNTIME_DIR")
# A JVM that cannot get its memory says so in a few fixed lines (HotSpot's "There is
# insufficient memory for the Java Runtime Environment", "os::commit_memory(...) failed;
# error='<localized paging file message>'", "Native memory allocation (mmap) failed",
# or a java.lang.OutOfMemoryError).
# They lead the quote when present; the tool's other failure lines follow them, they are
# not dropped. A line that only mentions a JVM flag or a hint ("INFO: use
# -XX:+HeapDumpOnOutOfMemoryError for diagnostics") is no failure and does not count.
_MEMORY_FAILURE = re.compile(
    r"insufficient memory for the Java Runtime|paging file is too small|页面文件太小|"
    r"os::commit_memory\(.*\)\s*failed|Native memory allocation \(\w+\) failed|"
    r"java\.lang\.OutOfMemoryError|errno=1455\b", re.IGNORECASE)
_MEMORY_HINT = re.compile(r"-XX:|\buse -X|-Xmx|\bHeapDumpOnOutOfMemoryError\b|\bExitOnOutOfMemoryError\b", re.IGNORECASE)


def _is_memory_failure(line: str) -> bool:
    return bool(_MEMORY_FAILURE.search(line)) and not _MEMORY_HINT.search(line)


_TRACEBACK = re.compile(r"^\s*Traceback \(most recent call last\):")


# Credentials a tool may echo in its own failure line. The words go into error_message
# and the agent's summary, so they are masked on the way in. Rules, in order:
#  1. the password of a URL (`://user:PASS@host`);
#  2. an `Authorization:` header's value, and a `Bearer <16+ chars>` token;
#  3. names that are secrets by themselves (secret, password, passwd, pwd, api key,
#     access key, private key, license key) followed by `=` or `:` — any value;
#  4. `token` followed by `=` or `:` only when the value LOOKS like one (8+ characters
#     with a digit): "Unexpected token: '<'" is a parser message, not a credential;
#  5. command-line flags that carry one (`--license-key 1234`, `--password=x`);
#  6. well-known shapes: `sk-` with an upper-case letter and 20+ characters, or 32+ plain
#     letters/digits (DeepSeek, SiliconFlow; a sample name like `sk-mel-28_rep1` is not
#     one), Google `AIza…`, AWS `AKIA…`, GitHub `ghp_…`.
# Not masked on purpose: a bare `key=1234`, the word `Basic` outside an Authorization
# header, `AUTH_HUMAN: no`, a path that contains the word "token".
_VALUE = r"(\"[^\"]*\"|'[^']*'|[^\s,;&]+)"
_SECRET_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(://[^/\s:@]+:)[^@\s/]+@"), r"\1***@"),
    (re.compile(r"(?i)\b(Authorization\s*[:=]\s*)(?:(?:Bearer|Basic)\s+)?[^\s,;]+"), r"\1***"),
    (re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{16,}"), "Bearer ***"),
    (re.compile(r"(?i)\b([\w.-]*(?:secret|passw(?:or)?d|pwd|api[ _-]?key|apikey|access[_-]?key|"
                r"private[_-]?key|licen[sc]e[ _-]?key)[\w.-]*)(\s*[=:]\s*)" + _VALUE), r"\1\2***"),
    (re.compile(r"(?i)\b([\w.-]*token[\w.-]*)(\s*[=:]\s*)(?=[\"']?[A-Za-z0-9_\-+/=.]{8,})"
                r"(?=[^\s,;&]*\d)" + _VALUE), r"\1\2***"),
    (re.compile(r"(?i)(--?(?:licen[sc]e[-_]?key|password|passwd|token|secret|api[-_]?key|access[-_]?key)"
                r"(?:\s+|=))(?!-)\S+"), r"\1***"),
    (re.compile(r"\b(?:sk-(?:(?=[A-Za-z0-9_-]*[A-Z])[A-Za-z0-9_-]{20,}|[A-Za-z0-9]{32,})|AIza[0-9A-Za-z_-]{35}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{20,})"), "***"),
)


def redact(text: str) -> str:
    """`text` with the common shapes of a credential masked."""
    for pattern, repl in _SECRET_RULES:
        text = pattern.sub(repl, text)
    return text


def _clip(text: str, limit: int) -> str:
    text = " ".join(redact(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _traceback_last_lines(lines: list[str]) -> Iterable[int]:
    """Indexes of the last line of each Python Traceback block: the first
    non-indented line after the indented frames."""
    i = 0
    while i < len(lines):
        if _TRACEBACK.match(lines[i]):
            j = i + 1
            while j < len(lines) and (lines[j].startswith((" ", "\t")) or not lines[j].strip()):
                j += 1
            if j < len(lines):
                yield j
            i = j
        i += 1


def from_log(lines: Iterable[str]) -> list[str]:
    """The lines of a log that carry the tool's own failure words, in order."""
    seq = [ln.rstrip("\r\n") for ln in lines]
    hit = {i for i, ln in enumerate(seq) if ln.strip() and not _NOISE.search(ln)
           and (any(r.search(ln) for r in _RULES) or _WORDS.search(ln)
                or _is_memory_failure(ln))}
    hit.update(_traceback_last_lines(seq))
    # Each distinct line once, the last time it was said: a warning repeated per
    # charge state ("... failed for charge (5+)", "(6+)") is one line, and the
    # cause is nearer the end than the start.
    last: dict[str, int] = {}
    for i in sorted(hit):
        text = _clip(seq[i], LINE_MAX)
        if text:
            last[re.sub(r"\d+", "#", text)] = i
    return [_clip(seq[i], LINE_MAX) for i in sorted(last.values())]


def from_sources(patterns: Iterable[str], output_root: str | Path,
                 fresh: Callable[[str], bool] | None = None, *,
                 workspace_root: str | Path | None = None) -> list[str]:
    """The first lines of the files a spec names as where its tool reports failure.
    With `fresh`, only files this run wrote: a reused directory keeps an earlier
    run's error file, which is not why this run failed."""
    from . import beneath_io, toolsandbox_mounts

    root = Path(output_root)
    if toolsandbox_mounts.is_link_or_junction(str(root)):
        return []
    policy = toolsandbox_mounts.build_host_policy(workspace_root, output_root=root)
    found: list[str] = []
    files: list[Path] = []
    for pattern in patterns:
        try:
            files += sorted(p for p in bounded_walk.glob(root, pattern) if p.is_file())
        except (OSError, ValueError, beneath_io.BeneathPathError):
            continue
    if fresh is not None:
        files = [p for p in files if fresh(str(p))]
    for path in files[:_SOURCE_FILES_MAX]:
        try:
            fd = toolsandbox_mounts.open_host_output_read(path, output_root=root, policy=policy)
            with os.fdopen(fd, "rb") as fh:
                raw = fh.read(_SOURCE_READ_BYTES + 1)
            chunk = tool_text.decode_line(raw[:_SOURCE_READ_BYTES], "utf-8", "replace",
                                          truncated=len(raw) > _SOURCE_READ_BYTES)
        except (toolsandbox_mounts.ProgramLocationRefused, OSError):
            continue
        lines = [ln for ln in chunk.splitlines() if ln.strip()]
        # MaxQuant's `*.error.txt` is `key<TAB>value` lines (id, start, title, description,
        # error, ...): what went wrong is the `error` value, not the header before it.
        said = [ln.split("\t", 1)[1] for ln in lines
                if ln.lower().startswith("error\t") and "\t" in ln]
        body = said[:_SOURCE_LINES_MAX] or lines[:_SOURCE_LINES_MAX]
        if body:
            rel = os.path.relpath(path, root)
            found.append(f"[{rel}] " + _clip(" / ".join(body), LINE_MAX))
    return found


def tool_words(spec: Any, output_root: str | Path, log_lines: Iterable[str],
               fresh: Callable[[str], bool] | None = None, *,
               workspace_root: str | Path | None = None) -> str:
    """The quote for a failed run: declared sources first, then the log's words.
    Empty when the tool said nothing recognisable. At most ``TOTAL_MAX`` characters."""
    parts = from_sources(
        getattr(spec, "failure_sources", ()) or (), output_root, fresh, workspace_root=workspace_root,
    )
    noise = [re.compile(r) for r in getattr(spec, "log_noise", ())]
    if noise:
        # The tool's own declared noise only: the log is not touched, and another tool
        # saying the same is a real failure.
        log_lines = [ln for ln in log_lines if not any(r.match(ln) for r in noise)]
    said = from_log(log_lines)
    memory = [ln for ln in said if _is_memory_failure(ln)]
    rest = [ln for ln in said if ln not in memory]
    kept = memory[-3:]
    parts += kept + rest[-(_LINES_MAX - len(kept)):]
    seen: list[str] = []
    for p in parts:
        if p not in seen:
            seen.append(p)
    return _clip(" / ".join(seen), TOTAL_MAX) if seen else ""


def append_words(message: str, words: str) -> str:
    """``message`` with the quote after it, once."""
    if not words or MARKER in message:
        return message
    return f"{message} | {MARKER}{words}"


def words_in(message: str | None, limit: int = TOTAL_MAX) -> str:
    """The quote an ``error_message`` carries, or ''."""
    if not message or MARKER not in message:
        return ""
    return message.split(MARKER, 1)[1].strip()[:limit]


# ── Signals ──────────────────────────────────────────────────────────────────
# A negative exit code is the signal that ended the process (the supervisor
# reports the raw wait status, never 128+n). Wording only: it changes no verdict.

_SIGNAL_NOTES = {
    -9: "被系统或用户终止（可能内存不足）",
    -15: "被终止",
    -6: "异常中止",
}
# What prlimit and a shell say when the program never ran: the exit code is theirs.
_START_NOTES = {
    127: "程序缺失（找不到该程序）",
    126: "启动失败（程序无法执行）",
}


# Windows crash statuses (NTSTATUS) a process can exit with.
_NT_NOTES = {
    0xC0000005: "访问冲突",
    0xC00000FD: "栈溢出",
    0xC0000409: "栈缓冲区溢出（快速失败）",
    0xC0000094: "整数除零",
    0xC000001D: "非法指令",
    0xC0000374: "堆损坏",
    0xC0000142: "DLL 初始化失败",
    0xC0000135: "找不到 DLL",
    0xC000013A: "被 Ctrl+C 终止",
}


def exit_note(exit_code: int | None, *, nt_crash: bool = True) -> str:
    """What an exit code means in words, or '' for an ordinary one."""
    if exit_code is None:
        return ""
    if nt_crash and exit_code >= 0xC0000000:
        return f"0x{exit_code:08X} " + _NT_NOTES.get(exit_code, "Windows 崩溃状态")
    if exit_code >= 0:
        return _START_NOTES.get(exit_code, "")
    return _SIGNAL_NOTES.get(exit_code, f"被信号 {-exit_code} 终止")


def spawn_failure_note(exc: BaseException) -> str:
    """Why a process never started: the program is missing, or it could not be started."""
    cause = exc.__cause__ if isinstance(exc.__cause__, OSError) else exc
    if isinstance(cause, FileNotFoundError):
        return f"程序缺失：{exc}"
    return f"启动失败：{exc}"
