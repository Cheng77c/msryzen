"""A conversation's name (design tab-session-naming-a §4): generate, clean, store.

Stored in the LangGraph thread's own metadata — ``title``, ``title_by`` (``model`` | ``user`` | ``fallback``),
``title_at`` and ``title_tries`` (automatic attempts so far). The backend process IS the
LangGraph server, so the in-process client writes it (the same route ``run_wake`` uses to start
runs, and the sidebar already receives ``metadata`` with every thread it lists, so no extra
batch read is needed). Nothing here writes to the message list.
"""
from __future__ import annotations

import asyncio
import logging
import threading
import weakref
from contextlib import asynccontextmanager
import re
import unicodedata
from datetime import datetime, timezone
from typing import Any

_log = logging.getLogger(__name__)

BY_MODEL = "model"
BY_USER = "user"
BY_FALLBACK = "fallback"
#: Automatic attempts per conversation (a failed or rejected output counts).
MAX_TRIES = 2
#: Shortest first message (visible characters) worth naming.
MIN_CHARS = 8
USER_INPUT_CHARS = 2000
REPLY_CHARS = 300
#: Display width of a generated title; a CJK character counts 2.
WIDTH_MAX = 40
USER_TITLE_MAX = 80

#: Same prefixes as ``api/thread_digest.py`` (and the frontend's HIDDEN_MS_UPLOAD_TEXT_PREFIXES).
HIDDEN_UPLOAD_PREFIXES = (
    "I've uploaded a file to the server.\nFilename:",
    "Uploaded mass spectrometry file available on the server:\nFilename:",
    "Uploaded mass spectrometry file available on the server.\nFilename:",
)

TITLE_INSTRUCTION = (
    "Write a title for a conversation, from the user's first message (and the start of the "
    "assistant's reply, if given).\n"
    "- Output the title only: one line, a noun phrase naming the subject of the work and its goal.\n"
    "- Write it in the same language as the user's message.\n"
    "- At most 20 characters if that language is Chinese, Japanese or Korean; otherwise at most "
    "50 characters.\n"
    "- No quotation marks, no final punctuation, no emoji, no filler such as \"about\", "
    "\"help me\" or \"analyze\".\n"
    "- Do not include file names or paths.\n"
    "Examples: \"蛋白修饰谱分析与结果汇总\"; "
    "\"Protein modification search and quality review\"."
)

_GREETING = re.compile(
    r"^(hello|hi|hey|helloworld|thanks|thankyou|thx|goodmorning|goodafternoon|goodevening|"
    r"test|testing|ok|okay|你好|您好|你好啊|嗨|哈喽|在吗|谢谢|多谢|早上好|晚上好|早安|晚安|测试|测试一下)+$")
_QUOTES = "\"'`“”‘’「」『』《》«»"


def visible_text(content: Any) -> str:
    """The user-visible words of a message body: text blocks joined by a space, the hidden
    upload prompts dropped (``getContentString`` of the frontend)."""
    if isinstance(content, str):
        return "" if content.startswith(HIDDEN_UPLOAD_PREFIXES) else content
    if not isinstance(content, list):
        return ""
    return " ".join(
        c["text"] for c in content
        if isinstance(c, dict) and c.get("type") == "text" and isinstance(c.get("text"), str)
        and not c["text"].startswith(HIDDEN_UPLOAD_PREFIXES))


def is_nameable(text: str) -> bool:
    """Long enough and not a greeting. Length and a short list only; no model."""
    text = text.strip()
    if len(text) < MIN_CHARS:
        return False
    bare = "".join(ch for ch in text.lower() if unicodedata.category(ch)[0] in "LN")
    return bool(bare) and _GREETING.match(bare) is None


def width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def _fit(text: str, limit: int) -> str:
    if width(text) <= limit:
        return text
    out, used = [], 0
    for ch in text:
        w = width(ch)
        if used + w > limit - 1:        # leave room for the ellipsis
            break
        out.append(ch)
        used += w
    return "".join(out).rstrip() + "…"


def _plain(s: str) -> str:
    """One line, no surrounding quotes, no final stop: the form a title is kept and compared in."""
    s = " ".join(s.split()).strip(_QUOTES + " ")
    return s.rstrip("。.!！").strip(_QUOTES + " ")


def clean_generated(raw: Any, first_line: str = "") -> str | None:
    """A model's answer as a title, or ``None`` when it is empty or just the message's own
    first line again."""
    if not isinstance(raw, str):
        return None
    text = _plain(raw)
    if not text or text == _plain(first_line):
        return None
    return _fit(text, WIDTH_MAX)


def clean_user_title(raw: str) -> str | None:
    """A name the user typed: control characters out (a line break becomes a space), cut to
    ``USER_TITLE_MAX`` characters. ``None`` when nothing but blanks is left."""
    text = "".join(" " if ch in "\t\n\r" else ch for ch in raw
                   if ch in "\t\n\r" or unicodedata.category(ch) not in ("Cc", "Cf", "Cs"))
    text = " ".join(text.split())
    return text[:USER_TITLE_MAX].rstrip() or None


def build_input(user_text: str, reply_text: str = "") -> str:
    parts = [f"User's first message:\n{user_text.strip()[:USER_INPUT_CHARS]}"]
    if reply_text.strip():
        parts.append(f"Start of the assistant's reply:\n{reply_text.strip()[:REPLY_CHARS]}")
    return "\n\n".join(parts)


# ── storage: the LangGraph thread's metadata ────────────────────────────────


def _client() -> Any:
    from topdown_agent.agent import run_wake
    return run_wake._client()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _view(meta: Any) -> dict:
    meta = meta if isinstance(meta, dict) else {}
    tries = meta.get("title_tries")
    return {"title": meta.get("title") if isinstance(meta.get("title"), str) else "",
            "title_by": meta.get("title_by") if meta.get("title_by") in (BY_MODEL, BY_USER, BY_FALLBACK) else "",
            "title_at": meta.get("title_at") if isinstance(meta.get("title_at"), str) else "",
            "title_tries": tries if isinstance(tries, int) and tries >= 0 else 0}


async def read(thread_id: str) -> dict | None:
    """The stored name fields of a conversation, or ``None`` when they cannot be read
    (no LangGraph server here, no such thread)."""
    try:
        rows = await _client().threads.search(ids=[thread_id], limit=1, select=["metadata"])
    except Exception as exc:  # noqa: BLE001 - a missing name must never break a caller
        _log.debug("thread title read failed for %s: %s", thread_id, exc)
        return None
    return _view(rows[0].get("metadata")) if rows else None


# Serialize title writes within the server process, including calls from different event loops.
_title_locks: weakref.WeakValueDictionary[str, Any] = weakref.WeakValueDictionary()
_title_locks_guard = threading.Lock()


@asynccontextmanager
async def _serialized(thread_id: str):
    with _title_locks_guard:
        lock = _title_locks.get(thread_id)
        if lock is None:
            lock = threading.Lock()
            _title_locks[thread_id] = lock
    if not lock.acquire(blocking=False):
        pending = asyncio.get_running_loop().run_in_executor(None, lock.acquire)
        try:
            await asyncio.shield(pending)
        except BaseException:
            # A cancelled waiter must release the lock if its acquisition completes later.
            pending.add_done_callback(lambda result: lock.release() if not result.cancelled() and result.exception() is None else None)
            raise
    try:
        yield
    finally:
        lock.release()


async def _write(thread_id: str, title: str, title_by: str, tries: int | None) -> None:
    meta: dict[str, Any] = {"title": title, "title_by": title_by, "title_at": _now()}
    if tries is not None:
        meta["title_tries"] = tries
    await _client().threads.update(thread_id, metadata=meta, return_minimal=True)


async def write(thread_id: str, *, title: str, title_by: str, tries: int | None = None) -> None:
    """Merge a user-requested name into the thread's metadata."""
    async with _serialized(thread_id):
        await _write(thread_id, title, title_by, tries)


async def write_automatic(thread_id: str, *, title: str, title_by: str, tries: int | None = None) -> bool:
    """Keep a user's or an existing model name when saving an automatic title."""
    async with _serialized(thread_id):
        current = await read(thread_id)
        if current is None or current["title_by"] in (BY_USER, BY_MODEL):
            return False
        if (title_by == BY_FALLBACK and current["title_by"] == BY_FALLBACK
                and current["title"] == title and tries is None):
            return True
        await _write(thread_id, title, title_by, tries)
        return True


async def note_try(thread_id: str, tries: int) -> None:
    """Record an automatic attempt that produced no name."""
    async with _serialized(thread_id):
        await _client().threads.update(thread_id, metadata={"title_tries": tries}, return_minimal=True)


def fallback_title(user_text: str) -> str:
    """The first visible line, cut with the thread digest's 60 UTF-16-unit rule."""
    line = user_text.strip().split("\n", 1)[0]
    return line.encode("utf-16-le", errors="surrogatepass")[:120].decode("utf-16-le", errors="ignore")


# ── generation ──────────────────────────────────────────────────────────────


def _text_of(message: Any) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b["text"] if isinstance(b, dict) and isinstance(b.get("text"), str)
                         else b if isinstance(b, str) else "" for b in content)
    return ""


async def generate(bg_model: Any, user_text: str, reply_text: str = "") -> str | None:
    """One call of the auxiliary model; the cleaned title, or ``None`` when its answer is empty
    or only repeats the message. Model errors propagate (the caller counts the attempt)."""
    from langchain_core.messages import HumanMessage

    resp = await bg_model.ainvoke(
        [HumanMessage(content=f"{TITLE_INSTRUCTION}\n\n{build_input(user_text, reply_text)}")])
    first_line = next((ln.strip() for ln in user_text.splitlines() if ln.strip()), "")
    return clean_generated(_text_of(resp), first_line)
