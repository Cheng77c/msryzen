"""Parser and classifier for Nesvilab upgrade_download.php verification responses."""
from __future__ import annotations

import re
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Literal

_WS_RE = re.compile(r"\s+")
_CTRL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_PHP_ERROR_RE = re.compile(
    r"\b(?:fatal|parse)\s+error\b|\bwarning\s*:|\bnotice\s*:|\buncaught\s+\w*exception\b",
    re.IGNORECASE,
)
_PHP_FATAL_RE = re.compile(
    r"\b(?:fatal|parse)\s+error\b|\buncaught\s+\w*exception\b|\b(?:warning|notice)\s*:[^\n]{0,160}\bon\s+line\s+\d+\b",
    re.IGNORECASE,
)
_VOID_TAGS = frozenset({
    "area", "base", "br", "col", "embed", "hr", "img",
    "input", "link", "meta", "param", "source", "track", "wbr",
})
_SPACE_TAGS = frozenset({"br", "hr", "p", "div", "li", "tr", "td", "th", "h1", "h2", "h3", "h4", "h5", "h6"})
_RAW_SKIP_TAGS = frozenset({"script", "style"})
_DANGER_CLASSES = frozenset({"alert-danger", "alert-error", "alert-warning"})
_SUCCESS_CLASSES = frozenset({"alert-success"})
_BODY_ERROR_MARKERS = (
    "please enter",
    "please agree",
    "invalid email",
    "cannot be blank",
    "error:",
    "expired",
    "not found",
    "bad gateway",
    "service unavailable",
    "gateway timeout",
    "internal server error",
    "too many requests",
    "unauthorized",
    "access denied",
    "forbidden",
    "bad request",
)
_TITLE_ERROR_MARKERS = (
    "400",
    "401",
    "403",
    "404",
    "429",
    "500",
    "502",
    "503",
    "504",
    "not found",
    "bad gateway",
    "service unavailable",
    "gateway timeout",
    "internal server error",
    "too many requests",
    "unauthorized",
    "access denied",
    "forbidden",
    "bad request",
    "just a moment",
    "attention required",
)
_MAX_MESSAGE_CHARS = 500
_DEFAULT_REJECT_MESSAGE = "Server returned an error alert."
_EMPTY_BODY_MESSAGE = "Server returned an empty verification response."
_TRUNCATED_HTML_MESSAGE = "Server returned an incomplete HTML response."
_UNPROCESSED_FORM_MESSAGE = "Server returned an HTML form instead of a verification confirmation."


@dataclass(frozen=True)
class ParsedNesvilabHtml:
    """Extracted structure from a Nesvilab upgrade_download.php HTTP 200 body."""

    title: str
    visible_text: str
    has_danger_alert: bool
    danger_messages: tuple[str, ...]
    success_messages: tuple[str, ...]
    has_form: bool
    truncated_in_skipped: bool


@dataclass(frozen=True)
class VerificationResponseClassification:
    """Classification of a Nesvilab upgrade_download.php HTTP 200 body."""

    status: Literal["ok", "institutional_email", "rejected"]
    message: str


def _collapse_ws(parts: list[str]) -> str:
    cleaned = _CTRL_CHAR_RE.sub("", "".join(parts))
    return _WS_RE.sub(" ", cleaned).strip()


def _alert_kind_from_attrs(attrs: list[tuple[str, str | None]]) -> Literal["danger", "success"] | None:
    tokens: set[str] = set()
    for key, value in attrs:
        if key.lower() == "class" and value:
            tokens.update(tok.lower() for tok in value.split())
    if tokens & _DANGER_CLASSES:
        return "danger"
    if tokens & _SUCCESS_CLASSES:
        return "success"
    return None


class _NesvilabHtmlParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._in_head = False
        self._in_title = False
        self._raw_skip_tag: str | None = None
        self._alert_kind: Literal["danger", "success"] | None = None
        self._alert_stack: list[str] = []
        self._title_parts: list[str] = []
        self._visible_parts: list[str] = []
        self._current_alert: list[str] = []
        self._danger_messages: list[str] = []
        self._success_messages: list[str] = []
        self._has_danger_alert = False
        self._has_form = False

    def _is_skipping(self) -> bool:
        return self._in_head or self._in_title or self._raw_skip_tag is not None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        low = tag.lower()
        if self._handle_structure_start(low):
            return
        if self._is_skipping():
            return
        if low == "form":
            self._has_form = True
        if low in _SPACE_TAGS:
            self._append_visible(" ")
        self._track_alert_start(low, attrs)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        low = tag.lower()
        if self._is_skipping():
            return
        if low in _SPACE_TAGS:
            self._append_visible(" ")
        if _alert_kind_from_attrs(attrs) == "danger":
            self._has_danger_alert = True

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if self._handle_structure_end(low):
            return
        if self._is_skipping() or low in _VOID_TAGS:
            return
        if low in _SPACE_TAGS:
            self._append_visible(" ")
        self._track_alert_end(low)

    def handle_data(self, data: str) -> None:
        if self._raw_skip_tag is not None:
            return
        if self._in_title:
            self._title_parts.append(data)
            return
        if self._is_skipping():
            return
        self._append_visible(data)

    def _handle_structure_start(self, low: str) -> bool:
        if self._raw_skip_tag is not None:
            return True
        if low in _RAW_SKIP_TAGS:
            self._raw_skip_tag = low
            return True
        if low == "head":
            self._in_head = True
            return True
        if low == "body":
            self._in_head = False
            self._in_title = False
            return True
        if low == "title":
            self._in_title = True
            return True
        return False

    def _handle_structure_end(self, low: str) -> bool:
        if self._raw_skip_tag is not None:
            if low == self._raw_skip_tag:
                self._raw_skip_tag = None
            return True
        if low == "head":
            self._in_head = False
            self._in_title = False
            return True
        if low == "title":
            self._in_title = False
            return True
        return False

    def _track_alert_start(self, low: str, attrs: list[tuple[str, str | None]]) -> None:
        kind = _alert_kind_from_attrs(attrs)
        if kind == "danger":
            self._has_danger_alert = True
        if self._alert_kind is not None:
            if low in _VOID_TAGS:
                return
            if low == "p" and self._alert_stack and self._alert_stack[-1] == "p":
                return
            self._alert_stack.append(low)
            return
        if kind is not None and low not in _VOID_TAGS:
            self._alert_kind = kind
            self._alert_stack = [low]

    def _track_alert_end(self, low: str) -> None:
        if self._alert_kind is None:
            return
        for idx in range(len(self._alert_stack) - 1, -1, -1):
            if self._alert_stack[idx] == low:
                del self._alert_stack[idx:]
                break
        if not self._alert_stack:
            self._flush_alert()

    def _append_visible(self, text: str) -> None:
        self._visible_parts.append(text)
        if self._alert_kind is not None:
            self._current_alert.append(text)

    def _flush_alert(self) -> None:
        msg = _collapse_ws(self._current_alert)
        if msg and self._alert_kind == "danger":
            self._danger_messages.append(msg)
        elif msg and self._alert_kind == "success":
            self._success_messages.append(msg)
        self._current_alert.clear()
        self._alert_kind = None
        self._alert_stack.clear()

    def finalize(self) -> ParsedNesvilabHtml:
        self._flush_alert()
        return ParsedNesvilabHtml(
            title=_collapse_ws(self._title_parts),
            visible_text=_collapse_ws(self._visible_parts),
            has_danger_alert=self._has_danger_alert,
            danger_messages=tuple(self._danger_messages),
            success_messages=tuple(self._success_messages),
            has_form=self._has_form,
            truncated_in_skipped=self._is_skipping(),
        )


def parse_nesvilab_html(body_text: str) -> ParsedNesvilabHtml:
    """Extract visible text, title, and Bootstrap alerts from HTML or plain text."""
    parser = _NesvilabHtmlParser()
    parser.feed(body_text)
    parser.close()
    return parser.finalize()


def _is_error_title(title: str) -> bool:
    low = title.lower()
    if low == "error" or low.startswith("error:") or low.endswith(" error"):
        return True
    return any(marker in low for marker in _TITLE_ERROR_MARKERS)


def _has_body_error(visible: str) -> bool:
    low = visible.lower()
    if any(marker in low for marker in _BODY_ERROR_MARKERS):
        return True
    return _PHP_ERROR_RE.search(visible) is not None


def _classify_alert_response(parsed: ParsedNesvilabHtml) -> VerificationResponseClassification | None:
    if parsed.has_danger_alert:
        danger = " ".join(parsed.danger_messages)
        if "institutional email" in danger.lower():
            return VerificationResponseClassification("institutional_email", danger[:_MAX_MESSAGE_CHARS])
        detail = (danger or parsed.visible_text or _DEFAULT_REJECT_MESSAGE)[:_MAX_MESSAGE_CHARS]
        return VerificationResponseClassification("rejected", detail)
    if parsed.success_messages:
        if _PHP_FATAL_RE.search(parsed.visible_text):
            return VerificationResponseClassification("rejected", parsed.visible_text[:_MAX_MESSAGE_CHARS])
        detail = " ".join(parsed.success_messages)[:_MAX_MESSAGE_CHARS]
        return VerificationResponseClassification("ok", detail)
    return None


def classify_nesvilab_verification_body(body_text: str) -> VerificationResponseClassification:
    """Classify a Nesvilab upgrade_download.php HTTP 200 response fail-closed with clean text."""
    parsed = parse_nesvilab_html(body_text)
    if parsed.truncated_in_skipped:
        return VerificationResponseClassification("rejected", _TRUNCATED_HTML_MESSAGE)
    alert_result = _classify_alert_response(parsed)
    if alert_result is not None:
        return alert_result
    visible = parsed.visible_text
    if parsed.has_form:
        detail = (visible or parsed.title or _UNPROCESSED_FORM_MESSAGE)[:_MAX_MESSAGE_CHARS]
        return VerificationResponseClassification("rejected", detail)
    if not visible:
        detail = (parsed.title or _EMPTY_BODY_MESSAGE)[:_MAX_MESSAGE_CHARS]
        return VerificationResponseClassification("rejected", detail)
    if "institutional email" in visible.lower():
        return VerificationResponseClassification("institutional_email", visible[:_MAX_MESSAGE_CHARS])
    if _has_body_error(visible) or _is_error_title(parsed.title):
        return VerificationResponseClassification("rejected", visible[:_MAX_MESSAGE_CHARS])
    return VerificationResponseClassification("ok", visible[:_MAX_MESSAGE_CHARS])
