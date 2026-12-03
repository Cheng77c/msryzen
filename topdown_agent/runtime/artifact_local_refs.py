"""Linear-time, bounded registration-time notice for relative local asset references.

Scans only the text of newly registered/edited HTML or Markdown reports without
opening, reading, or serving any referenced target files on disk.
"""

from __future__ import annotations

import html
import re
from pathlib import Path

ASSET_SCAN_MAX_BYTES = 2 * 1024 * 1024
ASSET_SCAN_MAX_REFS = 64
ASSET_NOTICE_LIST_LIMIT = 5
ASSET_NOTICE_MAX_REF_LEN = 120

_MAX_URL_TOKEN_LEN = 2048

_REPORT_KINDS = frozenset({"html", "markdown"})

_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
_REF_DEF_RE = re.compile(
    r"^[ ]{0,3}\[([^\[\]\n]{1,200})\]:[ \t]*(?:<([^\s>\n]{1,1024})>|([^\s\n]{1,1024}))"
)
_LIST_ITEM_PREFIX_RE = re.compile(r"^(?:[-*+]|\d{1,9}[.)])(?:[ \t]+|$)")
_FENCE_LINE_RE = re.compile(r"^(`{3,}|~{3,})(.*)$")
_BACKTICK_RUN_RE = re.compile(r"`+")
_MD_INTEREST_RE = re.compile(r"[\\!\[\]]")

_HTML_EMBED_ATTRS: dict[str, tuple[str, ...]] = {
    "img": ("src", "srcset"),
    "source": ("src", "srcset"),
    "video": ("src", "poster"),
    "audio": ("src",),
    "track": ("src",),
    "script": ("src",),
    "link": ("href",),
    "embed": ("src",),
    "object": ("data",),
    "iframe": ("src",),
    "image": ("href", "xlink:href"),
    "use": ("href", "xlink:href"),
}

_NON_EMBED_ASSET_EXTS = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".svg",
        ".bmp",
        ".ico",
        ".tif",
        ".tiff",
        ".avif",
        ".apng",
    }
)


def _normalize_candidate(raw: str) -> str:
    val = raw.strip()
    if len(val) >= 2 and val.startswith("<") and val.endswith(">"):
        val = val[1:-1].strip()
    return val


def _core_asset_path(ref: str) -> str:
    return ref.split("#", 1)[0].split("?", 1)[0]


def _is_relative_local_asset(raw: str, *, embed: bool) -> str | None:
    ref = _normalize_candidate(raw)
    if not ref:
        return None
    if ref.startswith("#") or ref.startswith("//") or ref.startswith("/"):
        return None
    if _SCHEME_RE.match(ref):
        return None
    if not embed:
        core = _core_asset_path(ref).lower()
        dot = core.rfind(".")
        if dot == -1 or core[dot:] not in _NON_EMBED_ASSET_EXTS:
            return None
    return ref


_MAX_PENDING_DIRECT = ASSET_SCAN_MAX_REFS * 2 + 2
_MAX_PENDING_UNRESOLVED = 4096
_EVT_DIRECT = 0
_EVT_REF = 1


class _RefCollector:
    def __init__(self, limit: int = ASSET_SCAN_MAX_REFS) -> None:
        self.limit = limit
        self.refs: list[str] = []
        self._seen: set[str] = set()
        self.overflow = False

    @property
    def done(self) -> bool:
        return self.overflow

    def add_valid(self, ref: str) -> None:
        if ref in self._seen:
            return
        if len(self.refs) >= self.limit:
            self.overflow = True
            return
        self._seen.add(ref)
        self.refs.append(ref)

    def add(self, raw: str, *, embed: bool) -> None:
        ref = _is_relative_local_asset(raw, embed=embed)
        if ref is not None:
            self.add_valid(ref)


class _HybridCollector:
    """Collect Markdown/HTML refs in one pass while handling forward ref-defs."""

    def __init__(self) -> None:
        self.collector = _RefCollector()
        self.ref_defs: dict[str, str] = {}
        self.has_unresolved_ref = False
        self.pending_events: list[tuple[int, str, int, int]] = []
        self._pending_direct_seen: set[str] = set()
        self._unresolved_count = 0
        self.fallthrough_end = -1

    @property
    def done(self) -> bool:
        return self.collector.overflow and not self.has_unresolved_ref

    def add_ref_def(self, key: str, target: str) -> None:
        if key and key not in self.ref_defs:
            self.ref_defs[key] = target

    def add(self, raw: str, *, embed: bool, close_pos: int = -1) -> None:
        ref = _is_relative_local_asset(raw, embed=embed)
        if ref is None:
            return
        if not self.has_unresolved_ref:
            self.collector.add_valid(ref)
            return
        if ref in self.collector._seen:
            return
        if close_pos >= 0 and close_pos < self.fallthrough_end:
            self.pending_events.append((_EVT_DIRECT, ref, close_pos, 0))
            return
        if ref in self._pending_direct_seen:
            return
        if len(self._pending_direct_seen) < _MAX_PENDING_DIRECT:
            self._pending_direct_seen.add(ref)
            self.pending_events.append((_EVT_DIRECT, ref, close_pos, 0))

    def add_image_ref(self, key: str, close_pos: int, span_end: int) -> None:
        if key in self.ref_defs:
            self.add(self.ref_defs[key], embed=True, close_pos=close_pos)
            return
        self.has_unresolved_ref = True
        if self._unresolved_count < _MAX_PENDING_UNRESOLVED:
            self._unresolved_count += 1
            self.pending_events.append((_EVT_REF, key, close_pos, span_end))

    def finalize(self) -> tuple[list[str], bool]:
        if not self.has_unresolved_ref or not self.pending_events:
            return self.collector.refs, self.collector.overflow
        skip_until = -1
        for kind, val, close_pos, span_end in self.pending_events:
            if close_pos >= 0 and close_pos < skip_until:
                continue
            if kind == _EVT_DIRECT:
                self.collector.add_valid(val)
            else:
                target = self.ref_defs.get(val)
                if target is not None:
                    self.collector.add(target, embed=True)
                    if span_end > skip_until:
                        skip_until = span_end
            if self.collector.overflow:
                break
        return self.collector.refs, self.collector.overflow


def _leading_cols(line: str) -> tuple[int, int]:
    """Return (expanded_column_width, char_index) of leading spaces/tabs."""
    cols = 0
    idx = 0
    n = len(line)
    while idx < n:
        ch = line[idx]
        if ch == " ":
            cols += 1
            idx += 1
        elif ch == "\t":
            cols += 4 - (cols % 4)
            idx += 1
        else:
            break
    return cols, idx


def _strip_blockquote_and_list(line: str) -> tuple[int, str, bool]:
    """Return (lead_cols, remainder, has_list_marker) in O(len(line))."""
    cols, idx = _leading_cols(line)
    rest = line[idx:]
    while rest.startswith(">"):
        rest = rest[1:]
        if rest.startswith(" "):
            rest = rest[1:]
        c2, i2 = _leading_cols(rest)
        cols = c2
        rest = rest[i2:]
    has_list = False
    while True:
        m = _LIST_ITEM_PREFIX_RE.match(rest)
        if not m:
            break
        has_list = True
        rest = rest[m.end() :]
        _, i3 = _leading_cols(rest)
        rest = rest[i3:]
    return cols, rest, has_list


def _mask_markdown_code(text: str) -> str:
    """Replace fenced, list-fenced, indented, and inline code with spaces in O(N)."""
    lines = text.splitlines(keepends=True)
    out_lines: list[str] = []
    fence_char: str | None = None
    fence_len = 0
    in_indented = False
    prev_blank = True

    for raw_line in lines:
        nl = ""
        body = raw_line
        if body.endswith("\r\n"):
            nl = "\r\n"
            body = body[:-2]
        elif body.endswith("\n") or body.endswith("\r"):
            nl = body[-1]
            body = body[:-1]

        if not body.strip(" \t"):
            out_lines.append((" " * len(body)) + nl)
            prev_blank = True
            continue

        lead_cols, rest, has_list = _strip_blockquote_and_list(body)
        if fence_char is not None:
            fm = _FENCE_LINE_RE.match(rest)
            if (
                fm
                and fm.group(1)[0] == fence_char
                and len(fm.group(1)) >= fence_len
                and not fm.group(2).strip(" \t")
            ):
                fence_char = None
                fence_len = 0
            out_lines.append((" " * len(body)) + nl)
            prev_blank = False
            continue

        in_indented_start = (
            lead_cols >= 4
            and not has_list
            and (prev_blank or in_indented)
        )
        if in_indented_start:
            in_indented = True
            out_lines.append((" " * len(body)) + nl)
            prev_blank = False
            continue

        in_indented = False
        prev_blank = False

        if lead_cols < 4 or has_list:
            fm = _FENCE_LINE_RE.match(rest)
            if fm:
                tok, info = fm.group(1), fm.group(2)
                if tok[0] == "~" or "`" not in info:
                    fence_char = tok[0]
                    fence_len = len(tok)
                    out_lines.append((" " * len(body)) + nl)
                    continue

        out_lines.append(body + nl)

    no_blocks = "".join(out_lines)
    return _mask_inline_backticks(no_blocks)


def _mask_inline_para_fast(para: str) -> str:
    """Mask CommonMark inline backtick code spans in one paragraph in strict O(N)."""
    if "`" not in para:
        return para
    if "``" not in para:
        parts = para.split("`")
        nparts = len(parts)
        if nparts < 3:
            return para
        pair_limit = nparts - (1 if nparts % 2 == 0 else 0)
        for idx in range(1, pair_limit, 2):
            seg = parts[idx]
            if "\n" in seg:
                parts[idx] = " " + "\n".join(" " * len(p) for p in seg.split("\n")) + " "
            else:
                parts[idx] = " " * (len(seg) + 2)
        if nparts % 2 == 0:
            parts[-1] = "`" + parts[-1]
        return "".join(parts)

    runs: list[tuple[int, int, int]] = []
    runs_by_len: dict[int, list[int]] = {}
    append_run = runs.append
    for m in _BACKTICK_RUN_RE.finditer(para):
        s, e = m.start(), m.end()
        k = e - s
        bucket = runs_by_len.get(k)
        if bucket is None:
            runs_by_len[k] = [len(runs)]
        else:
            bucket.append(len(runs))
        append_run((s, e, k))

    if len(runs) < 2:
        return para

    out_parts: list[str] = []
    append_part = out_parts.append
    next_ptr: dict[int, int] = {}
    cur_pos = 0
    for idx, (s, e, k) in enumerate(runs):
        if s < cur_pos:
            continue
        bucket = runs_by_len[k]
        ptr = next_ptr.get(k, 0)
        blen = len(bucket)
        while ptr < blen and bucket[ptr] <= idx:
            ptr += 1
        next_ptr[k] = ptr
        if ptr < blen:
            _, e2, _ = runs[bucket[ptr]]
            if s > cur_pos:
                append_part(para[cur_pos:s])
            seg = para[s:e2]
            if "\n" in seg:
                append_part("\n".join(" " * len(part) for part in seg.split("\n")))
            else:
                append_part(" " * (e2 - s))
            cur_pos = e2
            next_ptr[k] = ptr + 1

    if cur_pos == 0:
        return para
    if cur_pos < len(para):
        append_part(para[cur_pos:])
    return "".join(out_parts)


def _mask_inline_backticks(text: str) -> str:
    """Mask CommonMark inline backtick code spans in strict O(N) time."""
    if "`" not in text:
        return text
    # Reuse slice-based per-paragraph masking to avoid O(N) char-list allocation.
    parts: list[str] = []
    para_start = 0
    n = len(text)
    pos = 0
    while pos < n:
        nl = text.find("\n", pos)
        if nl == -1:
            break
        j = nl + 1
        while j < n and text[j] in " \t\r":
            j += 1
        if j < n and text[j] == "\n":
            parts.append(_mask_inline_para_fast(text[para_start : nl + 1]))
            parts.append(text[nl + 1 : j + 1])
            para_start = j + 1
            pos = j + 1
        else:
            pos = nl + 1
    if para_start < n:
        parts.append(_mask_inline_para_fast(text[para_start:]))
    return "".join(parts)


def _scan_md_paragraph(
    masked: str,
    collector: _HybridCollector,
    stack: list[bool],
    doc_offset: int,
) -> None:
    """Scan Markdown ref defs, links, and images in one paragraph chunk."""
    if "[" not in masked:
        return
    if "]:" in masked:
        for line in masked.split("\n"):
            m = _REF_DEF_RE.match(line)
            if m:
                key = " ".join(m.group(1).strip().lower().split())
                if key:
                    target = m.group(2) if m.group(2) is not None else m.group(3)
                    collector.add_ref_def(key, target)

    n = len(masked)
    no_rparen_until = -1
    pos = 0
    search = _MD_INTEREST_RE.search
    while pos < n and not collector.done:
        m = search(masked, pos)
        if m is None:
            break
        i = m.start()
        ch = masked[i]
        if ch == "\\":
            pos = i + 2
            continue
        if ch == "!":
            if i + 1 < n and masked[i + 1] == "[":
                stack.append(True)
                pos = i + 2
            else:
                pos = i + 1
            continue
        if ch == "[":
            stack.append(False)
            pos = i + 1
            continue
        if not stack:
            pos = i + 1
            continue
        is_image = stack.pop()
        if i + 1 < n and masked[i + 1] == "(":
            target, end_pos, scanned_to = _parse_md_paren_dest(
                masked, i + 2, no_rparen_until
            )
            if scanned_to > no_rparen_until:
                no_rparen_until = scanned_to
            if target is not None and end_pos != -1:
                collector.add(target, embed=is_image, close_pos=doc_offset + i)
                pos = end_pos + 1
                continue
        elif is_image and i + 1 < n and masked[i + 1] == "[":
            close_b = masked.find("]", i + 2, min(n, i + 204))
            if close_b != -1:
                inner = masked[i + 2 : close_b]
                if "\n" not in inner and "[" not in inner:
                    ref_key = " ".join(inner.strip().lower().split())
                    if ref_key:
                        if ref_key in collector.ref_defs:
                            collector.add(
                                collector.ref_defs[ref_key],
                                embed=True,
                                close_pos=doc_offset + i,
                            )
                            pos = close_b + 1
                            continue
                        span_end_global = doc_offset + close_b + 1
                        collector.add_image_ref(
                            ref_key, doc_offset + i, span_end_global
                        )
                        if close_b + 1 < n and masked[close_b + 1] == "(":
                            if span_end_global > collector.fallthrough_end:
                                collector.fallthrough_end = span_end_global
                            pos = i + 1
                            continue
                        pos = close_b + 1
                        continue
        pos = i + 1


def _scan_markdown_links(masked: str, collector: _RefCollector) -> None:
    """Scan Markdown inline and reference-style links/images in strict O(N) time."""
    hybrid = _HybridCollector()
    hybrid.collector = collector
    _scan_md_paragraph(masked, hybrid, [], 0)
    hybrid.finalize()


def _parse_md_paren_dest(
    text: str, start: int, no_rparen_until: int
) -> tuple[str | None, int, int]:
    """Parse `(destination ...)` in O(dest_len) with negative lookahead memoization."""
    if start < no_rparen_until:
        return None, -1, -1
    n = len(text)
    limit = min(n, start + _MAX_URL_TOKEN_LEN)
    p = start
    while p < limit and text[p] in " \t":
        p += 1
    if p >= limit or text[p] in "\r\n":
        return None, -1, p

    target = ""
    if text[p] == "<":
        q = p + 1
        while q < limit and text[q] not in ">\r\n":
            q += 1
        if q >= limit or text[q] != ">":
            return None, -1, q
        target = text[p + 1 : q]
        p = q + 1
    else:
        q = p
        depth = 0
        while q < limit:
            c = text[q]
            if c == "\\" and q + 1 < limit:
                q += 2
                continue
            if c == "(":
                depth += 1
            elif c == ")":
                if depth == 0:
                    return text[p:q], q, -1
                depth -= 1
            elif c in " \t\r\n":
                break
            q += 1
        target = text[p:q]
        p = q

    while p < limit and text[p] not in ")\r\n":
        p += 1
    if p < limit and text[p] == ")":
        return target, p, -1
    return None, -1, p


def _scan_css(css: str, collector: _RefCollector | _HybridCollector) -> None:
    """Scan CSS url(...) and @import rules in strict O(len(css)) time."""
    if not css or collector.done:
        return
    lower = css.lower()
    n = len(css)
    nc = lower.find("/*", 0)
    nu = lower.find("url(", 0)
    ni = lower.find("@import", 0)
    p = 0

    while p < n and not collector.done:
        if nc != -1 and nc < p:
            nc = lower.find("/*", p)
        if nu != -1 and nu < p:
            nu = lower.find("url(", p)
        if ni != -1 and ni < p:
            ni = lower.find("@import", p)

        cands = [x for x in (nc, nu, ni) if x != -1]
        if not cands:
            break
        pos = min(cands)
        if pos == nc:
            end_c = lower.find("*/", pos + 2)
            if end_c == -1:
                break
            p = end_c + 2
        elif pos == nu:
            q = pos + 4
            while q < n and css[q] in " \t\r\n":
                q += 1
            if q >= n:
                break
            if css[q] in "\"'":
                qt = css[q]
                q += 1
                end_q = css.find(qt, q, min(n, q + _MAX_URL_TOKEN_LEN))
                if end_q != -1:
                    collector.add(css[q:end_q], embed=True)
                    p = end_q + 1
                else:
                    p = q
            else:
                end_p = q
                lim = min(n, q + _MAX_URL_TOKEN_LEN)
                while end_p < lim and css[end_p] not in ")\r\n \t":
                    end_p += 1
                collector.add(css[q:end_p], embed=True)
                p = end_p
        else:
            q = pos + 7
            while q < n and css[q] in " \t\r\n":
                q += 1
            if q < n and css[q] in "\"'":
                qt = css[q]
                q += 1
                end_q = css.find(qt, q, min(n, q + _MAX_URL_TOKEN_LEN))
                if end_q != -1:
                    collector.add(css[q:end_q], embed=True)
                    p = end_q + 1
                else:
                    p = q
            else:
                p = pos + 7


def _collect_srcset(value: str, collector: _RefCollector | _HybridCollector) -> None:
    for part in value.split(","):
        tok = part.strip().split(None, 1)
        if tok:
            collector.add(tok[0], embed=True)


def _scan_html_and_css(
    text: str,
    collector: _RefCollector | _HybridCollector,
    *,
    html_mode: str = "normal",
    cross_chunk: bool = False,
) -> str:
    """Single-pass finite-state HTML & style scanner with strict O(N) time."""
    if html_mode == "normal" and "<" not in text:
        return "normal"
    if collector.done:
        return html_mode
    n = len(text)
    lower: str | None = None
    i = 0

    while i < n and not collector.done:
        if html_mode == "comment":
            end = text.find("-->", i)
            if end == -1:
                return "comment"
            i = end + 3
            html_mode = "normal"
            continue
        if html_mode == "style":
            if lower is None:
                lower = text.lower()
            close_idx = lower.find("</style", i)
            if close_idx == -1:
                _scan_css(text[i:], collector)
                return "style"
            _scan_css(text[i:close_idx], collector)
            gt = text.find(">", close_idx + 7)
            i = n if gt == -1 else gt + 1
            html_mode = "normal"
            continue
        if html_mode == "script":
            if lower is None:
                lower = text.lower()
            close_idx = lower.find("</script", i)
            if close_idx == -1:
                return "script"
            gt = text.find(">", close_idx + 8)
            i = n if gt == -1 else gt + 1
            html_mode = "normal"
            continue

        lt = text.find("<", i)
        if lt == -1:
            break
        i = lt
        if text.startswith("<!--", i):
            end = text.find("-->", i + 4)
            if end == -1:
                return "comment" if cross_chunk else "normal"
            i = end + 3
            continue
        if i + 1 >= n:
            break
        nxt = text[i + 1]
        if nxt in "!?":
            gt = text.find(">", i + 2)
            i = n if gt == -1 else gt + 1
            continue
        if nxt == "/":
            i += 2
            continue
        if not nxt.isalpha():
            i += 1
            continue

        if lower is None:
            lower = text.lower()
        name_end = i + 2
        while name_end < n and (text[name_end].isalnum() or text[name_end] in ":-"):
            name_end += 1
        tag = lower[i + 1 : name_end]
        p = name_end

        closed_with_gt = False
        while p < n:
            ch = text[p]
            if ch in " \t\r\n/":
                p += 1
                continue
            if ch == ">":
                p += 1
                closed_with_gt = True
                break
            if ch == "<":
                break

            attr_start = p
            while p < n and (text[p].isalnum() or text[p] in ":-_"):
                p += 1
            if p == attr_start:
                p += 1
                continue
            attr_name = lower[attr_start:p]

            while p < n and text[p] in " \t\r\n":
                p += 1
            if p >= n or text[p] != "=":
                continue
            p += 1
            while p < n and text[p] in " \t\r\n":
                p += 1
            if p >= n:
                break

            if text[p] in "\"'":
                qt = text[p]
                p += 1
                end_q = text.find(qt, p)
                if end_q == -1:
                    val = ""
                    p = n
                else:
                    val = text[p : min(end_q, p + _MAX_URL_TOKEN_LEN)]
                    p = end_q + 1
            else:
                val_start = p
                while p < n and text[p] not in " \t\r\n<>\"'":
                    p += 1
                val = text[val_start : min(p, val_start + _MAX_URL_TOKEN_LEN)]

            if not val:
                continue
            val = html.unescape(val)
            embed_attrs = _HTML_EMBED_ATTRS.get(tag)
            if embed_attrs and attr_name in embed_attrs:
                if attr_name == "srcset":
                    _collect_srcset(val, collector)
                else:
                    collector.add(val, embed=True)
            elif tag == "a" and attr_name == "href":
                collector.add(val, embed=False)
            elif attr_name == "style":
                _scan_css(val, collector)

        i = max(i + 1, p)
        if closed_with_gt and tag == "style":
            close_idx = lower.find("</style", i)
            if close_idx != -1:
                _scan_css(text[i:close_idx], collector)
                gt = text.find(">", close_idx + 7)
                i = n if gt == -1 else gt + 1
            elif cross_chunk:
                _scan_css(text[i:], collector)
                return "style"
        elif closed_with_gt and tag == "script":
            close_idx = lower.find("</script", i)
            if close_idx != -1:
                gt = text.find(">", close_idx + 8)
                i = n if gt == -1 else gt + 1
            elif cross_chunk:
                return "script"

    return html_mode


def _scan_markdown_fast(text: str) -> tuple[list[str], bool]:
    """Single-pass fused Markdown/HTML scanner without multi-pass full-text buffers."""
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")

    hybrid = _HybridCollector()
    stack: list[bool] = []
    para_lines: list[str] = []
    fence_char: str | None = None
    fence_len = 0
    fence_need = ""
    in_indented = False
    prev_blank = True
    html_mode = "normal"
    doc_offset = 0

    def _flush_para() -> None:
        nonlocal doc_offset, html_mode
        para_text = "\n".join(para_lines) if len(para_lines) > 1 else para_lines[0]
        para_lines.clear()
        if html_mode == "normal" and "[" not in para_text and "<" not in para_text:
            doc_offset += len(para_text) + 1
            return
        masked = _mask_inline_para_fast(para_text)
        if not hybrid.done:
            _scan_md_paragraph(masked, hybrid, stack, doc_offset)
        if not hybrid.done and (html_mode != "normal" or "<" in masked):
            html_mode = _scan_html_and_css(
                masked, hybrid, html_mode=html_mode, cross_chunk=True
            )
        doc_offset += len(para_text) + 1

    for body in text.split("\n"):
        if not body or (body[0] in " \t" and not body.strip(" \t")):
            if para_lines:
                _flush_para()
                if hybrid.done:
                    break
            prev_blank = True
            continue

        if fence_char is not None:
            if fence_need in body:
                if body == fence_need:
                    fence_char = None
                    fence_len = 0
                    fence_need = ""
                else:
                    _, rest, _ = _strip_blockquote_and_list(body)
                    fm = _FENCE_LINE_RE.match(rest)
                    if (
                        fm
                        and fm.group(1)[0] == fence_char
                        and len(fm.group(1)) >= fence_len
                        and not fm.group(2).strip(" \t")
                    ):
                        fence_char = None
                        fence_len = 0
                        fence_need = ""
            prev_blank = False
            continue

        first = body[0]
        if first not in " \t>" and "```" not in body and "~~~" not in body:
            in_indented = False
            prev_blank = False
            para_lines.append(body)
            continue

        lead_cols, rest, has_list = _strip_blockquote_and_list(body)
        if lead_cols >= 4 and not has_list and (prev_blank or in_indented):
            if para_lines:
                _flush_para()
                if hybrid.done:
                    break
            in_indented = True
            prev_blank = False
            continue

        in_indented = False
        prev_blank = False

        if (lead_cols < 4 or has_list) and ("```" in rest or "~~~" in rest):
            fm = _FENCE_LINE_RE.match(rest)
            if fm:
                tok, info = fm.group(1), fm.group(2)
                if tok[0] == "~" or "`" not in info:
                    if para_lines:
                        _flush_para()
                        if hybrid.done:
                            break
                    fence_char = tok[0]
                    fence_len = len(tok)
                    fence_need = fence_char * fence_len
                    continue

        para_lines.append(body)

    if para_lines and not hybrid.done:
        _flush_para()

    return hybrid.finalize()


def scan_relative_local_asset_refs(
    text: str, kind: str | None
) -> tuple[list[str], bool]:
    """Scan bounded text of an HTML/Markdown report for relative local asset refs."""
    if kind not in _REPORT_KINDS or not text:
        return [], False
    sliced = text[:ASSET_SCAN_MAX_BYTES]
    if kind == "markdown":
        return _scan_markdown_fast(sliced)
    collector = _RefCollector()
    _scan_html_and_css(sliced, collector)
    return collector.refs, collector.overflow


def _truncate_ref(ref: str, limit: int = ASSET_NOTICE_MAX_REF_LEN) -> str:
    if len(ref) <= limit:
        return ref
    return ref[: limit - 3] + "..."


def format_local_asset_notice(text: str, kind: str | None) -> str:
    """Return bilingual EN/ZH notice string when relative local asset refs exist, else ''."""
    refs, overflow = scan_relative_local_asset_refs(text, kind)
    if not refs:
        return ""
    total_label = f"{len(refs)}+" if overflow else str(len(refs))
    shown = [_truncate_ref(r) for r in refs[:ASSET_NOTICE_LIST_LIMIT]]
    shown_str = ", ".join(shown)
    if overflow or len(refs) > len(shown):
        return (
            f" Notice: detected {total_label} relative local asset reference(s) "
            f"(first {len(shown)}: {shown_str}) that will not display at the registered "
            f"artifact URL; embed images directly inside the report (e.g., inline SVG or "
            f"data: URI) and re-register. "
            f"注意：检测到 {total_label} 处相对路径本地资源引用（前 {len(shown)} 项：{shown_str}），"
            f"它们在登记地址下不会显示；请将图片等资源直接内嵌进报告（例如内联 SVG 或 data: URI）后重新登记。"
        )
    return (
        f" Notice: detected {total_label} relative local asset reference(s) "
        f"({shown_str}) that will not display at the registered artifact URL; embed "
        f"images directly inside the report (e.g., inline SVG or data: URI) and re-register. "
        f"注意：检测到 {total_label} 处相对路径本地资源引用（{shown_str}），"
        f"它们在登记地址下不会显示；请将图片等资源直接内嵌进报告（例如内联 SVG 或 data: URI）后重新登记。"
    )


def local_asset_notice_from_path(path: Path, kind: str | None) -> str:
    """Read at most ASSET_SCAN_MAX_BYTES from *path* and return notice (sync helper)."""
    if kind not in _REPORT_KINDS:
        return ""
    try:
        with path.open("rb") as handle:
            raw = handle.read(ASSET_SCAN_MAX_BYTES)
    except OSError:
        return ""
    text = raw.decode("utf-8", errors="ignore")
    return format_local_asset_notice(text, kind)
