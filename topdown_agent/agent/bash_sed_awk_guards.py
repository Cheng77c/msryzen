"""Unsandboxed awk and sed opaque-write and in-place option guards."""
from __future__ import annotations

import re

_AWK_OPAQUE_RE = re.compile(r"\bsystem\s*\(|@(?:include|load)(?![A-Za-z0-9_])|>|(?<!\|)\|(?!\|)")
_AWK_OPAQUE_LONG = frozenset({
    "--file", "--load", "--include", "--exec", "--pretty-print", "--profile", "--dump-variables",
})
_AWK_ARG_LONG = frozenset({"--field-separator", "--assign", "--source"})
_AWK_W_OPAQUE = frozenset({
    "file", "load", "include", "exec", "pretty-print", "profile", "dump-variables",
})
_SED_SAFE_NOARG_LONG = frozenset({
    "--quiet", "--silent", "--regexp-extended", "--null-data",
    "--posix", "--separate", "--unbuffered", "--sandbox", "--follow-symlinks", "--debug",
})
_SED_LINE_CMDS = frozenset("acirR")
_SED_LABEL_CMDS = frozenset(":btT")


def _step_awk_short(args: list[str], i: int) -> tuple[int, bool]:
    tok = args[i]
    for j, ch in enumerate(tok[1:], 1):
        if ch in ("f", "l", "i", "E", "o", "p", "d"):
            return i + 1, True
        if ch in ("e", "F", "v", "W"):
            val = tok[j + 1 :] if j + 1 < len(tok) else (args[i + 1] if i + 1 < len(args) else "")
            opaque = ch == "W" and val.split("=", 1)[0] in _AWK_W_OPAQUE
            return (i + 1 if j + 1 < len(tok) else i + 2), opaque
    return i + 1, False


def awk_has_opaque_write(args: list[str]) -> bool:
    """Return True when awk/gawk args load external scripts/extensions or use output/pipe/system()."""
    if any(_AWK_OPAQUE_RE.search(a) for a in args):
        return True
    i, n = 0, len(args)
    while i < n:
        tok = args[i]
        if tok == "--":
            break
        if tok.startswith("--"):
            head = tok.split("=", 1)[0]
            if head in _AWK_OPAQUE_LONG:
                return True
            i += 2 if ("=" not in tok and head in _AWK_ARG_LONG) else 1
        elif tok.startswith("-") and tok != "-":
            i, opaque = _step_awk_short(args, i)
            if opaque:
                return True
        else:
            break
    return False


def _step_sed_short(args: list[str], i: int, scripts: list[str], saw_expr: bool) -> tuple[int, bool, bool, bool]:
    tok = args[i]
    for j, ch in enumerate(tok[1:], 1):
        if ch == "e":
            rest = tok[j + 1 :]
            if rest:
                scripts.append(rest)
                return i + 1, True, False, False
            if i + 1 < len(args):
                scripts.append(args[i + 1])
            return i + 2, True, False, False
        if ch == "f":
            nxt = i + 1 if j + 1 < len(tok) else (i + 2 if i + 1 < len(args) else i + 1)
            return nxt, True, True, False
        if ch == "l":
            return (i + 1 if j + 1 < len(tok) else i + 2), saw_expr, False, False
        if ch == "i":
            return i + 1, saw_expr, False, True
        if ch not in "nErsuz":
            return i + 1, True, True, False
    return i + 1, saw_expr, False, False


def _step_sed_long(args: list[str], i: int, scripts: list[str], saw_expr: bool) -> tuple[int, bool, bool, bool]:
    tok = args[i]
    if tok == "--file":
        return (i + 2 if i + 1 < len(args) else i + 1), True, True, False
    if tok.startswith("--file="):
        return i + 1, True, True, False
    if tok == "--expression" and i + 1 < len(args):
        scripts.append(args[i + 1])
        return i + 2, True, False, False
    if tok.startswith("--expression="):
        scripts.append(tok.split("=", 1)[1])
        return i + 1, True, False, False
    if tok == "--in-place" or tok.startswith("--in-place="):
        return i + 1, saw_expr, False, True
    if tok == "--line-length" and i + 1 < len(args):
        return i + 2, saw_expr, False, False
    if tok.startswith("--line-length=") or tok in _SED_SAFE_NOARG_LONG:
        return i + 1, saw_expr, False, False
    return i + 1, True, True, tok.split("=", 1)[0].startswith("--i")


def _scan_sed(args: list[str]) -> tuple[list[str], bool, bool, list[str]]:
    scripts: list[str] = []
    operands: list[str] = []
    saw_expr, opaque, in_place, stop, i = False, False, False, False, 0
    while i < len(args):
        tok = args[i]
        if not stop and tok == "--":
            stop, i = True, i + 1
        elif not stop and tok.startswith("--"):
            i, saw_expr, step_op, step_ip = _step_sed_long(args, i, scripts, saw_expr)
            opaque, in_place = opaque or step_op, in_place or step_ip
        elif not stop and tok.startswith("-") and len(tok) > 1:
            i, saw_expr, step_op, step_ip = _step_sed_short(args, i, scripts, saw_expr)
            opaque, in_place = opaque or step_op, in_place or step_ip
        else:
            if not saw_expr:
                scripts.append(tok)
                saw_expr = True
            else:
                operands.append(tok)
            i += 1
    return ([] if opaque else scripts), opaque, in_place, operands


def scan_sed_details(args: list[str]) -> tuple[bool, bool, list[str]]:
    """Return (in_place, uncertain, operands) for sed/gsed invocations."""
    _scripts, opaque, in_place, operands = _scan_sed(args)
    return in_place, opaque, (operands if in_place else [])


def _step_sed_class(script: str, i: int, class_start: int) -> tuple[int | None, int]:
    ch = script[i]
    if ch == "[" and i + 1 < len(script) and script[i + 1] in (":", ".", "="):
        end = script.find(f"{script[i + 1]}]", i + 2)
        return (None, class_start) if end == -1 else (end + 2, class_start)
    first_lit = i == class_start + 1 or (i == class_start + 2 and script[class_start + 1] == "^")
    if ch == "]" and not first_lit:
        return i + 1, -1
    return i + 1, class_start


def _skip_sed_delim(script: str, i: int, delim: str, *, allow_bracket_class: bool = True) -> int | None:
    n, class_start = len(script), -1
    while i < n:
        if class_start != -1:
            nxt, class_start = _step_sed_class(script, i, class_start)
            if nxt is None:
                return None
            i = nxt
            continue
        ch = script[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if allow_bracket_class and ch == "[":
            class_start = i
        elif ch == delim:
            return i + 1
        i += 1
    return None


def _skip_sed_addresses(script: str, i: int) -> int | None:
    n = len(script)
    while i < n:
        ch = script[i]
        if ch in " \t0123456789$~,!+":
            i += 1
        elif ch == "/":
            nxt = _skip_sed_delim(script, i + 1, "/")
            if nxt is None:
                return None
            i = nxt
            while i < n and script[i] in "IMim":
                i += 1
        elif ch == "\\" and i + 1 < n:
            nxt = _skip_sed_delim(script, i + 2, script[i + 1])
            if nxt is None:
                return None
            i = nxt
        else:
            break
    return i


def _skip_sed_sub(script: str, i: int) -> tuple[int, bool]:
    if i >= len(script):
        return i, True
    delim = script[i]
    after_pat = _skip_sed_delim(script, i + 1, delim)
    if after_pat is None:
        return len(script), True
    after_rep = _skip_sed_delim(script, after_pat, delim, allow_bracket_class=False)
    if after_rep is None:
        return len(script), True
    j = after_rep
    while j < len(script) and script[j] not in ";\n}":
        if script[j] in ("w", "W", "e"):
            return j, True
        j += 1
    return j, False


def _step_sed_cmd(script: str, addr_end: int) -> tuple[int, bool]:
    n = len(script)
    cmd = script[addr_end]
    if cmd in ("w", "W", "e"):
        return n, True
    if cmd == "s":
        return _skip_sed_sub(script, addr_end + 1)
    if cmd == "y" and addr_end + 1 < n:
        delim = script[addr_end + 1]
        p1 = _skip_sed_delim(script, addr_end + 2, delim, allow_bracket_class=False)
        p2 = _skip_sed_delim(script, p1, delim, allow_bracket_class=False) if p1 is not None else None
        return (n, True) if p2 is None else (p2, False)
    if cmd in _SED_LABEL_CMDS:
        j = addr_end + 1
        while j < n and script[j] not in ";}\r\n":
            j += 1
        return j, False
    if cmd in _SED_LINE_CMDS:
        nl = script.find("\n", addr_end)
        return (n if nl == -1 else nl + 1), False
    return addr_end + 1, False


def _sed_script_is_opaque(script: str) -> bool:
    i, n = 0, len(script)
    while i < n:
        while i < n and script[i] in " \t\r\n;{}":
            i += 1
        if i >= n:
            return False
        if script[i] == "#":
            nl = script.find("\n", i)
            i = n if nl == -1 else nl + 1
            continue
        addr_end = _skip_sed_addresses(script, i)
        if addr_end is None:
            return True
        if addr_end >= n:
            return False
        i, opaque = _step_sed_cmd(script, addr_end)
        if opaque:
            return True
    return False


def sed_has_opaque_write(args: list[str]) -> bool:
    """Return True when sed/gsed uses external files, unknown options, or write/exec commands."""
    scripts, opaque, _in_place, _ops = _scan_sed(args)
    return opaque or any(_sed_script_is_opaque(s) for s in scripts)
