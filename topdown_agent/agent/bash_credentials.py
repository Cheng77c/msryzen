"""The product's own state directory as a credential location, wherever the deployment put it.

The rule list in bash_rules.yaml names credential locations by their usual spelling. The state
directory (``STUDIO_STATE_DIR``: ``%LOCALAPPDATA%\\Topdown-<profile>\\state.1`` on Windows, a
directory under ``~/.local/share`` on the Linux desktop) holds the model keys, so on the desktop
profile and on Windows every word of a bash command is followed to the paths it reaches, the way
the shell would (variables, ``~``, globs, ``..``, Git Bash mounts, and every ``cd`` before it):

* reading the state directory or anything in it, directly or recursively, is refused;
* a recursive read of file contents (``grep -r``, ``rg``, ``tar``, ``cp -r``, ``find -exec``,
  ``find | xargs cat``) of a directory above it asks, naming it on the card: approving lets the
  scan read the keys too. So does a read whose location is only known at run time and may be
  there, and a relative path after a ``cd`` that cannot be followed;
* a listing of names (``ls -R``, ``find`` without an action, ``du``, ``tree``) is left alone.

bash_rules owns how the shell reads a word and where each ``cd`` leaves it; it hands that in
(:class:`Reading`, the directories per command), so this module does not import it.

Limits: only the words of a command are seen, not what a program does once it runs. A script,
code given to an interpreter, or ``python_kernel`` code that builds the path at run time
(``glob`` over ``os.environ['LOCALAPPDATA']``) reaches the directory unseen; with no sandbox
behind it on the desktop profile and on Windows, this check is a speed bump for such code,
not a boundary. Other installation profiles' state directories are covered only by the
secret-word rule of the list.
"""
from __future__ import annotations

import functools
import glob
import itertools
import os
import posixpath
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from topdown_agent import path_bounds
from topdown_agent.agent import bash_words

#: The rule id of a command asked about here, and the approval-card codes (permissions.ASK_REASONS).
RULE_ID = "credential-scope"
SCAN_CODE, UNSURE_CODE = "bash_state_scan", "bash_state_unsure"
SCAN_REASON = "会递归读取 {scope} 下的文件内容，范围包括本应用存放密钥的目录 {path}，需确认"
UNSURE_REASON = "读取位置 {scope} 要到运行时才确定，可能落在本应用存放密钥的目录 {path} 里，需确认"
STATE_DENIED = ("{what} reaches {state}, the application's own state directory, which holds its credentials; "
                "reading it is not allowed, not even with approval. Leave it out: work on a narrower "
                "directory that does not contain {state}.")
_CREDENTIAL_DENIED = ("this call refers to {what}, a credential location; reading credentials is not allowed "
                      "on the desktop (not even with approval)")

_GREPS = frozenset({"grep", "egrep", "fgrep", "zgrep"})
_SEARCHERS = frozenset({"rg", "ag", "ack"})                  # recursive, and read contents, by default
_ARCHIVERS = frozenset({"tar", "bsdtar", "7z", "7za"})
_COPIERS = frozenset({"cp", "rsync", "scp"})                 # the last operand is where the copy goes
_LISTERS = frozenset({"find", "fd", "du", "tree"})           # recursive, names only unless told to act
_RECURSE = {"cp": "rRa", "rsync": "ra", "scp": "r", "zip": "r", "diff": "r", "ls": "R",
            **dict.fromkeys(_GREPS, "rR")}
_RECURSE_LONG = frozenset({"--recursive", "--dereference-recursive", "--archive"})
_ACTIONS = frozenset({"-exec", "-execdir", "-ok", "-okdir", "-delete", "-fprint", "-fprint0", "-fprintf",
                      "-fls", "-x", "-X", "--exec", "--exec-batch"})
_HERE = _GREPS | _SEARCHERS | _LISTERS | {"ls"}             # given no path, these read the current directory
_PATTERN_OPTS = frozenset({"e", "f", "--regexp", "--file", "--files"})
# Options that take a value, so the value is neither a scope nor the pattern.
_VALUES = {**dict.fromkeys(_GREPS, "efmABCdD"), "rg": "efgtTmABCjME", "ag": "GgmABC", "ack": "gm",
           "fd": "edtESj", "cp": "tS", "scp": "PioFcJlS", "rsync": "eTfB"}
_VALUE_LONGS = frozenset({"--regexp", "--file", "--max-count", "--context", "--after-context",
                          "--before-context", "--directories", "--devices", "--include", "--exclude",
                          "--exclude-dir", "--glob", "--iglob", "--type", "--type-not", "--max-depth",
                          "--threads", "--target-directory", "--suffix"})
# Commands that open no file named by a relative word.
_NO_FILES = frozenset({"echo", "printf", "true", "false", ":", "test", "[", "[[", "sleep", "exit", "return",
                       "export", "unset", "set", "shift", "wait", "read", "local", "declare", "kill",
                       "cd", "pushd", "popd"})
_NAMES_ONLY = frozenset({"ls", "du", "stat", "echo", "printf", "basename", "dirname", "realpath", "readlink"})
_CD_OPTS = frozenset("LPe@")
_GLOB = re.compile(r"[*?\[]")
_MAX_WORDS, _MAX_GLOB = 400, 64


@dataclass(frozen=True)
class Reading:
    """How the agent's shell reads a word, as bash_rules decides it."""
    expand: Callable[[str], str | None]       # `~` and the path variables; None when another expansion is left
    local: Callable[[str, str], str | None]   # an expanded word run from a directory, as an absolute path
    physical: Callable[[str], str]            # the real path, where this machine can resolve it
    literal: Callable[[str], str | None]      # a credential location of the rule list in a path
    workspace: str


def dir_pattern(entry: str) -> str:
    """A product directory entry of the rule list as a regex; `*` stands for the rest of one path segment."""
    return re.escape(entry).replace(r"\*", r"[^/\s:;|&<>]*")


# ── the state directory ──────────────────────────────────────────────────────

def _key(path: str) -> str:
    return posixpath.normpath(path.replace("\\", "/")).lower().rstrip("/")


def _within(path: str, root: str) -> bool:
    # Both are _key forms: "/" separated and lower case, whatever the platform (MSYS /c/ and C:/ alike).
    return path_bounds.str_within(root, path, windows=False)


def _state_dir() -> str | None:
    from topdown_agent.config import settings

    raw = (settings.env_var("STUDIO_STATE_DIR") or "").strip()
    return raw if re.match(r"^(?:[/\\]|[A-Za-z]:[/\\])", raw) else None


@functools.cache
def _roots(raw: str) -> tuple[str, ...]:
    keys = {_key(raw)}
    if os.path.isabs(raw):          # a Windows spelling seen on another OS has no real path here
        keys.add(_key(os.path.realpath(raw)))
    keys |= {f"/{k[0]}{k[2:]}" for k in keys if re.match(r"^[a-z]:/", k)}     # Git Bash's /c/...
    return tuple(sorted(keys))


def state_roots(workspace_root: str | None) -> tuple[str, ...]:
    """The state directory, lower-case with `/`, for comparing text. A spelling that holds the
    workspace is left out: every path into the workspace would spell it."""
    raw = _state_dir()
    ws = _key(workspace_root) if workspace_root else None
    return tuple(r for r in (_roots(raw) if raw else ()) if not (ws and _within(ws, r)))


@functools.cache
def _mention(root: str) -> re.Pattern[str]:
    return re.compile(re.escape(root) + r"(?![^/\s;|&<>()'\"`,}])[^\s;|&<>()'\"`]*")


def state_reference(text: str, roots: Iterable[str]) -> str | None:
    """The first path in *text* (lower-case, `/`) at or below one of *roots*, or None."""
    return next((m.group(0) for r in roots if (m := _mention(r).search(text))), None)


def credential_denial(found: str) -> str:
    raw = _state_dir()
    if raw and any(_within(_key(found), r) for r in _roots(raw)):
        return STATE_DENIED.format(what=repr(found), state=raw)
    return _CREDENTIAL_DENIED.format(what=repr(found))


# ── cd ───────────────────────────────────────────────────────────────────────

def cd_target(argv: Sequence[str]) -> str | None:
    """Where a `cd` written any way bash takes it goes: ``~`` for a bare ``cd``, ``-`` for the
    previous directory; None when it is not a plain cd or the target cannot be read."""
    if list(argv[:1]) == ["cd"]:
        args = list(argv[1:])
    elif list(argv[:2]) in (["builtin", "cd"], ["command", "cd"]):
        args = list(argv[2:])
    else:
        return None
    while args and args[0].startswith("-") and args[0] != "-":
        opt = args.pop(0)
        if opt == "--":
            break
        if not set(opt[1:]) <= _CD_OPTS:
            return None
    if len(args) > 1 or (args and not args[0]):
        return None
    return args[0] if args else "~"


# ── what a command reads ─────────────────────────────────────────────────────

@dataclass(frozen=True)
class _Shape:
    scope: list[str]        # where it reads: path operands, no pattern, no destination
    others: list[str]       # option values and a destination: may still name a file in the directory
    content: bool           # reads file contents below its scope, not only names


def _cluster(a: str, takes: str) -> tuple[str, str | None, str]:
    """A short-option cluster: (its flag letters, the letter that takes a value, the value glued to it)."""
    for i, ch in enumerate(a[1:], 1):
        if ch in takes:
            return a[1:i + 1], ch, a[i + 1:]
    return a[1:], None, ""


def _scan(prog: str, args: Sequence[str]) -> tuple[list[str], list[tuple[str, str]], str]:
    """(operands, (option, value) pairs, short flag letters) of *args*."""
    operands: list[str] = []
    pairs: list[tuple[str, str]] = []
    letters, it = "", iter(args)
    for a in it:
        if a == "--":
            operands.extend(it)
        elif not a.startswith("-") or a == "-":
            operands.append(a)
        elif a.startswith("--"):
            name, eq, val = a.partition("=")
            pairs.append((name, val if eq else next(it, "") if name in _VALUE_LONGS else ""))
        else:
            flags, opt, glued = _cluster(a, _VALUES.get(prog, ""))
            letters += flags
            if opt is not None:
                pairs.append((opt, glued or next(it, "")))
    return operands, pairs, letters


def _shape(argv: Sequence[str], xargs_reads: bool) -> _Shape:
    prog, args = argv[0], list(argv[1:])
    if prog == "find":
        start = len(list(itertools.takewhile(lambda a: a in ("-H", "-L", "-P"), args)))
        scope = list(itertools.takewhile(lambda a: not a.startswith(("-", "(", "!")), args[start:]))
        return _Shape(scope or ["."], args[start + len(scope):], xargs_reads or bool(_ACTIONS & set(args)))
    operands, pairs, letters = _scan(prog, args)
    names = {n for n, _v in pairs}
    if prog in _GREPS | _SEARCHERS | {"fd"} and not names & _PATTERN_OPTS:
        operands = operands[1:]                         # the pattern
    others = [v for _n, v in pairs if v]
    if prog in _COPIERS and operands and not names & {"t", "--target-directory"}:
        others.append(operands.pop())                   # the destination
    walks = (prog in _SEARCHERS | _ARCHIVERS | _LISTERS or bool(set(letters) & set(_RECURSE.get(prog, "")))
             or bool(names & _RECURSE_LONG) or {("d", "recurse"), ("--directories", "recurse")} & set(pairs))
    names_only = prog in _LISTERS | {"ls"} or "--files" in names
    acts = prog == "fd" and (xargs_reads or bool(_ACTIONS & names))
    scope = operands or (["."] if prog in _HERE and (walks or prog == "ls") else [])
    return _Shape(scope, others, bool(walks) and (not names_only or acts))


def opens_names(program: str) -> bool:
    """Does *program*, run by `xargs` on the names a find prints, open those files?"""
    return program not in _NAMES_ONLY


# ── following words to paths ─────────────────────────────────────────────────

def _relative(word: str) -> bool:
    return not re.match(r"^(?:[/\\~$`]|[A-Za-z]:)", word)


def _globbed(path: str) -> list[str]:
    """What a glob matches; nothing matched (or nothing to match on this machine): the directory
    before the first wildcard, which holds whatever it could match."""
    if not _GLOB.search(path):
        return [path]
    found = list(itertools.islice(glob.iglob(path), _MAX_GLOB))
    if found:
        return found
    parts = path.split("/")
    first = next(i for i, part in enumerate(parts) if _GLOB.search(part))
    return ["/".join(parts[:first]) or "/"]


def _paths(word: str, bases: frozenset[str] | None, reading: Reading) -> list[str] | None:
    """Every path *word* may name when run from one of *bases*, real paths included; None when
    that is only known at run time."""
    out: list[str] = []
    for item in bash_words.braces(word):
        expanded = reading.expand(item)
        if expanded is None or (_relative(expanded) and bases is None):
            return None
        for base in (bases if _relative(expanded) else (reading.workspace,)) or ():
            local = reading.local(expanded, base)
            if local is None:
                return None
            for p in _globbed(local.replace("\\", "/")):
                out += [_key(p), _key(reading.physical(p))]
    return out


def _static_dir(word: str, reading: Reading) -> str | None:
    """The fixed directory a word starts with before its run-time part (`~/.local/$X` -> `~/.local/`)."""
    for i in sorted((m.start() for m in re.finditer(r"[$`]", word)), reverse=True):
        head = word[:i]
        if "/" in head and reading.expand(head) is not None:
            return head[:head.rfind("/") + 1]
    return None


class _Check:
    def __init__(self, reading: Reading, roots: tuple[str, ...], state: str) -> None:
        self.reading, self.roots, self.state = reading, roots, state
        ws = reading.workspace
        self.ws_in_state = [w for w in {_key(ws), _key(reading.physical(ws))}
                            if any(_within(w, r) for r in roots)]

    def reads_state(self, path: str) -> bool:
        return (any(_within(path, r) for r in self.roots)
                and not any(_within(path, w) for w in self.ws_in_state))

    def above_state(self, path: str) -> bool:
        return any(r != path and _within(r, path) for r in self.roots)

    def word(self, word: str, bases: frozenset[str] | None, *, scan: bool, prog: str) -> str | tuple[str, str] | None:
        """A denial, an approval card (code, word), or None."""
        paths = _paths(word, bases, self.reading)
        if paths is None:
            static = _static_dir(word, self.reading)
            near = static is not None and any(self.reads_state(p) or self.above_state(p)
                                              for p in _paths(static, bases, self.reading) or ())
            unknown_cwd = bases is None and _relative(word) and prog not in _NO_FILES
            return (UNSURE_CODE, word) if scan or near or unknown_cwd else None
        if any(self.reads_state(p) for p in paths):
            return STATE_DENIED.format(what=repr(word), state=self.state)
        if (found := next((f for p in paths if (f := self.reading.literal(p))), None)) is not None:
            return _CREDENTIAL_DENIED.format(what=repr(found))
        return (SCAN_CODE, word) if scan and any(self.above_state(p) for p in paths) else None


def state_scopes(cmds: Sequence[tuple[Sequence[str], int, bool]], cwd_of: Callable[[int], frozenset[str] | None],
                 reading: Reading) -> tuple[str | None, dict[int, tuple[str, str]]]:
    """(a denial, or None; the commands that need approval, by position, as (card code, word)).

    *cmds*: each command as (argv with its program identity first, position, whether a find or
    fd in it feeds xargs that opens files). *cwd_of*: the directories a command may run in, None
    when a `cd` before it cannot be followed.
    """
    state = _state_dir()
    if not state or not cmds:
        return None, {}
    check, asks, budget = _Check(reading, _roots(state), state), {}, _MAX_WORDS
    for argv, pos, piped in cmds:
        shape, bases = _shape(argv, piped), cwd_of(pos)
        for i, word in enumerate([*shape.scope, *shape.others][:budget]):
            found = check.word(word, bases, scan=shape.content and i < len(shape.scope), prog=argv[0])
            if isinstance(found, str):
                return found, {}
            if found is not None:
                asks.setdefault(pos, found)
        budget -= len(shape.scope) + len(shape.others)
        if budget <= 0:
            break
    return None, asks


def ask_for(cmds: list[Any], positions: Sequence[int], asks: Mapping[int, tuple[str, str]]) -> list[Any]:
    """*cmds* (bash_rules.SimpleCmd) with the commands in *asks* asking, each with its own card."""
    if not asks:
        return cmds
    state = _state_dir() or ""
    out = []
    for cmd, pos in zip(cmds, positions, strict=True):
        if pos in asks and cmd.decision != "deny":
            code, word = asks[pos]
            text = (SCAN_REASON if code == SCAN_CODE else UNSURE_REASON).format(scope=word, path=state)
            cmd = replace(cmd, decision="ask", reason=text, rule_id=RULE_ID, read_only=False, grant="",
                          always_ask=True, card=(code, word, state))
        out.append(cmd)
    return out
