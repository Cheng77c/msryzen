"""Archive commands for the bash rules: the read-only listing shapes, and which ones create an archive.

Callers pass how they read a program's identity (``bash_rules._program``), so this module never
imports bash_rules.
"""
from __future__ import annotations

from collections.abc import Callable

from topdown_agent.agent import bash_targets_operands

# ── read-only listings ───────────────────────────────────────────────────────
# Looking into an archive outside the workspace (`unzip -l x.jar`) writes nothing, yet the
# archive rule's "an outside operand raises one tier" would deny it, and the model then takes
# the file for unreachable and stops. Only a *complete* read-only shape counts: every option
# is on the list and a list / test action is present; any other option (-d, -o, -x, -C, -I,
# --to-command...) falls back to the archive rule.

_UNZIP_LIST_ACTIONS = frozenset("lvtZ")
_UNZIP_LIST_FLAGS = frozenset("lvtZqz")
# Options after `unzip -Z` are zipinfo's.
_ZIPINFO_FLAGS = frozenset("12smlvhMtTz")
_TAR_LIST_LONG = frozenset({"--list", "--verbose", "--gzip", "--gunzip", "--bzip2",
                            "--xz", "--file"})


def _flag_cluster_ok(tok: str, allowed: frozenset[str]) -> bool:
    return len(tok) > 1 and tok[0] == "-" and not tok.startswith("--") \
        and all(ch in allowed for ch in tok[1:])


def _unzip_listing(args: list[str], *, zipinfo: bool) -> bool:
    opts = [a for a in args if a.startswith("-")]
    if zipinfo:
        return all(_flag_cluster_ok(o, _ZIPINFO_FLAGS) for o in opts) and bool(
            [a for a in args if not a.startswith("-")])
    if not opts:
        return False                       # a bare `unzip x.zip` extracts
    zipinfo_mode = False
    action = False
    for o in opts:
        allowed = _ZIPINFO_FLAGS | {"Z"} if zipinfo_mode else _UNZIP_LIST_FLAGS
        if not _flag_cluster_ok(o, allowed):
            return False
        if "Z" in o:
            zipinfo_mode = True
        action = action or bool(set(o[1:]) & _UNZIP_LIST_ACTIONS)
    return action


def _jar_listing(args: list[str]) -> bool:
    if not args:
        return False
    head = args[0]
    mode = head[1:] if head.startswith("-") and not head.startswith("--") else head
    if mode and set(mode) <= set("tvf") and "t" in mode:
        # Old style `jar tf x.jar [member...]`: only the archive and member names follow.
        return not any(a.startswith("-") for a in args[1:])
    # New style `jar --list --file x.jar` / `jar -t -f x.jar`
    listing = False
    for a in args:
        if a in ("--list", "-t"):
            listing = True
        elif a in ("--verbose", "-v", "--file", "-f") or a.startswith("--file="):
            continue
        elif a.startswith("-"):
            return False
    return listing


def _tar_letters(letters: str) -> bool | None:
    """A cluster of tar letters: None when it is not a listing shape, else whether it lists."""
    # In `-ftz` the f takes the following letters as the file name: not a shape this accepts.
    if not set(letters) <= set("tvfzjJ") or ("f" in letters and not letters.endswith("f")):
        return None
    return "t" in letters


def _tar_arg(a: str) -> bool | None:
    """One tar argument: None when it is not a listing shape, else whether it asks for a list."""
    if ":" in a:
        return None                        # tar takes `host:file` for a remote archive (over rsh)
    if a.startswith("--"):
        name = a.split("=", 1)[0]
        return name == "--list" if name in _TAR_LIST_LONG else None
    return _tar_letters(a[1:]) if a.startswith("-") and len(a) > 1 else False


def _tar_listing(args: list[str]) -> bool:
    if not args:
        return False
    rest, listing = list(args), False
    if not args[0].startswith("-"):        # old style, no dash: `tar tzf x.tgz`
        if not _tar_letters(args[0]):
            return False
        rest, listing = rest[1:], True
    for a in rest:
        found = _tar_arg(a)
        if found is None:
            return False
        listing = listing or found
    return listing


def _7z_listing(args: list[str]) -> bool:
    if not args or args[0] not in ("l", "t"):
        return False
    return all(a in ("-slt", "-ba", "-bd") for a in args[1:] if a.startswith("-"))


def listing(argv: list[str], program: Callable[[str], str]) -> bool:
    """Does this command only list or test an archive, extracting and writing nothing?"""
    if not argv:
        return False
    base, args = program(argv[0]), list(argv[1:])
    if base == "unzip":
        return _unzip_listing(args, zipinfo=False)
    if base == "zipinfo":
        return _unzip_listing(args, zipinfo=True)
    if base == "jar":
        return _jar_listing(args)
    if base == "tar":
        return _tar_listing(args)
    if base == "7z":
        return _7z_listing(args)
    return False


ARCHIVE_EXTRACT_OUTSIDE = (
    "Listing archives outside the workspace is allowed (unzip -l / jar tf); "
    "extracting them is not — copy the archive into the workspace first."
)
# Creating an archive (zip, tar -c ...) outside the workspace: a denial for the model, in English.
# The archive rule asks and an outside operand raises it one tier, so it is always a denial with
# no card version; only the ask for a cd that cannot be followed reaches a card (the _ZH text).
_CD_FOLLOWED = (
    "A cd in the same command is followed only when its path is a literal starting with "
    "./, ../ or / (after `;` or a newline the starting directory is checked as well, since "
    "the cd may fail); otherwise use paths relative to the workspace root.")
ARCHIVE_CREATE_OUTSIDE = "The archive output path resolves outside the workspace. " + _CD_FOLLOWED
ARCHIVE_INPUT_OUTSIDE = ("{path} (a file this archive command reads) resolves outside the "
                         "workspace. " + _CD_FOLLOWED)
ARCHIVE_CREATE_UNSURE_ZH = (
    "归档路径取决于同一条命令里无法静态确定的 cd；同一条命令里的 cd 只在字面量路径、"
    "且以 ./、../ 或 / 开头时才被跟踪（如 cd ./analysis/pkg），可改用这种写法或相对工作区根的路径"
)


def outputs(argv: list[str], program: Callable[[str], str]) -> tuple[str, ...]:
    """Candidate archive output paths written when creating an archive."""
    base, args = program(argv[0]), argv[1:]
    if base == "zip":
        first = next((a for a in args if not a.startswith("-")), None)
        return (first,) if first is not None else ()
    if base == "7z":
        return (args[1],) if len(args) > 1 and args[0] in ("a", "u") else ()
    if base in ("tar", "jar"):
        return bash_targets_operands.tar_archive_outputs(args)
    return ()


def creates(argv: list[str], program: Callable[[str], str]) -> bool:
    """Does this archive command create (or append to) an archive, rather than extract or list?"""
    base, args = program(argv[0]), argv[1:]
    shorts = bash_targets_operands.archive_short_flags(base, args)
    if base == "zip":
        return True
    if base == "tar":
        first = args[0] if args and not args[0].startswith("-") else ""
        return bool(set(first + shorts) & set("cru")) or any(
            a.split("=", 1)[0] in ("--create", "--append", "--update") for a in args)
    if base == "7z":
        return bool(args) and args[0] in ("a", "u")
    if base == "jar":
        mode = args[0].lstrip("-") if args else ""
        return mode[:1] in ("c", "u") or "--create" in args or "--update" in args
    if base == "cpio":
        return "o" in shorts or "--create" in args
    if base in ("gzip", "bzip2", "xz"):
        return not (set(shorts) & set("dltL") or {"--decompress", "--uncompress", "--list",
                                                  "--test"} & set(args))
    return False
