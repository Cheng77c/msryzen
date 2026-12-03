"""Was this pack's behaviour ever verified by a real run — and is that evidence
still about the pack installed here?

    <registry_root()>/
      tool-settings.json        which tools the user switched off
      pack-verification.json    this file: what a real run proved, and about what
      toolpacks/<name>/         the installed packs themselves

A sibling of `tool_settings.py`, with its read/write discipline (`file_lock.exclusive`
+ `os.replace`), the same way `agent/mcp/config.py` and `agent/hooks/user_hooks.py`
are siblings. Kept out of `tool-settings.json` for three reasons: that file is
rewritten whole on every switch, so any key added to it is silently dropped by
the next `set_enabled`; it records *user intent* while this records a *system
observation*; and a run can fail before anything is installed, which leaves no
pack directory to put the record in.

Not inside the pack directory either, which is the tempting place. A record that
travels with the pack turns "verified on this machine" into "verified", and
verification is machine-relative: a pack's interpreter may exist on
the host and not inside the sandbox. A portable verdict is worse than none.

Three states, not a boolean: the example ran and
passed, it ran and failed, or it never ran. "Never ran" folded into either of
the other two is how a pack that executed nothing came to report success.
"""
from __future__ import annotations

from . import bounded_walk

import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Any, Literal

from topdown_agent.common.atomic import write_json_atomic
from topdown_agent.platform_layer import file_lock

from . import tool_settings

SCHEMA_VERSION = 1
VERIFICATION_FILE = "pack-verification.json"

#: Bumped when the digest protocol below changes. An old digest is not wrong,
#: it is unreadable: a record written under another protocol cannot be compared
#: with one computed now, so it reads as "no matching evidence" rather than as
#: a mismatch. Stored per record, not per file, so one upgrade does not discard
#: every other pack's evidence.
#:
#: 2: the root directory's own mode joined the digest. Version 1 recorded the
#: mode of every subdirectory and of every file, and left out the one directory
#: that is not inside any other — so `chmod` on the pack root changed nothing.
DIGEST_VERSION = 2

SmokeState = Literal["passed", "failed", "skipped"]

#: Whether a record exists for a name, and whether we managed to find out.
#: `absent` is a determination — the record set was read and this name is not
#: in it. `unknown` is the absence of one: the file could not be read or could
#: not be understood, so the honest answer is that nobody looked successfully.
#: Kept apart from `SmokeState` on purpose: "not checked" and "checked, no
#: matching evidence" are different facts, and collapsing them is how a verdict
#: nobody earned gets rendered.
Presence = Literal["present", "absent", "unknown"]


def verification_path(root: Path | None = None) -> Path:
    return (root or tool_settings.registry_root()) / VERIFICATION_FILE


# ── what the evidence is about ──────────────────────────────────────────────


def digest_tree(root: Path) -> str | None:
    """A digest of everything in `root`, or None when it cannot be taken.

    None is not an error value to paper over: a tree that cannot be walked in
    full has no digest, and a caller that treats "no digest" as "no matching
    evidence" degrades to `skipped`. Silently skipping an unreadable file and
    returning a digest anyway would produce a verdict about a pack nobody read.

    What goes in, and why each part:

    * **every entry, not the declared ones.** The manifest names the binary and
      the outputs; the behaviour also depends on `scripts/`, `lib/`, and the
      `example/` the verdict was earned on. Filtering by the manifest would let
      the part that actually ran change without changing the digest.
    * **the permission bits.** `toolpacks.py` decides whether a bundled program
      is usable with `os.access(src, os.X_OK)`, so `chmod -x` changes behaviour
      while changing no byte.
    * **directories too**, so an empty one and its mode are covered.
    * **not** mtime, inode, or the absolute path. A copy is the same pack; the
      install location is recorded separately, as its own field. `copytree`
      happens to preserve mtime (`copy_function=copy2`), but a digest that
      depended on it would call a rewritten-then-restored file unchanged.

    Symlinks are refused rather than followed. `inspect` already rejects a pack
    containing them, but this must not lean on that: both `copytree` calls pass
    `symlinks=True`, and the pack root itself is `resolve()`d, so a link can be
    present in a tree this function is handed.
    """
    def _raise(err: OSError) -> None:
        raise err

    entries: list[list[Any]] = []
    try:
        # Both guards exist because the first version had neither and returned
        # a digest for a directory that was not there: `os.walk` defaults to
        # `onerror=None`, which *swallows* the failure and yields nothing, so
        # the loop below never ran and an empty entry list hashed cleanly. A
        # digest of nothing is the exact shape this function must not produce —
        # it would read as evidence about a pack no one could open.
        root_st = os.lstat(root)
        if not stat.S_ISDIR(root_st.st_mode):
            return None
        # The root is the one directory inside no other, so the walk below never
        # reaches it. Version 1 left it out and `chmod` on the pack root changed
        # nothing about the digest — the same blind spot the file modes are here
        # to close, one level up.
        entries.append(["dir", ".", stat.S_IMODE(root_st.st_mode)])
        for dirpath, dirnames, filenames in bounded_walk.walk(root, onerror=_raise,
                                                    followlinks=False):
            here = Path(dirpath)
            for name in sorted(dirnames) + sorted(filenames):
                p = here / name
                rel = p.relative_to(root).as_posix()
                st = p.lstat()
                # Behaviourally redundant with the `else` at the bottom, and
                # knowingly kept: `lstat` reports a link as neither ISDIR nor
                # ISREG, whatever it points at, so a link already falls through
                # to that branch and returns None. No fixture can separate the
                # two — deleting this line reddens nothing, and that is not a
                # missing test (rule ㊴ asks for separating data; here none
                # exists). It stays because it names the case at the point the
                # reader meets it, and because the `else` is about file *kinds*
                # while this is about a pointer out of the tree. It is not a
                # guard: if the `else` ever narrows, this must be re-checked.
                if stat.S_ISLNK(st.st_mode):
                    return None          # a link points outside what we hashed
                if stat.S_ISDIR(st.st_mode):
                    entries.append(["dir", rel, stat.S_IMODE(st.st_mode)])
                elif stat.S_ISREG(st.st_mode):
                    entries.append(["file", rel, stat.S_IMODE(st.st_mode),
                                    _file_digest(p)])
                else:
                    return None          # fifo, socket, device: not a pack file
    except OSError:
        return None
    entries.sort(key=lambda e: (e[1], e[0]))
    payload = json.dumps({"version": DIGEST_VERSION, "entries": entries},
                         ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


_CHUNK = 1 << 20


def _file_digest(path: Path) -> str:
    """The bytes as they are now.

    Deliberately not `runtime.provenance._hashed`: that one caches on
    (realpath, size, mtime_ns) for repeated provenance of the same raw file. A
    same-length rewrite that restores mtime hits that cache and returns the old
    digest — harmless for provenance of an immutable input, wrong for evidence
    that is supposed to notice the pack changed.
    """
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


# ── the record ──────────────────────────────────────────────────────────────


def read_all(root: Path | None = None) -> dict[str, Any]:
    """Every record, or an empty mapping. A missing or malformed file means no
    evidence, never an exception: a pack with no record is `skipped`, which is
    the honest answer when the file was lost."""
    try:
        text = verification_path(root).read_text(encoding="utf-8")
    except (FileNotFoundError, OSError):
        return {}
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        return {}
    if not isinstance(doc, dict) or doc.get("schema_version") != SCHEMA_VERSION:
        return {}
    packs = doc.get("packs")
    return packs if isinstance(packs, dict) else {}


def presence_of(name: str, root: Path | None = None) -> Presence:
    """Is there a record for this name — and did we manage to look?

    `read_all` answers a different question and answers it conservatively: it
    collapses "no file", "unreadable", and "malformed" into an empty mapping,
    which is right for `state_of` (all three mean "no evidence I can use") and
    wrong here. "I looked and there is none" and "I could not look" are
    different facts, and a caller that renders them the same way is telling the
    user something it does not know.

    A missing file is `absent`, not `unknown`: nothing has ever been recorded
    here, which is a determination, not a failure to make one.
    """
    path = verification_path(root)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return "absent"
    except OSError:
        return "unknown"
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        return "unknown"
    if not isinstance(doc, dict) or doc.get("schema_version") != SCHEMA_VERSION:
        return "unknown"
    packs = doc.get("packs")
    if not isinstance(packs, dict):
        return "unknown"
    return "present" if name in packs else "absent"


def record(name: str, *, state: SmokeState, digest: str | None,
           install_path: str, reasons: tuple[str, ...] = (),
           root: Path | None = None) -> None:
    """Write one pack's verdict, leaving every other record alone.

    Read-modify-write under an exclusive lock, landing through `os.replace`,
    exactly as `tool_settings.set_enabled` does — two packs registering at once
    both survive, and a reader sees either the old file or the new one.
    """
    base = root or tool_settings.registry_root()
    base.mkdir(parents=True, exist_ok=True)
    with file_lock.exclusive(base / f"{VERIFICATION_FILE}.lock"):
        packs = dict(read_all(base))
        packs[name] = {
            "state": state,
            "digest": digest,
            "digest_version": DIGEST_VERSION,
            "install_path": install_path,
            "reasons": list(reasons),
        }
        write_json_atomic(base / VERIFICATION_FILE, {"schema_version": SCHEMA_VERSION, "packs": packs}, sort_keys=True)


def unassessed(name: str, root: Path | None = None) -> dict[str, Any]:
    """The cheap answer: is there a record, without judging the pack.

    One JSON read, no bytes hashed. This is what a list of tools can afford:
    `/api/tools` describes every tool it can see, and `find_tools` describes
    every candidate that survived its filters, so anything paid here is paid
    per tool. Hashing a pack is proportional to its bytes — measured at roughly
    300 MB/s, which one 38 MB pack turns into 120 ms — so a list that verified
    each entry would spend seconds before showing anything.

    It deliberately cannot say `passed`. A recorded verdict describes the bytes
    it was taken on, and this function has not looked at the current bytes; a
    list that showed the stored verdict would be claiming a pack is verified
    when all it knows is that something once was.
    """
    return {"kind": "unassessed", "record_presence": presence_of(name, root)}


def assess(name: str, install_dir: Path, root: Path | None = None) -> dict[str, Any]:
    """The authoritative answer, paid for by re-reading the pack.

    Call this where a decision is made — showing one tool's detail, and again
    before actually running it. Not reusable: a `passed` obtained when the
    detail page was opened says nothing about the bytes a run will execute,
    because nothing stops the directory changing in between.

    The two shapes are a closed union, never a state plus a flag. `unassessed`
    cannot carry a verdict and `assessed` always carries its basis, so no
    caller can render "we did not look" as "we looked and it was fine". Two
    adjacent field names would not survive: the next person merges them.
    """
    rec = read_all(root).get(name)
    return {
        "kind": "assessed",
        "state": state_of(name, install_dir, root),
        "basis": {
            "digest": digest_tree(install_dir),
            "digest_version": DIGEST_VERSION,
            "install_path": str(install_dir),
            # What the record claimed, so a mismatch can be shown as one rather
            # than as a bare `skipped`. None when there was nothing to compare.
            "recorded_digest": rec.get("digest") if isinstance(rec, dict) else None,
            "recorded_version": rec.get("digest_version") if isinstance(rec, dict) else None,
        },
    }


def forget(name: str, root: Path | None = None) -> None:
    """Drop one pack's record, under the same lock as writing one.

    Deleting a pack is the one reachable way a later pack could inherit an
    older verdict: registration refuses a name that is already installed
    (`user_packs.inspect`), so the only route to reusing a name is to remove it
    first. Closing that here costs one write at delete time; the alternative —
    re-hashing on every read — was measured at roughly 300 MB/s, which a list
    of tools pays per tool.

    A name that was never recorded is not an error: this says "there is no
    record for this name now", which is already true.
    """
    base = root or tool_settings.registry_root()
    path = base / VERIFICATION_FILE
    if not path.exists():
        return
    with file_lock.exclusive(base / f"{VERIFICATION_FILE}.lock"):
        packs = dict(read_all(base))
        if name not in packs:
            return
        del packs[name]
        write_json_atomic(path, {"schema_version": SCHEMA_VERSION, "packs": packs}, sort_keys=True)


def state_of(name: str, install_dir: Path, root: Path | None = None) -> SmokeState:
    """What the evidence says about *the pack sitting here now*.

    Anything less than a match reads as `skipped`, never as the stored verdict:
    a record is evidence about the bytes it was taken on, so a pack that has
    been replaced under the same name has no evidence, not an inherited pass.
    That is the whole reason the digest is stored — `passed` keyed by name alone
    would let a new pack inherit an old pass.
    """
    rec = read_all(root).get(name)
    if not isinstance(rec, dict):
        return "skipped"
    if rec.get("digest_version") != DIGEST_VERSION:
        return "skipped"            # written under another protocol: unreadable
    if rec.get("install_path") != str(install_dir):
        return "skipped"
    stored = rec.get("digest")
    if not stored or stored != digest_tree(install_dir):
        return "skipped"
    state = rec.get("state")
    return state if state in ("passed", "failed", "skipped") else "skipped"
