"""User-name and path redaction, one implementation (P5 design §4.4).

Shared by the environment fingerprint (``env_fingerprint``) and, later, the
diagnostics bundle and log export. Pure string work: no filesystem access, so
Windows forms (drive letters, UNC, ``\\\\?\\``, 8.3 short names) redact the same
on any host.

Rules
* Matching strings (user name, home directory, host name) live in memory only.
* A path is split into components; only whole components are compared (casefold,
  NFC), never substrings. A user name shorter than 3 characters is not matched by
  name, only through the home-directory prefix.
* Root classes: workspace root -> ``<ws>``, application root -> ``<app>``, home ->
  ``~``. A user directory (``Users/<name>``, ``home/<name>``) whose name is the
  user, or its 8.3 short form, is home. Any other absolute path keeps the drive
  letter only and becomes ``<path>``. A UNC server and share become ``<unc>``.
* A relative path keeps its components; user-named components become ``<user>``.
* Parent traversal, drive-relative paths and unknown device roots become
  ``<path>`` in their entirety. URL encoding is decoded first, at most 4 layers; deeper nesting is ``<path>``.
* File names are components too, so a file called ``chengxi.txt`` keeps its name
  only when it is not exactly the user name (trade-off: a user name embedded in a
  longer file name is not replaced).
"""
from __future__ import annotations

import getpass
import os
import re
import socket
import unicodedata
from typing import Iterable, Sequence
from urllib.parse import unquote

MIN_NAME_LEN = 3
MAX_DECODE_LAYERS = 4


def decode_layers(s: str, limit: int = MAX_DECODE_LAYERS) -> tuple[str, bool]:
    """URL-decode up to ``limit`` layers; False when more layers would still decode.

    Bounded so the cost is linear in the input length, not in its nesting depth.
    """
    for _ in range(limit):
        decoded = unquote(s)
        if decoded == s:
            return s, True
        s = decoded
    return s, unquote(s) == s
_SHORT = re.compile(r"^([^~]+)~\d+(\.[^.]*)?$")
_DRIVE = re.compile(r"^([A-Za-z]):(?:/|$)")
_WSL = re.compile(r"^/mnt/([A-Za-z])(?:/|$)")
_USER_PARENTS = {"users", "home"}
_KEY_VALUE = re.compile(r"^(-{1,2}[^\s=]+)=(.*)$", re.S)
# Substrings of free text that look like paths.
_TEXT_PATH = re.compile(
    r"(?:file:///[^\s\"'<>|]+"
    r"|(?:\\\\\?\\|\\\\\.\\)?[A-Za-z]:[\\/][^\s\"'<>|]*"
    r"|\\\\[^\s\"'<>|]+"
    r"|/mnt/[A-Za-z]/[^\s\"'<>|]*"
    r"|/(?:home|Users|root|tmp|var|opt|data|share)(?:/[^\s\"'<>|]+)+)")


def _key(s: str) -> str:
    return unicodedata.normalize("NFC", s).casefold()


def _split(path: str) -> list[str]:
    return [c for c in path.replace("\\", "/").split("/") if c not in ("", ".")]


def _looks_like_path(s: str) -> bool:
    return bool(s.startswith(("/", "\\", "file:", "~")) or _DRIVE.match(s) or "\\" in s
                or ("/" in s and not s.startswith(("http:", "https:"))) or "%2F" in s.upper()
                or "%5C" in s.upper())


class Redactor:
    def __init__(self, *, usernames: Iterable[str] = (), home: str | None = None,
                 workspace: str | None = None, app_root: str | None = None,
                 hostnames: Iterable[str] = ()) -> None:
        self._names = {_key(n) for n in usernames if n}
        self._long_names = {n for n in self._names if len(n) >= MIN_NAME_LEN}
        self._hosts = {_key(h) for h in hostnames if h}
        self._roots: list[tuple[str, list[str], str]] = []
        for raw, label in ((workspace, "<ws>"), (app_root, "<app>"), (home, "~")):
            if raw:
                kind, comps = self._root_of(self._prep(raw))
                if comps:
                    self._roots.append((kind.upper(), [_key(c) for c in comps], label))
        # Longest root first, so a workspace inside the home directory wins.
        self._roots.sort(key=lambda r: -len(r[1]))
        # A home directory's last component is a user name too.
        for _, comps, label in self._roots:
            if label == "~":
                self._names.add(comps[-1])
                if len(comps[-1]) >= MIN_NAME_LEN:
                    self._long_names.add(comps[-1])

    @classmethod
    def from_env(cls, *, workspace: str | None = None, app_root: str | None = None) -> "Redactor":
        """Names come from the account and the environment; they stay in memory."""
        names: list[str] = []
        try:
            names.append(getpass.getuser())
        except Exception:  # noqa: BLE001
            pass
        home = os.environ.get("USERPROFILE") or os.environ.get("HOME") or None
        names += [os.environ.get("USERNAME", ""), os.environ.get("USER", "")]
        try:
            host = socket.gethostname()
        except OSError:
            host = ""
        return cls(usernames=names, home=home, workspace=workspace, app_root=app_root,
                   hostnames=(host,))

    # -- parsing -------------------------------------------------------------

    @staticmethod
    def _prep(raw: str) -> str:
        s, settled = decode_layers(raw.strip())
        if not settled:
            return "<path>"
        if s.lower().startswith("file:"):
            s = s[5:]
            if s.startswith("///"):
                s = s[3:]
                s = s if _DRIVE.match(s) else "/" + s
        return s

    @staticmethod
    def _root_of(s: str) -> tuple[str, list[str]]:
        """Root and components; '<path>' marks an unclassifiable path."""
        n = s.replace("\\", "/")
        if ".." in _split(n):
            return "<path>", []
        for pre in ("//?/UNC/", "//./UNC/"):
            if n.upper().startswith(pre.upper()):
                parts = _split(n[len(pre):])
                return "<unc>", parts[2:]
        if n.startswith(("//?/", "//./")):
            n = n[4:]
            if not re.match(r"^[A-Za-z]:/", n):
                return "<path>", []
        elif n.startswith("//") and not n.startswith("///"):
            parts = _split(n)
            return "<unc>", parts[2:]
        if re.match(r"^[A-Za-z]:", n) and not re.match(r"^[A-Za-z]:/", n):
            return "<path>", []
        m = _DRIVE.match(n)
        if m:
            return m.group(1).upper() + ":", _split(n[2:])
        m = _WSL.match(n)
        if m:
            return m.group(1).upper() + ":", _split(n[6:])
        if n.startswith("/"):
            return "/", _split(n)
        return "", _split(n)

    # -- name matching -------------------------------------------------------

    def _is_user(self, comp: str) -> bool:
        k = _key(comp)
        if k in self._long_names:
            return True
        m = _SHORT.match(k)
        if m:
            stem = m.group(1)
            for name in self._long_names:
                squeezed = name.replace(" ", "")
                if squeezed.startswith(stem) and len(stem) >= 2:
                    return True
        return False

    def _clean(self, comps: Sequence[str]) -> list[str]:
        out = []
        for c in comps:
            if self._is_user(c):
                out.append("<user>")
            elif _key(c) in self._hosts:
                out.append("<host>")
            else:
                out.append(c)
        return out

    # -- public --------------------------------------------------------------

    def path(self, raw: str) -> str:
        """The path with user, home, workspace and application roots replaced."""
        if not raw:
            return raw
        kind, comps = self._root_of(self._prep(raw))
        if kind == "<path>":
            return "<path>"
        if not kind:                                    # relative
            return "/".join(self._clean(comps)) or raw
        keys = [_key(c) for c in comps]
        sep_prefix = "" if kind == "/" else kind
        for rkind, rk, label in self._roots:
            if rkind == kind.upper() and len(keys) >= len(rk) and keys[:len(rk)] == rk:
                return "/".join([label, *self._clean(comps[len(rk):])])
        # <drive>/Users/<user>, /home/<user>, <unc>/Users/<user>: the home directory.
        base = 1 if comps and keys[0] in _USER_PARENTS else 0
        if base and len(comps) >= 2 and self._is_user(comps[1]):
            home = "/".join(["~", *self._clean(comps[2:])])
            return f"<unc>/{home}" if kind == "<unc>" else home
        if kind == "/":
            return "/<path>"
        return f"{sep_prefix}/<path>"

    def argv(self, args: Iterable[str]) -> list[str]:
        """Command-line arguments: a path argument, or the value of ``--key=path``."""
        out = []
        for a in args:
            m = _KEY_VALUE.match(a)
            if m and _looks_like_path(m.group(2)):
                out.append(f"{m.group(1)}={self.path(m.group(2))}")
            elif _looks_like_path(a):
                out.append(self.path(a))
            else:
                out.append(a)
        return out

    def text(self, s: str) -> str:
        """Free text: every path-shaped substring goes through ``path``."""
        return _TEXT_PATH.sub(lambda m: self.path(m.group(0)), s)
