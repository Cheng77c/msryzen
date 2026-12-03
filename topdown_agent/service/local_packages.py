"""Package command semantics, independent of approval and process isolation."""
from __future__ import annotations

import re
from pathlib import PurePath


def _local(value):
    if "://" in value:
        return value.startswith("file:///")
    if any(c in value for c in ("$", "`", "@")) or value.startswith("~"):
        return False
    return (value in (".", "..") or value.startswith(("./", "../", "/", "\\"))
            or bool(re.match(r"^[A-Za-z]:[/\\]", value))
            or value.lower().endswith((".whl", ".tar.gz", ".zip", ".tgz")))


def classify(argv, *, module_tail=None):
    """readonly / local / network; unproven source options stay network.

    Local pip install/wheel requires --no-index and explicit local artefacts.
    Requirements files and unresolved package names are deliberately not treated
    as proof of local origin. Build/Requires-Dist dependencies still resolve only
    against local wheels, inside the ordinary network-free runtime.
    """
    if not argv:
        return "network"
    base = PurePath(argv[0]).name.lower().removesuffix(".exe")
    args = list(module_tail if module_tail is not None else argv[1:])
    if module_tail is not None:
        base = "pip"
    if args in (["--version"], ["-V"], ["--help"], ["-h"]):
        return "readonly"
    if not args:
        return "network"
    if base in ("pip", "pip3"):
        while args and args[0] in ("--isolated", "--disable-pip-version-check"):
            args.pop(0)
        if args and args[0] == "list" and any(t.split("=", 1)[0] in
                ("--outdated", "-o", "--uptodate", "-u") for t in args[1:]):
            return "network"
        if args and args[0] in ("list", "show", "check", "freeze", "debug", "help"):
            return "readonly"
        if not args or args[0] not in ("install", "wheel"):
            return "network"
        if "--no-index" not in args:
            return "network"
        booleans = {"--no-index", "--no-build-isolation", "--no-deps", "--no-cache-dir",
                    "--disable-pip-version-check", "--isolated", "--ignore-installed",
                    "--upgrade", "-U", "--force-reinstall", "--use-pep517",
                    "--prefer-binary", "--no-warn-script-location", "--no-compile",
                    "--break-system-packages", "-q", "-v", "-vv", "-vvv"}
        local_options = {"--target", "-t", "--prefix", "--root", "--wheel-dir", "-w",
                         "--find-links", "-f", "--editable", "-e", "--cache-dir"}
        sources = []
        i = 1
        while i < len(args):
            token = args[i]
            option, sep, value = token.partition("=")
            if token in booleans:
                i += 1
                continue
            if option in local_options:
                if not sep:
                    i += 1
                    if i >= len(args):
                        return "network"
                    value = args[i]
                if not _local(value):
                    return "network"
                if option in ("--editable", "-e"):
                    sources.append(value)
            elif token.startswith("-") or not _local(token):
                return "network"
            else:
                sources.append(token)
            i += 1
        return "local" if sources else "network"
    inspections = {"conda": {"list", "info"}, "mamba": {"list", "info"},
                   "micromamba": {"list", "info"}, "npm": {"list", "ls", "root"},
                   "pnpm": {"list", "ls"}, "yarn": {"list"}, "gem": {"list"}}
    return "readonly" if args[0] in inspections.get(base, ()) else "network"


def failure_note(command, text):
    missing = re.findall(r"No module named ['\"]([^'\"]+)['\"]", text)
    missing += re.findall(r"No matching distribution found for ([^\r\n]+)", text)
    missing += re.findall(r"Could not find a version that satisfies the requirement ([^\r\n]+)", text)
    if not missing:
        return ""
    return ("\nDependency preparation: missing components: " + "; ".join(dict.fromkeys(missing))
            + ". Attempted command/local source paths: " + command
            + ". Prepare compatible local wheels, including build requirements, or use an "
              "environment with these components already installed; retry with --no-index "
              "and local --find-links. This reports dependency resolution, not a completed build.")
