"""Read the advertised options of a configured executable."""

from __future__ import annotations

import re
import subprocess


_OPTION = re.compile(r"(?<![\w-])(?:--[A-Za-z][\w-]*|-[A-Za-z])(?![\w-])")


class ObservedOptions(frozenset):
    """Options seen in help; absence from this set is not a capability declaration."""


def read_help_options(binary: str, env: dict[str, str] | None) -> ObservedOptions | None:
    result = subprocess.run([binary, "--help"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", timeout=5, env=env, check=False)
    options = set(_OPTION.findall(result.stdout or ""))
    has_usage = bool(re.search(r"\busage\s*:", result.stdout or "", re.I))
    if options and (result.returncode == 0 or (result.returncode == 1 and has_usage)):
        return ObservedOptions(options)
    return None
