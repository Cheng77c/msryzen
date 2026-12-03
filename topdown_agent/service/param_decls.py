"""Which script parameters a skill declares as affecting results.

A skill lists them in its frontmatter, as flat string keys under ``metadata``
(the Agent Skills spec only allows string values there):

    scripts.<script file>.result-params: "--ppm, --charges"
    scripts.<script file>.context-dependent: "--genes"      (optional)
    scripts.<script file>.note: "one sentence"               (optional)

`sandbox.build_bwrap_argv` hands the summary to the sandboxed interpreter as
JSON in ``TD_PARAM_DECLS``; `pyhooks/sitecustomize.py` reads it. Built per
command from the skills in scope, so nothing is shared between threads.
"""
from __future__ import annotations

import json
import logging
import re

logger = logging.getLogger(__name__)

PREFIX = "scripts."
_KEYS = {"result-params": "result", "context-dependent": "context", "note": "note"}
_KEY_RE = re.compile(r"^scripts\.(?P<script>.+)\.(?P<field>result-params|context-dependent|note)$")
# One environment value; a deployment with this many declarations has a problem
# the echo cannot help with.
MAX_JSON_CHARS = 32_000


def _flags(value: str) -> list[str]:
    return [f.strip() for f in str(value).split(",") if f.strip().startswith("-")]


def declarations(manifests) -> dict[str, dict]:
    """``{script file: {"result": [...], "context": [...], "note": str}}``.

    A script name two skills declare differently is dropped: the hook knows a
    script by its file name only, and guessing which skill ran it would print
    the wrong list.
    """
    found: dict[str, dict] = {}
    clashes: set[str] = set()
    for manifest in manifests:
        per_script: dict[str, dict] = {}
        for key, value in manifest.metadata.items():
            m = _KEY_RE.match(key)
            if not m:
                continue
            entry = per_script.setdefault(m["script"], {})
            field = _KEYS[m["field"]]
            entry[field] = " ".join(str(value).split()) if field == "note" else _flags(value)
        for script, entry in per_script.items():
            if not entry.get("result"):
                continue  # undeclared: nothing is echoed for this script
            if script in found and found[script] != entry:
                clashes.add(script)
            found[script] = entry
    for script in clashes:
        found.pop(script, None)
    return found


def declarations_json() -> str:
    """The JSON for ``TD_PARAM_DECLS`` ("" when no skill declares anything)."""
    try:
        from topdown_agent.runtime import skills
        found = declarations(skills.discover().values())
        text = json.dumps(found, ensure_ascii=False, sort_keys=True, separators=(",", ":")) if found else ""
        return text if len(text) <= MAX_JSON_CHARS else ""
    except Exception:  # supplementary: never stop a command from starting
        logger.debug("param declarations unavailable", exc_info=True)
        return ""
