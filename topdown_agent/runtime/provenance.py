"""RO-Crate provenance for a finished run (design §10.5).

``<group_dir>/ro-crate-metadata.json`` describes one workflow run as a
Process Run Crate 0.6: one ``CreateAction`` per step, pointing at the program
(``SoftwareApplication``), the inputs as given (with sha256) and the claimed
outputs. Files are referenced, never copied. A node run outside any workflow
gets the same file in its own directory.

Hand-written JSON-LD rather than ro-crate-py: the crate is one small file with
fixed fields. Built only from the run records under ``.run/``, so it can be
rebuilt at any time. Sync throughout — call through ``asyncio.to_thread``; the
writers swallow their own failure, because provenance must never fail the run
it describes.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import stat
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

from topdown_agent.runtime import run_records
from topdown_agent.service import beneath_io

logger = logging.getLogger(__name__)

CRATE_NAME = "ro-crate-metadata.json"
_CONTEXT = "https://w3id.org/ro/crate/1.1/context"
_CRATE_SPEC = "https://w3id.org/ro/crate/1.1"
_PROFILE = "https://w3id.org/ro/wfrun/process/0.6"
_COMPLETED = "http://schema.org/CompletedActionStatus"
_FAILED = "http://schema.org/FailedActionStatus"
_CHUNK = 1 << 20


@lru_cache(maxsize=4096)
def _digest(real: str, size: int, mtime_ns: int) -> str:
    # size and mtime_ns are part of the cache key: a rewritten file hashes anew.
    h = hashlib.sha256()
    with open(real, "rb") as fh:
        while chunk := fh.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _hashed(path: str | Path) -> tuple[str, int] | None:
    """(sha256, size) of a regular file, or None when there is none. Cached on
    (realpath, size, mtime_ns): a raw file many runs read is hashed once."""
    real = os.path.realpath(path)
    try:
        st = os.stat(real)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    return _digest(real, st.st_size, st.st_mtime_ns), st.st_size


def _read_run_json(node_dir: str | Path, name: str) -> dict[str, Any]:
    try:
        return json.loads(beneath_io.read_text(node_dir, f".run/{name}"))
    except FileNotFoundError:
        return {}


def _file_id(path: str, base: Path) -> str:
    """Relative inside the crate, a file:// URI outside it. One rule for inputs
    and results, so a step's input is the same entity as the upstream result."""
    p = Path(path)
    try:
        return p.relative_to(base).as_posix()
    except ValueError:
        return Path(os.path.abspath(p)).as_uri()


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)


def _add(entities: dict[str, dict[str, Any]], entity: dict[str, Any]) -> None:
    have = entities.setdefault(entity["@id"], {})
    for key, value in entity.items():
        have.setdefault(key, value)


def _add_distinct(entities: dict[str, dict[str, Any]], entity: dict[str, Any],
                  *keys: str) -> str:
    """Add ``entity`` and return the @id it ended up under. The same @id with a
    different value for any of ``keys`` (the sha256 of a file another run wrote
    over, another build of a program) is another entity — it gets its own @id
    from the value, never the first one's. A value the other side lacks is no
    conflict: the two describe the same thing, one in more detail."""
    have = entities.get(entity["@id"])
    if have is not None and any(have.get(k) and entity.get(k) and have[k] != entity[k]
                                for k in keys):
        # The tag is made from the whole identity (every key), so versions 1, 2, 3
        # of one program each get their own entity and a repeat finds its own.
        tag = hashlib.sha256(json.dumps([entity.get(k) for k in keys]).encode()).hexdigest()[:12]
        entity = {**entity, "@id": f"{entity['@id']}#{tag}"}
        have = entities.get(entity["@id"])
    if have is not None and have.get("sha256") and not entity.get("sha256"):
        entity = {k: v for k, v in entity.items() if k != "runtimeCollected"}
    _add(entities, entity)
    if entity.get("sha256"):
        entities[entity["@id"]].pop("runtimeCollected", None)
    return entity["@id"]


def _action(entities: dict[str, dict[str, Any]], base: Path, *, step_id: str, tool: str,
            node_id: str | None, node_dir: str | Path, status: str | None,
            error: str | None) -> dict[str, Any]:
    execution = _read_run_json(node_dir, "execution.json")
    state = _read_run_json(node_dir, "status.json")
    observation = execution.get("observation") or {}

    software_id = f"#software-{tool}"
    software: dict[str, Any] = {"@id": software_id, "@type": "SoftwareApplication", "name": tool}
    version = (observation.get("env") or {}).get("tool_version")
    if version:
        software["softwareVersion"] = str(version)
    # Digests come from the run's own manifest, taken when it closed: a crate
    # rebuilt later states those, not the files as they are now. A run that
    # recorded none says so (runtimeCollected false) and gets no sha256 — never
    # one made up from today's file.
    manifest = run_records.read_manifest(node_dir, execution.get("manifest"))
    by_path = {e.get("path"): e for k in ("inputs", "outputs")
               for e in (manifest or {}).get(k) or []}
    collected = manifest is not None
    binary = (manifest or {}).get("binary") or {}
    if binary.get("sha256"):
        software["sha256"] = binary["sha256"]
    if not collected and execution.get("binary"):
        software["runtimeCollected"] = False
    software_id = _add_distinct(entities, software, "sha256", "softwareVersion")

    action_id = f"#run-{node_id or step_id}"
    objects: list[dict[str, str]] = []
    for raw in execution.get("inputs") or []:
        entity: dict[str, Any] = {"@id": _file_id(raw, base), "@type": "File"}
        got = by_path.get(raw) or {}
        if got.get("sha256"):
            entity["sha256"], entity["contentSize"] = got["sha256"], got["size"]
        else:
            entity["runtimeCollected"] = False
        objects.append({"@id": _add_distinct(entities, entity, "sha256")})
    values = sorted((execution.get("params_effective") or {}).items())
    if "argv" in execution:
        values.append(("argv", execution["argv"]))
    for name, value in values:
        pid = f"{action_id}-{name}"
        _add(entities, {"@id": pid, "@type": "PropertyValue", "name": name, "value": _text(value)})
        objects.append({"@id": pid})

    results: list[dict[str, str]] = []
    for out in observation.get("outputs") or []:
        path = out.get("path")
        if not path or out.get("exists") is False or run_records.RUN_SUBDIR in Path(path).parts:
            continue
        is_dir = out.get("kind") == "directory"
        fid = _file_id(path, base).rstrip("/") + ("/" if is_dir else "")
        out_entity: dict[str, Any] = {"@id": fid, "@type": "Dataset" if is_dir else "File"}
        got = by_path.get(path) or {}
        if got.get("sha256"):
            out_entity["sha256"], out_entity["contentSize"] = got["sha256"], got["size"]
        else:
            out_entity["runtimeCollected"] = False
        results.append({"@id": _add_distinct(entities, out_entity, "sha256")})

    status = state.get("status") or status
    action: dict[str, Any] = {
        "@id": action_id, "@type": "CreateAction", "name": f"{tool} ({step_id})",
        "instrument": {"@id": software_id}, "object": objects, "result": results,
        "actionStatus": _COMPLETED if status == "COMPLETED" else _FAILED,
    }
    if state.get("started_at"):
        action["startTime"] = state["started_at"]
    if state.get("finished_at"):
        action["endTime"] = state["finished_at"]
    if status != "COMPLETED" and (error or state.get("error_message")):
        action["error"] = error or state["error_message"]
    return action


def _crate(base: Path, name: str, date: str | None, steps: list[dict[str, Any]]) -> dict[str, Any]:
    entities: dict[str, dict[str, Any]] = {}
    actions = [_action(entities, base, **step) for step in steps]
    parts: list[dict[str, str]] = []
    for action in actions:
        parts.extend(r for r in action["result"] if r not in parts)
    root: dict[str, Any] = {
        "@id": "./", "@type": "Dataset", "name": name,
        "description": f"Process run of {name}",
        "conformsTo": {"@id": _PROFILE},
        "mentions": [{"@id": a["@id"]} for a in actions],
        "hasPart": parts,
    }
    if date:
        root["datePublished"] = date
    return {
        "@context": _CONTEXT,
        "@graph": [
            {"@id": CRATE_NAME, "@type": "CreativeWork",
             "conformsTo": {"@id": _CRATE_SPEC}, "about": {"@id": "./"}},
            root,
            {"@id": _PROFILE, "@type": "CreativeWork",
             "name": "Process Run Crate", "version": "0.6"},
            *actions,
            *entities.values(),
        ],
    }


def build_crate(base: str | Path, *, workspace_root: str | Path | None = None) -> dict[str, Any]:
    """The crate for a workflow directory, from ``<base>/.run/run.json`` and
    each step's ``.run/``. Raises when run.json is missing or unreadable."""
    with beneath_io.anchor_scope(workspace_root):
        base = Path(base)
        manifest = json.loads(beneath_io.read_text(base, ".run/run.json"))
        steps = [
            {"step_id": e["step_id"], "tool": e["tool"], "node_id": e.get("node_id"),
             "node_dir": e["output_dir"], "status": e.get("status"), "error": e.get("error")}
            for e in manifest.get("steps") or [] if e.get("output_dir")
        ]
        name = manifest.get("template_id") or base.name
        return _crate(base, name, manifest.get("finished_at") or manifest.get("started_at"), steps)


def build_node_crate(node_dir: str | Path, *, workspace_root: str | Path | None = None) -> dict[str, Any]:
    """The crate for one node run outside any workflow: itself as the only step."""
    with beneath_io.anchor_scope(workspace_root):
        node_dir = Path(node_dir)
        state = json.loads(beneath_io.read_text(node_dir, ".run/status.json"))
        tool = state.get("tool") or node_dir.name
        step = {"step_id": state.get("node_id") or node_dir.name, "tool": tool,
                "node_id": state.get("node_id"), "node_dir": node_dir,
                "status": state.get("status"), "error": None}
        return _crate(node_dir, tool, state.get("finished_at"), [step])


def _write(directory: Path, build: Callable[[Path], dict[str, Any]]) -> Path | None:
    try:
        crate = build(directory)
        beneath_io.ensure_root_dir(directory)
        beneath_io.write_json_atomic(directory, CRATE_NAME, crate)
        return directory / CRATE_NAME
    except Exception as exc:  # noqa: BLE001 — provenance must never fail a run
        logger.warning("ro-crate not written for %s: %s", directory, exc)
        return None


def write_crate(base: str | Path, *, workspace_root: str | Path | None = None) -> Path | None:
    """Write ``<base>/ro-crate-metadata.json``; None (and a warning) on failure."""
    with beneath_io.anchor_scope(workspace_root):
        return _write(Path(base), build_crate)


def write_node_crate(node_dir: str | Path, *, workspace_root: str | Path | None = None) -> Path | None:
    """Write the single-node crate into the node directory. A missing directory
    is left missing: the node never ran, so there is nothing to describe."""
    node_dir = Path(node_dir)
    if not node_dir.is_dir():
        return None
    with beneath_io.anchor_scope(workspace_root):
        return _write(node_dir, build_node_crate)
