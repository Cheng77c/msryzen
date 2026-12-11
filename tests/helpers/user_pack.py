"""Test helper for creating pack_schema 1 user and workspace tool packs."""
from __future__ import annotations

import copy
import shutil
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import yaml

_DEFAULT_BINARY = sys.executable if sys.platform == "win32" else "/bin/true"

#: Flat fixture key -> (meta section, key); section None is the top level.
_FLAT_PLACE: dict[str, tuple[str | None, str]] = {
    "name": (None, "name"), "version": (None, "version"), "label": (None, "label"),
    "summary": (None, "summary"), "family": (None, "family"),
    "supported_input_extensions": (None, "supported_input_extensions"),
    "positional_roles": (None, "positional_roles"), "required_any": (None, "required_any"),
    "identity_policy": (None, "identity_policy"), "multi_parent": (None, "multi_parent"),
    "inputs": (None, "inputs"), "outputs": (None, "outputs"),
    "default_binary": ("binary", "program"), "launcher": ("binary", "launcher"),
    "runtime": ("binary", "runtime"), "java_launched": ("binary", "java_launched"),
    "network": ("requires", "network"),
    "keeps_input_directories": ("staging", "keeps_input_directories"),
    "copy_reason": ("staging", "copy_reason"),
    "modifies_inputs": ("staging", "modifies_inputs"),
    "staged_input_indexes": ("staging", "staged_input_indexes"),
    "auto_fanout_inputs": ("fanout", "auto_inputs"),
    "fanout_blocked_by_params": ("fanout", "blocked_by_params"),
    "fanout_with_upstream": ("fanout", "with_upstream"),
    "reuse_completed_runs": ("reuse", "completed_runs"),
    "reuse_blocked_by_params": ("reuse", "blocked_by_params"),
    "accept_nonzero_exit_if_output_valid": ("success", "accept_nonzero_if_outputs"),
    "exit_code_is_hash": ("success", "exit_code_is_hash"),
    "failure_sources": ("success", "failure_sources"),
    "tty_output": ("progress", "tty"),
    "invariant_globalization": ("dotnet", "invariant_globalization"),
}
_FLAT_PARAM_KEYS = {"primary": "core", "min_value": "min", "max_value": "max"}
_FLAT_SKIP = {"schema_version", "params", "command", "adapter", "expected_output_patterns"}


def _flat_run(data: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    extra: dict[str, Any] = {}
    if isinstance(data.get("command"), dict):
        cmd = dict(data["command"])
        contract = cmd.pop("contract", None) or {}
        config = cmd.pop("config", None)
        run: dict[str, Any] = {"kind": "argv", "argv": cmd}
        if config is not None:
            run["config"] = config
        if contract.get("checks") is not None:
            extra["success"] = {"checks": contract["checks"]}
        if contract.get("facts") is not None:
            extra["facts"] = contract["facts"]
        return run, extra
    adapter = data.get("adapter")
    if isinstance(adapter, dict) and adapter.get("kind") == "steps":
        return {"kind": "steps", "steps": {k: v for k, v in adapter.items() if k != "kind"}}, extra
    if isinstance(adapter, dict) and adapter.get("kind") in ("argv", "config_file"):
        cmd = {k: v for k, v in adapter.items() if k not in ("kind", "config")}
        run = {"kind": "argv", "argv": cmd}
        if adapter.get("config") is not None:
            run["config"] = adapter["config"]
        return run, extra
    return ({"kind": adapter.get("kind")} if isinstance(adapter, dict) else {"kind": "hooks"}), extra


def _typed_slot(role: str, extensions: list[str]) -> dict[str, Any]:
    from topdown_agent.service import artifact_types

    table = artifact_types.load()
    wanted = [e.lower() for e in extensions]
    kind = next(
        (k for k, t in table.items() if "." not in k and wanted and wanted[0] in [x.lower() for x in t.extensions]),
        "file",
    )
    return {"role": role, "type": kind, "extensions": list(extensions)}


def _flat_slots(data: dict[str, Any]) -> list[dict[str, Any]]:
    cmd = data.get("command") or data.get("adapter") or {}
    raw = cmd.get("inputs") if isinstance(cmd, dict) else None
    if isinstance(raw, list):
        return [
            _typed_slot(s["role"], list(s.get("extensions") or ()))
            for s in raw if isinstance(s, dict) and "role" in s
        ] or [{"role": "input"}]
    if isinstance(raw, dict):
        return [_typed_slot(g, list((c or {}).get("suffixes") or ())) for g, c in raw.items()] or [{"role": "input"}]
    return [_typed_slot("input", list(data.get("supported_input_extensions") or ()))]


def _normalize_flat_sections(data: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(data, dict) or data.get("schema_version") == 2:
        return data
    out: dict[str, Any] = {"schema_version": 2}
    for key, value in data.items():
        if key in _FLAT_SKIP:
            continue
        section, field = _FLAT_PLACE.get(key, (None, key))
        if section is None:
            out[field] = value
        else:
            out.setdefault(section, {})[field] = value
    out.setdefault("label", str(data.get("name", "")))
    out.setdefault("summary", "")
    out.setdefault("family", [])
    out.setdefault("supported_input_extensions", [])
    if "params" in data:
        out["params"] = (
            [{_FLAT_PARAM_KEYS.get(k, k): v for k, v in p.items()} if isinstance(p, dict) else p
             for p in data["params"]]
            if isinstance(data["params"], list) else data["params"]
        )
    out["run"], extra = _flat_run(data)
    for section, values in extra.items():
        if section != "facts":
            out.setdefault(section, {}).update(values)
        else:
            out["facts"] = values
    if "outputs" not in out and data.get("expected_output_patterns") is not None:
        out["outputs"] = [{"pattern": p} for p in data["expected_output_patterns"] or ()]
    if "inputs" not in out:
        out["inputs"] = _flat_slots(data)
    return out


def clone_pack_fixture(
    src_suite: Path,
    dst_root: Path,
    mutate: Callable[[dict[str, Any]], None] | None = None,
    *,
    tool_id: str | None = None,
) -> Path:
    """Copy a versioned pack fixture directory into *dst_root*, optionally mutating ``meta.yml``."""
    dst_suite = Path(dst_root) / src_suite.parent.name / src_suite.name
    if dst_suite.exists():
        shutil.rmtree(dst_suite)
    shutil.copytree(src_suite, dst_suite)
    if mutate is not None:
        tid = tool_id or src_suite.parent.name
        meta_path = dst_suite / "tools" / tid / "meta.yml"
        doc = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
        mutate(doc)
        meta_path.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return dst_suite


def default_suite_doc(suite: str, version: str = "1.0", **overrides: Any) -> dict[str, Any]:
    """Return a minimal valid ``suite.yml`` mapping for user/workspace pack tests."""
    doc: dict[str, Any] = {
        "pack_schema": 1,
        "id": suite,
        "version": version,
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {
            "linux-64": {"source": "link"},
            "win-64": {"source": "link"},
        },
    }
    doc.update(copy.deepcopy(overrides))
    return doc


def default_meta_doc(
    tool_id: str,
    *,
    binary: str | Mapping[str, Any] | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Return a minimal valid ``meta.yml`` mapping for user/workspace pack tests."""
    bin_block: dict[str, Any] = (
        copy.deepcopy(dict(binary))
        if isinstance(binary, Mapping)
        else {"program": _DEFAULT_BINARY if binary is None else binary}
    )
    doc: dict[str, Any] = {
        "id": tool_id,
        "label": tool_id.replace("-", " ").title(),
        "summary": f"declarative demo pack for {tool_id}",
        "family": ["utility"],
        "binary": bin_block,
        "supported_input_extensions": [".fasta"],
        "inputs": [{"role": "database", "type": "fasta", "extensions": [".fasta"]}],
        "outputs": [{"pattern": "*_out.fasta", "type": "fasta", "required": True}],
        "params": [
            {
                "name": "threads",
                "type": "int",
                "default": 1,
                "core": True,
                "description": "worker threads",
            },
        ],
        "run": {
            "kind": "argv",
            "argv": {
                "param_style": "openms",
                "inputs": [{"role": "database", "flag": "-in", "extensions": [".fasta"]}],
                "output": {"flag": "-out", "name": "{stem}_out.fasta"},
            },
        },
    }
    doc.update(copy.deepcopy(overrides))
    return doc


def _write_files(base: Path, files: Mapping[str, str | bytes] | None) -> None:
    for rel, content in (files or {}).items():
        target = base / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(content, encoding="utf-8")


def write_user_pack(
    root: Path,
    suite: str,
    version: str = "1.0",
    *,
    tools: Mapping[str, Mapping[str, Any]] | None = None,
    suite_overrides: Mapping[str, Any] | None = None,
    files: Mapping[str, str | bytes] | None = None,
    tool_files: Mapping[str, Mapping[str, str | bytes]] | None = None,
    example: Mapping[str, Any] | None = None,
    example_files: Mapping[str, str | bytes] | None = None,
    binary: str | None = None,
) -> Path:
    """Write ``<root>/<suite>/<version>/{suite.yml, tools/<tool>/meta.yml}`` and return ``suite_dir``."""
    suite_dir = Path(root) / suite / version
    suite_dir.mkdir(parents=True, exist_ok=True)
    suite_doc = default_suite_doc(suite, version, **(dict(suite_overrides) if suite_overrides else {}))
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(suite_doc, sort_keys=False), encoding="utf-8")
    _write_files(suite_dir, files)

    tool_specs = dict(tools) if tools is not None else {suite: {}}
    first_tool_dir: Path | None = None
    for tool_id, overrides in tool_specs.items():
        tool_dir = suite_dir / "tools" / tool_id
        tool_dir.mkdir(parents=True, exist_ok=True)
        if first_tool_dir is None:
            first_tool_dir = tool_dir
        meta_kw = dict(overrides)
        if "binary" not in meta_kw:
            meta_kw["binary"] = binary
        meta_doc = default_meta_doc(tool_id, **meta_kw)
        (tool_dir / "meta.yml").write_text(yaml.safe_dump(meta_doc, sort_keys=False), encoding="utf-8")
        if tool_files and tool_id in tool_files:
            _write_files(tool_dir, tool_files[tool_id])

    if example is not None and first_tool_dir is not None:
        ex_dir = first_tool_dir / "example"
        ex_dir.mkdir(parents=True, exist_ok=True)
        (ex_dir / "example.yaml").write_text(yaml.safe_dump(dict(example), sort_keys=False), encoding="utf-8")
        if example_files is not None:
            _write_files(ex_dir, example_files)
        elif "input.fasta" in (example.get("inputs") or ()):
            (ex_dir / "input.fasta").write_text(">p\nPEPTIDE\n", encoding="utf-8")

    return suite_dir


def meta_from_legacy(
    data: Mapping[str, Any] | str, *, fill_empty_params: bool = True,
) -> tuple[str, str, dict[str, Any]]:
    """Convert a flat or sectioned fixture mapping into ``(tool_id, version, meta_doc)``."""
    raw = yaml.safe_load(data) if isinstance(data, str) else dict(data)
    v2 = (
        copy.deepcopy(dict(raw))
        if "id" in raw and "name" not in raw
        else copy.deepcopy(_normalize_flat_sections(dict(raw)))
    )
    v2.pop("schema_version", None)
    tool_id = str(v2.pop("name", v2.get("id", "demo-tool")))
    version = str(v2.pop("version", "1.0"))
    meta: dict[str, Any] = {"id": tool_id}
    raw_res = v2.pop("resources", None)
    resources: dict[str, Any] = copy.deepcopy(dict(raw_res)) if isinstance(raw_res, Mapping) else {}
    for res_key in ("staging", "progress", "wine", "dotnet"):
        if res_key in v2:
            resources[res_key] = v2.pop(res_key)
    dag: dict[str, Any] = copy.deepcopy(dict(v2.pop("dag", {}))) if isinstance(v2.get("dag"), Mapping) else {}
    for dag_key in ("fanout", "reuse", "multi_parent"):
        if dag_key in v2:
            dag[dag_key] = v2.pop(dag_key)
    if "success" in v2:
        meta["exit"] = v2.pop("success")
    if "escape_hatch" in v2:
        hatch = v2.pop("escape_hatch")
        meta["extra"] = {"hatches": hatch} if isinstance(hatch, list) else hatch
    meta.update(v2)
    if resources:
        meta["resources"] = resources
    if dag:
        meta["dag"] = dag
    if fill_empty_params and not meta.get("params"):
        meta["params"] = [{"name": "threads", "type": "int", "default": 1, "core": True, "description": "threads"}]
    if "outputs" in meta and not meta["outputs"]:
        meta["outputs"] = [{"pattern": "*.out", "type": "file", "required": False}]
    if "inputs" in meta and not meta["inputs"]:
        meta["inputs"] = [{"role": "input", "type": "file", "extensions": [".dat"]}]
    return tool_id, version, meta


def write_pack_from_legacy(
    root: Path,
    data: Mapping[str, Any] | str,
    *,
    suite: str | None = None,
    version: str | None = None,
    suite_overrides: Mapping[str, Any] | None = None,
    files: Mapping[str, str | bytes] | None = None,
    tool_files: Mapping[str, str | bytes] | None = None,
    example: Mapping[str, Any] | None = None,
    example_files: Mapping[str, str | bytes] | None = None,
    fill_empty_params: bool = True,
) -> Path:
    """Write a pack_schema 1 suite from a flat fixture mapping and return ``suite_dir``."""
    tool_id, parsed_ver, meta = meta_from_legacy(data, fill_empty_params=fill_empty_params)
    suite_id = suite or tool_id
    ver = version or parsed_ver
    suite_dir = Path(root) / suite_id / ver
    suite_dir.mkdir(parents=True, exist_ok=True)
    suite_doc = default_suite_doc(suite_id, ver, **(dict(suite_overrides) if suite_overrides else {}))
    suite_yaml = yaml.safe_dump(suite_doc, sort_keys=False, allow_unicode=True)
    (suite_dir / "suite.yml").write_text(suite_yaml, encoding="utf-8")
    _write_files(suite_dir, files)
    tool_dir = suite_dir / "tools" / tool_id
    tool_dir.mkdir(parents=True, exist_ok=True)
    (tool_dir / "meta.yml").write_text(yaml.safe_dump(meta, sort_keys=False, allow_unicode=True), encoding="utf-8")
    _write_files(tool_dir, tool_files)
    if example is not None:
        ex_dir = tool_dir / "example"
        ex_dir.mkdir(parents=True, exist_ok=True)
        ex_yaml = yaml.safe_dump(dict(example), sort_keys=False, allow_unicode=True)
        (ex_dir / "example.yaml").write_text(ex_yaml, encoding="utf-8")
        _write_files(ex_dir, example_files)
    return suite_dir
