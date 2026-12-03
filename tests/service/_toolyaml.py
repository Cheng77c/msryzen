"""Write a test pack's declaration as tool.yaml (schema_version 2).

Most pack fixtures in the suite are written as a mapping in the flat shape the
loader once read from manifest.yaml (ToolSpec field names, `command:` or
`adapter:`). ``tool_yaml`` turns such a mapping into the tool.yaml sections, so a
test keeps its fixture and only the file it writes changes. A mapping that is
already schema_version 2 is returned as it is.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

#: flat key -> (section, key); section None is the top level.
_PLACE: dict[str, tuple[str | None, str]] = {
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
_PARAM_KEYS = {"primary": "core", "min_value": "min", "max_value": "max"}
_SKIP = {"schema_version", "params", "command", "adapter", "expected_output_patterns"}


def tool_yaml(data: dict[str, Any]) -> dict[str, Any]:
    """``data`` (flat fixture shape) as tool.yaml sections."""
    if not isinstance(data, dict) or data.get("schema_version") == 2:
        return data
    out: dict[str, Any] = {"schema_version": 2}
    for key, value in data.items():
        if key in _SKIP:
            continue
        section, field = _PLACE.get(key, (None, key))
        if section is None:
            out[field] = value
        else:
            out.setdefault(section, {})[field] = value
    out.setdefault("label", str(data.get("name", "")))
    out.setdefault("summary", "")
    out.setdefault("family", [])
    out.setdefault("supported_input_extensions", [])
    if "params" in data:
        out["params"] = [{_PARAM_KEYS.get(k, k): v for k, v in p.items()} if isinstance(p, dict) else p
                         for p in data["params"]] if isinstance(data["params"], list) else data["params"]
    out["run"], extra = _run(data)
    for section, values in extra.items():
        out.setdefault(section, {}).update(values) if section != "facts" else out.update(facts=values)
    if "outputs" not in out and data.get("expected_output_patterns") is not None:
        out["outputs"] = [{"pattern": p} for p in data["expected_output_patterns"] or ()]
    if "inputs" not in out:
        out["inputs"] = _slots(data)
    return out


def _run(data: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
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


def _typed(role: str, extensions: list[str]) -> dict[str, Any]:
    """A slot typed by its first extension, as the artifact-type table names it."""
    from topdown_agent.service import artifact_types
    table = artifact_types.load()
    wanted = [e.lower() for e in extensions]
    kind = next((k for k, t in table.items() if "." not in k and wanted
                 and wanted[0] in [x.lower() for x in t.extensions]), "file")
    return {"role": role, "type": kind, "extensions": list(extensions)}


def _slots(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Typed input slots for a fixture that declares none, from its run declaration."""
    cmd = data.get("command") or data.get("adapter") or {}
    raw = cmd.get("inputs") if isinstance(cmd, dict) else None
    if isinstance(raw, list):
        return [_typed(s["role"], list(s.get("extensions") or ()))
                for s in raw if isinstance(s, dict) and "role" in s] or [{"role": "input"}]
    if isinstance(raw, dict):
        return [_typed(g, list((c or {}).get("suffixes") or ())) for g, c in raw.items()] or [{"role": "input"}]
    return [_typed("input", list(data.get("supported_input_extensions") or ()))]


def dump(data: dict[str, Any]) -> str:
    return yaml.safe_dump(tool_yaml(data), sort_keys=False, allow_unicode=True)


def write_tool_yaml(directory: Path, data: dict[str, Any] | str) -> Path:
    """Write ``directory/tool.yaml`` from a mapping, or from the YAML text of one."""
    if isinstance(data, str):
        data = yaml.safe_load(data)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "tool.yaml"
    target.write_text(dump(data), encoding="utf-8")
    return target


def load_pack(directory: Path, *, origin: str = "user", strict: bool = False) -> tuple[str, Any, tuple[str, ...]]:
    """(name, spec, core param names) for a pack directory, through tooldefs.load."""
    from topdown_agent.service import tooldefs

    spec = tooldefs.load(Path(directory), origin=origin, strict=strict)
    return spec.name, spec, tuple(n for n, p in spec.param_defs.items() if p.primary)


def carrier_problems(directory: Path) -> list[tuple[str, str]]:
    """The carrier checks (zh, en) on a pack's tool.yaml as written, for the unit tests."""
    from topdown_agent.service import tooldefs, toolpacks

    data = yaml.safe_load((Path(directory) / tooldefs.FILENAME).read_text(encoding="utf-8"))
    return toolpacks.carrier_problems(Path(directory), tooldefs.executor_view(data))
