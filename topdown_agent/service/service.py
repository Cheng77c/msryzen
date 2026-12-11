from __future__ import annotations

import asyncio
import difflib
import logging
import os
import re
import secrets
import sys
import tomllib
import uuid
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .models import (
    FieldError, InputError, InvalidStateError, ParamDef, ParamError, ToolBinaryConfig,
    ToolInfo, ToolName, ToolProgress, ToolResult, ToolServiceConfig, ValidationError, ValidationResult,
)
from .limits import (
    KIND_VALUE, config_warnings as _limits_config_warnings, discover_config_path,
    discover_config_paths, reject_config, reset_resolution, resolve_config,
)
from .execution.staging_io import preview_inputs, staged_name_clashes
from .runner import run_tool_process
from . import (
    bounded_walk, checks, hookkit, roots as _roots, tool_settings, tool_status, tool_supply, toolpacks, trust,
)
from .specs import TOOL_SPECS, ToolSpec
from .stepplan import StepPlan
from topdown_agent.runtime.models import InputSpec


def _apply_derived_params(
    spec: ToolSpec,
    normalized: dict[str, Any],
    errors: list[FieldError],
    explicit_keys: Collection[str] | None = None,
) -> None:
    """Apply pack ``default_when`` and tool-specific parameter derivations."""
    if errors:
        return
    source = (
        normalized
        if explicit_keys is None
        else {k: normalized[k] for k in explicit_keys if k in normalized}
    )
    pack_res = checks.apply_default_when(spec, source)
    if pack_res.applied:
        normalized.update(pack_res.applied)
    mod = sys.modules.get(getattr(spec.build_command, "__module__", ""))
    derive = getattr(mod, "effective_cutoffs", None)
    if callable(derive):
        normalized.update(derive(normalized))


def _runtime_params_with_cfg(
    spec: ToolSpec,
    raw_normalized: dict[str, Any],
    normalized_params: dict[str, Any],
    binary_cfg: Any,
    errors: list[FieldError],
    explicit_keys: Collection[str] | None = None,
) -> dict[str, Any]:
    """Merge configured binary parameters before applying tool-derived defaults and resource caps."""
    if binary_cfg is None or not binary_cfg.params:
        return dict(normalized_params)
    merged = {**raw_normalized, **binary_cfg.params}
    cfg_explicit = (
        set(raw_normalized) if explicit_keys is None else set(explicit_keys)
    ) | set(binary_cfg.params)
    _apply_derived_params(spec, merged, errors, cfg_explicit)
    return _cap_resources(spec, merged, binary_cfg.params)


def _cap_resources(spec: Any, params: dict[str, Any], configured: dict[str, Any]) -> dict[str, Any]:
    """The configured parameters win over the step's, and they may ask for more cores than the
    host has (a thread value, or one written inside ``extra_params``): the cap of P2-Q4 (PF-33)
    applies to the merged parameters, the very ones the step identity reads."""
    if not configured:
        return params
    from topdown_agent.runtime import param_record, resource_gate  # lazy: the runtime imports this module
    return param_record.effective(spec, graph=params, params=params,
                                  total=resource_gate.GATE.total).run_params


def _anchor_to_app(path: str, app_root: Path | None = None) -> str:
    """A runtime path of the Windows bundle's config (`../jre/bin/java.exe`), anchored to the
    install directory `app\\` the package lives in, not to the backend's working directory
    (which is a state folder, so a relative path would point at nothing).

    Only a path with a directory part is anchored: a bare `java` is looked up on PATH as before,
    and an absolute path (drive letter or not) stays. No `resolve()`: that would turn a
    short or `\\\\?\\` spelling into another one.
    """
    if not path or os.path.isabs(path) or re.match(r"^[A-Za-z]:[\\/]", path) \
            or path.startswith(("\\\\", "//")):
        return path
    if "/" not in path and "\\" not in path:
        return path
    return os.path.normpath(os.path.join(str(app_root or Path(__file__).resolve().parents[2]), path))


def _anchor_rel_value(val: str, app_root: Path | None = None) -> str:
    """Anchor explicit app-relative paths (`./`, `../`, `.\\`, `..\\`), including `;`-separated entries."""
    prefixes = ("./", "../", ".\\", "..\\")
    if ";" in val:
        parts = [
            _anchor_to_app(seg.replace("\\", "/"), app_root) if seg.startswith(prefixes) else seg
            for seg in val.split(";")
        ]
        return ";".join(parts)
    if val.startswith(prefixes):
        return _anchor_to_app(val.replace("\\", "/"), app_root)
    return val


def _anchor_rel_map(values: dict[str, Any], app_root: Path | None = None) -> dict[str, Any]:
    """Anchor explicit app-relative path strings in `[tools.*.params]` and `[env]`."""
    return {
        key: _anchor_rel_value(val, app_root) if isinstance(val, str) else val
        for key, val in values.items()
    }


@dataclass
class _ResolvedTool:
    spec: ToolSpec
    binary: str
    binary_cfg: ToolBinaryConfig | None
    tool_info: ToolInfo
    launcher: str | None = None


class RunHandle:
    def __init__(
        self,
        run_id: str,
        tool: ToolName,
        tool_info: ToolInfo,
        task: asyncio.Task[ToolResult],
        log_file: str | None = None,
        cancel_requested: asyncio.Event | None = None,
    ) -> None:
        self._run_id = run_id
        self._tool = tool
        self._tool_info = tool_info
        self._task = task
        self._log_file = log_file
        self._cancel_requested = cancel_requested
        self._status: str = "running"
        self._progress: ToolProgress | None = None
        self._result: ToolResult | None = None
        self._exception: BaseException | None = None
        self._identity: dict[str, Any] | None = None
        self._identity_listeners: list[Any] = []
        # X9: set by ToolService.submit when the caller will persist the token and
        # then set the gate; the runner starts no program before that.
        self.receipt_token: str | None = None
        self.receipt_gate: asyncio.Event | None = None

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def identity(self) -> dict[str, Any] | None:
        """The started process's identity (supervisor and tool group, boot id,
        platform), or None until it has started — and for a run whose process
        layer reports none. Updated by each step of a multi-step plan."""
        return self._identity

    def on_identity(self, listener: Any) -> None:
        """Call ``listener(identity)`` for every identity this run reports,
        starting with the one it already has."""
        self._identity_listeners.append(listener)
        if self._identity is not None:
            listener(dict(self._identity))

    def _set_identity(self, identity: dict[str, Any]) -> None:
        self._identity = dict(identity)
        for listener in list(self._identity_listeners):
            try:
                listener(dict(identity))
            except Exception:  # noqa: BLE001 - a listener must not break the run
                pass

    @property
    def tool(self) -> ToolName:
        return self._tool

    @property
    def tool_info(self) -> ToolInfo:
        return self._tool_info

    @property
    def done(self) -> bool:
        return self._task.done()

    @property
    def status(self) -> str:
        if self._task.done() and self._result is None and self._exception is None:
            self._settle()   # done, but the done-callback has not run yet
        if self._result is not None:
            return self._result.status
        if self._exception is not None:
            return "failed"
        return "running"

    @property
    def log_file(self) -> str | None:
        if self._result is not None and self._result.log_file is not None:
            return self._result.log_file
        return self._log_file

    @property
    def result(self) -> ToolResult:
        if not self._task.done():
            raise InvalidStateError("run is still in progress", tool_info=self._tool_info, run_id=self._run_id)
        if self._result is not None:
            return self._result
        try:
            result = self._task.result()
        except BaseException as exc:
            if self._exception is not None:
                raise self._exception
            raise exc
        if isinstance(result, ToolResult):
            self._result = result
            return result
        if self._exception is not None:
            raise self._exception
        raise InvalidStateError("result is unavailable", tool_info=self._tool_info, run_id=self._run_id)

    def get_progress(self) -> ToolProgress | None:
        return self._progress

    async def wait(self, timeout: float | None = None) -> ToolResult:
        if timeout is None:
            return await self._task

        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            if self._task.done():
                return await self._task
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TimeoutError
            await asyncio.sleep(min(0.05, remaining))

    def cancel(self) -> bool:
        if self._task.done():
            return False
        if self._cancel_requested is not None:
            self._cancel_requested.set()
        else:
            self._task.cancel()
        return True

    def _update_progress(self, progress: ToolProgress) -> None:
        self._progress = progress

    def _settle(self) -> None:
        try:
            self._result = self._task.result()
        except BaseException as exc:
            self._exception = exc

    def _attach(self) -> None:
        self._task.add_done_callback(lambda _task: self._settle())


logger = logging.getLogger(__name__)


class ToolConfigError(ValueError):
    """tool_service.toml is not valid TOML (the text names the file and the parser's complaint)."""


def config_warnings(*, cached_only: bool = False) -> list[dict[str, Any]]:
    """Config files that were skipped, with what was used instead (see limits.config_warnings)."""
    return _limits_config_warnings(cached_only=cached_only)


def config_note(tool: str | None, warnings: list[dict[str, Any]] | None = None) -> str | None:
    """Why `tool` may run on other settings than its owner wrote: a skipped file declared it."""
    for w in config_warnings() if warnings is None else warnings:
        if tool in w["tools"]:
            return f"配置文件 {w['file']} {w['message'].split('（', 1)[1].rstrip('）')}，{w['fallback']}"
    return None


def config_warning_lines() -> list[str]:
    return [w["text"] for w in config_warnings()]


class ToolService:
    supports_receipt_gate = True    # submit(receipt_gate=True): see RunHandle.receipt_gate

    def __init__(
        self,
        config: ToolServiceConfig | None = None,
        *,
        verify_binaries: bool = False,
    ) -> None:
        self._config = config or ToolServiceConfig()
        self._resolved: dict[ToolName, _ResolvedTool] = {}
        for name in TOOL_SPECS:
            self._resolved[name] = self._resolve_tool(name, enforce_enabled=False)
        if verify_binaries:
            self._verify_all_binaries()

    @classmethod
    def auto(cls, *, verify_binaries: bool = False) -> "ToolService":
        # A config file that cannot be loaded must not take the whole app down
        # (the graph loads this, and a graph that fails to load means /ok never
        # answers and the user sees nothing). It is skipped like an absent file:
        # the next usable file in the search order, then the built-in defaults.
        # `limits.resolve_config` decides which file that is, for every reader.
        reset_resolution()      # process start: decide the config once, here
        for _ in range(len(discover_config_paths())):
            if cls._discover_config_path() is None:
                break
            path = cls._discover_config_path()
            try:
                return cls.from_config_file(path, verify_binaries=verify_binaries)
            except Exception as exc:  # noqa: BLE001
                reject_config(path, exc)
                # category only: the exception text quotes values from the file
                logger.warning("tool config %s ignored: %s", path, KIND_VALUE)
        resolve_config()   # settle the final choice (and its warnings) before returning defaults
        return cls(ToolServiceConfig(), verify_binaries=verify_binaries)

    @staticmethod
    def _discover_config_path() -> Path | None:
        # One search order, shared with limits.jvm_limits — which reads the same
        # file from inside build_command, where no ToolService is in reach.
        return discover_config_path()

    @classmethod
    def from_config_file(cls, path: str | Path, *, verify_binaries: bool = False) -> "ToolService":
        p = Path(os.path.abspath(Path(path).expanduser()))
        if not p.exists():
            raise FileNotFoundError(p)
        try:
            data = tomllib.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ToolConfigError(f"invalid TOML in {p}: {exc}") from exc
        binaries: dict[ToolName, ToolBinaryConfig] = {}
        tools = data.get("tools", {})
        if isinstance(tools, dict):
            # Every declared [tools.*] section is read, mirroring how
            # tool_limits below already walks the whole table: a tool that needs
            # a launcher from here cannot run without it (exit 126), while
            # omitting `binary` falls back to [roots] or spec default.
            for name, section in tools.items():
                if not isinstance(section, dict):
                    continue
                if name not in TOOL_SPECS:
                    raise ValueError(f"{p}: [tools.{name}] is not a registered tool")
                # `binary` is no longer required: a toolpack declares its own
                # default_binary and the toml may override the launcher alone,
                # or [tools.X.params] alone (e.g. a sibling-path override with no
                # default_binary override needed).
                extra_params = section.get("params")
                extra_params = _anchor_rel_map(extra_params) if isinstance(extra_params, dict) else {}
                raw_sv = section.get("supported_versions")
                supported = ((raw_sv,) if isinstance(raw_sv, str)
                             else tuple(str(x) for x in raw_sv) if isinstance(raw_sv, (list, tuple))
                             else ())
                if not any(section.get(k) is not None for k in ("binary", "launcher", "version")) \
                        and not supported \
                        and not extra_params:
                    continue
                raw_bin, raw_lnc = section.get("binary"), section.get("launcher")
                lnc = ("" if raw_lnc == "" else _anchor_to_app(str(raw_lnc), p.parent)) if raw_lnc is not None else None
                binaries[name] = ToolBinaryConfig(
                    declared=any(section.get(k) is not None for k in ("binary", "launcher", "version")),
                    explicit_binary=raw_bin is not None,
                    binary=_anchor_to_app(str(raw_bin), p.parent) if raw_bin else TOOL_SPECS[name].default_binary,
                    launcher=lnc, supported_versions=supported, params=extra_params,
                    version=str(section["version"]) if section.get("version") is not None else None,
                )
        process = data.get("process", {}) if isinstance(data.get("process", {}), dict) else {}
        env = data.get("env", {}) if isinstance(data.get("env", {}), dict) else {}
        raw_limits = process.get("limits", {})
        limits_default = dict(raw_limits) if isinstance(raw_limits, dict) else {}
        tool_limits: dict[str, dict[str, Any]] = {}
        if isinstance(tools, dict):
            for name, section in tools.items():
                if isinstance(section, dict) and isinstance(section.get("limits"), dict):
                    tool_limits[str(name)] = dict(section["limits"])
        supply = data.get("supply", {})
        raw_bundled = supply.get("bundled") if isinstance(supply, dict) else None
        bundled_tools = (frozenset(str(n) for n in raw_bundled)
                         if isinstance(raw_bundled, (list, tuple)) else None)
        runtimes = ({k: _anchor_to_app(str(supply[k])) for k in ("java", "dotnet") if supply.get(k)}
                    if isinstance(supply, dict) else {})
        config = ToolServiceConfig(
            binaries=binaries, bundled_tools=bundled_tools, runtimes=runtimes,
            roots=_roots.parse_roots_table(data),
            env=_anchor_rel_map({str(k): str(v) for k, v in env.items()}),
            heartbeat_interval=float(process.get("heartbeat_interval", 5.0)),
            log_encoding=str(process.get("log_encoding", "utf-8")),
            log_decode_errors=str(process.get("log_decode_errors", "replace")),
            kill_grace_seconds=float(process.get("kill_grace_seconds", 10.0)),
            default_threads=int(process.get("default_threads", 4)),
            limits_default=limits_default, tool_limits=tool_limits,
            disk=dict(data["disk"]) if isinstance(data.get("disk"), dict) else {},
        )
        return cls(config=config, verify_binaries=verify_binaries)

    def list_tools(self) -> list[ToolName]:
        return list(TOOL_SPECS)

    def introspect(self, tool: ToolName) -> ToolInfo:
        return self._resolve_tool(tool, enforce_enabled=False).tool_info

    @property
    def config(self) -> ToolServiceConfig:
        return self._config

    def reload_config(self, path: str | Path | None = None) -> bool:
        from .config_reload import reload_tool_service
        return reload_tool_service(self, path=path)

    def supply(self, spec: ToolSpec, *, _cfg: ToolServiceConfig | None = None) -> "tool_supply.Supply":
        """Where this tool's program comes from, and whether that source is usable."""
        cfg = self._config if _cfg is None else _cfg
        return tool_supply.resolve(
            spec, cfg.binaries.get(spec.name),
            bundled_tools=cfg.bundled_tools, runtimes=self._runtimes(cfg),
            roots=cfg.roots,
        )

    def _runtimes(self, cfg: ToolServiceConfig | None = None) -> dict[str, str]:
        """The Java / .NET the package ships: `[supply]`, else the launcher of any tool that names one."""
        active = self._config if cfg is None else cfg
        found = dict(active.runtimes)
        for bcfg in active.binaries.values():
            stem = os.path.basename(bcfg.launcher or "").lower().rsplit(".", 1)[0]
            if stem in ("java", "dotnet") and bcfg.launcher:
                found.setdefault(stem, bcfg.launcher)
        return found

    def locate(self, spec: ToolSpec) -> tuple[str, str | None]:
        """(binary, launcher) for a spec: the user's path, tool_service.toml, or a detected program."""
        sup = self.supply(spec)
        return sup.binary, sup.launcher

    def _locate_with(self, spec: ToolSpec, cfg: ToolServiceConfig) -> tuple[str, str | None]:
        if type(self).locate is ToolService.locate:
            sup = self.supply(spec, _cfg=cfg)
            return sup.binary, sup.launcher
        return self.locate(spec)

    def cfg_params(self, tool: str) -> dict[str, Any]:
        """The configured ``[tools.X.params]`` as execution passes them:
        what a step's identity must be made from."""
        cfg = self._config.binaries.get(tool)
        return dict(cfg.params) if cfg is not None else {}

    def tool_status(self, tool: ToolName, *, workspace: str | Path | None = None,
                    draft_tools: tuple[str, ...] | list[str] = (),
                    ) -> "tool_status.ToolStatus":
        """Whether `tool` can run here, by this service's own `locate`.

        Sync (reads settings, may load a pack, probes the filesystem): call via
        asyncio.to_thread. Raises InputError(TOOL_DISABLED) for a switched-off
        tool, like every other way in. Lets a caller refuse before it records
        anything, which `validate` (reached after the run row exists) cannot.
        """
        kw = {"draft_tools": draft_tools} if draft_tools else {}
        return tool_status.status(self._resolve_tool(tool, workspace=workspace, **kw).spec, self)

    async def validate(
        self,
        tool: ToolName,
        input_files: list[str],
        params: dict[str, Any] | None = None,
        *,
        input_specs: list[InputSpec] | None = None,
        workspace: str | Path | None = None,
        draft_tools: tuple[str, ...] | list[str] = (),
    ) -> ValidationResult:
        # Off the loop: resolving reads the settings file and may load a pack.
        kw = {"draft_tools": draft_tools} if draft_tools else {}
        resolved = await bounded_walk.to_thread(self._resolve_tool, tool, workspace=workspace, **kw)
        params = dict(params or {})
        raw_normalized, errors = self._coerce_params(resolved.spec, params)
        errors.extend(FieldError(field=v.field, code=v.code, message=v.message)
                      for v in checks.hatch_alias_conflicts(resolved.spec, params))
        normalized_params = dict(raw_normalized)
        _apply_derived_params(resolved.spec, normalized_params, errors, params)
        # A program that is not there fails here, before a node or a run
        # directory exists — not when the process is started. `unverified` ("cannot
        # tell") does not stop a run; only a confirmed absence does.
        found = await bounded_walk.to_thread(tool_status.status, resolved.spec, self)
        if found.state in (tool_status.MISSING, tool_status.BROKEN):
            errors.append(FieldError(
                field="tool", code="TOOL_UNAVAILABLE",
                message=f"工具「{resolved.spec.label or resolved.spec.name}」在本机不可用：{found.reason_with_code()}"))
        inputs = tuple(Path(p) for p in input_files)
        # The preview runs before any approval, so it creates nothing:
        # the output directory is a path that does not exist and is never
        # made, and build_command runs under hookkit.preview(), where every
        # builder computes its argv without writing, linking or starting a
        # process. The placeholder is rewritten to __output_dir__ below.
        tmp_output = Path(os.sep, "__td_preview__", uuid.uuid4().hex)
        output_placeholder = tmp_output
        runtime_params = _runtime_params_with_cfg(
            resolved.spec, raw_normalized, normalized_params, resolved.binary_cfg, errors, params,
        )
        runtime_params["_tool_version"] = resolved.tool_info.version
        runtime_params["binary_path"] = resolved.binary
        if resolved.launcher:
            runtime_params["launcher_path"] = resolved.launcher
        runtime_params["run_id"] = "preview"
        if workspace is not None:
            runtime_params["_workspace_root"] = str(workspace)
        command_input_source: tuple[Path | InputSpec, ...]
        if input_specs is not None:
            command_input_source = tuple(input_specs)
        else:
            command_input_source = inputs
        command_inputs = preview_inputs(resolved.spec, command_input_source, output_placeholder)

        try:
            await bounded_walk.to_thread(checks.validate_inputs, resolved.spec, inputs, runtime_params)
        except Exception as exc:
            errors.append(FieldError(field="input_files", code="INVALID_INPUT", message=str(exc)))
        # Two inputs that would take one name in the step's directory: refused
        # here, before the run exists, not when the second one is being linked.
        for clash in await asyncio.to_thread(
                staged_name_clashes, resolved.spec, command_input_source, output_placeholder):
            errors.append(FieldError(
                field="input_files", code="INPUT_NAME_CLASH",
                message=f"{clash}; give each input its own file name"))

        # Skip command_preview when any error already exists or inputs are
        # empty — some builders index inputs[0] directly and a missing-input draft
        # would surface here as IndexError instead of a field-level error
        # the client can render.
        if errors or not command_inputs:
            command_preview: tuple[str, ...] = ()
        else:
            try:
                # build_command may block (multi-step workspace builders shell out
                # during init). Off-load to a thread so the
                # validation preview doesn't stall the shared event loop.
                # Under hookkit.preview() the builders compute the argv and
                # neither write a file nor start a process: this runs
                # before any approval, for packs the agent wrote.
                with hookkit.preview():
                    raw_cmd = await bounded_walk.to_thread(
                        resolved.spec.build_command,
                        runtime_params,
                        command_inputs,
                        output_placeholder,
                    )
                tmp_str = str(tmp_output)
                if isinstance(raw_cmd, StepPlan):
                    raw_cmd = raw_cmd.preview()
                command_preview = tuple(
                    str(part).replace(tmp_str, "__output_dir__")
                    for part in raw_cmd
                )
            except Exception as exc:
                errors.append(
                    FieldError(
                        field="input_files",
                        code="INVALID_INPUT",
                        message=f"command preview failed: {exc}",
                    ),
                )
                command_preview = ()
        warnings: tuple[str, ...] = ()
        from .input_formats import diann_library_warnings, reads_diann_library
        if reads_diann_library(resolved.spec):
            warnings = await asyncio.to_thread(
                diann_library_warnings, inputs, runtime_params, resolved.tool_info.version)
        valid = not errors
        return ValidationResult(
            valid=valid,
            tool_info=resolved.tool_info,
            resolved_binary=resolved.binary,
            normalized_params=normalized_params,
            command_preview=command_preview,
            errors=tuple(errors),
            warnings=warnings,
        )

    async def submit(
        self,
        tool: ToolName,
        input_specs: list[InputSpec],
        output_dir: str,
        params: dict[str, Any] | None = None,
        *,
        workspace: str | Path | None = None,
        receipt_gate: bool = False,
        draft_tools: tuple[str, ...] | list[str] = (),
    ) -> RunHandle:
        # A tool that loaded is usable: the check program (service/pack_check.py)
        # replaced the signed-baseline gate. Workspace packs still run sandboxed —
        # that is isolation, decided in the runner by toolsandbox.should_sandbox.

        # Validate using plain paths (validate() is a public preview API)
        kw = {"draft_tools": draft_tools} if draft_tools else {}
        input_paths_for_validation = [s.path for s in input_specs]
        validation = await self.validate(
            tool,
            input_paths_for_validation,
            params,
            input_specs=input_specs,
            workspace=workspace,
            **kw,
        )
        if not validation.valid:
            exc = self._validation_exception(validation)
            raise exc

        # Off the loop: resolving reads the settings file and may load a pack.
        cfg = self._config
        resolved = await bounded_walk.to_thread(self._resolve_tool, tool, workspace=workspace, **kw)
        run_id = uuid.uuid4().hex
        raw_normalized = (
            self._coerce_params(resolved.spec, dict(params or {}))[0]
            if resolved.binary_cfg is not None and resolved.binary_cfg.params
            else dict(validation.normalized_params)
        )
        runtime_params = _runtime_params_with_cfg(
            resolved.spec, raw_normalized, validation.normalized_params, resolved.binary_cfg, [],
        )
        runtime_params["binary_path"] = resolved.binary
        if resolved.launcher:
            runtime_params["launcher_path"] = resolved.launcher
        runtime_params["run_id"] = run_id
        if workspace is not None:
            runtime_params["_workspace_root"] = str(workspace)
        output_path = Path(output_dir)
        cancel_requested = asyncio.Event()

        async def _on_progress(progress: ToolProgress) -> None:
            handle._update_progress(progress)

        def _on_identity(identity: dict[str, Any]) -> None:
            handle._set_identity(identity)

        # A `script:` runs from its toolpack directory, which the sandbox does
        # not otherwise mount (design §10.3). Read-only.
        if resolved.spec.origin in ("workspace", "user"):
            pack_dir = await bounded_walk.to_thread(trust.pack_dir_for, resolved.spec, workspace)
            extra_ro: tuple[str, ...] = (str(pack_dir),) if pack_dir is not None else ()
        else:
            extra_ro = ()

        receipt: tuple[str, asyncio.Event] | None = (
            (secrets.token_hex(16), asyncio.Event()) if receipt_gate else None)
        task = asyncio.create_task(
            run_tool_process(
                resolved.spec,
                tuple(input_specs),
                output_path,
                runtime_params,
                cfg,
                cancel_requested=cancel_requested,
                on_progress=_on_progress,
                extra_ro=extra_ro,
                on_identity=_on_identity,
                **({"receipt": receipt} if receipt is not None else {}),
            ),
            name=f"tool-{tool}-{run_id}",
        )
        handle = RunHandle(run_id, tool, resolved.tool_info, task, str(output_path / f"{tool}_stdout.log"), cancel_requested)
        if receipt is not None:
            handle.receipt_token, handle.receipt_gate = receipt
        handle._attach()
        return handle

    def _resolve_tool(self, tool: ToolName, *, workspace: str | Path | None = None,
                      enforce_enabled: bool = True,
                      draft_tools: tuple[str, ...] | list[str] = ()) -> _ResolvedTool:
        """Workspace pack -> user pack -> TOOL_SPECS; refuses a tool disabled in settings.

        Every run passes here (validate / submit), so this is where a disabled
        tool is stopped — the registry view alone cannot stop call sites that
        read TOOL_SPECS directly. `enforce_enabled=False` only for describing a
        tool or recovering a run submitted before it was switched off.
        Sync (reads the settings file, may load a pack): call via asyncio.to_thread
        from async code.
        """
        spec = None
        draft_set = frozenset(str(n) for n in draft_tools if isinstance(n, str) and n)
        if workspace is not None:
            if tool in draft_set and tool not in TOOL_SPECS:
                for root in tool_settings.registry_roots_for_workspace(workspace):
                    packs = tool_settings.user_packs_dir(root)
                    if toolpacks.find_user_pack_dir(packs, tool) is not None:
                        if enforce_enabled and tool in tool_settings.read_disabled(root):
                            installed = None
                            try:
                                installed = toolpacks.load_user_pack(packs, tool)
                            except toolpacks.ToolpackError:
                                installed = None
                            message = (tool_settings.disabled_message(installed)
                                       if installed is not None else f"工具 {tool} 已在设置中禁用")
                            raise InputError(message, errors=(FieldError(
                                field="tool", code="TOOL_DISABLED", message=message),))
                        break
            # A draft the agent wrote into its own workspace. Looked up FIRST
            # only for names the registry does not already own (or explicit
            # draft_tools opt-in for an enabled user pack being updated).
            spec = toolpacks.load_workspace_pack(
                workspace, tool, allow_user_shadow=(tool in draft_set),
            )
        if spec is None and tool not in TOOL_SPECS:
            for root in tool_settings.registry_roots_for_workspace(workspace):
                packs = tool_settings.user_packs_dir(root)
                if toolpacks.find_user_pack_dir(packs, tool) is not None:
                    spec = toolpacks.load_user_pack(packs, tool)
                    break
        if spec is None:
            if tool not in TOOL_SPECS:
                raise KeyError(tool)
            spec = TOOL_SPECS[tool]
        registry_root = getattr(spec, "registry_root", None)
        if (enforce_enabled and spec.origin != "workspace"
                and spec.name in tool_settings.read_disabled(Path(registry_root) if registry_root else None)):
            message = tool_settings.disabled_message(spec)
            raise InputError(message, errors=(FieldError(field="tool", code="TOOL_DISABLED",
                                                         message=message),))
        cfg = self._config
        binary_cfg = cfg.binaries.get(tool)
        binary, launcher = self._locate_with(spec, cfg)
        version = binary_cfg.version if binary_cfg and binary_cfg.version is not None else spec.version
        base_info = spec.tool_info(binary)
        tool_info = ToolInfo(
            name=base_info.name, binary=binary, version=version,
            supported_input_extensions=base_info.supported_input_extensions,
            expected_output_patterns=base_info.expected_output_patterns,
            param_schema=_roots.apply_roots_to_schema(spec, base_info.param_schema, cfg.roots),
            multi_parent=base_info.multi_parent)
        return _ResolvedTool(
            spec=spec, binary=binary, binary_cfg=binary_cfg, tool_info=tool_info, launcher=launcher
        )

    def _verify_all_binaries(self) -> None:
        for name in TOOL_SPECS:
            resolved = self._resolved[name]
            if resolved.launcher is not None:
                launcher = self._resolve_command_path(resolved.launcher)
                if launcher is None:
                    raise FileNotFoundError(f"launcher not found: {resolved.launcher}")
                self._assert_executable(launcher)
            binary = self._resolve_command_path(resolved.binary)
            if binary is None:
                raise FileNotFoundError(resolved.binary)
            self._assert_executable(binary)

    def _resolve_command_path(self, command: str) -> Path | None:
        path = Path(command)
        if path.exists():
            return path
        resolved = toolpacks.resolve_bare_program(command)
        return Path(resolved) if resolved else None

    def _assert_executable(self, path: Path) -> None:
        if not os.access(path, os.X_OK):
            raise FileNotFoundError(f"binary is not executable: {path}")

    def _coerce_params(
        self,
        spec: ToolSpec,
        params: dict[str, Any],
    ) -> tuple[dict[str, Any], list[FieldError]]:
        errors: list[FieldError] = []
        normalized: dict[str, Any] = {}
        unknown = sorted(set(params) - set(spec.param_defs))
        if unknown:
            # Name the CORE params only. Tools now declare their full option
            # surface (MSFragger: 85), so dumping every key made this message
            # unreadable — and the core set is what a caller almost always
            # meant. The advanced tail is one describe_tool call away.
            core = [n for n, pd in spec.param_defs.items() if pd.primary]
            advanced = len(spec.param_defs) - len(core)
            valid = ", ".join(sorted(core))
            if advanced:
                valid += (
                    f" (+{advanced} advanced — "
                    f"find_tools(op='describe', tool='{spec.name}'))"
                )
        for name in unknown:
            # Nearest-name hint: a typo or an upstream-side spelling (e.g.
            # `glyco_mode` vs `run_glyco_mode`) is the common case, and naming
            # the intended key lets the caller fix it in one round-trip instead
            # of re-reading the whole parameter list.
            close = difflib.get_close_matches(name, spec.param_defs, n=2, cutoff=0.6)
            hint = f" Did you mean {' or '.join(close)}?" if close else ""
            errors.append(FieldError(
                field=name, code="UNKNOWN_PARAM",
                message=(
                    f"unknown parameter: {name}.{hint} "
                    f"Valid params for {spec.name}: {valid}"
                ),
            ))
        res_params = getattr(spec, "resource_params", None) or {}
        cfg = self._config
        for name, pdef in spec.param_defs.items():
            if name in params and not (name == "threads" and params[name] is None and pdef.default is None):
                raw = params[name]
            elif name in res_params:
                raw = _roots.resolve_ref_or_placeholder(*res_params[name], cfg.roots)
            elif name == "threads" and pdef.default is None:
                raw = cfg.default_threads
            elif pdef.default is not None or pdef.type == "bool" or pdef.type == "str_list":
                raw = pdef.default
            else:
                continue
            try:
                value = self._coerce_param(name, pdef, raw)
                normalized[name] = value
            except Exception as exc:
                errors.append(FieldError(field=name, code="INVALID_PARAM", message=str(exc)))
        return normalized, errors

    def _normalize_params(
        self,
        spec: ToolSpec,
        params: dict[str, Any],
    ) -> tuple[dict[str, Any], list[FieldError]]:
        normalized, errors = self._coerce_params(spec, params)
        _apply_derived_params(spec, normalized, errors, params)
        return normalized, errors

    @staticmethod
    def _coerce_param(name: str, pdef: ParamDef, raw: Any) -> Any:
        if pdef.type == "bool":
            if raw is None:
                return None  # consistent with int/float: None means "user did not set"
            if isinstance(raw, bool):
                value = raw
            elif raw in {0, 1}:
                value = bool(raw)
            else:
                raise ValueError(f"{name} must be boolean")
        elif pdef.type == "int":
            if raw is None:
                return None
            if isinstance(raw, bool):
                raise ValueError(f"{name} must be an integer")
            value = int(raw)
        elif pdef.type == "float":
            if raw is None:
                return None
            if isinstance(raw, bool):
                raise ValueError(f"{name} must be a number")
            value = float(raw)
        elif pdef.type == "enum" or pdef.type == "str":
            if raw is None:
                return None
            value = str(raw)
        elif pdef.type == "str_list":
            if raw is None:
                value = []
            elif isinstance(raw, (list, tuple)):
                value = [str(item) for item in raw]
            else:
                raise ValueError(f"{name} must be a list of strings")
            for idx, item in enumerate(value):
                if not isinstance(item, str):
                    raise ValueError(f"{name}[{idx}] must be a string")
                if "\n" in item or "\r" in item:
                    raise ValueError(f"{name}[{idx}] must not contain newlines")
        else:
            raise ValueError(f"unsupported type for {name}: {pdef.type}")

        if pdef.type == "str_list":
            # Per-MS-level numeric lists (e.g. -SD:min_snr) carry the
            # range per element; the scalar check below cannot compare a list.
            # min_snr 0.0 used to pass here and fail the run 0.2 s in.
            for idx, item in enumerate(value):
                try:
                    number = float(item)
                except ValueError:
                    continue
                if pdef.min_value is not None and number < pdef.min_value:
                    raise ValueError(f"{name}[{idx}] must be at least {pdef.min_value}")
                if pdef.max_value is not None and number > pdef.max_value:
                    raise ValueError(f"{name}[{idx}] must be at most {pdef.max_value}")
        elif pdef.min_value is not None and value is not None:
            if pdef.exclusive_min and not (value > pdef.min_value):
                raise ValueError(f"{name} must be greater than {pdef.min_value}")
            if not pdef.exclusive_min and not (value >= pdef.min_value):
                raise ValueError(f"{name} must be at least {pdef.min_value}")
        if pdef.max_value is not None and value is not None and pdef.type != "str_list":
            if not (value <= pdef.max_value):
                raise ValueError(f"{name} must be at most {pdef.max_value}")
        if pdef.enum_values and value is not None and value not in pdef.enum_values:
            raise ValueError(f"{name} must be one of {pdef.enum_values}")

        if name in {"precision", "mz_precision", "inten_precision"} and value is not None and value not in {32, 64}:
            raise ValueError(f"{name} must be 32 or 64")
        if name == "mzmlb_compression_level" and value is not None and not (0 <= int(value) <= 9):
            raise ValueError("mzmlb_compression_level must be between 0 and 9")
        if name in {"mz_truncation", "inten_truncation"} and value is not None and int(value) < -1:
            raise ValueError(f"{name} must be >= -1")
        if name == "numpress_linear_abs_tol" and value is not None and float(value) < -1:
            raise ValueError("numpress_linear_abs_tol must be >= -1")

        return value

    def _validation_exception(self, validation: ValidationResult) -> ValidationError:
        # Include concrete error details in the exception message; otherwise
        # str(exc) is just generic "input validation failed" in runner logs.
        detail = "; ".join(
            getattr(e, "message", "") for e in validation.errors if getattr(e, "message", "")
        )
        suffix = f": {detail}" if detail else ""
        if any(err.code in {"UNKNOWN_PARAM", "INVALID_PARAM"} for err in validation.errors):
            return ParamError(
                "parameter validation failed" + suffix,
                errors=validation.errors,
                tool_info=validation.tool_info,
                resolved_binary=validation.resolved_binary,
                command_preview=validation.command_preview,
            )
        return InputError(
            "input validation failed" + suffix,
            errors=validation.errors,
            tool_info=validation.tool_info,
            resolved_binary=validation.resolved_binary,
            command_preview=validation.command_preview,
        )
