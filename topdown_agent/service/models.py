from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

# Tool names are validated at runtime against the TOOL_SPECS registry
# (service/service.py `_resolve_tool`, templates/loader.py, runtime/dag_runner.py),
# not by this alias. A Literal here was never authoritative: 14 of the 30
# registered tools were never listed in it yet run in production, and the
# toolpack channel registers tools at import time. See
# docs/design/tool-integration-channel.md.
ToolName = str


class MultiParentPolicy(str, Enum):
    """Whether a tool can receive multiple parent nodes (DAG merge semantics).

    Used by draft_manager to validate parent_node_ids cardinality at draft
    creation and by the frontend (via API) to render multi-handle slots on
    merge-capable nodes.

    Spec: docs/design/dag-upgrade.md §2.5.
    """

    SINGLE = "single"      # Exactly 1 parent (all top-down tools default to this)
    OPTIONAL = "optional"  # 1 or N parents accepted (e.g. IonQuant: single-sample or cross-sample LFQ)
    REQUIRED = "required"  # Must have >= 2 parents (pure merge nodes: iProphet, group-FDR)


@dataclass(frozen=True, slots=True)
class ParamDef:
    name: str
    type: Literal["str", "int", "float", "bool", "enum", "str_list"]
    default: Any = None
    required: bool = False
    description: str = ""
    enum_values: tuple[str | int, ...] | None = None
    primary: bool = False
    min_value: float | None = None
    max_value: float | None = None
    exclusive_min: bool = False
    # What the parameter does to the answer: "result" (changes what the run
    # reports; echoed in the run facts when it differs from the default),
    # "resource", "output_format", or "" (not declared).
    effect: Literal["result", "resource", "output_format", ""] = ""


@dataclass(frozen=True, slots=True)
class ToolProgress:
    tool: ToolName
    status: Literal["running", "completed", "failed"]
    message: str
    timestamp: str
    elapsed_seconds: float
    current: int | None = None
    total: int | None = None
    percent: float | None = None
    last_log_line: str | None = None


@dataclass(frozen=True, slots=True)
class ToolResult:
    tool: ToolName
    run_id: str
    status: Literal["completed", "failed", "cancelled"]
    output_dir: str
    output_files: tuple[str, ...]
    params_used: dict[str, Any]
    exit_code: int | None
    started_at: str
    finished_at: str
    duration_seconds: float
    warnings: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    log_file: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    log_tail: str | None = None
    cancelled_reason: str | None = None


@dataclass(frozen=True, slots=True)
class ToolInfo:
    name: ToolName
    binary: str
    version: str
    supported_input_extensions: tuple[str, ...]
    expected_output_patterns: tuple[str, ...]
    param_schema: dict[str, Any]
    # DAG upgrade (docs/design/dag-upgrade.md §2.5): merge policy exposed to
    # the frontend so React Flow's isValidConnection / multi-handle UI knows
    # whether a tool accepts more than one parent.
    multi_parent: MultiParentPolicy = MultiParentPolicy.SINGLE


@dataclass(frozen=True, slots=True)
class FieldError:
    field: str
    code: str
    message: str


@dataclass(frozen=True, slots=True)
class ValidationResult:
    valid: bool
    tool_info: ToolInfo
    resolved_binary: str
    normalized_params: dict[str, Any]
    command_preview: tuple[str, ...]
    errors: tuple[FieldError, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ToolBinaryConfig:
    binary: str
    launcher: str | None = None
    version: str | None = None
    # [tools.<name>] supported_versions = [">=4.0", "<5"]: a program the customer
    # installed or pointed at must satisfy every rule (service/tool_supply.py).
    supported_versions: tuple[str, ...] = ()
    # False when the section only carried `supported_versions` / params: the program
    # named here is then the spec's own default, not something the package declared.
    declared: bool = True
    # False when [tools.<name>] omitted `binary` (e.g. set only `launcher`), so [roots]
    # retains precedence over spec.default_binary.
    explicit_binary: bool = True
    # [tools.<name>.params] of tool_service.toml: constant overrides for a
    # builder's own ParamDefs whose default is a sibling path on the machine
    # that built the Linux default (a co-located jar, a native reader dir).
    # Merged under whatever the caller already passed (per-tool sibling-path
    # defaults such as msbooster's diann_path/unimod_obo/batmass_io_jar, crystalc's
    # grppr_jar_path, and opair's glycan_mods_file/dotnet_bin).
    # dotnet_bin, ptmshepherd's classpath_extra, diatracer's bruker_lib_dir —
    # none of those are `binary`/`launcher`, so registry.locate() never saw
    # them and every one stayed hardcoded to an /opt/fragpipe-tools path).
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ToolServiceConfig:
    binaries: dict[ToolName, ToolBinaryConfig] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    heartbeat_interval: float = 5.0
    # Periodic flush cadence for the on-disk <tool>_stdout.log. The top-down
    # Logs panel polls that file by byte offset every ~1s, so writes must reach
    # disk during the run. We flush on an interval (not per-line) to bound NFS
    # round-trips — see runner.run_tool_process.
    log_flush_interval: float = 1.0
    log_encoding: str = "utf-8"
    log_decode_errors: str = "replace"
    kill_grace_seconds: float = 10.0
    default_threads: int = 4
    # L3 sandbox — raw per-tool resource-quota config (parsed from
    # tool_service.toml [process.limits] / [tools.X.limits]). Resolved to
    # concrete bytes by service.limits.resolve_limits at run time.
    limits_default: dict[str, Any] = field(default_factory=dict)
    tool_limits: dict[str, dict[str, Any]] = field(default_factory=dict)
    # [disk] of tool_service.toml: `min_free_bytes` (default 1 GiB) and
    # `probe_bytes` (default 1 MiB). See service/submit_guard.py.
    disk: dict[str, Any] = field(default_factory=dict)
    # [supply] bundled = [...] of tool_service.toml: the tools this package
    # ships. None when the config carries no such list (a development tree).
    bundled_tools: frozenset[str] | None = None
    # [supply] java = "..." / dotnet = "...": the runtimes the package ships, which
    # start a customer's own jar / dll before any on PATH is looked for.
    runtimes: dict[str, str] = field(default_factory=dict)
    # [roots] of tool_service.toml: deployment directories keyed by root name.
    roots: dict[str, str] = field(default_factory=dict)


class ToolError(Exception):
    def __init__(
        self,
        message: str = "",
        *,
        tool_info: ToolInfo | None = None,
        run_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.tool_info = tool_info
        self.run_id = run_id


class InvalidStateError(ToolError):
    """The requested operation is invalid for the current handle state."""


class ValidationError(ToolError):
    def __init__(
        self,
        message: str = "",
        *,
        errors: tuple[FieldError, ...] = (),
        tool_info: ToolInfo | None = None,
        resolved_binary: str | None = None,
        command_preview: tuple[str, ...] | None = None,
        run_id: str | None = None,
    ) -> None:
        super().__init__(message, tool_info=tool_info, run_id=run_id)
        self.errors = errors
        self.resolved_binary = resolved_binary
        self.command_preview = command_preview


class InputError(ValidationError):
    pass


class ParamError(ValidationError):
    pass


class ExecutionError(ToolError):
    def __init__(
        self,
        message: str,
        *,
        exit_code: int | None = None,
        log_tail: str = "",
        tool_info: ToolInfo | None = None,
        run_id: str | None = None,
    ) -> None:
        super().__init__(message, tool_info=tool_info, run_id=run_id)
        self.exit_code = exit_code
        self.log_tail = log_tail


class OutputError(ToolError):
    def __init__(
        self,
        message: str,
        *,
        tool_info: ToolInfo | None = None,
        run_id: str | None = None,
    ) -> None:
        super().__init__(message, tool_info=tool_info, run_id=run_id)


class ToolCancelledError(ToolError):
    pass
