from typing import TYPE_CHECKING, Any

from .models import (
    ExecutionError,
    FieldError,
    InputError,
    InvalidStateError,
    OutputError,
    ParamDef,
    ParamError,
    ToolBinaryConfig,
    ToolCancelledError,
    ToolError,
    ToolInfo,
    ToolName,
    ToolProgress,
    ToolResult,
    ToolServiceConfig,
    ValidationError,
    ValidationResult,
)

if TYPE_CHECKING:
    from .service import RunHandle, ToolService

# ``service.service`` pulls in the runtime and the model SDKs; it is loaded on first use so that
# importing a submodule (the conversion worker's cold start) does not pay for it (L10-F5).
_LAZY = {"RunHandle", "ToolService"}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        from . import service as _service

        return getattr(_service, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ExecutionError",
    "FieldError",
    "InputError",
    "InvalidStateError",
    "OutputError",
    "ParamDef",
    "ParamError",
    "RunHandle",
    "ToolBinaryConfig",
    "ToolCancelledError",
    "ToolError",
    "ToolInfo",
    "ToolName",
    "ToolProgress",
    "ToolResult",
    "ToolService",
    "ToolServiceConfig",
    "ValidationError",
    "ValidationResult",
]
