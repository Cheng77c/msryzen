"""Agent-layer error types.

These exceptions are raised by the adapter so that the tools layer never needs
to import runtime-internal exception classes directly.
"""
from __future__ import annotations


class AdapterError(Exception):
    """Base class for errors surfaced through the adapter boundary."""

    def __init__(self, message: str, error_code: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.retryable = retryable



class ParentNotCompletedError(AdapterError):
    def __init__(self, message: str = "") -> None:
        super().__init__(message, "PARENT_NOT_COMPLETED", retryable=False)
