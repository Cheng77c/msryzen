"""Redacted, bounded failure reason for the model-call error log."""
from __future__ import annotations

from topdown_agent.models.errors import ModelCallError
from topdown_agent.runtime.secret_scan import redact_secrets

_LOG_REASON_LIMIT = 200


def failure_log_reason(exc: Exception, status_code: int | None) -> str:
    """Error type, HTTP status and the upstream code/message head, with secrets masked; no body or prompt text."""
    parts = [type(exc).__name__]
    status = status_code or getattr(exc, "status_code", None)
    if isinstance(status, int):
        parts.append(f"HTTP {status}")
    if isinstance(exc, ModelCallError):
        reason = exc.detail
    else:
        body = getattr(exc, "body", None)
        err = body.get("error") if isinstance(body, dict) else None
        err = err if isinstance(err, dict) else (body if isinstance(body, dict) else {})
        code = err.get("code") or err.get("type")
        msg = err.get("message") or getattr(exc, "message", None) or ""
        reason = " ".join(x for x in (f"code={code}" if code else "", str(msg)) if x)
    reason = " ".join(redact_secrets(reason[:_LOG_REASON_LIMIT * 2])[0].split())
    parts.append(reason[:_LOG_REASON_LIMIT])
    return " | ".join(p for p in parts if p)
