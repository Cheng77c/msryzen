"""Service-layer exceptions for UniProt operations."""


class UniProtServiceError(RuntimeError):
    """Base error for UniProt service-layer failures."""


class UniProtUpstreamError(UniProtServiceError):
    """Raised when the upstream UniProt client fails.

    ``status_code`` is UniProt's own HTTP status when there was a response.
    The caller needs it to tell "the query was wrong" (4xx — retrying the same
    call cannot help) from "UniProt was unwell" (5xx / timeout), which is the
    difference between an agent fixing its field name and an agent repeating
    the same rejected request six times.
    """

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
