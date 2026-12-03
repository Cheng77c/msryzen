"""Cursor-based pagination utilities for UniProt service."""

import base64
import json
from typing import Any


def encode_cursor(next_url: str) -> str:
    """Encode the next-page URL into an opaque cursor string."""
    data = {"next_url": next_url}
    return base64.urlsafe_b64encode(json.dumps(data).encode("utf-8")).decode("ascii")


def decode_cursor(cursor: str) -> str:
    """Decode an opaque cursor string back to the next-page URL."""
    try:
        json_bytes = base64.urlsafe_b64decode(cursor.encode("ascii"))
        data = json.loads(json_bytes.decode("utf-8"))
        if "next_url" not in data:
            raise ValueError("Cursor missing 'next_url' field")
        url = data["next_url"]
        if not isinstance(url, str) or not url:
            raise ValueError("Invalid URL value in cursor")
        return url
    except (json.JSONDecodeError, UnicodeDecodeError, base64.binascii.Error) as e:
        raise ValueError(f"Invalid cursor format: {e}") from e


def paginate_results(
    results: list[dict[str, Any]],
    *,
    next_url: str | None = None,
    total: int | None = None,
) -> dict[str, Any]:
    """Build a paginated response dict."""
    response: dict[str, Any] = {"results": results}
    if total is not None:
        response["total"] = total
    if next_url:
        response["next_cursor"] = encode_cursor(next_url)
    return response
