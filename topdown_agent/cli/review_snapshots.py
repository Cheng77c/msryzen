"""Read completion-review snapshots for one conversation."""
from __future__ import annotations

import argparse
import json
import os
import re

from topdown_agent.agent import review_snapshot


_SECRET_NAME = re.compile(r"(?:^|_)(?:api_?key|access_?key|private_?key|key|token|secret|password|credential|credentials|pat)(?:_|$)", re.I)
_SECRET_ASSIGNMENT = re.compile(
    r"(?i)(\b(?:[a-z][a-z0-9_]*_)?(?:api_?key|access_?key|private_?key|key|token|secret|password|credentials?|pat)"
    r"(?:_[a-z0-9]+)*[\"']?\s*[:=]\s*[\"']?)([^\s\"'`,;}\]]+)"
)


def _redact_environment_values(value):
    """Avoid printing process environment secrets even when they occur in a message."""
    secrets = sorted(
        {
            v
            for k, v in os.environ.items()
            if v and len(v) >= 6 and not v.isdigit() and _SECRET_NAME.search(k)
        },
        key=len,
        reverse=True,
    )

    def clean(item):
        if isinstance(item, str):
            for secret in secrets:
                item = item.replace(secret, "[redacted]")
            return _SECRET_ASSIGNMENT.sub(r"\1[redacted]", item)
        if isinstance(item, list):
            return [clean(element) for element in item]
        if isinstance(item, dict):
            return {clean(key): "[redacted]" if isinstance(key, str) and _SECRET_NAME.search(key) else clean(element)
                    for key, element in item.items()}
        return item

    return clean(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Show recent completion-review snapshots")
    parser.add_argument("thread_id", help="conversation ID")
    parser.add_argument("--limit", type=int, default=10, help="number of records (1–50)")
    parser.add_argument("--full", action="store_true", help="include messages and conclusions; environment secrets are redacted")
    args = parser.parse_args()
    try:
        entries = review_snapshot.read(args.thread_id, limit=args.limit)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if not args.full:
        fields = ("time", "thread_id", "turn_id", "review_id", "review_attempt", "transport_attempt",
                  "kind", "parse_error", "call_error", "route", "truncated", "facts_sources")
        entries = [{field: item[field] for field in fields if field in item} for item in entries]
    print(json.dumps(_redact_environment_values(entries), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
