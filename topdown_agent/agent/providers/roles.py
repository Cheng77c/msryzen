"""Role → pooled-profile mapping (owned by the provider layer, not the user).

Which internal role uses which capability tier is an architectural decision.
Users configure the tiers (main / aux); this table maps roles onto them.
"""
from __future__ import annotations

_PROFILE_FOR_ROLE: dict[str, str] = {
    "reason": "main",
    # The `task` sub-agent runs on the main tier, not aux (M2 §4.2, P5): what
    # gets delegated is the hard, many-file kind of work, and a conclusion from
    # the cheap tier is not one the parent would dare act on.
    "task": "main",
    "annotate": "aux",
    "experimentalist": "aux",
    "param_suggester": "aux",
}


def profile_for(role: str) -> str:
    """Return the pool profile name for an internal role. Raises KeyError on unknown role."""
    return _PROFILE_FOR_ROLE[role]
