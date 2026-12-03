"""TopDown Agent HTTP API layer (FastAPI).

This package is a thin HTTP facade over runtime/ and visualization/. It owns
no business logic — every endpoint either serializes state from JobStore or
delegates to runtime/visualization helpers.
"""
from topdown_agent.api.app import app

__all__ = ["app"]
