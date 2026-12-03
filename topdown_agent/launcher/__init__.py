"""MSRyzen local service launcher package.

Entry script shape for installer packaging (L-6):
``~/.local/bin/msryzen`` execs ``<current runtime>/core/bin/python -m topdown_agent.launcher "$@"``.
"""
from __future__ import annotations

from topdown_agent.launcher.cli import main

__all__ = ["main"]
