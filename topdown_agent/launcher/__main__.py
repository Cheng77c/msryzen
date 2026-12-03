"""Module entrypoint for ``<runtime>/core/bin/python -m topdown_agent.launcher``."""
from __future__ import annotations

import sys

from topdown_agent.launcher.cli import main

if __name__ == "__main__":
    sys.exit(main())
