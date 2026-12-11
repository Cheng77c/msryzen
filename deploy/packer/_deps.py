"""Dependency preflight for deploy.packer (clear error instead of an ImportError traceback)."""
from __future__ import annotations

import importlib.util
import sys

REQUIRED_MODULES = (("zstandard", "zstandard"), ("yaml", "pyyaml"))


def missing_dependencies() -> list[str]:
    """Return pip names of required third-party modules that cannot be imported."""
    return [pip for mod, pip in REQUIRED_MODULES if importlib.util.find_spec(mod) is None]


def check_dependencies() -> None:
    """Exit (CLI use) or raise ImportError (library use) with a readable message if deps are missing."""
    missing = missing_dependencies()
    if not missing:
        return
    message = (
        "deploy.packer requires missing Python packages: " + ", ".join(missing)
        + f"\n  interpreter: {sys.executable}\n"
        "  Run it from the locked environment (requirements.lock installed with --require-hashes);\n"
        "  deploy/linux/build-core.sh creates one automatically."
    )
    if sys.argv and (sys.argv[0] == "-m" or sys.argv[0].endswith("__main__.py")):
        sys.stderr.write("ERROR: " + message + "\n")
        raise SystemExit(2)
    raise ImportError(message)
