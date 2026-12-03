"""The AutoSearch runner cold start must not import google.genai (L10-F6, D-906)."""
from __future__ import annotations

import subprocess
import sys

PROBE = (
    "import sys, topdown_agent.cli.run\n"
    "print(sorted(m for m in ('google.genai', 'langchain_google_genai') if m in sys.modules))\n"
)


def test_runner_import_loads_no_google_genai() -> None:
    out = subprocess.run([sys.executable, "-B", "-c", PROBE], capture_output=True, text=True,
                         check=True, timeout=120)
    assert out.stdout.strip() == "[]"
