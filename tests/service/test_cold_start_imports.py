"""The conversion worker cold start must not import the model SDKs (L10-F5, D-896)."""
from __future__ import annotations

import subprocess
import sys

SDKS = ("anthropic", "openai", "google.genai", "langchain_openai")

PROBE = (
    "import sys, topdown_agent.service.library_conversion\n"
    f"print(sorted(m for m in {SDKS!r} if m in sys.modules))\n"
)


def test_library_conversion_import_loads_no_model_sdk() -> None:
    out = subprocess.run([sys.executable, "-B", "-c", PROBE], capture_output=True, text=True,
                         check=True, timeout=120)
    assert out.stdout.strip() == "[]"
