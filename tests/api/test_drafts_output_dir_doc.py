"""S4: the comment above POST /drafts' default output_dir names the directory the allocator really makes
(runtime/run_naming.run_dirname, WIN-PATH-2: `<yymmdd>-<HHMMSS>-<label>-<oid6>`); a stale name there misleads."""
from __future__ import annotations

import asyncio
import re
from pathlib import Path

from topdown_agent.agent.adapter import alloc_output_dir_under
from topdown_agent.workspace import layout

REPO = Path(__file__).resolve().parents[2]
SHAPE = "<yymmdd>-<HHMMSS>-draft-<oid6>"


def test_drafts_comment_names_the_directory_the_allocator_makes(tmp_path):
    leaf = Path(asyncio.run(alloc_output_dir_under(tmp_path, "th", label="draft", domain="td"))).name
    assert re.fullmatch(r"\d{6}-\d{6}-draft-[0-9a-f]{6}", leaf), leaf
    src = (REPO / "topdown_agent/api/drafts.py").read_text()
    assert f"{layout.PRODUCT_RUNS_DIR}/{SHAPE}/<tool>" in src
