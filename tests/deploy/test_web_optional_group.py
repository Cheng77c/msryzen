"""Crawl4AI must stay isolated outside the main agent environment.

Its ``unclecode-litellm`` dependency exposes a top-level ``litellm`` package and
pins newer ``cryptography``; keeping it in a separate virtualenv pointed to by
``STUDIO_WEB_FETCH_PYTHON`` avoids polluting main environment resolution.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

_ROOT = Path(__file__).resolve().parents[2]
_GROUP_MARKER = re.compile(r"^#\s*\[([A-Za-z0-9_.-]+)\]\s*$")


def _declared(path: Path) -> set[str]:
    names = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        if _GROUP_MARKER.match(raw.strip()):
            continue
        line = raw.partition("#")[0].strip()
        if line:
            names.add(canonicalize_name(Requirement(line).name))
    return names


def test_the_web_fetch_component_is_declared_in_its_own_file() -> None:
    web = _ROOT / "requirements-web.txt"
    assert web.is_file(), "requirements-web.txt 必须入库——它是部署唯一的安装说明"
    assert "crawl4ai" in _declared(web)


def test_the_reason_it_is_separate_is_written_down_next_to_it() -> None:
    """A separate file with no explanation gets merged back in by the next person."""
    text = (_ROOT / "requirements-web.txt").read_text(encoding="utf-8")
    assert "unclecode-litellm" in text
    assert "cryptography" in text
    assert "STUDIO_WEB_FETCH_PYTHON" in text


def test_crawl4ai_is_in_neither_the_runtime_manifest_nor_the_lock() -> None:
    assert "crawl4ai" not in _declared(_ROOT / "requirements.txt")
    lock = (_ROOT / "requirements.lock").read_text(encoding="utf-8")
    for forbidden in ("crawl4ai", "unclecode-litellm", "patchright"):
        assert forbidden not in lock.lower(), forbidden


def test_the_server_never_imports_crawl4ai() -> None:
    """The runner that does import it is a source *string* shipped into the
    sandbox and executed by another interpreter. Nothing in the server's import
    graph may reach for it — that is what keeps the packaging contract in
    test_runtime_dependencies.py satisfiable at all.

    Read with the same tool that contract uses (ast, not a regex): a regex sees
    the import line inside the runner string and would forbid the one place the
    text is allowed to appear."""
    hits = []
    for path in (_ROOT / "topdown_agent").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            if any(n.split(".", 1)[0] == "crawl4ai" for n in names):
                hits.append(str(path))
    assert not hits, hits


def test_the_runner_source_is_the_one_place_crawl4ai_is_named() -> None:
    """And it really is there — a runner that stopped importing Crawl4AI would
    silently be fetching with something else."""
    from topdown_agent.service import web_fetch

    assert "from crawl4ai import" in web_fetch.RUNNER_SOURCE
