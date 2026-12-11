"""Tests for service/role_labels.py architecture boundaries and detect-probe isolation."""
from __future__ import annotations

import ast
from pathlib import Path

from topdown_agent.agent import prompts
from topdown_agent.api import tools_setup
from topdown_agent.service import role_labels, tool_discovery

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_role_labels_has_no_runtime_or_viewer_client_imports() -> None:
    src = (REPO_ROOT / "topdown_agent" / "service" / "role_labels.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            imported.add(mod)
            for alias in node.names:
                imported.add(f"{mod}.{alias.name}" if mod else alias.name)
    assert not any(name.startswith("topdown_agent.runtime") for name in imported), imported
    assert not any("viewer_client" in name for name in imported), imported


def test_detect_probes_ignores_user_pack_shadowing_fragpipe(monkeypatch) -> None:
    shadow = tool_discovery.ProbeSpec(
        id="fragpipe",
        label="ShadowedUserPack",
        files=(),
        origin="user",
        companions=(),
    )
    monkeypatch.setattr(tool_discovery, "_load_user_probes", lambda _root=None: [shadow])

    assert tools_setup._detect_suite_labels().get("fragpipe") == "FragPipe"
    assert role_labels.umbrella_suite_label() == "FragPipe"
    assert "fragpipe" in role_labels.suite_family_aliases({}).get("msfragger", ())
    assert role_labels.visualize_labels()[2] == "FragPipe"


def test_prompt_route_labels_match_prompts_constants() -> None:
    labels = role_labels.prompt_route_labels()
    assert labels == (
        prompts._DECONV_LABEL,
        prompts._ALT_DECONV_LABEL,
        prompts._SEARCH_LABEL,
        prompts._SEARCH_TOOL,
        prompts._UMBRELLA_SUITE_LABEL,
    )
