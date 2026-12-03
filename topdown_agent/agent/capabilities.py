"""Persist observations of loaded skills separately from lossy conversation summaries."""
from __future__ import annotations

import hashlib
import json
import re

from topdown_agent.agent.tool_result import Outcome, outcome


def integration_route() -> dict:
    """Describe the integration stages returned with unregistered workflow references."""
    return {
        "skill": "tool-integration",
        "next_step": "Use load_skill(name='tool-integration'), then write_file to create an adapter draft "
                     "under the workspace toolpacks directory from the confirmed executable interface.",
        "stages": [
            {"action": "write_file", "purpose": "Write the workspace adapter draft using the integration skill."},
            {"action": "find_tools", "purpose": "Search for the draft by name; fix invalid load results, then describe it."},
            {"action": "run_workflow", "purpose": "Test one input with wait=true and verify the actual outputs."},
            {"action": "register_toolpack", "purpose": "After verification, request registration through the existing approval card."},
        ],
    }


def with_integration_route(envelope: dict) -> dict:
    """Add guidance to an unregistered workflow reference without changing its result."""
    if envelope.get("ok") is False and re.search(r"\b(?:unknown|unregistered) tool\b",
                                                  json.dumps(envelope, ensure_ascii=False), re.I):
        route = integration_route()
        envelope["data"] = {**(envelope.get("data") or {}), "integration": route}
        envelope["message"] += " " + route["next_step"]
    return envelope


def capture(calls: list, results: list, previous: dict) -> dict:
    from topdown_agent.runtime import skills

    loaded = dict(previous)
    names = {tc["id"]: (tc.get("args") or {}).get("name") for tc in calls if tc.get("name") == "load_skill"}
    if not names:
        return loaded
    found = skills.discover()
    for result in results:
        name = names.get(result.tool_call_id)
        manifest = found.get(name)
        if not manifest or not str(result.content) or outcome(result) is Outcome.FAILED:
            continue
        loaded[name] = {"loaded": True, "source": str(manifest.dir / "SKILL.md"),
                        "sha256": hashlib.sha256(skills.render_skill_for_llm(manifest).encode()).hexdigest(),
                        "scripts": [str(manifest.dir / rel) for rel in manifest.resources if rel.startswith("scripts/")]}
    return loaded


def prompt_block(loaded: dict) -> str:
    rows = []
    for name, cap in sorted(loaded.items()):
        if not cap.get("loaded"):
            continue
        rows.append({"skill": name, "loaded": True, "source": cap["source"],
                     "sha256": cap["sha256"], "executable_scripts": cap["scripts"]})
    if not rows:
        return ""
    return ("## Loaded executable capabilities\n\n"
            "These skills were actually loaded in this conversation. Their scripts are available "
            "to execute through the existing execution tools, even after the full card leaves the "
            "summary. A script path is evidence of an available capability, not evidence that its "
            "dependencies or results have been verified. Reload the card if detailed steps are missing. "
            "Use each tool or script for the part it covers and write only the missing integration; "
            "the absence of a single tool covering the full request does not prevent composition.\n"
            + json.dumps(rows, ensure_ascii=False))
