"""Snapshot-style tests for the param-suggester prompt rendering.

We don't pin the full string (too brittle) — we assert that key sections
appear in a stable order with the expected content. If a future edit
deliberately reshuffles the prompt, update these assertions in the same
diff so reviewers see the change.
"""
from __future__ import annotations

from topdown_agent.runtime.param_suggester.prompts import (
    SYSTEM_PROMPT,
    render_user_prompt,
)
from topdown_agent.runtime.param_suggester.schema import (
    NodeBrief,
    PromptContext,
)


def _make_ctx(**overrides) -> PromptContext:
    base = dict(
        target_node_id_short="abcd1234",
        target_tool="topfd",
        target_schema={"type": "object", "properties": {"max_charge": {"type": "integer"}}},
        parent_outputs=["/o/x.mzML"],
        ancestors=[
            NodeBrief(
                node_id_short="par11111", tool="msconvert", status="COMPLETED",
                params={"profile": "vendor"}, output_files=["/o/x.mzML"],
                finished_at="2026-04-01",
            ),
        ],
        siblings=[
            NodeBrief(
                node_id_short="sib11111", tool="topfd", status="COMPLETED",
                params={"max_charge": 42}, output_files=["/o/sib.msalign"],
                finished_at="2026-04-15",
            ),
        ],
        prior_runs_same_tool=[],
        current_params=None,
        target_field=None,
    )
    base.update(overrides)
    return PromptContext(**base)


def test_system_prompt_states_role_and_invariants() -> None:
    assert "parameter suggestion" in SYSTEM_PROMPT.lower()
    assert "Never invent fields" in SYSTEM_PROMPT


def test_whole_form_prompt_section_order() -> None:
    prompt = render_user_prompt(_make_ctx())
    target_pos = prompt.index("Target node:")
    schema_pos = prompt.index("Tool JSON schema:")
    parent_pos = prompt.index("Parent output files:")
    ancestor_pos = prompt.index("Ancestors")
    sibling_pos = prompt.index("Siblings")
    prior_pos = prompt.index("Prior completed runs")
    instr_pos = prompt.index("Suggest values for whichever fields")

    assert target_pos < schema_pos < parent_pos < ancestor_pos
    assert ancestor_pos < sibling_pos < prior_pos < instr_pos


def test_per_field_prompt_emits_target_field_instruction() -> None:
    ctx = _make_ctx(
        target_field="max_charge",
        current_params={"activation": "FILE"},
    )
    prompt = render_user_prompt(ctx)
    assert "THIS FIELD ONLY: `max_charge`" in prompt
    assert "Current form values" in prompt
    assert '"activation": "FILE"' in prompt


def test_empty_lists_render_as_none() -> None:
    ctx = _make_ctx(ancestors=[], siblings=[], prior_runs_same_tool=[],
                    parent_outputs=[])
    prompt = render_user_prompt(ctx)
    assert "Parent output files: (none)" in prompt
    assert "Ancestors (nearest-first): (none)" in prompt
    assert "Siblings: (none)" in prompt


def test_brief_renders_id_tool_status_params() -> None:
    prompt = render_user_prompt(_make_ctx())
    assert "id=sib11111" in prompt
    assert "tool=topfd" in prompt
    assert "status=COMPLETED" in prompt
    assert '{"max_charge": 42}' in prompt


# ── Knowledge-layer integration ────────────────────────────────────────────────

def test_tool_knowledge_block_omitted_when_none() -> None:
    prompt = render_user_prompt(_make_ctx(tool_knowledge=None))
    assert "<tool_knowledge>" not in prompt
    assert "Project prior knowledge" not in prompt


def test_tool_knowledge_block_renders_when_present() -> None:
    knowledge = "## High-leverage\n- enable -l flag for +56.9% PFM"
    prompt = render_user_prompt(_make_ctx(tool_knowledge=knowledge))
    assert "<tool_knowledge>" in prompt
    assert "</tool_knowledge>" in prompt
    assert "enable -l flag" in prompt


def test_tool_knowledge_block_precedes_schema() -> None:
    knowledge = "## High-leverage\n- pick -l"
    prompt = render_user_prompt(_make_ctx(tool_knowledge=knowledge))
    knowledge_pos = prompt.index("<tool_knowledge>")
    schema_pos = prompt.index("Tool JSON schema:")
    assert knowledge_pos < schema_pos, (
        "tool_knowledge must render before schema so the LLM reads "
        "empirical priors before syntactical reference"
    )


def test_system_prompt_mentions_tool_knowledge_authority() -> None:
    """The directive about not silently overriding prior knowledge must
    appear in the system prompt; it's the only thing keeping the LLM
    from ignoring the injected card."""
    assert "<tool_knowledge>" in SYSTEM_PROMPT
    assert "authoritative" in SYSTEM_PROMPT.lower()


def test_verified_presets_render_with_provenance_and_unconstrained_marker() -> None:
    """Verified presets render id, scope, run_id, params, and explicit unconstrained labels."""
    from topdown_agent.runtime.param_suggester.schema import PresetBrief

    ctx = _make_ctx(verified_presets=[
        PresetBrief(
            id="ws-p1", scope="workspace", run_id="as-1",
            params={"max_charge": 45},
            metrics=["proteoform_pass_count=900@1% FDR (proteoform)"],
            unconstrained=False,
        ),
        PresetBrief(
            id="gl-p2", scope="global", run_id="wf-2",
            params={"max_charge": 35},
            metrics=["features=88@无约束口径"],
            unconstrained=True,
        ),
    ])
    prompt = render_user_prompt(ctx)
    assert "Verified parameter presets" in prompt
    assert "id=ws-p1" in prompt and "scope=workspace" in prompt and "run_id=as-1" in prompt
    assert "id=gl-p2" in prompt and "无约束口径" in prompt
    assert "preset:<id>" in SYSTEM_PROMPT
