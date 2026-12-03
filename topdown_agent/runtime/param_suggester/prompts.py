"""System + user prompt rendering for the param-suggester subagent.

Pure string formatting — no LLM call, no I/O. Snapshot-tested in
``tests/runtime/test_param_suggester/test_prompts.py``.
"""
from __future__ import annotations

import json

from .schema import NodeBrief, PresetBrief, PreviousRun, PromptContext

SYSTEM_PROMPT = """\
You are a parameter suggestion assistant for a top-down proteomics
pipeline. The user is filling parameters for a tool node in a run tree.

You will receive:
- The tool's JSON schema (including parameter descriptions and defaults)
- The parent node's output files
- A small set of ancestor nodes, sibling nodes, and prior completed runs
  of the same tool in this thread
- OPTIONALLY a `Previous run of the target node` section. When this is
  present, the user has already run this exact node once and is asking
  what to TWEAK for the next run. Treat that prior run as the primary
  signal: react to its outputs, error message, exit code, log tail —
  whichever is informative. If it failed, suggest params that plausibly
  fix the failure. If it succeeded, suggest variations the user might
  want to explore (e.g. tighter tolerance, different mode), not just
  the same params again.
- For per-field requests: the parameters the user has already filled,
  and the specific field that needs a value

Your job:
- Propose values that are consistent with the surrounding tree state.
- Cite your reasoning concretely: which sibling node, which file
  extension, which prior-run param, or which error in the previous
  run drove the choice. One sentence per field. Avoid generic
  statements like "reasonable default".
- For per-field requests (target_field is set), return ONLY that field
  in the `fields` array. If you genuinely have no opinion better than
  the schema default for that one field, an empty `fields` array is
  acceptable.
- For whole-form requests (no target_field), the user explicitly asked
  for help filling the form — be GENEROUS. Suggest a value for every
  field where you can give *any* defensible reason: schema description,
  parent file extension, common practice for the tool, sibling node
  values, prior-run params, or previous-run diagnostics. The schema's
  own default is a valid suggestion when nothing else applies — cite it
  as "schema default for `<field>`: <one-sentence rationale from the
  field's description>". Returning an empty `fields` array on a
  whole-form request is almost always wrong; the user clicked the
  button expecting suggestions to act on, not a vote of "no opinion".
- Never invent fields not present in the tool's JSON schema.
- Use `overall_note` only when there is a non-obvious cross-field
  caveat the user should see (e.g. "two of these fields must change
  together"). Otherwise omit it or set it to JSON null. Do NOT write
  the literal string "null", "none", or an empty string — those render
  as visible noise in the UI.
- When a `<tool_knowledge>` block is present, treat it as the
  authoritative project-specific prior. Cite specific bullet points
  from it in your `reason` strings when applicable (e.g. "per
  high-leverage tuning point on `-l` (+56.9% in tabb_2023_replication)").
  If your suggestion contradicts a high-leverage tuning point listed
  there, you MUST acknowledge the contradiction in the field's reason
  and explain why this case is different. Do not silently override
  prior knowledge.
- When a `Verified parameter presets` section is present, treat it as
  run-verified parameter provenance (respecting any `无约束口径` marker).
  Whenever you adopt a parameter value from a preset, cite
  `preset:<id> (<run_id>, <metric>@<constraint>)` in that field's `reason`.
"""


def _render_brief_list(label: str, items: list[NodeBrief]) -> str:
    if not items:
        return f"{label}: (none)\n"
    lines = [f"{label}:"]
    for n in items:
        compact_params = json.dumps(n.params, sort_keys=True)
        outputs = ", ".join(n.output_files[:3])
        if len(n.output_files) > 3:
            outputs += f", … (+{len(n.output_files) - 3} more)"
        lines.append(
            f"  - id={n.node_id_short} tool={n.tool} status={n.status} "
            f"finished_at={n.finished_at or '-'}\n"
            f"    params={compact_params}\n"
            f"    outputs=[{outputs}]"
        )
    return "\n".join(lines) + "\n"


def _render_previous_run(pr: PreviousRun) -> str:
    """Render the target's most recent run as a prominent section. Only
    includes fields that carry signal — empty fields are omitted to
    keep the prompt tight."""
    lines = [
        "Previous run of the target node — THIS is what the user is iterating on:",
        f"  status:        {pr.status}",
        f"  params_used:   {json.dumps(pr.params_used, sort_keys=True)}",
    ]
    if pr.exit_code is not None:
        lines.append(f"  exit_code:     {pr.exit_code}")
    if pr.error_code:
        lines.append(f"  error_code:    {pr.error_code}")
    if pr.error_message:
        lines.append(f"  error_message: {pr.error_message}")
    if pr.cancel_reason:
        lines.append(f"  cancel_reason: {pr.cancel_reason}")
    if pr.warnings:
        joined = "; ".join(pr.warnings[:5])
        if len(pr.warnings) > 5:
            joined += f" (+{len(pr.warnings) - 5} more)"
        lines.append(f"  warnings:      {joined}")
    if pr.output_files:
        out_preview = ", ".join(pr.output_files[:5])
        if len(pr.output_files) > 5:
            out_preview += f", … (+{len(pr.output_files) - 5} more)"
        lines.append(f"  output_files:  [{out_preview}]")
    if pr.log_tail:
        lines.append("  log_tail (last lines):")
        lines.append("    " + pr.log_tail.replace("\n", "\n    "))
    return "\n".join(lines) + "\n"


def _render_verified_presets(items: list[PresetBrief]) -> str:
    if not items:
        return ""
    lines = ["Verified parameter presets (active, workspace-first):"]
    for p in items:
        compact_params = json.dumps(p.params, sort_keys=True, ensure_ascii=False)
        metrics_text = "; ".join(p.metrics) if p.metrics else "无约束口径"
        tag = " [无约束口径]" if p.unconstrained else ""
        lines.append(
            f"  - id={p.id} scope={p.scope} run_id={p.run_id}{tag}\n"
            f"    params={compact_params}\n"
            f"    metrics=[{metrics_text}]"
        )
    return "\n".join(lines) + "\n"


def render_user_prompt(ctx: PromptContext) -> str:
    """Deterministic user-message rendering. Sections are emitted in a
    fixed order so snapshot tests are stable."""
    parts: list[str] = []

    parts.append(
        f"Target node: id={ctx.target_node_id_short} tool={ctx.target_tool}\n"
    )

    if ctx.tool_knowledge:
        # Place the prior knowledge BEFORE the JSON schema so the LLM
        # reads "what we care about" first, then sees schema syntax.
        # Boundaries delimited by an XML-style tag so the model is less
        # likely to confuse this section with the user's content.
        parts.append(
            "Project prior knowledge for this tool — treat as authoritative\n"
            "background; the JSON schema below describes syntax, this section\n"
            "describes our empirical experience:\n"
            f"<tool_knowledge>\n{ctx.tool_knowledge}\n</tool_knowledge>\n"
        )

    parts.append(
        f"Tool JSON schema:\n```json\n"
        f"{json.dumps(ctx.target_schema, indent=2, sort_keys=True)}\n```\n"
    )

    if ctx.parent_outputs:
        parts.append(
            "Parent output files:\n"
            + "\n".join(f"  - {p}" for p in ctx.parent_outputs)
            + "\n"
        )
    else:
        parts.append("Parent output files: (none)\n")

    # Surface the previous run *before* the broader tree context so the
    # LLM treats it as the primary signal it's reacting to.
    if ctx.previous_run is not None:
        parts.append(_render_previous_run(ctx.previous_run))

    parts.append(_render_brief_list("Ancestors (nearest-first)", ctx.ancestors))
    parts.append(_render_brief_list("Siblings", ctx.siblings))
    parts.append(_render_brief_list(
        "Prior completed runs of the same tool in this thread",
        ctx.prior_runs_same_tool,
    ))
    if ctx.verified_presets:
        parts.append(_render_verified_presets(ctx.verified_presets))

    if ctx.current_params is not None:
        parts.append(
            f"Current form values (already filled by user):\n```json\n"
            f"{json.dumps(ctx.current_params, indent=2, sort_keys=True)}\n```\n"
        )

    if ctx.target_field is not None:
        parts.append(
            f"Suggest a value for THIS FIELD ONLY: `{ctx.target_field}`. "
            f"Return exactly one entry in `fields` for this field name.\n"
        )
    else:
        parts.append(
            "Suggest values for whichever fields you can improve over the "
            "schema defaults given the context above.\n"
        )

    return "\n".join(parts)


__all__ = ["SYSTEM_PROMPT", "render_user_prompt"]
