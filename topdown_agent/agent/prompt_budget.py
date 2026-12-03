"""Centralized character and structural budgets for prompts and skill cards.

Single source of truth for static prompt ceilings, skill-catalog budgets,
skill-card structural limits, and turn-injection caps.
"""
from __future__ import annotations

# Static system prompt ceiling in characters.
SYSTEM_PROMPT_MAX_CHARS = 12_500

# Skill catalog (second block of the stable prefix) and runtime warnings.
SKILL_CATALOG_CHAR_BUDGET = 16_000
CONFIG_WARNING_CHAR_BUDGET = 600
SKILL_INDEX_LINE_MAX_CHARS = 160

# Skill card body and formatting limits (procedure, subagent, and knowledge cards).
SKILL_PROCEDURE_MAX_CHARS = 4_000
SKILL_SUBAGENT_MAX_CHARS = 6_000
SKILL_KNOWLEDGE_MAX_CHARS = 6_000
SKILL_MAIN_MAX_LINES = 500
SKILL_STEP_LIST_MAX = 5
SKILL_CODE_BLOCK_MAX_LINES = 8

# Per-segment skill loading and explicit-mention caps.
MAX_EXPLICIT_SKILLS = 3
MAX_SKILL_LOADS_PER_SEGMENT = 6

# Key-node objective block and wake-facts budgets.
OBJECTIVE_BLOCK_MAX_CHARS = 2_000
# Measured across max-capped wake payloads (subagent=4000 chars * 1.2 rounded up to 100).
WAKE_FACTS_MAX_CHARS: int = 4_800
