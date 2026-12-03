"""Tunable constants for the multi-level context-compaction ladder (Spec A §9.2).

All values are initial estimates; tune against real long sessions / large
sweeps after rollout. Centralised here so the ladder layers (L0 in
tool_result_storage, L1/L2 in compaction) share a single source of truth.
"""
from __future__ import annotations

# ── L0: tool-result spill (char-based; applied in tools_node) ───────────────
TOOL_RESULT_SPILL_CHARS = 20_000       # single result over this → persist + handle
TOOL_RESULT_PREVIEW_CHARS = 2_000      # preview kept inline in the handle
TOOL_RESULT_TURN_BUDGET_CHARS = 200_000  # aggregate per-turn result budget
# Results over this are also written to the tool-results archive while staying inline, so
# the stub a checkpoint later masks them to points at a file that exists.
TOOL_RESULT_ARCHIVE_CHARS = 600

# ── L1 masking & ledgers (Settings holds compaction trigger/target/tail/summary thresholds) ──
# Sub-budget target caps prevent small windows (32K-128K) from exceeding target or window:
# tail (<=40%) + user verbatim (<=60%) <= target, summary <= 25% of target. At >=200K
# (including 1M), all three reach their full defaults (10K / 20K / 8K).
TAIL_TARGET_MAX_RATIO = 0.40
USER_VERBATIM_TARGET_MAX_RATIO = 0.60
SUMMARY_TARGET_MAX_RATIO = 0.25
# Safe ceiling for Stage 3 cooldown bypass so forced compaction fires before provider overflow.
BYPASS_WINDOW_SAFE_RATIO = 0.95

MASK_RESULT_MIN_CHARS = 600            # masked tool results above this size
MASK_ARGS_MIN_CHARS = 800              # masked tool-call arguments above this size
MASK_ARGS_KEEP_CHARS = 300             # …keeping their first this-many characters
ARTIFACT_LEDGER_MAX = 150              # entries kept in the artifact ledger
# What the masked span read (directories listed, files read with their line
# ranges, skills loaded), newest kept: shown after a checkpoint so the model
# re-reads only the part it needs instead of everything again.
READ_LEDGER_DIRS_MAX = 20
READ_LEDGER_FILES_MAX = 30
READ_LEDGER_SKILLS_MAX = 12
READ_LEDGER_RANGES_PER_FILE = 3

# ── L2: templated iterative summary (token-based; real measured prompt) ─────
L2_MIN_NEW_MESSAGES = 12              # at least this many new messages between two L2 runs
L2_FAILURE_COOLDOWN_S = 600            # back off this long after an L2 LLM failure
L2_OVERFLOW_MAX_RETRIES = 3            # 摘要请求自身超窗时，从最旧删起重试的次数上限
L2_COOLDOWN_BYPASS_MAX = 1             # 每个冷却周期最多强制这么多次
