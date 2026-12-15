# Agent Layer Guidelines (`topdown_agent/agent/`)

## Key File Map (update in same commit when adding/splitting/renaming core modules)
- `graph.py` / `reason_steps.py` / `finalize.py` — LangGraph wiring, step-wise reasoning, single `goto=END` exit & `agent_segment` logging
- `request_scope.py` / `request_state.py` / `run_wake.py` / `thread_stop.py` — request lifecycle, wake planning/delivery, stop handling
- `permissions.py` / `approval*.py` / `bash_*.py` / `inplace_guard.py` / `sensitive_paths.py` — approval tiers & shell/path security gates
- `tool_registry.py` / `tool_result.py` / `tools/_shared.py` — tool metadata, unified result reader, `tool_error`/`exception_to_error`
- `tools/_availability.py` — which shell tools (Windows `bash` and `web_fetch` through it, `python_kernel`) this machine can run; decided once, filters the tool list before `task` slices it and `allowed_actions` hints; `tools/_winshell.py` — bash on Windows: Git Bash under winlaunch, reap, start errors
- `bash_credentials.py` — the product's real state dir as a credential location: every word followed to its paths (cd forms, globs, variables); reading it is denied, a content scan above it asks with its own card; `bash_archive.py` — archive listing/creation shapes
- `prompts.py` / `prompt_budget.py` / `compaction.py` / `anomaly.py` / `heal.py` / `retry_ledger.py` — prompt layout, compaction, anomaly & retries
- `tools/task_integrate*.py` — `task(profile='integrate_tool')` sub-agent: loop, gates, receipt; `_actions` decides which `register_toolpack` actions run inside it and records acquire/link as proposals for the parent's approval gate
- `goal*.py` — goal-mode state machine, ledger, replay verification, progress/budget control
- `tools/toolpack*.py` — `register_toolpack`, one tool for the §6.3 onboarding actions: schema/dispatch (`_onboard`), read-only catalog/help/plan/detect (`_catalog`), sandboxed program probing & draft linting (`_probe`), background acquire on `runtime/tool_tasks` (`_acquire`), link core shared with `/api/tools/guided` (`_link`), link/scaffold/verify/remove (`_actions`), approval cards (`_approval`), draft register/reopen (`toolpack.py`, `_check`)

## Rules
- **Graph & node boundaries**: Keep `graph.py` strictly as node shells and graph wiring. Reasoning logic lives in `reason_steps.py` (`reason` body ≤60 lines); `goto=END` is allowed **only** in `finalize.py`, and every exit must write exactly one `agent_segment` record with an enum `exit` reason.
- **Request & wake state**: `request_scope.py` and `request_state.py` own request lifecycle. Compute `jobs_in_flight` and segment terminal state on the same atomic snapshot to avoid races that downgrade wakeups into report-only mode.
- **Tool envelopes & errors**: All tool failures must go through `tool_error(...)` or `exception_to_error(...)` in `tools/_shared.py` and be read via `tool_result.py`. Never return `"Error: ..."` strings or `{"ok": false, "error": ...}`.
- **Permissions & bash rules**: Changes to `permissions.py`, `approval.py`, `bash_rules.py`, `bash_targets*.py`, `inplace_guard.py`, or `sensitive_paths.py` are **core-path security changes** (fail-closed, dual-track review). Handle `--opt=value`, glued short options, backslash paths, and in-place editors (`sed -i`, `perl -pi`); reject direct platform compute-tool invocation in `bash` and direct to `run_workflow`.
- **Prompts & subagent context**: Keep static prompt prefix within `prompt_budget.py` limits. When trimming prompts or `SUBAGENT.md`, diff line-by-line — never drop a behavioral rule just to satisfy a char budget. Tool-integration drafting scripts must emit placeholders, never raw tool `--help` text into parent receipts.
- **Core checks**: `python -m pytest tests/agent tests/invariants -n 4 --dist loadfile -q` and `scripts/golden/model_view.py check` for `refactor:` commits.
