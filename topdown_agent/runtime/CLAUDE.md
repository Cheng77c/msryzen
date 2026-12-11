# Runtime & Persistence Guidelines (`topdown_agent/runtime/`)

## Key File Map (update in same commit when adding/splitting/renaming core modules)
- `run_table.py` / `run_io.py` / `job_manager.py` / `dag_runner.py` — job records, no-follow `.msryzen/runs` I/O, job & DAG execution
- `background.py` / `auto_resume.py` / `task_lifecycle.py` / `tool_tasks.py` — auto-background threshold wrapper, recovery resume, async task tracking, tool setup task manager
- `store.py` / `state_db.py` / `session_data.py` / `session_delete.py` / `deletion_gate.py` — SQLite lifecycle, `_WakeSafeLock`, deletion safety
- `artifact_store.py` / `compare.py` / `draft_manager.py` / `redaction.py` — artifacts, run comparison, drafts, secret redaction
- `experimentalist/` (`controller.py`, `agent_bridge.py`, `runner_proc.py`, `stages/`) — AutoSearch closed-loop optimization
- `search_harness/` (`contracts.py`, `world_state.py`, `tool_adapter.py`, `input_binding.py`, `pipeline_executor.py`, `service_executor.py`, `judges.py`, `engine.py`, `_engine_helpers.py`, `registry.py`, `ptm_catalog.py`, `llm_proposer.py`, `runner_bridge.py`, `programs/param_tuning.py`, `programs/ptm_discovery.py`, `programs/truncation_profiling.py`, `programs/sav_mutation.py`, `programs/deep_characterization.py`) — decoupled search harness core, PTM catalog, live proposer, CLI runner bridge, and composable plugins

## Rules
- **Single source of truth (`runs`)**: `runs` table (via `repos/`) is the sole authority for job state and terminal reasons. Never reintroduce duplicate status tables or legacy `CANCELLED`-on-shutdown semantics (shutdown marks interrupted, not user-cancelled).
- **Host I/O symlink safety**: Never read or write `.msryzen/runs`, `output_root`, or workspace files with plain `open()` that follows untrusted symlinks; always use the no-follow / beneath-root primitives (`run_io`, `path_bounds.py`) and verify under real `bwrap` when touching boundary code.
- **Async & cross-loop safety**: No blocking I/O in `async def` (blockbuster raises `BlockingError`). Locks touched across event loops must wake via `call_soon_threadsafe` (see `_WakeSafeLock`) with bounded shutdown timeouts. Register background tasks with `task_lifecycle.py`; never drop `create_task` handles.
- **Auto-backgrounding & wakeups**: Foreground-to-background transition is owned by `background.py`; wakeup delivery goes through `repos/wake_outbox.py` + `agent/run_wake.py`.
- **Worker cold-start budget**: CLI/worker entrypoints (including `experimentalist/` AutoSearch runners) must lazy-import model SDKs so subprocess cold start stays well under the 5s registration/CPU budget.
- **Core checks**: `python -m pytest tests/runtime tests/invariants -n 4 --dist loadfile -q`.
