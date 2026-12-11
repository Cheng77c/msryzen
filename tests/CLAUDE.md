# Testing Guidelines (`tests/`)

## Key Directory Map (update when adding new test infrastructure)
- `tests/invariants/` — whole-repo AST/route/tool invariant suites (single-writer DB, I01 immutability, I11 path bounds, no legacy errors, no tool-name literals)
- `tests/helpers/` (`fake_model.py`, `request_scope.py`, `search_harness_e2e.py`, `state.py`, `tool_dirs.py`) — shared test fakes & DB/scope/tool-dir builders
- `tests/gate/` — unit tests for `premerge.sh`, `test_selector.py`, `test_audit.py`, `gate_stats.py`, `review_eval.py`, `repo_guard.py`
- `tests/golden/` — prompt & snapshot fixtures; `tests/slow-list.txt` — auto-marked slow tests

## Rules
- **Style & structure (T-1, T-2, Q1–Q5)**: Use pytest functions + fixtures (no `unittest.TestCase`); files ≤1000 lines, functions ≤80 lines, nesting ≤3. Shared helpers belong in `tests/helpers/` (never add stray `tests/_xxx.py`). Shared fixtures go in the nearest common `conftest.py`.
- **Fakes over mocks**: Prefer tmp-dir real SQLite (via `db.bootstrap`), fake tools, fake model servers, and injected clocks over implementation-coupled call mocks. Never use `time.sleep` to wait for real wall time.
- **Naming & assertions (T-3, T-4, T-6)**: English `snake_case` shaped `<condition>_<expected>` (no incident IDs or dataset names). Assert behavior and contracts, never prompt prose (use golden snapshots and `prompt_budget` tests for prompts). Use `@pytest.mark.parametrize` for state machines and interleavings.
- **Prove new guards can fail (T-5)**: Every new invariant, validator, or gate check must ship with a test that feeds broken input (or a faulty stub) and asserts the guard fails.
- **Anti-test-weakening rule**: Do not delete/loosen existing assertions or add `skip`/`xfail` to make a failing run green; `xfail` must always set `strict=True` with a verifiable reason. `premerge.sh` G14 flags all removed assertions and added skips for mandatory review audit.
- **Execution & isolation**: Fast tests must pass under `-n auto --dist loadfile` in any order. Always put `--basetemp` on local disk/RAM disk, never on shared NAS. Known-failure lists (`ci/known-failures-*.txt`) only shrink; fixed entries fail as XPASS until removed.
