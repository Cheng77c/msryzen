# Compute Tools & Sandbox Guidelines (`topdown_agent/service/`)

## Key File Map (update in same commit when adding/splitting/renaming core modules)
- `tooldefs/` / `specs.py` / `declarative.py` / `registry.py` — declarative `tool.yaml` manifests, single loader & validator
- `execution/` (`engine.py`, `stage.py`, `staging_io.py`, `build.py`, `launch.py`, `monitor.py`, `judge.py`) — modular tool execution pipeline
- `executors/` (`argv.py`, `config_file.py`, `hooks.py`, `steps.py`) — command rendering & retained Python hooks
- `*sandbox*.py` (`sandbox.py`, `toolsandbox*.py`) / `beneath_io.py` / `state_dir_guard.py` / `submit_guard.py` — bwrap mounts, no-follow I/O & preflight guards
- `staging.py` / `stepplan.py` / `modification_contract.py` / `checks.py` — input staging, step plans, semantic preflight

## Rules
- **Declarative tool definitions**: Tool manifests live under `service/tooldefs/` with a single loader/validator. Never hardcode compute tool names in platform branches (D6; enforced by `tests/invariants/test_tool_name_literals.py`). Only retain Python hooks where byte-exact golden parity requires them, with explicit rationale and unit tests.
- **Input staging & immutability**: Upstream/raw inputs must never be mutated (`tests/invariants/test_i01_inputs_immutable.py`). Default staging uses symlinks; any tool whose output filename collides with its input path (e.g., `msconvert` on `.mzML`/`.mzXML`) **must** declare `place: path`.
- **Scientific preflight checks**: Fail-closed before submitting runs when input semantics are invalid (e.g., `FASTA_HAS_DECOY` when template also appends decoys; TopPIC FDR unit/range validation; default 1% FDR when decoy is enabled without explicit cutoff type).
- **Sandbox & host security**: All sandbox mounts (`sandbox.py`), `output_root`, and host staging I/O must use no-follow / beneath-root primitives and keep `STUDIO_STATE_DIR` outside writable mounts. Test OS tool flags (e.g., `bwrap`, `wine`) against the target deployment version, not only older test containers.
- **Core checks**: `python -m pytest tests/service tests/templates tests/invariants -n 4 --dist loadfile -q` and `scripts/golden/capture_tooldefs.py check` for `refactor:` commits.
