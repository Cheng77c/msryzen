# Linux Container Acceptance Suite

Repeatable offline-installer acceptance checks on clean Ubuntu 22.04 and Ubuntu 24.04 containers.

## What It Verifies

1. Non-root offline installation (`install.sh --offline <dir>`) with automatic preinstalled offline pack import.
2. Service startup (`msryzen start`), `msryzen status`, `msryzen doctor` (verifying bare-OS `[FAIL] bwrap` with remediation guidance before `bubblewrap` is installed, and `[PASS] bwrap` afterward), and backend `/ok` HTTP 200 probe.
3. Situation-1 offline pack import (`toolpack_acquire`) plus fail-closed rejection of a tampered `.tar.zst` archive.
4. Situation-1 online fetch (`plan` -> approval card -> `acquire` -> `verify` -> real run) plus fail-closed `SHA256_MISMATCH` rejection with zero partial-install residue (override suite via `--fetch-suite` or skip via `--skip-online-fetch`).
5. Situation-4 new tool onboarding: bare-OS fail-closed `verify` (`SANDBOX_UNAVAILABLE` + remediation guidance) before `bubblewrap` is installed, then `plan` -> `probe_tool.py` -> `scaffold` with confirmation markers verified -> `lint_pack.py` -> `verify` -> `check` -> `register` -> catalog `ok` -> real run inside `bubblewrap` tool sandbox (skip via `--skip-case4`; run targeted bwrap/case-4 verification via `--bwrap-only`).
6. Optional multi-step DAG smoke execution against caller-supplied dataset slices and a JSON step spec.
7. Installation and workspace paths containing Chinese characters and spaces (`XDG_DATA_HOME`, `XDG_STATE_HOME`, workspace).
8. `msryzen uninstall --purge-state` (aborts on `n`, removes data, state, and entrypoint on `y`).

## Usage

```bash
bash deploy/linux/accept/run_ubuntu_acceptance.sh \
  --release-dir /path/to/dist/linux-core \
  --images "ubuntu:22.04 ubuntu:24.04" \
  --log-dir /tmp/msryzen-accept-logs
```

To include real DAG smoke runs, pass `--slices-dir <dir>` and `--dag-spec <spec.json>`, where `<spec.json>` declares `default_steps`, optional `fetch_smoke_step`, and optional `cn_space_steps` arrays/objects of `{id, tool, inputs, params}`. Host proxy variables (`HTTP_PROXY`/`HTTPS_PROXY`/`NO_PROXY`) are forwarded read-only when present.
