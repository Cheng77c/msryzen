# Linux Core Payload Build Pipeline

Reproducible build pipeline for the MSRyzen Linux (`x86_64`) core runtime payload described in `docs/design/linux-release.md` (§2, §3.2, §3.3).

## Files

- `core.spec.yml` / `core.lock` — Human-edited conda spec and explicit `linux-64` lock (`@EXPLICIT` URL + SHA-256) for `core/` (Python 3.12, Node.js 22, PostgreSQL 18, pip/setuptools/wheel).
- `viewer.spec.yml` / `viewer.lock` — Conda spec and explicit lock for `viewer-env/` (Python 3.12, pip).
- `build-tools.spec.yml` / `build-tools.lock` — Conda spec and explicit lock for the throwaway container toolchain (`conda-pack`, `uv`, `git`, `pigz`, `pnpm=10.5.1`, `ca-certificates`).
- `lock.sh` — Regenerates `core.lock`, `viewer.lock`, and `build-tools.lock` via `micromamba` (`2.10.0`, SHA-256 pinned) using `--dry-run --json` and `payload_tool.py write-conda-lock`.
- `build-core.sh` — Thin host entrypoint: validates a clean git tree, lock files, and viewer source, then runs `inner-build.sh` inside a throwaway `ubuntu:22.04` container.
- `inner-build.sh` — Container build driver: creates environments strictly from locks (no solver), runs hash-verified `pip install --require-hashes --no-deps --no-build-isolation` with `PYTHONNOUSERSITE=1` and isolated `HOME`, builds `agent-chat-ui` standalone (`NEXT_OUTPUT_STANDALONE=1`, `NEXT_PUBLIC_API_URL` unset), stages `app/` (with `VERSION`) and `viewer/`, packs `.tar.gz` archives (`chmod 0644`), and emits `bundle.json` and `files.sha256`.
- `payload_tool.py` / `lock_verify.py` — Stdlib-only helpers for lock formatting/verification, viewer source validation, relocated-file detection, content digest computation, and manifest generation/verification.

## Lock Tool Choice

Explicit locks are generated with **`micromamba` 2.10.0** (pinned SHA-256: `701f39c06f8e6a670a0e186c8479b9e5c0502a2f0cda6cef65d83bdd2875e8bd`).
`micromamba create --no-rc -f <lock>` installs directly from `@EXPLICIT` URLs without invoking the solver and aborts if any package tarball fails SHA-256 verification. After creation, `payload_tool.py verify-conda-lock` cross-checks `conda-meta/*.json` against the lock file so any extra or missing package fails the build.

## Usage

Regenerate conda locks:

```bash
deploy/linux/lock.sh
```

Build the core payload set:

```bash
BUNDLE_VERSION=0.2.0-beta.1 \
VIEWER_SRC=/path/to/proteo-viewer \
OUT_DIR=/tmp/msryzen-core-out \
CACHE_DIR=/tmp/msryzen-core-cache \
  deploy/linux/build-core.sh
```

By default, `build-core.sh` runs `python -m deploy.packer --platform linux-64 --packs-dir <repo>/packs --preinstall --execute --out "$OUT_DIR/packs-offline"` on the host (where Docker is available to build container recipes and read `packs/_release/preinstall.yml`; set `PACKS_OFFLINE_DIR` to supply an already-built offline packs directory instead), verifies `manifest-linux-64.json`, `sha256SUMS-linux-64`, and exact parity with `preinstall.yml` via `--verify`, and mounts the directory read-only at `/src/packs-offline` into the core build container. `inner-build.sh` re-verifies `/src/packs-offline` before bundling it into `app.tar.gz` (`app/packs-offline/`). On installation (and idempotently on first launch), `install.sh` / the launcher imports `packs-offline/` into `<data_dir>/tools/<id>/<version>/` (falling back to `<state_dir>/tools/` if the install directory is read-only) via `python -m topdown_agent.service.tool_supply import-offline`.

### Build-host requirements

The host needs only `bash`, `git`, `curl`, `tar` with bzip2, `sha256sum`, Docker, and network access to conda-forge/PyPI. No system Python packages are required: `build-core.sh` runs `deploy.packer` from a locked host environment created with the pinned, sha256-verified micromamba from `core.lock` (explicit lock, no solver) plus `requirements.lock` installed with `--require-hashes`. Set `CACHE_DIR` to reuse the downloaded conda packages. `PYTHON_BIN` may override the interpreter, but it must already provide `zstandard` and `pyyaml`; the script checks this up front and fails with a clear message. `python -m deploy.packer` also self-checks and exits with code 2 and a readable error (not an ImportError traceback) when a dependency is missing.

`VIEWER_SRC` accepts either an unpacked `proteo-viewer` directory or a `.tar` archive containing `back/`, `front/dist/`, and `数据库/完整空库结构.sql` (or `数据库/空库结构.sql`).

## Output Layout

`OUT_DIR` receives the 7 artifacts required to populate `runtime-<version>-<digest>/`:

| File | Unpacks to | Notes |
|---|---|---|
| `core.tar.gz` | `runtime-<version>-<digest>/core/` | `conda-pack` archive (`--ignore-missing-files`, mode `0644`) |
| `viewer-env.tar.gz` | `runtime-<version>-<digest>/viewer-env/` | `conda-pack` archive (`--ignore-missing-files`, mode `0644`) |
| `app.tar.gz` | `runtime-<version>-<digest>/app/` | `git archive HEAD` + `app/VERSION` (`<version>+<commit12>`) |
| `chatui.tar.gz` | `runtime-<version>-<digest>/chatui/` | Next.js standalone (`server.js`, `.next/static`, `public`) |
| `viewer.tar.gz` | `runtime-<version>-<digest>/viewer/` | `back/` (+ `viewer_spa.py`), `front/dist/`, `schema.sql` |
| `bundle.json` | `runtime-<version>-<digest>/bundle.json` | Build metadata, component sizes/SHA-256, content digest, L-4 placeholder |
| `files.sha256` | `runtime-<version>-<digest>/files.sha256` | Unpacked tree integrity manifest |

## Content Digest (`<digest>`) Definition

`<digest>` is the first **12 lowercase hex characters** of `digest_sha256`:

```text
canonical = "".join(f"{sha256(archive)}  {archive}\n" for archive in sorted(CORE_ARCHIVES))
digest_sha256 = sha256(canonical.encode("utf-8")).hexdigest()
digest = digest_sha256[:12]
```

where `CORE_ARCHIVES` is the fixed sorted 5-tuple:
`("app.tar.gz", "chatui.tar.gz", "core.tar.gz", "viewer-env.tar.gz", "viewer.tar.gz")`.

Equivalently in POSIX shell inside `OUT_DIR`:

```bash
sha256sum app.tar.gz chatui.tar.gz core.tar.gz viewer-env.tar.gz viewer.tar.gz \
  | sha256sum | cut -c1-12
```

Because `bundle.json` records `digest` and `digest_sha256` (and is itself hashed in `files.sha256`), computing `<digest>` over the 5 archives avoids circularity while binding the runtime directory ID (`runtime-<version>-<digest>`) to every byte of the payload set.

## `bundle.json` Schema (`schema: 1`)

- `schema`: integer `1`.
- `bundle_version`: product version string (e.g. `0.2.0-beta.1`).
- `runtime_id`: `runtime-<bundle_version>-<digest>`.
- `digest` / `digest_sha256`: 12-char short digest and full 64-char SHA-256 defined above.
- `platform`: `"linux-x86_64"`.
- `source_commit`: 40-char git `HEAD` SHA.
- `built_at`: UTC ISO-8601 timestamp ending in `Z`.
- `components`: object keyed by `app`, `chatui`, `core`, `viewer`, `viewer-env`, each carrying `archive`, `target_dir`, `sha256`, `compressed_bytes`, `unpacked_bytes`, `file_count`, and component-specific version/lock fields.
- `tool_versions`: `{}` placeholder populated by Card L-4 (note: `bundle.json` intentionally omits a `"tools"` key until L-4 populates it, so `topdown_agent.service.tool_supply.bundle_tools()` returns `None` rather than marking all tools unbundled).
- `files_sha256`: `"files.sha256"`.
- `relocated_files_excluded`: integer count of `conda-unpack` prefix-rewritten files excluded from `files.sha256`.

## `files.sha256` Format & `conda-unpack` Interaction

`files.sha256` uses standard `sha256sum` format (`<64-hex-sha256>  <posix-relative-path>\n`), sorted by path, matching `deploy/windows/bundle/bundle_tool.py`.

- Covers regular files only (`stat.S_ISREG`); symlinks are not listed so stock `sha256sum -c files.sha256` works cleanly.
- Covers 100% of regular files in `app/`, `chatui/`, `viewer/`, `bundle.json`, plus every regular file in `core/` and `viewer-env/` that `conda-unpack` does **not** rewrite.
- Excludes only:
  1. Files in `core/` and `viewer-env/` whose `bin/conda-unpack` `_prefix_records` placeholder actually appears in the file bytes (those files are rewritten in-place with the user's install prefix during `conda-unpack`, so their post-unpack bytes depend on the install path; their pre-unpack integrity is verified via `core.tar.gz` and `viewer-env.tar.gz` SHA-256 in `bundle.json`).
  2. `__pycache__/*.pyc` bytecode caches under `core/` and `viewer-env/` (CPython's timestamp-based invalidation can rewrite `.pyc` files on the first `<env>/bin/python <env>/bin/conda-unpack` run without `-B`; all `.py` source files remain hashed).
- As a result, both `sha256sum -c files.sha256` and `python3 payload_tool.py verify-files <runtime_dir>` pass **both before and after `conda-unpack`**.

## Dirty Git Tree Policy

`build-core.sh` **refuses** to run when `git status --porcelain` is non-empty. Because `app/`, `chatui/`, `requirements.lock`, and `viewer_spa.py` are staged from `git archive HEAD` / `git show HEAD:...` while `core.lock`/`viewer.lock` are read from disk, refusing a dirty working tree prevents silent divergence between `source_commit` and the built artifacts.

For the Windows native desktop release pipeline, see [`deploy/windows/README.md`](../windows/README.md).

## Reproducibility Notes

Two builds from the same inputs yield:
- Byte-identical `app/` and `viewer/` trees (identical `files.sha256` entries, and byte-identical `app.tar.gz` and `viewer.tar.gz` via sorted tar with `--mtime=@0` and `pigz -n`).
- Identical installed conda and pip package sets in `core/` and `viewer-env/` (verified by `verify-conda-lock` and `verify-pip-lock`).
- Non-byte-identical tarballs for `core.tar.gz`, `viewer-env.tar.gz`, and `chatui.tar.gz`:
  - `conda-pack` embeds file mtimes and `.pyc` timestamps written during `pip install` (plus `conda-meta/history` timestamps).
  - `next build` embeds build-time metadata (such as build IDs / chunk hashes / trace timestamps) in `.next/`.
