# Linux Wine Module (`wine`)

Builds the reproducible, rootless, portable WoW64 `wine` module payload for MSRyzen Linux releases (Ubuntu 22.04 and 24.04 x86_64).

## Pinned Upstream Artifacts

| Component | Version | URL | SHA-256 |
|---|---|---|---|
| Kron4ek Wine (WoW64 portable) | `11.23` (`amd64-wow64`) | `https://github.com/Kron4ek/Wine-Builds/releases/download/11.23/wine-11.23-amd64-wow64.tar.xz` | `9f5cda8a0f5f8ca0e08337fd133952ae49f0eddf9f63a6879ccec47cdfcc294d` |
| Wine Mono | `11.3.0` | `https://dl.winehq.org/wine/wine-mono/11.3.0/wine-mono-11.3.0-x86.tar.xz` | `54a1b0111c3fe4b785eae688af94d27e64995707ad648b6fee8000381b80d298` |

## Usage

```bash
# Download through default network (or set HTTPS_PROXY / HTTP_PROXY)
bash deploy/linux/wine/build-wine-module.sh --out-dir ./dist/wine-module

# Reuse pre-downloaded upstream tarballs (each file is sha256-verified before use)
bash deploy/linux/wine/build-wine-module.sh \
  --cache-dir /path/to/cache \
  --out-dir ./dist/wine-module
```

Build-host dependencies: `tar`, `xz`, `gzip`, `sha256sum`, and `curl` (only when cache misses). Install-host dependencies: stock Ubuntu `tar` and `gzip` only (no `xz`, no root, no 32-bit host libraries).

## Outputs

All output files are written with mode `0644`:

1. `wine-11.23-wow64+mono-11.3.0-linux-x86_64.tar.gz` — deterministic `.tar.gz` (`--sort=name --owner=0 --group=0 --numeric-owner --mtime='@0'`, `gzip -n`).
2. `wine-11.23-wow64+mono-11.3.0-linux-x86_64.tar.gz.sha256` — `sha256sum` file.
3. `wine-module.json` — lock fragment consumed by `tools.lock.json` generation:

```json
{
  "name": "wine",
  "version": "11.23-wow64+mono-11.3.0",
  "sources": [
    {
      "url": "https://github.com/Kron4ek/Wine-Builds/releases/download/11.23/wine-11.23-amd64-wow64.tar.xz",
      "sha256": "9f5cda8a0f5f8ca0e08337fd133952ae49f0eddf9f63a6879ccec47cdfcc294d"
    },
    {
      "url": "https://dl.winehq.org/wine/wine-mono/11.3.0/wine-mono-11.3.0-x86.tar.xz",
      "sha256": "54a1b0111c3fe4b785eae688af94d27e64995707ad648b6fee8000381b80d298"
    }
  ],
  "size": 0,
  "sha256": "<payload-sha256>"
}
```

## Installed Module Layout

Unpack the payload directly into `~/.local/share/msryzen/modules/wine-<digest>/` (kept read-only after install):

```text
modules/wine-<digest>/
  bin/                  # wine, wineserver, wineboot, ...
  lib/wine/             # x86_64-unix/, x86_64-windows/, i386-windows/
  share/wine/mono/      # wine-mono-11.3.0/ (shared read-only across prefixes)
  manifest.json         # module name, version, arch, license, upstream sources
```

Compile-time C headers (`include/`) and static import archives (`lib/**/*.a`) are stripped at build time; runtime files are untouched.

## First-Use Prefix & Runtime Environment

No pre-built prefix template is shipped. On first use, the launcher calls `topdown_agent.wine_prefix.ensure_prefix(wine_bin_dir, prefix)` to initialize `${XDG_STATE_HOME:-~/.local/state}/msryzen/wine-prefix` using the bundled `wineboot --init` + `wineserver -w` with:

- `WINEPREFIX=<state>/wine-prefix`
- `WINEDEBUG=-all`
- `WINEDLLOVERRIDES=mshtml=d`
- No `DISPLAY` required (all four proteomics tools are headless CLI programs).

## Licensing

Wine and Wine Mono are distributed under `LGPL-2.1-or-later`. Exact upstream source URLs and SHA-256 digests are recorded in `manifest.json` inside the module and in `wine-module.json`.
