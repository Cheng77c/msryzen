# Linux Runtime Modules Build Framework

Reproducible build recipes and explicit locks for optional MSRyzen Linux (`x86_64`) language and compatibility runtime modules. Analysis tools are no longer packaged as modules here; offline tool archives are produced by `python -m deploy.packer` directly from `packs/`.

## Runtime Modules

| Module | Default | Contents |
|---|---|---|
| `wine` | no | WoW64 Wine 11.23 + Wine Mono 11.3.0 (`deploy/linux/wine/build-wine-module.sh`) |
| `stats-r` | no | R 4.3.3 + Bioconductor limma 3.58.1 + statmod (`specs/stats-r.lock`) |
| `java21` | no | OpenJDK 21.0.9 (`specs/java21.lock`) |
| `dotnet8` | no | .NET Runtime 8.0.34 (`specs/dotnet8.lock`) |

## Usage

1. Regenerate explicit conda locks (pinned `micromamba 2.10.0`):
   ```bash
   deploy/linux/modules/lock-modules.sh
   ```
2. Build runtime modules (`<name>-<digest>.tar.gz`, `.sha256`, `<name>-module.json`):
   ```bash
   deploy/linux/modules/build-module.sh wine --out-dir dist/linux-modules --cache-dir /path/to/cache
   deploy/linux/modules/build-module.sh stats-r --out-dir dist/linux-modules --cache-dir /path/to/cache
   deploy/linux/modules/build-module.sh java21 --out-dir dist/linux-modules --cache-dir /path/to/cache
   deploy/linux/modules/build-module.sh dotnet8 --out-dir dist/linux-modules --cache-dir /path/to/cache
   ```
3. Assemble and validate `release.json`:
   ```bash
   python3 deploy/linux/make-release.py assemble \
     --bundle dist/linux-core/bundle.json \
     --module dist/linux-modules/wine-module.json \
     --module dist/linux-modules/stats-r-module.json \
     --module dist/linux-modules/java21-module.json \
     --module dist/linux-modules/dotnet8-module.json \
     --out dist/release.json
   ```
