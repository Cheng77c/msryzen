# Linux Tool Modules Build Framework

Reproducible build recipes and explicit locks for MSRyzen Linux (`x86_64`) tool modules (`docs/design/linux-release.md` §4.1–4.4, §11.1).

## Modules

The 8 open-source analysis modules ship with `default: true` so `install.sh` installs a ready-to-use environment out of the box; `java21` and `dotnet8` remain `default: false` until restricted tools are enabled.

| Module | Default | Depends | Vendor Licenses | Contents |
|---|---|---|---|---|
| `wine` | yes | — | — | WoW64 Wine 11.23 + Wine Mono 11.3.0 (`deploy/linux/wine/build-wine-module.sh`) |
| `raw-converter` | yes | `wine` | Thermo, Agilent, Bruker, SCIEX, Waters, Shimadzu | ProteoWizard 3.0.26058 `msconvert` (Windows build under Wine) |
| `toppic` | yes | — | — | TopPIC Suite 1.8.1 (`topfd`, `toppic`, native Linux) |
| `openms` | yes | — | — | OpenMS 3.5.0 (`specs/openms.lock`: FLASHDeconv, DecoyDatabase, FileInfo, native Linux) |
| `informed-proteomics` | yes | `wine` | Thermo | PbfGen, ProMex, MSPathFinderT 1.1.7867 + Thermo RawFileReader EULA |
| `sage` | yes | — | — | Sage 0.14.7 (`specs/sage.lock`, standalone native Rust search engine) |
| `fragpipe-open` | yes | — | — | Philosopher 5.1.0 (`specs/philosopher.lock`), EasyPQP 0.1.59 (`specs/easypqp.lock`), Percolator 3.08 (source build) |
| `stats-r` | yes | — | — | R 4.3.3 + Bioconductor limma 3.58.1 + statmod (`specs/stats-r.lock`) |
| `java21` | no | — | — | OpenJDK 21.0.9 (`specs/java21.lock`) |
| `dotnet8` | no | — | — | .NET Runtime 8.0.34 (`specs/dotnet8.lock`) |

## Usage

1. Build TopPIC Suite 1.8.1 and Percolator 3.08 tarballs on Ubuntu 22.04:
   ```bash
   deploy/linux/modules/build_ubuntu2204_tarballs.sh /path/to/work
   ```
2. Regenerate explicit conda locks (pinned `micromamba 2.10.0`):
   ```bash
   deploy/linux/modules/lock-modules.sh
   ```
3. Build modules (`<name>-<digest>.tar.gz`, `.sha256`, `<name>-module.json`):
   ```bash
   deploy/linux/modules/build-module.sh wine --out-dir dist/linux-modules --cache-dir /path/to/cache
   deploy/linux/modules/build-module.sh raw-converter --out-dir dist/linux-modules \
     --wintools /path/to/wintools.tar
   deploy/linux/modules/build-module.sh toppic --out-dir dist/linux-modules \
     --toppic-tar /path/to/toppic-suite-1.8.1-ubuntu22.04-x86_64.tar.gz
   deploy/linux/modules/build-module.sh openms --out-dir dist/linux-modules --cache-dir /path/to/cache
   deploy/linux/modules/build-module.sh informed-proteomics --out-dir dist/linux-modules \
     --wintools /path/to/wintools.tar
   deploy/linux/modules/build-module.sh sage --out-dir dist/linux-modules --cache-dir /path/to/cache
   deploy/linux/modules/build-module.sh fragpipe-open --out-dir dist/linux-modules --cache-dir /path/to/cache \
     --percolator-tar /path/to/percolator-3.08-ubuntu22.04-x86_64.tar.gz
   ```
4. Assemble and validate `release.json`:
   ```bash
   python3 deploy/linux/make-release.py assemble \
     --bundle dist/linux-core/bundle.json \
     --module dist/linux-modules/wine-module.json \
     --module dist/linux-modules/raw-converter-module.json \
     --module dist/linux-modules/toppic-module.json \
     --module dist/linux-modules/openms-module.json \
     --module dist/linux-modules/informed-proteomics-module.json \
     --module dist/linux-modules/sage-module.json \
     --module dist/linux-modules/fragpipe-open-module.json \
     --module dist/linux-modules/stats-r-module.json \
     --module dist/linux-modules/java21-module.json \
     --module dist/linux-modules/dotnet8-module.json \
     --out dist/release.json
   ```
