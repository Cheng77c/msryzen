# Linux Tool Modules Build Framework

Reproducible build recipes and explicit locks for MSRyzen Linux (`x86_64`) tool modules (`docs/design/linux-release.md` §4.1–4.4, §11.1).

## Modules

| Module | Default | Depends | Contents |
|---|---|---|---|
| `wine` | yes | — | WoW64 Wine 11.23 + Wine Mono 11.3.0 (`deploy/linux/wine/build-wine-module.sh`) |
| `topdown` | yes | `wine` | TopPIC Suite 1.8.1 (source build), OpenMS 3.5.0 (`specs/openms.lock`), ProteoWizard 3.0.26058 |
| `informed-proteomics` | yes | `wine` | PbfGen, ProMex, MSPathFinderT 1.1.7867 + Thermo RawFileReader EULA |
| `bottomup-open` | no | — | Philosopher 5.1.0 + Sage 0.14.7 (`specs/bu-tools.lock`), EasyPQP 0.1.59 (`specs/easypqp.lock`), Percolator 3.08 (source build) |
| `stats-r` | no | — | R 4.3.3 + Bioconductor limma 3.58.1 + statmod (`specs/stats-r.lock`) |
| `java21` | no | — | OpenJDK 21.0.9 (`specs/java21.lock`) |
| `dotnet8` | no | — | .NET Runtime 8.0.34 (`specs/dotnet8.lock`) |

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
   deploy/linux/modules/build-module.sh topdown --out-dir dist/linux-modules --cache-dir /path/to/cache \
     --wintools /path/to/wintools.tar --toppic-tar /path/to/toppic-suite-1.8.1-ubuntu22.04-x86_64.tar.gz
   deploy/linux/modules/build-module.sh informed-proteomics --out-dir dist/linux-modules \
     --wintools /path/to/wintools.tar
   ```
4. Assemble and validate `release.json`:
   ```bash
   python3 deploy/linux/make-release.py assemble \
     --bundle dist/linux-core/bundle.json \
     --module dist/linux-modules/wine-module.json \
     --module dist/linux-modules/topdown-module.json \
     --module dist/linux-modules/informed-proteomics-module.json \
     --out dist/release.json
   ```
