#!/usr/bin/env bash
# Inner build driver for Linux tool modules (invoked by build-module.sh).
set -euo pipefail

MODULE=""
REPO=""
OUT=""
WINTOOLS=""
TOPPIC_TAR=""
PERCOLATOR_TAR=""
HOST_MODE=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --module) MODULE="$2"; shift 2 ;;
    --repo) REPO="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --wintools) WINTOOLS="$2"; shift 2 ;;
    --toppic-tar) TOPPIC_TAR="$2"; shift 2 ;;
    --percolator-tar) PERCOLATOR_TAR="$2"; shift 2 ;;
    --host-mode) HOST_MODE=1; shift ;;
    *) echo "ERROR: unknown argument: $1" >&2; exit 2 ;;
  esac
done

DEPLOY="$REPO/deploy/linux"
MOD_DIR="$DEPLOY/modules"
SPECS="$MOD_DIR/specs"
LIC_SRC="$MOD_DIR/licenses"
PAYLOAD_TOOL="$DEPLOY/payload_tool.py"
MODULE_TOOL="$MOD_DIR/module_tool.py"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/msryzen-mod-${MODULE}.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

STAGE="$WORK/stage"
mkdir -p "$STAGE/licenses" "$OUT"

export LANG="C.UTF-8"
export LC_ALL="C.UTF-8"
export PYTHONNOUSERSITE="1"

step() { printf '\n==> [%s] %s\n' "$MODULE" "$*"; }

# Conda environment setup (only when not in host-mode).
setup_build_tools() {
  if [ "${CACHE_MOUNTED:-0}" = "1" ]; then
    CACHE="/cache"
  else
    CACHE="$WORK/cache"
  fi
  export HOME="$WORK/build-home"
  export MAMBA_ROOT_PREFIX="$CACHE/mamba"
  export MAMBA_NO_BANNER="1"
  mkdir -p "$HOME" "$WORK/envs" "$MAMBA_ROOT_PREFIX"

  step "Create locked build-tools environment"
  BUILD_TOOLS="$WORK/envs/build-tools"
  micromamba create -y --no-rc -p "$BUILD_TOOLS" -f "$DEPLOY/build-tools.lock"
  BT_PY="$BUILD_TOOLS/bin/python"
  "$BT_PY" -I "$PAYLOAD_TOOL" verify-conda-lock --env-dir "$BUILD_TOOLS" --lock "$DEPLOY/build-tools.lock"
  CONDA_PACK="$BUILD_TOOLS/bin/conda-pack"
  PIGZ="$BUILD_TOOLS/bin/pigz"
}

pack_locked_conda_env() {
  local lock_name="$1"
  local dest_subdir="$2"
  local lock_file="$SPECS/${lock_name}.lock"
  local env_dir="$WORK/envs/${lock_name}"
  local packed="$WORK/${lock_name}.tar.gz"

  step "Create locked conda env ${lock_name} from ${lock_name}.lock"
  micromamba create -y --no-rc -p "$env_dir" -f "$lock_file"
  "$BT_PY" -I "$PAYLOAD_TOOL" verify-conda-lock --env-dir "$env_dir" --lock "$lock_file"

  step "conda-pack ${lock_name} -> ${dest_subdir}/"
  "$CONDA_PACK" -p "$env_dir" -o "$packed" \
    --format tar.gz --compress-level 1 --n-threads 4 \
    --ignore-missing-files --force
  mkdir -p "$STAGE/$dest_subdir"
  tar -xzf "$packed" -C "$STAGE/$dest_subdir"
  rm -f "$packed"
}

finalize_module() {
  local spec_json="$1"
  local py_bin="$2"
  local gzip_cmd="$3"

  step "Compute digest and write manifest.json"
  local digest
  digest="$("$py_bin" "$MODULE_TOOL" write-manifest --stage-dir "$STAGE" --spec "$spec_json")"
  local tarball_name="${MODULE}-${digest}.tar.gz"
  local tarball_path="$OUT/$tarball_name"
  local tmp_tar="$WORK/$tarball_name"

  step "Pack deterministic module tarball $tarball_name"
  tar --sort=name --owner=0 --group=0 --numeric-owner --mtime='@0' -C "$STAGE" -cf - . \
    | $gzip_cmd > "$tmp_tar"
  chmod 0644 "$tmp_tar"
  mv -f "$tmp_tar" "$tarball_path"

  local sha
  sha="$(sha256sum "$tarball_path" | awk '{print $1}')"
  printf '%s  %s\n' "$sha" "$tarball_name" > "$OUT/${tarball_name}.sha256"
  chmod 0644 "$OUT/${tarball_name}.sha256"

  "$py_bin" "$MODULE_TOOL" write-fragment \
    --manifest "$STAGE/manifest.json" \
    --tarball "$tarball_path" \
    --out "$OUT/${MODULE}-module.json"

  if [ "$HOST_MODE" -eq 0 ] && [ -n "${HOST_UID:-}" ] && [ -n "${HOST_GID:-}" ]; then
    chown "${HOST_UID}:${HOST_GID}" "$tarball_path" "$OUT/${tarball_name}.sha256" "$OUT/${MODULE}-module.json"
  fi
  ls -lh "$tarball_path" "$OUT/${MODULE}-module.json"
}

SPEC_JSON="$WORK/module-spec.json"

case "$MODULE" in
  informed-proteomics)
    step "Extract InformedProteomics from wintools.tar"
    tar -xf "$WINTOOLS" -C "$STAGE" InformedProteomics
    cp "$LIC_SRC/informed-proteomics-BSD-2-Clause.txt" "$STAGE/licenses/"
    cp "$STAGE/InformedProteomics/RawFileReaderLicense.doc" "$STAGE/licenses/RawFileReaderLicense.doc"
    chmod 0644 "$STAGE/licenses/"*
    cat > "$SPEC_JSON" <<'EOF'
{
  "name": "informed-proteomics",
  "version": "1.1.7867",
  "depends": ["wine"],
  "default": true,
  "vendor_licenses": ["thermo"],
  "conda_envs": [],
  "roots": {
    "informed_proteomics": "InformedProteomics"
  },
  "env": {},
  "env_paths": {},
  "runtimes": {},
  "tools": {
    "pbfgen": {
      "binary": "InformedProteomics/PbfGen.exe",
      "launcher": "wine",
      "version": "1.1.7867",
      "license": "BSD-2-Clause",
      "license_file": "licenses/informed-proteomics-BSD-2-Clause.txt"
    },
    "promex": {
      "binary": "InformedProteomics/ProMex.exe",
      "launcher": "wine",
      "version": "1.1.7867",
      "license": "BSD-2-Clause",
      "license_file": "licenses/informed-proteomics-BSD-2-Clause.txt"
    },
    "mspathfindert": {
      "binary": "InformedProteomics/MSPathFinderT.exe",
      "launcher": "wine",
      "version": "1.1.7867",
      "license": "BSD-2-Clause",
      "license_file": "licenses/informed-proteomics-BSD-2-Clause.txt",
      "limits": {
        "rss_percent": 90
      }
    }
  }
}
EOF
    finalize_module "$SPEC_JSON" "${PYTHON_BIN:-python3}" "gzip -n -6"
    ;;

  raw-converter)
    step "Extract ProteoWizard_Win from wintools.tar"
    tar -xf "$WINTOOLS" -C "$STAGE" ProteoWizard_Win

    step "Collect ProteoWizard license and vendor EULAs"
    cp "$LIC_SRC/proteowizard-Apache-2.0.txt" "$STAGE/licenses/"
    for eula in EULA.RawFileReader EULA.MHDAC EULA.TimsSDK; do
      cp "$STAGE/ProteoWizard_Win/$eula" "$STAGE/licenses/$eula"
    done
    chmod 0644 "$STAGE/licenses/"*

    cat > "$SPEC_JSON" <<'EOF'
{
  "name": "raw-converter",
  "version": "3.0.26058",
  "depends": ["wine"],
  "default": true,
  "vendor_licenses": ["thermo", "agilent", "bruker", "sciex", "waters", "shimadzu"],
  "conda_envs": [],
  "roots": {
    "proteowizard": "ProteoWizard_Win"
  },
  "env": {},
  "env_paths": {},
  "runtimes": {},
  "tools": {
    "msconvert": {
      "binary": "ProteoWizard_Win/msconvert.exe",
      "launcher": "wine",
      "version": "3.0.26058",
      "license": "Apache-2.0",
      "license_file": "licenses/proteowizard-Apache-2.0.txt"
    }
  }
}
EOF
    finalize_module "$SPEC_JSON" "${PYTHON_BIN:-python3}" "gzip -n -6"
    ;;

  toppic)
    step "Extract TopPIC Suite 1.8.1"
    mkdir -p "$STAGE/toppic-suite"
    tar -xzf "$TOPPIC_TAR" -C "$STAGE/toppic-suite"

    step "Collect TopPIC license"
    cp "$STAGE/toppic-suite/LICENSE" "$STAGE/licenses/toppic-LICENSE"
    chmod 0644 "$STAGE/licenses/"*

    cat > "$SPEC_JSON" <<'EOF'
{
  "name": "toppic",
  "version": "1.8.1",
  "depends": [],
  "default": true,
  "vendor_licenses": [],
  "conda_envs": [],
  "roots": {},
  "env": {},
  "env_paths": {},
  "runtimes": {},
  "tools": {
    "topfd": {
      "binary": "toppic-suite/bin/topfd",
      "version": "1.8.1",
      "license": "Apache-2.0",
      "license_file": "licenses/toppic-LICENSE"
    },
    "toppic": {
      "binary": "toppic-suite/bin/toppic",
      "version": "1.8.1",
      "license": "Apache-2.0",
      "license_file": "licenses/toppic-LICENSE"
    }
  }
}
EOF
    finalize_module "$SPEC_JSON" "${PYTHON_BIN:-python3}" "gzip -n -6"
    ;;

  openms)
    setup_build_tools
    pack_locked_conda_env "openms" "openms"

    step "Collect OpenMS license"
    cp "$LIC_SRC/openms-BSD-3-Clause.txt" "$STAGE/licenses/"
    chmod 0644 "$STAGE/licenses/"*

    cat > "$SPEC_JSON" <<'EOF'
{
  "name": "openms",
  "version": "3.5.0",
  "depends": [],
  "default": true,
  "vendor_licenses": [],
  "conda_envs": ["openms"],
  "roots": {},
  "env": {},
  "env_paths": {
    "OPENMS_DATA_PATH": "openms/share/OpenMS"
  },
  "runtimes": {},
  "tools": {
    "flashdeconv": {
      "binary": "openms/bin/FLASHDeconv",
      "version": "3.5.0",
      "license": "BSD-3-Clause",
      "license_file": "licenses/openms-BSD-3-Clause.txt"
    },
    "decoy-database": {
      "binary": "openms/bin/DecoyDatabase",
      "version": "3.5.0",
      "license": "BSD-3-Clause",
      "license_file": "licenses/openms-BSD-3-Clause.txt"
    }
  }
}
EOF
    finalize_module "$SPEC_JSON" "$BT_PY" "$PIGZ -n -4"
    ;;

  sage)
    setup_build_tools
    pack_locked_conda_env "sage" "sage"

    cp "$LIC_SRC/sage-MIT.txt" "$STAGE/licenses/"
    chmod 0644 "$STAGE/licenses/"*

    cat > "$SPEC_JSON" <<'EOF'
{
  "name": "sage",
  "version": "0.14.7",
  "depends": [],
  "default": true,
  "vendor_licenses": [],
  "conda_envs": ["sage"],
  "roots": {
    "sage": "sage/bin"
  },
  "env": {},
  "env_paths": {},
  "runtimes": {},
  "tools": {
    "sage": {
      "binary": "sage/bin/sage",
      "version": "0.14.7",
      "license": "MIT",
      "license_file": "licenses/sage-MIT.txt"
    }
  }
}
EOF
    finalize_module "$SPEC_JSON" "$BT_PY" "$PIGZ -n -4"
    ;;

  fragpipe-open)
    setup_build_tools
    pack_locked_conda_env "philosopher" "philosopher"
    pack_locked_conda_env "easypqp" "easypqp"
    step "Make easypqp entrypoint relocatable without PATH"
    "$BT_PY" -c '
from pathlib import Path
p = Path("'"$STAGE"'/easypqp/bin/easypqp")
txt = p.read_text(encoding="utf-8")
old = "#!/usr/bin/env python3.13\n"
if txt.startswith(old):
    shebang = "#!/bin/sh\n" + "\x27\x27\x27exec\x27 \"$(dirname -- \"$0\")/python3.13\" \"$0\" \"$@\"\n\x27 \x27\x27\x27\n"
    p.write_text(shebang + txt[len(old):], encoding="utf-8")
'

    step "Extract Percolator 3.08"
    mkdir -p "$STAGE/percolator"
    tar -xzf "$PERCOLATOR_TAR" -C "$STAGE/percolator"

    cp "$STAGE/percolator/LICENSE" "$STAGE/licenses/percolator-LICENSE"
    cp "$LIC_SRC/philosopher-GPL-3.0.txt" "$STAGE/licenses/"
    cp "$LIC_SRC/easypqp-BSD-3-Clause.txt" "$STAGE/licenses/"
    chmod 0644 "$STAGE/licenses/"*

    cat > "$SPEC_JSON" <<'EOF'
{
  "name": "fragpipe-open",
  "version": "philosopher-5.1.0+percolator-3.08+easypqp-0.1.59",
  "depends": [],
  "default": true,
  "vendor_licenses": [],
  "conda_envs": ["philosopher", "easypqp"],
  "roots": {},
  "env": {},
  "env_paths": {},
  "runtimes": {},
  "tools": {
    "percolator": {
      "binary": "percolator/bin/percolator",
      "version": "3.08",
      "license": "Apache-2.0",
      "license_file": "licenses/percolator-LICENSE"
    },
    "easypqp": {
      "binary": "easypqp/bin/easypqp",
      "version": "0.1.59",
      "license": "BSD-3-Clause",
      "license_file": "licenses/easypqp-BSD-3-Clause.txt"
    },
    "philosopher-database": {
      "binary": "philosopher/bin/philosopher",
      "version": "5.1.0",
      "license": "GPL-3.0-only",
      "license_file": "licenses/philosopher-GPL-3.0.txt"
    },
    "philosopher-report": {
      "binary": "philosopher/bin/philosopher",
      "version": "5.1.0",
      "license": "GPL-3.0-only",
      "license_file": "licenses/philosopher-GPL-3.0.txt"
    },
    "peptideprophet": {
      "binary": "philosopher/bin/philosopher",
      "version": "5.1.0",
      "license": "GPL-3.0-only",
      "license_file": "licenses/philosopher-GPL-3.0.txt"
    },
    "proteinprophet": {
      "binary": "philosopher/bin/philosopher",
      "version": "5.1.0",
      "license": "GPL-3.0-only",
      "license_file": "licenses/philosopher-GPL-3.0.txt"
    },
    "iprophet": {
      "binary": "philosopher/bin/philosopher",
      "version": "5.1.0",
      "license": "GPL-3.0-only",
      "license_file": "licenses/philosopher-GPL-3.0.txt"
    },
    "abacus": {
      "binary": "philosopher/bin/philosopher",
      "version": "5.1.0",
      "license": "GPL-3.0-only",
      "license_file": "licenses/philosopher-GPL-3.0.txt"
    },
    "freequant": {
      "binary": "philosopher/bin/philosopher",
      "version": "5.1.0",
      "license": "GPL-3.0-only",
      "license_file": "licenses/philosopher-GPL-3.0.txt"
    },
    "labelquant": {
      "binary": "philosopher/bin/philosopher",
      "version": "5.1.0",
      "license": "GPL-3.0-only",
      "license_file": "licenses/philosopher-GPL-3.0.txt"
    }
  }
}
EOF
    finalize_module "$SPEC_JSON" "$BT_PY" "$PIGZ -n -4"
    ;;

  stats-r)
    setup_build_tools
    pack_locked_conda_env "stats-r" "r"
    step "Quote R wrapper path assignments for paths with spaces"
    "$BT_PY" "$MODULE_TOOL" quote-r-wrappers --r-dir "$STAGE/r"
    cp "$LIC_SRC/r-GPL-3.0.txt" "$STAGE/licenses/"
    chmod 0644 "$STAGE/licenses/"*

    cat > "$SPEC_JSON" <<'EOF'
{
  "name": "stats-r",
  "version": "4.3.3+limma-3.58.1",
  "depends": [],
  "default": true,
  "vendor_licenses": [],
  "conda_envs": ["r"],
  "roots": {},
  "env": {},
  "env_paths": {
    "R_HOME": "r/lib/R"
  },
  "runtimes": {
    "rscript": {
      "binary": "r/bin/Rscript",
      "version": "4.3.3+limma-3.58.1",
      "license": "GPL-2.0-or-later",
      "license_file": "licenses/r-GPL-3.0.txt"
    }
  },
  "tools": {}
}
EOF
    finalize_module "$SPEC_JSON" "$BT_PY" "$PIGZ -n -4"
    ;;

  java21)
    setup_build_tools
    pack_locked_conda_env "java21" "java"
    cp "$LIC_SRC/openjdk-GPL-2.0-CE.txt" "$STAGE/licenses/"
    chmod 0644 "$STAGE/licenses/"*

    cat > "$SPEC_JSON" <<'EOF'
{
  "name": "java21",
  "version": "21.0.9",
  "depends": [],
  "default": false,
  "vendor_licenses": [],
  "conda_envs": ["java"],
  "roots": {},
  "env": {},
  "env_paths": {
    "JAVA_HOME": "java"
  },
  "runtimes": {
    "java": {
      "binary": "java/bin/java",
      "version": "21.0.9",
      "license": "GPL-2.0-only WITH Classpath-exception-2.0",
      "license_file": "licenses/openjdk-GPL-2.0-CE.txt"
    }
  },
  "tools": {}
}
EOF
    finalize_module "$SPEC_JSON" "$BT_PY" "$PIGZ -n -4"
    ;;

  dotnet8)
    setup_build_tools
    pack_locked_conda_env "dotnet8" "dotnet"
    cp "$LIC_SRC/dotnet-MIT.txt" "$STAGE/licenses/"
    chmod 0644 "$STAGE/licenses/"*

    cat > "$SPEC_JSON" <<'EOF'
{
  "name": "dotnet8",
  "version": "8.0.34",
  "depends": [],
  "default": false,
  "vendor_licenses": [],
  "conda_envs": ["dotnet"],
  "roots": {},
  "env": {},
  "env_paths": {
    "DOTNET_ROOT": "dotnet/lib/dotnet"
  },
  "runtimes": {
    "dotnet": {
      "binary": "dotnet/lib/dotnet/dotnet",
      "version": "8.0.34",
      "license": "MIT",
      "license_file": "licenses/dotnet-MIT.txt"
    }
  },
  "tools": {}
}
EOF
    finalize_module "$SPEC_JSON" "$BT_PY" "$PIGZ -n -4"
    ;;

  *)
    echo "ERROR: unknown module: $MODULE" >&2
    exit 2
    ;;
esac
