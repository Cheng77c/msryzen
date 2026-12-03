#!/usr/bin/env bash
# Build the reproducible Linux x86_64 WoW64 wine module payload from pinned upstream artifacts.
# Outputs (0644) in --out-dir:
#   - wine-<digest>.tar.gz
#   - wine-<digest>.tar.gz.sha256
#   - wine-module.json (release.json §4.4 module fragment)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODULE_TOOL="${SCRIPT_DIR}/../modules/module_tool.py"
PYTHON_BIN="${PYTHON_BIN:-python3}"

WINE_VERSION="11.23"
WINE_ARCH_TAG="amd64-wow64"
WINE_FILENAME="wine-${WINE_VERSION}-${WINE_ARCH_TAG}.tar.xz"
WINE_URL="https://github.com/Kron4ek/Wine-Builds/releases/download/${WINE_VERSION}/${WINE_FILENAME}"
WINE_SHA256="9f5cda8a0f5f8ca0e08337fd133952ae49f0eddf9f63a6879ccec47cdfcc294d"

MONO_VERSION="11.3.0"
MONO_FILENAME="wine-mono-${MONO_VERSION}-x86.tar.xz"
MONO_URL="https://dl.winehq.org/wine/wine-mono/${MONO_VERSION}/${MONO_FILENAME}"
MONO_SHA256="54a1b0111c3fe4b785eae688af94d27e64995707ad648b6fee8000381b80d298"

MODULE_NAME="wine"
MODULE_VERSION="${WINE_VERSION}-wow64+mono-${MONO_VERSION}"

OUT_DIR="./dist/wine-module"
CACHE_DIR=""

usage() {
  cat <<'EOF'
Usage: build-wine-module.sh [--out-dir <dir>] [--cache-dir <dir>]

Options:
  --out-dir <dir>    Directory for output tarball, .sha256, and wine-module.json
                     (default: ./dist/wine-module)
  --cache-dir <dir>  Optional directory for cached upstream .tar.xz files.
                     Existing files are sha256-verified before use; missing files
                     are downloaded here via curl (honors HTTPS_PROXY/HTTP_PROXY).
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --cache-dir)
      CACHE_DIR="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

for tool in tar xz gzip sha256sum; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "Required tool not found on PATH: $tool" >&2
    exit 1
  fi
done

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/msryzen-wine-build.XXXXXX")"
cleanup() {
  rm -rf "$WORK_DIR"
}
trap cleanup EXIT

if [ -n "$CACHE_DIR" ]; then
  mkdir -p "$CACHE_DIR"
  DL_DIR="$CACHE_DIR"
else
  DL_DIR="$WORK_DIR/dl"
  mkdir -p "$DL_DIR"
fi

verify_sha256() {
  local file="$1"
  local expected="$2"
  local actual
  actual="$(sha256sum "$file" | awk '{print $1}')"
  if [ "$actual" != "$expected" ]; then
    echo "SHA-256 mismatch for $file: expected $expected, got $actual" >&2
    return 1
  fi
}

fetch_artifact() {
  local filename="$1"
  local url="$2"
  local expected_sha="$3"
  local dest="$DL_DIR/$filename"

  if [ -f "$dest" ]; then
    echo "Verifying cached artifact: $dest"
    verify_sha256 "$dest" "$expected_sha"
    return 0
  fi

  if ! command -v curl >/dev/null 2>&1; then
    echo "curl is required to download $url (not found in cache dir $DL_DIR)" >&2
    exit 1
  fi

  local tmp_file="$WORK_DIR/${filename}.part"
  echo "Downloading $url ..."
  curl -fsSL --retry 3 --retry-delay 2 -o "$tmp_file" "$url"
  verify_sha256 "$tmp_file" "$expected_sha"
  mv -f "$tmp_file" "$dest"
}

fetch_artifact "$WINE_FILENAME" "$WINE_URL" "$WINE_SHA256"
fetch_artifact "$MONO_FILENAME" "$MONO_URL" "$MONO_SHA256"

STAGE_DIR="$WORK_DIR/stage"
mkdir -p "$STAGE_DIR"

echo "Unpacking $WINE_FILENAME ..."
tar --xz -xf "$DL_DIR/$WINE_FILENAME" --strip-components=1 -C "$STAGE_DIR"

echo "Unpacking $MONO_FILENAME into share/wine/mono/ ..."
mkdir -p "$STAGE_DIR/share/wine/mono"
tar --xz -xf "$DL_DIR/$MONO_FILENAME" -C "$STAGE_DIR/share/wine/mono"

# Remove compile-time C headers and static import libraries unused at runtime.
rm -rf "$STAGE_DIR/include"
find "$STAGE_DIR/lib" -type f -name '*.a' -delete

# Verify required runtime files are present in the staged tree.
for rel in "bin/wine" "bin/wineserver" "lib/wine/x86_64-unix/ntdll.so" "share/wine/mono/wine-mono-${MONO_VERSION}"; do
  if [ ! -e "$STAGE_DIR/$rel" ]; then
    echo "Expected path missing from staged wine module: $rel" >&2
    exit 1
  fi
done

mkdir -p "$STAGE_DIR/licenses"
cat > "$STAGE_DIR/licenses/wine-LGPL-2.1.txt" <<EOF
Wine ${WINE_VERSION} (WoW64) and Wine Mono ${MONO_VERSION}

Wine is licensed under the GNU Lesser General Public License v2.1 or later (LGPL-2.1-or-later).
Full license text: https://www.gnu.org/licenses/old-licenses/lgpl-2.1.txt

Corresponding source code:
- Wine ${WINE_VERSION}: https://dl.winehq.org/wine/source/11.x/wine-${WINE_VERSION}.tar.xz
- Kron4ek build recipes: https://github.com/Kron4ek/Wine-Builds/releases/tag/${WINE_VERSION}
- Wine Mono ${MONO_VERSION}: https://dl.winehq.org/wine/wine-mono/${MONO_VERSION}/wine-mono-${MONO_VERSION}-src.tar.xz
EOF
chmod 0644 "$STAGE_DIR/licenses/wine-LGPL-2.1.txt"

SPEC_FILE="$WORK_DIR/wine-spec.json"
cat > "$SPEC_FILE" <<EOF
{
  "name": "${MODULE_NAME}",
  "version": "${MODULE_VERSION}",
  "depends": [],
  "default": true,
  "vendor_licenses": [],
  "conda_envs": [],
  "roots": {},
  "env": {
    "WINEDEBUG": "-all",
    "WINEDLLOVERRIDES": "mshtml=d"
  },
  "env_paths": {},
  "runtimes": {
    "wine": {
      "binary": "bin/wine",
      "version": "${MODULE_VERSION}",
      "license": "LGPL-2.1-or-later",
      "license_file": "licenses/wine-LGPL-2.1.txt"
    }
  },
  "tools": {},
  "sources": [
    {
      "url": "${WINE_URL}",
      "sha256": "${WINE_SHA256}"
    },
    {
      "url": "${MONO_URL}",
      "sha256": "${MONO_SHA256}"
    }
  ]
}
EOF

MODULE_DIGEST="$("$PYTHON_BIN" "$MODULE_TOOL" write-manifest --stage-dir "$STAGE_DIR" --spec "$SPEC_FILE")"
TARBALL_NAME="${MODULE_NAME}-${MODULE_DIGEST}.tar.gz"

mkdir -p "$OUT_DIR"
TARBALL_PATH="$OUT_DIR/$TARBALL_NAME"
TMP_TARBALL="$WORK_DIR/$TARBALL_NAME"

echo "Packing deterministic tarball $TARBALL_NAME ..."
tar --sort=name \
    --owner=0 \
    --group=0 \
    --numeric-owner \
    --mtime='@0' \
    -C "$STAGE_DIR" \
    -cf - . | gzip -n -6 > "$TMP_TARBALL"

chmod 0644 "$TMP_TARBALL"
mv -f "$TMP_TARBALL" "$TARBALL_PATH"

PAYLOAD_SHA256="$(sha256sum "$TARBALL_PATH" | awk '{print $1}')"
PAYLOAD_SIZE="$(wc -c < "$TARBALL_PATH" | tr -d '[:space:]')"

printf '%s  %s\n' "$PAYLOAD_SHA256" "$TARBALL_NAME" > "$OUT_DIR/${TARBALL_NAME}.sha256"
chmod 0644 "$OUT_DIR/${TARBALL_NAME}.sha256"

"$PYTHON_BIN" "$MODULE_TOOL" write-fragment \
  --manifest "$STAGE_DIR/manifest.json" \
  --tarball "$TARBALL_PATH" \
  --out "$OUT_DIR/wine-module.json"

echo "Built wine module:"
echo "  digest:  $MODULE_DIGEST"
echo "  tarball: $TARBALL_PATH"
echo "  size:    $PAYLOAD_SIZE bytes"
echo "  sha256:  $PAYLOAD_SHA256"
echo "  lock:    $OUT_DIR/wine-module.json"
