"""Tests for deploy/linux/wine/build-wine-module.sh metadata and test release staging."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
DEPLOY_LINUX = REPO / "deploy" / "linux"
WINE_BUILD_SCRIPT = DEPLOY_LINUX / "wine" / "build-wine-module.sh"

VAR_ASSIGN_RE = re.compile(r'^([A-Z0-9_]+)="([^"]*)"$', re.MULTILINE)
WINE_SPEC_RE = re.compile(r'cat > "\$SPEC_FILE" <<EOF\n(.*?)\nEOF', re.DOTALL)


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _parse_wine_spec_from_script() -> dict[str, Any]:
    text = WINE_BUILD_SCRIPT.read_text(encoding="utf-8")
    raw_vars = dict(VAR_ASSIGN_RE.findall(text))
    resolved: dict[str, str] = {}
    for key, value in raw_vars.items():
        resolved[key] = re.sub(r"\$\{([A-Z0-9_]+)\}", lambda m: resolved.get(m.group(1), m.group(0)), value)

    match = WINE_SPEC_RE.search(text)
    assert match is not None, "wine spec heredoc not found in build-wine-module.sh"
    rendered = re.sub(r"\$\{([A-Z0-9_]+)\}", lambda m: resolved[m.group(1)], match.group(1))
    return json.loads(rendered)


def test_build_wine_module_spec_is_default_and_pins_sources() -> None:
    spec = _parse_wine_spec_from_script()

    assert spec["name"] == "wine"
    assert spec["default"] is True
    assert spec["depends"] == []
    assert spec["vendor_licenses"] == []
    assert spec["runtimes"]["wine"]["binary"] == "bin/wine"
    assert spec["runtimes"]["wine"]["license"] == "LGPL-2.1-or-later"
    assert spec["runtimes"]["wine"]["license_file"] == "licenses/wine-LGPL-2.1.txt"
    assert len(spec["sources"]) == 2
    for src in spec["sources"]:
        assert src["url"].startswith("https://")
        assert re.fullmatch(r"[0-9a-f]{64}", src["sha256"])


def test_assemble_test_release_stages_wine_fragment_preserving_default_false(tmp_path: Path) -> None:
    atr = _load_module("linux_assemble_test_release", DEPLOY_LINUX / "assemble_test_release.py")

    wine_dir = tmp_path / "wine-build"
    out_dir = tmp_path / "release"
    wine_dir.mkdir()
    out_dir.mkdir()

    tarball = wine_dir / "wine-abcdef012345.tar.gz"
    tarball.write_bytes(b"fake-wine-payload")
    sha = atr.sha256_file(tarball)
    fragment = {
        "name": "wine",
        "version": "11.23-wow64+mono-11.3.0",
        "digest": "abcdef012345",
        "depends": [],
        "default": False,
        "payload": {"file": tarball.name, "size": tarball.stat().st_size, "sha256": sha},
        "vendor_licenses": [],
        "tools": {
            "wine": {
                "version": "11.23-wow64+mono-11.3.0",
                "license": "LGPL-2.1-or-later",
                "license_file": "licenses/wine-LGPL-2.1.txt",
            }
        },
    }
    (wine_dir / "wine-module.json").write_text(json.dumps(fragment, indent=2), encoding="utf-8")

    staged = atr._stage_wine_module(wine_dir, out_dir)
    assert staged["default"] is False
    assert staged["digest"] == "abcdef012345"
    assert staged["payload"]["sha256"] == sha
    assert (out_dir / staged["payload"]["file"]).is_file()
