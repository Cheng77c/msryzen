"""Tests for Phase 2 Linux tool module granularity split, specs, recipes, and release assembly."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import tarfile
import tomllib
from pathlib import Path
from typing import Any

import pytest

from tests.launcher.conftest import make_fake_runtime, make_test_paths
from topdown_agent.launcher.config_gen import generate_tool_service_config
from topdown_agent.launcher.manifest import (
    modules_requiring_vendor_acceptance,
    parse_release_manifest,
    resolve_module_closure,
)
from topdown_agent.service.service import ToolService

REPO = Path(__file__).resolve().parents[2]
DEPLOY_LINUX = REPO / "deploy" / "linux"
MODULES_DIR = DEPLOY_LINUX / "modules"
SPECS_DIR = MODULES_DIR / "specs"

EXPECTED_DEFAULT_INNER_MODULES: frozenset[str] = frozenset()
EXPECTED_OPTIONAL_INNER_MODULES = frozenset({"stats-r", "java21", "dotnet8"})
EXPECTED_INNER_MODULES = EXPECTED_DEFAULT_INNER_MODULES | EXPECTED_OPTIONAL_INNER_MODULES
EXPECTED_LOCK_TARGETS = ("stats-r", "java21", "dotnet8")
REMOVED_TOOL_MODULES = (
    "topdown",
    "bottomup-open",
    "raw-converter",
    "toppic",
    "openms",
    "informed-proteomics",
    "sage",
    "fragpipe-open",
)
SPEC_HEADER_RE = re.compile(r"^#\s*spec:\s*(\S+)\s+\(sha256:([0-9a-f]{64})\)\s*$", re.MULTILINE)
HEREDOC_SPEC_RE = re.compile(r"cat > \"\$SPEC_JSON\" <<'EOF'\n(.*?)\nEOF", re.DOTALL)


def _load_script_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _extract_inner_build_specs() -> dict[str, dict[str, Any]]:
    text = (MODULES_DIR / "inner-build-module.sh").read_text(encoding="utf-8")
    specs: dict[str, dict[str, Any]] = {}
    for match in HEREDOC_SPEC_RE.finditer(text):
        parsed = json.loads(match.group(1))
        specs[str(parsed["name"])] = parsed
    return specs


def _sample_bundle() -> dict[str, Any]:
    archives = ("app.tar.gz", "chatui.tar.gz", "core.tar.gz", "viewer-env.tar.gz", "viewer.tar.gz")
    components = {
        arc.removesuffix(".tar.gz"): {
            "archive": arc,
            "target_dir": arc.removesuffix(".tar.gz"),
            "sha256": _sha256_bytes(arc.encode()),
            "compressed_bytes": 1234,
            "unpacked_bytes": 4567,
            "file_count": 10,
        }
        for arc in archives
    }
    return {
        "schema": 1,
        "bundle_version": "0.2.0-beta.2",
        "runtime_id": "runtime-0.2.0-beta.2-0123456789ab",
        "digest": "0123456789ab",
        "digest_sha256": "0123456789ab" + "0" * 52,
        "platform": "linux-x86_64",
        "source_commit": "b" * 40,
        "built_at": "2026-12-04T00:00:00Z",
        "components": components,
        "tool_versions": {},
        "files_sha256": "files.sha256",
        "relocated_files_excluded": 0,
    }


def _build_synthetic_fragment(
    mt: Any,
    tmp_path: Path,
    spec: dict[str, Any],
) -> dict[str, Any]:
    name = str(spec["name"])
    stage = tmp_path / f"stage-{name}"
    stage.mkdir(parents=True, exist_ok=True)
    for kind in ("tools", "runtimes"):
        for meta in (spec.get(kind) or {}).values():
            for key in ("binary", "license_file"):
                target = stage / str(meta[key])
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"fixture")
    for mapping_key in ("roots", "env_paths"):
        for rel in (spec.get(mapping_key) or {}).values():
            (stage / str(rel)).mkdir(parents=True, exist_ok=True)
    manifest = mt.build_module_manifest(stage, spec)
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tar_path = tmp_path / f"{name}-{manifest['digest']}.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(stage, arcname=".")
    return mt.build_release_fragment(manifest, tarball_path=tar_path)


def test_runtime_only_module_specs_have_no_tool_modules() -> None:
    specs = _extract_inner_build_specs()
    assert set(specs) == EXPECTED_INNER_MODULES
    for removed in REMOVED_TOOL_MODULES:
        assert removed not in specs

    for mod_name, spec in specs.items():
        expected_default = mod_name in EXPECTED_DEFAULT_INNER_MODULES
        assert spec["default"] is expected_default, (
            f"module {mod_name!r} expected default={expected_default}, got {spec['default']!r}"
        )
        assert spec["depends"] == []
        assert spec["vendor_licenses"] == []
        assert "tools" not in spec or spec["tools"] == {}

    assert set(specs["stats-r"]["runtimes"]) == {"rscript"}
    assert set(specs["java21"]["runtimes"]) == {"java"}
    assert set(specs["dotnet8"]["runtimes"]) == {"dotnet"}


def test_runtime_conda_specs_and_locks_pass_offline_verification() -> None:
    lv = _load_script_module("linux_lock_verify", DEPLOY_LINUX / "lock_verify.py")

    for removed in ("bu-tools", "openms", "sage", "philosopher", "easypqp"):
        assert not (SPECS_DIR / f"{removed}.spec.yml").exists()
        assert not (SPECS_DIR / f"{removed}.lock").exists()

    for name in EXPECTED_LOCK_TARGETS:
        spec_path = SPECS_DIR / f"{name}.spec.yml"
        lock_path = SPECS_DIR / f"{name}.lock"
        assert spec_path.is_file(), f"missing spec {spec_path.name}"
        assert lock_path.is_file(), f"missing lock {lock_path.name}"

        lock_text = lock_path.read_text(encoding="utf-8")
        entries = lv.parse_conda_lock(lock_text)
        assert entries, f"{lock_path.name} must contain pinned entries"
        assert all(len(e.sha256) == 64 for e in entries)

        header = SPEC_HEADER_RE.search(lock_text)
        assert header is not None, f"{lock_path.name} missing spec sha256 header"
        assert header.group(1) == spec_path.name
        assert header.group(2) == lv.sha256_file(spec_path)

    lock_script = (MODULES_DIR / "lock-modules.sh").read_text(encoding="utf-8")
    for removed in ("bu-tools", "openms", "sage", "philosopher", "easypqp"):
        assert removed not in lock_script
    for name in EXPECTED_LOCK_TARGETS:
        assert name in lock_script


def test_build_module_rejects_removed_tool_modules(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    build_sh = str(MODULES_DIR / "build-module.sh")

    for removed in REMOVED_TOOL_MODULES:
        bad = subprocess.run(
            ["bash", build_sh, removed, "--out-dir", str(out_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert bad.returncode != 0
        assert "unsupported module" in bad.stderr


def test_make_release_assembles_runtime_modules_and_allows_empty_modules(
    tmp_path: Path,
) -> None:
    mt = _load_script_module("linux_module_tool_split", MODULES_DIR / "module_tool.py")
    mr = _load_script_module("linux_make_release_split", DEPLOY_LINUX / "make-release.py")

    wine_spec = {
        "name": "wine",
        "version": "11.23-wow64+mono-11.3.0",
        "depends": [],
        "default": True,
        "vendor_licenses": [],
        "runtimes": {
            "wine": {
                "binary": "bin/wine",
                "version": "11.23-wow64+mono-11.3.0",
                "license": "LGPL-2.1-or-later",
                "license_file": "licenses/wine-LGPL-2.1.txt",
            }
        },
    }
    all_specs = [wine_spec, *_extract_inner_build_specs().values()]
    fragments = [_build_synthetic_fragment(mt, tmp_path / "frags", spec) for spec in all_specs]

    release_doc = mr.assemble_release(_sample_bundle(), fragments)
    assert mr.validate_release_manifest(release_doc) == []
    assert set(release_doc["modules"]) == EXPECTED_INNER_MODULES | {"wine"}
    assert release_doc["restricted"] == {}

    parsed = parse_release_manifest(release_doc)
    assert set(parsed.default_module_names) == EXPECTED_DEFAULT_INNER_MODULES | {"wine"}
    for req in (["stats-r"], ["java21"], ["dotnet8"]):
        closure = resolve_module_closure(parsed, req)
        assert "wine" not in tuple(m.name for m in closure)
        assert modules_requiring_vendor_acceptance(closure) == ()

    # Empty module list is also valid when shipping base offline packs only.
    empty_doc = mr.assemble_release(_sample_bundle(), [])
    assert mr.validate_release_manifest(empty_doc) == []
    assert empty_doc["modules"] == {}

    # T-5 red check: unknown dependency must still fail validation.
    broken = _build_synthetic_fragment(
        mt,
        tmp_path / "broken",
        {
            "name": "dep-test",
            "version": "1.0.0",
            "depends": ["missing-runtime"],
            "default": False,
            "vendor_licenses": [],
            "runtimes": {
                "dummy": {
                    "binary": "bin/dummy",
                    "version": "1.0.0",
                    "license": "MIT",
                    "license_file": "licenses/dummy.txt",
                }
            },
        },
    )
    with pytest.raises(mr.ReleaseSchemaError, match="unknown dependency 'missing-runtime'"):
        mr.assemble_release(_sample_bundle(), [broken])


def test_config_gen_supports_runtime_modules_without_wine_or_tools_sections(tmp_path: Path) -> None:
    paths = make_test_paths(tmp_path / "split-native")
    runtime = make_fake_runtime(paths.data_dir)
    modules_root = paths.data_dir / "modules"

    def install_mod(name: str, digest: str, manifest: dict[str, Any], files: tuple[str, ...]) -> Path:
        mod_dir = modules_root / f"{name}-{digest}"
        for rel in files:
            target = mod_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
            target.chmod(0o755)
        (mod_dir / "manifest.json").write_text(
            json.dumps({"schema": 1, "name": name, "digest": digest, **manifest}, indent=2),
            encoding="utf-8",
        )
        return mod_dir

    java_dir = install_mod(
        "java21",
        "111111111111",
        {
            "version": "21.0.5",
            "default": False,
            "runtimes": {"java": {"binary": "bin/java", "version": "21.0.5"}},
        },
        ("bin/java",),
    )
    dotnet_dir = install_mod(
        "dotnet8",
        "222222222222",
        {
            "version": "8.0.10",
            "default": False,
            "runtimes": {"dotnet": {"binary": "bin/dotnet", "version": "8.0.10"}},
        },
        ("bin/dotnet",),
    )
    r_dir = install_mod(
        "stats-r",
        "333333333333",
        {
            "version": "4.4.0",
            "default": True,
            "runtimes": {"rscript": {"binary": "bin/Rscript", "version": "4.4.0"}},
        },
        ("bin/Rscript",),
    )
    (paths.data_dir / "installed.json").write_text(
        json.dumps({
            "schema": 1,
            "modules": {
                "java21": {"digest": "111111111111", "version": "21.0.5"},
                "dotnet8": {"digest": "222222222222", "version": "8.0.10"},
                "stats-r": {"digest": "333333333333", "version": "4.4.0"},
            },
        }),
        encoding="utf-8",
    )

    out = generate_tool_service_config(runtime, paths)
    parsed = tomllib.loads(out.read_text(encoding="utf-8"))
    assert "tools" not in parsed
    assert "roots" not in parsed
    assert parsed["supply"]["bundled"] == []
    assert parsed["supply"]["tools_root"] == str(paths.tools_dir)
    assert parsed["supply"]["java"] == str((java_dir / "bin" / "java").resolve())
    assert parsed["supply"]["dotnet"] == str((dotnet_dir / "bin" / "dotnet").resolve())
    assert parsed["supply"]["rscript"] == str((r_dir / "bin" / "Rscript").resolve())
    assert "WINEPREFIX" not in parsed.get("env", {})

    svc = ToolService.from_config_file(out, verify_binaries=False)
    assert svc.config.binaries == {}
