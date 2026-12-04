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

EXPECTED_DEFAULT_INNER_MODULES = frozenset({
    "raw-converter",
    "toppic",
    "openms",
    "informed-proteomics",
    "sage",
    "fragpipe-open",
    "stats-r",
})
EXPECTED_OPTIONAL_INNER_MODULES = frozenset({
    "java21",
    "dotnet8",
})
EXPECTED_INNER_MODULES = EXPECTED_DEFAULT_INNER_MODULES | EXPECTED_OPTIONAL_INNER_MODULES
EXPECTED_LOCK_TARGETS = (
    "openms",
    "sage",
    "philosopher",
    "easypqp",
    "stats-r",
    "java21",
    "dotnet8",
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


def _make_fake_wintools_tar(dest: Path) -> Path:
    src = dest.parent / "wintools-src"
    pwiz = src / "ProteoWizard_Win"
    ip_dir = src / "InformedProteomics"
    pwiz.mkdir(parents=True, exist_ok=True)
    ip_dir.mkdir(parents=True, exist_ok=True)
    (pwiz / "msconvert.exe").write_bytes(b"MZ-pwiz")
    for eula in ("EULA.RawFileReader", "EULA.MHDAC", "EULA.TimsSDK"):
        (pwiz / eula).write_text(f"{eula} text\n", encoding="utf-8")
    for exe in ("PbfGen.exe", "ProMex.exe", "MSPathFinderT.exe"):
        (ip_dir / exe).write_bytes(b"MZ-ip")
    (ip_dir / "RawFileReaderLicense.doc").write_bytes(b"thermo-doc")
    with tarfile.open(dest, "w") as tf:
        tf.add(pwiz, arcname="ProteoWizard_Win")
        tf.add(ip_dir, arcname="InformedProteomics")
    return dest


def _make_fake_toppic_tar(dest: Path) -> Path:
    src = dest.parent / "toppic-src"
    (src / "bin").mkdir(parents=True, exist_ok=True)
    for name in ("topfd", "toppic"):
        p = src / "bin" / name
        p.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
        p.chmod(0o755)
    (src / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
    with tarfile.open(dest, "w:gz") as tf:
        for item in sorted(src.rglob("*")):
            tf.add(item, arcname=item.relative_to(src).as_posix())
    return dest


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


def test_split_module_specs_have_expected_granularity_and_open_defaults() -> None:
    specs = _extract_inner_build_specs()
    assert set(specs) == EXPECTED_INNER_MODULES
    assert "topdown" not in specs
    assert "bottomup-open" not in specs

    for mod_name, spec in specs.items():
        expected_default = mod_name in EXPECTED_DEFAULT_INNER_MODULES
        assert spec["default"] is expected_default, (
            f"module {mod_name!r} expected default={expected_default}, got {spec['default']!r}"
        )

    raw_conv = specs["raw-converter"]
    assert raw_conv["depends"] == ["wine"]
    assert {"thermo", "bruker"} <= set(raw_conv["vendor_licenses"])
    assert raw_conv["conda_envs"] == []
    assert raw_conv["roots"] == {"proteowizard": "ProteoWizard_Win"}
    assert set(raw_conv["tools"]) == {"msconvert"}
    assert raw_conv["tools"]["msconvert"]["launcher"] == "wine"

    toppic = specs["toppic"]
    assert toppic["depends"] == []
    assert toppic["vendor_licenses"] == []
    assert toppic["conda_envs"] == []
    assert set(toppic["tools"]) == {"topfd", "toppic"}
    assert all("launcher" not in meta for meta in toppic["tools"].values())

    openms = specs["openms"]
    assert openms["depends"] == []
    assert openms["vendor_licenses"] == []
    assert openms["conda_envs"] == ["openms"]
    assert openms["env_paths"] == {"OPENMS_DATA_PATH": "openms/share/OpenMS"}
    assert set(openms["tools"]) == {"flashdeconv", "decoy-database"}
    assert all("launcher" not in meta for meta in openms["tools"].values())

    ip_spec = specs["informed-proteomics"]
    assert ip_spec["depends"] == ["wine"]
    assert ip_spec["vendor_licenses"] == ["thermo"]
    assert set(ip_spec["tools"]) == {"pbfgen", "promex", "mspathfindert"}

    sage = specs["sage"]
    assert sage["depends"] == []
    assert sage["vendor_licenses"] == []
    assert sage["conda_envs"] == ["sage"]
    assert sage["roots"] == {"sage": "sage/bin"}
    assert set(sage["tools"]) == {"sage"}

    fp = specs["fragpipe-open"]
    assert fp["depends"] == []
    assert fp["vendor_licenses"] == []
    assert fp["conda_envs"] == ["philosopher", "easypqp"]
    assert "sage" not in fp["tools"]
    assert set(fp["tools"]) == {
        "percolator",
        "easypqp",
        "philosopher-database",
        "philosopher-report",
        "peptideprophet",
        "proteinprophet",
        "iprophet",
        "abacus",
        "freequant",
        "labelquant",
    }


def test_split_conda_specs_and_locks_pass_offline_verification() -> None:
    lv = _load_script_module("linux_lock_verify", DEPLOY_LINUX / "lock_verify.py")

    assert not (SPECS_DIR / "bu-tools.spec.yml").exists()
    assert not (SPECS_DIR / "bu-tools.lock").exists()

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

    sage_files = {e.filename for e in lv.parse_conda_lock((SPECS_DIR / "sage.lock").read_text(encoding="utf-8"))}
    assert any(fn.startswith("sage-proteomics-0.14.7-") for fn in sage_files)
    assert not any(fn.startswith("philosopher-") for fn in sage_files)

    phil_files = {
        e.filename for e in lv.parse_conda_lock((SPECS_DIR / "philosopher.lock").read_text(encoding="utf-8"))
    }
    assert any(fn.startswith("philosopher-5.1.0-") for fn in phil_files)
    assert not any(fn.startswith("sage-proteomics-") for fn in phil_files)

    lock_script = (MODULES_DIR / "lock-modules.sh").read_text(encoding="utf-8")
    assert "bu-tools" not in lock_script
    for name in EXPECTED_LOCK_TARGETS:
        assert name in lock_script


def test_build_module_host_mode_builds_tarball_modules_and_rejects_legacy_names(tmp_path: Path) -> None:
    wintools = _make_fake_wintools_tar(tmp_path / "wintools.tar")
    toppic_tar = _make_fake_toppic_tar(tmp_path / "toppic-suite-1.8.1-ubuntu22.04-x86_64.tar.gz")
    out_dir = tmp_path / "out"
    build_sh = str(MODULES_DIR / "build-module.sh")

    for mod_name, extra_args in (
        ("raw-converter", ["--wintools", str(wintools)]),
        ("toppic", ["--toppic-tar", str(toppic_tar)]),
        ("informed-proteomics", ["--wintools", str(wintools)]),
    ):
        res = subprocess.run(
            ["bash", build_sh, mod_name, "--out-dir", str(out_dir), *extra_args],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"{mod_name} failed:\nstdout={res.stdout}\nstderr={res.stderr}"
        frag = json.loads((out_dir / f"{mod_name}-module.json").read_text(encoding="utf-8"))
        assert frag["name"] == mod_name
        assert frag["default"] is True
        assert (out_dir / frag["payload"]["file"]).is_file()
        assert (out_dir / f"{frag['payload']['file']}.sha256").is_file()

    raw_frag = json.loads((out_dir / "raw-converter-module.json").read_text(encoding="utf-8"))
    assert raw_frag["depends"] == ["wine"]
    assert {"thermo", "bruker"} <= set(raw_frag["vendor_licenses"])
    assert sorted(raw_frag["tools"]) == ["msconvert"]

    toppic_frag = json.loads((out_dir / "toppic-module.json").read_text(encoding="utf-8"))
    assert toppic_frag["depends"] == []
    assert toppic_frag["vendor_licenses"] == []
    assert sorted(toppic_frag["tools"]) == ["topfd", "toppic"]

    for legacy in ("topdown", "bottomup-open"):
        bad = subprocess.run(
            ["bash", build_sh, legacy, "--out-dir", str(out_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert bad.returncode != 0
        assert "unsupported module" in bad.stderr

    missing_perc = subprocess.run(
        ["bash", build_sh, "fragpipe-open", "--out-dir", str(out_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing_perc.returncode != 0
    assert "--percolator-tar" in missing_perc.stderr


def test_make_release_assembles_all_split_modules_and_closure_avoids_wine_for_native_tools(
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

    parsed = parse_release_manifest(release_doc)
    assert set(parsed.default_module_names) == EXPECTED_DEFAULT_INNER_MODULES | {"wine"}

    for native_req in (["toppic"], ["openms"], ["toppic", "openms"], ["sage"], ["fragpipe-open"]):
        closure = resolve_module_closure(parsed, native_req)
        names = tuple(m.name for m in closure)
        assert "wine" not in names
        assert modules_requiring_vendor_acceptance(closure) == ()

    assert tuple(m.name for m in resolve_module_closure(parsed, ["raw-converter"])) == ("wine", "raw-converter")
    assert tuple(m.name for m in resolve_module_closure(parsed, ["informed-proteomics"])) == (
        "wine",
        "informed-proteomics",
    )

    # T-5 red check: release containing raw-converter without wine must fail validation.
    without_wine = [frag for frag in fragments if frag["name"] != "wine"]
    with pytest.raises(mr.ReleaseSchemaError, match="unknown dependency 'wine'"):
        mr.assemble_release(_sample_bundle(), without_wine)


def test_config_gen_supports_zero_wine_native_split_modules(tmp_path: Path) -> None:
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

    toppic_dir = install_mod(
        "toppic",
        "111111111111",
        {
            "version": "1.8.1",
            "default": False,
            "tools": {
                "topfd": {"binary": "toppic-suite/bin/topfd", "version": "1.8.1"},
                "toppic": {"binary": "toppic-suite/bin/toppic", "version": "1.8.1"},
            },
        },
        ("toppic-suite/bin/topfd", "toppic-suite/bin/toppic"),
    )
    openms_dir = install_mod(
        "openms",
        "222222222222",
        {
            "version": "3.5.0",
            "default": False,
            "env_paths": {"OPENMS_DATA_PATH": "openms/share/OpenMS"},
            "tools": {
                "flashdeconv": {"binary": "openms/bin/FLASHDeconv", "version": "3.5.0"},
                "decoy-database": {"binary": "openms/bin/DecoyDatabase", "version": "3.5.0"},
            },
        },
        ("openms/bin/FLASHDeconv", "openms/bin/DecoyDatabase"),
    )
    (openms_dir / "openms" / "share" / "OpenMS").mkdir(parents=True, exist_ok=True)
    sage_dir = install_mod(
        "sage",
        "333333333333",
        {
            "version": "0.14.7",
            "default": False,
            "roots": {"sage": "sage/bin"},
            "tools": {"sage": {"binary": "sage/bin/sage", "version": "0.14.7"}},
        },
        ("sage/bin/sage",),
    )
    (paths.data_dir / "installed.json").write_text(
        json.dumps({
            "schema": 1,
            "modules": {
                "toppic": {"digest": "111111111111", "version": "1.8.1"},
                "openms": {"digest": "222222222222", "version": "3.5.0"},
                "sage": {"digest": "333333333333", "version": "0.14.7"},
            },
        }),
        encoding="utf-8",
    )

    out = generate_tool_service_config(runtime, paths)
    parsed = tomllib.loads(out.read_text(encoding="utf-8"))
    assert set(parsed["supply"]["bundled"]) == {"decoy-database", "flashdeconv", "sage", "topfd", "toppic"}
    assert parsed["tools"]["toppic"]["binary"] == str((toppic_dir / "toppic-suite" / "bin" / "toppic").resolve())
    assert parsed["tools"]["sage"]["binary"] == str((sage_dir / "sage" / "bin" / "sage").resolve())
    assert parsed["roots"]["sage"] == str((sage_dir / "sage" / "bin").resolve())
    assert parsed["env"]["OPENMS_DATA_PATH"] == str((openms_dir / "openms" / "share" / "OpenMS").resolve())
    assert "WINEPREFIX" not in parsed["env"]

    svc = ToolService.from_config_file(out, verify_binaries=False)
    assert svc.config.binaries["sage"].launcher is None
