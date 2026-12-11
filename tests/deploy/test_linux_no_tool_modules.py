"""Tests verifying Linux build scripts contain no tool modules or tool names and wire deploy.packer."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from ci import check_tool_name_mentions

REPO = Path(__file__).resolve().parents[2]
DEPLOY_LINUX = REPO / "deploy" / "linux"
MODULES_DIR = DEPLOY_LINUX / "modules"


def test_linux_tool_modules_and_restricted_table_removed() -> None:
    """Tool module specs/locks, build_ubuntu2204_tarballs.sh, and restricted-tools.json must be absent."""
    assert not (DEPLOY_LINUX / "restricted-tools.json").exists()
    assert not (MODULES_DIR / "build_ubuntu2204_tarballs.sh").exists()
    specs_dir = MODULES_DIR / "specs"
    for removed in ("openms", "philosopher", "sage", "easypqp"):
        assert not (specs_dir / f"{removed}.spec.yml").exists(), f"{removed}.spec.yml should be removed"
        assert not (specs_dir / f"{removed}.lock").exists(), f"{removed}.lock should be removed"
    # Runtime-only module specs remain.
    for runtime_mod in ("stats-r", "java21", "dotnet8"):
        assert (specs_dir / f"{runtime_mod}.spec.yml").is_file()
        assert (specs_dir / f"{runtime_mod}.lock").is_file()


def test_linux_build_scripts_contain_zero_tool_name_mentions() -> None:
    """Every Linux build, module, release, and installer script under deploy/linux/ must mention no tool names."""
    rx = check_tool_name_mentions.pattern(check_tool_name_mentions.tool_names(REPO))
    # Exclude public-tree*.toml which list excluded test-fixture paths for public-repo export filtering.
    excluded_names = {"public-tree.toml", "public-tree-allowlist.toml"}
    offenders: dict[str, list[str]] = {}
    for path in sorted(DEPLOY_LINUX.rglob("*")):
        if not path.is_file() or path.name in excluded_names:
            continue
        if path.suffix.lower() not in check_tool_name_mentions.SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        hits = rx.findall(text)
        if hits:
            rel = path.relative_to(REPO).as_posix()
            offenders[rel] = sorted(set(hits))
    assert offenders == {}, f"Tool-name mentions found in deploy/linux/: {offenders}"


def test_host_build_core_runs_packer_and_inner_build_only_verifies_mounted_packs() -> None:
    """build-core.sh runs deploy.packer on the host; inner-build.sh verifies and copies mounted packs-offline."""
    build_core = (DEPLOY_LINUX / "build-core.sh").read_text(encoding="utf-8")
    assert "deploy.packer" in build_core
    assert "--platform linux-64" in build_core
    assert "--preinstall" in build_core
    assert "--execute" in build_core
    assert "--verify" in build_core
    assert "packs-offline" in build_core
    assert "PREINSTALL_PACKS" not in build_core

    inner = (DEPLOY_LINUX / "inner-build.sh").read_text(encoding="utf-8")
    assert "--execute" not in inner
    assert "deploy.packer" in inner
    assert "--preinstall" in inner
    assert "--verify" in inner
    assert "/src/packs-offline" in inner
    assert "PREINSTALL_PACKS" not in inner


def _build_verify_fixture(tmp_path: Path) -> tuple[Path, Path, dict[str, bytes]]:
    import hashlib
    import io
    import tarfile

    import yaml

    from deploy.packer import PackerBackends, execute_plan, plan_packs

    packs_dir = tmp_path / "packs"
    (packs_dir / "_release").mkdir(parents=True)
    (packs_dir / "_release" / "preinstall.yml").write_text(
        "schema_version: 1\nplatforms:\n  linux-64:\n    - alpha@1.0.0\n    - beta@2.0.0\n",
        encoding="utf-8",
    )
    payloads: dict[str, bytes] = {}
    for sid, ver in (("alpha", "1.0.0"), ("beta", "2.0.0")):
        buf = io.BytesIO()
        raw_bin = f"#!/bin/sh\necho {sid}\n".encode()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            info = tarfile.TarInfo(name=f"bin/{sid}")
            info.size, info.mode = len(raw_bin), 0o755
            tf.addfile(info, io.BytesIO(raw_bin))
        raw = buf.getvalue()
        url = f"https://downloads.example.invalid/{sid}-{ver}.tar.gz"
        payloads[url] = raw
        sdir = packs_dir / sid / ver
        sdir.mkdir(parents=True)
        doc = {
            "pack_schema": 1, "id": sid, "version": ver, "pack_rev": 1,
            "license": {"spdx": "MIT", "redistributable": True},
            "platforms": {
                "linux-64": {
                    "source": "fetch", "url": url,
                    "file": f"{sid}-{ver}.tar.gz",
                    "sha256": hashlib.sha256(raw).hexdigest(),
                },
            },
        }
        (sdir / "suite.yml").write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")

    class _NoopPixi:
        def pack(self, lock_file: Path, platform: str, dest_dir: Path) -> None:
            raise AssertionError("unused")

    class _MapFetch:
        def download(self, url: str, dest_file: Path) -> None:
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            dest_file.write_bytes(payloads[url])

    valid_dir = tmp_path / "packs-offline-valid"
    plan = plan_packs("linux-64", packs_dir=packs_dir, only=("alpha@1.0.0", "beta@2.0.0"), out_dir=valid_dir)
    execute_plan(plan, out_dir=valid_dir, backends=PackerBackends(pixi=_NoopPixi(), fetch=_MapFetch()))
    return packs_dir, valid_dir, payloads


def test_packer_verify_offline_dir_positive_and_negative(tmp_path: Path) -> None:
    """PACKS_OFFLINE_DIR verification checks manifest, sha256SUMS, and exact preinstall.yml match."""
    import shutil

    from deploy.packer import PackerBackends, PackerError, execute_plan, plan_packs, verify_offline_dir
    from deploy.packer.planner import load_preinstall_entries

    packs_dir, valid_dir, payloads = _build_verify_fixture(tmp_path)
    expected = load_preinstall_entries("linux-64", packs_dir=packs_dir)

    # Positive path verified via CLI subprocess entrypoint (matches build-core.sh / inner-build.sh).
    cli_ok = subprocess.run(
        [
            sys.executable, "-m", "deploy.packer",
            "--platform", "linux-64",
            "--packs-dir", str(packs_dir),
            "--preinstall",
            "--verify", str(valid_dir),
        ],
        cwd=REPO, check=False, capture_output=True, text=True,
    )
    assert cli_ok.returncode == 0, cli_ok.stderr

    tampered = tmp_path / "bad-archive"
    shutil.copytree(valid_dir, tampered)
    arc = tampered / "alpha@1.0.0-linux-64.tar.zst"
    arc.write_bytes(arc.read_bytes() + b"corrupt")
    with pytest.raises(PackerError, match="size mismatch|sha256 mismatch"):
        verify_offline_dir(tampered, "linux-64", expected_entries=expected)

    no_sums = tmp_path / "bad-no-sums"
    shutil.copytree(valid_dir, no_sums)
    (no_sums / "sha256SUMS-linux-64").unlink()
    with pytest.raises(PackerError, match="sha256SUMS-linux-64"):
        verify_offline_dir(no_sums, "linux-64", expected_entries=expected)

    class _NoopPixi:
        def pack(self, lock_file: Path, platform: str, dest_dir: Path) -> None:
            raise AssertionError("unused")

    class _MapFetch:
        def download(self, url: str, dest_file: Path) -> None:
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            dest_file.write_bytes(payloads[url])

    partial = tmp_path / "bad-partial"
    partial_plan = plan_packs("linux-64", packs_dir=packs_dir, only=("alpha@1.0.0",), out_dir=partial)
    execute_plan(partial_plan, out_dir=partial, backends=PackerBackends(pixi=_NoopPixi(), fetch=_MapFetch()))
    cli_partial = subprocess.run(
        [
            sys.executable, "-m", "deploy.packer",
            "--platform", "linux-64",
            "--packs-dir", str(packs_dir),
            "--preinstall",
            "--verify", str(partial),
        ],
        cwd=REPO, check=False, capture_output=True, text=True,
    )
    assert cli_partial.returncode != 0
    assert "beta@2.0.0" in cli_partial.stderr

    stray = tmp_path / "bad-stray"
    shutil.copytree(valid_dir, stray)
    (stray / "evil.tar.zst").write_bytes(b"sneaky")
    with pytest.raises(PackerError, match="evil.tar.zst"):
        verify_offline_dir(stray, "linux-64", expected_entries=expected)


def test_install_sh_invokes_offline_pack_importer() -> None:
    """install.sh must trigger the situation-1 offline pack import CLI for bundled packs-offline/."""
    install_sh = (DEPLOY_LINUX / "install.sh").read_text(encoding="utf-8")
    assert "packs-offline" in install_sh
    assert "topdown_agent.service.tool_supply" in install_sh
    assert "import-offline" in install_sh


def test_packer_linux64_dry_run_plan_for_base_suites() -> None:
    """Dry-run --preinstall --plan for linux-64 must succeed with verified fetch metadata on sage."""
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "deploy.packer",
            "--platform",
            "linux-64",
            "--preinstall",
            "--plan",
        ],
        cwd=REPO,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    assert plan["mode"] == "plan"
    assert plan["platform"] == "linux-64"
    by_id = {pkg["id"]: pkg for pkg in plan["packages"]}
    assert set(by_id) == {"toppic-suite", "sage"}
    assert by_id["sage"]["backend"] == "fetch"
    assert by_id["sage"]["filename"] == "sage@0.14.7-linux-64.tar.zst"
    assert len(by_id["sage"]["fetch"]["sha256"]) == 64
    assert by_id["sage"]["fetch"]["url"].startswith("https://")
    assert by_id["toppic-suite"]["backend"] == "build"
    assert by_id["toppic-suite"]["action"] == "build"


def test_build_core_runs_packer_from_locked_env_not_system_python() -> None:
    """The host packer must run from a core.lock + requirements.lock environment, not bare python3."""
    build_core = (DEPLOY_LINUX / "build-core.sh").read_text(encoding="utf-8")
    assert 'PYTHON_BIN="${PYTHON_BIN:-python3}"' not in build_core
    assert "core.lock" in build_core and "--require-hashes" in build_core
    assert "import zstandard, yaml" in build_core
    assert "Build-host requirements" in (DEPLOY_LINUX / "README.md").read_text(encoding="utf-8")


def test_packer_missing_dependency_gives_clear_error(tmp_path: Path) -> None:
    """Without zstandard, python -m deploy.packer exits 2 with a readable message, not a traceback."""
    # A blocking finder: make find_spec report zstandard as absent.
    (tmp_path / "sitecustomize.py").write_text(
        "import importlib.util as u\n"
        "_o = u.find_spec\n"
        "u.find_spec = lambda n, *a, **k: None if n == 'zstandard' else _o(n, *a, **k)\n",
        encoding="utf-8",
    )
    import os

    env = {**os.environ, "PYTHONPATH": f"{tmp_path}{os.pathsep}{REPO}"}
    proc = subprocess.run(
        [sys.executable, "-m", "deploy.packer", "--help"],
        cwd=REPO, env=env, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 2
    assert "zstandard" in proc.stderr and "requirements.lock" in proc.stderr
    assert "Traceback" not in proc.stderr
