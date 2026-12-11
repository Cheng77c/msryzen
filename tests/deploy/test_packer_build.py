"""Tests for packer source: build schema validation, --plan output, and container execution."""
from __future__ import annotations

import hashlib
import io
import json
import logging
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest
import yaml

from deploy.packer import (
    BackendError,
    ContainerBuildBackend,
    HashMismatchError,
    PackerBackends,
    PackerError,
    execute_plan,
    plan_packs,
)
from topdown_agent.service import tool_supply
from topdown_agent.service.packs import schema as pack_schema

REPO = Path(__file__).resolve().parents[2]
PINNED_IMAGE = "ubuntu:22.04@sha256:" + "a" * 64
SRC_URL = "https://downloads.example.invalid/demo-src-1.0.0.tar.gz"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_tar_gz(files: dict[str, tuple[bytes, int]]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, (data, mode) in sorted(files.items()):
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            info.mode = mode
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _base_build_suite_doc(platform_override: dict[str, Any] | None = None) -> dict[str, Any]:
    plat: dict[str, Any] = {
        "source": "build",
        "src": {"url": SRC_URL, "sha256": "b" * 64, "file": "demo-src-1.0.0.tar.gz"},
        "image": PINNED_IMAGE,
        "recipe": "build/linux-64.sh",
        "patches": ["build/patches/01-fix.patch"],
    }
    if platform_override is not None:
        plat.update(platform_override)
    return {
        "pack_schema": 1,
        "id": "demo-suite",
        "version": "1.0.0",
        "pack_rev": 1,
        "license": {"spdx": "Apache-2.0", "redistributable": True},
        "platforms": {"linux-64": plat},
    }


def _write_build_fixture(tmp_path: Path, src_bytes: bytes) -> tuple[Path, Path]:
    packs_dir = tmp_path / "packs"
    suite_dir = packs_dir / "demo-suite" / "1.0.0"
    (suite_dir / "build" / "patches").mkdir(parents=True)
    (suite_dir / "build" / "linux-64.sh").write_text("#!/usr/bin/env bash\nset -euo pipefail\n", encoding="utf-8")
    (suite_dir / "build" / "patches" / "01-fix.patch").write_text("--- a/x\n+++ b/x\n", encoding="utf-8")
    doc = _base_build_suite_doc(
        {"src": {"url": SRC_URL, "sha256": _sha256(src_bytes), "file": "demo-src-1.0.0.tar.gz"}},
    )
    suite_yml = suite_dir / "suite.yml"
    suite_yml.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return packs_dir, suite_yml


class _NoopPixi:
    def pack(self, lock_file: Path, platform: str, dest_dir: Path) -> None:
        raise AssertionError("pixi backend must not run for source: build")


class _MapFetch:
    def __init__(self, responses: dict[str, bytes]) -> None:
        self.responses = responses
        self.calls: list[str] = []

    def download(self, url: str, dest_file: Path) -> None:
        self.calls.append(url)
        dest_file.parent.mkdir(parents=True, exist_ok=True)
        dest_file.write_bytes(self.responses[url])


def test_schema_accepts_valid_build_source() -> None:
    assert pack_schema.suite_problems(_base_build_suite_doc()) == []


@pytest.mark.parametrize(
    ("override", "expected_hint"),
    [
        ({"src": {"url": SRC_URL}}, "sha256"),
        ({"src": {"url": SRC_URL, "sha256": "not-a-sha"}}, "sha256"),
        ({"src": {"sha256": "b" * 64}}, "url"),
        ({"image": "ubuntu:22.04"}, "digest"),
        ({"image": "ubuntu:22.04@sha256:1234"}, "digest"),
        ({"recipe": "../outside.sh"}, "recipe"),
        ({"recipe": "/etc/passwd"}, "recipe"),
        ({"recipe": "build/../../escape.sh"}, "recipe"),
        ({"patches": ["../escape.patch"]}, "patches"),
        ({"patches": ["/abs/evil.patch"]}, "patches"),
    ],
)
def test_schema_rejects_invalid_build_source(override: dict[str, Any], expected_hint: str) -> None:
    problems = pack_schema.suite_problems(_base_build_suite_doc(override))
    assert problems, f"expected schema error for {override!r}"
    assert any(expected_hint in p.lower() for p in problems), (expected_hint, problems)


def test_checked_in_toppic_suite_declares_valid_linux_build_source() -> None:
    suite_dir = REPO / "packs" / "toppic-suite" / "1.8.1"
    doc = yaml.safe_load((suite_dir / "suite.yml").read_text(encoding="utf-8"))
    assert pack_schema.suite_problems(doc) == []

    linux = doc["platforms"]["linux-64"]
    assert linux["source"] == "build"
    assert isinstance(linux["src"], list) and len(linux["src"]) == 2
    by_file = {entry["file"]: entry for entry in linux["src"]}
    assert by_file["toppic-suite-v1.8.1.tar.gz"] == {
        "url": "https://github.com/toppic-suite/toppic-suite/archive/refs/tags/v1.8.1.tar.gz",
        "sha256": "c3e455dab6a25fe6a65a7a8cfa78a2cf432ced4077006d8a0d4003b2a9c96b0f",
        "file": "toppic-suite-v1.8.1.tar.gz",
    }
    assert by_file["xerces-c-3.2.5.tar.gz"] == {
        "url": "https://archive.apache.org/dist/xerces/c/3/sources/xerces-c-3.2.5.tar.gz",
        "sha256": "545cfcce6c4e755207bd1f27e319241e50e37c0c27250f11cda116018f1ef0f5",
        "file": "xerces-c-3.2.5.tar.gz",
    }
    assert linux["image"] == "build/Dockerfile"
    assert linux["recipe"] == "build/linux-64.sh"
    assert linux["patches"]

    dockerfile = suite_dir / linux["image"]
    assert dockerfile.is_file()
    df_text = dockerfile.read_text(encoding="utf-8")
    assert "FROM ubuntu:22.04@sha256:" in df_text
    for pkg in (
        "build-essential", "cmake", "clang-15", "patch", "patchelf", "gawk", "file",
        "libboost-chrono-dev", "libsqlite3-dev", "zlib1g-dev", "libbz2-dev",
    ):
        assert pkg in df_text

    recipe = suite_dir / linux["recipe"]
    assert recipe.is_file()
    syntax = subprocess.run(["bash", "-n", str(recipe)], check=False, capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr
    recipe_text = recipe.read_text(encoding="utf-8")
    assert "clang-15" in recipe_text
    assert "if [ -x /usr/bin/clang-15 ]" not in recipe_text
    assert "xerces-c-3.2.5" in recipe_text
    assert "-Dnetwork=OFF" in recipe_text
    assert "-Dtranscoder=gnuiconv" in recipe_text
    for cli in ("topfd", "toppic", "topindex", "topmg", "topdiff", "topdia"):
        assert cli in recipe_text
    assert "percolator" not in recipe_text.lower()

    for rel_patch in linux["patches"]:
        patch_path = suite_dir / rel_patch
        assert patch_path.is_file(), f"missing patch {patch_path}"
        assert "checkSpace" in patch_path.read_text(encoding="utf-8")


def test_plan_shows_build_action_for_toppic_suite() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "deploy.packer", "--platform", "linux-64", "--preinstall", "--plan"],
        cwd=REPO,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    by_id = {pkg["id"]: pkg for pkg in plan["packages"]}
    tp = by_id["toppic-suite"]
    assert tp["backend"] == "build"
    assert tp["action"] == "build"
    assert tp["filename"] == "toppic-suite@1.8.1-linux-64.tar.zst"
    assert tp["build"]["image"] == "build/Dockerfile"
    assert tp["build"]["dockerfile"] == "build/Dockerfile"
    assert len(tp["build"]["dockerfile_sha256"]) == 64
    assert tp["build"]["recipe"] == "build/linux-64.sh"
    src_by_file = {entry["file"]: entry for entry in tp["build"]["src"]}
    assert src_by_file["toppic-suite-v1.8.1.tar.gz"]["sha256"] == (
        "c3e455dab6a25fe6a65a7a8cfa78a2cf432ced4077006d8a0d4003b2a9c96b0f"
    )
    assert src_by_file["xerces-c-3.2.5.tar.gz"]["sha256"] == (
        "545cfcce6c4e755207bd1f27e319241e50e37c0c27250f11cda116018f1ef0f5"
    )


def _parse_volume_mounts(argv: list[str]) -> dict[str, tuple[str, str]]:
    mounts: dict[str, tuple[str, str]] = {}
    for idx, tok in enumerate(argv):
        if tok == "-v" and idx + 1 < len(argv):
            parts = argv[idx + 1].split(":")
            host = parts[0]
            container = parts[1]
            mode = parts[2] if len(parts) > 2 else "rw"
            mounts[container] = (host, mode)
    return mounts


def test_execute_build_invokes_offline_container_and_records_artifact_sha256(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    src_bytes = b"verified-toppic-source-archive"
    packs_dir, suite_yml = _write_build_fixture(tmp_path, src_bytes)
    suite_before = suite_yml.read_bytes()
    built_tarball = _make_tar_gz({"bin/demo": (b"#!/bin/sh\necho demo 1.0.0\n", 0o755)})
    built_sha = _sha256(built_tarball)

    invocations: list[list[str]] = []

    def fake_runner(argv: list[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
        invocations.append(list(argv))
        mounts = _parse_volume_mounts(argv)
        src_host, src_mode = mounts["/src"]
        patches_host, patches_mode = mounts["/patches"]
        _, recipe_mode = mounts["/recipe.sh"]
        out_host, out_mode = mounts["/out"]
        assert src_mode == "ro"
        assert patches_mode == "ro"
        assert recipe_mode == "ro"
        assert out_mode == "rw"
        assert (Path(src_host) / "demo-src-1.0.0.tar.gz").read_bytes() == src_bytes
        assert (Path(patches_host) / "01-fix.patch").is_file()
        (Path(out_host) / "demo-suite-1.0.0-linux-x86_64.tar.gz").write_bytes(built_tarball)
        return subprocess.CompletedProcess(argv, 0, stdout="build ok\n", stderr="")

    out_dir = tmp_path / "out"
    plan = plan_packs("linux-64", packs_dir=packs_dir, only="demo-suite@1.0.0", out_dir=out_dir)
    assert plan.packages[0].backend == "build"

    with caplog.at_level(logging.INFO, logger="deploy.packer"):
        result = execute_plan(
            plan,
            out_dir=out_dir,
            backends=PackerBackends(
                pixi=_NoopPixi(),
                fetch=_MapFetch({SRC_URL: src_bytes}),
                build=ContainerBuildBackend(runner=fake_runner, which=lambda _: "/usr/bin/docker"),
            ),
        )

    assert len(invocations) == 1
    cmd = invocations[0]
    assert cmd[:4] == ["/usr/bin/docker", "run", "--rm", "--network"]
    assert cmd[4] == "none"
    assert PINNED_IMAGE in cmd

    # Artifact sha256 recorded in build log and manifest, never written back to suite.yml.
    assert suite_yml.read_bytes() == suite_before
    assert built_sha in caplog.text
    pkg = result.manifest.packages[0]
    assert pkg.status == "packaged"
    assert pkg.backend == "build"
    assert pkg.sha256 is not None and len(pkg.sha256) == 64

    # Offline importer unpacks the built archive cleanly.
    state_dir = tmp_path / "state"
    imported = tool_supply.import_offline_packs(out_dir, state_dir=state_dir)
    assert len(imported["imported"]) == 1
    assert (state_dir / "tools" / "demo-suite" / "1.0.0" / "payload" / "bin" / "demo").is_file()


def test_execute_build_sha256_mismatch_never_runs_container(tmp_path: Path) -> None:
    src_bytes = b"expected-source-bytes"
    packs_dir, _ = _write_build_fixture(tmp_path, src_bytes)
    invocations: list[list[str]] = []

    def fake_runner(argv: list[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
        invocations.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    out_dir = tmp_path / "out"
    plan = plan_packs("linux-64", packs_dir=packs_dir, only="demo-suite@1.0.0", out_dir=out_dir)
    with pytest.raises(HashMismatchError, match="sha256"):
        execute_plan(
            plan,
            out_dir=out_dir,
            backends=PackerBackends(
                pixi=_NoopPixi(),
                fetch=_MapFetch({SRC_URL: b"tampered-source-bytes"}),
                build=ContainerBuildBackend(runner=fake_runner, which=lambda _: "/usr/bin/docker"),
            ),
        )
    assert invocations == []
    assert list(out_dir.iterdir()) == []


def test_execute_build_fails_closed_when_container_runtime_unavailable(tmp_path: Path) -> None:
    src_bytes = b"expected-source-bytes"
    packs_dir, _ = _write_build_fixture(tmp_path, src_bytes)
    invocations: list[list[str]] = []

    def fake_runner(argv: list[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
        invocations.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    out_dir = tmp_path / "out"
    plan = plan_packs("linux-64", packs_dir=packs_dir, only="demo-suite@1.0.0", out_dir=out_dir)
    with pytest.raises(BackendError, match="container runtime"):
        execute_plan(
            plan,
            out_dir=out_dir,
            backends=PackerBackends(
                pixi=_NoopPixi(),
                fetch=_MapFetch({SRC_URL: src_bytes}),
                build=ContainerBuildBackend(runner=fake_runner, which=lambda _: None),
            ),
        )
    assert invocations == []
    assert list(out_dir.iterdir()) == []


def test_plan_rejects_build_recipe_outside_suite_dir(tmp_path: Path) -> None:
    packs_dir = tmp_path / "packs"
    suite_dir = packs_dir / "demo-suite" / "1.0.0"
    suite_dir.mkdir(parents=True)
    doc = _base_build_suite_doc({"recipe": "../escape.sh", "patches": []})
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    with pytest.raises(PackerError):
        plan_packs("linux-64", packs_dir=packs_dir, only="demo-suite@1.0.0")


def test_schema_and_planner_validate_dockerfile_image_and_multi_src(tmp_path: Path) -> None:
    dep_url = "https://downloads.example.invalid/dep-3.2.5.tar.gz"
    valid_doc = _base_build_suite_doc({
        "image": "build/Dockerfile",
        "src": [
            {"url": SRC_URL, "sha256": "b" * 64, "file": "demo-src-1.0.0.tar.gz"},
            {"url": dep_url, "sha256": "c" * 64, "file": "dep-3.2.5.tar.gz"},
        ],
    })
    assert pack_schema.suite_problems(valid_doc) == []
    assert pack_schema.suite_problems(_base_build_suite_doc({"image": "../Dockerfile"}))
    assert pack_schema.suite_problems(_base_build_suite_doc({"src": []}))
    assert pack_schema.suite_problems(
        _base_build_suite_doc({"src": [{"url": SRC_URL, "sha256": "b" * 64}, {"url": dep_url}]}),
    )

    # Planner must reject a Dockerfile whose FROM does not pin a @sha256 digest.
    packs_dir = tmp_path / "packs"
    suite_dir = packs_dir / "demo-suite" / "1.0.0"
    (suite_dir / "build" / "patches").mkdir(parents=True)
    (suite_dir / "build" / "linux-64.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    (suite_dir / "build" / "patches" / "01-fix.patch").write_text("--- a/x\n+++ b/x\n", encoding="utf-8")
    (suite_dir / "build" / "Dockerfile").write_text("FROM ubuntu:22.04\n", encoding="utf-8")
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(valid_doc, sort_keys=False), encoding="utf-8")
    with pytest.raises(PackerError, match="sha256"):
        plan_packs("linux-64", packs_dir=packs_dir, only="demo-suite@1.0.0")


def _write_dockerfile_build_fixture(
    tmp_path: Path,
    src_bytes: bytes,
    dep_bytes: bytes,
    dep_url: str,
) -> tuple[Path, str]:
    packs_dir = tmp_path / "packs"
    suite_dir = packs_dir / "demo-suite" / "1.0.0"
    (suite_dir / "build" / "patches").mkdir(parents=True)
    (suite_dir / "build" / "linux-64.sh").write_text("#!/usr/bin/env bash\nset -euo pipefail\n", encoding="utf-8")
    (suite_dir / "build" / "patches" / "01-fix.patch").write_text("--- a/x\n+++ b/x\n", encoding="utf-8")
    dockerfile = suite_dir / "build" / "Dockerfile"
    dockerfile.write_text(f"FROM {PINNED_IMAGE}\nRUN true\n", encoding="utf-8")
    df_sha = _sha256(dockerfile.read_bytes())
    doc = _base_build_suite_doc({
        "image": "build/Dockerfile",
        "src": [
            {"url": SRC_URL, "sha256": _sha256(src_bytes), "file": "demo-src-1.0.0.tar.gz"},
            {"url": dep_url, "sha256": _sha256(dep_bytes), "file": "dep-3.2.5.tar.gz"},
        ],
    })
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return packs_dir, df_sha


def test_execute_dockerfile_build_order_and_multi_src_verification(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    dep_url = "https://downloads.example.invalid/dep-3.2.5.tar.gz"
    src_bytes, dep_bytes = b"primary-source-bytes", b"dependency-source-bytes"
    packs_dir, df_sha = _write_dockerfile_build_fixture(tmp_path, src_bytes, dep_bytes, dep_url)
    events: list[str] = []
    docker_cmds: list[list[str]] = []
    built_tarball = _make_tar_gz({"bin/demo": (b"#!/bin/sh\necho demo\n", 0o755)})

    class _TrackingFetch:
        def __init__(self, mapping: dict[str, bytes]) -> None:
            self._mapping = mapping

        def download(self, url: str, dest_file: Path) -> None:
            events.append(f"fetch:{dest_file.name}")
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            dest_file.write_bytes(self._mapping[url])

    def fake_runner(argv: list[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
        docker_cmds.append(list(argv))
        subcmd = argv[1]
        events.append(f"docker:{subcmd}")
        if subcmd == "build":
            assert "--network" not in argv
            Path(argv[argv.index("--iidfile") + 1]).write_text("sha256:" + "d" * 64 + "\n", encoding="utf-8")
            return subprocess.CompletedProcess(argv, 0, stdout="built\n", stderr="")
        mounts = _parse_volume_mounts(argv)
        src_host, src_mode = mounts["/src"]
        assert src_mode == "ro"
        assert (Path(src_host) / "demo-src-1.0.0.tar.gz").read_bytes() == src_bytes
        assert (Path(src_host) / "dep-3.2.5.tar.gz").read_bytes() == dep_bytes
        (Path(mounts["/out"][0]) / "demo-suite-1.0.0-linux-x86_64.tar.gz").write_bytes(built_tarball)
        return subprocess.CompletedProcess(argv, 0, stdout="ok\n", stderr="")

    out_dir = tmp_path / "out"
    plan = plan_packs("linux-64", packs_dir=packs_dir, only="demo-suite@1.0.0", out_dir=out_dir)
    with caplog.at_level(logging.INFO, logger="deploy.packer"):
        execute_plan(
            plan,
            out_dir=out_dir,
            backends=PackerBackends(
                pixi=_NoopPixi(),
                fetch=_TrackingFetch({SRC_URL: src_bytes, dep_url: dep_bytes}),
                build=ContainerBuildBackend(runner=fake_runner, which=lambda _: "/usr/bin/docker"),
            ),
        )

    assert events == ["docker:build", "fetch:demo-src-1.0.0.tar.gz", "fetch:dep-3.2.5.tar.gz", "docker:run"]
    assert f"msryzen-pack-build:sha256-{df_sha[:16]}" in docker_cmds[0]
    assert f"msryzen-pack-build:sha256-{df_sha[:16]}" in docker_cmds[1]
    assert docker_cmds[1][:5] == ["/usr/bin/docker", "run", "--rm", "--network", "none"]
    assert df_sha in caplog.text

    events.clear()
    bad_out = tmp_path / "out-bad"
    with pytest.raises(HashMismatchError, match="dep-3.2.5.tar.gz"):
        execute_plan(
            plan,
            out_dir=bad_out,
            backends=PackerBackends(
                pixi=_NoopPixi(),
                fetch=_TrackingFetch({SRC_URL: src_bytes, dep_url: b"tampered-dep"}),
                build=ContainerBuildBackend(runner=fake_runner, which=lambda _: "/usr/bin/docker"),
            ),
        )
    assert "docker:run" not in events
    assert list(bad_out.iterdir()) == []
