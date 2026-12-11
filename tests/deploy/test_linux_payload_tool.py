"""Unit tests for deploy/linux/payload_tool.py and build-core.sh pre-flight gates."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
DEPLOY_LINUX = REPO / "deploy" / "linux"


def _load_payload_tool():
    spec = importlib.util.spec_from_file_location("linux_payload_tool", DEPLOY_LINUX / "payload_tool.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sample_archives() -> dict[str, str]:
    return {
        "app.tar.gz": _sha(b"app"),
        "chatui.tar.gz": _sha(b"chatui"),
        "core.tar.gz": _sha(b"core"),
        "viewer-env.tar.gz": _sha(b"viewer-env"),
        "viewer.tar.gz": _sha(b"viewer"),
    }


def _sample_components(archives: dict[str, str]) -> dict[str, dict[str, object]]:
    targets = {
        "app": ("app.tar.gz", "app"),
        "chatui": ("chatui.tar.gz", "chatui"),
        "core": ("core.tar.gz", "core"),
        "viewer-env": ("viewer-env.tar.gz", "viewer-env"),
        "viewer": ("viewer.tar.gz", "viewer"),
    }
    return {
        name: {
            "archive": arc,
            "target_dir": target,
            "sha256": archives[arc],
            "compressed_bytes": 100,
            "unpacked_bytes": 300,
            "file_count": 5,
        }
        for name, (arc, target) in targets.items()
    }


def _write_dist_info(sp_dir: Path, name: str, version: str) -> None:
    d = sp_dir / f"{name.replace('-', '_')}-{version}.dist-info"
    d.mkdir(parents=True, exist_ok=True)
    (d / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n\n", encoding="utf-8")


def _write_conda_meta(env_dir: Path, fn: str, url: str, sha256: str) -> None:
    meta = env_dir / "conda-meta"
    meta.mkdir(parents=True, exist_ok=True)
    stem = fn.removesuffix(".conda").removesuffix(".tar.bz2")
    (meta / f"{stem}.json").write_text(
        json.dumps({"fn": fn, "url": url, "sha256": sha256}),
        encoding="utf-8",
    )


class TestDigestAndManifest:
    def test_digest_is_stable_across_dict_order_and_matches_canonical_formula(self) -> None:
        pt = _load_payload_tool()
        archives = _sample_archives()
        reversed_archives = dict(reversed(list(archives.items())))

        short_a, full_a = pt.compute_payload_digest(archives)
        short_b, full_b = pt.compute_payload_digest(reversed_archives)

        assert short_a == short_b
        assert full_a == full_b
        assert len(short_a) == 12
        assert full_a.startswith(short_a)

        canonical = "".join(f"{archives[name]}  {name}\n" for name in sorted(archives))
        assert full_a == hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def test_digest_changes_when_any_archive_changes(self) -> None:
        pt = _load_payload_tool()
        archives = _sample_archives()
        short_before, _ = pt.compute_payload_digest(archives)

        mutated = {**archives, "core.tar.gz": _sha(b"core-v2")}
        short_after, _ = pt.compute_payload_digest(mutated)
        assert short_before != short_after

    def test_digest_rejects_missing_archive_or_bad_hash(self) -> None:
        pt = _load_payload_tool()
        incomplete = _sample_archives()
        del incomplete["viewer.tar.gz"]
        with pytest.raises(pt.PayloadError, match="payload archives must be exactly"):
            pt.compute_payload_digest(incomplete)

        bad_hash = {**_sample_archives(), "app.tar.gz": "not-a-sha"}
        with pytest.raises(pt.PayloadError, match="invalid sha256"):
            pt.compute_payload_digest(bad_hash)

    def test_bundle_manifest_shape_and_l4_placeholder(self) -> None:
        pt = _load_payload_tool()
        archives = _sample_archives()
        manifest = pt.build_bundle_manifest(
            version="0.2.0-beta.1",
            source_commit="a" * 40,
            components=_sample_components(archives),
            relocated_excluded=12,
            built_at="2026-12-02T12:00:00Z",
        )

        short_digest, full_digest = pt.compute_payload_digest(archives)
        assert manifest["schema"] == 1
        assert manifest["bundle_version"] == "0.2.0-beta.1"
        assert manifest["runtime_id"] == f"runtime-0.2.0-beta.1-{short_digest}"
        assert manifest["digest"] == short_digest
        assert manifest["digest_sha256"] == full_digest
        assert manifest["source_commit"] == "a" * 40
        assert manifest["platform"] == "linux-x86_64"
        assert manifest["tool_versions"] == {}
        assert "tools" not in manifest
        assert manifest["files_sha256"] == "files.sha256"
        assert manifest["relocated_files_excluded"] == 12
        assert sorted(manifest["components"]) == ["app", "chatui", "core", "viewer", "viewer-env"]


class TestFilesSha256AndRelocation:
    def test_verify_files_passes_then_catches_modified_and_missing_file(self, tmp_path: Path) -> None:
        pt = _load_payload_tool()
        runtime = tmp_path / "msryzen \u6d4b\u8bd5"
        (runtime / "app").mkdir(parents=True)
        (runtime / "viewer").mkdir(parents=True)
        (runtime / "app" / "VERSION").write_text("0.2.0-beta.1+abcdef123456\n", encoding="utf-8")
        (runtime / "viewer" / "schema.sql").write_text("CREATE TABLE t(id int);\n", encoding="utf-8")
        (runtime / "app" / "link").symlink_to("VERSION")

        manifest = runtime / "files.sha256"
        count = pt.write_files_sha256(runtime, manifest)
        assert count == 2
        assert "app/link" not in manifest.read_text(encoding="utf-8")

        ok_res = pt.verify_files_sha256(runtime)
        assert ok_res.ok
        assert ok_res.ok_count == 2
        assert pt.main(["verify-files", str(runtime)]) == 0

        # T-5: modifying one byte must make verification fail.
        (runtime / "app" / "VERSION").write_text("0.2.0-beta.1+tampered0000\n", encoding="utf-8")
        bad_mod = pt.verify_files_sha256(runtime)
        assert not bad_mod.ok
        assert bad_mod.changed == ("app/VERSION",)
        assert pt.main(["verify-files", str(runtime)]) == 1

        # T-5: deleting a file must make verification fail.
        (runtime / "viewer" / "schema.sql").unlink()
        bad_miss = pt.verify_files_sha256(runtime)
        assert not bad_miss.ok
        assert bad_miss.missing == ("viewer/schema.sql",)

    def test_relocated_files_detection_keeps_files_sha256_valid_after_conda_unpack(self, tmp_path: Path) -> None:
        pt = _load_payload_tool()
        runtime = tmp_path / "runtime"
        placeholder = "/work/envs/core"
        (runtime / "core" / "bin").mkdir(parents=True)
        (runtime / "core" / "lib").mkdir(parents=True)

        rewritten = runtime / "core" / "bin" / "pip"
        untouched = runtime / "core" / "lib" / "mod.py"
        pyc = runtime / "core" / "lib" / "__pycache__" / "mod.cpython-312.pyc"
        pyc.parent.mkdir(parents=True)
        rewritten.write_text(f"#!{placeholder}/bin/python\nprint('pip')\n", encoding="utf-8")
        untouched.write_text("VALUE = 42\n", encoding="utf-8")
        pyc.write_bytes(b"initial-pyc")

        unpack_script = runtime / "core" / "bin" / "conda-unpack"
        unpack_script.write_text(
            f"_prefix_records = [\n"
            f"    ('bin/pip', {placeholder!r}, 'text'),\n"
            f"    ('lib/mod.py', {placeholder!r}, 'text'),\n"
            f"]\n",
            encoding="utf-8",
        )

        relocated = pt.find_relocated_files(runtime)
        assert relocated == {"core/bin/pip"}

        manifest = runtime / "files.sha256"
        pt.write_files_sha256(runtime, manifest, exclude=relocated)
        assert pt.verify_files_sha256(runtime).ok

        # Simulate conda-unpack rewriting placeholder and CPython rewriting a .pyc on startup.
        rewritten.write_text("#!/home/user/\u6d4b\u8bd5 dir/core/bin/python\nprint('pip')\n", encoding="utf-8")
        pyc.write_bytes(b"rewritten-pyc")
        assert "mod.cpython-312.pyc" not in manifest.read_text(encoding="utf-8")
        assert pt.verify_files_sha256(runtime).ok

        # Tampering with an untouched file must still fail verification.
        untouched.write_text("VALUE = 99\n", encoding="utf-8")
        res = pt.verify_files_sha256(runtime)
        assert not res.ok
        assert res.changed == ("core/lib/mod.py",)

    def test_verify_files_rejects_traversal_path_in_manifest(self, tmp_path: Path) -> None:
        pt = _load_payload_tool()
        runtime = tmp_path / "runtime"
        runtime.mkdir()
        (runtime / "files.sha256").write_text(f"{'0' * 64}  ../escape.txt\n", encoding="utf-8")
        with pytest.raises(pt.PayloadError, match="unsafe path"):
            pt.verify_files_sha256(runtime)


class TestCondaAndPipLockDrift:
    def test_format_and_verify_conda_lock_catches_drift(self, tmp_path: Path) -> None:
        pt = _load_payload_tool()
        sha_a = _sha(b"pkg-a")
        sha_b = _sha(b"pkg-b")
        url_a = "https://conda.anaconda.org/conda-forge/linux-64/pkg-a-1.0-0.conda"
        url_b = "https://conda.anaconda.org/conda-forge/noarch/pkg-b-2.0-0.conda"
        dry_run = {
            "actions": {
                "LINK": [
                    {"fn": "pkg-a-1.0-0.conda", "url": url_a, "sha256": sha_a, "subdir": "linux-64"},
                    {"fn": "pkg-b-2.0-0.conda", "url": url_b, "sha256": sha_b, "subdir": "noarch"},
                ]
            }
        }
        lock_text = pt.format_conda_lock(
            dry_run, spec_name="core.spec.yml", spec_sha256="1" * 64, generator="mm 2.10.0"
        )
        lock_path = tmp_path / "core.lock"
        lock_path.write_text(lock_text, encoding="utf-8")

        env_dir = tmp_path / "env"
        _write_conda_meta(env_dir, "pkg-a-1.0-0.conda", url_a, sha_a)
        _write_conda_meta(env_dir, "pkg-b-2.0-0.conda", url_b, sha_b)
        assert len(pt.verify_conda_env(env_dir, lock_path)) == 2

        # T-5 attack: extra package in env not present in lock must fail.
        _write_conda_meta(
            env_dir,
            "rogue-9.9-0.conda",
            "https://conda.anaconda.org/conda-forge/linux-64/rogue-9.9-0.conda",
            _sha(b"rogue"),
        )
        with pytest.raises(pt.PayloadError, match="unexpected package not in lock: rogue-9.9-0.conda"):
            pt.verify_conda_env(env_dir, lock_path)

    def test_parse_conda_lock_rejects_missing_sha256(self) -> None:
        pt = _load_payload_tool()
        bad = "@EXPLICIT\nhttps://conda.anaconda.org/conda-forge/linux-64/pkg-1.0-0.conda\n"
        with pytest.raises(pt.PayloadError, match="missing #sha256"):
            pt.parse_conda_lock(bad)

    def test_verify_pip_lock_enforces_hashes_markers_drift_and_host_isolation(self, tmp_path: Path) -> None:
        pt = _load_payload_tool()
        h = "a" * 64
        reqs = tmp_path / "requirements.lock"
        reqs.write_text(
            f"# header\n"
            f"FastAPI==0.141.1 \\\n"
            f"    --hash=sha256:{h}\n"
            f"colorama==0.4.6 ; sys_platform == 'win32' --hash=sha256:{h}\n"
            f"uvloop==0.22.1 ; sys_platform != 'win32' --hash=sha256:{h}\n",
            encoding="utf-8",
        )
        env_dir = tmp_path / "core"
        # Conda python packages may also create a sibling lib/python3.1/site-packages stub.
        (env_dir / "lib" / "python3.1" / "site-packages").mkdir(parents=True)
        sp = env_dir / "lib" / "python3.12" / "site-packages"
        _write_dist_info(sp, "pip", "25.0")
        base_dists = pt.snapshot_site_packages(env_dir)
        _write_dist_info(sp, "fastapi", "0.141.1")
        _write_dist_info(sp, "uvloop", "0.22.1")

        installed = pt.verify_pip_env(env_dir, reqs, base_dists)
        assert installed["fastapi"] == "0.141.1"
        assert installed["uvloop"] == "0.22.1"

        # T-5 attack: extra package in site-packages not in lock must fail.
        _write_dist_info(sp, "leaked-host-pkg", "1.0.0")
        with pytest.raises(pt.PayloadError, match="unexpected pip package not in lock: leaked-host-pkg==1.0.0"):
            pt.verify_pip_env(env_dir, reqs, base_dists)

        # Clean up extra dist, then test .pth pointing outside env (host leak).
        shutil.rmtree(sp / "leaked_host_pkg-1.0.0.dist-info")
        (sp / "leak.pth").write_text("/home/builder/.local/lib/python3.12/site-packages\n", encoding="utf-8")
        with pytest.raises(pt.PayloadError, match="points outside env"):
            pt.verify_pip_env(env_dir, reqs, base_dists)

    def test_parse_requirements_lock_rejects_unhashed_entry(self) -> None:
        pt = _load_payload_tool()
        with pytest.raises(pt.PayloadError, match="missing --hash=sha256"):
            pt.parse_requirements_lock("requests==2.32.3\n")


class TestBuildPreflightAttacks:
    def test_verify_viewer_source_valid_and_missing(self, tmp_path: Path) -> None:
        pt = _load_payload_tool()
        src = tmp_path / "viewer"
        subdirs = ("back/app", "back/vendor", "back/third_party", "back/migrations", "front/dist", "\u6570\u636e\u5e93")
        for rel in subdirs:
            (src / rel).mkdir(parents=True)
        (src / "back/pyproject.toml").write_text("[project]\nname='v'\n", encoding="utf-8")
        (src / "back/uv.lock").write_text("version = 1\n", encoding="utf-8")
        (src / "front/dist/index.html").write_text("<html></html>\n", encoding="utf-8")
        schema = src / "\u6570\u636e\u5e93" / "\u5b8c\u6574\u7a7a\u5e93\u7ed3\u6784.sql"
        schema.write_text("-- schema\n", encoding="utf-8")

        assert pt.verify_viewer_source(src) == schema

        schema.unlink()
        with pytest.raises(pt.PayloadError, match="missing required items"):
            pt.verify_viewer_source(src)

        with pytest.raises(pt.PayloadError, match="does not exist"):
            pt.verify_viewer_source(tmp_path / "nonexistent")

    @pytest.mark.skipif(shutil.which("git") is None, reason="needs the git binary")
    def test_build_core_refuses_dirty_git_tree_and_missing_viewer(self, tmp_path: Path) -> None:
        fake_repo = tmp_path / "repo"
        (fake_repo / "deploy" / "linux").mkdir(parents=True)
        shutil.copy2(DEPLOY_LINUX / "build-core.sh", fake_repo / "deploy" / "linux" / "build-core.sh")
        for lock_name in ("core.lock", "viewer.lock", "build-tools.lock"):
            (fake_repo / "deploy" / "linux" / lock_name).write_text("@EXPLICIT\n", encoding="utf-8")
        (fake_repo / "requirements.lock").write_text("", encoding="utf-8")

        subprocess.run(["git", "init", "-q"], cwd=fake_repo, check=True)
        subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=fake_repo, check=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=fake_repo, check=True)
        subprocess.run(["git", "add", "."], cwd=fake_repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=fake_repo, check=True)

        # Attack 2: dirty working tree must be refused before launching docker.
        (fake_repo / "untracked.txt").write_text("dirty\n", encoding="utf-8")
        dirty_run = subprocess.run(
            ["bash", str(fake_repo / "deploy/linux/build-core.sh")],
            cwd=fake_repo,
            capture_output=True,
            text=True,
            check=False,
        )
        assert dirty_run.returncode != 0
        assert "dirty" in dirty_run.stderr.lower()

        # Attack 3: clean tree with missing VIEWER_SRC must fail before launching docker.
        (fake_repo / "untracked.txt").unlink()
        missing_viewer = subprocess.run(
            ["bash", str(fake_repo / "deploy/linux/build-core.sh")],
            cwd=fake_repo,
            env={"PATH": "/usr/bin:/bin", "VIEWER_SRC": str(tmp_path / "no-such-viewer")},
            capture_output=True,
            text=True,
            check=False,
        )
        assert missing_viewer.returncode != 0
        assert "viewer source not found" in missing_viewer.stderr.lower()

        unset_viewer = subprocess.run(
            ["bash", str(fake_repo / "deploy/linux/build-core.sh")],
            cwd=fake_repo,
            env={"PATH": "/usr/bin:/bin"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert unset_viewer.returncode != 0
        assert "viewer_src must be set" in unset_viewer.stderr.lower()

    def test_committed_linux_conda_locks_are_valid_explicit_sha256(self) -> None:
        pt = _load_payload_tool()
        for lock_name in ("core.lock", "viewer.lock", "build-tools.lock"):
            entries = pt.parse_conda_lock((DEPLOY_LINUX / lock_name).read_text(encoding="utf-8"))
            assert len(entries) >= 10
            assert all(len(e.sha256) == 64 for e in entries)


def test_linux_app_stage_archives_runtime_data_dirs() -> None:
    """inner-build.sh must archive packs/ alongside topdown_agent/ and templates/ so TYPES_PATH resolves."""
    from topdown_agent.service import artifact_types

    script = (DEPLOY_LINUX / "inner-build.sh").read_text(encoding="utf-8")
    archive_lines = [
        line for line in script.splitlines()
        if "git_repo archive HEAD " in line and "studio_entry.py" in line
    ]
    assert len(archive_lines) == 1
    tokens = archive_lines[0].split("git_repo archive HEAD", 1)[1].replace("\\", " ").split("|")[0].split()
    assert {"topdown_agent", "templates", "packs"} <= set(tokens)
    rel = artifact_types.TYPES_PATH.relative_to(REPO)
    assert rel.parts[0] in tokens
    assert (REPO / rel).is_file()

