"""Tests for the cross-platform offline tool-pack packer (deploy.packer)."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest
import yaml
import zstandard

from deploy.packer import (
    HashMismatchError,
    OverwriteConflictError,
    PackerBackends,
    PackerError,
    execute_plan,
    main,
    plan_packs,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_suite(
    packs_dir: Path,
    *,
    dir_suite: str | None = None,
    dir_version: str | None = None,
    suite_id: str,
    version: str,
    pack_rev: int = 1,
    platforms: dict[str, Any],
    unsupported: dict[str, str] | None = None,
    acquire: dict[str, Any] | None = None,
    redistributable: bool = True,
) -> Path:
    suite_dir = packs_dir / (dir_suite or suite_id) / (dir_version or version)
    suite_dir.mkdir(parents=True, exist_ok=True)
    doc: dict[str, Any] = {
        "pack_schema": 1,
        "id": suite_id,
        "version": version,
        "pack_rev": pack_rev,
        "license": {"spdx": "MIT", "redistributable": redistributable},
        "platforms": platforms,
    }
    if unsupported is not None:
        doc["unsupported"] = unsupported
    if acquire is not None:
        doc["acquire"] = acquire
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return suite_dir


def _extract_tar_zst(archive_path: Path) -> dict[str, bytes]:
    members: dict[str, bytes] = {}
    dctx = zstandard.ZstdDecompressor()
    with (
        archive_path.open("rb") as raw_fh,
        dctx.stream_reader(raw_fh) as zstd_fh,
        tarfile.open(fileobj=zstd_fh, mode="r|") as tf,
    ):
        for member in tf:
            assert not member.name.startswith("/")
            assert ".." not in member.name.split("/")
            assert not member.issym() and not member.islnk()
            if member.isfile():
                fh = tf.extractfile(member)
                assert fh is not None
                members[member.name] = fh.read()
    return members


class _FakePixiBackend:
    def __init__(self, payload: bytes = b"fake-pixi-pack-archive") -> None:
        self.payload = payload
        self.calls: list[tuple[Path, str]] = []

    def pack(self, lock_file: Path, platform: str, dest_dir: Path) -> None:
        self.calls.append((lock_file, platform))
        dest_dir.mkdir(parents=True, exist_ok=True)
        (dest_dir / "environment.tar").write_bytes(self.payload)
        (dest_dir / "pixi-pack.json").write_text(
            json.dumps({"platform": platform, "lock": lock_file.name}, sort_keys=True),
            encoding="utf-8",
        )


class _FakeFetchBackend:
    def __init__(self, responses: dict[str, bytes]) -> None:
        self.responses = dict(responses)
        self.calls: list[str] = []

    def download(self, url: str, dest_file: Path) -> None:
        self.calls.append(url)
        dest_file.parent.mkdir(parents=True, exist_ok=True)
        dest_file.write_bytes(self.responses[url])


def _build_fixture_packs(tmp_path: Path) -> tuple[Path, dict[str, bytes]]:
    packs_dir = tmp_path / "packs"
    fetch_bytes = b"verified-fetch-binary-payload"
    fetch_sha = _sha256_bytes(fetch_bytes)
    fetch_url = "https://downloads.example.invalid/alpha-1.2.0-linux.tar.gz"
    manual_sha = _sha256_bytes(b"manual-installer")

    alpha_dir = _write_suite(
        packs_dir,
        suite_id="alpha-tool",
        version="1.2.0",
        pack_rev=2,
        platforms={
            "linux-64": {
                "source": "fetch",
                "url": fetch_url,
                "file": "alpha-1.2.0-linux.tar.gz",
                "sha256": fetch_sha,
            },
            "win-64": {
                "source": "manual",
                "file": "alpha-1.2.0-win64.zip",
                "sha256": manual_sha,
            },
        },
    )
    assert alpha_dir.is_dir()

    beta_dir = _write_suite(
        packs_dir,
        suite_id="beta-env",
        version="2.0.1",
        pack_rev=1,
        platforms={"linux-64": {"source": "pixi"}},
        unsupported={"win-64": "Linux-only native binaries"},
    )
    lock_path = beta_dir / "env" / "linux-64" / "pixi.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text("version: 6\n", encoding="utf-8")

    _write_suite(
        packs_dir,
        suite_id="gamma-manual",
        version="3.0.0",
        platforms={
            "linux-64": {"source": "manual"},
            "win-64": {"source": "link"},
        },
        acquire={
            "file": "gamma-3.0.0.zip",
            "sha256": manual_sha,
            "url": "https://vendor.example.invalid/gamma",
        },
        redistributable=False,
    )

    _write_suite(
        packs_dir,
        suite_id="delta-link",
        version="4.1.0",
        platforms={
            "linux-64": {"source": "link", "runtime": "wine", "target": "win-64", "wine": ">=9"},
            "win-64": {"source": "link"},
        },
    )

    return packs_dir, {fetch_url: fetch_bytes}


def test_plan_mode_outputs_json_without_calling_backends_or_writing_out(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    packs_dir, responses = _build_fixture_packs(tmp_path)
    out_dir = tmp_path / "out"
    pixi_be = _FakePixiBackend()
    fetch_be = _FakeFetchBackend(responses)

    rc = main(
        ["--platform", "linux-64", "--packs-dir", str(packs_dir), "--out", str(out_dir)],
        backends=PackerBackends(pixi=pixi_be, fetch=fetch_be),
    )
    assert rc == 0
    assert pixi_be.calls == []
    assert fetch_be.calls == []
    assert not out_dir.exists()

    doc = json.loads(capsys.readouterr().out)
    assert doc["mode"] == "plan"
    assert doc["platform"] == "linux-64"
    by_id = {pkg["id"]: pkg for pkg in doc["packages"]}
    assert set(by_id) == {"alpha-tool", "beta-env", "gamma-manual", "delta-link"}
    assert by_id["alpha-tool"]["backend"] == "fetch"
    assert by_id["alpha-tool"]["filename"] == "alpha-tool@1.2.0-linux-64.tar.zst"
    assert by_id["beta-env"]["backend"] == "pixi"
    assert by_id["beta-env"]["filename"] == "beta-env@2.0.1-linux-64.tar.zst"
    assert by_id["gamma-manual"]["backend"] == "manual"
    assert by_id["gamma-manual"]["filename"] is None
    assert by_id["gamma-manual"]["manual"]["file"] == "gamma-3.0.0.zip"
    assert by_id["delta-link"]["backend"] == "link"
    assert by_id["delta-link"]["filename"] is None


def test_plan_mode_skips_unsupported_with_reason_and_supports_only_filter(tmp_path: Path) -> None:
    packs_dir, _ = _build_fixture_packs(tmp_path)

    win_plan = plan_packs("win-64", packs_dir=packs_dir)
    assert [s.suite_id for s in win_plan.skipped] == ["beta-env"]
    assert win_plan.skipped[0].reason == "Linux-only native binaries"

    subset = plan_packs("win-64", packs_dir=packs_dir, only=("alpha-tool@1.2.0", "beta-env@2.0.1"))
    assert [p.suite_id for p in subset.packages] == ["alpha-tool"]
    assert [s.suite_id for s in subset.skipped] == ["beta-env"]


def test_execute_builds_archives_manifest_and_sha256sums(tmp_path: Path) -> None:
    packs_dir, responses = _build_fixture_packs(tmp_path)
    out_dir = tmp_path / "dist"
    pixi_be = _FakePixiBackend()
    fetch_be = _FakeFetchBackend(responses)

    plan = plan_packs("linux-64", packs_dir=packs_dir, out_dir=out_dir)
    result = execute_plan(plan, out_dir=out_dir, backends=PackerBackends(pixi=pixi_be, fetch=fetch_be))

    assert len(pixi_be.calls) == 1
    assert len(fetch_be.calls) == 1
    assert result.manifest_path == out_dir / "manifest-linux-64.json"
    assert result.checksums_path == out_dir / "sha256SUMS-linux-64"

    alpha_arc = out_dir / "alpha-tool@1.2.0-linux-64.tar.zst"
    beta_arc = out_dir / "beta-env@2.0.1-linux-64.tar.zst"
    assert alpha_arc.is_file()
    assert beta_arc.is_file()
    assert not (out_dir / "gamma-manual@3.0.0-linux-64.tar.zst").exists()
    assert not (out_dir / "delta-link@4.1.0-linux-64.tar.zst").exists()

    alpha_members = _extract_tar_zst(alpha_arc)
    assert "alpha-tool/1.2.0/env/alpha-1.2.0-linux.tar.gz" in alpha_members
    assert alpha_members["alpha-tool/1.2.0/env/alpha-1.2.0-linux.tar.gz"] == next(iter(responses.values()))
    assert "alpha-tool/1.2.0/suite.yml" in alpha_members
    alpha_meta = json.loads(alpha_members["alpha-tool/1.2.0/pack-manifest.json"].decode("utf-8"))
    assert alpha_meta["id"] == "alpha-tool"
    assert alpha_meta["version"] == "1.2.0"
    assert alpha_meta["pack_rev"] == 2
    assert alpha_meta["platform"] == "linux-64"
    assert alpha_meta["backend"] == "fetch"

    beta_members = _extract_tar_zst(beta_arc)
    assert "beta-env/2.0.1/env/environment.tar" in beta_members
    assert "beta-env/2.0.1/env/pixi-pack.json" in beta_members
    assert "beta-env/2.0.1/suite.yml" in beta_members
    assert "beta-env/2.0.1/pack-manifest.json" in beta_members

    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["platform"] == "linux-64"
    pkgs = {p["id"]: p for p in manifest["packages"]}
    assert pkgs["alpha-tool"]["sha256"] == _sha256_file(alpha_arc)
    assert pkgs["alpha-tool"]["size"] == alpha_arc.stat().st_size
    assert pkgs["alpha-tool"]["pack_rev"] == 2
    assert pkgs["beta-env"]["sha256"] == _sha256_file(beta_arc)
    assert pkgs["beta-env"]["size"] == beta_arc.stat().st_size
    assert pkgs["gamma-manual"]["filename"] is None
    assert pkgs["gamma-manual"]["manual"]["file"] == "gamma-3.0.0.zip"
    assert pkgs["gamma-manual"]["manual"]["sha256"] == _sha256_bytes(b"manual-installer")
    assert pkgs["delta-link"]["filename"] is None
    assert pkgs["delta-link"]["backend"] == "link"

    sums_lines = [line for line in result.checksums_path.read_text(encoding="utf-8").splitlines() if line]
    recorded = {line.split("  ", 1)[1]: line.split("  ", 1)[0] for line in sums_lines}
    assert set(recorded) == {alpha_arc.name, beta_arc.name, result.manifest_path.name}
    for fname, digest in recorded.items():
        assert _sha256_file(out_dir / fname) == digest

    # Re-running with identical inputs is deterministic and idempotent.
    execute_plan(
        plan,
        out_dir=out_dir,
        backends=PackerBackends(pixi=_FakePixiBackend(), fetch=_FakeFetchBackend(responses)),
    )


def test_fetch_ref_yaml_supported(tmp_path: Path) -> None:
    packs_dir = tmp_path / "packs"
    payload = b"ref-based-fetch-content"
    url = "https://downloads.example.invalid/ref-tool.zip"
    suite_dir = _write_suite(
        packs_dir,
        suite_id="ref-tool",
        version="0.9.0",
        platforms={"linux-64": {"source": "fetch", "ref": "env/linux-64/fetch.yaml"}},
    )
    ref_file = suite_dir / "env" / "linux-64" / "fetch.yaml"
    ref_file.parent.mkdir(parents=True, exist_ok=True)
    ref_file.write_text(
        yaml.safe_dump({"url": url, "sha256": _sha256_bytes(payload), "file": "ref-tool.zip"}),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    plan = plan_packs("linux-64", packs_dir=packs_dir, out_dir=out_dir)
    execute_plan(
        plan,
        out_dir=out_dir,
        backends=PackerBackends(pixi=_FakePixiBackend(), fetch=_FakeFetchBackend({url: payload})),
    )
    members = _extract_tar_zst(out_dir / "ref-tool@0.9.0-linux-64.tar.zst")
    assert members["ref-tool/0.9.0/env/ref-tool.zip"] == payload


def test_fetch_missing_sha256_rejected(tmp_path: Path) -> None:
    packs_dir = tmp_path / "packs"
    _write_suite(
        packs_dir,
        suite_id="no-hash",
        version="1.0.0",
        platforms={"linux-64": {"source": "fetch", "url": "https://downloads.example.invalid/a.zip"}},
    )
    with pytest.raises(PackerError, match="sha256"):
        plan_packs("linux-64", packs_dir=packs_dir)


def test_fetch_sha256_mismatch_fails_without_leaving_partial_outputs(tmp_path: Path) -> None:
    packs_dir, _ = _build_fixture_packs(tmp_path)
    out_dir = tmp_path / "out"
    bad_responses = {"https://downloads.example.invalid/alpha-1.2.0-linux.tar.gz": b"corrupted-bytes"}

    plan = plan_packs("linux-64", packs_dir=packs_dir, only=("alpha-tool@1.2.0",), out_dir=out_dir)
    with pytest.raises(HashMismatchError, match="sha256"):
        execute_plan(
            plan,
            out_dir=out_dir,
            backends=PackerBackends(pixi=_FakePixiBackend(), fetch=_FakeFetchBackend(bad_responses)),
        )

    assert list(out_dir.iterdir()) == []


@pytest.mark.parametrize(
    ("suite_id", "version"),
    [
        ("../evil", "1.0.0"),
        ("a/b", "1.0.0"),
        ("ok-suite", "../escape"),
        ("ok-suite", "1.0/2.0"),
        ("ok-suite", r"1.0\2.0"),
        ("ok-suite", "1..2"),
    ],
)
def test_unsafe_id_or_version_in_suite_rejected(tmp_path: Path, suite_id: str, version: str) -> None:
    packs_dir = tmp_path / "packs"
    _write_suite(
        packs_dir,
        dir_suite="ok-suite",
        dir_version="1.0.0",
        suite_id=suite_id,
        version=version,
        platforms={"linux-64": {"source": "link"}},
    )
    with pytest.raises(PackerError):
        plan_packs("linux-64", packs_dir=packs_dir)


@pytest.mark.parametrize("bad_only", ["../evil@1.0.0", "a/b@1.0.0", "ok@1.0/2", "ok@..", "missing-at"])
def test_unsafe_only_selector_rejected(tmp_path: Path, bad_only: str) -> None:
    packs_dir, _ = _build_fixture_packs(tmp_path)
    with pytest.raises(PackerError):
        plan_packs("linux-64", packs_dir=packs_dir, only=(bad_only,))


def test_duplicate_suite_id_version_rejected(tmp_path: Path) -> None:
    packs_dir = tmp_path / "packs"
    _write_suite(
        packs_dir,
        dir_suite="dup-suite",
        dir_version="1.0.0",
        suite_id="dup-suite",
        version="1.0.0",
        platforms={"linux-64": {"source": "link"}},
    )
    _write_suite(
        packs_dir,
        dir_suite="dup-suite-copy",
        dir_version="1.0.0",
        suite_id="dup-suite",
        version="1.0.0",
        platforms={"linux-64": {"source": "link"}},
    )
    with pytest.raises(PackerError, match="duplicate"):
        plan_packs("linux-64", packs_dir=packs_dir)


def test_duplicate_only_entry_rejected(tmp_path: Path) -> None:
    packs_dir, _ = _build_fixture_packs(tmp_path)
    with pytest.raises(PackerError, match="duplicate"):
        plan_packs("linux-64", packs_dir=packs_dir, only=("alpha-tool@1.2.0", "alpha-tool@1.2.0"))


def test_refuses_overwrite_when_existing_file_hash_differs(tmp_path: Path) -> None:
    packs_dir, responses = _build_fixture_packs(tmp_path)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    existing = out_dir / "alpha-tool@1.2.0-linux-64.tar.zst"
    original_bytes = b"pre-existing-different-archive"
    existing.write_bytes(original_bytes)

    plan = plan_packs("linux-64", packs_dir=packs_dir, only=("alpha-tool@1.2.0",), out_dir=out_dir)
    with pytest.raises(OverwriteConflictError, match="overwrite"):
        execute_plan(
            plan,
            out_dir=out_dir,
            backends=PackerBackends(pixi=_FakePixiBackend(), fetch=_FakeFetchBackend(responses)),
        )

    assert existing.read_bytes() == original_bytes
    assert not (out_dir / "manifest-linux-64.json").exists()
    assert not list(out_dir.glob("sha256SUMS*"))


def test_ref_path_traversal_rejected(tmp_path: Path) -> None:
    packs_dir = tmp_path / "packs"
    _write_suite(
        packs_dir,
        suite_id="escape-ref",
        version="1.0.0",
        platforms={"linux-64": {"source": "pixi", "ref": "../../outside.lock"}},
    )
    with pytest.raises(PackerError, match="ref|escape|relative|path"):
        plan_packs("linux-64", packs_dir=packs_dir)


def test_cli_module_plan_against_repo_packs_win64_base_subset() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "deploy.packer",
            "--platform",
            "win-64",
            "--only",
            "toppic-suite@1.8.1,sage@0.14.7",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    assert plan["mode"] == "plan"
    assert plan["platform"] == "win-64"
    by_id = {pkg["id"]: pkg for pkg in plan["packages"]}
    assert set(by_id) == {"toppic-suite", "sage"}
    assert by_id["sage"]["backend"] == "fetch"
    assert by_id["sage"]["filename"] == "sage@0.14.7-win-64.tar.zst"
    assert by_id["toppic-suite"]["backend"] == "manual"
    assert by_id["toppic-suite"]["manual"]["file"] == "toppic-windows-1.8.1.zip"
    assert len(by_id["toppic-suite"]["manual"]["sha256"]) == 64


def test_cli_execute_requires_out_dir(tmp_path: Path) -> None:
    packs_dir, _ = _build_fixture_packs(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(["--platform", "linux-64", "--packs-dir", str(packs_dir), "--execute"])
    assert exc.value.code != 0


def test_platform_in_both_platforms_and_unsupported_rejected(tmp_path: Path) -> None:
    packs_dir = tmp_path / "packs"
    _write_suite(
        packs_dir,
        suite_id="conflict-plat",
        version="1.0.0",
        platforms={"linux-64": {"source": "link"}},
        unsupported={"linux-64": "contradiction"},
    )
    with pytest.raises(PackerError, match="both platforms and unsupported"):
        plan_packs("linux-64", packs_dir=packs_dir)


def test_multi_package_failure_leaves_zero_partial_outputs(tmp_path: Path) -> None:
    packs_dir, _ = _build_fixture_packs(tmp_path)
    out_dir = tmp_path / "out"
    bad_responses = {"https://downloads.example.invalid/alpha-1.2.0-linux.tar.gz": b"wrong"}
    plan = plan_packs("linux-64", packs_dir=packs_dir, out_dir=out_dir)
    with pytest.raises(HashMismatchError):
        execute_plan(
            plan,
            out_dir=out_dir,
            backends=PackerBackends(pixi=_FakePixiBackend(), fetch=_FakeFetchBackend(bad_responses)),
        )
    assert list(out_dir.iterdir()) == []



def test_both_platforms_publish_into_one_out_dir(tmp_path: Path) -> None:
    """Each platform writes its own checksum file, so linux-64 and win-64 share one release dir."""
    packs_dir, responses = _build_fixture_packs(tmp_path)
    out_dir = tmp_path / "dist"
    backends = PackerBackends(pixi=_FakePixiBackend(), fetch=_FakeFetchBackend(responses))

    for platform in ("linux-64", "win-64"):
        plan = plan_packs(platform, packs_dir=packs_dir, out_dir=out_dir)
        result = execute_plan(plan, out_dir=out_dir, backends=backends)
        assert result.checksums_path == out_dir / f"sha256SUMS-{platform}"

    assert sorted(p.name for p in out_dir.glob("sha256SUMS*")) == ["sha256SUMS-linux-64", "sha256SUMS-win-64"]
