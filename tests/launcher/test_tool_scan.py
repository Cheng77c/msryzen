"""Unit and boundary tests for read-only local directory scanning of restricted tools."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from topdown_agent.launcher.manifest import parse_release_manifest
from topdown_agent.launcher.paths import LauncherError
from topdown_agent.launcher.tool_scan import scan_directory_for_restricted_tools


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _manifest_for_scan(msf_bytes: bytes, iq_bytes: bytes):
    raw = {
        "schema": 1,
        "product_version": "0.2.0",
        "source_commit": "0" * 40,
        "runtime": {
            "digest": "112233445566",
            "archives": [{"file": "core.tar.gz", "size": 10, "sha256": "a" * 64}],
        },
        "modules": {},
        "restricted": {
            "msfragger": {
                "version": "4.4",
                "acquire": "import",
                "accepted_sha256": [_sha256(msf_bytes)],
                "requires": ["java21"],
                "license_url": "https://msfragger.nesvilab.org/",
                "official_url": "https://msfragger.nesvilab.org/",
            },
            "ionquant": {
                "version": "1.11.20",
                "acquire": "import",
                "accepted_sha256": [_sha256(iq_bytes)],
                "requires": ["java21"],
                "license_url": "https://ionquant.nesvilab.org/",
                "official_url": "https://ionquant.nesvilab.org/",
            },
        },
    }
    return parse_release_manifest(raw)


def test_scan_distinguishes_matched_and_mismatched_sha256_candidates(tmp_path: Path) -> None:
    msf_good = b"PK\x03\x04msfragger-4.4-good"
    iq_good = b"PK\x03\x04ionquant-1.11.20-good"
    manifest = _manifest_for_scan(msf_good, iq_good)

    root = tmp_path / "opt"
    (root / "fragpipe" / "msfragger").mkdir(parents=True)
    (root / "fragpipe" / "ionquant").mkdir(parents=True)
    good_jar = root / "fragpipe" / "msfragger" / "MSFragger-4.4.jar"
    good_jar.write_bytes(msf_good)
    wrong_jar = root / "fragpipe" / "ionquant" / "IonQuant-1.9.0.jar"
    wrong_jar.write_bytes(b"PK\x03\x04ionquant-old-version")
    (root / "fragpipe" / "README.txt").write_text("ignored", encoding="utf-8")

    report = scan_directory_for_restricted_tools(root, manifest)
    assert report.truncated is False
    assert report.truncated_reason is None
    assert len(report.candidates) == 2

    by_tool = {c.tool: c for c in report.candidates}
    assert by_tool["msfragger"].sha256_matched is True
    assert by_tool["msfragger"].path == good_jar
    assert by_tool["msfragger"].expected_version == "4.4"
    assert by_tool["ionquant"].sha256_matched is False
    assert by_tool["ionquant"].path == wrong_jar
    assert by_tool["ionquant"].expected_version == "1.11.20"


def test_scan_skips_symlink_files_and_does_not_follow_symlink_dirs(tmp_path: Path) -> None:
    msf_good = b"PK\x03\x04msfragger-4.4-sym"
    iq_good = b"PK\x03\x04ionquant-1.11.20-sym"
    manifest = _manifest_for_scan(msf_good, iq_good)

    outside = tmp_path / "outside"
    outside.mkdir()
    outside_jar = outside / "MSFragger-4.4.jar"
    outside_jar.write_bytes(msf_good)
    outside_sub = outside / "sub"
    outside_sub.mkdir()
    (outside_sub / "IonQuant-1.11.20.jar").write_bytes(iq_good)

    root = tmp_path / "scan-root"
    root.mkdir()
    (root / "MSFragger-4.4.jar").symlink_to(outside_jar)
    (root / "linked-dir").symlink_to(outside_sub)

    report = scan_directory_for_restricted_tools(root, manifest)
    assert report.candidates == ()
    assert report.truncated is False


def test_scan_enforces_max_depth_truncation(tmp_path: Path) -> None:
    msf_good = b"PK\x03\x04msfragger-depth"
    manifest = _manifest_for_scan(msf_good, b"iq")

    deep = tmp_path / "root" / "a" / "b" / "c"
    deep.mkdir(parents=True)
    (deep / "MSFragger-4.4.jar").write_bytes(msf_good)

    report = scan_directory_for_restricted_tools(tmp_path / "root", manifest, max_depth=1)
    assert report.candidates == ()
    assert report.truncated is True
    assert report.truncated_reason == "max_depth"


def test_scan_enforces_max_entries_truncation(tmp_path: Path) -> None:
    msf_good = b"PK\x03\x04msfragger-entries"
    manifest = _manifest_for_scan(msf_good, b"iq")

    root = tmp_path / "many"
    root.mkdir()
    for idx in range(20):
        (root / f"file_{idx:02d}.txt").write_text("x", encoding="utf-8")

    report = scan_directory_for_restricted_tools(root, manifest, max_entries=5)
    assert report.truncated is True
    assert report.truncated_reason == "max_entries"
    assert report.scanned_entries <= 5


def test_scan_enforces_timeout_with_injected_clock(tmp_path: Path) -> None:
    msf_good = b"PK\x03\x04msfragger-clock"
    manifest = _manifest_for_scan(msf_good, b"iq")

    root = tmp_path / "slow"
    root.mkdir()
    for idx in range(5):
        (root / f"file_{idx}.txt").write_text("x", encoding="utf-8")

    ticks = iter([0.0, 0.5, 11.0, 12.0, 13.0])
    report = scan_directory_for_restricted_tools(
        root,
        manifest,
        timeout_s=10.0,
        clock=lambda: next(ticks, 20.0),
    )
    assert report.truncated is True
    assert report.truncated_reason == "timeout"


def test_scan_rejects_missing_non_dir_or_symlink_root(tmp_path: Path) -> None:
    manifest = _manifest_for_scan(b"msf", b"iq")
    with pytest.raises(LauncherError, match="does not exist"):
        scan_directory_for_restricted_tools(tmp_path / "missing", manifest)

    regular_file = tmp_path / "file.txt"
    regular_file.write_text("hi", encoding="utf-8")
    with pytest.raises(LauncherError, match="directory"):
        scan_directory_for_restricted_tools(regular_file, manifest)

    real_dir = tmp_path / "real"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym-dir"
    sym_dir.symlink_to(real_dir)
    with pytest.raises(LauncherError, match="symlink"):
        scan_directory_for_restricted_tools(sym_dir, manifest)
