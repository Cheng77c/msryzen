"""Tests for packs/_release/preinstall.yml validation and deploy.packer --preinstall CLI."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from deploy import packer

REPO = Path(__file__).resolve().parents[2]
PREINSTALL_YML = REPO / "packs" / "_release" / "preinstall.yml"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_minimal_packs_tree(packs_dir: Path, payload: bytes) -> str:
    url = "https://downloads.example.invalid/demo-1.0.0.tar.gz"
    doc = {
        "pack_schema": 1,
        "id": "demo-suite",
        "version": "1.0.0",
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {
            "linux-64": {
                "source": "fetch",
                "file": "demo-1.0.0.tar.gz",
                "url": url,
                "sha256": _sha256(payload),
            },
            "win-64": {
                "source": "fetch",
                "file": "demo-1.0.0.tar.gz",
                "url": url,
                "sha256": _sha256(payload),
            },
        },
        "probe": {"files": ["demo"]},
    }
    sdir = packs_dir / "demo-suite" / "1.0.0"
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "suite.yml").write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return url


def test_checked_in_preinstall_manifest_matches_p6a_p6b_contract() -> None:
    assert PREINSTALL_YML.is_file(), f"missing {PREINSTALL_YML}"
    raw = yaml.safe_load(PREINSTALL_YML.read_text(encoding="utf-8"))
    assert raw == {
        "schema_version": 1,
        "platforms": {
            "win-64": ["toppic-suite@1.8.1", "sage@0.14.7"],
            "linux-64": ["toppic-suite@1.8.1", "sage@0.14.7"],
        },
    }
    assert packer.load_preinstall_entries("linux-64", packs_dir=REPO / "packs") == (
        "toppic-suite@1.8.1",
        "sage@0.14.7",
    )
    assert packer.load_preinstall_entries("win-64", packs_dir=REPO / "packs") == (
        "toppic-suite@1.8.1",
        "sage@0.14.7",
    )


@pytest.mark.parametrize(
    ("platform", "expected_ids"),
    [
        ("linux-64", {"toppic-suite", "sage"}),
        ("win-64", {"toppic-suite", "sage"}),
    ],
)
def test_packer_cli_preinstall_plan_matches_manifest_entries(platform: str, expected_ids: set[str]) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "deploy.packer", "--platform", platform, "--preinstall", "--plan"],
        cwd=REPO,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    assert plan["platform"] == platform
    assert {pkg["id"] for pkg in plan["packages"]} == expected_ids


def test_packer_cli_preinstall_execute_and_conflict_with_only(tmp_path: Path) -> None:
    packs_dir = tmp_path / "packs"
    payload = b"demo-archive-bytes"
    url = _write_minimal_packs_tree(packs_dir, payload)
    pre_path = packs_dir / "_release" / "preinstall.yml"
    pre_path.parent.mkdir(parents=True, exist_ok=True)
    pre_path.write_text(
        yaml.safe_dump({"schema_version": 1, "platforms": {"linux-64": ["demo-suite@1.0.0"]}}, sort_keys=False),
        encoding="utf-8",
    )

    class _NoopPixi:
        def pack(self, lock_file: Path, platform: str, dest_dir: Path) -> None:
            raise AssertionError("unexpected pixi call")

    class _Fetch:
        def download(self, fetch_url: str, dest_file: Path) -> None:
            assert fetch_url == url
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            dest_file.write_bytes(payload)

    out_dir = tmp_path / "out"
    rc = packer.main(
        ["--platform", "linux-64", "--packs-dir", str(packs_dir), "--preinstall", "--execute", "--out", str(out_dir)],
        backends=packer.PackerBackends(pixi=_NoopPixi(), fetch=_Fetch()),
    )
    assert rc == 0
    assert (out_dir / "demo-suite@1.0.0-linux-64.tar.zst").is_file()
    assert (out_dir / "manifest-linux-64.json").is_file()
    assert (out_dir / "sha256SUMS-linux-64").is_file()

    # Combining --preinstall and --only must fail CLI parsing.
    with pytest.raises(SystemExit) as exc:
        packer.main(["--platform", "linux-64", "--preinstall", "--only", "demo-suite@1.0.0", "--plan"])
    assert exc.value.code == 2


@pytest.mark.parametrize(
    ("doc", "match"),
    [
        (None, "missing"),
        ({"schema_version": 2, "platforms": {"linux-64": ["demo-suite@1.0.0"]}}, "schema_version"),
        ({"schema_version": True, "platforms": {"linux-64": ["demo-suite@1.0.0"]}}, "schema_version"),
        ({"schema_version": 1}, "platforms"),
        ({"schema_version": 1, "platforms": {"macos-arm64": ["demo-suite@1.0.0"]}}, "platform"),
        ({"schema_version": 1, "platforms": {"win-64": ["demo-suite@1.0.0"]}}, "linux-64"),
        ({"schema_version": 1, "platforms": {"linux-64": []}}, "empty"),
        ({"schema_version": 1, "platforms": {"linux-64": ["demo-suite"]}}, "id@version"),
        ({"schema_version": 1, "platforms": {"linux-64": ["demo-suite@1.0.0", "demo-suite@1.0.0"]}}, "duplicate"),
        ({"schema_version": 1, "platforms": {"linux-64": ["missing-suite@9.9.9"]}}, "missing-suite@9.9.9"),
        (
            {"schema_version": 1, "platforms": {"linux-64": ["demo-suite@1.0.0"]}, "extra": 1},
            "unexpected top-level keys: extra",
        ),
    ],
)
def test_preinstall_manifest_rejects_invalid_or_missing_entries(
    tmp_path: Path,
    doc: dict[str, Any] | None,
    match: str,
) -> None:
    packs_dir = tmp_path / "packs"
    _write_minimal_packs_tree(packs_dir, b"abc")
    if doc is not None:
        pre_path = packs_dir / "_release" / "preinstall.yml"
        pre_path.parent.mkdir(parents=True, exist_ok=True)
        pre_path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")

    with pytest.raises(packer.PackerError, match=match):
        packer.load_preinstall_entries("linux-64", packs_dir=packs_dir)
