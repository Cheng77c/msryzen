"""Unit tests for deploy/linux/modules/module_tool.py and deploy/linux/make-release.py."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
DEPLOY_LINUX = REPO / "deploy" / "linux"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sample_bundle() -> dict[str, Any]:
    archives = ("app.tar.gz", "chatui.tar.gz", "core.tar.gz", "viewer-env.tar.gz", "viewer.tar.gz")
    components = {
        arc.removesuffix(".tar.gz"): {
            "archive": arc,
            "target_dir": arc.removesuffix(".tar.gz"),
            "sha256": _sha(arc.encode()),
            "compressed_bytes": 1234,
            "unpacked_bytes": 4567,
            "file_count": 10,
        }
        for arc in archives
    }
    return {
        "schema": 1,
        "bundle_version": "0.2.0-beta.1",
        "runtime_id": "runtime-0.2.0-beta.1-0123456789ab",
        "digest": "0123456789ab",
        "digest_sha256": "0123456789ab" + "0" * 52,
        "platform": "linux-x86_64",
        "source_commit": "a" * 40,
        "built_at": "2026-12-02T12:00:00Z",
        "components": components,
        "tool_versions": {},
        "files_sha256": "files.sha256",
        "relocated_files_excluded": 5,
    }


def _build_fixture_module(
    mt,
    tmp_path: Path,
    name: str,
    spec_data: dict[str, Any],
    files: dict[str, bytes],
) -> tuple[Path, dict[str, Any]]:
    stage = tmp_path / f"stage-{name}"
    for rel, content in files.items():
        p = stage / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)
    manifest = mt.build_module_manifest(stage, spec_data)
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tar_path = tmp_path / f"{name}-{manifest['digest']}.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(stage, arcname=".")
    fragment = mt.build_release_fragment(manifest, tarball_path=tar_path)
    return tar_path, fragment


def test_module_digest_is_deterministic_and_detects_file_mutation(tmp_path: Path) -> None:
    mt = _load_module("linux_module_tool", DEPLOY_LINUX / "modules" / "module_tool.py")
    stage = tmp_path / "stage"
    (stage / "bin").mkdir(parents=True)
    (stage / "licenses").mkdir(parents=True)
    (stage / "bin" / "tool").write_bytes(b"v1-binary")
    (stage / "licenses" / "LICENSE").write_text("MIT\n", encoding="utf-8")

    short_a, full_a = mt.compute_module_digest(stage)
    # Writing manifest.json must not alter the content digest.
    (stage / "manifest.json").write_text('{"schema":1}', encoding="utf-8")
    short_b, full_b = mt.compute_module_digest(stage)
    assert short_a == short_b
    assert full_a == full_b
    assert len(short_a) == 12

    # Mutating a single byte changes the digest.
    (stage / "bin" / "tool").write_bytes(b"v2-binary")
    short_c, _ = mt.compute_module_digest(stage)
    assert short_c != short_a


def _build_wine_and_topdown_fragments(mt, tmp_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    _, wine_frag = _build_fixture_module(
        mt,
        tmp_path,
        "wine",
        {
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
        },
        {"bin/wine": b"\x7fELF", "licenses/wine-LGPL-2.1.txt": b"LGPL-2.1\n"},
    )
    _, td_frag = _build_fixture_module(
        mt,
        tmp_path,
        "topdown",
        {
            "name": "topdown",
            "version": "1.8.1+openms-3.5.0+pwiz-3.0.26058",
            "depends": ["wine"],
            "default": True,
            "vendor_licenses": ["thermo", "bruker"],
            "tools": {
                "msconvert": {
                    "binary": "ProteoWizard_Win/msconvert.exe",
                    "launcher": "wine",
                    "version": "3.0.26058",
                    "license": "Apache-2.0",
                    "license_file": "licenses/proteowizard-Apache-2.0.txt",
                },
                "toppic": {
                    "binary": "toppic-suite/bin/toppic",
                    "version": "1.8.1",
                    "license": "Apache-2.0",
                    "license_file": "licenses/toppic-LICENSE",
                },
            },
        },
        {
            "ProteoWizard_Win/msconvert.exe": b"MZ",
            "toppic-suite/bin/toppic": b"\x7fELF",
            "licenses/proteowizard-Apache-2.0.txt": b"Apache-2.0\n",
            "licenses/toppic-LICENSE": b"Apache-2.0\n",
        },
    )
    return wine_frag, td_frag


def _sample_restricted_table() -> dict[str, Any]:
    return {
        "schema": 1,
        "tools": {
            "sample-upgrader": {
                "version": "1.0",
                "acquire": "nesvilab_upgrader",
                "endpoint": "https://example.org/upgrader/",
                "download_id": "Release 1.0$zip",
                "allowed_download_hosts": ["example.org"],
                "agreements": [
                    {
                        "id": "academic",
                        "field": "transfer",
                        "value": "academic",
                        "label": "Academic",
                        "url": "https://example.org/lic.pdf",
                    }
                ],
                "accepted_sha256": ["a" * 64, "b" * 64],
                "sha256_provenance": "internal-note-must-be-stripped",
                "requires": ["java21"],
                "license_url": "https://example.org/lic",
                "official_url": "https://example.org/",
            },
            "sample-import": {
                "version": "2.0",
                "acquire": "import",
                "accepted_sha256": ["c" * 64],
                "requires": [],
                "license_url": "https://example.org/lic2",
                "official_url": "https://example.org/tool2",
            },
            "sample-url-or-import": {
                "version": "3.0",
                "acquire": "url_or_import",
                "register_url": "https://example.org/register",
                "allowed_download_hosts": ["example.org", "*.example.org"],
                "accepted_sha256": ["d" * 64],
                "requires": ["dotnet8"],
                "license_url": "https://example.org/lic3",
                "official_url": "https://example.org/tool3",
            },
        },
    }


def test_assemble_and_validate_release_manifest_end_to_end(tmp_path: Path) -> None:
    mt = _load_module("linux_module_tool", DEPLOY_LINUX / "modules" / "module_tool.py")
    mr = _load_module("linux_make_release", DEPLOY_LINUX / "make-release.py")
    wine_frag, td_frag = _build_wine_and_topdown_fragments(mt, tmp_path)

    bundle_path = tmp_path / "bundle.json"
    wine_path = tmp_path / "wine-module.json"
    td_path = tmp_path / "topdown-module.json"
    out_empty_path = tmp_path / "release-empty.json"
    out_path = tmp_path / "release.json"
    restricted_path = tmp_path / "restricted.json"
    bundle_path.write_text(json.dumps(_sample_bundle()), encoding="utf-8")
    wine_path.write_text(json.dumps(wine_frag), encoding="utf-8")
    td_path.write_text(json.dumps(td_frag), encoding="utf-8")

    # Module-less and restricted-less release (Linux base bundle with offline packs) is valid.
    assert mr.main(["assemble", "--bundle", str(bundle_path), "--out", str(out_empty_path)]) == 0
    assert mr.main(["validate", str(out_empty_path)]) == 0
    rel_empty = json.loads(out_empty_path.read_text(encoding="utf-8"))
    assert rel_empty["modules"] == {}
    assert rel_empty["restricted"] == {}

    # Explicit --restricted table is validated and stripped of provenance notes.
    restricted_path.write_text(json.dumps(_sample_restricted_table()), encoding="utf-8")
    assert mr.main([
        "assemble",
        "--bundle",
        str(bundle_path),
        "--module",
        str(wine_path),
        "--module",
        str(td_path),
        "--restricted",
        str(restricted_path),
        "--out",
        str(out_path),
    ]) == 0
    assert mr.main(["validate", str(out_path)]) == 0

    rel = json.loads(out_path.read_text(encoding="utf-8"))
    assert rel["schema"] == 1
    assert rel["product_version"] == "0.2.0-beta.1"
    assert rel["runtime"]["digest"] == "0123456789ab"
    assert len(rel["runtime"]["archives"]) == 5
    assert sorted(rel["modules"]) == ["topdown", "wine"]
    assert rel["modules"]["topdown"]["vendor_licenses"] == ["thermo", "bruker"]
    assert sorted(rel["restricted"]) == ["sample-import", "sample-upgrader", "sample-url-or-import"]
    up = rel["restricted"]["sample-upgrader"]
    assert up["acquire"] == "nesvilab_upgrader"
    assert up["endpoint"] == "https://example.org/upgrader/"
    assert up["requires"] == ["java21"]
    assert len(up["accepted_sha256"]) == 2
    assert "sha256_provenance" not in up
    assert rel["restricted"]["sample-import"]["acquire"] == "import"
    assert rel["restricted"]["sample-url-or-import"]["allowed_download_hosts"] == ["example.org", "*.example.org"]


@pytest.mark.parametrize(
    ("mutator", "expected_error"),
    [
        (lambda d: d.__setitem__("schema", 2), "schema"),
        (lambda d: d.__setitem__("source_commit", "not-a-sha"), "source_commit"),
        (lambda d: d["runtime"].__setitem__("digest", "short"), "runtime.digest"),
        (lambda d: d["modules"]["topdown"].__setitem__("depends", ["nonexistent"]), "unknown dependency"),
        (lambda d: d["modules"]["topdown"]["payload"].__setitem__("file", "wrong.tar.gz"), "payload.file"),
        (lambda d: d["modules"]["topdown"]["tools"]["toppic"].__setitem__("license_file", "README.md"), "licenses/"),
        (lambda d: d["modules"]["wine"].__setitem__("tools", {}), "non-empty object"),
        (lambda d: d.__setitem__("restricted", []), "restricted"),
        (
            lambda d: d["restricted"].__setitem__(
                "msfragger",
                {
                    "version": "4.4",
                    "acquire": "download",
                    "accepted_sha256": ["a" * 64],
                    "requires": ["java21"],
                    "license_url": "https://example.org/lic",
                    "official_url": "https://example.org/",
                },
            ),
            "acquire",
        ),
        (
            lambda d: d["restricted"].__setitem__(
                "msfragger",
                {
                    "version": "4.4",
                    "acquire": "import",
                    "accepted_sha256": ["not-hex"],
                    "requires": ["java21"],
                    "license_url": "https://example.org/lic",
                    "official_url": "https://example.org/",
                },
            ),
            "accepted_sha256",
        ),
        (
            lambda d: d["restricted"].update(
                {
                    "msfragger": {
                        "version": "4.4",
                        "acquire": "import",
                        "accepted_sha256": ["b" * 64],
                        "requires": ["java21"],
                        "license_url": "https://example.org/lic",
                        "official_url": "https://example.org/",
                    },
                    "ionquant": {
                        "version": "1.11.20",
                        "acquire": "import",
                        "accepted_sha256": ["b" * 64],
                        "requires": ["java21"],
                        "license_url": "https://example.org/lic",
                        "official_url": "https://example.org/",
                    },
                }
            ),
            "already belongs to",
        ),
        (
            lambda d: d["restricted"].__setitem__(
                "msfragger",
                {
                    "version": "4.4",
                    "acquire": "import",
                    "accepted_sha256": ["c" * 64],
                    "requires": ["java21"],
                    "license_url": "ftp://invalid.example/lic",
                    "official_url": "https://example.org/",
                },
            ),
            "license_url",
        ),
        (
            lambda d: d["restricted"].__setitem__(
                "msfragger",
                {
                    "version": "4.4",
                    "acquire": "direct_license",
                    "accepted_sha256": ["d" * 64],
                    "requires": ["java21"],
                    "license_url": "https://example.org/lic",
                    "official_url": "https://example.org/",
                    "allowed_download_hosts": ["example.org"],
                },
            ),
            "download_url",
        ),
        (
            lambda d: d["restricted"].__setitem__(
                "msfragger",
                {
                    "version": "4.4",
                    "acquire": "direct_license",
                    "accepted_sha256": ["d" * 64],
                    "requires": ["java21"],
                    "license_url": "https://example.org/lic",
                    "official_url": "https://example.org/",
                    "download_url": "https://other.org/tool.zip",
                    "allowed_download_hosts": ["example.org"],
                },
            ),
            "allowed_download_hosts",
        ),
        (
            lambda d: d["restricted"].__setitem__(
                "msfragger",
                {
                    "version": "4.4",
                    "acquire": "nesvilab_upgrader",
                    "accepted_sha256": ["e" * 64],
                    "requires": ["java21"],
                    "license_url": "https://example.org/lic",
                    "official_url": "https://example.org/",
                    "endpoint": "https://example.org/upgrader",
                    "download_id": "Release 4.4$zip",
                    "allowed_download_hosts": ["example.org"],
                    "agreements": [
                        {
                            "id": "academic",
                            "field": "transfer",
                            "value": "academic",
                            "label": "Academic",
                            "url": "https://example.org/lic.pdf",
                        }
                    ],
                },
            ),
            "endpoint",
        ),
        (
            lambda d: d["restricted"].__setitem__(
                "msfragger",
                {
                    "version": "4.4",
                    "acquire": "url_or_import",
                    "accepted_sha256": ["f" * 64],
                    "requires": ["dotnet8"],
                    "license_url": "https://maxquant.org/",
                    "official_url": "https://maxquant.org/",
                    "register_url": "https://maxquant.org/download_asset/maxquant/latest",
                    "allowed_download_hosts": ["*"],
                },
            ),
            "allowed_download_hosts",
        ),
        (
            lambda d: d["restricted"].__setitem__(
                "msfragger",
                {
                    "version": "4.4",
                    "acquire": "url_or_import",
                    "accepted_sha256": ["f" * 64],
                    "requires": ["dotnet8"],
                    "license_url": "https://maxquant.org/",
                    "official_url": "https://maxquant.org/",
                    "register_url": "https://maxquant.org/download_asset/maxquant/latest",
                    "allowed_download_hosts": ["127.0.0.1"],
                },
            ),
            "allowed_download_hosts",
        ),
    ],
)
def test_release_schema_validator_rejects_invalid_documents(mutator, expected_error: str, tmp_path: Path) -> None:
    """T-5 red check: every §4.4 schema violation must be rejected."""
    mt = _load_module("linux_module_tool", DEPLOY_LINUX / "modules" / "module_tool.py")
    mr = _load_module("linux_make_release", DEPLOY_LINUX / "make-release.py")

    _, wine_frag = _build_fixture_module(
        mt,
        tmp_path,
        "wine",
        {
            "name": "wine",
            "version": "11.23",
            "depends": [],
            "default": True,
            "vendor_licenses": [],
            "runtimes": {
                "wine": {
                    "binary": "bin/wine",
                    "version": "11.23",
                    "license": "LGPL-2.1-or-later",
                    "license_file": "licenses/wine.txt",
                }
            },
        },
        {"bin/wine": b"\x7fELF", "licenses/wine.txt": b"LGPL"},
    )
    _, td_frag = _build_fixture_module(
        mt,
        tmp_path,
        "topdown",
        {
            "name": "topdown",
            "version": "1.8.1",
            "depends": ["wine"],
            "default": True,
            "vendor_licenses": ["thermo"],
            "tools": {
                "toppic": {
                    "binary": "bin/toppic",
                    "version": "1.8.1",
                    "license": "Apache-2.0",
                    "license_file": "licenses/toppic.txt",
                }
            },
        },
        {"bin/toppic": b"\x7fELF", "licenses/toppic.txt": b"Apache"},
    )
    release = mr.assemble_release(_sample_bundle(), [wine_frag, td_frag])
    assert mr.validate_release_manifest(release) == []

    mutator(release)
    errors = mr.validate_release_manifest(release)
    assert any(expected_error in err for err in errors), f"expected {expected_error!r} in {errors}"


def test_quote_r_wrappers_quotes_relocated_assignments_and_sed(tmp_path: Path) -> None:
    """R wrapper scripts with unquoted prefix assignments must be quoted before conda-unpack."""
    mt = _load_module("linux_module_tool", DEPLOY_LINUX / "modules" / "module_tool.py")
    r_dir = tmp_path / "r"
    sample = (
        "#!/bin/sh\n"
        "R_HOME_DIR=/home/conda/_h_env_placehold/lib/R\n"
        'if test "${R_HOME_DIR}" = "/home/conda/_h_env_placehold/lib/R"; then\n'
        "  :\n"
        "fi\n"
        "R_SHARE_DIR=/home/conda/_h_env_placehold/lib/R/share\n"
        "R_INCLUDE_DIR=/home/conda/_h_env_placehold/lib/R/include\n"
        "R_DOC_DIR=/home/conda/_h_env_placehold/lib/R/doc\n"
        "SED=/home/conda/_h_env_placehold/bin/sed\n"
        'if test -n "`echo ${2} | ${SED} \'s/^-.*//\'`"; then echo ok; fi\n'
        "if ! test -d ${R_HOME}/etc${R_ARCH}; then echo no; fi\n"
        '. "${R_HOME}/etc${R_ARCH}/ldpaths"\n'
    )
    for rel in ("bin/R", "lib/R/bin/R"):
        p = r_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(sample, encoding="utf-8")

    assert mt.quote_r_wrappers(r_dir) == 2
    for rel in ("bin/R", "lib/R/bin/R"):
        out = (r_dir / rel).read_text(encoding="utf-8")
        assert 'R_HOME_DIR="/home/conda/_h_env_placehold/lib/R"' in out
        assert 'R_SHARE_DIR="/home/conda/_h_env_placehold/lib/R/share"' in out
        assert 'R_INCLUDE_DIR="/home/conda/_h_env_placehold/lib/R/include"' in out
        assert 'R_DOC_DIR="/home/conda/_h_env_placehold/lib/R/doc"' in out
        assert 'SED="/home/conda/_h_env_placehold/bin/sed"' in out
        assert ' "${SED}" ' in out
        assert 'test -d "${R_HOME}/etc${R_ARCH}"' in out
        assert '. "${R_HOME}/etc${R_ARCH}/ldpaths"' in out
    assert mt.quote_r_wrappers(r_dir) == 0
