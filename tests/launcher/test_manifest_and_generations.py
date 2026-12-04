"""Unit tests for release.json verification, current.json state machine, GC, and --version."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import pytest

from tests.launcher.conftest import make_fake_runtime, make_test_paths
from topdown_agent.launcher.generations import (
    ENTRYPOINT_MARKER,
    GenerationPointer,
    InstalledModule,
    check_entrypoint_ownership,
    plan_gc,
    read_current_pointer,
    read_installed_modules,
    rollback_generation,
    run_gc,
    switch_generation,
    write_current_pointer,
    write_installed_modules,
)
from topdown_agent.launcher.installer import InstallerDeps
from topdown_agent.launcher.lifecycle import cmd_version
from topdown_agent.launcher.manifest import (
    ArchiveSpec,
    format_vendor_license_prompt,
    parse_release_manifest,
    resolve_module_closure,
    verify_archive_file,
    verify_files_sha256,
)
from topdown_agent.launcher.paths import LauncherError

_SHA_A = "a" * 64
_SHA_B = "b" * 64
_SHA_C = "c" * 64


def _sample_release_dict() -> dict[str, object]:
    return {
        "schema": 1,
        "product_version": "0.2.0-beta.1",
        "source_commit": "0" * 40,
        "runtime": {
            "digest": "112233445566",
            "archives": [
                {"file": "core.tar.gz", "size": 10, "sha256": _SHA_A},
                {"file": "files.sha256", "size": 20, "sha256": _SHA_B},
            ],
        },
        "modules": {
            "wine": {
                "version": "11.23",
                "digest": "aa11bb22cc33",
                "depends": [],
                "default": True,
                "payload": {"file": "wine-aa11bb22cc33.tar.gz", "size": 30, "sha256": _SHA_A},
                "vendor_licenses": [],
                "tools": {"wine": {"version": "11.23", "license": "LGPL-2.1"}},
            },
            "topdown": {
                "version": "1.0.0",
                "digest": "dd44ee55ff66",
                "depends": ["wine"],
                "default": True,
                "payload": {"file": "topdown-dd44ee55ff66.tar.gz", "size": 40, "sha256": _SHA_B},
                "vendor_licenses": ["thermo", "bruker"],
                "tools": {
                    "msconvert": {
                        "version": "3.0",
                        "license": "proprietary",
                        "license_file": "licenses/thermo.txt",
                    }
                },
            },
            "stats-r": {
                "version": "4.3",
                "digest": "998877665544",
                "depends": [],
                "default": False,
                "payload": {"file": "stats-r-998877665544.tar.gz", "size": 50, "sha256": _SHA_C},
                "vendor_licenses": [],
                "tools": {},
            },
        },
        "restricted": {},
    }


class TestManifestValidation:
    def test_parse_valid_manifest_and_topological_closure(self) -> None:
        manifest = parse_release_manifest(_sample_release_dict())
        assert manifest.runtime_dir_name == "runtime-0.2.0-beta.1-112233445566"
        assert manifest.source_commit == "0" * 40
        assert manifest.modules["wine"].tools[0].license == "LGPL-2.1"
        assert manifest.default_module_names == ("topdown", "wine")
        closure = resolve_module_closure(manifest, manifest.default_module_names)
        assert [m.name for m in closure] == ["wine", "topdown"]

    @pytest.mark.parametrize(
        "bad_file",
        [
            "../evil.tar.gz",
            "sub/../../evil.tar.gz",
            "/etc/passwd",
            "dir\\file.tar.gz",
            "",
            ".",
            "..",
            "a//b.tar.gz",
        ],
    )
    def test_rejects_traversal_and_unsafe_archive_paths(self, bad_file: str) -> None:
        raw = _sample_release_dict()
        raw["runtime"]["archives"][0]["file"] = bad_file  # type: ignore[index]  reason: test mutates sample dict
        with pytest.raises(LauncherError, match="safe relative path"):
            parse_release_manifest(raw)

    def test_rejects_traversal_in_module_payload_file(self) -> None:
        raw = _sample_release_dict()
        raw["modules"]["wine"]["payload"]["file"] = "../escape.tar.gz"  # type: ignore[index]  reason: test mutates sample dict
        with pytest.raises(LauncherError, match="safe relative path"):
            parse_release_manifest(raw)

    def test_rejects_cyclic_module_dependency(self) -> None:
        raw = _sample_release_dict()
        raw["modules"]["wine"]["depends"] = ["topdown"]  # type: ignore[index]  reason: test mutates sample dict
        manifest = parse_release_manifest(raw)
        with pytest.raises(LauncherError, match="cyclic"):
            resolve_module_closure(manifest, ("topdown",))

    def test_rejects_unknown_module_dependency(self) -> None:
        raw = _sample_release_dict()
        raw["modules"]["wine"]["depends"] = ["nonexistent"]  # type: ignore[index]  reason: test mutates sample dict
        manifest = parse_release_manifest(raw)
        with pytest.raises(LauncherError, match="unknown module"):
            resolve_module_closure(manifest, ("wine",))

    def test_verify_archive_file_detects_missing_size_and_sha_mismatch(self, tmp_path: Path) -> None:
        payload = tmp_path / "core.tar.gz"
        data = b"msryzen-payload-bytes"
        payload.write_bytes(data)
        good_sha = hashlib.sha256(data).hexdigest()

        verify_archive_file(payload, ArchiveSpec(file="core.tar.gz", size=len(data), sha256=good_sha))

        with pytest.raises(LauncherError, match="missing payload file"):
            verify_archive_file(tmp_path / "absent.tar.gz", ArchiveSpec(file="absent.tar.gz", size=1, sha256=good_sha))

        with pytest.raises(LauncherError, match="size mismatch"):
            verify_archive_file(payload, ArchiveSpec(file="core.tar.gz", size=len(data) + 1, sha256=good_sha))

        with pytest.raises(LauncherError, match="sha256 mismatch"):
            verify_archive_file(payload, ArchiveSpec(file="core.tar.gz", size=len(data), sha256="f" * 64))

        link = tmp_path / "link.tar.gz"
        link.symlink_to(payload)
        with pytest.raises(LauncherError, match="not a regular file"):
            verify_archive_file(link, ArchiveSpec(file="link.tar.gz", size=len(data), sha256=good_sha))

    def test_verify_files_sha256_detects_missing_tampered_and_traversal(self, tmp_path: Path) -> None:
        rt = make_fake_runtime(tmp_path / "data")
        assert verify_files_sha256(rt.root).ok

        (rt.root / "app" / "tool_service.toml").write_text("[tampered]\n", encoding="utf-8")
        report_changed = verify_files_sha256(rt.root)
        assert not report_changed.ok
        assert "app/tool_service.toml" in report_changed.changed

        (rt.root / "app" / "templates" / "README.txt").unlink()
        report_missing = verify_files_sha256(rt.root)
        assert "app/templates/README.txt" in report_missing.missing

        (rt.root / "files.sha256").write_text(f"{_SHA_A}  ../outside.txt\n", encoding="utf-8")
        with pytest.raises(LauncherError, match="unsafe relative path"):
            verify_files_sha256(rt.root)

    def test_parse_restricted_acquire_modes_and_agreements(self) -> None:
        raw = _sample_release_dict()
        raw["restricted"] = {
            "diann": {
                "version": "1.8.1.8",
                "acquire": "import",
                "accepted_sha256": ["1" * 64],
                "requires": [],
                "license_url": "https://example.org/diann/lic",
                "official_url": "https://example.org/diann",
            },
            "directtool": {
                "version": "1.0",
                "acquire": "direct_license",
                "accepted_sha256": ["2" * 64],
                "requires": [],
                "license_url": "https://dl.example.org/lic",
                "official_url": "https://example.org/direct",
                "download_url": "https://dl.example.org/tool.zip",
                "allowed_download_hosts": ["dl.example.org"],
            },
            "msfragger": {
                "version": "4.4",
                "acquire": "nesvilab_upgrader",
                "accepted_sha256": ["3" * 64],
                "requires": ["java21"],
                "license_url": "https://msfragger-upgrader.nesvilab.org/msfragger/LICENSE-ACADEMIC.pdf",
                "official_url": "https://msfragger.nesvilab.org/",
                "endpoint": "https://msfragger-upgrader.nesvilab.org/upgrader/",
                "download_id": "Release 4.4$zip",
                "allowed_download_hosts": ["msfragger-upgrader.nesvilab.org"],
                "agreements": [
                    {
                        "id": "academic",
                        "field": "transfer",
                        "value": "academic",
                        "label": "MSFragger Academic License",
                        "url": "https://msfragger-upgrader.nesvilab.org/msfragger/LICENSE-ACADEMIC.pdf",
                    }
                ],
            },
            "maxquant": {
                "version": "2.8.1.0",
                "acquire": "url_or_import",
                "accepted_sha256": ["4" * 64],
                "requires": ["dotnet8"],
                "license_url": "https://maxquant.org/",
                "official_url": "https://maxquant.org/",
                "register_url": "https://maxquant.org/download_asset/maxquant/latest",
                "allowed_download_hosts": ["maxquant.org", "*.maxquant.org"],
            },
        }
        manifest = parse_release_manifest(raw)
        assert manifest.restricted["directtool"].download_url == "https://dl.example.org/tool.zip"
        assert manifest.restricted["msfragger"].endpoint == "https://msfragger-upgrader.nesvilab.org/upgrader/"
        assert manifest.restricted["msfragger"].download_id == "Release 4.4$zip"
        assert manifest.restricted["msfragger"].agreements[0].field == "transfer"
        assert manifest.restricted["maxquant"].register_url == "https://maxquant.org/download_asset/maxquant/latest"
        assert manifest.restricted["maxquant"].allowed_download_hosts == ("maxquant.org", "*.maxquant.org")

    @pytest.mark.parametrize(
        ("entry", "expected_msg"),
        [
            (
                {
                    "version": "1.0",
                    "acquire": "direct_license",
                    "accepted_sha256": ["1" * 64],
                    "requires": [],
                    "license_url": "https://example.org/lic",
                    "official_url": "https://example.org/",
                    "download_url": "http://example.org/tool.zip",
                    "allowed_download_hosts": ["example.org"],
                },
                "download_url",
            ),
            (
                {
                    "version": "1.0",
                    "acquire": "nesvilab_upgrader",
                    "accepted_sha256": ["1" * 64],
                    "requires": [],
                    "license_url": "https://example.org/lic",
                    "official_url": "https://example.org/",
                    "endpoint": "https://example.org/upgrader/",
                    "download_id": "1.0$zip",
                    "allowed_download_hosts": ["example.org"],
                    "agreements": [],
                },
                "agreements",
            ),
            (
                {
                    "version": "1.0",
                    "acquire": "url_or_import",
                    "accepted_sha256": ["1" * 64],
                    "requires": [],
                    "license_url": "https://example.org/lic",
                    "official_url": "https://example.org/",
                    "register_url": "https://example.org/register",
                    "allowed_download_hosts": ["*.org"],
                },
                "allowed_download_hosts",
            ),
            (
                {
                    "version": "1.0",
                    "acquire": "url_or_import",
                    "accepted_sha256": ["1" * 64],
                    "requires": [],
                    "license_url": "https://example.org/lic",
                    "official_url": "https://example.org/",
                    "register_url": "https://example.org/register",
                    "allowed_download_hosts": [".".join(("10", "0", "0", "1"))],
                },
                "allowed_download_hosts",
            ),
        ],
    )
    def test_parse_restricted_rejects_invalid_remote_fields(
        self, entry: dict[str, object], expected_msg: str,
    ) -> None:
        raw = _sample_release_dict()
        raw["restricted"] = {"toolx": entry}
        with pytest.raises(LauncherError, match=expected_msg):
            parse_release_manifest(raw)


class TestGenerationStateMachine:
    @pytest.mark.parametrize(
        ("initial", "action", "arg", "expected"),
        [
            (None, "switch", "runtime-0.2.0-aaa111111111", GenerationPointer("runtime-0.2.0-aaa111111111", None)),
            (
                GenerationPointer("runtime-0.2.0-aaa111111111", None),
                "switch",
                "runtime-0.2.0-aaa111111111",
                GenerationPointer("runtime-0.2.0-aaa111111111", None),
            ),
            (
                GenerationPointer("runtime-0.2.0-aaa111111111", None),
                "switch",
                "runtime-0.2.1-bbb222222222",
                GenerationPointer("runtime-0.2.1-bbb222222222", "runtime-0.2.0-aaa111111111"),
            ),
            (
                GenerationPointer("runtime-0.2.1-bbb222222222", "runtime-0.2.0-aaa111111111"),
                "switch",
                "runtime-0.2.1-bbb222222222",
                GenerationPointer("runtime-0.2.1-bbb222222222", "runtime-0.2.0-aaa111111111"),
            ),
            (
                GenerationPointer("runtime-0.2.1-bbb222222222", "runtime-0.2.0-aaa111111111"),
                "switch",
                "runtime-0.2.2-ccc333333333",
                GenerationPointer("runtime-0.2.2-ccc333333333", "runtime-0.2.1-bbb222222222"),
            ),
            (
                GenerationPointer("runtime-0.2.2-ccc333333333", "runtime-0.2.1-bbb222222222"),
                "rollback",
                None,
                GenerationPointer("runtime-0.2.1-bbb222222222", "runtime-0.2.2-ccc333333333"),
            ),
            (
                GenerationPointer("runtime-0.2.1-bbb222222222", "runtime-0.2.2-ccc333333333"),
                "rollback",
                None,
                GenerationPointer("runtime-0.2.2-ccc333333333", "runtime-0.2.1-bbb222222222"),
            ),
        ],
    )
    def test_switch_and_rollback_transitions(
        self,
        initial: GenerationPointer | None,
        action: str,
        arg: str | None,
        expected: GenerationPointer,
    ) -> None:
        if action == "switch":
            assert arg is not None
            assert switch_generation(initial, arg) == expected
        else:
            assert initial is not None
            assert rollback_generation(initial) == expected

    def test_rollback_without_previous_raises(self) -> None:
        with pytest.raises(LauncherError, match="no previous runtime"):
            rollback_generation(GenerationPointer("runtime-0.2.0-aaa111111111", None))

    @pytest.mark.parametrize(
        "corrupt_text",
        [
            "{not valid json",
            "[]",
            json.dumps({"current": "", "previous": None}),
            json.dumps({"current": "../escape", "previous": None}),
            json.dumps({"current": "runtime-0.2.0-aaa", "previous": "../escape"}),
            json.dumps({"previous": None}),
        ],
    )
    def test_corrupt_current_json_fails_closed(self, tmp_path: Path, corrupt_text: str) -> None:
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "current.json").write_text(corrupt_text, encoding="utf-8")
        with pytest.raises(LauncherError):
            read_current_pointer(data_dir)

    def test_installed_modules_roundtrip_and_corrupt_rejection(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "data"
        assert read_installed_modules(data_dir) == {}
        mods = {"wine": InstalledModule(digest="aa11bb22cc33", version="11.23")}
        write_installed_modules(data_dir, mods)
        raw_written = json.loads((data_dir / "installed.json").read_text(encoding="utf-8"))
        assert raw_written["schema"] == 1
        assert read_installed_modules(data_dir) == mods

        (data_dir / "installed.json").write_text(json.dumps({"modules": {}}), encoding="utf-8")
        with pytest.raises(LauncherError, match="unsupported schema"):
            read_installed_modules(data_dir)

        (data_dir / "installed.json").write_text("{broken", encoding="utf-8")
        with pytest.raises(LauncherError, match="corrupt installed"):
            read_installed_modules(data_dir)


class TestGarbageCollectionAndEntrypoint:
    def test_gc_keeps_current_previous_and_referenced_modules_only(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "msryzen"
        data_dir.mkdir()
        r1 = data_dir / "runtime-0.1.0-111111111111"
        r2 = data_dir / "runtime-0.2.0-222222222222"
        r3 = data_dir / "runtime-0.3.0-333333333333"
        for rt in (r1, r2, r3):
            rt.mkdir()
        rel2 = _sample_release_dict()
        rel3 = _sample_release_dict()
        rel3["modules"]["wine"]["digest"] = "000011112222"  # type: ignore[index]  reason: test mutates sample dict
        (r2 / "release.json").write_text(json.dumps(rel2), encoding="utf-8")
        (r3 / "release.json").write_text(json.dumps(rel3), encoding="utf-8")

        write_current_pointer(data_dir, GenerationPointer(current=r3.name, previous=r2.name))
        write_installed_modules(
            data_dir,
            {"pinned-mod": InstalledModule(digest="abcdef123456", version="1.0")},
        )

        mod_root = data_dir / "modules"
        mod_dirs = [
            "wine-000011112222",
            "wine-aa11bb22cc33",
            "topdown-dd44ee55ff66",
            "stats-r-998877665544",
            "pinned-mod-abcdef123456",
            "orphan-deadbeefcafe",
            "wine-000000000000",
        ]
        for md in mod_dirs:
            (mod_root / md).mkdir(parents=True)
        stale_stage = data_dir / ".install-stage.ab12cd"
        stale_stage.mkdir()

        plan = plan_gc(data_dir)
        assert plan.keep_runtimes == (r2.name, r3.name)
        assert plan.remove_runtimes == (r1.name,)
        assert "orphan-deadbeefcafe" in plan.remove_modules
        assert "wine-000000000000" in plan.remove_modules
        assert "wine-000011112222" in plan.keep_modules
        assert "wine-aa11bb22cc33" in plan.keep_modules
        assert "pinned-mod-abcdef123456" in plan.keep_modules
        assert plan.remove_staging == (".install-stage.ab12cd",)

        run_gc(data_dir)
        assert not r1.exists()
        assert r2.is_dir() and r3.is_dir()
        assert not (mod_root / "orphan-deadbeefcafe").exists()
        assert not (mod_root / "wine-000000000000").exists()
        assert (mod_root / "wine-000011112222").is_dir()
        assert (mod_root / "wine-aa11bb22cc33").is_dir()
        assert (mod_root / "pinned-mod-abcdef123456").is_dir()
        assert not stale_stage.exists()

    def test_entrypoint_ownership_classification(self, tmp_path: Path) -> None:
        entry = tmp_path / "msryzen"
        assert check_entrypoint_ownership(entry) == "missing"

        entry.write_text("#!/bin/sh\necho foreign\n", encoding="utf-8")
        assert check_entrypoint_ownership(entry) == "foreign"

        entry.write_text(f"#!/usr/bin/env bash\n{ENTRYPOINT_MARKER}\nexec true\n", encoding="utf-8")
        assert check_entrypoint_ownership(entry) == "ours"

        link = tmp_path / "msryzen-link"
        link.symlink_to(entry)
        assert check_entrypoint_ownership(link) == "foreign"

    def test_version_prints_product_version_digest_and_vendor_notices(self, tmp_path: Path) -> None:
        paths = make_test_paths(tmp_path)
        rt = make_fake_runtime(paths.data_dir, name="runtime-0.2.0-beta.1-112233445566")
        (rt.root / "bundle.json").write_text(
            json.dumps({"bundle_version": "0.2.0-beta.1", "digest": "112233445566"}),
            encoding="utf-8",
        )
        out = io.StringIO()
        err = io.StringIO()
        rc = cmd_version(paths, deps=InstallerDeps(out=out, err=err))
        assert rc == 0
        text = out.getvalue()
        assert "0.2.0-beta.1" in text
        assert "112233445566" in text
        for vendor in ("Thermo Fisher Scientific", "Bruker", "AB SCIEX", "Waters", "Shimadzu", "Agilent"):
            assert vendor in text

    def test_version_fails_closed_on_corrupt_current_json(self, tmp_path: Path) -> None:
        paths = make_test_paths(tmp_path)
        paths.data_dir.mkdir(parents=True, exist_ok=True)
        (paths.data_dir / "current.json").write_text("{corrupt", encoding="utf-8")
        out = io.StringIO()
        err = io.StringIO()
        assert cmd_version(paths, deps=InstallerDeps(out=out, err=err)) == 1
        assert "corrupt" in err.getvalue().lower()

    def test_vendor_license_prompt_lists_deduplicated_vendor_eulas_only(self, tmp_path: Path) -> None:
        raw = _sample_release_dict()
        raw["modules"] = {
            "informed-proteomics": {
                "version": "1.1.7867",
                "digest": "aa11bb22cc33",
                "depends": [],
                "default": True,
                "payload": {"file": "ip.tar.gz", "size": 10, "sha256": _SHA_A},
                "vendor_licenses": ["thermo"],
                "tools": {
                    "pbfgen": {
                        "version": "1.1.7867",
                        "license": "BSD-2-Clause",
                        "license_file": "licenses/informed-proteomics-BSD-2-Clause.txt",
                    },
                    "promex": {
                        "version": "1.1.7867",
                        "license": "BSD-2-Clause",
                        "license_file": "licenses/informed-proteomics-BSD-2-Clause.txt",
                    },
                    "mspathfindert": {
                        "version": "1.1.7867",
                        "license": "BSD-2-Clause",
                        "license_file": "licenses/informed-proteomics-BSD-2-Clause.txt",
                    },
                },
            },
            "topdown": {
                "version": "1.8.1+openms-3.5.0+pwiz-3.0.26058",
                "digest": "dd44ee55ff66",
                "depends": [],
                "default": True,
                "payload": {"file": "td.tar.gz", "size": 20, "sha256": _SHA_B},
                "vendor_licenses": ["thermo", "agilent", "bruker", "sciex", "waters", "shimadzu"],
                "tools": {
                    "msconvert": {
                        "version": "3.0.26058",
                        "license": "Apache-2.0",
                        "license_file": "licenses/proteowizard-Apache-2.0.txt",
                    },
                    "topfd": {
                        "version": "1.8.1",
                        "license": "Apache-2.0",
                        "license_file": "licenses/toppic-LICENSE",
                    },
                    "flashdeconv": {
                        "version": "3.5.0",
                        "license": "BSD-3-Clause",
                        "license_file": "licenses/openms-BSD-3-Clause.txt",
                    },
                },
            },
        }
        manifest = parse_release_manifest(raw)
        mods = [manifest.modules["informed-proteomics"], manifest.modules["topdown"]]
        banner = format_vendor_license_prompt(
            mods,
            data_dir=tmp_path / "data",
            runtime_name=manifest.runtime_dir_name,
        )
        for oss_file in (
            "informed-proteomics-BSD-2-Clause.txt",
            "proteowizard-Apache-2.0.txt",
            "toppic-LICENSE",
            "openms-BSD-3-Clause.txt",
        ):
            assert oss_file not in banner
        for vendor in ("thermo", "agilent", "bruker", "sciex", "waters", "shimadzu"):
            assert banner.count(f"  * {vendor}:") == 1
        assert str(tmp_path / "data" / "modules" / "informed-proteomics-aa11bb22cc33" / "licenses") in banner
        assert str(tmp_path / "data" / "modules" / "topdown-dd44ee55ff66" / "licenses") in banner
        assert "THIRD-PARTY-NOTICES.txt" in banner

