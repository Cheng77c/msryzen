"""Unit and attack-list tests for ``msryzen tools import`` and restricted tool listing."""
from __future__ import annotations

import errno
import hashlib
import io
import json
import os
import stat
import tarfile
import tomllib
import zipfile
from pathlib import Path
from typing import Any

import pytest

from deploy.linux.assemble_test_release import DummyModuleSpec, create_dummy_module, pack_deterministic_tar_gz
from tests.launcher.conftest import make_test_paths
from topdown_agent.launcher import cli, tool_import
from topdown_agent.launcher.config_gen import GENERATED_TOOL_SERVICE_TOML, generate_tool_service_config
from topdown_agent.launcher.generations import (
    INSTALL_LOCK_FILENAME,
    GenerationPointer,
    InstallSource,
    read_installed_modules,
    write_current_pointer,
    write_install_source,
    write_installed_modules,
)
from topdown_agent.launcher.installer import InstallerDeps, stage_and_install_runtime
from topdown_agent.launcher.lifecycle import cmd_tools_list
from topdown_agent.launcher.manifest import parse_release_manifest
from topdown_agent.launcher.paths import LauncherError, load_current_runtime
from topdown_agent.launcher.ports import PortSet
from topdown_agent.launcher.state import LauncherStatus, SupervisorPhase, write_status
from topdown_agent.launcher.tool_import import (
    ToolsImportOptions,
    cmd_tools_import,
    import_restricted_tool,
    imported_restricted_version,
)
from topdown_agent.platform_layer import file_lock, launcher_posix
from topdown_agent.service import registry, tool_settings, tool_supply
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _create_java21_module(release_dir: Path) -> dict[str, Any]:
    """Create a minimal java21 module tarball and fragment with an executable stub java."""
    stage = release_dir / ".java21-stage"
    java_bin = stage / "java" / "bin" / "java"
    java_bin.parent.mkdir(parents=True, exist_ok=True)
    java_bin.write_text("#!/bin/sh\necho 'openjdk 21.0.9'\n", encoding="utf-8")
    java_bin.chmod(0o755)
    lic = stage / "licenses" / "openjdk.txt"
    lic.parent.mkdir(parents=True, exist_ok=True)
    lic.write_text("GPL-2.0-with-classpath-exception\n", encoding="utf-8")

    # Content digest mirrors module_tool.py (first 12 hex of sorted file hashes).
    canonical = "".join(
        f"F\t{p.relative_to(stage).as_posix()}\t{_sha256(p.read_bytes())}\n"
        for p in sorted(stage.rglob("*"))
        if p.is_file()
    )
    digest = _sha256(canonical.encode("utf-8"))[:12]
    manifest = {
        "schema": 1,
        "name": "java21",
        "version": "21.0.9",
        "digest": digest,
        "depends": [],
        "default": False,
        "vendor_licenses": [],
        "conda_envs": [],
        "roots": {},
        "env": {},
        "env_paths": {"JAVA_HOME": "java"},
        "runtimes": {"java": {"binary": "java/bin/java", "version": "21.0.9"}},
        "tools": {},
    }
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tar_name = f"java21-{digest}.tar.gz"
    size, sha = pack_deterministic_tar_gz(stage, release_dir / tar_name)
    for item in sorted(stage.rglob("*"), reverse=True):
        item.unlink() if item.is_file() else item.rmdir()
    stage.rmdir()
    return {
        "version": "21.0.9",
        "digest": digest,
        "depends": [],
        "default": False,
        "payload": {"file": tar_name, "size": size, "sha256": sha},
        "vendor_licenses": [],
        "tools": {"java": {"version": "21.0.9", "license": "GPL-2.0-CE", "license_file": "licenses/openjdk.txt"}},
    }


def _seed_release(
    tmp_path: Path,
    *,
    restricted: dict[str, Any],
    modules: dict[str, Any] | None = None,
    version: str = "0.2.0",
) -> tuple[Any, Path, dict[str, Any]]:
    paths = make_test_paths(tmp_path / "xdg")
    rel_dir = tmp_path / f"release-{version}"
    rel_dir.mkdir(parents=True, exist_ok=True)

    stage = rel_dir / ".rt-stage"
    files = {
        "core/bin/python": "#!/bin/sh\n",
        "core/bin/node": "#!/bin/sh\n",
        "core/bin/initdb": "#!/bin/sh\n",
        "core/bin/pg_ctl": "#!/bin/sh\n",
        "core/bin/pg_isready": "#!/bin/sh\n",
        "core/bin/createdb": "#!/bin/sh\n",
        "core/bin/psql": "#!/bin/sh\n",
        "viewer-env/bin/python": "#!/bin/sh\n",
        "chatui/server.js": "// stub\n",
        "viewer/back/viewer_spa.py": "# stub\n",
        "viewer/front/dist/index.html": "<html></html>\n",
        "viewer/schema.sql": "CREATE TABLE t(id INT);\n",
        "app/VERSION": f"{version}\n",
        "app/tool_service.toml": "[tools]\n",
        "app/langgraph.json": json.dumps({"dependencies": ["."], "graphs": {"topdown_agent": "./s.py:g"}}),
    }
    for rel, content in files.items():
        p = stage / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    archives: list[dict[str, Any]] = []
    arc_hashes: dict[str, str] = {}
    for comp in ("app", "chatui", "core", "viewer-env", "viewer"):
        fname = f"{comp}.tar.gz"
        size, sha = pack_deterministic_tar_gz(stage / comp, rel_dir / fname)
        arc_hashes[fname] = sha
        archives.append({"file": fname, "size": size, "sha256": sha})

    canonical = "".join(f"{arc_hashes[n]}  {n}\n" for n in sorted(arc_hashes))
    digest = _sha256(canonical.encode("utf-8"))[:12]
    bundle_text = json.dumps({"schema": 1, "bundle_version": version, "digest": digest, "source_commit": "0" * 40})
    (stage / "bundle.json").write_text(bundle_text + "\n", encoding="utf-8")
    (rel_dir / "bundle.json").write_text(bundle_text + "\n", encoding="utf-8")
    sha_lines = [
        f"{_sha256(p.read_bytes())}  {p.relative_to(stage).as_posix()}\n"
        for p in sorted(stage.rglob("*"))
        if p.is_file()
    ]
    (rel_dir / "files.sha256").write_text("".join(sha_lines), encoding="utf-8")
    for extra in ("bundle.json", "files.sha256"):
        ep = rel_dir / extra
        archives.append({"file": extra, "size": ep.stat().st_size, "sha256": _sha256(ep.read_bytes())})

    mods = modules if modules is not None else {"java21": _create_java21_module(rel_dir)}
    rel_obj: dict[str, Any] = {
        "schema": 1,
        "product_version": version,
        "source_commit": "0" * 40,
        "runtime": {"digest": digest, "archives": archives},
        "modules": mods,
        "restricted": restricted,
    }
    (rel_dir / "release.json").write_text(json.dumps(rel_obj, indent=2) + "\n", encoding="utf-8")
    for item in sorted(stage.rglob("*"), reverse=True):
        item.unlink() if item.is_file() else item.rmdir()
    stage.rmdir()

    manifest = parse_release_manifest(rel_obj)
    deps = InstallerDeps(out=io.StringIO(), err=io.StringIO(), conda_unpack_fn=lambda _p: None)
    stage_and_install_runtime(manifest, rel_obj, InstallSource(offline_dir=str(rel_dir)), paths.data_dir, deps=deps)
    write_current_pointer(paths.data_dir, GenerationPointer(current=manifest.runtime_dir_name))
    write_installed_modules(paths.data_dir, {})
    write_install_source(paths.data_dir, InstallSource(offline_dir=str(rel_dir)))
    return paths, rel_dir, rel_obj


def _msfragger_restricted(
    jar_bytes: bytes,
    *,
    version: str = "4.4",
    requires: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "msfragger": {
            "version": version,
            "acquire": "import",
            "accepted_sha256": [_sha256(jar_bytes)],
            "requires": ["java21"] if requires is None else requires,
            "license_url": "https://msfragger-upgrader.nesvilab.org/upgrader/LICENSE-ACADEMIC.pdf",
            "official_url": "https://msfragger.nesvilab.org/",
        }
    }


def _make_zip(path: Path, entries: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, data in entries.items():
            zf.writestr(rel, data)
    return path


class TestRestrictedToolImport:
    def test_whitelist_match_unpacks_installs_runtime_and_registers_live_supply(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        tool_supply._reset_for_tests()
        jar_bytes = b"PK\x03\x04fake-msfragger-4.4-jar-content"
        paths, rel_dir, _ = _seed_release(tmp_path, restricted=_msfragger_restricted(jar_bytes))
        ws = tmp_path / "workspace"
        ws.mkdir()
        monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
        monkeypatch.setenv("STUDIO_STATE_DIR", str(paths.state_dir))

        # Build initial tool_service.toml BEFORE java21 is installed (simulating live backend startup).
        rt = load_current_runtime(paths.data_dir)
        cfg_path = generate_tool_service_config(rt, paths)
        monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg_path))
        svc = ToolService.from_config_file(cfg_path, verify_binaries=False)
        assert "java" not in svc.config.runtimes

        # Before import: tools list reports not imported with official + license URLs.
        list_before = io.StringIO()
        assert cmd_tools_list(paths, deps=InstallerDeps(out=list_before, err=io.StringIO())) == 0
        before_text = list_before.getvalue()
        assert "msfragger" in before_text
        assert "not imported" in before_text
        assert "https://msfragger.nesvilab.org/" in before_text
        assert "LICENSE-ACADEMIC.pdf" in before_text

        # Import zip archive containing top-level dir + ext/ companion files.
        archive = _make_zip(
            tmp_path / "MSFragger-4.4.zip",
            {
                "MSFragger-4.4/MSFragger-4.4.jar": jar_bytes,
                "MSFragger-4.4/ext/bruker/redist.txt": b"bruker\n",
            },
        )
        out, err = io.StringIO(), io.StringIO()
        rc = cmd_tools_import(
            paths,
            ToolsImportOptions(source=str(archive), accept_license=True),
            deps=InstallerDeps(out=out, err=err, conda_unpack_fn=lambda _p: None),
            reload_backend_fn=lambda _p, _t: True,
        )
        assert rc == 0, err.getvalue()
        expected_dir = paths.data_dir / "tools" / "msfragger-4.4"
        expected_jar = expected_dir / "MSFragger-4.4.jar"
        assert expected_jar.is_file()
        assert (expected_dir / "ext" / "bruker" / "redist.txt").is_file()

        # Required runtime module java21 was installed automatically.
        installed = read_installed_modules(paths.data_dir)
        assert "java21" in installed
        parsed_toml = tomllib.loads((paths.run_dir / GENERATED_TOOL_SERVICE_TOML).read_text(encoding="utf-8"))
        assert "java" in parsed_toml["supply"]

        # Existing ToolService instance picks up both tool-settings.json AND updated [supply] java live!
        spec = TOOL_SPECS["msfragger-closed"]
        sup = svc.supply(spec)
        assert sup.state == tool_supply.CONFIGURED
        assert sup.binary == str(expected_jar)
        assert sup.launcher == parsed_toml["supply"]["java"]
        avail = registry.availability(spec, svc.locate)
        assert avail.available is True

        # tools list now reports imported (4.4).
        list_after = io.StringIO()
        assert cmd_tools_list(paths, deps=InstallerDeps(out=list_after, err=io.StringIO())) == 0
        assert "imported (4.4)" in list_after.getvalue()
        assert imported_restricted_version(paths, "msfragger") == "4.4"
        assert str(rel_dir)

    def test_whitelist_mismatch_refuses_and_lists_supported_versions_red_check(self, tmp_path: Path) -> None:
        """T-5 red check: unknown sha256 must be refused with supported versions listed."""
        jar_bytes = b"PK\x03\x04official-msfragger-4.4"
        paths, _, _ = _seed_release(tmp_path, restricted=_msfragger_restricted(jar_bytes))
        bogus_jar = tmp_path / "MSFragger-9.9.jar"
        bogus_jar.write_bytes(b"PK\x03\x04unrecognized-version")

        out, err = io.StringIO(), io.StringIO()
        rc = cmd_tools_import(paths, ToolsImportOptions(source=str(bogus_jar)), deps=InstallerDeps(out=out, err=err))
        assert rc == 1
        assert "msfragger 4.4" in err.getvalue()
        assert not (paths.data_dir / "tools").exists()

    def test_reimport_same_version_is_idempotent(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        jar_bytes = b"PK\x03\x04msfragger-4.4-idempotent"
        paths, _, _ = _seed_release(tmp_path, restricted=_msfragger_restricted(jar_bytes))
        monkeypatch.setenv("STUDIO_STATE_DIR", str(paths.state_dir))
        jar_file = tmp_path / "MSFragger-4.4.jar"
        jar_file.write_bytes(jar_bytes)
        deps = InstallerDeps(out=io.StringIO(), err=io.StringIO(), conda_unpack_fn=lambda _p: None)

        res1 = import_restricted_tool(paths, ToolsImportOptions(source=str(jar_file), accept_license=True), deps=deps)
        marker = res1.install_dir / ".keep-marker"
        marker.write_text("untouched", encoding="utf-8")

        res2 = import_restricted_tool(paths, ToolsImportOptions(source=str(jar_file), accept_license=True), deps=deps)
        assert res2.install_dir == res1.install_dir
        assert res2.binary_path == res1.binary_path
        assert res2.installed_modules == ()
        assert marker.is_file()

    def test_import_second_version_coexists_and_updates_registration(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        jar_v1 = b"PK\x03\x04msfragger-4.4-bytes"
        jar_v2 = b"PK\x03\x04msfragger-4.5-bytes"
        paths, _, rel_obj = _seed_release(tmp_path, restricted=_msfragger_restricted(jar_v1, version="4.4"))
        monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "ws"))
        monkeypatch.setenv("STUDIO_STATE_DIR", str(paths.state_dir))
        deps = InstallerDeps(out=io.StringIO(), err=io.StringIO(), conda_unpack_fn=lambda _p: None)

        f1 = tmp_path / "MSFragger-4.4.jar"
        f1.write_bytes(jar_v1)
        res1 = import_restricted_tool(paths, ToolsImportOptions(source=str(f1), accept_license=True), deps=deps)
        assert imported_restricted_version(paths, "msfragger") == "4.4"

        # Update active release manifest to version 4.5 and import second version.
        rt_dir = paths.data_dir / f"runtime-0.2.0-{rel_obj['runtime']['digest']}"
        rel_obj["restricted"] = _msfragger_restricted(jar_v2, version="4.5")
        (rt_dir / "release.json").write_text(json.dumps(rel_obj, indent=2) + "\n", encoding="utf-8")

        f2 = tmp_path / "MSFragger-4.5.jar"
        f2.write_bytes(jar_v2)
        res2 = import_restricted_tool(paths, ToolsImportOptions(source=str(f2), accept_license=True), deps=deps)
        assert res1.install_dir.is_dir()
        assert res2.install_dir.is_dir()
        assert res2.install_dir.name == "msfragger-4.5"
        assert tool_settings.read_paths()["msfragger-closed"] == str(res2.binary_path)
        assert imported_restricted_version(paths, "msfragger") == "4.5"

    def test_import_while_services_running_regenerates_config_and_triggers_redetect(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        jar_bytes = b"PK\x03\x04msfragger-4.4-live"
        paths, _, _ = _seed_release(tmp_path, restricted=_msfragger_restricted(jar_bytes))
        paths.run_dir.mkdir(parents=True, exist_ok=True)
        paths.token_file.write_text("secret-token-123\n", encoding="utf-8")
        st = LauncherStatus(
            phase=SupervisorPhase.RUNNING,
            supervisor_pid=os.getpid(),
            supervisor_pgid=os.getpid(),
            supervisor_start_ticks=1,
            supervisor_boot_id="boot",
            supervisor_pid_ns=1,
            runtime_name="rt",
            workspace=str(tmp_path / "ws"),
            ports=PortSet(base=51000, frontend=51003, backend=51004, viewer=51005),
            pg_sock_dir=str(paths.pg_sock_dir),
            started_at="2026-12-02T00:00:00Z",
            updated_at="2026-12-02T00:00:00Z",
            services={},
        )
        write_status(paths.status_file, st)
        monkeypatch.setattr(launcher_posix, "is_instance_locked", lambda _p: True)

        called: list[tuple[int, str]] = []

        def fake_reload(port: int, token: str) -> bool:
            called.append((port, token))
            return True

        jar_file = tmp_path / "MSFragger-4.4.jar"
        jar_file.write_bytes(jar_bytes)
        deps = InstallerDeps(out=io.StringIO(), err=io.StringIO(), conda_unpack_fn=lambda _p: None)
        res = import_restricted_tool(
            paths,
            ToolsImportOptions(source=str(jar_file), accept_license=True),
            deps=deps,
            reload_backend_fn=fake_reload,
        )
        assert res.reloaded_backend is True
        assert called == [(51004, "secret-token-123")]
        assert (paths.run_dir / GENERATED_TOOL_SERVICE_TOML).is_file()

    def test_missing_runtime_reports_broken_clearly_in_supply(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        tool_supply._reset_for_tests()
        jar_bytes = b"PK\x03\x04msfragger-no-java"
        paths, _, _ = _seed_release(tmp_path, restricted=_msfragger_restricted(jar_bytes, requires=[]))
        ws = tmp_path / "ws-no-java"
        ws.mkdir()
        monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
        monkeypatch.setenv("STUDIO_STATE_DIR", str(paths.state_dir))
        monkeypatch.delenv("TOOL_SERVICE_CONFIG", raising=False)
        monkeypatch.setattr(tool_supply.shutil, "which", lambda _cmd: None)

        jar_file = tmp_path / "MSFragger-4.4.jar"
        jar_file.write_bytes(jar_bytes)
        deps = InstallerDeps(out=io.StringIO(), err=io.StringIO(), conda_unpack_fn=lambda _p: None)
        import_restricted_tool(paths, ToolsImportOptions(source=str(jar_file), accept_license=True), deps=deps)

        svc = ToolService()
        sup = svc.supply(TOOL_SPECS["msfragger-closed"])
        assert sup.state == tool_supply.BROKEN
        assert sup.reason and "Java" in sup.reason

    def test_cli_parser_registers_tools_import(self) -> None:
        parser = cli.build_parser()
        args = parser.parse_args(
            ["tools", "import", "/tmp/MSFragger-4.4.zip", "--offline", "/tmp/rel", "--accept-license"]
        )
        assert args.command == "tools"
        assert args.tools_command == "import"
        assert args.source == "/tmp/MSFragger-4.4.zip"
        assert args.offline == "/tmp/rel"
        assert args.accept_license is True

    def test_import_refuses_without_license_consent_before_copying_red_check(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """T-5 red check: non-interactive import without --accept-license refuses before copying."""
        jar_bytes = b"PK\x03\x04msfragger-consent-refuse"
        paths, _, _ = _seed_release(tmp_path, restricted=_msfragger_restricted(jar_bytes))
        monkeypatch.setenv("STUDIO_STATE_DIR", str(paths.state_dir))
        jar_file = tmp_path / "MSFragger-4.4.jar"
        jar_file.write_bytes(jar_bytes)

        out, err = io.StringIO(), io.StringIO()
        deps = InstallerDeps(out=out, err=err, is_tty=lambda: False, conda_unpack_fn=lambda _p: None)
        rc = cmd_tools_import(paths, ToolsImportOptions(source=str(jar_file)), deps=deps)
        assert rc == 1
        banner = out.getvalue()
        assert "MSFragger 4.4" in banner
        assert "University of Michigan academic license" in banner
        assert "LICENSE-ACADEMIC.pdf" in banner
        assert "https://msfragger.nesvilab.org/" in banner
        assert "--accept-license" in err.getvalue()
        assert not (paths.data_dir / "tools").exists()
        assert read_installed_modules(paths.data_dir) == {}
        assert not (paths.state_dir / "registry" / "tool-settings.json").exists()

    @pytest.mark.parametrize("reply", ["n\n", "\n"])
    def test_import_interactive_decline_or_default_no_refuses_before_copying(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        reply: str,
    ) -> None:
        jar_bytes = b"PK\x03\x04msfragger-interactive-no"
        paths, _, _ = _seed_release(tmp_path, restricted=_msfragger_restricted(jar_bytes))
        monkeypatch.setenv("STUDIO_STATE_DIR", str(paths.state_dir))
        archive = _make_zip(tmp_path / "MSFragger-4.4.zip", {"MSFragger-4.4/MSFragger-4.4.jar": jar_bytes})

        out, err = io.StringIO(), io.StringIO()
        deps = InstallerDeps(
            out=out,
            err=err,
            in_stream=io.StringIO(reply),
            is_tty=lambda: True,
            conda_unpack_fn=lambda _p: None,
        )
        rc = cmd_tools_import(paths, ToolsImportOptions(source=str(archive)), deps=deps)
        assert rc == 1
        assert "[y/N]:" in out.getvalue()
        assert not (paths.data_dir / "tools").exists()
        assert read_installed_modules(paths.data_dir) == {}
        assert not (paths.state_dir / "registry" / "tool-settings.json").exists()

    def test_import_interactive_accept_records_license_confirmation(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        jar_bytes = b"PK\x03\x04msfragger-interactive-yes"
        paths, _, _ = _seed_release(tmp_path, restricted=_msfragger_restricted(jar_bytes))
        monkeypatch.setenv("STUDIO_STATE_DIR", str(paths.state_dir))
        jar_file = tmp_path / "MSFragger-4.4.jar"
        jar_file.write_bytes(jar_bytes)

        out, err = io.StringIO(), io.StringIO()
        deps = InstallerDeps(
            out=out,
            err=err,
            in_stream=io.StringIO("y\n"),
            is_tty=lambda: True,
            conda_unpack_fn=lambda _p: None,
        )
        rc = cmd_tools_import(paths, ToolsImportOptions(source=str(jar_file)), deps=deps)
        assert rc == 0, err.getvalue()
        assert "[y/N]:" in out.getvalue()
        state_reg = paths.state_dir / "registry"
        assert tool_settings.read_licenses(state_reg)["msfragger-closed"]["confirmed"] is True

    def test_missing_runtime_message_uses_managed_config_property(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        tool_supply._reset_for_tests()
        jar_bytes = b"PK\x03\x04msfragger-managed-remedy"
        paths, _, _ = _seed_release(tmp_path, restricted=_msfragger_restricted(jar_bytes, requires=[]))
        ws = tmp_path / "ws-managed"
        ws.mkdir()
        monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
        monkeypatch.setenv("STUDIO_STATE_DIR", str(paths.state_dir))
        monkeypatch.setattr(tool_supply.shutil, "which", lambda _cmd: None)

        rt = load_current_runtime(paths.data_dir)
        cfg_path = generate_tool_service_config(rt, paths)
        monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg_path))

        jar_file = tmp_path / "MSFragger-4.4.jar"
        jar_file.write_bytes(jar_bytes)
        deps = InstallerDeps(out=io.StringIO(), err=io.StringIO(), conda_unpack_fn=lambda _p: None)
        import_restricted_tool(paths, ToolsImportOptions(source=str(jar_file), accept_license=True), deps=deps)

        svc = ToolService.from_config_file(cfg_path, verify_binaries=False)
        sup = svc.supply(TOOL_SPECS["msfragger-closed"])
        assert sup.state == tool_supply.BROKEN
        assert sup.reason and "msryzen tools install java21" in sup.reason

        dll_file = tmp_path / "MaxQuantCmd.dll"
        dll_file.write_bytes(b"fake-dll")
        _, dll_prob = tool_supply._launcher_for(str(dll_file), {"java": False, "dotnet": False}, {}, "maxquant")
        assert dll_prob and "msryzen tools install dotnet8" in dll_prob

        # Non-managed config (no [supply.runtime_modules]) keeps the generic remedy (D6).
        plain_cfg = tmp_path / "plain.toml"
        plain_cfg.write_text("[supply]\nbundled = []\n", encoding="utf-8")
        monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(plain_cfg))
        tool_supply._reset_for_tests()
        _, plain_java = tool_supply._launcher_for(
            str(jar_file), {"java": False, "dotnet": False}, {}, "msfragger-closed"
        )
        assert plain_java == "缺少 Java 运行环境：该工具是 Java 程序，请先安装 Java 后重新检测"
        _, plain_dll = tool_supply._launcher_for(str(dll_file), {"java": False, "dotnet": False}, {}, "maxquant")
        assert plain_dll and "请先安装后重新检测" in plain_dll and "msryzen" not in plain_dll

    def test_diann_versioned_linux_binary_discovered_and_validated(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from topdown_agent.service import tool_discovery

        diann_dir = tmp_path / "diann"
        diann_dir.mkdir()
        diann_bin = diann_dir / "diann-1.8.1.8"
        diann_bin.write_bytes(b"#!/bin/sh\nexit 0\n")
        diann_bin.chmod(0o755)

        src = tool_discovery.PosixSource()
        monkeypatch.setattr(src, "path_dirs", lambda: [])
        monkeypatch.setattr(src, "common_dirs", lambda: [str(diann_dir)])
        found = tool_discovery.discover(src)
        diann_hits = [c for c in found if c.tool == "diann"]
        assert len(diann_hits) == 1
        assert diann_hits[0].version == "1.8.1.8"
        assert diann_hits[0].version_source == "file_name"

        real, why = tool_supply.validate_path(TOOL_SPECS["diann"], str(diann_bin))
        assert why is None
        assert real == str(diann_bin.resolve())


class TestRestrictedImportAttacks:
    def test_attack_zip_path_traversal_rejected(self, tmp_path: Path) -> None:
        jar_bytes = b"PK\x03\x04msfragger-trav"
        paths, _, _ = _seed_release(tmp_path, restricted=_msfragger_restricted(jar_bytes))
        bad_zip = _make_zip(
            tmp_path / "evil.zip",
            {"../escape.txt": b"pwned", "MSFragger-4.4.jar": jar_bytes},
        )
        with pytest.raises(LauncherError, match="unsafe path"):
            import_restricted_tool(paths, ToolsImportOptions(source=str(bad_zip)))
        assert not (paths.data_dir / "escape.txt").exists()
        assert not (paths.data_dir / "tools").exists()

    def test_attack_zip_symlink_rejected(self, tmp_path: Path) -> None:
        jar_bytes = b"PK\x03\x04msfragger-sym"
        paths, _, _ = _seed_release(tmp_path, restricted=_msfragger_restricted(jar_bytes))
        bad_zip = tmp_path / "symlink.zip"
        with zipfile.ZipFile(bad_zip, "w") as zf:
            info = zipfile.ZipInfo("link-out")
            info.create_system = 3
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(info, "/etc/passwd")
            zf.writestr("MSFragger-4.4.jar", jar_bytes)
        with pytest.raises(LauncherError, match="symlink"):
            import_restricted_tool(paths, ToolsImportOptions(source=str(bad_zip)))
        assert not (paths.data_dir / "tools").exists()

    def test_attack_tar_traversal_and_symlink_rejected(self, tmp_path: Path) -> None:
        jar_bytes = b"PK\x03\x04msfragger-tar"
        paths, _, _ = _seed_release(tmp_path, restricted=_msfragger_restricted(jar_bytes))

        trav_tar = tmp_path / "trav.tar.gz"
        with tarfile.open(trav_tar, "w:gz") as tf:
            ti = tarfile.TarInfo("../escape.txt")
            ti.size = 3
            tf.addfile(ti, io.BytesIO(b"bad"))
        with pytest.raises(LauncherError, match="unsafe path"):
            import_restricted_tool(paths, ToolsImportOptions(source=str(trav_tar)))

        sym_tar = tmp_path / "sym.tar.gz"
        with tarfile.open(sym_tar, "w:gz") as tf:
            ti = tarfile.TarInfo("evil-link")
            ti.type = tarfile.SYMTYPE
            ti.linkname = "/etc/passwd"
            tf.addfile(ti)
        with pytest.raises(LauncherError, match="symlink"):
            import_restricted_tool(paths, ToolsImportOptions(source=str(sym_tar)))

    def test_attack_directory_with_symlink_rejected(self, tmp_path: Path) -> None:
        jar_bytes = b"PK\x03\x04msfragger-dir-sym"
        paths, _, _ = _seed_release(tmp_path, restricted=_msfragger_restricted(jar_bytes))
        src_dir = tmp_path / "src-dir"
        src_dir.mkdir()
        (src_dir / "MSFragger-4.4.jar").write_bytes(jar_bytes)
        (src_dir / "leak").symlink_to("/etc/passwd")
        with pytest.raises(LauncherError, match="symlink"):
            import_restricted_tool(paths, ToolsImportOptions(source=str(src_dir)))

    def test_attack_whitelist_sha_of_different_tool_rejected(self, tmp_path: Path) -> None:
        msf_bytes = b"PK\x03\x04msfragger-real"
        iq_bytes = b"PK\x03\x04ionquant-real"
        restricted = {
            **_msfragger_restricted(msf_bytes),
            "ionquant": {
                "version": "1.11.20",
                "acquire": "import",
                "accepted_sha256": [_sha256(iq_bytes)],
                "requires": ["java21"],
                "license_url": "https://msfragger-upgrader.nesvilab.org/ionquant/LICENSE-ACADEMIC.pdf",
                "official_url": "https://ionquant.nesvilab.org/",
            },
        }
        paths, _, _ = _seed_release(tmp_path, restricted=restricted)

        # Standalone IonQuant JAR renamed to MSFragger-4.4.jar must be rejected.
        spoofed = tmp_path / "MSFragger-4.4.jar"
        spoofed.write_bytes(iq_bytes)
        with pytest.raises(LauncherError, match="does not match expected pattern"):
            import_restricted_tool(paths, ToolsImportOptions(source=str(spoofed)))

        # Same spoofing inside a zip archive must also be rejected.
        spoofed_zip = _make_zip(tmp_path / "MSFragger-4.4.zip", {"MSFragger-4.4/MSFragger-4.4.jar": iq_bytes})
        with pytest.raises(LauncherError, match="does not match expected pattern"):
            import_restricted_tool(paths, ToolsImportOptions(source=str(spoofed_zip)))

    def test_attack_corrupted_archive_rejected_cleanly(self, tmp_path: Path) -> None:
        jar_bytes = b"PK\x03\x04msfragger-corrupt"
        paths, _, _ = _seed_release(tmp_path, restricted=_msfragger_restricted(jar_bytes))
        bad_zip = tmp_path / "broken.zip"
        bad_zip.write_bytes(b"not-a-valid-zip-file")
        with pytest.raises(LauncherError, match="corrupted"):
            import_restricted_tool(paths, ToolsImportOptions(source=str(bad_zip)))
        assert not [p for p in paths.data_dir.iterdir() if p.name.startswith(".import-stage.")]

    def test_attack_disk_full_cleans_up_staging(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        jar_bytes = b"PK\x03\x04msfragger-enospc"
        paths, _, _ = _seed_release(tmp_path, restricted=_msfragger_restricted(jar_bytes))
        jar_file = tmp_path / "MSFragger-4.4.jar"
        jar_file.write_bytes(jar_bytes)

        def fail_enospc(*_args: Any, **_kwargs: Any) -> None:
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(tool_import.shutil, "copy2", fail_enospc)
        with pytest.raises(LauncherError, match="insufficient disk space"):
            import_restricted_tool(paths, ToolsImportOptions(source=str(jar_file), accept_license=True))
        assert not (paths.data_dir / "tools").exists()
        assert not [p for p in paths.data_dir.iterdir() if p.name.startswith(".import-stage.")]

    def test_tool_settings_state_registry_merge_and_clear(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ws = tmp_path / "ws"
        state = tmp_path / "state"
        ws.mkdir()
        state.mkdir()
        monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
        monkeypatch.setenv("STUDIO_STATE_DIR", str(state))

        state_reg = state / "registry"
        tool_settings.set_path("msfragger-closed", "/tools/msfragger-4.4/MSFragger-4.4.jar", root=state_reg)
        tool_settings.set_license("msfragger-closed", True, root=state_reg)
        assert tool_settings.read_paths()["msfragger-closed"] == "/tools/msfragger-4.4/MSFragger-4.4.jar"
        assert tool_settings.read_licenses()["msfragger-closed"]["confirmed"] is True

        # Workspace override wins over state-dir entry.
        tool_settings.set_path("msfragger-closed", "/custom/MSFragger-4.4.jar")
        assert tool_settings.read_paths()["msfragger-closed"] == "/custom/MSFragger-4.4.jar"

        # Clearing path via UI (root=None, path=None) clears both workspace and state fallback.
        tool_settings.set_path("msfragger-closed", None)
        assert "msfragger-closed" not in tool_settings.read_paths()
        assert create_dummy_module is not None and DummyModuleSpec is not None


class TestRestrictedLinkMode:
    def test_cli_parser_supports_tools_import_link_flag(self) -> None:
        parser = cli.build_parser()
        args = parser.parse_args(["tools", "import", "/opt/MSFragger-4.4.jar", "--link", "--accept-license"])
        assert args.command == "tools"
        assert args.tools_command == "import"
        assert args.link is True
        assert args.accept_license is True

    def test_link_single_file_registers_in_place_ignores_sibling_bak_symlink_and_installs_runtime(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        jar_bytes = b"PK\x03\x04msfragger-link-single"
        paths, _, _ = _seed_release(tmp_path, restricted=_msfragger_restricted(jar_bytes))
        monkeypatch.setenv("STUDIO_STATE_DIR", str(paths.state_dir))

        opt_dir = tmp_path / "opt-msfragger"
        opt_dir.mkdir()
        jar_path = opt_dir / "MSFragger-4.4.jar"
        jar_path.write_bytes(jar_bytes)
        (opt_dir / "MSFragger-4.3.jar.bak").symlink_to("/etc/passwd")

        deps = InstallerDeps(out=io.StringIO(), err=io.StringIO(), conda_unpack_fn=lambda _p: None)
        res = import_restricted_tool(
            paths,
            ToolsImportOptions(source=str(jar_path), accept_license=True, link=True),
            deps=deps,
        )
        assert res.linked is True
        assert res.binary_path == jar_path.resolve()
        assert res.install_dir == opt_dir.resolve()
        assert not (paths.data_dir / "tools").exists()
        assert "java21" in res.installed_modules
        state_reg = paths.state_dir / "registry"
        assert tool_settings.read_paths(state_reg)["msfragger-closed"] == str(jar_path.resolve())
        assert tool_settings.read_licenses(state_reg)["msfragger-closed"]["confirmed"] is True

    def test_link_directory_registers_in_place_and_rejects_escaping_symlink(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        jar_bytes = b"PK\x03\x04msfragger-link-dir"
        paths, _, _ = _seed_release(tmp_path, restricted=_msfragger_restricted(jar_bytes))
        monkeypatch.setenv("STUDIO_STATE_DIR", str(paths.state_dir))

        good_dir = tmp_path / "good-dir"
        good_dir.mkdir()
        jar_path = good_dir / "MSFragger-4.4.jar"
        jar_path.write_bytes(jar_bytes)
        deps = InstallerDeps(out=io.StringIO(), err=io.StringIO(), conda_unpack_fn=lambda _p: None)
        res = import_restricted_tool(
            paths,
            ToolsImportOptions(source=str(good_dir), accept_license=True, link=True),
            deps=deps,
        )
        assert res.linked is True
        assert res.binary_path == jar_path.resolve()
        assert res.install_dir == good_dir.resolve()
        assert not (paths.data_dir / "tools").exists()

        bad_dir = tmp_path / "bad-dir"
        bad_dir.mkdir()
        (bad_dir / "MSFragger-4.4.jar").write_bytes(jar_bytes)
        (bad_dir / "escape").symlink_to("/etc/passwd")
        with pytest.raises(LauncherError, match="symlink") as exc_escape:
            import_restricted_tool(
                paths,
                ToolsImportOptions(source=str(bad_dir), accept_license=True, link=True),
                deps=deps,
            )
        assert "--link" in str(exc_escape.value) and "file path" in str(exc_escape.value)

        sym_dir = tmp_path / "sym-dir"
        sym_dir.symlink_to(good_dir)
        with pytest.raises(LauncherError, match="symlink"):
            import_restricted_tool(
                paths,
                ToolsImportOptions(source=str(sym_dir), accept_license=True, link=True),
                deps=deps,
            )

    def test_link_rejects_archives_symlink_file_and_lock_contention(self, tmp_path: Path) -> None:
        jar_bytes = b"PK\x03\x04msfragger-link-guards"
        paths, _, _ = _seed_release(tmp_path, restricted=_msfragger_restricted(jar_bytes))
        deps = InstallerDeps(out=io.StringIO(), err=io.StringIO(), conda_unpack_fn=lambda _p: None)

        archive = _make_zip(tmp_path / "MSFragger-4.4.zip", {"MSFragger-4.4/MSFragger-4.4.jar": jar_bytes})
        with pytest.raises(LauncherError, match="archive"):
            import_restricted_tool(
                paths,
                ToolsImportOptions(source=str(archive), accept_license=True, link=True),
                deps=deps,
            )

        real_jar = tmp_path / "real.jar"
        real_jar.write_bytes(jar_bytes)
        sym_jar = tmp_path / "MSFragger-4.4.jar"
        sym_jar.symlink_to(real_jar)
        with pytest.raises(LauncherError, match="symlink"):
            import_restricted_tool(
                paths,
                ToolsImportOptions(source=str(sym_jar), accept_license=True, link=True),
                deps=deps,
            )

        plain_jar = tmp_path / "ok" / "MSFragger-4.4.jar"
        plain_jar.parent.mkdir()
        plain_jar.write_bytes(jar_bytes)
        with (
            file_lock.exclusive(paths.data_dir / INSTALL_LOCK_FILENAME, timeout=1.0),
            pytest.raises(LauncherError, match="already in progress"),
        ):
            import_restricted_tool(
                paths,
                ToolsImportOptions(source=str(plain_jar), accept_license=True, link=True),
                deps=deps,
            )

    def test_expected_tool_mismatch_rejected(self, tmp_path: Path) -> None:
        msf_bytes = b"PK\x03\x04msfragger-exp"
        iq_bytes = b"PK\x03\x04ionquant-exp"
        restricted = {
            **_msfragger_restricted(msf_bytes),
            "ionquant": {
                "version": "1.11.20",
                "acquire": "import",
                "accepted_sha256": [_sha256(iq_bytes)],
                "requires": ["java21"],
                "license_url": "https://ionquant.nesvilab.org/",
                "official_url": "https://ionquant.nesvilab.org/",
            },
        }
        paths, _, _ = _seed_release(tmp_path, restricted=restricted)
        iq_file = tmp_path / "IonQuant-1.11.20.jar"
        iq_file.write_bytes(iq_bytes)
        with pytest.raises(LauncherError, match="expected restricted tool"):
            import_restricted_tool(
                paths,
                ToolsImportOptions(source=str(iq_file), accept_license=True, expected_tool="msfragger"),
            )


def test_format_restricted_license_prompt_reads_frozen_pack_license_for_diann_and_maxquant() -> None:
    from topdown_agent.launcher.manifest import RestrictedToolSpec

    for tool_id, display in (("diann", "DIA-NN"), ("maxquant", "MaxQuant")):
        spec = RestrictedToolSpec(
            name=tool_id,
            version="1.0",
            acquire="import",
            accepted_sha256=(),
            requires=(),
            official_url=f"https://example.org/{tool_id}",
            license_url=f"https://example.org/{tool_id}/license",
        )
        prompt = tool_import.format_restricted_license_prompt(spec)
        assert f"{display} license — third-party terms apply; redistribution prohibited" in prompt
        assert "Restricted third-party software license (see license URL)" not in prompt
