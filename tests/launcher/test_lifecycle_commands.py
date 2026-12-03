"""Unit tests for launcher update/rollback, uninstall, tools list/install, and CLI wiring."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

from deploy.linux.assemble_test_release import DummyModuleSpec, create_dummy_module, pack_deterministic_tar_gz
from tests.launcher.conftest import FakeClock, FakeProcessRunner, make_test_paths
from topdown_agent.config.settings import LauncherEnv
from topdown_agent.launcher import cli
from topdown_agent.launcher.commands import CommandDeps
from topdown_agent.launcher.generations import (
    ENTRYPOINT_MARKER,
    INSTALL_LOCK_FILENAME,
    GenerationPointer,
    InstalledModule,
    entrypoint_path,
    read_current_pointer,
    read_installed_modules,
    write_current_pointer,
    write_installed_modules,
)
from topdown_agent.launcher.installer import InstallerDeps
from topdown_agent.launcher.lifecycle import (
    ToolsInstallOptions,
    UpdateOptions,
    cmd_tools_install,
    cmd_tools_list,
    cmd_uninstall,
    cmd_update,
)
from topdown_agent.launcher.ports import PortSet
from topdown_agent.launcher.state import (
    SERVICE_START_ORDER,
    ExitReason,
    LauncherStatus,
    ServicePhase,
    ServiceRecord,
    SupervisorPhase,
    write_status,
)
from topdown_agent.platform_layer import file_lock


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_stub_tree(tree: Path, version: str, marker_text: str) -> None:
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
        "app/VERSION": f"{version}+000000000000\n",
        "app/marker.txt": marker_text,
        "app/tool_service.toml": "[tools]\n",
        "app/langgraph.json": json.dumps({"dependencies": ["."], "graphs": {"topdown_agent": "./s.py:g"}}),
    }
    for rel, content in files.items():
        p = tree / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


def _build_stub_release(
    release_dir: Path,
    *,
    version: str,
    marker_text: str,
    modules: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Build a tiny valid release directory with 5 core archives + bundle.json + files.sha256."""
    stage = release_dir / ".stage"
    tree = stage / "tree"
    _write_stub_tree(tree, version, marker_text)

    release_dir.mkdir(parents=True, exist_ok=True)
    archive_specs: list[dict[str, Any]] = []
    arc_hashes: dict[str, str] = {}
    for comp in ("app", "chatui", "core", "viewer-env", "viewer"):
        fname = f"{comp}.tar.gz"
        size, sha = pack_deterministic_tar_gz(tree / comp, release_dir / fname)
        arc_hashes[fname] = sha
        archive_specs.append({"file": fname, "size": size, "sha256": sha})

    canonical = "".join(f"{arc_hashes[n]}  {n}\n" for n in sorted(arc_hashes))
    digest = _sha256_bytes(canonical.encode("utf-8"))[:12]
    bundle_obj = {
        "schema": 1,
        "bundle_version": version,
        "runtime_id": f"runtime-{version}-{digest}",
        "digest": digest,
        "source_commit": "0" * 40,
    }
    bundle_text = json.dumps(bundle_obj, indent=2) + "\n"
    (tree / "bundle.json").write_text(bundle_text, encoding="utf-8")
    (release_dir / "bundle.json").write_text(bundle_text, encoding="utf-8")

    sha_lines = [
        f"{_sha256_bytes(p.read_bytes())}  {p.relative_to(tree).as_posix()}\n"
        for p in sorted(tree.rglob("*"))
        if p.is_file()
    ]
    (release_dir / "files.sha256").write_text("".join(sha_lines), encoding="utf-8")
    for extra in ("bundle.json", "files.sha256"):
        ep = release_dir / extra
        archive_specs.append({"file": extra, "size": ep.stat().st_size, "sha256": _sha256_bytes(ep.read_bytes())})

    rel_obj: dict[str, Any] = {
        "schema": 1,
        "product_version": version,
        "source_commit": "0" * 40,
        "runtime": {"digest": digest, "archives": archive_specs},
        "modules": modules or {},
        "restricted": {},
    }
    (release_dir / "release.json").write_text(json.dumps(rel_obj, indent=2) + "\n", encoding="utf-8")
    for item in sorted(stage.rglob("*"), reverse=True):
        if item.is_file():
            item.unlink()
        elif item.is_dir():
            item.rmdir()
    stage.rmdir()
    return f"runtime-{version}-{digest}", rel_obj


def _make_fake_spawn_handler(
    paths: Any,
    runner: FakeProcessRunner,
    *,
    fail_runtimes: set[str] | None = None,
) -> Any:
    """Return a fake ``spawn_supervisor`` handler that writes RUNNING or FAILED status."""
    failing = fail_runtimes or set()

    def _spawn(argv: Any, env: Any, cwd: Path, log_path: Path) -> int:
        del env, cwd, log_path
        py_path = Path(argv[0])
        rt_name = py_path.parents[2].name
        workspace = str(argv[argv.index("--workspace") + 1])
        pid = runner._alloc_pid()
        if rt_name in failing:
            st = LauncherStatus(
                phase=SupervisorPhase.FAILED,
                supervisor_pid=pid,
                supervisor_pgid=pid,
                supervisor_start_ticks=100,
                supervisor_boot_id="fake",
                supervisor_pid_ns=1,
                runtime_name=rt_name,
                workspace=workspace,
                ports=PortSet(base=51000, frontend=51003, backend=51004, viewer=51005),
                pg_sock_dir=str(paths.pg_sock_dir),
                started_at="2026-12-02T00:00:00Z",
                updated_at="2026-12-02T00:00:01Z",
                services={},
                error="simulated backend startup failure",
            )
            write_status(paths.status_file, st)
            return pid

        services = {
            svc.value: ServiceRecord(
                name=svc,
                phase=ServicePhase.READY,
                pid=pid + idx + 1,
                pgid=pid + idx + 1,
                start_ticks=200 + idx,
                boot_id="fake",
                pid_ns=1,
                cmdline_marker=svc.value,
                port=None if svc.value == "postgres" else 51003 + idx,
                ready=True,
                exit_reason=ExitReason.NONE,
                exit_code=None,
                updated_at="2026-12-02T00:00:01Z",
            )
            for idx, svc in enumerate(SERVICE_START_ORDER)
        }
        st = LauncherStatus(
            phase=SupervisorPhase.RUNNING,
            supervisor_pid=pid,
            supervisor_pgid=pid,
            supervisor_start_ticks=100,
            supervisor_boot_id="fake",
            supervisor_pid_ns=1,
            runtime_name=rt_name,
            workspace=workspace,
            ports=PortSet(base=51000, frontend=51003, backend=51004, viewer=51005),
            pg_sock_dir=str(paths.pg_sock_dir),
            started_at="2026-12-02T00:00:00Z",
            updated_at="2026-12-02T00:00:01Z",
            services=services,
        )
        write_status(paths.status_file, st)
        return pid

    return _spawn


def _seed_initial_install(paths: Any, rel_dir: Path, rt_name: str, rel_obj: dict[str, Any]) -> None:
    """Install initial runtime into ``paths.data_dir`` directly via staging helper."""
    from topdown_agent.launcher.generations import InstallSource
    from topdown_agent.launcher.installer import stage_and_install_runtime
    from topdown_agent.launcher.manifest import parse_release_manifest

    manifest = parse_release_manifest(rel_obj)
    deps = InstallerDeps(out=io.StringIO(), err=io.StringIO(), conda_unpack_fn=lambda _p: None)
    stage_and_install_runtime(
        manifest,
        rel_obj,
        InstallSource(offline_dir=str(rel_dir)),
        paths.data_dir,
        deps=deps,
    )
    write_current_pointer(paths.data_dir, GenerationPointer(current=rt_name, previous=None))
    write_installed_modules(paths.data_dir, {})


class TestUpdateAndRollback:
    def test_update_switches_generations_and_gcs_third_generation(self, tmp_path: Path) -> None:
        paths = make_test_paths(tmp_path)
        env = LauncherEnv()
        rel1_dir, rel2_dir, rel3_dir = tmp_path / "rel1", tmp_path / "rel2", tmp_path / "rel3"
        rt1, obj1 = _build_stub_release(rel1_dir, version="0.2.0", marker_text="one")
        rt2, _ = _build_stub_release(rel2_dir, version="0.2.1", marker_text="two")
        rt3, _ = _build_stub_release(rel3_dir, version="0.2.2", marker_text="three")
        _seed_initial_install(paths, rel1_dir, rt1, obj1)

        runner = FakeProcessRunner()
        runner.spawn_supervisor_handler = _make_fake_spawn_handler(paths, runner)
        clock = FakeClock()
        out, err = io.StringIO(), io.StringIO()
        c_deps = CommandDeps(runner=runner, clock=clock, sleep_fn=clock.sleep, out=out, err=err)
        i_deps = InstallerDeps(out=out, err=err, conda_unpack_fn=lambda _p: None)

        assert cmd_update(paths, env, UpdateOptions(offline=str(rel2_dir)), cmd_deps=c_deps, installer_deps=i_deps) == 0
        ptr = read_current_pointer(paths.data_dir)
        assert ptr == GenerationPointer(current=rt2, previous=rt1)

        # Updating to same release reports already up to date without error.
        assert cmd_update(paths, env, UpdateOptions(offline=str(rel2_dir)), cmd_deps=c_deps, installer_deps=i_deps) == 0
        assert "Already up to date" in out.getvalue()

        # Third update triggers GC of rt1 while keeping rt3 (current) and rt2 (previous).
        assert cmd_update(paths, env, UpdateOptions(offline=str(rel3_dir)), cmd_deps=c_deps, installer_deps=i_deps) == 0
        assert read_current_pointer(paths.data_dir) == GenerationPointer(current=rt3, previous=rt2)
        assert not (paths.data_dir / rt1).exists()
        assert (paths.data_dir / rt2).is_dir()
        assert (paths.data_dir / rt3).is_dir()

    def test_update_auto_rolls_back_when_new_release_fails_to_start(self, tmp_path: Path) -> None:
        paths = make_test_paths(tmp_path)
        env = LauncherEnv()
        rel1_dir, rel2_dir = tmp_path / "rel1", tmp_path / "rel2"
        rt1, obj1 = _build_stub_release(rel1_dir, version="0.2.0", marker_text="good")
        rt2, _ = _build_stub_release(rel2_dir, version="0.2.1", marker_text="broken")
        _seed_initial_install(paths, rel1_dir, rt1, obj1)

        runner = FakeProcessRunner()
        runner.spawn_supervisor_handler = _make_fake_spawn_handler(paths, runner, fail_runtimes={rt2})
        clock = FakeClock()
        out, err = io.StringIO(), io.StringIO()
        c_deps = CommandDeps(runner=runner, clock=clock, sleep_fn=clock.sleep, out=out, err=err)
        i_deps = InstallerDeps(out=out, err=err, conda_unpack_fn=lambda _p: None)

        rc = cmd_update(paths, env, UpdateOptions(offline=str(rel2_dir)), cmd_deps=c_deps, installer_deps=i_deps)
        assert rc == 1
        assert read_current_pointer(paths.data_dir) == GenerationPointer(current=rt1, previous=rt2)
        assert "rolled back" in err.getvalue().lower()
        assert "services are running on the previous version" in err.getvalue()

    def test_update_fails_fast_when_install_lock_is_held(self, tmp_path: Path) -> None:
        paths = make_test_paths(tmp_path)
        paths.data_dir.mkdir(parents=True, exist_ok=True)
        out, err = io.StringIO(), io.StringIO()
        c_deps = CommandDeps(out=out, err=err)
        i_deps = InstallerDeps(out=out, err=err)
        with file_lock.exclusive(paths.data_dir / INSTALL_LOCK_FILENAME, timeout=1.0):
            rc = cmd_update(
                paths,
                LauncherEnv(),
                UpdateOptions(offline=str(tmp_path)),
                cmd_deps=c_deps,
                installer_deps=i_deps,
            )
        assert rc == 1
        assert "already in progress" in err.getvalue()


class TestUninstallAndTools:
    def test_uninstall_preserves_state_and_workspace_until_confirmed_purge(self, tmp_path: Path) -> None:
        paths = make_test_paths(tmp_path)
        home = tmp_path / "home"
        workspace = tmp_path / "user-workspace"
        workspace.mkdir()
        (workspace / "sample.raw").write_text("data", encoding="utf-8")
        paths.data_dir.mkdir(parents=True)
        paths.state_dir.mkdir(parents=True)
        (paths.state_dir / "jobs.db").write_text("db", encoding="utf-8")
        entry = entrypoint_path(home)
        entry.parent.mkdir(parents=True)
        entry.write_text(f"#!/usr/bin/env bash\n{ENTRYPOINT_MARKER}\n", encoding="utf-8")

        out, err = io.StringIO(), io.StringIO()
        runner = FakeProcessRunner()
        c_deps = CommandDeps(runner=runner, home=home, out=out, err=err)
        i_deps = InstallerDeps(out=out, err=err, home=home)
        assert cmd_uninstall(paths, purge_state=False, cmd_deps=c_deps, installer_deps=i_deps) == 0
        assert not paths.data_dir.exists()
        assert not entry.exists()
        assert (paths.state_dir / "jobs.db").is_file()
        assert (workspace / "sample.raw").is_file()

        # Re-create data dir and test --purge-state declined -> nothing removed.
        paths.data_dir.mkdir(parents=True)
        i_decline = InstallerDeps(out=io.StringIO(), err=io.StringIO(), in_stream=io.StringIO("n\n"), home=home)
        assert cmd_uninstall(paths, purge_state=True, cmd_deps=c_deps, installer_deps=i_decline) == 1
        assert paths.data_dir.is_dir()
        assert (paths.state_dir / "jobs.db").is_file()

        # Confirm purge -> data_dir and state_dir removed, workspace untouched.
        i_confirm = InstallerDeps(out=io.StringIO(), err=io.StringIO(), in_stream=io.StringIO("yes\n"), home=home)
        assert cmd_uninstall(paths, purge_state=True, cmd_deps=c_deps, installer_deps=i_confirm) == 0
        assert not paths.data_dir.exists()
        assert not paths.state_dir.exists()
        assert (workspace / "sample.raw").is_file()

    def test_uninstall_does_not_remove_foreign_entrypoint(self, tmp_path: Path) -> None:
        paths = make_test_paths(tmp_path)
        home = tmp_path / "home"
        paths.data_dir.mkdir(parents=True)
        entry = entrypoint_path(home)
        entry.parent.mkdir(parents=True)
        entry.write_text("#!/bin/sh\necho user-tool\n", encoding="utf-8")

        out, err = io.StringIO(), io.StringIO()
        c_deps = CommandDeps(runner=FakeProcessRunner(), home=home, out=out, err=err)
        i_deps = InstallerDeps(out=out, err=err, home=home)
        assert cmd_uninstall(paths, purge_state=False, cmd_deps=c_deps, installer_deps=i_deps) == 0
        assert entry.is_file()
        assert "not managed by MSRyzen" in err.getvalue()

    def test_tools_list_and_install_with_dependencies_and_vendor_license_gate(self, tmp_path: Path) -> None:
        paths = make_test_paths(tmp_path)
        rel_dir = tmp_path / "rel"
        rel_dir.mkdir()
        mod_dep = create_dummy_module(
            rel_dir,
            DummyModuleSpec(name="dep-mod", version="1.0.0", extra_files={"bin/dep.txt": "dep\n"}),
        )
        mod_main = create_dummy_module(
            rel_dir,
            DummyModuleSpec(
                name="prop-mod",
                version="2.0.0",
                depends=("dep-mod",),
                vendor_licenses=("thermo",),
                extra_files={"bin/prop.txt": "prop\n"},
            ),
        )
        rt_name, rel_obj = _build_stub_release(
            rel_dir,
            version="0.2.0",
            marker_text="tools-test",
            modules={"dep-mod": mod_dep, "prop-mod": mod_main},
        )
        _seed_initial_install(paths, rel_dir, rt_name, rel_obj)

        out = io.StringIO()
        assert cmd_tools_list(paths, deps=InstallerDeps(out=out, err=io.StringIO())) == 0
        assert "prop-mod" in out.getvalue()
        assert "available" in out.getvalue()

        # Non-interactive install without --accept-vendor-licenses must refuse.
        err_refuse = io.StringIO()
        rc_refuse = cmd_tools_install(
            paths,
            ToolsInstallOptions(module="prop-mod", offline=str(rel_dir), accept_vendor_licenses=False),
            deps=InstallerDeps(out=io.StringIO(), err=err_refuse, is_tty=lambda: False),
        )
        assert rc_refuse == 1
        assert "--accept-vendor-licenses" in err_refuse.getvalue()
        assert read_installed_modules(paths.data_dir) == {}

        # Accept with flag installs dependency + requested module.
        out_ok = io.StringIO()
        rc_ok = cmd_tools_install(
            paths,
            ToolsInstallOptions(module="prop-mod", offline=str(rel_dir), accept_vendor_licenses=True),
            deps=InstallerDeps(out=out_ok, err=io.StringIO(), is_tty=lambda: False, conda_unpack_fn=lambda _p: None),
        )
        assert rc_ok == 0
        installed = read_installed_modules(paths.data_dir)
        assert set(installed.keys()) == {"dep-mod", "prop-mod"}
        assert installed["prop-mod"] == InstalledModule(digest=mod_main["digest"], version="2.0.0")
        assert (paths.data_dir / "modules" / f"dep-mod-{mod_dep['digest']}" / "bin" / "dep.txt").is_file()
        assert (paths.data_dir / "modules" / f"prop-mod-{mod_main['digest']}" / "bin" / "prop.txt").is_file()

        # Second install skips already-installed modules.
        out_again = io.StringIO()
        rc_again = cmd_tools_install(
            paths,
            ToolsInstallOptions(module="prop-mod", offline=str(rel_dir), accept_vendor_licenses=False),
            deps=InstallerDeps(out=out_again, err=io.StringIO(), is_tty=lambda: False),
        )
        assert rc_again == 0
        assert "already installed" in out_again.getvalue()

    def test_cli_parser_registers_version_and_lifecycle_subcommands(self) -> None:
        parser = cli.build_parser()
        assert parser.parse_args(["--version"]).version is True
        args_upd = parser.parse_args(["update", "--mirror", "https://example.invalid", "--accept-vendor-licenses"])
        assert args_upd.command == "update"
        assert args_upd.accept_vendor_licenses is True
        args_un = parser.parse_args(["uninstall", "--purge-state"])
        assert args_un.command == "uninstall"
        assert args_un.purge_state is True
        args_ti = parser.parse_args(["tools", "install", "stats-r", "--offline", "/tmp/rel"])
        assert args_ti.command == "tools"
        assert args_ti.tools_command == "install"
        assert args_ti.module == "stats-r"
