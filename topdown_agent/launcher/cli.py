"""Command-line interface for ``python -m topdown_agent.launcher``."""
from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from topdown_agent.config.settings import LauncherEnv, launcher_env
from topdown_agent.launcher.commands import (
    cmd_doctor,
    cmd_logs,
    cmd_open,
    cmd_start,
    cmd_status,
    cmd_stop,
)
from topdown_agent.launcher.lifecycle import (
    ToolsInstallOptions,
    UpdateOptions,
    cmd_tools_install,
    cmd_tools_list,
    cmd_uninstall,
    cmd_update,
    cmd_version,
)
from topdown_agent.launcher.paths import LauncherError, LauncherPaths, load_current_runtime, resolve_paths
from topdown_agent.launcher.supervisor import SupervisorController
from topdown_agent.launcher.tool_import import ToolsImportOptions, cmd_tools_import
from topdown_agent.platform_layer import launcher_posix

logger = logging.getLogger(__name__)


def _add_lifecycle_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_update = sub.add_parser("update", help="Update MSRyzen to a newer release")
    p_update.add_argument("--mirror", default=None, help="Download mirror base URL")
    p_update.add_argument("--offline", default=None, help="Local offline release directory")
    p_update.add_argument(
        "--accept-vendor-licenses",
        action="store_true",
        help="Accept vendor reader library licenses non-interactively",
    )

    p_uninst = sub.add_parser("uninstall", help="Uninstall MSRyzen runtimes, modules, and entry script")
    p_uninst.add_argument(
        "--purge-state",
        action="store_true",
        help="Also remove the MSRyzen state directory after confirmation",
    )

    p_tools = sub.add_parser("tools", help="List and install tool modules from the current release")
    tools_sub = p_tools.add_subparsers(dest="tools_command", required=True)
    tools_sub.add_parser("list", help="List available and installed tool modules")
    p_ti = tools_sub.add_parser("install", help="Install a tool module and its dependencies")
    p_ti.add_argument("module", help="Module name from release.json")
    p_ti.add_argument("--mirror", default=None, help="Download mirror base URL")
    p_ti.add_argument("--offline", default=None, help="Local offline release directory")
    p_ti.add_argument(
        "--accept-vendor-licenses",
        action="store_true",
        help="Accept vendor reader library licenses non-interactively",
    )
    p_imp = tools_sub.add_parser("import", help="Import a verified restricted tool archive or directory")
    p_imp.add_argument("source", help="Path to the official archive or directory")
    p_imp.add_argument("--mirror", default=None, help="Download mirror base URL for required runtime modules")
    p_imp.add_argument("--offline", default=None, help="Local offline release directory for required runtime modules")
    p_imp.add_argument(
        "--accept-license",
        action="store_true",
        help="Accept the imported restricted tool's license non-interactively",
    )
    p_imp.add_argument(
        "--accept-vendor-licenses",
        action="store_true",
        help="Accept vendor reader library licenses non-interactively",
    )
    p_imp.add_argument(
        "--link",
        action="store_true",
        help="Register an existing local binary or directory in place without copying",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``msryzen`` argument parser."""
    parser = argparse.ArgumentParser(prog="msryzen", description="MSRyzen local service launcher")
    parser.add_argument("--version", action="store_true", help="Show version, runtime digest, and vendor notices")
    sub = parser.add_subparsers(dest="command", required=False)

    p_start = sub.add_parser("start", help="Start PostgreSQL, viewer, backend, and frontend")
    p_start.add_argument("workspace", nargs="?", default=None, help="Workspace directory (default: current directory)")

    sub.add_parser("stop", help="Stop all running services cleanly")
    sub.add_parser("status", help="Show status of supervisor and services")
    sub.add_parser("open", help="Mint a one-time login URL and open it")

    p_logs = sub.add_parser("logs", help="Show per-service logs")
    p_logs.add_argument("service", nargs="?", default=None, help="postgres | viewer | backend | frontend | supervisor")
    p_logs.add_argument("-n", "--lines", type=int, default=50, help="Number of trailing lines to print")
    p_logs.add_argument("-f", "--follow", action="store_true", help="Follow log output for a single service")

    sub.add_parser("doctor", help="Check runtime, integrity, permissions, socket path, ports, and services")
    _add_lifecycle_parsers(sub)

    p_sup = sub.add_parser("_supervise", help=argparse.SUPPRESS)
    p_sup.add_argument("--workspace", required=True)
    return parser


def _run_supervise(workspace: Path) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    env = launcher_env()
    paths = resolve_paths(env)
    launcher_posix.ensure_private_dir(paths.run_dir)
    lock = launcher_posix.acquire_instance_lock(paths.lock_file)
    if lock is None:
        logger.error("another supervisor instance holds %s", paths.lock_file)
        return 1
    try:
        runtime = load_current_runtime(paths.data_dir)
    except LauncherError as exc:
        logger.error("cannot load runtime: %s", exc)
        lock.release()
        return 1
    controller = SupervisorController(runtime, paths, workspace)
    return controller.run_forever(lock)


def _dispatch_lifecycle(args: argparse.Namespace, paths: LauncherPaths, env: LauncherEnv) -> int | None:
    if args.command == "update":
        opts = UpdateOptions(
            mirror=args.mirror,
            offline=args.offline,
            accept_vendor_licenses=args.accept_vendor_licenses,
        )
        return cmd_update(paths, env, opts)
    if args.command == "uninstall":
        return cmd_uninstall(paths, purge_state=args.purge_state)
    if args.command == "tools":
        if args.tools_command == "list":
            return cmd_tools_list(paths)
        if args.tools_command == "install":
            t_opts = ToolsInstallOptions(
                module=args.module,
                mirror=args.mirror,
                offline=args.offline,
                accept_vendor_licenses=args.accept_vendor_licenses,
            )
            return cmd_tools_install(paths, t_opts)
        if args.tools_command == "import":
            imp_opts = ToolsImportOptions(
                source=args.source,
                mirror=args.mirror,
                offline=args.offline,
                accept_license=args.accept_license,
                accept_vendor_licenses=args.accept_vendor_licenses,
                link=args.link,
            )
            return cmd_tools_import(paths, imp_opts)
    return None


def _dispatch_service(args: argparse.Namespace, paths: LauncherPaths, env: LauncherEnv) -> int | None:
    if args.command == "_supervise":
        return _run_supervise(Path(args.workspace))
    if args.command == "start":
        workspace = Path(args.workspace).resolve() if args.workspace else Path.cwd().resolve()
        return cmd_start(workspace, paths, env)
    if args.command == "stop":
        return cmd_stop(paths)
    if args.command == "status":
        return cmd_status(paths)
    if args.command == "open":
        return cmd_open(paths, env)
    if args.command == "logs":
        return cmd_logs(paths, service=args.service, lines=args.lines, follow=args.follow)
    if args.command == "doctor":
        return cmd_doctor(paths, env)
    return None


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning a POSIX exit code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    env = launcher_env()
    paths = resolve_paths(env)
    if args.version:
        return cmd_version(paths)
    if not args.command:
        parser.error("the following arguments are required: command")
    rc = _dispatch_service(args, paths, env)
    if rc is not None:
        return rc
    lifecycle_rc = _dispatch_lifecycle(args, paths, env)
    return 2 if lifecycle_rc is None else lifecycle_rc
