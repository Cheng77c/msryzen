"""Command-line interface for ``python -m deploy.packer``."""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from topdown_agent.common import jsonio

from .backends import PackerBackends
from .models import TARGET_PLATFORMS, PackerError
from .planner import load_preinstall_entries, parse_only_selector, plan_packs
from .runner import execute_plan
from .verify import verify_offline_dir


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the cross-platform offline packer."""
    parser = argparse.ArgumentParser(
        prog="python -m deploy.packer",
        description="Plan or build platform-specific offline tool-pack archives from packs/.",
    )
    parser.add_argument(
        "--platform",
        required=True,
        choices=TARGET_PLATFORMS,
        help="Target platform subdir (linux-64 or win-64).",
    )
    parser.add_argument(
        "--packs-dir",
        type=Path,
        default=None,
        help="Path to packs/ directory (defaults to repository packs/).",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--only",
        action="append",
        default=None,
        help="Comma-separated suite subset to pack (e.g. suite-a@1.0.0,suite-b@2.0.0).",
    )
    selection.add_argument(
        "--preinstall",
        action="store_true",
        help="Pack the platform suite subset declared in packs/_release/preinstall.yml.",
    )
    parser.add_argument("--require-manual", action="store_true",
                        help="Fail when a selected source: manual suite has no archive (implied by --preinstall).")
    parser.add_argument("--manual-archives", type=Path, default=None, metavar="DIR",
                        help="Directory of user-supplied archives for source: manual suites (sha256-verified).")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory for archives, manifest-<platform>.json, and sha256SUMS-<platform>.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--plan",
        action="store_true",
        help="Output JSON plan without downloading or invoking packaging backends (default).",
    )
    mode.add_argument(
        "--execute",
        action="store_true",
        help="Run packaging backends and publish archives, manifest, and sha256SUMS-<platform> to --out.",
    )
    mode.add_argument(
        "--verify",
        type=Path,
        default=None,
        metavar="DIR",
        help="Verify a pre-built offline packs directory against manifest, sha256SUMS, and selected suites.",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    backends: PackerBackends | None = None,
) -> int:
    """Run the packer CLI and return an exit status code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.execute and args.out is None:
        parser.error("--execute requires --out DIR")
    try:
        if args.verify is not None:
            expected = (
                load_preinstall_entries(args.platform, packs_dir=args.packs_dir)
                if args.preinstall
                else parse_only_selector(args.only)
            )
            report = verify_offline_dir(args.verify, args.platform, expected_entries=expected)
            sys.stdout.write(jsonio.dumps(report, indent=2) + "\n")
            return 0
        only = (
            load_preinstall_entries(args.platform, packs_dir=args.packs_dir)
            if args.preinstall
            else args.only
        )
        plan = plan_packs(
            args.platform,
            packs_dir=args.packs_dir,
            only=only,
            out_dir=args.out,
        )
        if not args.execute:
            sys.stdout.write(jsonio.dumps(plan.to_dict(), indent=2) + "\n")
            return 0
        result = execute_plan(
            plan,
            out_dir=args.out,
            backends=backends,
            manual_archives=args.manual_archives,
            require_manual=args.preinstall or args.require_manual,
        )
    except PackerError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1
    sys.stdout.write(jsonio.dumps(result.manifest.to_dict(), indent=2) + "\n")
    return 0
