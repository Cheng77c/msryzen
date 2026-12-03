from __future__ import annotations

import argparse

from topdown_agent.runtime.demo_presets import load_config, old_workspaces


def main() -> None:
    parser = argparse.ArgumentParser(description="List older demo workspaces")
    parser.add_argument("--older-than-days", type=float, required=True)
    args = parser.parse_args()
    config = load_config()
    if config is None:
        parser.error("STUDIO_DEMO_PRESETS is not configured")
    if args.older_than_days < 0:
        parser.error("--older-than-days must be non-negative")
    for path in old_workspaces(config, args.older_than_days):
        print(path)


if __name__ == "__main__":
    main()
