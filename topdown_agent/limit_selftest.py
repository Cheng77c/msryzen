"""Small release self-test for subprocess resource-limit classification."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Sequence


from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import ToolSpec


def _spec(*, name: str, megabytes: int) -> ToolSpec:
    def build(params, inputs, output_dir):  # noqa: ANN001
        return [
            "/usr/bin/dd",
            "if=/dev/zero",
            "bs=1M",
            f"count={megabytes}",
            f"of={output_dir / 'payload.bin'}",
        ]

    return ToolSpec(
        name=name,  # type: ignore[arg-type]
        default_binary="/usr/bin/dd",
        version="coreutils",
        supported_input_extensions=(),
        param_defs={},
        expected_output_patterns=("payload.bin",),
        build_command=build,
        hooks={"parse_progress": lambda *args: None, "validate_inputs": lambda inputs, params: None},
    )


async def run_selftest(root: Path) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    forced = await run_tool_process(
        _spec(name="limit-fsize", megabytes=10),
        (),
        root / "forced-failure",
        {"binary_path": "/usr/bin/dd"},
        ToolServiceConfig(limits_default={"fsize_gb": 0.001}),
    )
    follow_up = await run_tool_process(
        _spec(name="limit-follow-up", megabytes=1),
        (),
        root / "follow-up",
        {"binary_path": "/usr/bin/dd"},
        ToolServiceConfig(limits_default={"fsize_gb": 1}),
    )
    report = {
        "ok": (
            forced.status == "failed"
            and forced.error_code == "RESOURCE_LIMIT_EXCEEDED"
            and forced.metadata.get("limit_dimension") == "FSIZE"
            and follow_up.status == "completed"
        ),
        "forced_failure": {
            "status": forced.status,
            "error_code": forced.error_code,
            "limit_dimension": forced.metadata.get("limit_dimension"),
        },
        "follow_up": {
            "status": follow_up.status,
            "error_code": follow_up.error_code,
        },
    }
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path)
    args = parser.parse_args(argv)
    if args.work_dir is not None:
        report = asyncio.run(run_selftest(args.work_dir))
    else:
        with tempfile.TemporaryDirectory(prefix="topdown-limit-selftest-") as temp:
            report = asyncio.run(run_selftest(Path(temp)))
    json.dump(report, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
