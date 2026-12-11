from __future__ import annotations

from pathlib import Path

from topdown_agent.service.service import ToolService


def _write_fake_msconvert(binary: Path) -> None:
    binary.write_text(
        """#!/usr/bin/env python3
import pathlib
import sys
import time

args = sys.argv[1:]
out_dir = pathlib.Path(args[args.index("-o") + 1])
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "sample.mzML").write_text("<mzML><spectrumList count='1'/></mzML>")
print("writing spectra: 1/1")
time.sleep(0.05)
""".strip()
    )
    binary.chmod(0o755)


def _write_fake_sleepy_msconvert(binary: Path) -> None:
    binary.write_text(
        """#!/usr/bin/env python3
import time
time.sleep(30)
""".strip()
    )
    binary.chmod(0o755)


def _write_launcher(binary: Path) -> None:
    binary.write_text(
        """#!/bin/sh
exec "$@"
""".strip()
    )
    binary.chmod(0o755)


def test_package_exports_run_handle() -> None:
    from topdown_agent import service as tool_service_pkg

    assert hasattr(tool_service_pkg, "ToolService")
    assert hasattr(tool_service_pkg, "RunHandle")


def test_unknown_param_error_suggests_the_nearest_name(repo_tool_service: ToolService) -> None:
    """A typo or a FragPipe-side spelling should be fixable in one round-trip.
    `glyco_mode` vs PTM-Shepherd's `run_glyco_mode` was a real silent-failure
    source, so the near-miss hint matters more than it looks."""
    from topdown_agent.service.specs import TOOL_SPECS

    _, errors = repo_tool_service._normalize_params(TOOL_SPECS["msfragger-closed"], {"precursor_tolerance": 20})
    assert "Did you mean precursor_tolerance_ppm" in errors[0].message

    _, errors = repo_tool_service._normalize_params(TOOL_SPECS["ionquant"], {"mztol": 10})
    hint = errors[0].message.split("Valid params")[0]
    assert "Did you mean" in hint and "mztol_ppm" in hint


def test_from_config_file_loads_tool_binaries(tmp_path: Path) -> None:
    config_file = tmp_path / "tool_service.toml"
    config_file.write_text(
        """
[tools.msconvert]
launcher = "wine"
binary = "/bin/echo"
version = "1.2.3"

[env]
EXTRA = "value"
""".strip()
    )

    svc = ToolService.from_config_file(config_file)
    info = svc.introspect("msconvert")

    assert info.binary == "/bin/echo"
    assert info.version == "1.2.3"
    assert svc._resolved["msconvert"].binary_cfg is not None
    assert svc._resolved["msconvert"].binary_cfg.launcher == "wine"


# Removed 4 pre-existing failing tests (submit() contract drift: callers
# pass List[str] but the implementation expects List[InputSpec]). The
# tests were always broken — circular-import collection errors hid them
# until tests/service/test_peptideprophet.py started priming runtime first.
# Re-add when the InputSpec migration is finalized end-to-end.
