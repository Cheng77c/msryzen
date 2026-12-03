"""Hooks of the builtin tool diatracer (see tool.yaml `hooks:`)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from topdown_agent.service import roots
from topdown_agent.service.hookkit import java_bin as _java_bin
from topdown_agent.service.models import InputError, ToolProgress
from topdown_agent.service.specs import _jvm_ram


def build_command(
    params: dict[str, Any], inputs: tuple[Path, ...], output_dir: Path
) -> list[str]:
    """Not declarable: the -Xmx heap is sized against free memory and handed to the runner
    (`_jvm_ram`), booleans are written 1/0 and deltaApexRT is cut to an int."""
    binary = str(params.get("binary_path")
                 or roots.resolve_ref_or_placeholder("fragpipe", "diatracer/diaTracer-2.2.1.jar"))
    if len(inputs) != 1:
        raise InputError(f"diatracer takes exactly 1 .d input, got {len(inputs)}")
    d_path = inputs[0]
    # Bruker .d is a DIRECTORY, not a file. Different from every other tool.
    if d_path.suffix.lower() != ".d":
        raise InputError(f"diatracer input must be Bruker .d directory, got {d_path.name}")

    ram = _jvm_ram(params.get("ram_gb"), 16, "diatracer")
    bruker_lib = str(params.get("bruker_lib_dir")
                     or roots.resolve_ref_or_placeholder("fragpipe", "diatracer/ext/bruker"))
    return [
        _java_bin(params), f"-Xmx{ram}G",
        "-Djava.awt.headless=true",
        f"-Dlibs.bruker.dir={bruker_lib}",
        "-jar", binary,
        "--dFilePath",        str(d_path),
        "--workDir",          str(output_dir),
        "--threadNum",        str(int(v) if (v := params.get("threads")) is not None else 8),
        "--writeInter",       "1" if params.get("writeInter", False) else "0",
        "--deltaApexIM",      f"{float(params.get('deltaApexIM', 0.01))}",
        # diaTracer parses --deltaApexRT with Integer.parseInt — must be an int.
        "--deltaApexRT",      str(int(float(params.get('deltaApexRT', 3)))),
        "--massDefectFilter", "1" if params.get("massDefectFilter", True) else "0",
        "--massDefectOffset", f"{float(params.get('massDefectOffset', 0.1))}",
        "--ms1MS2Corr",       f"{float(params.get('ms1MS2Corr', 0.3))}",
        "--RFMax",            str(int(params.get("RFMax", 500))),
    ]


def parse_progress(
    line: str, params: dict[str, Any], status: str, elapsed: float
) -> ToolProgress | None:
    del params, status
    if not any(t in line for t in ("MS1", "MS2", "Writing", "Done", "Processing",
                                    "Found", "Apex", "Reading")):
        return None
    return ToolProgress(
        tool="diatracer",
        status="completed" if "Done" in line else "running",
        message=line.strip()[:120],
        timestamp="",
        elapsed_seconds=elapsed,
        last_log_line=line.strip()[:200],
    )


def validate_inputs(
    inputs: tuple[Path, ...], params: dict[str, Any]
) -> None:
    del params
    if len(inputs) != 1:
        raise InputError(f"diatracer takes exactly 1 .d input, got {len(inputs)}")
    p = inputs[0]
    if p.suffix.lower() != ".d":
        raise InputError(f"diatracer input must be Bruker .d directory, got {p.name}")
    if not p.exists():
        raise InputError(f".d directory does not exist: {p}")
    if not p.is_dir():
        raise InputError(f".d must be a directory (Bruker native format), got {p}")
