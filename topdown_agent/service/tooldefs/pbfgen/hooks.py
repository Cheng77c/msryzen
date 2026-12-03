"""Hooks of the builtin tool pbfgen (see tool.yaml `hooks:`)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from topdown_agent.service.hookkit import extra_argv as _extra_argv
from topdown_agent.service.hookkit import launcher_prefix as _ip_launcher_prefix
from topdown_agent.service.hookkit import require_file as _require_file
from topdown_agent.service.models import FieldError

# ---------------------------------------------------------------------------
# Informed Proteomics suite (PNNL): PbfGen + ProMex + MSPathFinderT
#
# All three are .NET Framework EXEs invoked via ``wine`` launcher. We use wine
# (not standalone mono) because wine's bundled mono runtime ships on top of
# wine's Win32 emulation layer — the ThermoFisher RawFileReader DLL's native
# P/Invoke calls (SelectInstrument et al.) get translated by wine instead of
# crashing with "Instrument index not available" the way standalone mono
# does. Practical consequences:
#   1. PbfGen and MSPathFinderT can read .raw directly — no msconvert step.
#   2. ProMex's optional LC/MS feature heatmap PNG (OxyPlot.Wpf) crashes
#      under wine because the bundled prefix has no GDI+ surface. We force
#      ``-FeatureMap:false`` by default; the PNG is unviewable on Linux
#      anyway (mono prints "Skipping ... not supported on Linux" too).
#   3. PRISM's CLI parser treats any ``/``-prefixed token as a flag, so
#      ``-o /abs/path`` is parsed as flag ``/abs`` with value ``path``.
#      build_command always emits ``-o=<path>`` (equals form) instead.
#
# Pipeline-C output convention:
#   <stem>.pbf      ← PbfGen (also used in-place as ProMex working buffer)
#   <stem>.ms1ft    ← ProMex (MS1 features; required input for MSPathFinderT)
#   <stem>_IcTarget.tsv / _IcDecoy.tsv / _IcTda.tsv / .mzid ← MSPathFinderT
# Note: when ``-tda 1`` is used and the decoy yields zero matches (common on
# small databases), MSPathFinderT writes _IcTarget but skips _IcTda with
# "decoy results file is empty". We treat this as completed-with-warning.


# ── PbfGen ────────────────────────────────────────────────────────────────

def validate_inputs(inputs: tuple[Path, ...], params: dict[str, Any]) -> None:
    del params
    if len(inputs) != 1:
        raise ValueError("pbfgen requires exactly one input file")
    path = inputs[0]
    errors: list[FieldError] = []
    _require_file(path, "input_files[0]", errors)
    suffix = path.suffix.lower()
    if suffix not in {".raw", ".mzml"}:
        errors.append(FieldError(field="input_files[0]", code="UNSUPPORTED_EXTENSION",
                                 message=f"unsupported extension: {suffix}"))
    if errors:
        raise ValueError("pbfgen input validation failed: " + "; ".join(e.message for e in errors))


def build_command(params: dict[str, Any], inputs: tuple[Path, ...], output_dir: Path) -> list[str]:
    """Not declarable: path flags are single `-i=<path>` words and the launcher precedes the binary,
    neither of which a steps piece can spell."""
    cmd = _ip_launcher_prefix(params)
    # PRISM CLI quirk: any "/"-prefixed token after "-i", "-o", "-d", etc. is
    # parsed as a flag (because `/` is the alt flag prefix on Windows). Use
    # the "key=value" form for ANY flag taking an absolute path.
    cmd.append(f"-i={inputs[0]}")
    cmd.append(f"-o={output_dir}")
    if (v := params.get("start_scan")) is not None:
        cmd.extend(["-start", str(int(v))])
    if (v := params.get("end_scan")) is not None:
        cmd.extend(["-end", str(int(v))])
    if param_file := params.get("param_file"):
        cmd.append(f"-ParamFile={param_file}")
    cmd.extend(_extra_argv(params.get("extra_cmdline")))
    return cmd
