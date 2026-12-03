"""Hooks of the builtin tool mspathfindert (see tool.yaml `hooks:`)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from topdown_agent.service import stepplan
from topdown_agent.service.hookkit import extra_argv as _extra_argv
from topdown_agent.service.hookkit import ip_validate_spec_input as _ip_validate_spec_input
from topdown_agent.service.hookkit import launcher_prefix as _ip_launcher_prefix
from topdown_agent.service.hookkit import require_file as _require_file
from topdown_agent.service.hookkit import validate_fasta as _validate_fasta
from topdown_agent.service.models import FieldError
from topdown_agent.service.specs import _build_promex_command, _relative_to_cwd
from topdown_agent.service.stepplan import StepPlan

# ── MSPathFinderT ─────────────────────────────────────────────────────────

def validate_inputs(inputs: tuple[Path, ...], params: dict[str, Any]) -> None:
    """Inputs: [0]=spec (.pbf or .raw, but .raw blocked under mono),
                [1]=fasta, [2]=optional ms1ft feature file (highly recommended)."""
    if len(inputs) not in (2, 3):
        raise ValueError("mspathfindert requires 2 or 3 inputs (spec, fasta[, ms1ft])")
    errors: list[FieldError] = []
    _ip_validate_spec_input(inputs[0], "input_files[0]", errors)
    _validate_fasta(inputs[1])
    if len(inputs) == 3:
        _require_file(inputs[2], "input_files[2]", errors)
        suffix = inputs[2].suffix.lower()
        if suffix not in {".ms1ft", ".csv", ".msalign"}:
            errors.append(FieldError(
                field="input_files[2]", code="UNSUPPORTED_FEATURE_FILE",
                message=f"feature file must be .ms1ft/.csv/.msalign (got {suffix})",
            ))
    if errors:
        raise ValueError("mspathfindert input validation failed: " + "; ".join(e.message for e in errors))


def build_command(params: dict[str, Any], inputs: tuple[Path, ...], output_dir: Path) -> "list[str] | StepPlan":
    """Not declarable: the input count decides between one run and a ProMex-then-search plan.

    Without a feature file MSPathFinderT runs ProMex itself and then draws the LC-MS
    feature map, which crashes under Wine (OxyPlot, no fonts) after the extraction and
    before any search. So ProMex runs here first as its own step, map off like the
    standalone adapter (_build_promex_command), and its .ms1ft is handed over as the
    feature file. With a feature file, or under the Windows bridge (native, no Wine), the
    command is the single MSPathFinderT run it always was."""
    cmd = _mspathfindert_argv(params, inputs, output_dir)
    if len(inputs) != 2:
        return cmd
    binary = str(params["binary_path"])
    promex_params = {
        "binary_path": re.sub(r"[^/\\]+$", "ProMex.exe", binary),
        "launcher_path": params.get("launcher_path"),
        "feature_map": False,
    }
    feature = Path(inputs[0]).with_suffix(".ms1ft").name
    search = _mspathfindert_argv(params, (*inputs, output_dir / feature), output_dir)
    return StepPlan((stepplan.run(_build_promex_command(promex_params, inputs[:1], output_dir)),
                     stepplan.run(search)))


def _mspathfindert_argv(params: dict[str, Any], inputs: tuple[Path, ...], output_dir: Path) -> list[str]:
    cmd = _ip_launcher_prefix(params)
    # Build a defensible argv even when validate_inputs rejected the call —
    # service.validate() still calls build_command for the command_preview.
    # All path-bearing flags use "key=value" form to dodge PRISM's "/"-prefix
    # quirk where -i /abs/path gets parsed as flag /abs.
    # InformedProteomics fails to decode a non-ASCII absolute -i/-d/-o
    # path. Symlink staging puts
    # spec/fasta/feature into this node's own output_dir (= cwd,
    # Run.cwd=None), so a bare relative name is enough.
    if len(inputs) >= 1:
        cmd.append(f"-i={_relative_to_cwd(inputs[0], output_dir)}")
    if len(inputs) >= 2:
        cmd.append(f"-d={_relative_to_cwd(inputs[1], output_dir)}")
    if len(inputs) >= 3:
        cmd.append(f"-FeatureFile={_relative_to_cwd(inputs[2], output_dir)}")
    cmd.append("-o=.")
    for key, flag in (
        ("ic_mode",          "-ic"),
        ("num_matches",      "-NumMatchesPerSpec"),
        ("mem_matches",      "-MemMatches"),
        ("tda",              "-tda"),
        ("pm_tolerance",     "-PMTolerance"),
        ("frag_tolerance",   "-FragTolerance"),
        ("min_length",       "-MinLength"),
        ("max_length",       "-MaxLength"),
        ("min_charge",       "-MinCharge"),
        ("max_charge",       "-MaxCharge"),
        ("min_frag_charge",  "-MinFragCharge"),
        ("max_frag_charge",  "-MaxFragCharge"),
        ("min_mass",         "-MinMass"),
        ("max_mass",         "-MaxMass"),
        ("activation",       "-ActivationMethod"),
        ("threads",          "-ThreadCount"),
    ):
        if params.get(key) is not None:
            cmd.extend([flag, str(params[key])])
    # Path-bearing string flags must use "key=value" form (PRISM "/" quirk).
    for key, flag in (
        ("mod_file",   "-ModificationFile"),
        ("scans_file", "-ScansFilePath"),
    ):
        if (v := params.get(key)) is not None:
            cmd.append(f"{flag}={v}")
    for key, flag in (
        ("tag_search",      "-TagSearch"),
        ("include_decoys",  "-IncludeDecoys"),
        ("overwrite",       "-overwrite"),
        ("flip_scoring",    "-UseFlipScoring"),
    ):
        if (v := params.get(key)) is not None:
            cmd.append(f"{flag}:{'true' if v else 'false'}")
    # Same PRISM "/"-prefix quirk as every other path-bearing flag: passing
    # `-ParamFile /abs/path` makes the parser read `/abs` as a flag name and
    # abort with "Unrecognized argument name" (verified against
    # MSPathFinderT 1.1.7867). The equals form is the only one that works.
    if param_file := params.get("param_file"):
        cmd.append(f"-ParamFile={param_file}")
    cmd.extend(_extra_argv(params.get("extra_cmdline")))
    return cmd
