"""Hooks of the builtin tool msbooster (see tool.yaml `hooks:`)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from topdown_agent.service import roots
from topdown_agent.service import staging as _staging
from topdown_agent.service.hookkit import java_bin as _java_bin
from topdown_agent.service.hookkit import merge_config_lines as _merge_config_lines
from topdown_agent.service.hookkit import previewing as _previewing
from topdown_agent.service.hookkit import read_head as _read_head
from topdown_agent.service.models import InputError, ToolProgress
from topdown_agent.service.specs import _gather_spectra_dir, _jvm_ram

# MSFragger params files carry these distinctive keys; used to reject a stray
# file wired into msbooster's fragger.params role by name alone.
_FRAGGER_PARAM_MARKERS = ("database_name", "precursor_mass_",
                          "fragment_mass_tolerance", "search_enzyme")


def _looks_like_fragger_params(path: Path) -> bool:
    try:
        head = _read_head(path, 8192)
    except OSError:
        return True
    return any(marker in head for marker in _FRAGGER_PARAM_MARKERS)


def _split_msbooster_inputs(
    inputs: tuple[Path, ...]
) -> tuple[Path | None, Path | None, Path | None]:
    """Pick pin / mzML / fragger.params by extension (order-independent)."""
    pin = next((p for p in inputs if p.suffix.lower() == ".pin"), None)
    mzml = next((p for p in inputs if p.suffix.lower() in (".mzml", ".mzxml")), None)
    fragger = next(
        (p for p in inputs
         if "fragger" in p.name.lower() or p.suffix.lower() == ".params"),
        None,
    )
    return pin, mzml, fragger


def build_command(
    params: dict[str, Any], inputs: tuple[Path, ...], output_dir: Path
) -> list[str]:
    """Not declarable: it stages the pin here, gathers the spectra dir, writes the params file and sizes the heap."""
    pin, mzml, fragger = _split_msbooster_inputs(inputs)
    if pin is None:
        raise InputError("msbooster requires a .pin input (MSFragger output)")
    if mzml is None:
        raise InputError("msbooster requires an mzML/mzXML spectra input")
    if fragger is None:
        raise InputError("msbooster requires fragger.params from the search step")

    _fp_tools = roots.resolve_ref_or_placeholder("fragpipe", "fragpipe-24.0/tools")
    msbooster_jar = str(params.get("msbooster_jar") or f"{_fp_tools}/MSBooster-1.4.14.jar")
    batmass = str(params.get("batmass_io_jar") or f"{_fp_tools}/batmass-io-1.36.5.jar")
    # The native DIA-NN binary embedded for rescoring (distinct from the
    # standalone `diann` tool's own binary, though FragPipe ships the exact
    # same build under both paths).
    diann = str(params.get("diann_path")
                or f"{_fp_tools}/diann/1.8.2_beta_8/linux/diann-1.8.1.8")
    unimod = str(params.get("unimod_obo") or f"{_fp_tools}/unimod.obo")
    ram = _jvm_ram(params.get("ram_gb"), 16, "msbooster")

    # Stage the pin into output_dir so MSBooster writes <stem>_edited.pin here
    # rather than back in the upstream search dir. Idempotent + harmless if the
    # runner already staged it (staged_input_indexes=(0,)).
    pin_for_run = pin
    if _previewing() and pin.parent != output_dir:
        pin_for_run = output_dir / pin.name     # where the run will stage it
    elif output_dir.exists() and pin.parent != output_dir:
        staged = output_dir / pin.name
        if not staged.exists():
            # A hard link on Windows: MSBooster reads the pin and, with
            # renamePin = 1 (below), writes <stem>_edited.pin beside it.
            try:
                _staging.link_or_copy(pin, staged)
            except OSError:
                pass
        if staged.exists():
            pin_for_run = staged

    bs = {True: "true", False: "false"}
    lines = [
        f"useDetect = {bs[bool(params.get('use_detect', False))]}",
        f"numThreads = {int(v) if (v := params.get('threads')) is not None else 8}",
        f"DiaNN = {diann}",
        "renamePin = 1",
        f"useRT = {bs[bool(params.get('use_rt', True))]}",
        f"useSpectra = {bs[bool(params.get('use_spectra', True))]}",
        f"useIM = {bs[bool(params.get('use_im', False))]}",
        f"fragger = {fragger}",
        f"deletePreds = {bs[bool(params.get('delete_predictions', False))]}",
        f"rtModel = {params.get('rt_model', 'DIA-NN')}",
        f"spectraModel = {params.get('spectra_model', 'DIA-NN')}",
        f"imModel = {params.get('im_model', 'DIA-NN')}",
        f"findBestRtModel = {bs[bool(params.get('find_best_rt_model', False))]}",
        f"findBestSpectraModel = {bs[bool(params.get('find_best_spectra_model', False))]}",
        f"findBestImModel = {bs[bool(params.get('find_best_im_model', False))]}",
        f"useKoina = {bs[bool(params.get('use_koina', False))]}",
        f"KoinaURL = {params.get('koina_url', '') or ''}",
        f"FragmentationType = {params.get('fragmentation_type', 'auto') or 'auto'}",
        f"unimodObo = {unimod}",
    ]
    from topdown_agent.service import beneath_io
    if output_dir.exists() and not _previewing():
        beneath_io.ensure_root_dir(output_dir)
        try:
            os.close(beneath_io.open_dir(output_dir, "spectra"))
        except FileNotFoundError:
            pass
    spectra_arg = _gather_spectra_dir([p for p in inputs if p.suffix.lower() in ('.mzml', '.mzxml')], output_dir, 'msbooster')
    lines.append(f"mzmlDirectory = {spectra_arg}")
    lines.append(f"pinPepXMLDirectory = {pin_for_run}")
    if (ppm := params.get("ppm_tolerance")) is not None:
        lines.append(f"ppmTolerance = {float(ppm)}")
    if instrument := str(params.get("instrument") or "").strip():
        lines.append(f"instrument = {instrument}")
    if features := str(params.get("features") or "").strip():
        lines.append(f"features = {features}")
    lines = _merge_config_lines(lines, params.get("extra_params"))
    params_path = output_dir / "msbooster_params.txt"
    if output_dir.exists() and not _previewing():
        beneath_io.write_text_atomic(output_dir, "msbooster_params.txt", "\n".join(lines) + "\n", mkdir_parents=False)

    return [
        _java_bin(params), f"-Xmx{ram}G",
        "-cp", os.pathsep.join([msbooster_jar, batmass]),
        "mainsteps.MainClass",
        "--paramsList", str(params_path),
    ]


def parse_progress(
    line: str, params: dict[str, Any], status: str, elapsed: float
) -> ToolProgress | None:
    del params, status
    if not any(t in line for t in
               ("MSBooster", "Predict", "feature", "Edited pin", "Done", "Percolator")):
        return None
    return ToolProgress(
        tool="msbooster", status="running",
        message=line.strip()[:120], timestamp="",
        elapsed_seconds=elapsed, last_log_line=line.strip()[:200],
    )


def validate_inputs(
    inputs: tuple[Path, ...], params: dict[str, Any]
) -> None:
    del params
    pin, mzml, fragger = _split_msbooster_inputs(inputs)
    if pin is None:
        raise InputError("msbooster requires a .pin input (MSFragger output)")
    if mzml is None:
        raise InputError("msbooster requires an mzML/mzXML spectra input")
    if fragger is None:
        raise InputError("msbooster requires fragger.params from the search step")
    for p in (pin, mzml, fragger):
        if not p.exists():
            raise InputError(f"input does not exist: {p}")
    if not _looks_like_fragger_params(fragger):
        raise InputError(
            f"'{fragger.name}' does not look like an MSFragger params file "
            "(no database_name/precursor_mass_ keys); wire fragger.params from "
            "the msfragger search step, not another .params file."
        )
