"""Wrapper runner for Crystal-C (packs/crystalc/1.5.10).

Materializes ``crystalc.params`` (debug copy in ``output_dir`` plus a local
tempfile copy to avoid NFS read-after-write attribute-cache NPEs) and launches
``crystalc.Run`` on the JVM using the pre-leased ``MSRYZEN_HEAP_MB`` budget.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import script_io

_UNCONFIGURED = "<unconfigured>"


class _InputMissingError(Exception):
    """A required input kind is absent from the call."""


def _fragpipe_root(ctx: dict[str, Any]) -> str:
    roots = ctx.get("roots") or {}
    return str(roots.get("fragpipe") or "").strip().rstrip("/\\")


def _root_path(fragpipe_root: str, rel: str) -> str:
    if not fragpipe_root:
        return _UNCONFIGURED
    return f"{fragpipe_root}/{rel.lstrip('/')}"


def _pick_inputs(all_inputs: list[Path]) -> tuple[Path, Path, Path]:
    pepxml = next((p for p in all_inputs if p.name.lower().endswith((".pepxml", ".pep.xml"))), None)
    fasta = next((p for p in all_inputs if p.suffix.lower() in (".fas", ".fasta", ".fa")), None)
    mzml = next((p for p in all_inputs if p.suffix.lower() in (".mzml", ".mzxml")), None)
    if pepxml is None:
        raise _InputMissingError("crystalc requires a .pepXML input")
    if fasta is None:
        raise _InputMissingError("crystalc requires a .fasta input (decoy DB)")
    if mzml is None:
        raise _InputMissingError("crystalc requires a .mzML/.mzXML input (raw spectra)")
    return pepxml, fasta, mzml


def _refuse(error_type: str, message: str) -> int:
    """Report a typed refusal through the wrapper error protocol (exit 2, JSON last stderr line)."""
    sys.stderr.write(json.dumps({"error": {"type": error_type, "message": message}}) + "\n")
    return 2


def _render_params(params: dict[str, Any], fasta: Path, mzml: Path, output_dir: Path) -> str:
    threads = int(v) if (v := params.get("threads")) is not None else -1
    return (
        f"thread = {threads}\n"
        f"fasta = {fasta}\n"
        f"raw_file_location = {mzml.parent}\n"
        f"raw_file_extension = {params.get('raw_file_extension', 'mzML')}\n"
        f"output_location = {output_dir}\n"
        f"precursor_charge = {int(params.get('precursor_charge_min', 1))} "
        f"{int(params.get('precursor_charge_max', 6))}\n"
        f"isotope_number = {int(params.get('isotope_number', 3))}\n"
        f"precursor_mass = {float(params.get('precursor_mass_ppm', 20.0))}\n"
        f"precursor_isolation_window = {float(params.get('precursor_isolation_window', 0.7))}\n"
        f"correct_isotope_error = {str(bool(params.get('correct_isotope_error', False))).lower()}\n"
    )


def _xmx_flag(params: dict[str, Any]) -> str:
    raw_env = os.environ.get("MSRYZEN_HEAP_MB", "").strip()  # noqa: TID251  reason: wrapper script reads pre-leased heap env
    if raw_env:
        heap_mb = max(1, int(raw_env))
        if heap_mb % 1024 == 0:
            return f"-Xmx{heap_mb // 1024}G"
        return f"-Xmx{heap_mb}m"
    raw_gb = params.get("ram_gb")
    ram_gb = max(1, int(raw_gb)) if raw_gb is not None else 8
    return f"-Xmx{ram_gb}G"


def _build_argv(
    ctx: dict[str, Any],
    params: dict[str, Any],
    pepxml: Path,
    params_path: str,
) -> list[str]:
    fp_root = _fragpipe_root(ctx)
    tools_dir = _root_path(fp_root, "fragpipe-24.0/tools")
    thermo_dir = _root_path(fp_root, "msfragger/ext/thermo")
    binary = str(ctx.get("binary") or f"{tools_dir}/original-crystalc-1.5.10.jar")
    grppr = str(params.get("grppr_jar_path") or f"{tools_dir}/grppr-0.3.23.jar")
    # batmass-io provides the pepXML JAXB parser crystalc.Run requires.
    batmass = str(params.get("batmass_jar_path") or f"{tools_dir}/batmass-io-1.36.5.jar")
    java_bin = str(ctx.get("launcher") or "java")
    return [
        java_bin,
        f"-Dlibs.thermo.dir={thermo_dir}",
        _xmx_flag(params),
        "-cp",
        os.pathsep.join([binary, batmass, grppr]),
        "crystalc.Run",
        params_path,
        str(pepxml),
    ]


def _make_local_params(params_text: str, *, keep: bool) -> str:
    fd, local_path = tempfile.mkstemp(prefix="crystalc-", suffix=".params")
    if keep:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(params_text)
        return local_path
    os.close(fd)
    with contextlib.suppress(OSError):
        os.unlink(local_path)
    return local_path


def main(argv: list[str] | None = None) -> int:
    """Entry point supporting ``--context <json>`` and optional ``--dry-run <json>``."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--context", required=True)
    parser.add_argument("--dry-run", dest="dry_run", default=None)
    ns = parser.parse_args(argv)

    ctx = json.loads(Path(ns.context).read_text(encoding="utf-8"))
    params: dict[str, Any] = dict(ctx.get("params") or {})
    all_inputs = [Path(p) for p in (ctx.get("all_inputs") or ())]
    output_dir = Path(ctx["output_dir"])

    try:
        pepxml, fasta, mzml = _pick_inputs(all_inputs)
    except _InputMissingError as exc:
        return _refuse("InputError", str(exc))
    try:
        params_text = _render_params(params, fasta, mzml, output_dir)
    except (TypeError, ValueError) as exc:
        return _refuse("ParamError", str(exc))

    if ns.dry_run:
        local_path = _make_local_params(params_text, keep=False)
        inner_argv = _build_argv(ctx, params, pepxml, local_path)
        payload = {
            "inner_argv": inner_argv,
            "files": {"crystalc.params": params_text},
        }
        dry_p = Path(ns.dry_run)
        script_io.write_text_beneath(dry_p.parent, dry_p.name, json.dumps(payload, ensure_ascii=False))
        return 0

    with contextlib.suppress(OSError):
        script_io.write_text_beneath(output_dir, "crystalc.params", params_text, replace_symlink=True)
    local_path = _make_local_params(params_text, keep=True)
    try:
        inner_argv = _build_argv(ctx, params, pepxml, local_path)
        return subprocess.run(inner_argv, check=False).returncode
    finally:
        with contextlib.suppress(OSError):
            os.unlink(local_path)


if __name__ == "__main__":
    sys.exit(main())
