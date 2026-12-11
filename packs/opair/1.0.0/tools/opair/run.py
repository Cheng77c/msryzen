"""Wrapper script for the O-Pair (CMD.dll) tool pack.

Stages psm.tsv, per-run MSFragger tables, the LCMS file list, and an optional
materialized glycan database into ``output_dir``, then executes PairScans per
spectrum file followed by ``dotnet CMD.dll``.

Supports ``--dry-run <json-out>`` to write the structured inner plan without
creating mzML symlinks or spawning inner subprocesses.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import script_io

_OPAIR_REPORT_TSVS = frozenset({
    "psm.tsv",
    "peptide.tsv",
    "protein.tsv",
    "ion.tsv",
    "modification.tsv",
    "combined_ion.tsv",
})
_UNCONFIGURED = "未配置"


def _root_ref(roots_map: Mapping[str, Any], root_name: str, rel_path: str) -> str:
    base = str(roots_map.get(root_name) or "").strip()
    if not base:
        return _UNCONFIGURED
    rel = rel_path.lstrip("/\\")
    return str(Path(base) / rel) if rel else base


def _extra_argv(extra: Any) -> list[str]:
    text = str(extra or "").strip()
    if not text:
        return []
    try:
        return shlex.split(text)
    except ValueError as exc:
        raise ValueError(f"extra_cmdline is not shell-parsable: {exc}") from exc


def _classify_inputs(raw_inputs: list[str]) -> tuple[Path, tuple[Path, ...], tuple[Path, ...]]:
    paths = tuple(Path(item) for item in raw_inputs)
    psm = next((p for p in paths if p.name.lower() == "psm.tsv"), None)
    mzmls = tuple(p for p in paths if p.suffix.lower() in (".mzml", ".mzxml"))
    perrun = tuple(
        p for p in paths
        if p.suffix.lower() == ".tsv" and p.name.lower() not in _OPAIR_REPORT_TSVS
    )
    if psm is None or not mzmls:
        raise ValueError("opair requires psm.tsv + at least one mzML input")
    return psm, mzmls, perrun


def _resolve_glyco_db(raw_value: Any, output_dir: Path) -> str:
    glyco_db_val = str(raw_value)
    is_path_like = "/" in glyco_db_val or "\\" in glyco_db_val or Path(glyco_db_val).exists()
    if "," in glyco_db_val and not is_path_like:
        body = "\n".join(g.strip() for g in glyco_db_val.split(",") if g.strip()) + "\n"
        return str(script_io.write_text_beneath(output_dir, "glyco_db.txt", body))
    return glyco_db_val


def _stage_inputs(
    psm: Path,
    perrun: tuple[Path, ...],
    link_paths: list[Path],
    output_dir: Path,
) -> Path:
    filelist = script_io.write_text_beneath(
        output_dir, "filelist_opair.txt", "\n".join(str(p) for p in link_paths) + "\n",
    )
    if psm.parent != output_dir:
        script_io.copy_file_beneath(psm, output_dir, "psm.tsv", preserve_stat=True)
    for table in perrun:
        if table.parent != output_dir:
            script_io.copy_file_beneath(table, output_dir, table.name, preserve_stat=True)
    return filelist


def _pairscans_steps(
    mzmls: tuple[Path, ...],
    link_paths: list[Path],
    params: Mapping[str, Any],
    roots_map: Mapping[str, Any],
    threads: int,
    *,
    pathsep: str = os.pathsep,
) -> list[dict[str, Any]]:
    act1 = str(params.get("activation1") or "HCD")
    act2 = str(params.get("activation2") or "ETD")
    fp_jar = str(
        params.get("fragpipe_jar_path")
        or _root_ref(roots_map, "fragpipe", "fragpipe-24.0/lib/fragpipe-24.0.jar"),
    )
    batmass = str(
        params.get("batmass_jar_path")
        or _root_ref(roots_map, "fragpipe", "fragpipe-24.0/tools/batmass-io-1.36.5.jar"),
    )
    java_bin = str(params.get("java_bin") or "java")
    classpath = pathsep.join([fp_jar, batmass])
    steps: list[dict[str, Any]] = []
    for mz, link in zip(mzmls, link_paths, strict=True):
        steps.append({"link": str(link), "to": str(mz)})
        steps.append({
            "run": [
                java_bin, "-Xmx16G", "-cp", classpath,
                "org.nesvilab.fragpipe.util.PairScans",
                str(link), str(threads), act1, act2, "false", "false",
            ],
        })
    return steps


def _resolve_oxonium_file(params: Mapping[str, Any], binary: str) -> str:
    oxo = str(params.get("oxonium_filter_file") or "").strip()
    if oxo:
        return oxo
    default_oxo = Path(binary).parent / "Glycan_Mods" / "OxoniumFilter.tsv"
    return str(default_oxo) if default_oxo.exists() else ""


def _build_cmd_argv(
    params: Mapping[str, Any],
    ctx: Mapping[str, Any],
    output_dir: Path,
    filelist: Path,
    glyco_db_val: str,
    threads: int,
) -> list[str]:
    roots_map = ctx.get("roots") or {}
    binary = str(ctx.get("binary") or _root_ref(roots_map, "fragpipe", "opair/CMD.dll"))
    dotnet = str(
        ctx.get("launcher")
        or params.get("dotnet_bin")
        or _root_ref(roots_map, "dotnet", "dotnet"),
    )
    cmd = [
        dotnet, binary,
        "-b", str(params["ms2_tol"]),
        "-c", str(params["ms1_tol"]),
        "-g", glyco_db_val,
        "-x", str(params["glycan_residues_file"]),
        "-y", str(params["glycan_mods_file"]),
        "-n", str(int(params["max_glycans"])),
        "-i", str(int(params["min_isotope_error"])),
        "-j", str(int(params["max_isotope_error"])),
        "-r", str(filelist),
        "-s", str(output_dir / "psm.tsv"),
        "-o", str(output_dir),
        "-t", str(threads),
        "-v", str(params.get("verbosity", "normal") or "normal"),
    ]
    if bool(params.get("filter_oxonium", False)):
        oxo = _resolve_oxonium_file(params, binary)
        if oxo:
            cmd += ["-f", oxo, "-m", str(params["oxonium_min_intensity"])]
    cmd += _extra_argv(params.get("extra_cmdline"))
    return cmd


def build_plan(ctx: Mapping[str, Any], *, pathsep: str = os.pathsep) -> list[dict[str, Any]]:
    """Stage input files into ``output_dir`` and return the ordered step plan."""
    params = ctx.get("params") or {}
    roots_map = ctx.get("roots") or {}
    output_dir = Path(str(ctx["output_dir"]))
    raw_inputs = list(ctx.get("all_inputs") or [])
    psm, mzmls, perrun = _classify_inputs(raw_inputs)
    script_io.ensure_dir_beneath(output_dir)
    link_paths = [output_dir / mz.name for mz in mzmls]
    filelist = _stage_inputs(psm, perrun, link_paths, output_dir)
    glyco_db_val = _resolve_glyco_db(params["glyco_db"], output_dir)
    threads = max(1, int(params.get("threads", 8) or 8))
    steps = _pairscans_steps(mzmls, link_paths, params, roots_map, threads, pathsep=pathsep)
    cmd = _build_cmd_argv(params, ctx, output_dir, filelist, glyco_db_val, threads)
    steps.append({"run": cmd})
    return steps


def _materialize_link(src: Path, dst: Path, output_dir: Path) -> None:
    if os.path.lexists(dst):
        if dst.exists() and src.exists() and os.path.samefile(src, dst):
            return
        raise OSError(f"link destination already exists: {dst}")
    rel = dst.relative_to(output_dir).as_posix()
    script_io.link_or_copy(src, output_dir, rel, copy_on_error=os.name == "nt")


def _execute_steps(steps: list[dict[str, Any]], output_dir: Path) -> int:
    for entry in steps:
        if "link" in entry:
            _materialize_link(Path(str(entry["to"])), Path(str(entry["link"])), output_dir)
            continue
        argv = [str(tok) for tok in entry["run"]]
        proc = subprocess.run(argv, cwd=str(output_dir), check=False)
        if proc.returncode != 0:
            return proc.returncode
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entrypoint invoked by the platform wrapper executor."""
    parser = argparse.ArgumentParser(description="O-Pair wrapper script")
    parser.add_argument("--context", required=True, help="Path to wrapper context JSON")
    parser.add_argument("--dry-run", dest="dry_run", default=None, help="Write dry-run plan JSON")
    ns = parser.parse_args(argv)
    ctx = json.loads(Path(ns.context).read_text(encoding="utf-8"))
    steps = build_plan(ctx)
    if ns.dry_run:
        payload = {"kind": "plan", "steps": steps, "env": {}}
        dry_p = Path(ns.dry_run)
        script_io.write_text_beneath(dry_p.parent, dry_p.name, json.dumps(payload, sort_keys=True, ensure_ascii=False))
        return 0
    return _execute_steps(steps, Path(str(ctx["output_dir"])))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
