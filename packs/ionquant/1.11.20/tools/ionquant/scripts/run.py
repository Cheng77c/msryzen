"""Wrapper script for IonQuant 1.11.20 (run.form: wrapper).

Drops ``psm.tsv`` inputs superseded by a PTMShepherd marker, stages each kept
``psm.tsv`` and its ``peptide.tsv``/``protein.tsv`` siblings under ``output_dir``,
builds ``modmasses_ionquant.txt`` from PSM headers/assignments plus any
``glyco_masses_list.txt`` input, resolves ``jfreechart-*.jar`` next to the jar
or in a sibling FragPipe tools directory, and runs one or two JVM passes
(MS1 then isobaric when both are enabled) using the host-leased heap.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import logging
import os
import re
import shlex
import stat
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

import script_io

logger = logging.getLogger("ionquant")

_DEFAULT_JAR_REL = "ionquant/IonQuant-1.11.20.jar"
_UNCONFIGURED = "未配置"
_MAX_MARKER_BYTES = 64 * 1024
_MAX_GLYCO_BYTES = 16 * 1024 * 1024

_MBR_FLOAT_INT_FLAGS: tuple[tuple[str, str, type[int] | type[float]], ...] = (
    ("mbrrttol", "--mbrrttol", float),
    ("mbrimtol", "--mbrimtol", float),
    ("mbrtoprun", "--mbrtoprun", int),
    ("mbrmincorr", "--mbrmincorr", float),
    ("ionfdr", "--ionfdr", float),
    ("peptidefdr", "--peptidefdr", float),
    ("proteinfdr", "--proteinfdr", float),
)

_QUANT_FLAGS: tuple[tuple[str, str, type[int] | type[float]], ...] = (
    ("imtol", "--imtol", float),
    ("minions", "--minions", int),
    ("minexps", "--minexps", int),
    ("minfreq", "--minfreq", float),
    ("topn_ions", "--tp", int),
    ("uniqueness", "--uniqueness", int),
    ("intensitymode", "--intensitymode", int),
    ("locprob", "--locprob", float),
)


class WrapperError(ValueError):
    """Refusal raised before launching IonQuant."""

    error_type: str | None = None


class InputRefused(WrapperError):
    """Input problem reported through the C1 stderr protocol as InputError."""

    error_type = "InputError"


class ParamRefused(WrapperError):
    """Parameter problem reported through the C1 stderr protocol as ParamError."""

    error_type = "ParamError"


def _same_file(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return a.resolve() == b.resolve()


def _path_within_root_nofollow(target: Path, root: Path) -> bool:
    try:
        if not stat.S_ISDIR(os.lstat(root).st_mode):
            return False
    except OSError:
        return False
    if ".." in target.parts:
        return False
    root_norm = Path(os.path.normpath(str(root)))
    target_norm = Path(os.path.normpath(str(target)))
    try:
        rel = target_norm.relative_to(root_norm)
    except ValueError:
        return False
    cur = root_norm
    for seg in rel.parts:
        cur = cur / seg
        if os.path.islink(cur):
            return False
    return True


def _glob_jfreechart(base: Path, *, root: Path | None = None) -> list[Path]:
    if root is not None and not _path_within_root_nofollow(base, root):
        return []
    try:
        if not stat.S_ISDIR(os.lstat(base).st_mode):
            return []
        with os.scandir(base) as it:
            return sorted(
                Path(entry.path)
                for entry in it
                if fnmatch.fnmatch(entry.name, "jfreechart-*.jar")
                and not entry.is_symlink()
                and entry.is_file(follow_symlinks=False)
            )
    except OSError:
        return []


def _sibling_jfreecharts(parent: Path, *, root: Path) -> list[Path]:
    if not _path_within_root_nofollow(parent, root):
        return []
    try:
        if not stat.S_ISDIR(os.lstat(parent).st_mode):
            return []
        with os.scandir(parent) as it:
            dirs = sorted(
                Path(entry.path)
                for entry in it
                if fnmatch.fnmatch(entry.name, "fragpipe-*")
                and not entry.is_symlink()
                and entry.is_dir(follow_symlinks=False)
            )
    except OSError:
        return []
    sibling: list[Path] = []
    for entry in dirs:
        sibling.extend(_glob_jfreechart(entry / "tools", root=root))
    return sorted(sibling)


def _ionquant_launch(jar: str, *, fragpipe_root: Path | None = None) -> list[str]:
    """Use ``-cp <jar>:<jfreechart> ionquant.IonQuant`` when jfreechart sits beside the jar or FragPipe."""
    here = Path(jar).parent
    candidates = _glob_jfreechart(here, root=fragpipe_root)
    if not candidates and fragpipe_root is not None:
        candidates = _sibling_jfreecharts(here.parent, root=fragpipe_root)
    if not candidates:
        return ["-jar", jar]
    return ["-cp", f"{jar}{os.pathsep}{candidates[-1]}", "ionquant.IonQuant"]


def _read_supersede_marker(
    marker: Path,
    allowed_siblings: frozenset[str] | None,
) -> tuple[str | None, str | None, str | None, bool] | None:
    """Read ``(rel, abs, sha256, is_legacy)`` from a validated source-provenance marker."""
    try:
        parsed = script_io.parse_source_marker(
            marker, max_bytes=_MAX_MARKER_BYTES, allowed_paths=allowed_siblings,
        )
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        logger.warning("ionquant: unreadable or malformed ptmshepherd marker %s: %s", marker, exc)
        return None
    if parsed is None:
        logger.warning("ionquant: empty or invalid ptmshepherd marker %s", marker)
    return parsed


def _src_for(path: Path, staged_sources: Mapping[str, Any]) -> Path:
    raw = staged_sources.get(str(path))
    return Path(str(raw)) if raw else path


def _find_marker(psm: Path, src_psm: Path, allowed_siblings: frozenset[str] | None) -> Path | None:
    cands = [psm.parent / "ptmshepherd_source.txt"]
    if src_psm != psm:
        cands.append(src_psm.parent / "ptmshepherd_source.txt")
    for cand in cands:
        if allowed_siblings is not None and os.path.normpath(str(cand)) not in allowed_siblings:
            continue
        if not cand.is_symlink() and cand.is_file():
            return cand
    return None


def _hash_matches(path: Path, sha: str) -> bool:
    try:
        return script_io.file_sha256_nofollow(path) == sha
    except OSError:
        return False


def _match_candidate(
    cands: list[str],
    by_real: Mapping[str, Path],
    me: str,
    sha: str | None,
    is_legacy: bool,
    marker: Path,
) -> tuple[bool, str | None]:
    for cand in cands:
        if cand == me:
            continue
        if cand in by_real:
            if sha is None or _hash_matches(by_real[cand], sha):
                return True, cand
        elif not is_legacy and sha is not None and os.path.isfile(cand) and _hash_matches(Path(cand), sha):
            logger.warning(
                "ionquant: ptmshepherd marker %s names %s, which is not among the inputs; nothing superseded",
                marker, cand,
            )
            return True, None
    return False, None


def _marker_candidates(rel: str | None, abs_: str | None, me: str) -> list[str]:
    cands: list[str] = []
    if rel and (split := script_io.split_runs_root(Path(me))) is not None:
        rel_path = script_io.resolve_source_marker_rel(split[1], rel)
        if rel_path is not None:
            cands.append(os.path.realpath(rel_path))
    if abs_:
        cands.append(os.path.realpath(abs_))
    return cands


def _drop_superseded_psms(
    psms: list[Path],
    staged_sources: Mapping[str, Any],
    allowed_siblings: frozenset[str] | None = None,
) -> list[Path]:
    """Drop report ``psm.tsv`` entries replaced by a PTMShepherd-annotated copy."""
    pairs = [(p, _src_for(p, staged_sources)) for p in psms]
    by_real = {os.path.realpath(src_q): q for q, src_q in pairs}
    drop: set[str] = set()
    for p, src_p in pairs:
        marker = _find_marker(p, src_p, allowed_siblings)
        if marker is None:
            continue
        parsed = _read_supersede_marker(marker, allowed_siblings)
        if parsed is None:
            continue
        rel, abs_, sha, is_legacy = parsed
        me = os.path.realpath(src_p)
        found, dropped = _match_candidate(_marker_candidates(rel, abs_, me), by_real, me, sha, is_legacy, marker)
        if dropped is not None:
            drop.add(dropped)
        if found:
            continue
        if sha:
            twins = [r for r, q in by_real.items() if q is not p and r != me and _hash_matches(q, sha)]
            if twins:
                logger.warning("ionquant: ptmshepherd marker %s source missing; matched by content hash", marker)
                drop.update(twins)
                continue
        logger.warning("ionquant: ptmshepherd marker %s source not found; nothing superseded", marker)
    return [q for q, src_q in pairs if os.path.realpath(src_q) not in drop]


def _stage_psms(
    psms: list[Path],
    output_dir: Path,
    staged_sources: Mapping[str, Any],
    allowed_siblings: frozenset[str] | None = None,
) -> tuple[list[Path], list[str]]:
    """Copy each ``psm.tsv`` and its siblings into ``output_dir`` (or per-experiment subdirs)."""
    script_io.ensure_dir_beneath(output_dir)
    src_psms = [_src_for(p, staged_sources) for p in psms]
    groups = [s.parent.name for s in src_psms]
    staged_psms: list[Path] = []
    for psm, src_psm in zip(psms, src_psms, strict=True):
        exp_rel = "." if len(psms) == 1 else src_psm.parent.name
        exp_dir = script_io.ensure_dir_beneath(output_dir, exp_rel)
        dst = exp_dir / psm.name
        psm_rel = psm.name if exp_rel == "." else f"{exp_rel}/{psm.name}"
        if dst.is_symlink() or not _same_file(psm, dst):
            script_io.copy_file_beneath(
                psm, output_dir, psm_rel, follow_src=True, preserve_stat=True, replace_symlink=False,
            )
        for sib in ("peptide.tsv", "protein.tsv"):
            src = src_psm.parent / sib
            sib_rel = sib if exp_rel == "." else f"{exp_rel}/{sib}"
            if allowed_siblings is not None and os.path.normpath(str(src)) not in allowed_siblings:
                continue
            if not src.is_symlink() and src.is_file() and not os.path.lexists(exp_dir / sib):
                script_io.copy_file_beneath(
                    src, output_dir, sib_rel, follow_src=False, preserve_stat=True, replace_symlink=False,
                )
        staged_psms.append(dst)
    return staged_psms, groups


def _masses_from_psm(psm: Path) -> set[str]:
    masses: set[str] = set()
    try:
        lines = script_io.read_regular_bytes_nofollow(psm).decode("utf-8", errors="ignore").splitlines()
    except OSError:
        return masses
    if not lines:
        return masses
    header = lines[0].split("\t")
    for col in header:
        masses.update(re.findall(r":(\-?\d+\.\d+)", col))
    if "Assigned Modifications" not in header:
        return masses
    idx = header.index("Assigned Modifications")
    for row in lines[1:]:
        cols = row.split("\t")
        if idx < len(cols) and cols[idx]:
            masses.update(re.findall(r"\((-?\d+(?:\.\d+)?)\)", cols[idx]))
    return masses


def _write_modlist(
    staged_psms: list[Path],
    all_inputs: list[Path],
    output_dir: Path,
    staged_sources: Mapping[str, Any],
    allowed_inputs: frozenset[str] | None = None,
) -> Path | None:
    """Harvest modification masses from staged PSMs and ``glyco_masses_list.txt`` inputs."""
    mod_masses: set[str] = set()
    for psm in staged_psms:
        mod_masses |= _masses_from_psm(psm)
    for path in all_inputs:
        if path.name.lower() != "glyco_masses_list.txt":
            continue
        target = _src_for(path, staged_sources)
        try:
            text = script_io.read_regular_bytes_nofollow(
                target, max_bytes=_MAX_GLYCO_BYTES, allowed_paths=allowed_inputs,
            ).decode("utf-8", errors="ignore")
        except OSError:
            continue
        mod_masses.update(re.findall(r"^\s*(\-?\d+\.\d+)\s*$", text, re.M))
    if not mod_masses:
        return None
    content = "\n".join(sorted(mod_masses, key=float)) + "\n"
    return script_io.write_text_beneath(output_dir, "modmasses_ionquant.txt", content, replace_symlink=False)


def _annotation_by_group(entries: Any) -> dict[str, str]:
    out: dict[str, str] = {}
    for entry in entries or ():
        group, sep, path = str(entry).partition("=")
        if not sep or not group.strip() or not path.strip():
            raise InputRefused(f"ionquant annotation_by_group entry {entry!r}: expected '<group>=<file>'")
        out[group.strip()] = path.strip()
    return out


def _resolve_annotation(annot: str, workspace_root: str | None, near: list[Path]) -> Path:
    path = Path(annot)
    if path.is_absolute():
        return path
    if workspace_root:
        return Path(workspace_root) / path
    for item in near:
        if (split := script_io.split_runs_root(Path(item))) is not None:
            return split[0] / path
    return path


def _extra_argv(raw: Any) -> list[str]:
    text = str(raw or "").strip()
    if not text:
        return []
    try:
        return shlex.split(text)
    except ValueError as exc:
        raise ParamRefused(f"extra_cmdline is not shell-parsable: {exc}") from exc


def _xmx_flag(params: Mapping[str, Any]) -> str:
    raw_env = os.environ.get("MSRYZEN_HEAP_MB", "").strip()  # noqa: TID251  reason: wrapper script reads pre-leased heap env
    if raw_env:
        heap_mb = max(1, int(raw_env))
        if heap_mb % 1024 == 0:
            return f"-Xmx{heap_mb // 1024}G"
        return f"-Xmx{heap_mb}m"
    raw_gb = params.get("ram_gb")
    ram_gb = max(1, int(raw_gb)) if raw_gb is not None else 8
    return f"-Xmx{ram_gb}G"


class _ArgvCtx(NamedTuple):
    params: Mapping[str, Any]
    psms: list[Path]
    groups: list[str]
    mzmls: list[Path]
    modlist_path: Path | None
    workspace_root: str | None
    output_dir: Path


def _append_isobaric_opts(cmd: list[str], bctx: _ArgvCtx) -> list[str]:
    params = bctx.params
    annotation_argv: list[str] = []
    if not params.get("perform_isoquant", False):
        if bctx.modlist_path is not None:
            cmd += ["--modlist", str(bctx.modlist_path)]
        return annotation_argv
    cmd += [
        "--isotype", str(params.get("isotype", "TMT-10")),
        "--isolevel", f"{int(params.get('isolevel', 2))}",
    ]
    if (isotol := params.get("isotol_ppm")) is not None:
        cmd += ["--isotol", f"{float(isotol)}"]
    if bctx.modlist_path is not None:
        cmd += ["--modlist", str(bctx.modlist_path)]
    annot = str(params.get("annotation_file") or "").strip()
    by_group = _annotation_by_group(params.get("annotation_by_group"))
    if annot or by_group:
        for psm, group in zip(bctx.psms, bctx.groups, strict=True):
            one = by_group.get(group) or annot
            if not one:
                raise InputRefused(
                    f"ionquant: no annotation for experiment group {group!r} "
                    f"(annotation_by_group has {sorted(by_group)}); another group's file is not used",
                )
            resolved = _resolve_annotation(one, bctx.workspace_root, [bctx.output_dir, *bctx.psms])
            annotation_argv += ["--annotation", f"{psm}={resolved}"]
    return annotation_argv


def _append_label_opts(cmd: list[str], params: Mapping[str, Any]) -> None:
    labels = [
        (str(params.get("light_labels") or "").strip(), "--light"),
        (str(params.get("medium_labels") or "").strip(), "--medium"),
        (str(params.get("heavy_labels") or "").strip(), "--heavy"),
    ]
    labelled = any(value for value, _ in labels)
    if labelled:
        for value, flag in labels:
            if value:
                cmd += [flag, value]
        if formula := str(params.get("label_formula") or "").strip():
            cmd += ["--formula", formula]
    requantify = params.get("requantify")
    if requantify is None and labelled:
        requantify = True
    if requantify is not None:
        cmd += ["--requantify", "1" if requantify else "0"]


def _append_typed_flags(
    cmd: list[str],
    params: Mapping[str, Any],
    specs: tuple[tuple[str, str, type[int] | type[float]], ...],
) -> None:
    for key, flag, caster in specs:
        value = params.get(key)
        if value is not None:
            cmd += [flag, str(caster(value))]


def _build_shared_argv(bctx: _ArgvCtx) -> tuple[list[str], list[str]]:
    params = bctx.params
    try:
        cmd: list[str] = [
            "--threads", f"{int(v) if (v := params.get('threads')) is not None else 0}",
            "--mztol", f"{float(params.get('mztol_ppm', 10.0))}",
            "--rttol", f"{float(params.get('rttol_min', 0.4))}",
            "--minisotopes", f"{int(params.get('minisotopes', 2))}",
            "--minscans", f"{int(params.get('minscans', 3))}",
            "--maxlfq", "1" if params.get("maxlfq", True) else "0",
            "--mbr", "1" if params.get("mbr", False) else "0",
            "--normalization", "1" if params.get("normalization", True) else "0",
            "--msstats", "1" if params.get("msstats", False) else "0",
        ]
        annotation_argv = _append_isobaric_opts(cmd, bctx)
        if params.get("mbr", False) or len(bctx.psms) > 1:
            cmd += ["--multidir", str(bctx.output_dir)]
        _append_typed_flags(cmd, params, _MBR_FLOAT_INT_FLAGS)
        cmd += ["--ionmobility", "1" if params.get("ionmobility", False) else "0"]
        cmd += ["--site-reports", "1" if params.get("site_reports", True) else "0"]
        if params.get("ibaq", False):
            cmd += ["--ibaq", "1"]
        cmd += ["--writeindex", "1" if params.get("writeindex", False) else "0"]
        _append_typed_flags(cmd, params, _QUANT_FLAGS)
        if excludemods := str(params.get("excludemods") or "").strip():
            cmd += ["--excludemods", excludemods]
        _append_label_opts(cmd, params)
    except TypeError as exc:
        raise ParamRefused(str(exc)) from exc
    cmd.extend(_extra_argv(params.get("extra_cmdline")))
    for specdir in dict.fromkeys(str(p.parent) for p in bctx.mzmls):
        cmd += ["--specdir", specdir]
    for psm in bctx.psms:
        cmd += ["--psm", str(psm)]
    return cmd, annotation_argv


def _switches(ms1: bool, iso: bool) -> list[str]:
    return ["--perform-ms1quant", "1" if ms1 else "0", "--perform-isoquant", "1" if iso else "0"]


def _ctx_allowed_siblings(ctx: Mapping[str, Any]) -> frozenset[str] | None:
    if "mounted_siblings" not in ctx:
        return None
    mounted = ctx.get("mounted_siblings")
    raw = mounted.get("psms") if isinstance(mounted, Mapping) else ()
    return frozenset(os.path.normpath(str(item)) for item in (raw or ()))


def _ctx_allowed_inputs(ctx: Mapping[str, Any], staged_sources: Mapping[str, Any]) -> frozenset[str] | None:
    if "validated_inputs" not in ctx:
        return None
    vals = [*(ctx.get("validated_inputs") or ()), *staged_sources.keys(), *staged_sources.values()]
    return frozenset(os.path.normpath(str(item)) for item in vals if item)


def build_plan(ctx: Mapping[str, Any]) -> tuple[str, list[dict[str, Any]], Path]:
    """Stage PSMs/siblings, write modlist, and return ``(kind, steps, output_dir)``."""
    params = dict(ctx.get("params") or {})
    output_dir = Path(str(ctx["output_dir"]))
    all_inputs = [Path(p) for p in (ctx.get("all_inputs") or ())]
    staged_sources = ctx.get("staged_sources") or {}
    allowed_siblings = _ctx_allowed_siblings(ctx)
    allowed_inputs = _ctx_allowed_inputs(ctx, staged_sources)
    workspace_root = str(ctx["workspace_root"]) if ctx.get("workspace_root") else None

    mzmls = [p for p in all_inputs if p.suffix.lower() in (".mzml", ".mzxml")]
    psms = [p for p in all_inputs if p.suffix.lower() == ".tsv" and p.name.lower() == "psm.tsv"]
    psms = _drop_superseded_psms(psms, staged_sources, allowed_siblings)
    if not mzmls:
        raise InputRefused("ionquant: no .mzML inputs provided")
    if not psms:
        raise InputRefused("ionquant: no psm.tsv inputs provided")

    staged_psms, groups = _stage_psms(psms, output_dir, staged_sources, allowed_siblings)
    modlist_path = _write_modlist(staged_psms, all_inputs, output_dir, staged_sources, allowed_inputs)

    roots = ctx.get("roots") or {}
    fp_root = str(roots.get("fragpipe") or "").strip()
    fp_root_path = Path(fp_root) if fp_root else None
    default_jar = str(fp_root_path / _DEFAULT_JAR_REL) if fp_root_path else _UNCONFIGURED
    jar = str(ctx.get("binary") or default_jar)
    java_bin = str(ctx.get("launcher") or "java")
    java_head = [java_bin, _xmx_flag(params), *_ionquant_launch(jar, fragpipe_root=fp_root_path)]

    cmd, annotation_argv = _build_shared_argv(
        _ArgvCtx(params, staged_psms, groups, mzmls, modlist_path, workspace_root, output_dir),
    )
    want_ms1 = bool(params.get("perform_ms1quant", True))
    want_iso = bool(params.get("perform_isoquant", False))
    if want_ms1 and want_iso:
        pass1 = java_head + _switches(True, False) + cmd
        pass2 = java_head + _switches(False, True) + cmd + annotation_argv
        return "plan", [{"run": pass1}, {"run": pass2}], output_dir
    single = java_head + _switches(want_ms1, want_iso) + cmd + annotation_argv
    return "list", [{"run": single}], output_dir


def main(cli_args: list[str] | None = None) -> int:
    """Entrypoint supporting ``--context <json>`` and optional ``--dry-run <json>``."""
    parser = argparse.ArgumentParser(description="IonQuant wrapper script")
    parser.add_argument("--context", required=True)
    parser.add_argument("--dry-run", dest="dry_run", default=None)
    ns = parser.parse_args(cli_args)

    try:
        ctx = json.loads(Path(ns.context).read_text(encoding="utf-8"))
        kind, steps, output_dir = build_plan(ctx)
    except WrapperError as exc:
        if exc.error_type is None:
            print(str(exc), file=sys.stderr)
            return 1
        print(
            json.dumps({"error": {"type": exc.error_type, "message": str(exc)}}, ensure_ascii=False),
            file=sys.stderr,
        )
        return 2
    except (ValueError, TypeError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if ns.dry_run:
        payload: dict[str, Any] = (
            {"kind": "list", "inner_argv": steps[0]["run"]}
            if kind == "list"
            else {"kind": "plan", "steps": steps}
        )
        dry_p = Path(ns.dry_run)
        script_io.write_text_beneath(dry_p.parent, dry_p.name, json.dumps(payload, ensure_ascii=False))
        return 0

    for item in steps:
        proc = subprocess.run(item["run"], cwd=str(output_dir), check=False)
        if proc.returncode != 0:
            return proc.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
