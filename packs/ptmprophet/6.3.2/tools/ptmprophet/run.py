"""Wrapper script for PTMProphet 6.3.2 (run.form: wrapper).

Localizes each input pepXML into the node output directory with its ``base_name``
attributes rewritten to point locally, links spectra beside it without mutating
upstream inputs, and runs PTMProphetParser once per pepXML.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import script_io

_BASE_NAME_RE = re.compile(r'(base_name=")([^"]*)(")')

# Structured refusal protocol: exit code 2 plus a last stderr line naming the error type.
_REFUSAL_EXIT = 2


class InputError(ValueError):
    """The inputs cannot be run as given."""


class ParamError(ValueError):
    """A parameter value cannot be rendered."""

_BOOL_FLAGS: tuple[tuple[str, str], ...] = (
    ("no_update", "NOUPDATE"),
    ("verbose", "VERBOSE"),
    ("massdiffmode", "MASSDIFFMODE"),
    ("lability", "LABILITY"),
    ("autodirect", "AUTODIRECT"),
    ("direct", "DIRECT"),
    ("denoise", "DENOISE"),
    ("ifrags", "IFRAGS"),
)

_OPTIONAL_NUMERIC: tuple[tuple[str, str, type], ...] = (
    ("daltontol", "DALTONTOL", float),
    ("ppmtol", "PPMTOL", float),
    ("maxfragz", "MAXFRAGZ", int),
    ("modprec", "MODPREC", int),
    ("massoffset", "MASSOFFSET", float),
    ("exclude_massdiff_min", "EXCLUDEMASSDIFFMIN", float),
    ("exclude_massdiff_max", "EXCLUDEMASSDIFFMAX", float),
)


def _pepxmls(inputs: list[Path]) -> list[Path]:
    seen: dict[Path, None] = {}
    for path in inputs:
        if path.name.lower().endswith((".pep.xml", ".pepxml")):
            seen.setdefault(path, None)
    return sorted(seen, key=lambda p: p.name)


def _output_path(pepxml: Path, output_dir: Path) -> Path:
    stem = pepxml.name.replace(".pep.xml", "").replace(".pepXML", "")
    return output_dir / f"{stem}.mod.pep.xml"


def _base_names_local(raw: str, node_dir: Path) -> bool:
    target = os.path.normpath(str(node_dir))
    real_target = os.path.realpath(node_dir)
    for match in _BASE_NAME_RE.finditer(raw):
        norm = match.group(2).replace("\\", "/")
        if "/" not in norm:
            return False
        parent = os.path.normpath(norm.rsplit("/", 1)[0] or "/")
        if parent != target and os.path.realpath(parent) != real_target:
            return False
    return True


def _localize_pepxml(
    src: Path, dst: Path, output_dir: Path, *, raw: str | None = None,
) -> None:
    def move(match: re.Match[str]) -> str:
        stem = match.group(2).replace("\\", "/").rsplit("/", 1)[-1]
        return f"{match.group(1)}{output_dir / stem}{match.group(3)}"

    text = raw if raw is not None else src.read_text(encoding="utf-8", errors="surrogateescape")
    script_io.write_text_beneath(
        output_dir, dst.name, _BASE_NAME_RE.sub(move, text), errors="surrogateescape", replace_symlink=True,
    )


def _ensure_local_pepxml(src: Path, output_dir: Path) -> Path:
    copy = output_dir / src.name
    if src.parent != output_dir or src.is_symlink():
        _localize_pepxml(src, copy, output_dir)
        return copy
    raw = src.read_text(encoding="utf-8", errors="surrogateescape")
    if not _base_names_local(raw, output_dir):
        _localize_pepxml(src, copy, output_dir, raw=raw)
    return copy


def _link_one_spectrum(src: Path, link: Path, output_dir: Path) -> None:
    target = src.resolve()
    try:
        script_io.link_or_copy(target, output_dir, link.name)
    except OSError:
        pass


def _link_spectra(mzmls: list[Path], output_dir: Path) -> None:
    for mzml in mzmls:
        link = output_dir / mzml.name
        if os.path.lexists(link):
            if not link.exists() or not os.path.samefile(link, mzml):
                raise InputError(
                    f"ptmprophet: '{mzml.name}' already exists in the step directory "
                    "and is a different file",
                )
            continue
        _link_one_spectrum(mzml, link, output_dir)


def _extra_argv(raw: Any) -> list[str]:
    text = str(raw or "").strip()
    if not text:
        return []
    try:
        return shlex.split(text)
    except ValueError as exc:
        raise ParamError(f"extra_cmdline is not shell-parsable: {exc}") from exc


_LEADING_BOOL_FLAGS: tuple[tuple[str, str, bool], ...] = (
    ("nostack", "NOSTACK", False),
    ("keepold", "KEEPOLD", True),
    ("static", "STATIC", True),
    *((key, flag, False) for key, flag in _BOOL_FLAGS),
)


def _append_optional_tokens(argv: list[str], params: dict[str, Any]) -> None:
    for key, token, caster in _OPTIONAL_NUMERIC:
        value = params.get(key)
        if value is not None:
            argv.append(f"{token}={caster(value)}")


def _build_flags(binary: str, params: dict[str, Any]) -> list[str]:
    argv: list[str] = [binary]
    for key, flag, default in _LEADING_BOOL_FLAGS:
        if params.get(key, default):
            argv.append(flag)
    argv.append(f"FRAGPPMTOL={int(params.get('fragppmtol', 10))}")
    _append_optional_tokens(argv, params)
    argv.append(f"EM={int(params.get('em', 1))}")
    nions = str(params.get("nions", "b")).strip()
    if nions:
        argv.append(f"NIONS={nions}")
    cions = str(params.get("cions", "") or "").strip()
    if cions:
        argv.append(f"CIONS={cions}")
    mods = str(params.get("mods", "")).strip()
    if mods:
        argv.append(mods)
    argv.append(f"MINPROB={float(params.get('minprob', 0.5))}")
    threads = params.get("threads")
    argv.append(f"MAXTHREADS={int(threads) if threads is not None else 1}")
    argv.extend(_extra_argv(params.get("extra_cmdline")))
    return argv


def _prepare_and_plan(ctx: dict[str, Any]) -> tuple[str, list[list[str]], Path]:
    params = dict(ctx.get("params") or {})
    output_dir = Path(str(ctx["output_dir"]))
    binary = str(ctx.get("binary") or "")
    inputs = [Path(p) for p in (ctx.get("all_inputs") or ())]
    pepxmls = _pepxmls(inputs)
    if not pepxmls:
        raise InputError("ptmprophet requires a .pep.xml input")
    if len({p.name for p in pepxmls}) != len(pepxmls):
        raise InputError("ptmprophet got two pepXML inputs with the same file name")
    mzmls = [m for m in inputs if m.suffix.lower() in (".mzml", ".mzxml")]

    script_io.ensure_dir_beneath(output_dir)
    _link_spectra(mzmls, output_dir)
    local_peps = [_ensure_local_pepxml(p, output_dir) for p in pepxmls]

    try:
        flags = _build_flags(binary, params)
    except TypeError as exc:
        # A null numeric parameter cannot be rendered into its token.
        raise ParamError(str(exc)) from exc
    argvs = [[*flags, str(p), str(_output_path(p, output_dir))] for p in local_peps]
    kind = "list" if len(argvs) == 1 else "plan"
    return kind, argvs, output_dir


def _write_dry_run(path: Path, kind: str, argvs: list[list[str]]) -> None:
    payload: dict[str, Any] = {
        "kind": kind,
        "steps": [{"run": argv} for argv in argvs],
    }
    if len(argvs) == 1:
        payload["inner_argv"] = argvs[0]
    script_io.write_text_beneath(path.parent, path.name, json.dumps(payload, ensure_ascii=False))


def main(cli_args: list[str] | None = None) -> int:
    """Entry point for the PTMProphet wrapper script."""
    parser = argparse.ArgumentParser(description="PTMProphet wrapper")
    parser.add_argument("--context", required=True)
    parser.add_argument("--dry-run")
    args = parser.parse_args(cli_args)

    try:
        ctx = json.loads(Path(args.context).read_text(encoding="utf-8"))
        kind, argvs, output_dir = _prepare_and_plan(ctx)
    except (InputError, ParamError) as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
        print(json.dumps({"error": error}, ensure_ascii=False), file=sys.stderr)
        return _REFUSAL_EXIT
    except (ValueError, TypeError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if args.dry_run:
        _write_dry_run(Path(args.dry_run), kind, argvs)
        return 0

    for argv in argvs:
        proc = subprocess.run(argv, cwd=str(output_dir), check=False)
        if proc.returncode != 0:
            return proc.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
