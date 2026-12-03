"""Hooks of the builtin tool ptmprophet (see tool.yaml `hooks:`)."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from topdown_agent.service import roots, stepplan
from topdown_agent.service import staging as _staging
from topdown_agent.service.hookkit import extra_argv as _extra_argv
from topdown_agent.service.hookkit import previewing as _previewing
from topdown_agent.service.models import InputError, ToolProgress
from topdown_agent.service.specs import _PEPXML_ROOT, _pepxml_closed
from topdown_agent.service.stepplan import StepPlan


def _ptmprophet_pepxmls(inputs: tuple[Path, ...]) -> list[Path]:
    """Every pepXML this step must localize, in a stable order.

    A search reported at top-N>1 arrives as `interact-<run>_rank1..rankN.pep.xml`
    (and a multi-run experiment as one `interact-*` per run). FragPipe localizes
    *each* of them — see `_build_ptmprophet_command` for the evidence.

    Deduplicated: the DAG runner concatenates parent outputs without a
    membership check, so a path reachable through two edges would otherwise be
    localized twice into the same output file.
    """
    seen: dict[Path, None] = {}
    for p in inputs:
        if p.name.lower().endswith((".pep.xml", ".pepxml")):
            seen.setdefault(p, None)
    return sorted(seen, key=lambda p: p.name)


def _ptmprophet_output_path(pepxml: Path, output_dir: Path) -> Path:
    """`interact-<run>_rank3.pep.xml` → `<out>/interact-<run>_rank3.mod.pep.xml`.

    Strips the compound `.pep.xml` / `.pepXML` suffix so the name matches
    PTMProphet's own convention.
    """
    stem = pepxml.name.replace(".pep.xml", "").replace(".pepXML", "")
    return output_dir / f"{stem}.mod.pep.xml"


_BASE_NAME_RE = re.compile(r'(base_name=")([^"]*)(")')


def _base_names_local(raw: str, node_dir: Path) -> bool:
    """True when every ``base_name`` attribute already points into ``node_dir``."""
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


def _write_localized_atomic(dst: Path, text: str, node_dir: Path) -> None:
    """Write ``text`` via a temp file and replace ``dst`` without mutating hardlinks or failing on 0444."""
    from topdown_agent.service import beneath_io

    rel = beneath_io.rel_from_path(node_dir, dst)
    beneath_io.write_bytes_atomic(
        node_dir, rel, text.encode("utf-8", errors="surrogateescape"), mode=0o644, mkdir_parents=False,
    )


def _localize_pepxml(src: Path, dst: Path, node_dir: Path, *, raw: str | None = None) -> None:
    """Copy a pepXML into ``node_dir``, with each ``base_name`` (the spectra
    file stem the pepXML names) moved to ``node_dir`` and its file name kept."""
    def move(m: re.Match[str]) -> str:
        stem = m.group(2).replace("\\", "/").rsplit("/", 1)[-1]
        return f"{m.group(1)}{node_dir / stem}{m.group(3)}"

    text = raw if raw is not None else src.read_text(encoding="utf-8", errors="surrogateescape")
    if dst.is_symlink():
        _staging.remove_leftover(dst, src.resolve(), root=node_dir)
    _write_localized_atomic(dst, _BASE_NAME_RE.sub(move, text), node_dir)


def _ensure_local_pepxml(src: Path, output_dir: Path, *, writing: bool) -> Path:
    """Return the local ``output_dir`` pepXML path, rewriting ``base_name`` whenever needed."""
    copy = output_dir / src.name
    if not writing:
        return copy
    if src.parent != output_dir or src.is_symlink():
        _localize_pepxml(src, copy, output_dir)
        return copy
    raw = src.read_text(encoding="utf-8", errors="surrogateescape")
    if not _base_names_local(raw, output_dir):
        _localize_pepxml(src, copy, output_dir, raw=raw)
    return copy


def build_command(
    params: dict[str, Any], inputs: tuple[Path, ...], output_dir: Path
) -> list[str]:
    """Not declarable: each pepXML is copied in with its `base_name` paths moved to the node directory,
    the mzMLs are linked beside it, and several pepXMLs fan out to one PTMProphet step each.

    PTMProphet takes exactly one input pepXML and one output pepXML per
    invocation; there is no multi-file form. So unlike philosopher-report and
    easypqp (which collapse the rank axis into a single call), the rank axis
    here is a **fan-out**: FragPipe runs PTMProphetParser once per rank.
    Verified against FragPipe 24.0's own run logs: multi-rank DIA runs show
    multiple ``interact-<run>_rank<N>.pep.xml`` calls, while single-rank
    templates show one call with ``interact.pep.xml`` and ``interact.mod.pep.xml``.

    A single pepXML stays a plain argv; only several pepXMLs become a plan of one step per pepXML.
    """
    binary = str(
        params.get("binary_path")
        or roots.resolve_ref_or_placeholder("fragpipe", "ptmprophet/PTMProphetParser")
    )
    pepxmls = _ptmprophet_pepxmls(inputs)
    if not pepxmls:
        raise InputError("ptmprophet requires a .pep.xml input")
    # PTMProphet reads the spectra named by the pepXML's `base_name` (an absolute
    # path, which it does not search around) and writes its
    # `<pepXML>.tmp.*` scratch beside the pepXML it reads. Both used to land in
    # the upstream step's directory. So the pepXML is copied into THIS node's
    # directory, its `base_name` pointed at the node directory, and the mzML
    # linked there; the tool is handed the copy and nothing upstream is written.
    # Skipped in the validation preview, which writes nothing: argv names the copies.
    if len({p.name for p in pepxmls}) != len(pepxmls):
        raise InputError("ptmprophet got two pepXML inputs with the same file name")
    mzmls = [m for m in inputs if m.suffix.lower() in (".mzml", ".mzxml")]
    writing = not _previewing() and output_dir.is_dir()     # a run's directory exists; a preview's does not
    if writing:
        from topdown_agent.service import beneath_io
        with beneath_io.open_root(output_dir):
            pass
        for m in mzmls:
            link = output_dir / m.name
            if link.exists() or link.is_symlink():
                if not link.exists() or not link.samefile(m):
                    raise InputError(f"ptmprophet: '{m.name}' already exists in the step directory "
                                     "and is a different file")
                continue
            # A hard link on Windows: PTMProphet only reads the spectra.
            try:
                _staging.link_or_copy(m.resolve(), link)
            except OSError:
                pass
    pepxmls = [_ensure_local_pepxml(p, output_dir, writing=writing) for p in pepxmls]
    pepxml = pepxmls[0]
    out_path = _ptmprophet_output_path(pepxml, output_dir)

    # Argv order matches FragPipe's baseline call. PTMProphet 6.3.2 is
    # order-sensitive: NOSTACK must precede other flags; mods string must
    # sit between NIONS=X and MINPROB=N; FRAGPPMTOL/EM must be integers.
    argv: list[str] = [binary]
    if params.get("nostack", False):
        argv.append("NOSTACK")
    if params.get("keepold", True):
        argv.append("KEEPOLD")
    if params.get("static", True):
        argv.append("STATIC")
    # Flags that must sit before the positional mods string.
    for key, flag in (
        ("no_update",    "NOUPDATE"),
        ("verbose",      "VERBOSE"),
        ("massdiffmode", "MASSDIFFMODE"),
        ("lability",     "LABILITY"),
        ("autodirect",   "AUTODIRECT"),
        ("direct",       "DIRECT"),
        ("denoise",      "DENOISE"),
        ("ifrags",       "IFRAGS"),
    ):
        if params.get(key, False):
            argv.append(flag)
    argv.append(f"FRAGPPMTOL={int(params.get('fragppmtol', 10))}")
    for key, token, caster in (
        ("daltontol",            "DALTONTOL",          float),
        ("ppmtol",               "PPMTOL",             float),
        ("maxfragz",             "MAXFRAGZ",           int),
        ("modprec",              "MODPREC",            int),
        ("massoffset",           "MASSOFFSET",         float),
        ("exclude_massdiff_min", "EXCLUDEMASSDIFFMIN", float),
        ("exclude_massdiff_max", "EXCLUDEMASSDIFFMAX", float),
    ):
        value = params.get(key)
        if value is not None:
            argv.append(f"{token}={caster(value)}")
    argv.append(f"EM={int(params.get('em', 1))}")
    nions = str(params.get("nions", "b")).strip()
    if nions:
        argv.append(f"NIONS={nions}")
    cions = str(params.get("cions", "") or "").strip()
    if cions:
        argv.append(f"CIONS={cions}")
    mods = str(params.get("mods", "")).strip()
    if mods:
        argv.append(mods)  # positional mods arg, e.g. "M:15.9949,n:42.0106,STY:79.96633"
    argv.append(f"MINPROB={float(params.get('minprob', 0.5))}")
    argv.append(f"MAXTHREADS={int(v) if (v := params.get('threads')) is not None else 1}")
    argv.extend(_extra_argv(params.get("extra_cmdline")))
    if len(pepxmls) == 1:
        argv.append(str(pepxml))
        argv.append(str(out_path))
        return argv

    # Multi-rank / multi-run: same flags, one invocation per pepXML. A plan
    # stops at the first failure, so a failed rank fails the step instead of
    # silently shrinking the set of localized pepXMLs handed to
    # philosopher-report and easypqp.
    flags = argv
    return StepPlan(tuple(
        stepplan.run([*flags, str(p), str(_ptmprophet_output_path(p, output_dir))])
        for p in pepxmls
    ))


def parse_progress(
    line: str, params: dict[str, Any], status: str, elapsed: float
) -> ToolProgress | None:
    del params, status
    if not line.strip():
        return None
    # PTMProphet emits info lines like "INFO: model converged after N EM iterations".
    if any(t in line for t in ("INFO:", "model", "EM", "WARNING")):
        return ToolProgress(
            tool="ptmprophet",
            status="running",
            message=line.strip()[:120],
            timestamp="",
            elapsed_seconds=elapsed,
            last_log_line=line.strip()[:200],
        )
    return None


def validate_inputs(
    inputs: tuple[Path, ...], params: dict[str, Any]
) -> None:
    del params
    pep_inputs = _ptmprophet_pepxmls(inputs)
    if not pep_inputs:
        raise InputError(
            f"ptmprophet requires at least 1 .pep.xml input, got {len(pep_inputs)}"
        )
    for pep in pep_inputs:
        if not pep.exists():
            raise InputError(f"pepXML does not exist: {pep}")
        if not _pepxml_closed(pep):
            raise InputError(
                f"ptmprophet: {pep.name} does not end with the closing tag "
                f"</{_PEPXML_ROOT}>; the file is cut off. PTMProphet exits 0 on such a "
                "file and writes a short .mod.pep.xml, so it is refused here instead")
    # A run reported at top-N>1 legitimately arrives as the whole
    # interact-<run>_rank1..rankN family; this used to demand exactly one and
    # so rejected every multi-rank DIA localization outright.
    seen = set(pep_inputs)
    for m in inputs:
        if m in seen:
            continue
        if m.suffix.lower() not in (".mzml", ".mzxml"):
            raise InputError(f"ptmprophet extra inputs must be mzML/mzXML, got {m.name}")
        if not m.exists():
            raise InputError(f"mzML does not exist: {m}")
