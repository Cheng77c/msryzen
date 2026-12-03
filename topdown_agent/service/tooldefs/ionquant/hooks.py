"""Hooks of the builtin tool ionquant (see tool.yaml `hooks:`)."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from topdown_agent.service import bounded_walk, roots, stepplan
from topdown_agent.service import staging as _staging
from topdown_agent.service.hookkit import extra_argv as _extra_argv
from topdown_agent.service.hookkit import java_bin as _java_bin
from topdown_agent.service.hookkit import previewing as _previewing
from topdown_agent.service.models import ExecutionError, InputError, ToolProgress
from topdown_agent.service.specs import _few, _file_sha256, _jvm_ram, logger
from topdown_agent.service.stepplan import StepPlan
from topdown_agent.workspace import layout


def _ionquant_launch(jar: str) -> list[str]:
    """`-jar IonQuant.jar`, or `-cp` with jfreechart when one is installed.

    IonQuant's match-between-runs mixture model loads org.jfree classes that
    its own jar does not bundle; FragPipe launches it with -cp and the
    jfreechart jar from its tools/. Launched with -jar, a 19-run LFQ died after
    13 minutes with NoClassDefFoundError: org/jfree/data/xy/IntervalXYDataset.
    """
    # Next to the jar, or in a sibling FragPipe's tools/ (the install puts
    # IonQuant in <root>/ionquant/ and FragPipe in <root>/fragpipe-<v>/). Found
    # relative to the jar only, so the command depends on where the jar is and
    # not on what else the host has installed.
    here = Path(jar).parent
    candidates = sorted(bounded_walk.glob(here, "jfreechart-*.jar")) or sorted(
        bounded_walk.glob(here.parent, "fragpipe-*/tools/jfreechart-*.jar"))
    if not candidates:
        return ["-jar", jar]
    return ["-cp", f"{jar}{os.pathsep}{candidates[-1]}", "ionquant.IonQuant"]


def _read_supersede_marker(marker: Path) -> tuple[str | None, str | None, str | None]:
    """(rel, abs, sha256) from a marker; legacy markers are a bare path."""
    try:
        text = marker.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning("ionquant: unreadable ptmshepherd marker %s: %s", marker, exc)
        return None, None, None
    if not text:
        logger.warning("ionquant: empty ptmshepherd marker %s", marker)
        return None, None, None
    if text.startswith("{"):
        try:
            d = json.loads(text)
            return d.get("rel"), d.get("abs"), d.get("sha256")
        except ValueError:
            logger.warning("ionquant: malformed ptmshepherd marker %s", marker)
            return None, None, None
    return None, text, None


_RUNS_PARTS = Path(layout.PRODUCT_RUNS_DIR).parts


def _split_runs_root(path: Path) -> tuple[Path, Path] | None:
    """Return ``(workspace_root, product_runs_dir)`` for the rightmost ``PRODUCT_RUNS_DIR`` in *path*."""
    parts = Path(path).parts
    n = len(_RUNS_PARTS)
    for i in range(len(parts) - n, 0, -1):
        if parts[i:i + n] == _RUNS_PARTS:
            return Path(*parts[:i]), Path(*parts[:i + n])
    return None


def _drop_superseded_psms(psms: list[Path]) -> list[Path]:
    """A psm.tsv PTMShepherd annotated replaces the report psm.tsv named by its
    marker. Resolution: marker path (under this session's product runs root, else
    the recorded absolute path) when that file exists and still has the recorded
    hash; if the file is gone or changed, any other input with the recorded hash.
    No match -> warn and keep both (safe direction: no data dropped)."""
    drop: set[str] = set()
    for p in psms:
        marker = p.parent / "ptmshepherd_source.txt"
        if not marker.is_file():
            continue
        rel, abs_, sha = _read_supersede_marker(marker)
        if rel is None and abs_ is None:
            continue
        cands: list[str] = []
        if rel and (split := _split_runs_root(Path(os.path.realpath(p)))) is not None:
            cands.append(os.path.realpath(split[1] / rel))
        if abs_:
            cands.append(os.path.realpath(abs_))
        by_real = {os.path.realpath(q): q for q in psms}
        me = os.path.realpath(p)
        found = False
        for c in cands:
            if c in by_real and c != me:
                if sha is None or _file_sha256(Path(c)) == sha:
                    drop.add(c)
                    found = True
                    break
            elif c != me and os.path.isfile(c) and (sha is None or _file_sha256(Path(c)) == sha):
                logger.warning("ionquant: ptmshepherd marker %s names %s, which is "
                               "not among the inputs; nothing superseded", marker, c)
                found = True
                break
        if found:
            continue
        if sha:
            twins = [r for r, q in by_real.items()
                     if q is not p and r != os.path.realpath(p) and _file_sha256(Path(r)) == sha]
            if twins:
                logger.warning("ionquant: ptmshepherd marker %s source missing; "
                               "matched by content hash", marker)
                drop.update(twins)
                continue
        logger.warning("ionquant: ptmshepherd marker %s source not found; nothing superseded", marker)
    return [q for q in psms if os.path.realpath(q) not in drop]


def _ionquant_annotation(annot: str, params: dict[str, Any], near: "list[Path]") -> Path:
    """The annotation file as a path the tool can open: a relative one is the
    workspace's (the process does not run there). The run's workspace is told to
    validation and to the command alike (`_workspace_root`, so both resolve the same
    file whatever the PSM's own location); without it, the workspace holding the
    ``PRODUCT_RUNS_DIR`` directory one of `near` sits under."""
    path = Path(annot)
    if path.is_absolute():
        return path
    if root := params.get("_workspace_root"):
        return Path(root) / path
    for item in near:
        if (split := _split_runs_root(Path(item))) is not None:
            return split[0] / path
    return path


def _annotation_by_group(entries: Any) -> dict[str, str]:
    """``annotation_by_group`` as {group: file}; an entry is '<group>=<file>'."""
    out: dict[str, str] = {}
    for entry in entries or ():
        group, sep, path = str(entry).partition("=")
        if not sep or not group.strip() or not path.strip():
            raise InputError(f"ionquant annotation_by_group entry {entry!r}: expected '<group>=<file>'")
        out[group.strip()] = path.strip()
    return out


def build_command(
    params: dict[str, Any], inputs: tuple[Path, ...], output_dir: Path
) -> list[str]:
    """Not declarable: it stages psm.tsv copies, writes a modlist read from their contents, and sizes the heap.

    Shape: java -Xmx<N>G IonQuant [opts] --specdir <dir>... --psm <psm.tsv>..., run as an MS1 and
    an isobaric pass when both are asked for. --specdir takes the deduplicated parent dirs of the mzML inputs.
    """
    jar = str(
        params.get("binary_path")
        or roots.resolve_ref_or_placeholder("fragpipe", "ionquant/IonQuant-1.11.20.jar")
    )
    ram_gb = _jvm_ram(params.get("ram_gb"), 8, "ionquant")

    mzmls: list[Path] = []
    psms: list[Path] = []
    for p in inputs:
        suf = p.suffix.lower()
        if suf in (".mzml", ".mzxml"):
            mzmls.append(p)
        elif suf == ".tsv" and p.name.lower() == "psm.tsv":
            psms.append(p)
    # A psm.tsv PTMShepherd annotated (its node names the report psm.tsv it was
    # made from in ptmshepherd_source.txt) replaces that report psm.tsv: FragPipe
    # runs PTMShepherd first and IonQuant reads the annotated table. Both would
    # count one run twice. Matched per file, so experiments never cross.
    psms = _drop_superseded_psms(psms)
    if not mzmls:
        raise ExecutionError("ionquant: no .mzML inputs provided")
    if not psms:
        raise ExecutionError("ionquant: no psm.tsv inputs provided")

    # IonQuant writes ion.tsv and updates psm/peptide/protein.tsv next to each
    # --psm file (in place). Stage them into output_dir so products stay inside
    # the node's own directory instead of mutating the input (e.g. a shared
    # baseline psm.tsv), and so single-experiment runs surface capturable
    # outputs. Multi-experiment → per-experiment subdir to avoid the psm.tsv
    # name collision.
    from topdown_agent.service import beneath_io

    preview = _previewing()
    if not preview:
        beneath_io.ensure_root_dir(output_dir)
    staged_psms: list[Path] = []
    src_psms = [(_staging.staged_source(output_dir, p) or p) if not preview else p for p in psms]
    # the experiment group of each psm.tsv, from the directory the report wrote it in: the staged
    # copy of a single psm.tsv sits straight under the output folder and no longer says it
    groups = [s.parent.name for s in src_psms]
    for psm, src_psm in zip(psms, src_psms, strict=True):
        exp_dir = output_dir if len(psms) == 1 else output_dir / src_psm.parent.name
        exp_rel = "." if len(psms) == 1 else src_psm.parent.name
        if not preview:
            beneath_io.mkdir_p(output_dir, exp_rel)
        dst = exp_dir / psm.name
        psm_rel = psm.name if exp_rel == "." else f"{exp_rel}/{psm.name}"
        if not preview:
            if psm.resolve() != dst.resolve():
                beneath_io.copy_into_beneath(psm, output_dir, psm_rel, follow_src=True, mode=None, preserve_stat=True)
            for sib in ("peptide.tsv", "protein.tsv"):
                src = src_psm.parent / sib
                sib_rel = sib if exp_rel == "." else f"{exp_rel}/{sib}"
                if src.exists() and not os.path.lexists(exp_dir / sib):
                    beneath_io.copy_into_beneath(
                        src, output_dir, sib_rel, follow_src=True, mode=None, preserve_stat=True,
                    )
        staged_psms.append(dst)
    psms = staged_psms

    # IonQuant rounds each modification mass and "corrects" it against a
    # built-in theoretical list; PTM masses absent from that list (GlyGly
    # 114.04293, acetyl 42.01056, the TMT-delta offsets used by ubiquitin/
    # acetyl workflows) abort the run with "Failed to correct the modification
    # mass". FragPipe sidesteps this by passing --modlist with every mass
    # present in the data. Reproduce that: harvest the masses straight from
    # each staged psm.tsv's "Assigned Modifications" column.
    mod_masses: set[str] = set()
    for psm in psms:
        try:
            plines = psm.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        if not plines:
            continue
        phdr = plines[0].split("\t")
        # Per-modification columns added by PTMProphet/philosopher carry the
        # full-precision *theoretical* mass in their header (e.g. "K:42.01056",
        # "STY:79.96633 Best Localization") — exactly what IonQuant needs to
        # recognise the mod and skip mass correction, even when no PSM was
        # actually assigned that mod. This is the authoritative source.
        for col in phdr:
            mod_masses.update(re.findall(r":(\-?\d+\.\d+)", col))
        if "Assigned Modifications" in phdr:
            ai = phdr.index("Assigned Modifications")
            for prow in plines[1:]:
                pcols = prow.split("\t")
                if ai < len(pcols) and pcols[ai]:
                    mod_masses.update(re.findall(r"\(([\-\d.]+)\)", pcols[ai]))
    # PTM-Shepherd's glyco pass reports every glycan mass in its search space
    # (ptm-shepherd-output/glyco_masses_list.txt), not just the ones it ended up
    # assigning, and FragPipe appends that whole file to the modlist before
    # IonQuant runs (truth: the `AppendFile` command in glyco-N-TMT /
    # glyco-N-LFQ). Harvesting the staged psm.tsv alone would only cover the
    # assigned subset, and IonQuant aborts with "Failed to correct the
    # modification mass" on any mass it does not know.
    glyco_masses: set[str] = set()
    for p in inputs:
        if p.name.lower() != "glyco_masses_list.txt":
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        glyco_masses.update(re.findall(r"^\s*(\-?\d+\.\d+)\s*$", text, re.M))
    mod_masses |= glyco_masses
    modlist_path: Path | None = None
    if mod_masses:
        modlist_path = output_dir / "modmasses_ionquant.txt"
        if not preview:
            beneath_io.write_text_atomic(
                output_dir, "modmasses_ionquant.txt",
                "\n".join(sorted(mod_masses, key=float)) + "\n", mkdir_parents=False,
            )

    # Dedupe parent directories while preserving order.
    seen_dirs: set[str] = set()
    specdirs: list[str] = []
    for p in mzmls:
        d = str(p.parent)
        if d not in seen_dirs:
            seen_dirs.add(d)
            specdirs.append(d)

    java_head = [_java_bin(params), f"-Xmx{ram_gb}G", *_ionquant_launch(jar)]
    # Everything except the two --perform-* switches and --annotation, which
    # differ between the MS1 and the isobaric pass (see the two-pass note at
    # the end of this function).
    annotation_argv: list[str] = []
    cmd: list[str] = [
        "--threads",       f"{int(v) if (v := params.get('threads')) is not None else 0}",
        "--mztol",         f"{float(params.get('mztol_ppm', 10.0))}",
        "--rttol",         f"{float(params.get('rttol_min', 0.4))}",
        "--minisotopes",   f"{int(params.get('minisotopes', 2))}",
        "--minscans",      f"{int(params.get('minscans', 3))}",
        "--maxlfq",        "1" if params.get("maxlfq", True) else "0",
        "--mbr",           "1" if params.get("mbr", False) else "0",
        "--normalization", "1" if params.get("normalization", True) else "0",
        "--msstats",       "1" if params.get("msstats", False) else "0",
    ]
    if params.get("perform_isoquant", False):
        cmd += [
            "--isotype", str(params.get("isotype", "TMT-10")),
            "--isolevel", f"{int(params.get('isolevel', 2))}",
        ]
        if (isotol := params.get("isotol_ppm")) is not None:
            cmd += ["--isotol", f"{float(isotol)}"]
        if modlist_path is not None:
            cmd += ["--modlist", str(modlist_path)]
        # IonQuant reads the channel→sample map per psm.tsv via
        # --annotation <psm.tsv path>=<annotation file>. Without it isoquant
        # extracts no reporter-ion columns and TMT-Integrator later fails.
        annot = str(params.get("annotation_file") or "").strip()
        by_group = _annotation_by_group(params.get("annotation_by_group"))
        if annot or by_group:
            for psm, group in zip(psms, groups):
                one = by_group.get(group) or annot
                if not one:
                    raise InputError(
                        f"ionquant: no annotation for experiment group {group!r} "
                        f"(annotation_by_group has {sorted(by_group)}); another group's file is not used")
                one = str(_ionquant_annotation(one, params, [output_dir, *psms]))
                annotation_argv += ["--annotation", f"{psm}={one}"]
    elif modlist_path is not None:
        # Whenever the modification-mass table is written it goes to IonQuant, not only
        # for glyco. FragPipe's own runs pass --modlist on every MS1-quantification run,
        # listing every modification mass:
        #   LFQ-MBR       → 15.9949 42.0106 57.02146
        #   LFQ-ubiquitin → 15.9949 42.0106 57.02146 114.04293
        # Without it, a PTM mass outside the table stops IonQuant with "Failed to correct
        # the modification mass" (see the comment above this function).
        cmd += ["--modlist", str(modlist_path)]
    # IonQuant 1.11.20+ requires --multidir when --mbr 1; it's where the
    # combined_* TSVs land. Same dir as our step output keeps everything
    # co-located and matches FragPipe's own behavior. Several psm.tsv are
    # several experiments, and only --multidir makes IonQuant write the
    # cross-experiment tables (combined_protein.tsv with one Intensity /
    # MaxLFQ Intensity column per experiment) — without it a multi-sample LFQ
    # ended with per-experiment tables only (case ③, P17). FragPipe passes it
    # on every MS1 quant run, MBR or not (chemprot-ABPP-ipIAA: --mbr 0).
    if params.get("mbr", False) or len(psms) > 1:
        cmd += ["--multidir", str(output_dir)]
    # The MBR/FDR block is NOT gated on --mbr: FragPipe sends it on every
    # label-free run, MBR or not (chemprot-ABPP-ipIAA has --mbr 0 and still
    # carries --mbrrttol/--ionfdr/…), and IonQuant's transferred-ion FDR
    # thresholds also bound the requantify pass. Gating it here dropped
    # `--ionfdr 0.01` from six templates. Same "only when set" rule as
    # everywhere else, so an unset param still means IonQuant's own default.
    for key, flag, caster in (
        ("mbrrttol",   "--mbrrttol",   float),
        ("mbrimtol",   "--mbrimtol",   float),
        ("mbrtoprun",  "--mbrtoprun",  int),
        ("mbrmincorr", "--mbrmincorr", float),
        ("ionfdr",     "--ionfdr",     float),
        ("peptidefdr", "--peptidefdr", float),
        ("proteinfdr", "--proteinfdr", float),
    ):
        value = params.get(key)
        if value is not None:
            cmd += [flag, str(caster(value))]

    # Ion mobility (timsTOF) + protein-level quantification strategy.
    cmd += ["--ionmobility", "1" if params.get("ionmobility", False) else "0"]
    cmd += ["--site-reports", "1" if params.get("site_reports", True) else "0"]
    if params.get("ibaq", False):
        cmd += ["--ibaq", "1"]
    cmd += ["--writeindex", "1" if params.get("writeindex", False) else "0"]
    for key, flag, caster in (
        ("imtol",         "--imtol",         float),
        ("minions",       "--minions",       int),
        ("minexps",       "--minexps",       int),
        ("minfreq",       "--minfreq",       float),
        ("topn_ions",     "--tp",            int),
        ("uniqueness",    "--uniqueness",    int),
        ("intensitymode", "--intensitymode", int),
        ("locprob",       "--locprob",       float),
    ):
        value = params.get(key)
        if value is not None:
            cmd += [flag, str(caster(value))]
    if excludemods := str(params.get("excludemods") or "").strip():
        cmd += ["--excludemods", excludemods]

    # Isotope labelling (SILAC / dimethyl / …).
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
        # A labelled run defaults to re-quantifying the missing partner.
        requantify = True
    if requantify is not None:
        cmd += ["--requantify", "1" if requantify else "0"]

    cmd.extend(_extra_argv(params.get("extra_cmdline")))
    for d in specdirs:
        cmd += ["--specdir", d]
    for psm in psms:
        cmd += ["--psm", str(psm)]

    want_ms1 = bool(params.get("perform_ms1quant", True))
    want_iso = bool(params.get("perform_isoquant", False))

    def _switches(ms1: bool, iso: bool) -> list[str]:
        return ["--perform-ms1quant", "1" if ms1 else "0",
                "--perform-isoquant", "1" if iso else "0"]

    # FragPipe invokes IonQuant TWICE for isobaric workflows — once for MS1
    # feature quant, once for reporter-ion quant — and so must we. Asking a
    # single process for both (`--perform-ms1quant 1 --perform-isoquant 1`)
    # silently drops the MS1 result: the isobaric pass rewrites psm.tsv and
    # leaves the `Intensity` column at 0. With every other flag identical,
    # a fused call zeroes MS1 intensity while two split calls preserve what
    # the first wrote, matching FragPipe's own logs. TMT-Integrator reads
    # that column as its reference intensity, so with the fused call every
    # TMT run silently fell back to "summed MS2 reporter ion" instead.
    if want_ms1 and want_iso:
        pass1 = java_head + _switches(True, False) + cmd
        pass2 = java_head + _switches(False, True) + cmd + annotation_argv
        return StepPlan((stepplan.run(pass1), stepplan.run(pass2)))
    return java_head + _switches(want_ms1, want_iso) + cmd + annotation_argv


def parse_progress(
    line: str, params: dict[str, Any], status: str, elapsed: float
) -> ToolProgress | None:
    """IonQuant prints `YYYY-MM-DD HH:MM:SS LEVEL - msg` lines. Surface the
    high-signal milestones so a long run doesn't look frozen."""
    del params, status
    m = re.search(r"\b(INFO|WARN|ERROR)\s+-\s+(.+)$", line)
    if not m:
        return None
    msg = m.group(2).strip()
    milestones = (
        "Reading psm.tsv", "Extracting features", "MaxLFQ",
        "Writing", "Match-between-runs", "Done",
    )
    if not any(needle in msg for needle in milestones):
        return None
    return ToolProgress(
        tool="ionquant",
        status="completed" if "Done" in msg else "running",
        message=msg[:200],
        timestamp="",
        elapsed_seconds=elapsed,
        last_log_line=line.strip()[:200],
    )


def validate_inputs(
    inputs: tuple[Path, ...], params: dict[str, Any]
) -> None:
    mzmls = [p for p in inputs if p.suffix.lower() in (".mzml", ".mzxml")]
    psms = [p for p in inputs if p.suffix.lower() == ".tsv" and p.name.lower() == "psm.tsv"]
    if not mzmls:
        raise InputError("ionquant requires at least one .mzML spectral input")
    if not psms:
        raise InputError("ionquant requires at least one psm.tsv (from philosopher-report)")
    for p in mzmls + psms:
        if not p.exists():
            raise InputError(f"ionquant input does not exist: {p}")
    annot = str(params.get("annotation_file") or "").strip()
    if annot and params.get("perform_isoquant", False):
        resolved = _ionquant_annotation(annot, params, psms)
        if not resolved.exists():
            raise InputError(
                f"ionquant annotation_file does not exist: {resolved}"
                + (f"（参数值为 {annot}，相对路径按工作区解析）" if resolved != Path(annot) else "")
                + "；请改用 run_workflow 的 annotation_path，或给出存在的文件路径")
    if params.get("perform_isoquant", False):
        for group, path in _annotation_by_group(params.get("annotation_by_group")).items():
            if not _ionquant_annotation(path, params, psms).exists():
                raise InputError(f"ionquant annotation_by_group: the file of group {group!r} does not "
                                 f"exist: {_ionquant_annotation(path, params, psms)}")
        # FragPipe refuses sample names that repeat across the annotation files of several plexes
        owner: dict[str, Path] = {}
        for path in dict.fromkeys(_annotation_by_group(params.get("annotation_by_group")).values()):
            file = _ionquant_annotation(path, params, psms)
            try:
                lines = file.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            for line in lines:
                cols = line.strip().split(None, 1)
                if len(cols) == 2 and not line.lstrip().startswith("#"):
                    if owner.setdefault(cols[1].strip(), file) != file:
                        raise InputError(
                            f"ionquant annotation_by_group: sample name {cols[1].strip()!r} is in both "
                            f"{owner[cols[1].strip()]} and {file}; FragPipe requires annotation sample "
                            "names to be unique across plexes")
    # --ionmobility 1 on an mzML without ion mobility loads the first file and
    # dies with ArrayIndexOutOfBoundsException (timsTOF data exported as plain
    # m/z + intensity arrays). Refused here rather than switched off quietly:
    # the flag changes how features are extracted, so dropping it is the
    # caller's decision to make, and this message is what tells them to.
    if params.get("ionmobility", False):
        from topdown_agent.service.hookkit import mzml_ion_mobility
        without = [p.name for p in dict.fromkeys(mzmls)
                   if p.suffix.lower() == ".mzml" and mzml_ion_mobility(p) is False]
        if without:
            raise InputError(
                "ionquant: ionmobility=true, but these mzML files carry no ion mobility "
                "(no ion mobility array or 1/K0 value in their first spectra): "
                + _few(without)
                + ". IonQuant would crash loading them. Set ionmobility=false for this data."
            )


def required_alt_when(params: dict[str, Any]) -> tuple[str, ...]:
    """Extra `required_any` alternatives for IonQuant, given the run's params."""
    if (not bool(params.get("perform_ms1quant", True))
            and bool(params.get("perform_isoquant", False))):
        return ("psm.tsv", "*/psm.tsv")
    return ()
