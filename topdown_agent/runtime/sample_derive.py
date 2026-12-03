"""Parameters the aggregating steps take from the sample manifest (P3-A3, design 4.1-4.3).

Pure apart from ``write_files``: ``derive`` returns the parameters to inject and the annotation
files the run must write; the run path (``dag_runner``) and the preflight call the same
``derive`` with the same arguments, so what is checked is what runs.

Formats are those of FragPipe 24's own headless dry-run (``phase3/a3/fp-dryrun``): a group
directory is ``<experiment>_<bioreplicate>``, ``<experiment>`` when the bioreplicate is empty.
IonQuant's isobaric pass takes one ``--annotation <group>/psm.tsv=<file>`` per group, and
FragPipe refuses annotation sample names that repeat across plexes
("The sample names must be unique among all experiments").

Conflict rules (``params`` are the step's own parameters plus the caller's overrides and the
run-level bindings, never the spec's defaults, so "absent" means nobody set it):

  philosopher-report ``experiments``   absent -> derived from the manifest (only when its
                                       experiment column is filled), otherwise one per injection
                                       when feeding LFQ. Present, even ``[]`` ("one
                                       experiment") -> the user's; nothing is derived.
  ionquant ``annotation_by_group``     absent -> derived (isobaric pass only, plexes in the
                                       manifest, experiment column filled). Present, even ``[]``
                                       -> the user's; nothing is derived.
  ionquant ``annotation_file``         non-empty -> the user's: the manifest derives nothing for
                                       that step (one file for every group, as before). Empty or
                                       absent -> the manifest may derive.
  custom groups                        a philosopher-report step of the run has ``experiments``
                                       present: the group directories are the user's, not the
                                       manifest's, so ionquant derives nothing and cannot ask for
                                       a manifest group's annotation.
  tmtintegrator ``annotation_file``    non-empty -> the user's. Empty or absent -> the first used
                                       plex's file (the tool only needs one to exist; the
                                       channel map reaches the reports through IonQuant).
Run-time refusals, whatever the tool: ``EXPERIMENT_PARTIAL``, ``PLEX_SPEC_MISMATCH``,
``PLEX_SAMPLE_DUPLICATE`` (the version builder refuses the first two already).

Derived files are named after their content (``<sha256[:16]>.txt``) in one stable folder, so
the same manifest gives the same parameter value in every run (a step's identity can match) and
changed content gives a different one.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from topdown_agent.runtime import run_io
from topdown_agent.runtime.samples import SampleSet
from topdown_agent.service import beneath_io


class DeriveError(Exception):
    """The manifest cannot drive this step; the message starts with the refusal code."""


@dataclass
class Derived:
    params: dict[str, Any] = field(default_factory=dict)
    files: dict[Path, str] = field(default_factory=dict)      # annotation file -> its text


def group_name(row: Mapping) -> str:
    exp, rep = row.get("experiment"), row.get("bio_rep")
    return f"{exp}_{rep}" if rep else str(exp)


def _rows(samples: SampleSet) -> list[Mapping]:
    return [samples.rows[k] for k in samples.keys if k in samples.rows]


def _check_experiments(rows: list[Mapping]) -> bool:
    """Whether the manifest names experiments at all; a partly filled column is refused (the
    version cannot be built that way, this is the backstop for one stored by another path)."""
    named = [bool(r.get("experiment")) for r in rows]
    if any(named) and not all(named):
        raise DeriveError("EXPERIMENT_PARTIAL: 清单的实验名只填了一部分，不能决定汇总的分组")
    return any(named)


def _check_plex_specs(rows: list[Mapping], plexes: Mapping[str, Any]) -> list[str]:
    used = sorted({r["plex"] for r in rows if r.get("plex")})
    specs = {}
    for pid in used:
        p = plexes.get(pid) or {}
        specs[pid] = (p.get("brand"), len(p.get("channels") or ()), p.get("reference"))
    if len(set(specs.values())) > 1:
        detail = "; ".join(f"{p}: {b} {n} 通道, 参考 {r}" for p, (b, n, r) in specs.items())
        raise DeriveError("PLEX_SPEC_MISMATCH: 同一次运行内各 plex 的规格必须一致，"
                          f"混规格请分成两次运行：{detail}")
    return used


def _annotation(pid: str, plex: Mapping[str, Any]) -> list[tuple[str, str]]:
    """(channel, sample name) in channel order; a channel the plex does not name gets
    ``<plex>_<channel>`` so no other plex can share the name."""
    named = plex.get("samples") or {}
    return [(c, named.get(c) or f"{pid}_{c}") for c in plex.get("channels") or ()]


def _declared(tool: Any, specs: Mapping[str, Any] | None) -> Any:
    """The ``samples`` declaration (None when it takes nothing from the manifest) of ``tool``:
    a spec, or a tool name looked up in ``specs`` (default: the builtin tools)."""
    if not isinstance(tool, str):
        return getattr(tool, "samples", None)
    if specs is None:
        from topdown_agent.service.specs import TOOL_SPECS as specs
    return getattr(specs.get(tool), "samples", None)


def _capable(tool: str, capability: str, specs: Mapping[str, Any] | None) -> bool:
    if specs is None:
        from topdown_agent.service.specs import TOOL_SPECS as specs
    return capability in getattr(specs.get(tool), "capabilities", ())


def custom_report_groups(steps: Iterable[tuple[str, Mapping[str, Any]]],
                         specs: Mapping[str, Any] | None = None) -> bool:
    """Whether a step among ``(tool, params)`` that derives report groups has them set."""
    for tool, params in steps:
        decl = _declared(tool, specs)
        if decl is not None and decl.derives == "experiments" and decl.param in params:
            return True
    return False


def _label_free(tool: str, params: Mapping[str, Any], specs: Mapping[str, Any] | None) -> bool:
    """A quantification step whose manifest annotation is off: it reads label-free intensities."""
    decl = _declared(tool, specs)
    return bool(decl is not None and decl.when and not params.get(decl.when, False))


def lfq_report_steps(steps: Iterable[tuple[str, str, Mapping[str, Any]]],
                     edges: Iterable[tuple[str, str]],
                     specs: Mapping[str, Any] | None = None) -> set[str]:
    """Reports feeding label-free quantification need a per-injection fallback."""
    steps = {sid: (tool, params) for sid, tool, params in steps}
    parents: dict[str, set[str]] = {}
    for src, dst in edges:
        parents.setdefault(dst, set()).add(src)
    pending = [sid for sid, (tool, params) in steps.items() if _label_free(tool, params, specs)]
    seen: set[str] = set()
    while pending:
        sid = pending.pop()
        if sid not in seen:
            seen.add(sid)
            pending.extend(parents.get(sid, ()))
    reports = {sid for sid in seen
               if sid in steps and _capable(steps[sid][0], "sample_grouped_report", specs)}
    for report in tuple(reports):
        pending, ancestors = list(parents.get(report, ())), set()
        while pending:
            sid = pending.pop()
            if sid not in ancestors:
                ancestors.add(sid)
                pending.extend(parents.get(sid, ()))
        # A workflow explicitly combining PSMs no longer has individual
        # injections to group. Keep that workflow's existing pooled report.
        if any(_capable(steps[sid][0], "psm_validation", specs) and steps[sid][1].get("combine", True)
               for sid in ancestors if sid in steps):
            reports.discard(report)
    return reports


def _text_path(ann_dir: Path, text: str) -> Path:
    return ann_dir / f"{hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}.txt"


def derive(tool: Any, params: Mapping[str, Any], samples: SampleSet | None, ann_dir: Path,
           *, custom_groups: bool = False, per_run: bool = False) -> Derived:
    """What the manifest adds to ``params`` for ``tool`` (rules: module docstring; which rule a
    tool follows is its tool.yaml ``samples``)."""
    out = Derived()
    decl = _declared(tool, None)
    if decl is None:
        return out
    if samples is None and decl.derives != "experiments":
        return out
    rows = _rows(samples) if samples is not None else []
    if decl.check_plex:
        _check_plex_specs(rows, samples.plexes)
    set_file = bool(str(params.get("annotation_file") or "").strip())
    if decl.derives == "experiments":
        if decl.param not in params:
            if _check_experiments(rows):
                out.params[decl.param] = [f"{group_name(r)}={r['sample_key']}" for r in rows]
            elif per_run:
                out.params[decl.param] = ["*"]
    elif decl.derives == "by_group":
        if (params.get(decl.when) and decl.param not in params
                and not set_file and not custom_groups):
            _by_group(rows, samples.plexes, ann_dir, out, decl.param)
    elif not set_file:
        paths = _plex_files(rows, samples.plexes, ann_dir, out)
        if paths:
            out.params[decl.param] = str(next(iter(paths.values())))
    return out


def _plain(key: str, value: Any) -> Any:
    """A value as it is compared: blank is None, a file is its name (the folder is the run's)."""
    if value in (None, "", [], ()):
        return None
    if key == "annotation_file":
        return os.path.basename(str(value).replace("\\", "/"))
    if key == "annotation_by_group":
        return [f"{g}={os.path.basename(p.replace(chr(92), '/'))}"
                for g, _, p in (str(e).partition("=") for e in value)]
    return list(value)


def stale_keys(tool: Any, params: Mapping[str, Any], recorded: Mapping[str, Any], samples: SampleSet,
               *, custom_groups: bool = False, per_run: bool = False) -> list[str]:
    """The manifest-derived parameter of ``tool`` whose value now differs from what a run recorded
    (``recorded`` = that run's parameters). Nothing for one the user sets (``params`` says so: an
    edit is judged elsewhere), nor when the manifest cannot be derived from at all (the run itself
    refuses that, with its reason)."""
    decl = _declared(tool, None)
    if decl is None:
        return []
    key = decl.param
    if (str(params.get(key) or "").strip() if key == "annotation_file" else key in params):
        return []
    try:
        now = derive(tool, params, samples, Path("."), custom_groups=custom_groups,
                     per_run=per_run).params.get(key)
    except DeriveError:
        return []
    return [] if _plain(key, now) == _plain(key, recorded.get(key)) else [key]


def _write_single_file(path: Path, text: str, root: str | os.PathLike[str] | None,
                       workspace_root: str | os.PathLike[str] | None) -> None:
    """Write one derived annotation file atomically and read-verify its text."""
    base_root, rel = run_io.beneath_loc(path, (root, workspace_root))
    if root is None and workspace_root is None and not os.path.lexists(base_root):
        beneath_io.ensure_root_dir(base_root)
    try:
        if run_io.read_text_beneath(base_root, rel) == text:
            return
    except (OSError, UnicodeDecodeError):
        pass
    beneath_io.write_text_atomic(base_root, rel, text, mode=0o666, mkdir_parents=True)
    try:
        held = run_io.read_text_beneath(base_root, rel)
    except UnicodeDecodeError:                  # not text at all: the same refusal as other wrong content
        held = None
    if held != text:
        raise OSError(f"annotation file {path} does not hold what was written")


def write_files(
    files: Mapping[Path, str],
    *,
    root: str | os.PathLike[str] | None = None,
    workspace_root: str | os.PathLike[str] | None = None,
) -> None:
    """Write each file whole or not at all (temp file, then rename) and check what is there;
    a file already holding the text is left alone, a damaged one is replaced."""
    for path, text in files.items():
        beneath_io.call_with_anchor(workspace_root, _write_single_file, path, text, root, workspace_root)


def _plex_files(rows: list[Mapping], plexes: Mapping[str, Any], ann_dir: Path,
                out: Derived) -> dict[str, Path]:
    """Render the annotation of every plex a row uses; plex -> file. Sample names must be unique
    across plexes (FragPipe refuses otherwise)."""
    seen: dict[str, str] = {}                      # sample name -> plex that first used it
    paths: dict[str, Path] = {}
    for pid in dict.fromkeys(r["plex"] for r in rows if r.get("plex")):
        lines = []
        for chan, name in _annotation(pid, plexes[pid]):
            if seen.setdefault(name, pid) != pid:
                raise DeriveError(
                    f"PLEX_SAMPLE_DUPLICATE: 样本名 {name!r} 在 plex {seen[name]} 与 {pid} 中重复；"
                    "FragPipe 要求注释里的样本名在所有 plex 间唯一")
            lines.append(f"{chan}\t{name}")
        text = "\n".join(lines) + "\n"
        paths[pid] = _text_path(ann_dir, text)
        out.files[paths[pid]] = text
    return paths


def _by_group(rows: list[Mapping], plexes: Mapping[str, Any], ann_dir: Path, out: Derived,
              param: str) -> None:
    if not _check_experiments(rows):
        return
    owner: dict[str, str] = {}
    for r in rows:
        if r.get("plex"):
            g = group_name(r)
            if owner.setdefault(g, r["plex"]) != r["plex"]:
                raise DeriveError(f"PLEX_GROUP_SPLIT: 实验组 {g} 的样本分属不同的 plex")
    paths = _plex_files(rows, plexes, ann_dir, out)
    if owner:
        out.params[param] = [f"{g}={paths[pid]}" for g, pid in owner.items()]
