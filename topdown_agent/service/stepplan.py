"""A tool run as ordered steps, each started on its own (design §3, "steps").

A builder that needs more than one program used to return
``["bash", "-c", "a && b"]`` and run its preparation — `philosopher workspace
--init`, `database --annotate`, symlinks — while it built that argv. Both
went around the launcher: bash does not exist on Windows, and the preparation
ran with no job, no limit and no cancel, before anyone had approved the run.

A builder now returns a :class:`StepPlan` instead. Building it has no side
effect; the runner executes the steps in order, every program through
``platform_layer.proc``, stops at the first that fails (``&&``), and a cancel
reaches whichever step is running, preparation included. The limits are the
run's: one wall clock for the whole plan, and on Windows one CPU budget.

A step is one of:

``Run``      a program. ``cwd`` None means the node's output directory.
             ``prepare`` marks what used to happen while the argv was built:
             its output is not the tool's log, and a failure is an execution
             error, as the ``subprocess.run(check=True)`` it replaces was.
``Link``     link ``dst`` -> ``src`` unless ``dst`` already exists: a symlink
             on POSIX, hard links on Windows (platform_layer.fs.link_or_copy).
             With ``scan_index``, an mzML whose spectrum ``index`` is not
             ``scan - 1`` is staged as a corrected copy instead.
``MakeDir``  create one directory (its parent must exist).
``SeedMeta`` copy an upstream philosopher workspace's ``.meta`` state into
             ``dst``'s, except ``meta.bin`` (it records an absolute home).

Stdlib only (platform_layer is too): hookkit, which toolpack hooks import,
builds these.
"""
from __future__ import annotations

import os
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence, Union

from topdown_agent.service import staging


@dataclass(frozen=True, slots=True)
class Run:
    argv: tuple[str, ...]
    cwd: str | None = None
    prepare: bool = False


@dataclass(frozen=True, slots=True)
class Link:
    src: str
    dst: str
    scan_index: bool = False


@dataclass(frozen=True, slots=True)
class MakeDir:
    path: str


@dataclass(frozen=True, slots=True)
class SeedMeta:
    src_dir: str
    dst_dir: str
    workspace_root: str | None = None


Step = Union[Run, Link, MakeDir, SeedMeta]


def run(argv: Sequence[object], cwd: object = None, *, prepare: bool = False) -> Run:
    return Run(tuple(str(a) for a in argv), None if cwd is None else str(cwd), prepare)


@dataclass(frozen=True, slots=True)
class StepPlan:
    steps: tuple[Step, ...]

    def __post_init__(self) -> None:
        if not any(isinstance(s, Run) and not s.prepare for s in self.steps):
            raise ValueError("a plan needs at least one program step")

    @property
    def main(self) -> tuple[Run, ...]:
        """The program steps that are the tool's run (not its preparation)."""
        return tuple(s for s in self.steps if isinstance(s, Run) and not s.prepare)

    def display(self) -> str:
        """The main steps as one line, for people: ``a && b``, and a step with
        its own directory as ``( cd D && x && y )``. Never executed."""
        parts: list[str] = []
        group_cwd: str | None = None
        group: list[str] = []

        def close() -> None:
            if group:
                parts.append(f"( cd {shlex.quote(group_cwd or '')} && " + " && ".join(group) + " )")
                group.clear()

        for step in self.main:
            text = " ".join(shlex.quote(a) for a in step.argv)
            if step.cwd is None:
                close()
                parts.append(text)
                continue
            if step.cwd != group_cwd:
                close()
                group_cwd = step.cwd
            group.append(text)
        close()
        return " && ".join(parts)

    def preview(self) -> tuple[str, ...]:
        """What the validation preview shows: a one-step plan's argv, else the line."""
        main = self.main
        if len(main) == 1 and main[0].cwd is None:
            return main[0].argv
        return (self.display(),)

    def record(self) -> list[dict[str, object]]:
        """Every step, for the run's execution record."""
        out: list[dict[str, object]] = []
        for s in self.steps:
            if isinstance(s, Run):
                out.append({"run": list(s.argv), **({"cwd": s.cwd} if s.cwd else {}),
                            **({"prepare": True} if s.prepare else {})})
            elif isinstance(s, Link):
                out.append({"link": s.dst, "to": s.src, **({"scan_index": True} if s.scan_index else {})})
            elif isinstance(s, MakeDir):
                out.append({"mkdir": s.path})
            else:
                out.append({"seed_meta": s.dst_dir, "from": s.src_dir})
        return out


def as_plan(command: "StepPlan | Sequence[object]") -> StepPlan:
    """A builder's result as a plan: a plain argv is a one-step plan."""
    if isinstance(command, StepPlan):
        return command
    return StepPlan((run(command),))


# ── the in-process steps ─────────────────────────────────────────────────────


def do_link(step: Link, *, output_root: str | Path | None = None,
            workspace_root: str | Path | None = None) -> None:
    from . import beneath_io

    dst = Path(step.dst)
    with beneath_io.anchor_scope(workspace_root):
        if output_root is not None:
            rel_parent = beneath_io.rel_from_path(output_root, dst.parent, allow_root=True)
            beneath_io.rel_from_path(output_root, dst, allow_root=False)
            beneath_io.ensure_root_dir(output_root)
            beneath_io.mkdir_p(output_root, rel_parent)
        elif dst.parent.exists():
            os.close(beneath_io.open_dir(dst.parent, "."))
        if os.path.lexists(dst):
            if not step.scan_index:
                return
            # A corrected copy belongs to the source it was made from, which may have
            # changed since (a retry in the same directory): make it again. Only the
            # entry itself goes (a link is not followed).
            if dst.is_dir() and not dst.is_symlink():
                return
            staging.remove_leftover(dst, step.src)
        if step.scan_index and dst.suffix.lower() == ".mzml":
            from topdown_agent.service import mzml_rewrite
            if mzml_rewrite.has_shifted_scan_index(Path(step.src)):
                mzml_rewrite.scan_indexed_copy(Path(step.src), dst)
                return
        # Hard links on Windows: what is staged here is read by the tool (spectra,
        # pepXML, prot.xml for philosopher, a toolpack's `stage:` inputs), and a
        # tool writing into it would reach the original through a symlink as well.
        if output_root is not None and staging._context.get() is None:
            with staging.run_scope(output_root, (step.src,), None, None):
                staging.link_or_copy(step.src, dst)
        else:
            staging.link_or_copy(step.src, dst)


def do_mkdir(step: MakeDir, *, output_root: str | Path | None = None,
             workspace_root: str | Path | None = None) -> None:
    from . import beneath_io

    target = Path(step.path)
    with beneath_io.anchor_scope(workspace_root):
        if output_root is not None:
            rel = beneath_io.rel_from_path(output_root, target, allow_root=True)
            beneath_io.mkdir_p(output_root, rel)
            return
        if target.parent != target:
            beneath_io.mkdir_p(target.parent, target.name)
        else:
            beneath_io.ensure_root_dir(target)


def _validate_seed_meta_paths(
    src_dir: Path, src_meta: Path, dst_dir: Path, dst_meta: Path, workspace_root: str | Path | None,
) -> None:
    from topdown_agent.service import toolsandbox_mounts as tm

    tm.validate_host_output_dir(dst_dir, workspace_root=workspace_root)
    tm.check_host_dir_nofollow(dst_meta, output_root=dst_dir, workspace_root=workspace_root, check_entries=True)
    policy = tm.build_host_policy(workspace_root, output_root=dst_dir)
    if policy.exec_policy.own_ws_real is None:
        return
    if os.path.lexists(src_dir):
        tm.validate_host_read_path(src_dir, policy)
    if os.path.lexists(src_meta):
        tm.validate_host_tree_reads(src_meta, policy, skip_names=frozenset({"meta.bin"}))


def do_seed_meta(step: SeedMeta, *, workspace_root: str | Path | None = None) -> None:
    src_dir = Path(step.src_dir)
    src_meta = src_dir / ".meta"
    dst_dir = Path(step.dst_dir)
    dst_meta = dst_dir / ".meta"
    ws_root = workspace_root if workspace_root is not None else step.workspace_root
    _validate_seed_meta_paths(src_dir, src_meta, dst_dir, dst_meta, ws_root)
    if not src_meta.is_dir():
        return
    from . import beneath_io

    items = [item for item in sorted(src_meta.iterdir()) if item.name != "meta.bin" and item.is_file()]
    with beneath_io.anchor_scope(ws_root):
        beneath_io.mkdir_p(dst_dir, ".meta")
        for item in items:
            beneath_io.copy_into_beneath(
                item, dst_dir, f".meta/{item.name}", follow_src=True, preserve_stat=True,
            )


def do_local(
    step: Step, *, workspace_root: str | Path | None = None, output_root: str | Path | None = None,
) -> None:
    """Carry out a step that starts no program. Blocking: call off the loop."""
    if isinstance(step, Link):
        do_link(step, output_root=output_root, workspace_root=workspace_root)
    elif isinstance(step, MakeDir):
        do_mkdir(step, output_root=output_root, workspace_root=workspace_root)
    elif isinstance(step, SeedMeta):
        do_seed_meta(step, workspace_root=workspace_root)
    else:
        raise TypeError(f"not a local step: {step!r}")


def run_blocking(plan: StepPlan, *, cwd: object,
                 start: "Callable[[list[str], str], int]") -> int:
    """For scripts outside the service: carry out *plan* in order — each program
    by ``start(argv, cwd)``, which returns its exit code, each local step here —
    and stop at the first program that fails, as the runner does. Returns the
    last exit code (0 when every program succeeded)."""
    code = 0
    for step in plan.steps:
        if not isinstance(step, Run):
            do_local(step)
            continue
        code = start(list(step.argv), step.cwd or str(cwd))
        if code != 0:
            break
    return code


__all__ = ["Link", "MakeDir", "Run", "SeedMeta", "Step", "StepPlan", "as_plan", "do_local", "run",
           "run_blocking"]
