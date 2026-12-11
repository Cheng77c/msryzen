"""Checks made before a run exists: the inputs it reads and the disk it writes to.

Both are refusals with a reason, made before a node, a run row or an output
directory is created. Sync, touches the filesystem: call
through asyncio.to_thread from async code.

Inputs (root inputs only: files that exist before the run starts)
  .mzML / .mzXML      must end in their closing tag. A file cut off between
                      spectra decodes cleanly, so the decoder-based scan
                      (runtime/mzml_integrity.py) cannot see it; reading
                      the last 4 KB can, at any file size.
  .mzML.gz .mzMLb .mz5 .raw  and every other file: exists, is not empty. Their
                      tail is not a closing tag, so no claim is made about it.
  .d                  a directory, not empty.
  A symlink is followed; a broken one is "does not exist", not "empty".

Disk (a floor, not an estimate)
  free space must be at least max(floor, total input size), and a 1 MB probe
  file must write and read back intact. `shutil.disk_usage` cannot see a quota
  (the /share volume has filled behind a clean `df` three times), so the probe
  is the check that means something there. Runs submitted at the same moment do
  not reserve space from each other: each is checked alone.
"""
from __future__ import annotations

import logging
import os
import shutil
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from topdown_agent.runtime.run_naming import GROUP_SEG_LEN, RUN_SEG_LEN, step_dirname
from topdown_agent.workspace import missing_path_hint

from . import bounded_walk
from .hookkit import mz_file_closed

logger = logging.getLogger(__name__)

DEFAULT_MIN_FREE_BYTES = 1 << 30      # 1 GiB
DEFAULT_PROBE_BYTES = 1 << 20         # 1 MiB
#: Directory inputs (.d) are summed up to this many entries; past it the size is
#: incomplete and must be reported rather than used as a complete size.
_DIR_SCAN_LIMIT = 20000

_CLOSED_SUFFIXES = (".mzml", ".mzxml")


@dataclass(frozen=True, slots=True)
class GuardIssue:
    code: str
    field: str
    message: str
    #: The input file the issue is about; empty for one that is not about a file (disk).
    path: str = ""


def _human(n: int) -> str:
    return f"{n / (1 << 30):.2f} GB" if n >= (1 << 30) else f"{n / (1 << 20):.1f} MB"


def check_root_inputs(
    paths: Iterable[str], field: str = "raw_paths", workspace_root: str | Path | None = None,
) -> list[GuardIssue]:
    """What is wrong with the files a run will read, one issue per file.

    With ``workspace_root`` a missing file's message also lists what the
    workspace holds and any same-named files (facts only)."""
    issues: list[GuardIssue] = []
    root_listed = False       # the root listing is given once per call, not per file
    for raw in dict.fromkeys(str(p) for p in paths):
        p = Path(raw)
        try:
            if not p.exists():          # follows links: a broken one is absent
                hint = (missing_path_hint(Path(workspace_root), raw, with_root=not root_listed)
                        if workspace_root else "")
                root_listed = root_listed or bool(workspace_root)
                issues.append(GuardIssue("INPUT_NOT_FOUND", field, f"文件不存在：{raw}" + hint, raw))
                continue
            if p.is_dir():
                if p.suffix.lower() == ".d" and not any(p.iterdir()):
                    issues.append(GuardIssue("INPUT_EMPTY", field, f"目录是空的：{raw}", raw))
                continue
            if p.stat().st_size == 0:
                issues.append(GuardIssue("INPUT_EMPTY", field, f"文件是空的（0 字节）：{raw}", raw))
            elif p.name.lower().endswith(_CLOSED_SUFFIXES) and not mz_file_closed(p):
                issues.append(GuardIssue(
                    "INPUT_TRUNCATED", field,
                    f"文件没有以结束标签收尾，疑似被截断（拷贝或转换未完成）：{raw}", raw))
        except OSError as exc:
            issues.append(GuardIssue("INPUT_UNREADABLE", field, f"无法读取 {raw}：{exc}", raw))
    return issues


RESUBMIT_NOTE = "其余文件已通过检查，去掉上面列出的文件后可以重新提交。"
#: A tab that reads a sample list takes its files from the list, so "leave them out" means
#: switching those samples off on the list it already uses, not building another list.
SAMPLES_RESUBMIT_NOTE = (
    "本流程使用样本清单：在原清单上用 set_samples 的 excluded 排除对应样本后重新提交，"
    "不必另建清单（排除不改动清单版本，无需再次确认）。")


def split_refused_files(
    issues: Iterable[GuardIssue], inputs: Iterable[str],
) -> tuple[list[dict[str, str]], list[str]]:
    """(bad_files, ok_files) of a refusal: each file an issue names, with why, and the
    inputs no issue names. A file with several issues appears once, reasons joined."""
    reasons: dict[str, list[str]] = {}
    for i in issues:
        if i.path:
            reasons.setdefault(i.path, []).append(f"[{i.code}] {i.message}")
    bad = [{"path": path, "reason": "; ".join(why)} for path, why in reasons.items()]
    ok = [p for p in dict.fromkeys(str(x) for x in inputs) if p not in reasons]
    return bad, ok


def _size(raw: str) -> int:
    p = Path(raw)
    try:
        if p.is_dir():
            total = seen = 0
            for root, _dirs, files in bounded_walk.walk(p):
                for name in files:
                    seen += 1
                    if seen > _DIR_SCAN_LIMIT:
                        raise bounded_walk.TraversalIncomplete("Input size entry limit reached")
                    try:
                        total += os.stat(os.path.join(root, name)).st_size
                    except OSError:
                        pass
            return total
        return p.stat().st_size
    except bounded_walk.TraversalIncomplete:
        raise
    except OSError:
        return 0


def _existing_ancestor(path: Path) -> Path:
    p = path
    while not p.exists() and p != p.parent:
        p = p.parent
    return p


def disk_settings(config: Any) -> tuple[int, int]:
    """(floor, probe size) in bytes from `[disk]` of tool_service.toml, with defaults."""
    section = getattr(config, "disk", None) or {}
    return (int(section.get("min_free_bytes", DEFAULT_MIN_FREE_BYTES)),
            int(section.get("probe_bytes", DEFAULT_PROBE_BYTES)))


def _probe(directory: Path, size: int) -> str | None:
    """Write `size` bytes under `directory`, read them back; None when intact."""
    name = directory / f".td-disk-probe-{uuid.uuid4().hex}"
    block = os.urandom(min(size, 1 << 16)) or b"\0"
    payload = (block * (size // len(block) + 1))[:size]
    try:
        with open(name, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        got = name.read_bytes()
        if len(got) != size:
            return f"写入 {size} 字节，读回 {len(got)} 字节"
        if got != payload:
            return "读回的内容与写入的不一致"
        return None
    except OSError as exc:
        return str(exc)
    finally:
        try:
            name.unlink()
        except OSError:
            pass


def check_disk(
    directory: str | Path, inputs: Iterable[str], *,
    min_free_bytes: int = DEFAULT_MIN_FREE_BYTES, probe_bytes: int = DEFAULT_PROBE_BYTES,
) -> list[GuardIssue]:
    """Refuse when the volume under `directory` has too little room, or cannot be written."""
    where = _existing_ancestor(Path(directory))
    issues: list[GuardIssue] = []
    total = 0
    for raw in dict.fromkeys(inputs):
        try:
            total += _size(str(raw))
        except bounded_walk.TraversalIncomplete as exc:
            issues.append(GuardIssue("INPUT_SIZE_INCOMPLETE", "input_files",
                          f"无法确定输入的完整大小：{raw}（{exc}）。请选择可完整遍历的输入后重试。", str(raw)))
    need = max(min_free_bytes, total)
    free = shutil.disk_usage(where).free
    if free < need:
        issues.append(GuardIssue(
            "DISK_LOW", "output_dir",
            f"磁盘空间不足：运行至少需要约 {_human(need)}，{where} 所在磁盘只剩 {_human(free)}"))
    failed = _probe(where, probe_bytes)
    if failed is not None:
        issues.append(GuardIssue(
            "DISK_PROBE_FAILED", "output_dir",
            f"{where} 无法可靠写入（{probe_bytes} 字节探针失败：{failed}）。"
            "磁盘配额可能已满，df 看不出来"))
    return issues


# ── Linux Wine path guard (L2b §7.3) ─────────────────────────────────────────

DEFAULT_PATH_LIMIT = 259
_WINE_DRIVE = "Z:"
PATH_TOO_LONG_HINT = "缩短工作区路径或输入文件名"


@dataclass(frozen=True, slots=True)
class WineStepPaths:
    """Inputs and step directory for one step invocation checked by the Wine guard."""

    step_id: str
    spec: Any
    input_paths: tuple[str, ...] = ()
    step_dir: str = ""
    input_stems: tuple[str, ...] = ()


def wine_path_limit(spec: Any) -> int | None:
    """Return the Wine Z: character cap for ``spec``, or None for non-Wine tools."""
    from topdown_agent import platform_layer

    if platform_layer.IS_WINDOWS or spec is None or getattr(spec, "launcher", None) != "wine":
        return None
    wine_cfg = getattr(spec, "wine", None)
    if isinstance(wine_cfg, Mapping) and wine_cfg.get("path_limit") is not None:
        return int(wine_cfg["path_limit"])
    return DEFAULT_PATH_LIMIT


def longest_declared_output_suffix(spec: Any) -> str:
    """Longest declared output suffix from ``spec.outputs`` / ``expected_output_patterns``."""
    patterns = [
        o.pattern for o in getattr(spec, "outputs", ()) or () if getattr(o, "pattern", None)
    ] or list(getattr(spec, "expected_output_patterns", ()) or ())
    suffixes = []
    for pat in patterns:
        leaf = str(pat).rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
        suffixes.append(leaf.split("*", 1)[-1] if "*" in leaf else leaf)
    return max(suffixes, key=len, default="")


def _input_stem(path_str: str) -> str:
    name = path_str.rstrip("/\\").rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    dot = name.rfind(".")
    return name[:dot] if dot > 0 else name


def _step_wine_violation(step: WineStepPaths, limit: int) -> GuardIssue | None:
    suffix = longest_declared_output_suffix(step.spec)
    candidates: list[str] = [f"{_WINE_DRIVE}{inp}" for inp in step.input_paths if inp]
    stems = tuple(step.input_stems) or tuple(_input_stem(p) for p in step.input_paths if p)
    base_dir = step.step_dir.rstrip("/\\")
    if base_dir:
        for stem in stems:
            candidates.append(f"{_WINE_DRIVE}{base_dir}/{stem}{suffix}")
    over = [p for p in candidates if len(p) > limit]
    if not over:
        return None
    worst = max(over, key=len)
    tool = getattr(step.spec, "name", "tool")
    return GuardIssue(
        "PATH_TOO_LONG",
        "output_dir",
        f"步骤 {step.step_id}（{tool}）的 Wine 路径 {worst} 长 {len(worst)} 字符，"
        f"超过上限 {limit} 字符。请{PATH_TOO_LONG_HINT}。",
    )


def _step_accepts_path(spec: Any, path_str: str) -> bool:
    sfx = Path(path_str).suffix.lower()
    if not sfx:
        return True
    exts = {e.lower() for e in (getattr(spec, "supported_input_extensions", ()) or ())}
    exts.update(
        e.lower()
        for r in (getattr(spec, "input_roles", ()) or ())
        for e in (getattr(r, "extensions", ()) or ())
    )
    return not exts or sfx in exts


def check_wine_paths(steps: Iterable[WineStepPaths], extra_paths: Iterable[str] = ()) -> list[GuardIssue]:
    """Enforce ``len('Z:' + path) <= limit`` on Wine steps only; non-Wine tools are skipped."""
    extras = tuple(str(p) for p in extra_paths if p)
    issues: list[GuardIssue] = []
    refused: set[str] = set()
    for step in steps:
        if step.step_id in refused:
            continue
        limit = wine_path_limit(step.spec)
        if limit is None:
            continue
        step_extras = tuple(p for p in extras if _step_accepts_path(step.spec, p))
        stems = tuple(step.input_stems) or tuple(_input_stem(p) for p in step.input_paths if p)
        checked = WineStepPaths(
            step.step_id, step.spec, (*step.input_paths, *step_extras), step.step_dir, stems,
        ) if step_extras else step
        if issue := _step_wine_violation(checked, limit):
            issues.append(issue)
            refused.add(step.step_id)
    return issues


def run_parent_for(ws_root: Path, thread_id: str, panel: str | None) -> str:
    """Compute ``<ws_root>/.msryzen/runs`` for pre-submission run-root checks."""
    from topdown_agent.workspace import layout

    del thread_id, panel
    return str(ws_root / layout.PRODUCT_RUNS_DIR)


def _step_sharding_state(
    ordered_steps: list[Any], topo_edges: list[Any], specs: Mapping[str, Any],
    raws: list[str], reused_outputs: Mapping[str, Any], root_keys: tuple[str, ...],
) -> tuple[dict[str, list[str]], set[str], dict[str, tuple[str, ...]], dict[str, str]]:
    from topdown_agent.runtime.dag_runner import fans_out_inputs
    has_parent = {e.dst for e in topo_edges}
    parents: dict[str, list[str]] = {}
    for e in topo_edges:
        parents.setdefault(e.dst, []).append(e.src)
    sharded: set[str] = set()
    step_keys: dict[str, tuple[str, ...]] = {}
    last_up_suffix: dict[str, str] = {}
    for step in ordered_steps:
        spec = specs.get(step.tool)
        upstream = parents.get(step.step_id, ())
        reused_shards = reused_outputs.get(step.step_id, {}).get("shards", {})
        is_sharded = bool(
            reused_shards or getattr(step, "map_over", None)
            or (step.step_id not in has_parent and len(raws) > 1
                and fans_out_inputs(spec, step.params or {}))
            or (getattr(spec, "fanout_with_upstream", False)
                and any(p in sharded for p in upstream)))
        if is_sharded:
            sharded.add(step.step_id)
            step_keys[step.step_id] = (tuple(reused_shards) or tuple(dict.fromkeys(
                k for p in upstream for k in step_keys.get(p, ()))) or root_keys)
        last_up_suffix[step.step_id] = longest_declared_output_suffix(spec)
    return parents, sharded, step_keys, last_up_suffix


def _upstream_step_inputs(
    upstream: list[str],
    reused_outputs: Mapping[str, Any],
    step_keys: Mapping[str, tuple[str, ...]],
    step_suffix: Mapping[str, str],
    run_root: str,
    raw_stems: tuple[str, ...],
) -> tuple[str, ...]:
    up_paths: list[str] = []
    for p_id in upstream:
        p_outs = reused_outputs.get(p_id, {}).get("output_files", ())
        if p_outs:
            up_paths.extend(str(p_out) for p_out in p_outs)
            continue
        p_keys = step_keys.get(p_id, ())
        p_dirs = [f"{run_root}/{step_dirname(p_id, k)}" for k in p_keys] or [f"{run_root}/{p_id}"]
        sfx = step_suffix.get(p_id, "")
        for pd in p_dirs:
            up_paths.extend(f"{pd}/{st}{sfx}" for st in raw_stems)
    return tuple(up_paths)


def plan_wine_steps(
    template: Any,
    specs: Mapping[str, Any],
    run_parent: str,
    raw_paths: Iterable[str],
    *,
    reused: Iterable[str] = (),
    sample_keys: Iterable[str] | None = None,
) -> list[WineStepPaths]:
    """Build :class:`WineStepPaths` entries across runnable steps in ``template``."""
    from topdown_agent.runtime.dag_runner import _topological_order
    from topdown_agent.runtime.sharding import run_stem, shard_keys

    raws = list(dict.fromkeys(str(p) for p in raw_paths))
    root_keys = tuple(sample_keys) if sample_keys is not None else tuple(shard_keys(Path(p) for p in raws))
    raw_stems = tuple(dict.fromkeys(run_stem(Path(p).name) for p in raws))
    reused_outputs = reused if isinstance(reused, Mapping) else {}
    done = set(reused)
    step_ids = {s.step_id for s in template.steps}
    topo_edges = [e for e in template.edges if e.src in step_ids and e.dst in step_ids]
    ordered = list(_topological_order(list(template.steps), topo_edges))
    parents, _, step_keys, step_suffix = _step_sharding_state(
        ordered, topo_edges, specs, raws, reused_outputs, root_keys)
    run_root = f"{run_parent.rstrip('/\\')}/{'r' * RUN_SEG_LEN}/{'g' * GROUP_SEG_LEN}"
    out: list[WineStepPaths] = []
    for step in ordered:
        if step.step_id in done:
            continue
        upstream = parents.get(step.step_id, ())
        in_paths = (
            _upstream_step_inputs(upstream, reused_outputs, step_keys, step_suffix, run_root, raw_stems)
            if upstream else tuple(raws)
        )
        keys = step_keys.get(step.step_id, ())
        dirs = [f"{run_root}/{step_dirname(step.step_id, k)}" for k in keys] or [f"{run_root}/{step.step_id}"]
        spec = specs.get(step.tool)
        for d in dirs:
            out.append(WineStepPaths(
                step_id=step.step_id, spec=spec, input_paths=in_paths, step_dir=d, input_stems=raw_stems,
            ))
    return out
