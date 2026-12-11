"""Compare overlap reading, Markdown rendering, and atomic file output."""
from __future__ import annotations

import asyncio
import fnmatch
import json
import os
import shutil
import stat
from collections.abc import Callable, Sequence
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO
from uuid import uuid4

from topdown_agent.common.atomic import commit_atomic
from topdown_agent.platform_layer import fd as fd_helpers
from topdown_agent.platform_layer import file_lock
from topdown_agent.runtime import run_io, run_records
from topdown_agent.service import beneath_io

OVERLAP_ROW_CAP = 500_000
COMPARE_SUBDIR = "compare"
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


class _TooLarge(Exception):
    """Raised when an overlap table exceeds OVERLAP_ROW_CAP."""


@dataclass(frozen=True)
class _OverlapContext:
    align_key: str
    base: Any
    base_key: str
    overlap_spec: dict[str, Any]
    metric: dict[str, Any] | None
    row_cap: int
    workspace_root: Any = None


def files_of(ref: Any, pattern: str) -> list[str]:
    """Return output files on ``ref.origin`` matching ``pattern`` case-insensitively."""
    return [f for f in (getattr(ref.origin, "output_files", None) or ())
            if fnmatch.fnmatchcase(Path(str(f)).name.casefold(), pattern.casefold())]


def _scan_psm_file(
    path: str,
    keys: set[tuple[str, str]],
    rows: int,
    row_cap: int,
    *,
    roots: Sequence[str | Path] = (),
) -> int:
    """Scan one PSM TSV file for ``(Spectrum, Peptide)`` pairs up to ``row_cap``."""
    with run_io.open_read_path(path, roots, errors="replace") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        try:
            si, pi = header.index("Spectrum"), header.index("Peptide")
        except ValueError:
            raise ValueError(f"{Path(path).name} has no Spectrum/Peptide columns") from None
        for raw in fh:
            line = raw.rstrip("\n")
            if not line:
                continue
            rows += 1
            if rows > row_cap:
                raise _TooLarge
            cols = line.split("\t")
            keys.add((cols[si] if si < len(cols) else "", cols[pi] if pi < len(cols) else ""))
    return rows


def read_psm_keys(
    files: list[str],
    *,
    row_cap: int = OVERLAP_ROW_CAP,
    roots: Sequence[str | Path] = (),
) -> tuple[set[tuple[str, str]], int]:
    """Return ``(Spectrum, Peptide)`` keys and row count streamed from ``files``."""
    keys: set[tuple[str, str]] = set()
    rows = 0
    for f in files:
        rows = _scan_psm_file(f, keys, rows, row_cap, roots=roots)
    return keys, rows


def _parse_proteoform_header(line: str) -> tuple[int, int] | None:
    """Parse ``Protein accession`` and ``Proteoform mass`` column indices if header."""
    if not line.startswith("Data file name\t"):
        return None
    head = line.split("\t")
    acc = head.index("Protein accession") if "Protein accession" in head else -1
    mass = head.index("Proteoform mass") if "Proteoform mass" in head else -1
    return acc, mass


def _scan_proteoform_file(
    path: str,
    keys: list[Any],
    evidence: Any,
    row_cap: int,
    *,
    roots: Sequence[str | Path] = (),
) -> None:
    """Append proteoform identities from one TSV file, enforcing ``row_cap``."""
    idx: tuple[int, int] | None = None
    with run_io.open_read_path(path, roots, errors="replace") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if idx is None:
                idx = _parse_proteoform_header(line)
                continue
            if not line.strip():
                continue
            cols = line.split("\t")
            keys.append(evidence.identity({
                "Protein accession": cols[idx[0]] if 0 <= idx[0] < len(cols) else "",
                "Proteoform mass": cols[idx[1]] if 0 <= idx[1] < len(cols) else "",
            }))
            if len(keys) > row_cap:
                raise _TooLarge
    if idx is None:
        raise ValueError(f"{Path(path).name} has no column header")


def read_proteoforms(
    files: list[str],
    *,
    row_cap: int = OVERLAP_ROW_CAP,
    roots: Sequence[str | Path] = (),
) -> list[Any]:
    """Return proteoform identities of every data row streamed from ``files``."""
    from topdown_agent.runtime.experimentalist import evidence

    keys: list[Any] = []
    for f in files:
        _scan_proteoform_file(f, keys, evidence, row_cap, roots=roots)
    return keys


def _shared_proteoforms(ka: list[Any], kb: list[Any], evidence: Any) -> int:
    """Count shared proteoforms matching within mass tolerance per accession."""
    def group(items: list[Any]) -> dict[Any, list[Any]]:
        grouped: dict[Any, list[Any]] = {}
        for acc, mass in items:
            grouped.setdefault(acc, []).append(mass)
        return grouped

    ga, gb = group(ka), group(kb)
    return sum(evidence.matched(ga[k], gb[k], evidence.MASS_MATCH_DA) for k in ga.keys() & gb.keys())


def overlap_pair(
    kind: str,
    a_files: list[str],
    b_files: list[str],
    *,
    row_cap: int = OVERLAP_ROW_CAP,
    roots: tuple[Sequence[str | Path], Sequence[str | Path]] = ((), ()),
) -> dict[str, Any]:
    """Compute counts of shared and unique entries between two member file lists."""
    a_roots, b_roots = roots
    if kind == "mass_tolerance":
        from topdown_agent.runtime.experimentalist import evidence

        ka = read_proteoforms(a_files, row_cap=row_cap, roots=a_roots)
        kb = read_proteoforms(b_files, row_cap=row_cap, roots=b_roots)
        both = _shared_proteoforms(ka, kb, evidence)
        return {
            "both": both, "only_a": len(ka) - both, "only_b": len(kb) - both,
            "a_total": len(ka), "b_total": len(kb), "unique": True,
        }
    ka, ra = read_psm_keys(a_files, row_cap=row_cap, roots=a_roots)
    kb, rb = read_psm_keys(b_files, row_cap=row_cap, roots=b_roots)
    both = len(ka & kb)
    return {
        "both": both, "only_a": len(ka - kb), "only_b": len(kb - ka),
        "a_total": ra, "b_total": rb, "unique": len(ka) == ra and len(kb) == rb,
    }


def conserved(pair: dict[str, Any], metric_a: Any, metric_b: Any) -> bool:
    """Return whether shared plus unique counts equal each member's total metric."""
    return (
        pair["unique"]
        and pair["both"] + pair["only_a"] == pair["a_total"] == metric_a
        and pair["both"] + pair["only_b"] == pair["b_total"] == metric_b
    )


def declared_compare(tool: str | None) -> dict[str, Any]:
    """Return the ``compare`` configuration section declared in meta.yml."""
    from topdown_agent.service.specs import TOOL_SPECS

    return getattr(TOOL_SPECS.get(str(tool)), "compare", {})


async def _compare_overlap_pair(
    ctx: _OverlapContext, key: str, ref: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    """Compute one pair row for overlap comparison, returning warnings and completeness."""
    d = ctx.overlap_spec
    va = (ctx.metric["per_member"].get(ctx.base_key) or {}).get("value") if ctx.metric else None
    vb = (ctx.metric["per_member"].get(key) or {}).get("value") if ctx.metric else None
    pair: dict[str, Any] = {
        "a": ctx.base_key, "b": key, "both": None, "only_a": None, "only_b": None,
        "a_total": None, "b_total": None, "method": d["method"],
    }
    if va is None or vb is None:
        return pair, [{
            "code": "OVERLAP_NO_METRIC",
            "message": f"step {ctx.align_key}: no {d['metric']} to check the overlap against ({key})",
        }], False
    same_node = (getattr(ref.origin, "node_id", None) is not None
                 and getattr(ref.origin, "node_id", None) == getattr(ctx.base.origin, "node_id", None))
    if same_node:
        pair.update(both=va, only_a=0, only_b=0, a_total=va, b_total=vb, method="same_node")
        return pair, [], True
    fa, fb = files_of(ctx.base, d["pattern"]), files_of(ref, d["pattern"])
    if not fa or not fb:
        return pair, [{
            "code": "OVERLAP_UNREADABLE",
            "message": f"step {ctx.align_key}: {d['role']} not found among the products ({key})",
        }], False
    a_dir = getattr(ctx.base.origin, "output_dir", None)
    b_dir = getattr(ref.origin, "output_dir", None)
    roots_pair = ((a_dir,) if a_dir else (), (b_dir,) if b_dir else ())
    return await _measure_pair_overlap(ctx, key, pair, (fa, fb), (va, vb), roots_pair)


async def _measure_pair_overlap(
    ctx: _OverlapContext,
    key: str,
    pair: dict[str, Any],
    files_pair: tuple[list[str], list[str]],
    values_pair: tuple[Any, Any],
    roots_pair: tuple[Sequence[str | Path], Sequence[str | Path]] = ((), ()),
) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    """Run ``overlap_pair`` off the event loop and validate count conservation."""
    d = ctx.overlap_spec
    fa, fb = files_pair
    va, vb = values_pair
    try:
        got = await asyncio.to_thread(
            beneath_io.call_with_anchor, ctx.workspace_root,
            overlap_pair, d["method"], fa, fb, row_cap=ctx.row_cap, roots=roots_pair,
        )
    except _TooLarge:
        pair["cap"] = ctx.row_cap
        return pair, [{"code": "OVERLAP_TOO_LARGE",
                       "message": f"step {ctx.align_key}: more than {ctx.row_cap} rows, overlap not counted"}], False
    except Exception as exc:  # noqa: BLE001 - a bad product is a warning, not a 500
        return pair, [{
            "code": "OVERLAP_UNREADABLE",
            "message": f"step {ctx.align_key}: {d['role']} of {key} unreadable ({type(exc).__name__})",
        }], False
    pair["a_total"], pair["b_total"] = got["a_total"], got["b_total"]
    if not conserved(got, va, vb):
        return pair, [{
            "code": "OVERLAP_MISMATCH",
            "message": f"step {ctx.align_key}: shared + only-one does not equal the member's "
                       f"{d['metric']} ({key}); no counts given",
        }], False
    pair.update(both=got["both"], only_a=got["only_a"], only_b=got["only_b"])
    return pair, [], True


async def overlap_for(
    align_key: str,
    per: dict[str, Any],
    base_key: str,
    metrics: list[dict[str, Any]],
    *,
    row_cap: int = OVERLAP_ROW_CAP,
    workspace_root: Any = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Compute product overlap summary for one aligned step against ``base_key``."""
    base = per[base_key]
    if any(r.shards for r in per.values()):
        return None, []
    declared = declared_compare(base.tool)
    if role := declared.get("unsupported"):
        return None, [{"code": f"OVERLAP_UNSUPPORTED:{role}", "message": f"step {align_key}: no key rule for {role}"}]
    d = declared.get("overlap")
    if d is None:
        return None, []
    metric = next((m for m in metrics if m["step"] == align_key and m["metric"] == d["metric"]), None)
    ctx = _OverlapContext(align_key=align_key, base=base, base_key=base_key,
                          overlap_spec=d, metric=metric, row_cap=row_cap, workspace_root=workspace_root)
    item: dict[str, Any] = {"role": d["role"], "step": align_key, "key_rule": d["key_rule"],
                            "complete": True, "pairs": []}
    warnings: list[dict[str, Any]] = []
    for key, r in per.items():
        if key == base_key or r.error == "STEP_MISSING":
            continue
        pair, pair_warnings, ok = await _compare_overlap_pair(ctx, key, r)
        item["pairs"].append(pair)
        warnings.extend(pair_warnings)
        if not ok:
            item["complete"] = False
    return item, warnings


def _fmt(v: Any) -> str:
    """Format a comparison value or dash for Markdown tables."""
    return "—" if v is None else str(v)


def _append_metrics_md(lines: list[str], doc: dict[str, Any], keys: list[str]) -> None:
    """Append Markdown lines for comparison metrics."""
    for m in doc["metrics"]:
        cells = [m["per_member"][k] for k in keys]
        vals = [_fmt(c.get("value")) if c.get("value") is not None else f"—（{c.get('reason')}）"
                for c in cells]
        delta = (", ".join(f"{k}: {v:+g}" for k, v in m["delta_vs_baseline"].items())
                 if m["comparable"] else "不可比：" + "、".join(m.get("reasons") or ()))
        lines.append(f"| {m['step']} | {m['metric']} | {m['definition']} | " + " | ".join(vals) + f" | {delta} |")


def _append_steps_md(lines: list[str], doc: dict[str, Any]) -> None:
    """Append Markdown lines for parameter, input, and identity differences."""
    for s in doc["steps"]:
        pd = s["params_diff"]
        if pd is None:
            lines += ["", f"## 参数差异（步骤 {s['align_key']}）", "参数未知，未比较。"]
        elif pd:
            lines += ["", f"## 参数差异（步骤 {s['align_key']}）", "| 成员 | 参数 | 基线 | 该成员 | 设置者 |",
                      "|---|---|---|---|---|"]
            lines += [f"| {d['member']} | {d['param']} | {_fmt(d['baseline'])} | {_fmt(d['other'])} | "
                      f"{d['by']['baseline']} → {d['by']['other']} |" for d in pd]
    for s in doc["steps"]:
        if s.get("input_diff"):
            lines += ["", f"## 输入差异（步骤 {s['align_key']}，由上游绑定注入）",
                      "| 成员 | 输入 | 基线 | 该成员 |", "|---|---|---|---|"]
            lines += [f"| {d['member']} | {d['param']} | {_fmt(d['baseline'])} | {_fmt(d['other'])} |"
                      for d in s["input_diff"]]
        if s.get("drift"):
            lines += ["", f"## 身份漂移（步骤 {s['align_key']}）", "| 成员 | 原因 | 说明 |", "|---|---|---|"]
            lines += [f"| {d['member']} | {d['code']} | {d['message']} |" for d in s["drift"]]


def _append_overlap_md(lines: list[str], doc: dict[str, Any]) -> None:
    """Append Markdown lines for overlap tables and warnings."""
    for o in doc["overlap"]:
        lines += ["", f"## 产物重叠（步骤 {o['step']}，{o['role']}，{o['key_rule']}）"
                  + ("" if o["complete"] else "（不完整）"), "| 对 | 共有 | 仅 a | 仅 b |", "|---|---|---|---|"]
        lines += [f"| {p['a']} / {p['b']} | {_fmt(p['both'])} | {_fmt(p['only_a'])} | {_fmt(p['only_b'])} |"
                  for p in o["pairs"]]
    if doc["warnings"]:
        lines += ["", "## 提示"] + [f"- {w['code']}：{w['message']}" for w in doc["warnings"]]


def render_md(doc: dict[str, Any]) -> str:
    """Render a comparison document as compact Markdown (<= 120 lines)."""
    keys = [m["tab_id"] for m in doc["members"]]
    title = {m["tab_id"]: m["title"] for m in doc["members"]}
    base = doc["baseline"]
    lines = [
        f"# 对比 {doc['compare_id']}（基线 {base}：{title.get(base, '')}）",
        f"数据集：{doc['dataset_check']['detail']}", "", "## 指标（口径相同才给差值）",
        "| 步骤 | 指标 | 口径 | " + " | ".join(f"{k}{'（基线）' if k == base else ''}" for k in keys) + " | 差值 |",
        "|---|---|---|" + "---|" * len(keys) + "---|",
    ]
    _append_metrics_md(lines, doc, keys)
    _append_steps_md(lines, doc)
    _append_overlap_md(lines, doc)
    lines += ["", "文件：compare.json"]
    return "\n".join(lines[:120]) + "\n"


def _stage(directory: int, name: str, content: bytes | BinaryIO) -> str:
    """Sync a temporary file relative to the held comparison directory."""
    tmp = f".{name}.{uuid4().hex}.tmp"
    fd = beneath_io.open_file(directory, tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            if isinstance(content, bytes):
                stream.write(content)
            else:
                shutil.copyfileobj(content, stream)
                fd_helpers.safe_fchmod(fd, stat.S_IMODE(os.fstat(content.fileno()).st_mode))
            stream.flush()
            os.fsync(fd)
    except BaseException:
        _unlink(tmp, directory)
        raise
    return tmp


def _unlink(path: str, directory: int) -> None:
    """Remove ``path`` inside ``directory``, ignoring missing files."""
    with suppress(OSError):
        beneath_io.drop_child(directory, path)


def _stage_previous(directory: int, name: str) -> str | None:
    """Copy an existing comparison file to a temporary backup inside ``directory``."""
    try:
        fd = beneath_io.open_read(directory, name)
    except FileNotFoundError:
        return None
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"comparison output is not a regular file: {name}")
        return _stage(directory, name, stream)


def _undo_compare_file(directory: int, name: str, temporary: str, backup: str | None) -> None:
    """Restore ``name`` from ``backup`` or unlink it if a previous stage succeeded."""
    try:
        beneath_io.stat_entry(directory, temporary, follow=False)
    except FileNotFoundError:
        if backup is None:
            _unlink(name, directory)
        else:
            commit_atomic(backup, name, dst_dir_fd=directory, sync_file=False)


def write_files(
    doc: dict[str, Any],
    group_dir: Path,
    *,
    compare_subdir: str = COMPARE_SUBDIR,
    render_fn: Callable[[dict[str, Any]], str] = render_md,
) -> dict[str, str]:
    """Write ``compare.json`` and ``compare.md`` atomically under ``group_dir``."""
    from topdown_agent.runtime import deletion_gate

    deletion_gate.ensure_not_deleting(doc.get("thread_id"))
    group_dir = Path(group_dir)
    target = Path(run_records.run_dir(group_dir)) / compare_subdir / doc["compare_id"]
    rel = beneath_io.rel_from_path(group_dir, target)
    texts = {
        "compare.json": json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
        "compare.md": render_fn(doc),
    }
    with ExitStack() as cleanup, ExitStack() as rollback:
        beneath_io.mkdir_p(group_dir, rel, mode=0o755)
        deletion_gate.ensure_not_deleting(doc.get("thread_id"))
        directory = beneath_io.open_dir(group_dir, rel, mode=0o755)
        cleanup.callback(os.close, directory)
        if fd_helpers.use_dir_fd():
            file_lock.lock_fd(directory)
        else:
            cleanup.enter_context(file_lock.locked_directory(fd_helpers.fd_real_path(directory), nofollow=True))
        staged = {}
        for name, text in texts.items():
            staged[name] = _stage(directory, name, text.encode("utf-8"))
            cleanup.callback(_unlink, staged[name], directory)
        for name, temporary in staged.items():
            backup = _stage_previous(directory, name)
            if backup is not None:
                cleanup.callback(_unlink, backup, directory)
            rollback.callback(_undo_compare_file, directory, name, temporary, backup)
            commit_atomic(temporary, name, dst_dir_fd=directory, sync_file=False)
        rollback.pop_all()
    return {"json": str(target / "compare.json"), "md": str(target / "compare.md")}
