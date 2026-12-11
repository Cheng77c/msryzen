"""Format checks and domain hints for the reference files a run reads.

Two kinds of finding, kept apart on purpose:

* **format** findings (``Finding.blocking``): the file cannot be what its role needs (a PTM
  file whose rows do not have five columns, a FASTA with an empty record, an annotation
  separated by commas). The run is refused before it starts and the message names the
  file, the line and what is wrong.
* **domain** findings (hints): the file is well formed but probably not what the user
  meant (a TMT channel outside the plex, a duplicate protein ID, decoys that are already
  there). These are shown with the preflight and the submission and never stop the run.

Leaf module (stdlib only): ``specs.py`` and ``plan_run`` both import it, so the spec's own
last-line check and the plan's check say the same thing.

Reading is bounded. A proteome FASTA is tens of MB, a PTM or annotation file a few KB.
``FASTA_HEAD_BYTES`` of a FASTA are parsed for format validation (format faults are systemic,
so the head shows them; a bounded read keeps a huge file from stalling the thread or exhausting memory),
and decoy counting scans headers in bounded chunks via ``hookkit.inspect_fasta_decoys``.
The callers run these functions in a worker thread, never on the event loop.
"""
from __future__ import annotations

import html
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from topdown_agent.runtime.ptm_format import PTM_FORMAT, PTM_POSITIONS, modification_problems
from topdown_agent.runtime.sharding import run_stem
from topdown_agent.service import beneath_read, hookkit

FASTA_HEAD_BYTES = 8 << 20
SMALL_FILE_BYTES = 1 << 20
#: at most this many format problems are listed per file
MAX_LISTED = 5

_FASTA_OK = re.compile(r"^[A-Za-z*\-]*$")
_FASTA_BINARY_PREFIXES = (b"\x1f\x8b", b"\xff\xfe", b"\xfe\xff", b"PK\x03\x04")
_CHANNEL = re.compile(r"^(\d{3})([NC]?)$")


#: codes of the findings that only advise (never stop a run)
HINT_CODES = ("FASTA_DUPLICATE_ID", "DECOY_PREFIX_MISMATCH", "DECOY_CHECK_UNVERIFIED",
              "TMT_CHANNEL_MISMATCH", "TMT_REF_MISSING", "RESOURCE_CHECK_SKIPPED",
              "PTM_FILE_DIAGNOSTIC", "PTM_FILE_UNVERIFIED")


@dataclass(frozen=True)
class Finding:
    code: str
    message: str
    blocking: bool = True


def _read(path: Path, limit: int) -> tuple[str, bool] | None:
    """The first ``limit`` bytes decoded, and whether the file goes on; None if unreadable."""
    try:
        with beneath_read.open_regular_stream(path, workspace_root=hookkit.active_workspace_root()) as fh:
            raw = fh.read(limit + 1)
    except beneath_read.UnsafeInputReadError:
        raise
    except OSError:
        return None
    return raw[:limit].decode("utf-8-sig", errors="replace"), len(raw) > limit


def _unsafe_finding(path: Path, code: str, exc: beneath_read.UnsafeInputReadError) -> list[Finding]:
    return [Finding(code, f"cannot inspect '{path.name}': {exc}", blocking=True)]


def _where(path: Path, line: int | None = None) -> str:
    return f"文件 {path.name}" + (f" 第 {line} 行" if line else "")


def _capped(path: Path, code: str, problems: list[tuple[int | None, str]]) -> list[Finding]:
    out = [Finding(code, f"{_where(path, n)}：{why}") for n, why in problems[:MAX_LISTED]]
    if len(problems) > MAX_LISTED:
        out.append(Finding(code, f"文件 {path.name} 另有 {len(problems) - MAX_LISTED} 处同类问题，未逐一列出"))
    return out


# ---------------------------------------------------------------- mzML source files

MZML_HEAD_BYTES = 256 << 10
_SOURCE_LIST = re.compile(r"<sourceFileList\b.*?</sourceFileList>", re.S)
_SOURCE_FILE = re.compile(r"<sourceFile\b([^>]*)>")
_ATTR = re.compile(r"\b(name|location)=[\"']([^\"']*)[\"']")
_MZML_EXT = (".mzml", ".mzml.gz")


def _source_run(attrs: str) -> str | None:
    """The run one ``<sourceFile>`` belongs to; None for an mzML (an earlier conversion, not a raw file)
    or an entry without a name. A vendor directory (Waters ``x.raw``, Bruker ``x.d``) is named by its
    ``location``, since the files inside (``_FUNC001.DAT``, ``analysis.baf``) are the same in every run;
    vendor sidecars (Sciex ``x.wiff.scan``, Bruker HyStar ``x.u2``) collapse in ``run_stem``."""
    got = dict(_ATTR.findall(attrs))
    name = html.unescape(got.get("name", ""))
    if not name or name.lower().endswith(_MZML_EXT):
        return None
    location = html.unescape(got.get("location", ""))
    is_file_uri = location.lower().startswith("file:")
    for part in reversed(re.split(r"[\\/]", location)):
        candidate = unquote(part) if is_file_uri else part
        if candidate.lower().endswith((".raw", ".d")):
            name = candidate
            break
    return run_stem(name)


def check_mzml_not_merged(path: Path) -> list[Finding]:
    """An mzML whose header lists raw source files of two or more different runs is several raw files
    merged into one (e.g. --merge). Top-down deconvolution crashes on it. Counting every ``<sourceFile>`` would
    refuse a single run converted twice (``x.raw`` + ``x.mzML``) and a vendor format spread over
    several files (``.wiff`` + ``.wiff.scan``); so the mzML entries are skipped and the rest are
    counted by ``run_stem``. Only the head is read; a file with no source list (or an unreadable or
    compressed one) is let through. Not covered: a merge whose runs share a file name."""
    try:
        head = _read(path, MZML_HEAD_BYTES)
    except beneath_read.UnsafeInputReadError as exc:
        return _unsafe_finding(path, "MZML_INVALID", exc)
    if head is None:
        return []
    found = _SOURCE_LIST.search(head[0])
    if found is None:
        return []
    runs = {r for r in map(_source_run, _SOURCE_FILE.findall(found.group(0))) if r}
    if len(runs) < 2:
        return []
    from topdown_agent.runtime.experimentalist import tool_roles
    return [Finding("MZML_MERGED_RUNS",
                    f"{_where(path)}的头部记录了 {len(runs)} 个不同的原始文件，是多个原始文件合并成的 mzML，"
                    f"{tool_roles.DECONV_LABEL} 不支持这样的输入；请对各原始文件分别转换、分别处理")]


# ---------------------------------------------------------------- PTM files

def ptm_problems(text: str) -> list[tuple[int, str]]:
    """Use the same top-down reader rules as both table writers."""
    return modification_problems(text)


def _submission_ptm_problems(text: str) -> list[tuple[int, str]]:
    """Keep the pre-existing admission rules; versioned checks only add hints."""
    problems = []
    rows = 0
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        rows += 1
        cols = [c.strip() for c in line.split(",")]
        ok = len(cols) == 5 and cols[3] in PTM_POSITIONS
        if ok:
            try:
                float(cols[1])
                int(cols[4])
            except ValueError:
                ok = False
        if not ok:
            why = (f"共 {len(cols)} 列，应为 5 列" if len(cols) != 5 else
                   "位置不是 any/N-term/C-term" if cols[3] not in PTM_POSITIONS else
                   "质量或 unimod 编号不是数字")
            problems.append((n, f"{why}；{PTM_FORMAT}（实际：{line}）"))
    if not rows:
        problems.append((0, f"没有任何修饰行；{PTM_FORMAT}"))
    return problems


def _check_ptm_decoded(path: Path, text: str, truncated: bool) -> list[Finding]:
    admission = _capped(path, "PTM_FILE_INVALID", _submission_ptm_problems(text))
    if truncated:
        return admission + [Finding("PTM_FILE_UNVERIFIED",
            f"{_where(path)}：修饰表超出完整校验的读取范围，未完整核实；不据此判断是否执行", False)]
    problems = [(n or None, why) for n, why in ptm_problems(text)]
    if not problems:
        return []
    if admission:
        return admission
    return [Finding(f.code, f.message, False)
            for f in _capped(path, "PTM_FILE_DIAGNOSTIC", problems)]


def check_ptm_stream(path: Path, fh: Any) -> list[Finding]:
    """Validate an already-opened PTM file binary stream using the standard bounded rules."""
    raw = fh.read(SMALL_FILE_BYTES + 1)
    text = raw[:SMALL_FILE_BYTES].decode("utf-8-sig", errors="replace")
    return _check_ptm_decoded(path, text, len(raw) > SMALL_FILE_BYTES)


def check_ptm_file(path: Path) -> list[Finding]:
    try:
        got = _read(path, SMALL_FILE_BYTES)
    except beneath_read.UnsafeInputReadError as exc:
        return _unsafe_finding(path, "PTM_FILE_INVALID", exc)
    if got is None:
        return []
    return _check_ptm_decoded(path, got[0], got[1])


# ---------------------------------------------------------------- FASTA

def _decode_fasta_head(raw: bytes, limit: int) -> tuple[str, bool, bool]:
    sample = raw[:limit]
    if b"\x00" in sample or sample.startswith(_FASTA_BINARY_PREFIXES):
        return ("", False, True)
    try:
        text = sample.decode("utf-8-sig")
    except UnicodeDecodeError:
        if b">" not in sample:
            return ("", False, True)
        text = sample.decode("utf-8-sig", errors="replace")
    return (text, len(raw) > limit, False)


def _read_fasta_and_decoys(
    path: Path, limit: int, need_decoys: bool,
) -> tuple[tuple[str, bool, bool], hookkit.FastaDecoySummary | None] | None:
    """Open *path* once to read its head and (optionally) decoy summary without TOCTOU re-open."""
    try:
        with beneath_read.open_regular_stream(path, workspace_root=hookkit.active_workspace_root()) as fh:
            head = _decode_fasta_head(fh.read(limit + 1), limit)
            summary: hookkit.FastaDecoySummary | None = None
            if need_decoys and not head[2]:
                fh.seek(0)
                size = os.fstat(fh.fileno()).st_size
                summary = hookkit.inspect_fasta_decoys_stream(fh, size)
    except beneath_read.UnsafeInputReadError:
        raise
    except OSError:
        return None
    return head, summary


def _unverified_decoy_finding(path: Path, why: str) -> Finding:
    return Finding(
        "DECOY_CHECK_UNVERIFIED",
        f"{_where(path)}：{why}，无法判断是否含诱饵；本次运行不受影响",
        blocking=False,
    )


def _fasta_decoy_findings(
    path: Path,
    summary: hookkit.FastaDecoySummary | None,
    decoy_prefixes: dict[str, str] | None,
    adds_decoys_by: list[str] | None,
    contam_steps: list[str] | None,
) -> list[Finding]:
    if not adds_decoys_by and not decoy_prefixes:
        return []
    if summary is None:
        return [_unverified_decoy_finding(path, "文件无法读取或格式无法解析")] if adds_decoys_by else []
    if not summary.decoys:
        return []
    out: list[Finding] = []
    seen = list(summary.prefixes)
    if adds_decoys_by:
        pfx = "、".join(seen)
        tag = "采样 " if summary.sampled else ""
        ratio = f"{tag}{summary.decoys:,}/{summary.total:,} 条（{summary.ratio * 100:.1f}%）"
        contam_note = (
            f"（注意：去掉 {', '.join(contam_steps)} 会同时失去 add_contam 加入的污染物序列，需要的话请另行处理）"
            if contam_steps
            else "（若包含 add_contam 污染物添加，去掉该步骤会同时失去污染物序列，需要的话请另行处理）"
        )
        out.append(Finding(
            "FASTA_HAS_DECOY",
            f"{_where(path)}：库中已含诱饵序列（前缀 {pfx}，占比 {ratio}），"
            f"与会生成诱饵的步骤 {', '.join(adds_decoys_by)} 冲突；"
            f"下一步（next_step）：① 去掉生成诱饵的步骤或将其设为不生成，直接使用库中已有的诱饵{contam_note}；"
            "② 换用只含目标序列的库",
            blocking=True,
        ))
    for sid, want in (decoy_prefixes or {}).items():
        bad = [
            s for s in seen
            if want and not s.lower().startswith(want.lower()) and not want.lower().startswith(s.lower())
        ]
        if bad:
            out.append(Finding(
                "DECOY_PREFIX_MISMATCH",
                f"{_where(path)}：数据库的反向库前缀是 {'、'.join(bad)}，步骤 {sid} 的 decoy_prefix 是 {want}，"
                "两者不一致时反向序列不会被识别；不影响本次运行",
                blocking=False,
            ))
    return out


def step_param(
    step: dict[str, Any],
    overrides: dict[str, Any],
    specs: dict[str, Any],
    key: str,
    default: Any = None,
) -> Any:
    """Return the effective parameter value for ``step``: override, step params, or spec default."""
    step_params = step.get("params") if isinstance(step.get("params"), dict) else {}
    eff = {**step_params, **(overrides.get(str(step.get("step_id"))) or {})}
    if key in eff and eff[key] not in (None, ""):
        return eff[key]
    pd = getattr(specs.get(step.get("tool")), "param_defs", {}).get(key)
    d = getattr(pd, "default", None)
    return default if d in (None, "") else d


def _param_flag(val: Any) -> bool:
    if isinstance(val, str):
        return val.strip().lower() not in ("", "0", "false", "no", "off", "none")
    return bool(val)


def adds_decoys(step: dict[str, Any], overrides: dict[str, Any], specs: dict[str, Any]) -> bool:
    """Whether ``step`` generates decoy sequences via capability, output type, or active param."""
    spec = specs.get(step.get("tool"))
    caps, outs = getattr(spec, "capabilities", ()), getattr(spec, "outputs", ())
    pdefs = getattr(spec, "param_defs", {}) or {}
    if (
        "decoy_database_producer" in caps
        or "decoy_string_writer" in caps
        or any(getattr(o, "type", "") == "fasta.target_decoy" for o in outs)
    ):
        return True
    for key in ("generate_decoys", "decoy"):
        if key in pdefs:
            return _param_flag(step_param(step, overrides, specs, key))
    if "tda" in pdefs:
        return str(step_param(step, overrides, specs, "tda") or "").strip() == "1"
    return "decoy_mode" in pdefs and _param_flag(step_param(step, overrides, specs, "decoy_mode", "revert"))


def fasta_decoy_steps(
    steps: list[dict[str, Any]],
    overrides: dict[str, Any],
    specs: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """Return ``(decoy_adding_step_ids, add_contam_step_ids)`` for FASTA decoy preflight."""
    adders = [str(s.get("step_id")) for s in steps if adds_decoys(s, overrides, specs)]
    contams = [
        str(s.get("step_id"))
        for s in steps
        if _param_flag(step_param(s, overrides, specs, "add_contam", False))
    ]
    return adders, contams


def check_fasta(path: Path, decoy_prefixes: dict[str, str] | None = None,
                adds_decoys_by: list[str] | None = None, *,
                contam_steps: list[str] | None = None) -> list[Finding]:
    """Format findings, then decoy/duplicate findings. ``decoy_prefixes``: ``step_id -> decoy_prefix``
    of steps that read decoys; ``adds_decoys_by``: ids of steps that generate decoys."""
    need_decoys = bool(adds_decoys_by or decoy_prefixes)
    try:
        loaded = _read_fasta_and_decoys(path, FASTA_HEAD_BYTES, need_decoys)
    except beneath_read.UnsafeInputReadError as exc:
        return _unsafe_finding(path, "FASTA_INVALID", exc)
    if loaded is None:
        return [_unverified_decoy_finding(path, "无法读取文件")] if adds_decoys_by else []
    (text, truncated, is_binary), decoy_summary = loaded
    if is_binary:
        return [Finding("FASTA_INVALID", f"{_where(path)}：文件为二进制或损坏格式，不是 FASTA 文件")]
    lines = text.splitlines()
    if truncated and lines:
        lines.pop()                 # the last line may be cut in the middle
    if not text.strip():
        return [Finding("FASTA_INVALID", f"{_where(path)}：文件为空，没有任何序列记录")]
    problems: list[tuple[int | None, str]] = []
    ids: dict[str, int] = {}
    dups: list[tuple[str, int, int]] = []
    headers: list[str] = []
    cur: tuple[int, str] | None = None
    has_seq = False
    started = False

    def close(at_end: bool) -> None:
        if cur is not None and not has_seq and not (at_end and truncated):
            problems.append((cur[0], f"记录 {cur[1]} 没有序列"))

    for n, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            close(False)
            started = True
            acc = line[1:].split(None, 1)[0] if line[1:].strip() else ""
            if not acc:
                problems.append((n, "标题行 '>' 之后没有蛋白 ID"))
            else:
                headers.append(acc)
                if acc in ids:
                    dups.append((acc, ids[acc], n))
                else:
                    ids[acc] = n
            cur, has_seq = (n, acc or "(无 ID)"), False
        elif not started:
            problems.append((n, "FASTA 应以 '>' 开头的标题行起始，此处是序列或其他内容"))
            started = True
        else:
            bad = sorted({c for c in line if not _FASTA_OK.match(c)})
            if bad:
                problems.append((n, "序列含非法字符 " + " ".join(repr(c) for c in bad[:5])
                                 + "（只允许字母、'*'、'-'）"))
            has_seq = True
    close(True)
    if problems:
        return _capped(path, "FASTA_INVALID", problems)
    if not headers:
        return [Finding("FASTA_INVALID", f"{_where(path)}：没有任何以 '>' 开头的标题行，不是 FASTA 文件")]

    out: list[Finding] = []
    if dups:
        acc, a, b = dups[0]
        out.append(Finding(
            "FASTA_DUPLICATE_ID",
            f"{_where(path)}：有 {len(dups)} 个重复的蛋白 ID（例如 {acc}，第 {a} 行与第 {b} 行），"
            "搜库可能重复计数；不影响本次运行", blocking=False))
    return out + _fasta_decoy_findings(path, decoy_summary, decoy_prefixes, adds_decoys_by, contam_steps)


# ---------------------------------------------------------------- annotation (TMT / iTRAQ)

def _plex_bases(plex: int) -> set[int] | None:
    if plex in (6, 10, 11):
        return set(range(126, 132))
    if plex == 16:
        return set(range(126, 135))
    if plex == 18:
        return set(range(126, 136))
    if plex == 4:
        return set(range(114, 118))
    if plex == 8:
        return set(range(113, 120)) | {121}
    return None


def check_annotation(path: Path, plex: int | None = None, ref_tag: str = "pool",
                     add_ref: int = -1) -> list[Finding]:
    try:
        got = _read(path, SMALL_FILE_BYTES)
    except beneath_read.UnsafeInputReadError as exc:
        return _unsafe_finding(path, "ANNOTATION_INVALID", exc)
    if got is None:
        return []
    problems: list[tuple[int | None, str]] = []
    rows: list[tuple[int, str, str]] = []
    for n, raw in enumerate(got[0].splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        cols = line.split()
        if len(cols) == 1 and ("," in line or ";" in line):
            problems.append((n, "用逗号或分号分隔，应为制表符或空格分隔的两列「通道 样本名」"))
        elif len(cols) != 2:
            problems.append((n, f"共 {len(cols)} 列，应为 2 列「通道 样本名」（样本名不能含空格：下游定量工具会拒绝该文件或在空格处截断样本名）"))
        else:
            rows.append((n, cols[0], cols[1]))
    if not rows and not problems:
        problems.append((None, "没有任何「通道 样本名」行"))
    if problems:
        return _capped(path, "ANNOTATION_INVALID", problems)

    out: list[Finding] = []
    chans = [c for _, c, _ in rows]
    odd = [c for c in chans if not _CHANNEL.match(c)]
    if odd:
        out.append(Finding(
            "TMT_CHANNEL_MISMATCH",
            f"{_where(path)}：通道名 {', '.join(odd[:4])} 不是常见的 TMT/iTRAQ 通道写法（如 126、127N）；不影响本次运行",
            blocking=False))
    dup = sorted({c for c in chans if chans.count(c) > 1})
    if dup:
        out.append(Finding("TMT_CHANNEL_MISMATCH",
                           f"{_where(path)}：通道 {', '.join(dup[:4])} 出现多次；不影响本次运行", blocking=False))
    bases = _plex_bases(plex) if plex else None
    if bases is not None:
        outside = [c for c in chans if (m := _CHANNEL.match(c)) and int(m.group(1)) not in bases]
        if outside:
            out.append(Finding(
                "TMT_CHANNEL_MISMATCH",
                f"{_where(path)}：通道 {', '.join(outside[:4])} 不在 {plex} 通道试剂的通道集合内，"
                "与步骤参数 channel_num 不一致；不影响本次运行", blocking=False))
        elif len(set(chans)) != plex:
            out.append(Finding(
                "TMT_CHANNEL_MISMATCH",
                f"{_where(path)}：共 {len(set(chans))} 个通道，步骤参数 channel_num 为 {plex}；不影响本次运行",
                blocking=False))
    if add_ref < 0 and ref_tag and ref_tag not in {s for _, _, s in rows}:
        out.append(Finding(
            "TMT_REF_MISSING",
            f"{_where(path)}：没有样本名为参考通道标记 {ref_tag!r} 的行，且未启用虚拟参考，"
            "归一化可能缺少参考；不影响本次运行", blocking=False))
    return out
