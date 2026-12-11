"""Sample manifests: project-level, versioned, immutable (P3-A1, design section 2).

A manifest is a named list of LC-MS files with what is known about each (experiment,
condition, replicate, plex ...). It belongs to a *project* (the workspace root), not to a
conversation, so deleting a conversation never deletes it (D10, P13). Its versions are
append-only: ``rows_json``, ``plexes_json`` and ``content_hash`` are never rewritten, and the
only change a stored version ever gets is its one-time ``proposed -> confirmed|discarded``.
This module is the only writer (``tests/invariants/test_sample_manifest_single_writer.py``);
migration 021 adds triggers that make the same true for any other writer.

Who may confirm: a version made by the agent (``origin='agent'``) starts ``proposed`` and
``plan_run`` refuses to submit a run that uses it (``SAMPLES_UNCONFIRMED``). Confirming is
:func:`decide`; the agent may only discard its own pending proposals.
A version made by a user or an import is confirmed when it is written.

Everything here that touches the database goes through the store's lock and
``BEGIN IMMEDIATE`` (``store.transaction()`` / ``store.read()``): the latest version number
is read and the next one written in the same transaction, so two writers cannot both win.
"""
from __future__ import annotations

import hashlib
import json
import ntpath
import posixpath
import re
import uuid
from typing import Any

from topdown_agent.path_bounds import is_device_name, path_key, str_within
from topdown_agent.repos import sample_manifests
from topdown_agent.repos.sample_manifests import CONFIRMED, PROPOSED
from topdown_agent.runtime.models import _utcnow
from topdown_agent.runtime.sharding import run_stem

DISCARDED = "discarded"
ORIGINS = ("user", "agent", "import")

GOAL_WITHDRAW_NOTE = (
    "目标模式例外：分组能从文件名与题述唯一确定且用户未要求确认时，不提交清单，"
    "按文件直接处理并在报告中写明分组假设。若误提交，可在本轮用 edit_workflow 的 "
    "{op:'withdraw_samples', manifest_id, version} 撤回助手自己提出且尚待确认的版本，再按文件运行；"
    "分组不明或用户要求确认时仍须等待用户，不能撤回以绕过确认。"
)

#: row fields, in the order the stored JSON and the TSV carry them
ROW_FIELDS = ("sample_key", "file", "experiment", "condition", "bio_rep", "tech_rep",
              "fraction", "plex", "data_type")
#: Upstream manifest data_type words (FragPipe 24 manifest). Format-per-kind checks belong to
#: the C track's ``data_kinds`` (P3-C1); until it lands only this word list is checked.
DATA_TYPES = ("DDA", "DIA", "GPF-DIA", "DIA-Quant", "DIA-Lib")
PLEX_BRANDS = ("TMT", "iTRAQ")

#: a sample key / experiment name: starts with a letter or digit of any script (Chinese file
#: names are normal), then letters, digits and ``_ . , + -``. No separator, no space, no control.
_NAME_RE = re.compile(r"^[^\W_][\w.,+\-]*$", re.UNICODE)
MAX_NAME_LEN = 128
#: an experiment name is narrower: the one set the downstream derivation of ``experiments`` accepts
#: (``runtime/samples.py`` ``_EXPERIMENT_NAME``), so a confirmed (immutable) version never holds one it refuses.
_EXPERIMENT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.,+\-]*")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
#: A manifest's project folder (a workspace root), read back as the path callers key it by.
_PROJECT_PATH = "(SELECT abs_path FROM roots WHERE root_id = project_root_id) AS project_path"
#: The workspace root registered at a project path (the ``?``).
_PROJECT_ROOT = "(SELECT root_id FROM roots WHERE kind = 'workspace' AND abs_path = ?)"
_WIN_FILE_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|//)")


class ManifestError(Exception):
    """A manifest request refused. ``errors`` is the per-row list (``code``, ``row``, ``field``,
    ``message``) when the refusal is about the content; ``status`` is the HTTP status."""

    def __init__(self, code: str, message: str, *, errors: list[dict] | None = None,
                 status: int = 400) -> None:
        super().__init__(f"[{code}] {message}")
        self.code, self.message, self.errors, self.status = code, message, errors or [], status
        self.codes = [code]


# ── rows ─────────────────────────────────────────────────────────────────────

def _text(value: Any) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    return s or None


def _is_win_file(s: str) -> bool:
    return bool(_WIN_FILE_RE.match(s))


def _strip_verbatim(s: str) -> str:
    if s.startswith("\\\\?\\UNC\\"):
        return "\\\\" + s[len("\\\\?\\UNC\\"):]
    return s[4:] if s.startswith("\\\\?\\") else s


def file_basename(file: str) -> str:
    return (ntpath if _is_win_file(file) or "\\" in file else posixpath).basename(file)


def normalize_file(file: str, project_root: str | None) -> str:
    """The stored form of a file: relative to the project root, POSIX separators, when it lies
    inside it; an absolute path otherwise. A relative path keeps its place (a ``\\`` is taken as a
    separator, as it was written on Windows); one that climbs out with ``..`` is refused by the
    caller. Nothing is read from the disk."""
    s = _strip_verbatim(file)
    if _is_win_file(s):
        s = ntpath.normpath(s)
        if project_root and _is_win_file(project_root):
            root = ntpath.normpath(_strip_verbatim(project_root)).rstrip("\\")
            if str_within(root, s, windows=True) and len(s) > len(root):
                return s[len(root):].lstrip("\\").replace("\\", "/")
        return s
    if posixpath.isabs(s):
        s = posixpath.normpath(s)
        if project_root and posixpath.isabs(project_root):
            root = posixpath.normpath(project_root).rstrip("/")
            if str_within(root, s, windows=False) and len(s) > len(root):
                return s[len(root):].lstrip("/")
        return s
    return posixpath.normpath(s.replace("\\", "/"))


def is_absolute_file(file: str) -> bool:
    return _is_win_file(file) or posixpath.isabs(file)


def absolute_file(file: str, project_root: str) -> str:
    """The file as an absolute path: a stored-relative one is joined to the project root."""
    if is_absolute_file(file):
        return file
    if _is_win_file(project_root):
        return ntpath.normpath(ntpath.join(project_root, file))
    return posixpath.join(project_root, file)


def normalize_rows(rows: Any, project_root: str | None = None) -> tuple[list[dict[str, str | None]], list[dict]]:
    """``(rows, errors)``: every row as the full field set (text or None), ``sample_key``
    defaulted from the file name. Rows that are not objects or carry an unknown field are
    reported, not guessed at."""
    out: list[dict[str, str | None]] = []
    errors: list[dict] = []
    if not isinstance(rows, list):
        return [], [{"code": "ROWS_INVALID", "row": None, "field": "rows",
                     "message": "rows must be a list"}]
    for i, raw in enumerate(rows, start=1):
        if not isinstance(raw, dict):
            errors.append({"code": "ROW_INVALID", "row": i, "field": None,
                           "message": f"第 {i} 行不是对象"})
            continue
        unknown = [k for k in raw if k not in ROW_FIELDS]
        if unknown:
            errors.append({"code": "ROW_FIELD_UNKNOWN", "row": i, "field": unknown[0],
                           "message": f"第 {i} 行有未知字段：{', '.join(map(str, unknown))}"})
            continue
        row = {k: _text(raw.get(k)) for k in ROW_FIELDS}
        if row["file"]:
            row["file"] = normalize_file(row["file"], project_root)
            if row["sample_key"] is None:
                row["sample_key"] = run_stem(file_basename(row["file"]))
        out.append(row)
    return out, errors


def normalize_plexes(plexes: Any) -> dict[str, Any]:
    return plexes if isinstance(plexes, dict) else {}


def _err(code: str, row: int | None, field: str | None, message: str) -> dict:
    return {"code": code, "row": row, "field": field, "message": message}


def _bad_name(name: str, *, ascii_only: bool = False) -> str | None:
    if len(name) > MAX_NAME_LEN:
        return f"超过 {MAX_NAME_LEN} 个字符"
    if ascii_only:
        if not _EXPERIMENT_RE.fullmatch(name):
            return ("只能含英文字母、数字和 _ . , + -，且以字母或数字开头，不含空格和路径分隔符"
                    "（示例：Group_1、Exp.2；中文说明请写在 condition 列）")
    elif not _NAME_RE.fullmatch(name):
        return "只能含字母、数字（含中文）和 _ . , + -，且以字母或数字开头，不含空格和路径分隔符"
    if name.endswith(".") or is_device_name(name):
        return "不能以点结尾，也不能是系统保留名"
    return None


def validate(rows: list[dict[str, str | None]], plexes: dict[str, Any]) -> list[dict]:
    """Every problem of a version, with row numbers (1-based; a plex problem has ``row`` None).
    ``rows`` are already normalised. Nothing here reads the disk (a file may arrive later)."""
    errs: list[dict] = []
    if not rows:
        return [_err("MANIFEST_EMPTY", None, "rows", "清单没有任何样本行")]
    keys: dict[str, int] = {}
    files: dict[str, int] = {}
    for i, r in enumerate(rows, start=1):
        for f in ROW_FIELDS:
            v = r.get(f)
            if v is not None and _CONTROL.search(v):
                errs.append(_err("FIELD_INVALID", i, f, f"第 {i} 行 {f} 含制表符、换行或控制字符"))
        f = r.get("file")
        if not f:
            errs.append(_err("FILE_MISSING", i, "file", f"第 {i} 行缺少文件"))
        elif f.startswith("..") and not is_absolute_file(f) and (f == ".." or f[2] == "/"):
            errs.append(_err("FILE_INVALID", i, "file", f"第 {i} 行的文件路径指到项目之外：{f}"))
        else:
            k = path_key(f)
            if k in files:
                errs.append(_err("FILE_DUPLICATE", i, "file",
                                 f"第 {i} 行与第 {files[k]} 行是同一个文件：{f}"))
            else:
                files[k] = i
        sk = r.get("sample_key")
        if not sk:
            errs.append(_err("SAMPLE_KEY_INVALID", i, "sample_key", f"第 {i} 行缺少样本键"))
        else:
            why = _bad_name(sk)
            if why:
                errs.append(_err("SAMPLE_KEY_INVALID", i, "sample_key", f"第 {i} 行样本键 {sk!r}：{why}"))
            elif sk.casefold() in keys:
                errs.append(_err("SAMPLE_KEY_DUPLICATE", i, "sample_key",
                                 f"第 {i} 行样本键 {sk!r} 与第 {keys[sk.casefold()]} 行重复（不分大小写）"))
            else:
                keys[sk.casefold()] = i
        exp = r.get("experiment")
        if exp and _bad_name(exp, ascii_only=True):
            errs.append(_err("EXPERIMENT_INVALID", i, "experiment",
                             f"第 {i} 行实验名 {exp!r}：{_bad_name(exp, ascii_only=True)}"))
        dt = r.get("data_type")
        if dt and dt not in DATA_TYPES:
            errs.append(_err("DATA_TYPE_INVALID", i, "data_type",
                             f"第 {i} 行 data_type {dt!r} 不在 {', '.join(DATA_TYPES)} 之内"
                             "（data_type 是采集方式，不是文件格式；不确定就不要填这一列）"))
    with_exp = [i for i, r in enumerate(rows, start=1) if r.get("experiment")]
    if with_exp and len(with_exp) != len(rows):
        blank = [i for i, r in enumerate(rows, start=1) if not r.get("experiment")]
        errs.append(_err("EXPERIMENT_PARTIAL", blank[0], "experiment",
                         f"实验名只填了一部分：第 {', '.join(map(str, blank[:10]))} 行为空"))
    errs += _validate_plexes(rows, plexes)
    return errs


def _validate_plexes(rows: list[dict], plexes: dict[str, Any]) -> list[dict]:
    errs: list[dict] = []
    specs: dict[str, tuple] = {}
    for pid, p in plexes.items():
        if not isinstance(p, dict):
            errs.append(_err("PLEX_INVALID", None, "plexes", f"plex {pid!r} 的定义不是对象"))
            continue
        chans, brand, ref, samples = p.get("channels"), p.get("brand"), p.get("reference"), p.get("samples") or {}
        bad = (brand not in PLEX_BRANDS
               or not isinstance(chans, list) or not chans
               or not all(isinstance(c, str) and c and not _CONTROL.search(c) for c in chans)
               or len(set(chans)) != len(chans)
               or (ref is not None and ref not in chans)
               or not isinstance(samples, dict)
               or any(k not in (chans or []) or not isinstance(v, str) or _CONTROL.search(v)
                      for k, v in samples.items()))
        if bad:
            errs.append(_err("PLEX_INVALID", None, "plexes",
                             f"plex {pid!r} 的定义不合法：brand 须为 {'/'.join(PLEX_BRANDS)}，"
                             "channels 为不重复的非空标签，reference 须是其中之一，samples 的键须是通道标签"))
            continue
        specs[pid] = (brand, len(chans), ref)
    for i, r in enumerate(rows, start=1):
        pl = r.get("plex")
        if pl and pl not in plexes:
            errs.append(_err("PLEX_UNDEFINED", i, "plex", f"第 {i} 行的 plex {pl!r} 没有定义"))
    used = {r["plex"] for r in rows if r.get("plex") and r["plex"] in specs}
    if len({specs[p] for p in used}) > 1:
        detail = "; ".join(f"{p}: {specs[p][0]} {specs[p][1]} 通道, 参考 {specs[p][2]}" for p in sorted(used))
        errs.append(_err("PLEX_SPEC_MISMATCH", None, "plexes",
                         f"同一次运行内各 plex 的规格必须一致（品牌、通道数、参考通道），混规格请分成两份清单：{detail}"))
    return errs


def content_hash(rows: list[dict], plexes: dict[str, Any]) -> str:
    """sha256 of the canonical JSON of the content. Row order counts (it is the run order);
    the order of a plex's keys does not."""
    body = json.dumps({"rows": rows, "plexes": plexes}, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def prepare(rows: Any, plexes: Any, project_root: str | None = None) -> tuple[list[dict], dict, str]:
    """Normalise and validate; ``(rows, plexes, hash)`` or a :class:`ManifestError` listing every
    problem found."""
    nrows, errs = normalize_rows(rows, project_root)
    pl = normalize_plexes(plexes)
    if plexes is not None and not isinstance(plexes, dict):
        errs.append(_err("PLEX_INVALID", None, "plexes", "plexes must be an object"))
    if not errs:
        errs = validate(nrows, pl)
    if errs:
        first = errs[0]
        raise ManifestError(first["code"], f"{len(errs)} 处问题；首条：{first['message']}", errors=errs)
    return nrows, pl, content_hash(nrows, pl)


# ── tab reference ────────────────────────────────────────────────────────────

def parse_ref(ref: Any) -> tuple[str, int, list[str]]:
    """``(manifest_id, version, excluded)`` of a tab's ``samples`` field, or SAMPLES_REF_INVALID."""
    def bad(why: str) -> ManifestError:
        return ManifestError("SAMPLES_REF_INVALID", f"tab 的样本清单引用不合法：{why}")
    if not isinstance(ref, dict):
        raise bad("samples 必须是对象 {manifest_id, version, excluded}")
    mid, ver, exc = ref.get("manifest_id"), ref.get("version"), ref.get("excluded", [])
    if not isinstance(mid, str) or not mid:
        raise bad("manifest_id 必须是非空字符串")
    if isinstance(ver, bool) or not isinstance(ver, int) or ver < 1:
        raise bad("version 必须是正整数")
    if not isinstance(exc, list) or not all(isinstance(x, str) for x in exc):
        raise bad("excluded 必须是样本键的字符串列表")
    return mid, ver, list(exc)


# ── database ─────────────────────────────────────────────────────────────────

_VCOLS = ("manifest_id, version, status, origin, rows_json, plexes_json, content_hash, "
          "base_version, created_at, confirmed_at, decided_by, note")


def _version(r: Any) -> dict[str, Any]:
    """A stored version as a dict. A row whose JSON no longer parses gives ``rows=None`` and
    ``corrupt=True`` — one damaged row must not take a listing or the backend down."""
    d = {k: r[k] for k in r.keys()}
    try:
        d["rows"] = json.loads(d.pop("rows_json"))
        d["plexes"] = json.loads(d.pop("plexes_json") or "{}")
        d["corrupt"] = not isinstance(d["rows"], list)
    except (TypeError, ValueError):
        d["rows"], d["plexes"], d["corrupt"] = None, {}, True
    return d


async def _latest(db: Any, manifest_id: str) -> Any:
    async with db.execute(
            f"SELECT {_VCOLS} FROM sample_manifest_versions WHERE manifest_id = ? "
            "ORDER BY version DESC LIMIT 1", (manifest_id,)) as cur:
        return await cur.fetchone()


def _check_origin(origin: str) -> None:
    if origin not in ORIGINS:
        raise ManifestError("MANIFEST_ORIGIN_INVALID", f"origin must be one of {', '.join(ORIGINS)}")


def _check_name(name: Any) -> str:
    if not isinstance(name, str) or not name.strip() or len(name) > 200 or _CONTROL.search(name):
        raise ManifestError("MANIFEST_NAME_INVALID", "清单名称不能为空，不超过 200 个字符，不含控制字符")
    return name.strip()


async def create_manifest(store: Any, *, project_key: str, name: str, rows: Any, plexes: Any = None,
                          origin: str = "user", actor: str = "user",
                          note: str | None = None) -> dict[str, Any]:
    """A new manifest with its first version. ``project_key`` is the project's ``path_key``."""
    _check_origin(origin)
    name = _check_name(name)
    nrows, pl, chash = prepare(rows, plexes, project_key)
    manifest_id = f"sm-{uuid.uuid4().hex[:12]}"
    async with store.transaction() as db:
        async with db.execute(f"SELECT 1 FROM sample_manifests WHERE project_root_id = {_PROJECT_ROOT} "
                              "AND name = ?", (project_key, name)) as cur:
            if await cur.fetchone() is not None:
                raise ManifestError("MANIFEST_NAME_EXISTS", f"该项目已有名为 {name!r} 的样本清单", status=409)
        await sample_manifests.insert_manifest(db, manifest_id, project_key, name)
        out = await sample_manifests.insert_version(db, manifest_id, 1, origin=origin, rows=nrows, plexes=pl,
                                    chash=chash, base_version=None, actor=actor, note=note)
    return {**out, "name": name, "project_path": project_key}


async def create_version(store: Any, manifest_id: str, *, base_version: int, rows: Any,
                         plexes: Any = None, origin: str = "user", actor: str = "user",
                         note: str | None = None) -> dict[str, Any]:
    """The next version of a manifest. ``base_version`` must be the latest one (else 409
    ``MANIFEST_VERSION_CONFLICT``); content identical to a latest version that is not discarded
    writes nothing and returns that version (``created: False``)."""
    _check_origin(origin)
    async with store.read() as db:
        async with db.execute(f"SELECT {_PROJECT_PATH} FROM sample_manifests WHERE manifest_id = ?",
                              (manifest_id,)) as cur:
            m = await cur.fetchone()
    if m is None:
        raise ManifestError("MANIFEST_NOT_FOUND", f"没有这份样本清单：{manifest_id}", status=404)
    nrows, pl, chash = prepare(rows, plexes, m["project_path"])
    async with store.transaction() as db:
        latest = await _latest(db, manifest_id)
        cur_v = latest["version"] if latest is not None else 0
        if base_version != cur_v:
            raise ManifestError(
                "MANIFEST_VERSION_CONFLICT",
                f"清单已有更新的版本（当前 {cur_v}，提交时基于 {base_version}），请刷新后重试", status=409)
        if latest is not None and latest["content_hash"] == chash and latest["status"] != DISCARDED:
            if latest["status"] == PROPOSED and origin != "agent":
                # the user wrote what the assistant had only proposed: their list is confirmed (2.6)
                now = _utcnow()
                await sample_manifests.decide(db, manifest_id, cur_v, CONFIRMED, now, actor)
                return {"manifest_id": manifest_id, "version": cur_v, "status": CONFIRMED,
                        "origin": latest["origin"], "content_hash": chash,
                        "created_at": latest["created_at"], "created": False}
            return {"manifest_id": manifest_id, "version": cur_v, "status": latest["status"],
                    "origin": latest["origin"], "content_hash": chash,
                    "created_at": latest["created_at"], "created": False}
        return await sample_manifests.insert_version(db, manifest_id, cur_v + 1, origin=origin, rows=nrows, plexes=pl,
                                     chash=chash, base_version=base_version, actor=actor, note=note)


async def propose(store: Any, *, project_key: str, name: str, rows: Any, plexes: Any = None,
                  note: str | None = None, actor: str = "agent") -> dict[str, Any]:
    """The agent's way to put a manifest forward (``edit_workflow propose_samples``): a new
    manifest, or the next version of the project's manifest of that name, as ``proposed``
    (``origin='agent'``). It reaches no confirmation, and asking twice for the same content
    returns the same version. A latest version that moved on between the read and the write is
    asked again, once."""
    name = _check_name(name)
    for attempt in (0, 1):
        async with store.read() as db:
            async with db.execute(
                    f"SELECT manifest_id FROM sample_manifests WHERE project_root_id = {_PROJECT_ROOT} "
                    "AND name = ?", (project_key, name)) as cur:
                m = await cur.fetchone()
            latest = await _latest(db, m["manifest_id"]) if m is not None else None
        if m is None:
            try:
                return await create_manifest(store, project_key=project_key, name=name, rows=rows,
                                             plexes=plexes, origin="agent", actor=actor, note=note)
            except ManifestError as exc:
                if exc.code != "MANIFEST_NAME_EXISTS" or attempt:
                    raise
                continue
        try:
            out = await create_version(store, m["manifest_id"], base_version=latest["version"] if latest else 0,
                                       rows=rows, plexes=plexes, origin="agent", actor=actor, note=note)
        except ManifestError as exc:
            if exc.code != "MANIFEST_VERSION_CONFLICT" or attempt:
                raise
            continue
        return {**out, "name": name, "project_path": project_key}
    raise ManifestError("MANIFEST_VERSION_CONFLICT", "清单一直在变化，请稍后重试", status=409)


async def decide(store: Any, manifest_id: str, version: int, *, to: str, actor: str) -> dict[str, Any]:
    """``proposed -> confirmed | discarded``, once. The agent may only withdraw its own proposal;
    the origin and status checks share the write transaction so withdrawal cannot overwrite a user decision."""
    if to not in (CONFIRMED, DISCARDED):
        raise ManifestError("MANIFEST_STATE_ILLEGAL", f"cannot decide {to!r}")
    now = _utcnow()
    async with store.transaction() as db:
        async with db.execute(
                "SELECT status, origin FROM sample_manifest_versions WHERE manifest_id = ? AND version = ?",
                (manifest_id, version)) as cur:
            row = await cur.fetchone()
        if row is None:
            raise ManifestError("MANIFEST_NOT_FOUND", f"没有这个版本：{manifest_id} v{version}", status=404)
        if actor == "agent" and (to != DISCARDED or row["origin"] != "agent"):
            raise ManifestError("MANIFEST_STATE_ILLEGAL", "助手只能撤回自己提出的待确认版本", status=409)
        if row["status"] != PROPOSED:
            raise ManifestError("MANIFEST_STATE_ILLEGAL",
                                f"该版本已是 {row['status']}，只有待确认（proposed）的版本可以确认或放弃",
                                status=409)
        await sample_manifests.decide(db, manifest_id, version, to, now if to == CONFIRMED else None, actor)
    return {"manifest_id": manifest_id, "version": version, "status": to, "decided_by": actor,
            "confirmed_at": now if to == CONFIRMED else None}


async def latest_version(store: Any, manifest_id: str) -> int | None:
    """The manifest's highest version number, whatever its status."""
    async with store.read() as db:
        latest = await _latest(db, manifest_id)
    return latest["version"] if latest is not None else None


async def confirm_latest_demo(store: Any, manifest_id: str, version: int) -> dict[str, Any]:
    now = _utcnow()
    async with store.transaction() as db:
        async with db.execute(
                "SELECT status, origin, decided_by FROM sample_manifest_versions WHERE manifest_id = ? AND version = ?",
                (manifest_id, version)) as cur:
            row = await cur.fetchone()
        latest = await _latest(db, manifest_id)
        if row is None or latest is None or latest["version"] != version:
            raise ManifestError("MANIFEST_VERSION_CONFLICT", "清单版本已变化，请重试", status=409)
        if row["status"] == CONFIRMED:
            return {"manifest_id": manifest_id, "version": version, "status": CONFIRMED,
                    "auto_confirmed_demo": row["decided_by"] == "demo"}
        if row["status"] != PROPOSED or row["origin"] != "agent":
            raise ManifestError("MANIFEST_STATE_ILLEGAL", "当前清单版本不能自动确认", status=409)
        await sample_manifests.decide(db, manifest_id, version, CONFIRMED, now, "demo")
    return {"manifest_id": manifest_id, "version": version, "status": CONFIRMED, "auto_confirmed_demo": True}


async def get_version(store: Any, manifest_id: str, version: int) -> dict[str, Any]:
    async with store.read() as db:
        async with db.execute(
                f"SELECT {_VCOLS} FROM sample_manifest_versions WHERE manifest_id = ? AND version = ?",
                (manifest_id, version)) as cur:
            r = await cur.fetchone()
        async with db.execute(f"SELECT name, {_PROJECT_PATH} FROM sample_manifests WHERE manifest_id = ?",
                              (manifest_id,)) as cur:
            m = await cur.fetchone()
    if r is None or m is None:
        raise ManifestError("MANIFEST_NOT_FOUND", f"没有这个版本：{manifest_id} v{version}", status=404)
    return {**_version(r), "name": m["name"], "project_path": m["project_path"]}


async def list_manifests(store: Any, project_key: str) -> list[dict[str, Any]]:
    """The project's manifests, each with its latest version's summary."""
    async with store.read() as db:
        async with db.execute(
                "SELECT manifest_id, name, created_at, archived_at FROM sample_manifests "
                f"WHERE project_root_id = {_PROJECT_ROOT} ORDER BY created_at, manifest_id",
                (project_key,)) as cur:
            ms = await cur.fetchall()
        out = []
        for m in ms:
            latest = await _latest(db, m["manifest_id"])
            async with db.execute(
                    "SELECT MAX(version) AS v FROM sample_manifest_versions "
                    "WHERE manifest_id = ? AND status = 'confirmed'", (m["manifest_id"],)) as cur:
                conf = await cur.fetchone()
            entry = {k: m[k] for k in m.keys()}
            entry["latest_confirmed_version"] = conf["v"] if conf else None
            if latest is not None:
                v = _version(latest)
                entry["latest"] = {k: v[k] for k in ("version", "status", "origin", "content_hash",
                                                      "created_at", "confirmed_at", "decided_by", "corrupt")}
                entry["latest"]["n_rows"] = len(v["rows"]) if isinstance(v["rows"], list) else None
            else:
                entry["latest"] = None
            out.append(entry)
    return out


async def pending_versions(store: Any, project_key: str) -> list[dict[str, Any]]:
    """Every version of the project's manifests that still waits for the user (``proposed``) —
    not only the latest: proposing the list again does not decide the earlier version (DEC-177);
    one the user has since confirmed (or saved) a later version of no longer waits (DEC-178).
    Each as ``{manifest_id, name, version, project_path, files}`` with the rows' files as stored.
    An archived manifest, or a version whose rows cannot be read, is left out."""
    out: list[dict[str, Any]] = []
    async with store.read() as db:
        async with db.execute(
                f"SELECT {', '.join('v.' + c.strip() for c in _VCOLS.split(','))}, "
                "m.name AS name, r.abs_path AS project_path "
                "FROM sample_manifest_versions v JOIN sample_manifests m USING (manifest_id) "
                "JOIN roots r ON r.root_id = m.project_root_id "
                "WHERE r.kind = 'workspace' AND r.abs_path = ? AND m.archived_at IS NULL AND v.status = ? "
                # the user has since confirmed (or saved) a later version: that settles it (DEC-178).
                # Only the user's confirmation counts — a later proposal does not (DEC-177, B1)
                "AND NOT EXISTS (SELECT 1 FROM sample_manifest_versions c "
                "WHERE c.manifest_id = v.manifest_id AND c.status = ? AND c.version > v.version) "
                "ORDER BY m.manifest_id, v.version", (project_key, PROPOSED, CONFIRMED)) as cur:
            rows = await cur.fetchall()
    for r in rows:
        v = _version(r)
        if v["corrupt"]:
            continue
        out.append({"manifest_id": v["manifest_id"], "name": v["name"], "version": v["version"],
                    "project_path": v["project_path"],
                    "files": [x["file"] for x in v["rows"] if isinstance(x, dict) and x.get("file")]})
    return out


async def resolve_ref(store: Any, ref: Any) -> dict[str, Any]:
    """The version a tab's ``samples`` field points at, with the rows that are switched on.

    Raises ``SAMPLES_REF_INVALID`` for a malformed reference, a manifest or version that does
    not exist, a discarded version, or a stored version that cannot be read. One damaged
    manifest therefore fails only the tab that names it."""
    mid, ver, excluded = parse_ref(ref)
    try:
        v = await get_version(store, mid, ver)
    except ManifestError as exc:
        raise ManifestError("SAMPLES_REF_INVALID", f"tab 引用的样本清单不存在：{mid} v{ver}") from exc
    if v["status"] == DISCARDED:
        raise ManifestError("SAMPLES_REF_INVALID", f"tab 引用的样本清单 {v['name']!r} v{ver} 已被放弃")
    if v["corrupt"]:
        raise ManifestError("SAMPLES_REF_INVALID", f"样本清单 {v['name']!r} v{ver} 的内容无法读取")
    known = {r["sample_key"].casefold() for r in v["rows"] if isinstance(r, dict) and r.get("sample_key")}
    ex = {e.casefold() for e in excluded}
    enabled = [r for r in v["rows"] if r["sample_key"].casefold() not in ex]
    return {**v, "excluded": excluded, "enabled_rows": enabled,
            "excluded_unknown": sorted(e for e in excluded if e.casefold() not in known)}


async def check_doc_refs(store: Any, doc: Any, prev_doc: Any = None) -> None:
    """A write of a graph document may not point a tab at a manifest version that does not exist
    or was discarded (``SAMPLES_REF_INVALID``). A reference the stored document already carries
    unchanged is left alone: rewriting the whole document must not become impossible because
    an old reference has since gone bad."""
    def refs(d: Any) -> dict[tuple, Any]:
        out: dict[tuple, Any] = {}
        for t in (d or {}).get("tabs") or [] if isinstance(d, dict) else []:
            if isinstance(t, dict) and t.get("samples") is not None:
                out[(t.get("panel"), t.get("tab_id"))] = t["samples"]
        return out
    before = refs(prev_doc)
    for key, ref in refs(doc).items():
        if before.get(key) == ref:
            continue
        await resolve_ref(store, ref)


_SPECTRA_EXTS = (".mzml", ".mzxml", ".raw", ".mgf", ".ms2", ".d")

#: Told to the agent (a receipt, not a gate) when several spectra files have no sample list.
NO_LIST_NOTE = (
    "Several sample files but no sample list yet (no sample list is confirmed or waiting for "
    "confirmation in this thread). If the files should be told apart by sample, or the user wants "
    "to confirm which file is which sample, submit a sample list first (edit_workflow "
    "propose_samples) rather than listing the mapping in text; a plain run does not need one"
)


def lacks_sample_list(files: list[str], tab_samples: Any, pending: list[Any]) -> bool:
    """True for two or more spectra files of one kind with no list on the tab and none waiting."""
    if tab_samples or pending:
        return False
    kinds: dict[str, set[str]] = {}
    for f in files:
        base = str(f).replace("\\", "/").rstrip("/").lower()
        ext = next((e for e in _SPECTRA_EXTS if base.endswith(e)), None)
        if ext:
            kinds.setdefault(ext, set()).add(base)
    return any(len(v) >= 2 for v in kinds.values())
