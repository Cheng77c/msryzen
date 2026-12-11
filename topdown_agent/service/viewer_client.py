"""REST client for the proteo-viewer service (the interactive visualization).

The viewer is a separate service — FastAPI + PostgreSQL, started by compose (or
by hand in dev). This process never starts it, never touches its database and
never copies data for it: it only speaks its HTTP API, and it hands it the
**node's own output directory**, which the viewer resolves into an ingest root
itself (``app/dataset_ingest_root/resolver.py``).

Self-contained on purpose (stdlib ``urllib`` only): the agent tool
``visualize`` and the thin ``POST /api/visualize`` endpoint both drive the same
code, so there is exactly one answer to "which directory, which slug, which
link" no matter who asks.

Two environment variables, and only two (design §7.2):

``VIEWER_TD_URL``               where this process reaches the viewer's API
``VIEWER_TD_PUBLIC_BASE_URL``   what a browser should open; the links handed to
                                the user and the model are built from this one

Everything here is synchronous — call it from ``asyncio.to_thread`` in an async
context (``langgraph dev``'s blocking-call detector is not a suggestion).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from topdown_agent import path_bounds
from topdown_agent.service import role_labels as _role_labels

_API = "/api/v1"
_DEFAULT_PORT = "7000"
_SLUG_MAX = 160
_IMPORT_TIMEOUT_S = float(os.getenv("VIEWER_TD_IMPORT_TIMEOUT_S", "600"))
_POLL_INTERVAL_S = 2.0


class ViewerError(RuntimeError):
    """A viewer call that could not be completed.

    ``code`` is the stable machine-readable half (the tool turns it into an
    error envelope); ``retryable`` says whether repeating the same call could
    plausibly work — a 4xx from the viewer means the request itself is wrong,
    so repeating it verbatim cannot help.
    """

    def __init__(self, message: str, *, code: str = "VIEWER_ERROR",
                 retryable: bool = False, data: dict | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        #: Structured detail the caller can act on (e.g. the candidates a scan
        #: resolves to); empty for most errors.
        self.data = data or {}


# ── Data → import type (design §1.3) ─────────────────────────────────────────
#
# The table is by **tool**, not by sniffing the directory: what a node produced
# is already known, and a tool that has no interactive view must be answered
# with "there is none" rather than with a guess that fails three minutes later
# inside the viewer's importer.
#
# ``roots`` says which directory to offer, in order. ``"parent"`` is the run's
# group directory (``<group>/<step_id>`` → ``<group>``), which is where a
# pipeline's sibling steps live: search identifications are only half a
# dataset, the spectra come from the converter step next to it. The first
# candidate the viewer *accepts* wins; a rejected one costs one 400 and leaves
# nothing behind (the viewer validates before it creates the job).
_NO_VIEW_DEFAULT = "这一步的结果暂无交互可视化。"

#: Friendly view names → the viewer's view ids. The model is allowed to say
#: "proteins" without knowing whether this dataset is top-down or bottom-up.
_VIEW_ALIASES: dict[str, tuple[str, ...]] = {
    "spectra": ("spectra",),
    "proteins": ("td.proteins", "bu.proteins"),
    "proteoforms": ("td.proteoforms",),
    "prsms": ("td.prsms",),
    "peptides": ("bu.peptides",),
    "matches": ("bu.matches", "td.prsms"),
    "coverage": ("bu.protein_coverage",),
    "fragments": ("fragment_annotation",),
    "quantification": ("quantification",),
    "chromatogram": ("chromatogram",),
}


# ── Base URLs ────────────────────────────────────────────────────────────────

def _validated_base(env_name: str) -> str | None:
    """The base URL in *env_name*, or None when unset. Raises when malformed.

    Ported from the retired ``visualization/viewer_manager`` (its contract left
    with it in viz-a; the rules are the same and so are the reasons):

    * scheme must be http/https, host must be present, **port must be explicit**
      — a value missing its port is a half-written config, not a default;
    * no userinfo, query or fragment — a base URL is not a place to carry a
      credential or a tenant token;
    * no whitespace or unprintable characters anywhere.

    The message never echoes the value: this is exactly the string a deployment
    might have put a secret into.
    """
    value = os.getenv(env_name)
    if not value:
        return None
    base = value.rstrip("/")
    ok = (
        value == value.strip()
        and all(ch.isprintable() and not ch.isspace() for ch in value)
        and "?" not in base
        and "#" not in base
    )
    if ok:
        try:
            parsed = urllib.parse.urlparse(base)
            port = parsed.port
        except ValueError:
            ok = False
        else:
            hostname = parsed.hostname or ""
            ok = (
                parsed.scheme in {"http", "https"}
                and bool(hostname)
                and not any(ch.isspace() for ch in hostname)
                and port is not None
                and 0 < port <= 65535
                and parsed.username is None
                and parsed.password is None
                and not parsed.query
                and not parsed.fragment
            )
    if not ok:
        raise ViewerError(
            f"{env_name} is invalid; expected an http(s) URL with a host and "
            f"explicit port",
            code="VIEWER_MISCONFIGURED",
        )
    return base


def api_base() -> str:
    """Where this process reaches the viewer's HTTP API."""
    return _validated_base("VIEWER_TD_URL") or (
        f"http://127.0.0.1:{os.getenv('VIEWER_TD_PORT', _DEFAULT_PORT)}"
    )


def public_base() -> str:
    """What a browser should open.

    When ``VIEWER_TD_URL`` is configured, ``VIEWER_TD_PUBLIC_BASE_URL`` is
    **required** — the API base is then a compose service name or an internal
    address, and handing that to a browser produces a dead link that looks like
    a working one. Only the all-defaults dev case (neither set) falls back to
    the local port, where the two really are the same address.
    """
    public = _validated_base("VIEWER_TD_PUBLIC_BASE_URL")
    if public:
        # Still validate the API base: a broken VIEWER_TD_URL must not be
        # discovered only later, in the middle of an import.
        _validated_base("VIEWER_TD_URL")
        return public
    if os.getenv("VIEWER_TD_URL"):
        raise ViewerError(
            "VIEWER_TD_PUBLIC_BASE_URL is required when VIEWER_TD_URL is configured",
            code="VIEWER_MISCONFIGURED",
        )
    return api_base()


def _join(base: str, *parts: str) -> str:
    return "/".join([base.rstrip("/"), *(str(p).strip("/") for p in parts if p != "")])


# ── HTTP ─────────────────────────────────────────────────────────────────────

def _timed_out(url: str) -> ViewerError:
    """Distinguish slow viewer responses from unreachable hosts so the tool can retry."""
    return ViewerError(f"可视化服务响应超时（{url}）", code="VIEWER_TIMEOUT", retryable=True)


def _send_request(method: str, url: str, payload: dict | None, timeout: float,
                  headers: dict[str, str] | None = None) -> tuple[int, Any]:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    token = os.getenv("STUDIO_DESKTOP_TOKEN")  # noqa: TID251  reason: per-launch token header
    for k, v in ({**(headers or {}), **({"X-Topdown-Token": token} if token else {})}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode()
            return resp.status, (json.loads(body) if body else {})
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read().decode(errors="replace"))
        except ValueError as error:
            raise ViewerError(
                "可视化服务返回了无法解析的响应 / Invalid viewer response",
                code="VIEWER_ERROR", retryable=exc.code >= 500,
            ) from error
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise _timed_out(url) from exc
        raise ViewerError(
            f"连不上可视化服务（{url}）：{exc.reason}", code="VIEWER_UNREACHABLE", retryable=True,
        ) from exc
    except TimeoutError as exc:
        raise _timed_out(url) from exc
    except OSError as exc:
        raise ViewerError(
            "连不上可视化服务 / Viewer is unreachable", code="VIEWER_UNREACHABLE", retryable=True,
        ) from exc
    except (ValueError, UnicodeError) as exc:
        raise ViewerError(
            "可视化服务返回了无法解析的响应 / Invalid viewer response", code="VIEWER_ERROR", retryable=True,
        ) from exc


def _request(method: str, url: str, payload: dict | None = None, timeout: float = 30.0) -> tuple[int, Any]:
    return _send_request(method, url, payload, timeout)


_DEFAULT_REQUEST = _request


def _request_headers(method: str, url: str, headers: dict[str, str] | None = None,
                     payload: dict | None = None, timeout: float = 30.0) -> tuple[int, Any]:
    if not headers or _request is not _DEFAULT_REQUEST:
        return _request(method, url, payload, timeout)
    return _send_request(method, url, payload, timeout, headers=headers)


def is_configured() -> bool:
    """Whether an explicit viewer API endpoint is configured via environment variables."""
    return bool(os.getenv("VIEWER_TD_URL") or os.getenv("VIEWER_TD_PORT"))


def _detail(body: Any) -> str:
    if isinstance(body, dict):
        detail = body.get("detail", body)
        if isinstance(detail, dict):
            return str(detail.get("message") or detail)
        if isinstance(detail, list) and detail:
            return str(detail[0].get("msg", detail[0]) if isinstance(detail[0], dict)
                       else detail[0])
        return str(detail)
    return str(body)


def is_healthy(timeout: float = 3.0) -> bool:
    try:
        status, _ = _request("GET", _join(api_base(), "health"), timeout=timeout)
    except ViewerError:
        return False
    return status == 200


def get_dataset(slug: str) -> dict | None:
    """The dataset record, or None when the viewer has never seen this slug."""
    status, body = _request("GET", _join(api_base(), _API, "datasets", slug), timeout=15.0)
    if status == 404:
        return None
    if status != 200:
        raise ViewerError(f"读取数据集失败（{status}）：{_detail(body)}",
                          code="VIEWER_ERROR", retryable=status >= 500)
    return body if isinstance(body, dict) else None


def list_datasets() -> list[dict]:
    status, body = _request("GET", _join(api_base(), _API, "datasets"), timeout=20.0)
    if status != 200:
        raise ViewerError(f"列出数据集失败（{status}）：{_detail(body)}",
                          code="VIEWER_ERROR", retryable=status >= 500)
    return list(body) if isinstance(body, list) else []


def capability_report(slug: str) -> dict:
    """The viewer's own answer to "what can be looked at in this dataset"."""
    status, body = _request(
        "GET", _join(api_base(), _API, "datasets", slug, "capability-report"),
        timeout=20.0)
    if status != 200 or not isinstance(body, dict):
        raise ViewerError(f"读取能力报告失败（{status}）：{_detail(body)}",
                          code="VIEWER_ERROR", retryable=status >= 500)
    return body


# ── Slugs, URLs, views ───────────────────────────────────────────────────────

def slug_for_node(node_id: str) -> str:
    """A deterministic slug for a node, so re-opening it reuses the import.

    Deterministic is the whole point: the same node always maps to the same
    dataset, which is what makes ``prepare`` idempotent and what keeps the
    viewer's fingerprint duplicate-guard from rejecting the second attempt.
    """
    cleaned = re.sub(r"[^a-z0-9]+", "-", str(node_id).lower()).strip("-")
    return f"node-{cleaned}"[:_SLUG_MAX] if cleaned else "node-unnamed"


def slug_for_path(path: str) -> str:
    """A deterministic slug for a bare directory (the ``path=`` escape hatch)."""
    digest = hashlib.sha1(str(Path(path)).encode()).hexdigest()[:12]
    stem = re.sub(r"[^a-z0-9]+", "-", Path(path).name.lower()).strip("-")
    return f"{stem}-{digest}"[:_SLUG_MAX] if stem else f"path-{digest}"


def dataset_url(slug: str) -> str:
    return _join(public_base(), "datasets", slug)


def default_cutoff(dataset: dict | None) -> str | None:
    """The cutoff a top-down deep link should use: the dataset's first one.

    The viewer's URLs carry the cutoff *kind* (``prsm`` / ``proteoform``), not
    its synthetic id — ``front/src/api/client.ts`` builds
    ``/datasets/{slug}/cutoffs/{kind}/…`` out of the same value.
    """
    for cutoff in (dataset or {}).get("cutoffs") or []:
        kind = cutoff.get("kind")
        if kind:
            return str(kind)
    return None


def _fill_route(route: str, slug: str, cutoff: str | None,
                entity_id: str | None) -> str | None:
    """Turn a catalog route template into a path, or None if it can't be."""
    path = route.replace("{slug}", slug)
    if "{cutoff}" in path:
        if not cutoff:
            return None
        path = path.replace("{cutoff}", cutoff)
    entity_slot = re.search(r"\{[a-z_]*id\}", path)
    if entity_slot:
        if not entity_id:
            return None
        path = path.replace(entity_slot.group(0), str(entity_id))
    elif entity_id:
        path = f"{path.rstrip('/')}/{entity_id}"
    return path


def views_for(report: dict, slug: str, cutoff: str | None) -> list[dict]:
    """The views a browser can actually open, as ``{id, title, url}``.

    DISABLED views are dropped rather than reported: the model's job is to say
    what the user can look at, and a list of absences reads as a fault report.
    """
    out: list[dict] = []
    for view in report.get("views") or []:
        if view.get("availability") not in ("AVAILABLE", "PARTIAL"):
            continue
        path = _fill_route(str(view.get("route") or ""), slug, cutoff, None)
        if path is None:
            continue
        out.append({
            "id": view.get("view_id"),
            "title": view.get("title"),
            "url": _join(public_base(), path),
            **({"partial": True} if view.get("availability") == "PARTIAL" else {}),
        })
    return out


def deep_link(slug: str, view: str | None = None, entity_id: str | None = None,
              cutoff: str | None = None) -> str:
    """A link into one view of one dataset (optionally one entity in it)."""
    if not view:
        return dataset_url(slug)
    dataset = get_dataset(slug)
    if dataset is None:
        raise ViewerError(f"这份数据还没有导入可视化服务（{slug}）",
                          code="DATASET_NOT_FOUND", retryable=False)
    cutoff = cutoff or default_cutoff(dataset)
    report = capability_report(slug)
    by_id = {v.get("view_id"): v for v in report.get("views") or []}
    wanted = _VIEW_ALIASES.get(view, (view,))
    for view_id in wanted:
        spec = by_id.get(view_id)
        if spec is None or spec.get("availability") not in ("AVAILABLE", "PARTIAL"):
            continue
        path = _fill_route(str(spec.get("route") or ""), slug, cutoff, entity_id)
        if path is not None:
            return _join(public_base(), path)
    available = sorted(
        v.get("view_id") for v in report.get("views") or []
        if v.get("availability") in ("AVAILABLE", "PARTIAL")
    )
    raise ViewerError(
        f"这份数据没有 {view!r} 这个视图；它有的是：{', '.join(available) or '（无）'}",
        code="VIEW_NOT_AVAILABLE", retryable=False,
    )


# ── Which top-down entity a link opens ───────────────────────────────────────
#
# Top-down search writes a "Prsm ID" column into both its prsm and proteoform tables but
# numbers the rows independently: in a real run Prsm ID 279 is scan 4826 in
# ``*_prsm.tsv`` and scan 4828 in ``*_proteoform.tsv``. The viewer imports
# prsm.xml, so its PrSM ids follow the prsm table; its proteoform pages are
# keyed by the viewer's own proteoform id, which is not the table's "Proteoform
# ID" either. A link built from the wrong column opens a real, *different* row
# and nothing in the URL says so — so an entity link is checked against the
# viewer first, and carries a summary the model can compare with its own words.

_ENTITY_VIEWS = {"prsms": "prsms", "td.prsms": "prsms",
                 "proteoforms": "proteoforms", "td.proteoforms": "proteoforms"}
_LIST_PAGE_SIZE = 500          # the viewer's maximum page size
_SUMMARY_PRSMS_MAX = 20


def _entity_collection(view: str | None, dataset: dict) -> str | None:
    """``"prsms"`` / ``"proteoforms"`` when *view* opens a top-down entity."""
    if view == "matches" and dataset.get("analysis_mode") == "TOP_DOWN":
        return "prsms"             # the alias resolves to td.prsms there
    return _ENTITY_VIEWS.get(view or "")


def _scans(value: Any) -> list[str]:
    return [s for s in re.split(r"[,\s]+", str(value or "")) if s]


def _mass(value: Any) -> float | None:
    """A mass, or None — the viewer stores "unknown" as 0."""
    try:
        return float(value) or None
    except (TypeError, ValueError):
        return None


def _get_entity(slug: str, cutoff: str, collection: str, entity_id: str) -> dict | None:
    """One PrSM / proteoform detail record, or None when the id is not there."""
    if not re.fullmatch(r"\d+", entity_id):
        return None
    status, body = _request(
        "GET", _join(api_base(), _API, "datasets", slug, "cutoffs", cutoff,
                     collection, entity_id), timeout=20.0)
    if status in (404, 422):
        return None
    if status != 200 or not isinstance(body, dict):
        raise ViewerError(f"读取 {collection} 详情失败（{status}）：{_detail(body)}",
                          code="VIEWER_ERROR", retryable=status >= 500)
    return body


def _prsm_summary(detail: dict) -> dict:
    annotated = detail.get("annotated_protein") or {}
    shifts = str(annotated.get("unexpected_shift_number", ""))
    return {
        "prsm_id": detail.get("prsm_id"),
        "scan": ",".join(_scans(detail.get("ms2_scans"))) or None,
        "protein_accession": annotated.get("sequence_name") or None,
        "proteoform_mass": (_mass(detail.get("proteoform_mass"))
                            or _mass(annotated.get("proteoform_mass"))),
        "e_value": detail.get("e_value"),
        "mass_shift_count": int(shifts) if shifts.isdigit() else None,
    }


def _proteoform_summary(detail: dict) -> dict:
    prsms = detail.get("prsms") or []
    return {
        "proteoform_id": detail.get("id"),
        "protein_accession": detail.get("sequence_name") or None,
        "proteoform_mass": _mass(detail.get("proteoform_mass")),
        "prsm_count": len(prsms),
        "prsms": [{"prsm_id": p.get("prsm_id"),
                   "scan": ",".join(_scans(p.get("ms2_scans"))) or None,
                   "e_value": p.get("e_value")}
                  for p in prsms[:_SUMMARY_PRSMS_MAX]],
    }


def prsm_ids_for_scan(slug: str, cutoff: str, scan: str) -> list[int]:
    """Every PrSM id whose MS2 scans include *scan*.

    The viewer's PrSM list has no scan filter, so this pages through it (500
    rows a page, a fraction of a second each on a real dataset).
    """
    out: list[int] = []
    page = 1
    while True:
        query = urllib.parse.urlencode({"page": page, "page_size": _LIST_PAGE_SIZE,
                                        "sort": "prsm_id", "order": "asc"})
        url = _join(api_base(), _API, "datasets", slug, "cutoffs", cutoff, "prsms")
        status, body = _request("GET", f"{url}?{query}", timeout=60.0)
        if status != 200 or not isinstance(body, dict):
            raise ViewerError(f"读取 PrSM 列表失败（{status}）：{_detail(body)}",
                              code="VIEWER_ERROR", retryable=status >= 500)
        items = body.get("items") or []
        out.extend(int(i["prsm_id"]) for i in items if scan in _scans(i.get("ms2_scans")))
        if not items or page * _LIST_PAGE_SIZE >= int(body.get("total") or 0):
            return out
        page += 1


def check_entity(slug: str, view: str | None, entity_id: str | None = None,
                 scan: str | None = None, cutoff: str | None = None) -> dict:
    """Resolve and verify the top-down entity a deep link would open.

    Returns ``{"entity_id": …, "summary": …}`` for a PrSM / proteoform view, or
    ``{}`` when there is nothing to check. Raises instead of letting a link
    open the wrong row or an empty page: ``ENTITY_NOT_FOUND``,
    ``SCAN_MISMATCH`` and ``AMBIGUOUS_SCAN`` (with the candidates in ``data``).
    """
    entity_id = str(entity_id).strip() if entity_id is not None else None
    scan = str(scan).strip() if scan is not None else None
    if not entity_id and not scan:
        return {}
    dataset = get_dataset(slug)
    if dataset is None:
        raise ViewerError(f"这份数据还没有导入可视化服务（{slug}）",
                          code="DATASET_NOT_FOUND", retryable=False)
    collection = _entity_collection(view, dataset)
    cutoff = cutoff or default_cutoff(dataset)
    if collection is None or cutoff is None:
        if scan:
            raise ViewerError(f"scan 只能配合 {_role_labels.search_label()} 结果的 prsms / proteoforms 视图使用",
                              code="INVALID_ARGUMENT", retryable=False)
        return {}
    is_prsm = collection == "prsms"
    key = "prsm_id" if is_prsm else "proteoform_id"
    summarize_one = _prsm_summary if is_prsm else _proteoform_summary

    by_scan: list[dict] | None = None
    if scan:
        prsm_details = [d for d in (_get_entity(slug, cutoff, "prsms", str(i))
                                    for i in prsm_ids_for_scan(slug, cutoff, scan)) if d]
        if is_prsm:
            by_scan = [_prsm_summary(d) for d in prsm_details]
        else:
            # A scan names a PrSM; its proteoform page is the viewer's own id.
            pf_ids = list(dict.fromkeys(str(d.get("proteoform_id")) for d in prsm_details))
            by_scan = [_proteoform_summary(d) for d in
                       (_get_entity(slug, cutoff, "proteoforms", i) for i in pf_ids) if d]
        if not by_scan:
            raise ViewerError(f"scan {scan} 在这份数据里没有鉴定到的匹配",
                              code="ENTITY_NOT_FOUND", retryable=False)
    scan_ids = "、".join(str(c[key]) for c in by_scan or [])

    if not entity_id:
        if len(by_scan) > 1:
            raise ViewerError(
                f"scan {scan} 对应 {len(by_scan)} 条（编号 {scan_ids}），"
                f"对照 candidates 里的摘要选一条，用 entity_id 再 open",
                code="AMBIGUOUS_SCAN", retryable=False, data={"candidates": by_scan})
        return {"entity_id": str(by_scan[0][key]), "summary": by_scan[0]}

    detail = _get_entity(slug, cutoff, collection, entity_id)
    if detail is None:
        hint = ("PrSM 编号要取自 *_prsm.tsv 的 Prsm ID" if is_prsm else
                f"蛋白型页面用的是可视化服务自己的编号，不是 {_role_labels.search_label()} "
                "表里的 Proteoform ID；用 scan 定位")
        raise ViewerError(
            f"编号 {entity_id} 在这份数据的 {collection} 里不存在（{hint}）"
            + (f"；scan {scan} 对应的编号是 {scan_ids}" if scan else ""),
            code="ENTITY_NOT_FOUND", retryable=False, data={"candidates": by_scan} if by_scan else None)
    summary = summarize_one(detail)
    if by_scan is not None and str(summary[key]) not in {str(c[key]) for c in by_scan}:
        opened = (f"scan {summary['scan']} 的那条" if is_prsm else
                  f"含 scan {', '.join(str(p['scan']) for p in summary['prsms'])} 的蛋白型")
        raise ViewerError(
            f"编号 {entity_id} 打开的是 {opened}，不是 scan {scan}；"
            f"scan {scan} 对应的编号是 {scan_ids}",
            code="SCAN_MISMATCH", retryable=False,
            data={"summary": summary, "candidates": by_scan})
    return {"entity_id": entity_id, "summary": summary}


# ── Import ───────────────────────────────────────────────────────────────────

def _enqueue(source_path: str, slug: str, name: str,
             import_type: str | None) -> tuple[bool, str]:
    """Ask for one import. Returns ``(accepted, job_id or reason)``.

    A refusal here is cheap and leaves nothing behind: the viewer resolves the
    ingest root and validates the selected type *before* it creates the job.
    """
    payload: dict[str, Any] = {"source_path": source_path, "slug": slug, "name": name}
    if import_type:
        payload["import_type"] = import_type
    status, body = _request("POST", _join(api_base(), _API, "imports"), payload,
                            timeout=120.0)
    if status in (200, 201, 202) and isinstance(body, dict) and body.get("job_id"):
        return True, str(body["job_id"])
    if status >= 500:
        raise ViewerError(f"可视化服务导入失败（{status}）：{_detail(body)}",
                          code="VIEWER_ERROR", retryable=True)
    return False, _detail(body)


def _await_job(job_id: str, timeout_s: float) -> dict:
    deadline = time.monotonic() + timeout_s
    last: dict = {}
    while time.monotonic() < deadline:
        status, body = _request(
            "GET", _join(api_base(), _API, "imports", job_id), timeout=20.0)
        if status != 200 or not isinstance(body, dict):
            raise ViewerError(f"查询导入进度失败（{status}）：{_detail(body)}",
                              code="VIEWER_ERROR", retryable=status >= 500)
        last = body
        if body.get("status") == "success":
            return body
        if body.get("status") == "failed":
            error = body.get("error") or body.get("message") or "导入失败"
            # The viewer checks its configured import root in the background job.
            if isinstance(error, str) and re.fullmatch(
                r"""(['"]).+\1 is not in the subpath of (['"]).+\2"""
                r"(?: OR one path is relative and the other is absolute\.)?", error,
            ):
                raise ViewerError(
                    "这份结果位于当前可视化服务允许的目录之外，无法导入；"
                    "请使用表格查看，或核对应用的项目目录设置。",
                    code="IMPORT_PATH_OUTSIDE_ROOT", retryable=False)
            raise ViewerError(error, code="IMPORT_FAILED", retryable=False)
        time.sleep(_POLL_INTERVAL_S)
    raise ViewerError(
        f"导入超时（{timeout_s:.0f} 秒后仍在 {last.get('stage') or '进行中'}）",
        code="IMPORT_TIMEOUT", retryable=True)


def _twin_slug(message: str) -> str | None:
    """The slug the viewer names when it refuses a fingerprint duplicate."""
    match = re.search(r"slug=([A-Za-z0-9._-]+)", message)
    return match.group(1) if match else None


def ensure_dataset(*, candidates: list[tuple[str, str | None]], slug: str, name: str,
                   timeout_s: float = _IMPORT_TIMEOUT_S) -> dict:
    """Idempotently make *slug* exist in the viewer; return its dataset record.

    ``candidates`` are ``(source_path, import_type)`` pairs tried in order —
    see the meta.yml ``viewer.imports``. An already-imported slug short-circuits: that is what
    makes calling ``prepare`` twice free.
    """
    existing = get_dataset(slug)
    if existing is not None:
        return existing

    refusals: list[str] = []
    for source_path, import_type in candidates:
        accepted, detail = _enqueue(source_path, slug, name, import_type)
        if not accepted:
            refusals.append(f"{Path(source_path).name}"
                            f"{f'/{import_type}' if import_type else ''}：{detail}")
            continue
        try:
            _await_job(detail, timeout_s)
        except ViewerError as exc:
            twin = _twin_slug(str(exc))
            if twin is None:
                raise
            # Byte-identical data already imported under another slug: the
            # viewer refuses the duplicate by metadata fingerprint. The data is
            # viewable — reuse that dataset rather than failing, and rather than
            # deleting someone else's.
            dataset = get_dataset(twin)
            if dataset is None:
                raise
            return dataset
        dataset = get_dataset(slug)
        if dataset is None:
            raise ViewerError("导入报告成功，但数据集查不到", code="VIEWER_ERROR")
        return dataset

    raise ViewerError(
        "可视化服务无法读取这份结果：" + "；".join(refusals),
        code="UNSUPPORTED_LAYOUT", retryable=False,
    )


# ── Node → import plan ───────────────────────────────────────────────────────

def node_candidates(node: Any) -> list[tuple[str, str | None]]:
    """The ``(source_path, import_type)`` pairs to try for *node*.

    Empty when the node's tool has no interactive view — the caller answers
    with ``no_view_hint`` instead of sending a request that would fail.
    """
    output_dir = getattr(node, "output_dir", None)
    imports = viewer_of(getattr(node, "tool", None)).imports
    if not output_dir or not imports:
        return []
    own = Path(output_dir)
    parent = own.parent
    seen: set[tuple[str, str | None]] = set()
    out: list[tuple[str, str | None]] = []
    for where, import_type in imports:
        # A step that ran alone has no sibling steps to borrow spectra from;
        # its parent is the workspace's job tree, which is not a dataset.
        if where == "parent" and not getattr(node, "job_group_id", None):
            continue
        path = str(parent if where == "parent" else own)
        key = (path, import_type)
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


#: The one place a declared import type may be widened: top-down search output is either
#: the HTML tree or the native XML/msalign pair, and which one a directory holds
#: is not something the caller can be asked to know. Nothing else is widened —
#: **never** fall back to "let the viewer decide" on a caller-supplied path —
#: pointing at a search directory could auto-detect an mzML inside it and import
#: it as spectra-only, returning a link without identifications.
#: BU_DIA_NN reads all_report.parquet; DIA 1.8 writes report.tsv only.
_UNSUPPORTED_IMPORT_TYPES = frozenset({"BU_DIA_NN"})
_TOPPIC_PAIR = ("TD_TOPPIC_HTML", "TD_TOPPIC_NATIVE")


def path_candidates(path: str, import_type: str) -> list[tuple[str, str | None]]:
    """The ``(source_path, import_type)`` pairs to try for a bare directory.

    Empty for an import type the viewer cannot read from what the tools write
    (``_UNSUPPORTED_IMPORT_TYPES``); the node path refuses those tools the same way."""
    if import_type in _UNSUPPORTED_IMPORT_TYPES:
        return []
    out: list[tuple[str, str | None]] = [(path, import_type)]
    if import_type in _TOPPIC_PAIR:
        other = next(t for t in _TOPPIC_PAIR if t != import_type)
        out.append((path, other))
    return out


def no_view_hint(node: Any) -> str:
    """What to tell the user when this node's products have no viewer."""
    return viewer_of(getattr(node, "tool", None)).no_view_hint or _NO_VIEW_DEFAULT


def viewer_of(tool: Any) -> Any:
    """The tool's declared ``viewer`` section (an empty one for a tool that declares none)."""
    from topdown_agent.service.packs.fields import Viewer
    from topdown_agent.service.specs import TOOL_SPECS
    return getattr(TOOL_SPECS.get(str(tool)), "viewer", None) or Viewer()


def dataset_name_for(node: Any) -> str:
    tool = getattr(node, "tool", None) or "结果"
    node_id = str(getattr(node, "node_id", "") or "")
    return f"{tool} {node_id[:8]}" if node_id else str(tool)


def summarize(slug: str, dataset: dict, report: dict) -> dict:
    """The shape both the tool and the endpoint return."""
    cutoff = default_cutoff(dataset)
    counts: dict[str, int] = {}
    for c in dataset.get("cutoffs") or []:
        for key, label in (("protein_count", "proteins"),
                           ("proteoform_count", "proteoforms"),
                           ("prsm_count", "prsms")):
            if c.get(key):
                counts[label] = max(counts.get(label, 0), int(c[key]))
    bu_runs = dataset.get("bu_runs")
    if isinstance(bu_runs, list) and bu_runs:
        counts["runs"] = len(bu_runs)
        for run in bu_runs:
            if not isinstance(run, dict):
                continue
            for key, label in (("protein_count", "proteins"),
                               ("peptide_count", "peptides"),
                               ("psm_count", "matches"),
                               ("match_count", "matches")):
                val = run.get(key)
                if isinstance(val, int) and val > 0:
                    counts[label] = counts.get(label, 0) + val
    runs = dataset.get("runs")
    if isinstance(runs, list) and runs and "runs" not in counts:
        counts["runs"] = len(runs)
    extra = dataset.get("extra_metadata")
    if isinstance(extra, dict):
        for key, label in (("protein_count", "proteins"),
                           ("peptide_count", "peptides"),
                           ("psm_count", "matches"),
                           ("match_count", "matches"),
                           ("spectrum_count", "spectra")):
            val = extra.get(key)
            if isinstance(val, int) and val > 0 and label not in counts:
                counts[label] = val
    return {
        "slug": slug,
        "url": dataset_url(slug),
        "name": dataset.get("name"),
        "analysis_mode": dataset.get("analysis_mode"),
        "source_software": dataset.get("source_software"),
        "cutoff": cutoff,
        "counts": counts,
        "views": views_for(report, slug, cutoff),
    }


def prepare(*, candidates: list[tuple[str, str | None]], slug: str, name: str,
            timeout_s: float = _IMPORT_TIMEOUT_S) -> dict:
    """Import (or reuse) a dataset and describe it. The shared entry point.

    The slug that comes back is not always the one asked for: the viewer
    refuses data it has already imported under a different slug, and reusing
    that dataset is the right answer (see ``ensure_dataset``).
    """
    dataset = ensure_dataset(candidates=candidates, slug=slug, name=name,
                             timeout_s=timeout_s)
    actual = str(dataset.get("slug") or slug)
    return summarize(actual, dataset, capability_report(actual))


def thread_datasets(
    thread_id: str,
    run_dirs: Sequence[str | os.PathLike[str]] | None = None,
) -> list[dict]:
    """Datasets on the viewer whose ``source_path`` lies under one of ``run_dirs``.

    Callers resolve the conversation's run directories from DB so threads sharing
    a workspace never see each other's datasets. Newest first (the viewer lists
    oldest first); empty if ``thread_id`` or ``run_dirs`` is empty.
    """
    if not thread_id or not run_dirs:
        return []
    roots = [Path(d) for d in run_dirs if d]
    if not roots:
        return []

    def _matches_thread(src: str) -> bool:
        if not src:
            return False
        src_path = Path(src)
        return any(path_bounds.is_within(root, src_path) for root in roots)

    out = [
        {"slug": d.get("slug"), "name": d.get("name"),
         "url": dataset_url(str(d.get("slug"))),
         "analysis_mode": d.get("analysis_mode"),
         "source_path": d.get("source_path")}
        for d in list_datasets()
        if _matches_thread(str(d.get("source_path") or ""))
    ]
    return list(reversed(out))


# ── Hub, Saved Import Recipes & Agent Format Adaptation (cjb1) ───────────────

_RECIPE_CACHE_TTL_S = 5.0
_RECIPE_PROBE_CACHE: dict[str, tuple[float, bool, list[dict]]] = {}
_RECIPE_CACHE_LOCK = threading.Lock()
_RECIPE_REQUESTS = itertools.count()
_RECIPE_CACHE_ORDER: dict[str, int] = {}


def _start_recipe_probe() -> tuple[float, int]:
    with _RECIPE_CACHE_LOCK:
        return time.monotonic(), next(_RECIPE_REQUESTS)


def _save_recipe_probe(api: str, started: float, order: int, enabled: bool, recipes: list[dict]) -> None:
    with _RECIPE_CACHE_LOCK:
        current = _RECIPE_PROBE_CACHE.get(api)
        if current is None or order > _RECIPE_CACHE_ORDER.get(api, -1):
            _RECIPE_PROBE_CACHE[api] = (started, enabled, recipes)
            _RECIPE_CACHE_ORDER[api] = order

#: Non-registered family aliases; registered suites/companions are derived dynamically.
_STATIC_FAMILY_ALIASES: dict[str, tuple[str, ...]] = {
    "pfind": ("pfind",),
}

def _suite_family_aliases() -> dict[str, tuple[str, ...]]:
    return _role_labels.suite_family_aliases(_STATIC_FAMILY_ALIASES)


_SPECTRA_TOOLS = frozenset({"thermorawfileparser"})   # a converter no meta.yml declares


def _norm_token(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text or "").lower())


def _response_version(value: Any, default: int = 0) -> int:
    try:
        return int(value or default)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ViewerError("可视化服务返回了无效版本 / Invalid viewer response version",
                          code="VIEWER_ERROR", retryable=True) from exc


def _is_path_outside_root_error(body: Any) -> bool:
    if isinstance(body, dict):
        detail = body.get("detail", body)
        if isinstance(detail, dict):
            code = str(detail.get("code") or "")
            if code in {
                "SOURCE_OUTSIDE_ALLOWED_ROOT",
                "SOURCE_OUTSIDE_SESSION_SCOPE",
                "SOURCE_SYMLINK_FORBIDDEN",
            }:
                return True
    text = _detail(body)
    return (
        "is not in the subpath of" in text
        or "outside allowed" in text.lower()
        or "outside session scope" in text.lower()
    )


def list_import_recipes(timeout: float = 10.0) -> list[dict]:
    """Saved deterministic import recipes from ``GET /api/v1/import-recipes``."""
    status, body = _request("GET", _join(api_base(), _API, "import-recipes"), timeout=timeout)
    if status in (403, 404, 405, 501):
        return []
    if status != 200 or not isinstance(body, list):
        raise ViewerError(f"读取已保存适配配方失败（{status}）：{_detail(body)}",
                          code="VIEWER_ERROR", retryable=status >= 500)
    return [r for r in body if isinstance(r, dict)]


def viewer_hub_info(timeout: float = 2.0) -> dict:
    """Capabilities & browser entry URLs for the top-right Visualization Hub button."""
    try:
        pub = public_base()
        api = api_base()
    except ViewerError as exc:
        return {
            "available": False,
            "reason": str(exc),
            "agent_import_enabled": False,
            "recipe_count": 0,
        }
    datasets_url = _join(pub, "datasets")
    agent_cases_url = _join(pub, "agent-import-cases")
    if not is_healthy(timeout=timeout):
        return {
            "available": False,
            "base_url": pub,
            "datasets_url": datasets_url,
            "agent_cases_url": agent_cases_url,
            "agent_import_enabled": False,
            "recipe_count": 0,
        }
    agent_import_enabled = False
    recipes: list[dict] = []
    started, order = _start_recipe_probe()
    try:
        status, body = _request("GET", _join(api, _API, "import-recipes"), timeout=timeout)
        if status == 200 and isinstance(body, list):
            agent_import_enabled = True
            recipes = [r for r in body if isinstance(r, dict)]
            _save_recipe_probe(api, started, order, True, recipes)
        elif status in (403, 404, 405, 501):
            _save_recipe_probe(api, started, order, False, [])
    except ViewerError:
        pass
    return {
        "available": True,
        "base_url": pub,
        "datasets_url": datasets_url,
        "agent_cases_url": agent_cases_url,
        "agent_import_enabled": agent_import_enabled,
        "recipe_count": len(recipes),
    }


def _declared_aliases() -> dict[str, tuple[str, ...]]:
    from topdown_agent.service.specs import TOOL_SPECS
    return {name: spec.viewer.recipe_aliases for name, spec in TOOL_SPECS.items()
            if spec.viewer is not None and spec.viewer.recipe_aliases}


def matching_import_recipes(tool_or_name: str | None, recipes: list[dict]) -> list[dict]:
    """Return matching recipe identities, keeping only the latest version of each."""
    raw = str(tool_or_name or "").strip().lower()
    if not raw:
        return []
    exact_norm = _norm_token(raw)
    if not exact_norm:
        return []

    candidate_norms: list[str] = [exact_norm]
    base_prefix = raw.split("-", 1)[0].split("_", 1)[0]
    families = {**_suite_family_aliases(), **_declared_aliases()}
    for key, aliases in families.items():
        if raw == key or raw.startswith(f"{key}-") or base_prefix == key:
            for norm_alias in (_norm_token(alias) for alias in aliases):
                if norm_alias and norm_alias not in candidate_norms:
                    candidate_norms.append(norm_alias)

    matches: dict[str, dict] = {}
    for recipe in recipes:
        recipe_id = str(recipe.get("recipe_id") or "")
        name = _norm_token(str(recipe.get("name") or ""))
        rid = _norm_token(recipe_id)
        if not recipe_id or not any(tok == rid or tok == name or (len(tok) >= 4 and tok in name)
                                    for tok in candidate_norms):
            continue
        version = _response_version(recipe.get("version"))
        previous = matches.get(recipe_id)
        if previous is None or version > _response_version(previous.get("version")):
            matches[recipe_id] = recipe
    return list(matches.values())


def match_import_recipe(
    tool_or_name: str | None,
    recipes: list[dict] | None = None,
    *,
    recipe_id: str | None = None,
) -> dict | None:
    """Look up an id or an unambiguous matching recipe; callers decide whether to auto-use it."""
    items = list_import_recipes() if recipes is None else recipes
    if recipe_id:
        matches = [r for r in items if str(r.get("recipe_id") or "") == recipe_id]
        return max(matches, key=lambda r: _response_version(r.get("version"))) if matches else None
    raw = str(tool_or_name or "").strip().casefold()
    exact = [r for r in items if raw and raw in {
        str(r.get("recipe_id") or "").strip().casefold(),
        str(r.get("name") or "").strip().casefold(),
    }]
    ids = {str(r.get("recipe_id") or "") for r in exact}
    if len(ids) == 1 and "" not in ids:
        return max(exact, key=lambda r: _response_version(r.get("version")))
    choices = matching_import_recipes(tool_or_name, items)
    return choices[0] if len(choices) == 1 else None


def recipe_candidates_for_node(node: Any) -> list[dict]:
    try:
        api = api_base()
    except ViewerError:
        return []
    with _RECIPE_CACHE_LOCK:
        cached = _RECIPE_PROBE_CACHE.get(api)
    if not cached or not cached[1]:
        return []
    return matching_import_recipes(getattr(node, "tool", None), cached[2])


def probe_node_recipe_and_adapt(node: Any) -> tuple[dict | None, bool]:
    """Fast cached probe returning ``(matched_recipe, adapt_available)`` for *node*.

    Makes zero network requests when ``VIEWER_TD_URL`` is unset so offline unit
    tests remain completely synchronous and network-free.
    """
    if node is None or not getattr(node, "output_dir", None) or not is_configured():
        return None, False
    try:
        api = api_base()
        public_base()
    except ViewerError:
        return None, False

    now = time.monotonic()
    with _RECIPE_CACHE_LOCK:
        cached = _RECIPE_PROBE_CACHE.get(api)
    if cached is not None and (now - cached[0]) < _RECIPE_CACHE_TTL_S:
        enabled, recipes = cached[1], cached[2]
    else:
        started, order = _start_recipe_probe()
        try:
            status, body = _request("GET", _join(api, _API, "import-recipes"), timeout=1.5)
        except ViewerError:
            _save_recipe_probe(api, started, order, False, [])
            return None, False
        if status == 200 and isinstance(body, list):
            enabled = True
            recipes = [r for r in body if isinstance(r, dict)]
        else:
            enabled = False
            recipes = []
        _save_recipe_probe(api, started, order, enabled, recipes)

    if not enabled:
        return None, False
    tool = str(getattr(node, "tool", "") or "")
    matched = match_import_recipe(tool, recipes=recipes)
    exact = tool.strip().casefold()
    if matched is not None and exact not in {
        str(matched.get("recipe_id") or "").strip().casefold(),
        str(matched.get("name") or "").strip().casefold(),
    }:
        matched = None
    choices = matching_import_recipes(tool, recipes)
    adapt_ok = matched is None and not choices and viewer_of(tool).adaptable
    return matched, adapt_ok


def prepare_with_recipe(
    *,
    recipe: dict,
    source_path: str,
    name: str | None = None,
    timeout_s: float = _IMPORT_TIMEOUT_S,
) -> dict:
    """Import *source_path* deterministically using a saved import recipe (zero LLM calls)."""
    recipe_id = str(recipe.get("recipe_id") or "").strip()
    if not recipe_id:
        raise ViewerError("适配配方缺少 recipe_id", code="INVALID_ARGUMENT", retryable=False)
    version = _response_version(recipe.get("version"), 1)
    encoded_id = urllib.parse.quote(recipe_id, safe="")
    status, body = _request(
        "POST", _join(api_base(), _API, "import-recipes", encoded_id, "from-path"),
        {"source_path": source_path, "version": version}, timeout=120.0,
    )
    if status not in (200, 201, 202) or not isinstance(body, dict) or not body.get("case_id"):
        if _is_path_outside_root_error(body):
            raise ViewerError(
                "这份结果位于当前可视化服务允许的目录之外，无法导入；请使用表格查看，或核对应用的项目目录设置。",
                code="IMPORT_PATH_OUTSIDE_ROOT", retryable=False,
            )
        raise ViewerError(
            f"执行适配配方 {recipe_id!r} 失败（{status}）：{_detail(body)}",
            code="IMPORT_FAILED" if status < 500 else "VIEWER_ERROR", retryable=status >= 500,
        )

    case_id = str(body["case_id"])
    deadline = time.monotonic() + timeout_s
    actual_slug = ""
    last_state = str(body.get("status") or "CREATED")
    while time.monotonic() < deadline:
        c_status, case = _request("GET", _case_api(case_id), timeout=20.0)
        if c_status != 200 or not isinstance(case, dict):
            raise ViewerError(
                f"查询配方导入状态失败（{c_status}）：{_detail(case)}", code="VIEWER_ERROR", retryable=c_status >= 500,
            )
        state = str(case.get("status") or "").upper()
        last_state = state or last_state
        if state == "SUCCESS":
            actual_slug = str(case.get("dataset_slug") or "")
            break
        if state == "READY_FOR_REVIEW":
            a_status, approved = _request_headers(
                "POST", _case_api(case_id, "review", "approve"),
                {"If-Match": str(case.get("version") or 1)}, payload=None, timeout=60.0,
            )
            if a_status != 200 or not isinstance(approved, dict):
                raise ViewerError(
                    f"发布已保存配方导入结果失败（{a_status}）：{_detail(approved)}",
                    code="IMPORT_FAILED" if a_status < 500 else "VIEWER_ERROR", retryable=a_status >= 500,
                )
            actual_slug = str(approved.get("dataset_slug") or "")
            break
        if state in {"FAILED", "REJECTED", "STOPPED", "CANCELLED", "WAITING_USER", "WAITING_AUTHORIZATION"}:
            failure = case.get("failure_summary") or case.get("authorization_wait_reason") or _detail(case)
            raise ViewerError(
                f"已保存配方 {recipe_id!r} 未能完成导入（{state}）：{failure}", code="IMPORT_FAILED", retryable=False,
            )
        time.sleep(_POLL_INTERVAL_S)

    if not actual_slug:
        raise ViewerError(f"配方导入超时（{timeout_s:.0f} 秒后状态为 {last_state}）", code="IMPORT_TIMEOUT", retryable=True)
    dataset = get_dataset(actual_slug)
    if dataset is None:
        raise ViewerError("配方导入已完成，但数据集记录未找到", code="VIEWER_ERROR")
    summary = summarize(actual_slug, dataset, capability_report(actual_slug))
    return {**summary, "via_recipe": {"recipe_id": recipe_id, "name": recipe.get("name") or name, "version": version}}


def infer_adaptation_data_type(tool_name: str | None) -> str:
    """Default ``data_type`` hint for ``POST /api/v1/agent-import-cases/from-path``."""
    raw = str(tool_name or "").strip().lower()
    if not raw:
        return "AUTO"
    from topdown_agent.service.specs import TOOL_SPECS
    spec = TOOL_SPECS.get(raw)
    if spec is not None and "format_converter" in spec.capabilities or raw in _SPECTRA_TOOLS:
        return "SPECTRA_ONLY"
    if spec is not None and "top-down" in spec.family:
        return "TOP_DOWN"
    return "BOTTOM_UP"


def normalize_adaptation_data_type(data_type: str) -> str:
    clean = str(data_type).strip().upper()
    if clean not in {"AUTO", "TOP_DOWN", "BOTTOM_UP", "SPECTRA_ONLY"}:
        raise ValueError("无效的数据类型 / Invalid data_type: " + repr(data_type))
    return clean


def start_format_adaptation(*, source_path: str, format_name: str, data_type: str = "AUTO",
                            format_details: str | None = None) -> dict:
    """Create an Agent Import Case on the viewer and return its workspace URL."""
    clean_name = str(format_name or "").strip() or "custom-proteomics-output"
    clean_type = normalize_adaptation_data_type(data_type)
    payload: dict[str, Any] = {
        "source_path": source_path,
        "data_type": clean_type,
        "format_name": clean_name[:120],
        "format_details": format_details.strip() if isinstance(format_details, str) and format_details.strip() else None,
        "delivery_policy": "manual",
    }
    status, body = _request("POST", _join(api_base(), _API, "agent-import-cases", "from-path"), payload, timeout=60.0)
    if status in (200, 201) and isinstance(body, dict) and body.get("case_id"):
        case_id = str(body["case_id"])
        pub = public_base()
        return {
            "case_id": case_id,
            "status": str(body.get("status") or "CREATED"),
            "version": _response_version(body.get("version"), 1),
            "format_name": clean_name[:120],
            "data_type": clean_type,
            "url": _join(pub, "agent-import-cases", urllib.parse.quote(case_id, safe="")),
        }
    if status in (403, 404) and not _is_path_outside_root_error(body):
        raise ViewerError("当前可视化服务未开启自动格式适配功能。", code="AGENT_IMPORT_DISABLED", retryable=False)
    if _is_path_outside_root_error(body):
        raise ViewerError(
            "这份结果位于当前可视化服务允许的目录之外，无法发起格式适配；请核对应用的项目目录设置，或在可视化中心手动上传目录。",
            code="IMPORT_PATH_OUTSIDE_ROOT", retryable=False,
        )
    raise ViewerError(
        f"创建格式适配工单失败（{status}）：{_detail(body)}",
        code="ADAPTATION_FAILED" if status < 500 else "VIEWER_ERROR", retryable=status >= 500,
    )


_CASE_SETTLED = frozenset({"SUCCESS", "FAILED", "STOPPED", "NEEDS_USER", "READY_FOR_REVIEW", "WAITING_AUTHORIZATION"})


def _clean_case_id(case_id: str | None) -> str:
    clean = str(case_id or "").strip()
    if not clean:
        raise ViewerError("工单号不能为空 / case_id must not be empty", code="INVALID_ARGUMENT", retryable=False)
    return clean


def _case_api(case_id: str, *parts: str) -> str:
    return _join(api_base(), _API, "agent-import-cases", urllib.parse.quote(case_id, safe=""), *parts)


def _get_case(case_id: str) -> dict:
    status, case = _request("GET", _case_api(case_id), timeout=20.0)
    if status == 404:
        raise ViewerError(f"没有这个格式适配工单 / No adaptation case {case_id!r}", code="NOT_FOUND", retryable=False)
    if status != 200 or not isinstance(case, dict):
        raise ViewerError(
            f"查询格式适配工单失败（{status}）：{_detail(case)}", code="VIEWER_ERROR", retryable=status >= 500,
        )
    return case


def _latest_case_question(case_id: str) -> str | None:
    m_status, messages = _request("GET", _case_api(case_id, "messages"), timeout=20.0)
    if m_status != 200 or not isinstance(messages, list):
        return None
    for message in reversed(messages):
        if not isinstance(message, dict):
            continue
        if str(message.get("sender_type") or "").upper() == "USER":
            break
        if text := str(message.get("content") or "").strip():
            return text
    return None


def adaptation_case_status(case_id: str) -> dict:
    """Return a format adaptation case's status, latest question, dataset link, or failure reason."""
    case_id = _clean_case_id(case_id)
    case = _get_case(case_id)
    state = str(case.get("status") or "").upper()
    pub = public_base()
    case_url = _join(pub, "agent-import-cases", urllib.parse.quote(case_id, safe=""))
    out: dict[str, Any] = {"case_id": case_id, "status": state, "url": case_url, "settled": state in _CASE_SETTLED}
    if state == "NEEDS_USER":
        out["question"] = _latest_case_question(case_id)
    elif state == "SUCCESS" and case.get("dataset_slug"):
        slug = str(case["dataset_slug"])
        out.update(dataset_slug=slug, dataset_url=_join(pub, "datasets", slug))
    elif state == "READY_FOR_REVIEW":
        out["review_url"] = case_url
    elif state in {"FAILED", "STOPPED", "WAITING_AUTHORIZATION"}:
        ver = case.get("verification") if isinstance(case.get("verification"), dict) else {}
        out["failure"] = ver.get("summary") or case.get("authorization_wait_reason") or None
    return out


def reply_to_adaptation_case(case_id: str, text: str) -> dict:
    """Pass the user's answer to a format adaptation case waiting in ``NEEDS_USER``."""
    case_id = _clean_case_id(case_id)
    clean = str(text or "").strip()
    if not clean:
        raise ViewerError("回答不能为空 / The answer is empty", code="INVALID_ARGUMENT", retryable=False)
    case = _get_case(case_id)
    state = str(case.get("status") or "").upper()
    if state != "NEEDS_USER":
        raise ViewerError(
            f"这个工单当前是 {state}，不在等待回答 / The case is {state}, not waiting for an answer",
            code="CASE_NOT_WAITING", retryable=False, data={"status": state},
        )
    idem = hashlib.sha256(f"{case_id}\0{case.get('version')}\0{clean}".encode()).hexdigest()
    headers = {"If-Match": str(_response_version(case.get("version"), 1)), "Idempotency-Key": idem}
    status, body = _request_headers(
        "POST", _case_api(case_id, "messages"), headers, payload={"content": clean[:4000]}, timeout=30.0,
    )
    if status == 409:
        raise ViewerError(
            "工单刚刚有了变化，请先查看状态 / The case changed meanwhile; check its status first",
            code="CASE_CHANGED", retryable=True,
        )
    if status != 200 or not isinstance(body, dict):
        raise ViewerError(f"提交回答失败（{status}）：{_detail(body)}", code="VIEWER_ERROR", retryable=status >= 500)
    return {"case_id": case_id, "status": str(body.get("status") or "ANALYZING").upper()}
