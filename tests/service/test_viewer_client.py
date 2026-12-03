"""The viewer REST client, against a stubbed viewer.

No viewer, no PostgreSQL, no network: ``_request`` is the single seam every
call goes through, so a fake router over it exercises the whole client — which
directory it offers, which slug it derives, which link it builds, and what it
does when the viewer says no.

The one thing deliberately NOT asserted is the viewer's own behaviour (what a
TopPIC tree resolves to, which views a dataset ends up with). That is the other
project's contract; asserting a guess about it here would pass forever and tell
us nothing. It is checked for real against a running viewer in the report's
evidence section.
"""
from __future__ import annotations

import urllib.parse
from pathlib import Path
from types import SimpleNamespace

import pytest

from topdown_agent.service import viewer_client as vc
from topdown_agent.workspace import layout


# ── Fake viewer ──────────────────────────────────────────────────────────────

class FakeViewer:
    """A router over ``_request``: (method, path-suffix) → (status, body)."""

    def __init__(self) -> None:
        self.datasets: dict[str, dict] = {}
        self.reports: dict[str, dict] = {}
        self.jobs: dict[str, dict] = {}
        self.calls: list[tuple[str, str, dict | None]] = []
        #: source_path → accept? When a path is absent every import is accepted.
        self.accepts: dict[str, bool] = {}
        self.job_seq = 0
        #: (slug, "prsms" | "proteoforms") → {id: detail record}
        self.entities: dict[tuple[str, str], dict[str, dict]] = {}

    def __call__(self, method, url, payload=None, timeout=30.0):
        path = url.split("/api/v1", 1)[-1] if "/api/v1" in url else url.rsplit("/", 1)[-1]
        self.calls.append((method, path, payload))
        if method == "GET" and path == "/health" or url.endswith("/health"):
            return 200, {"status": "ok"}
        if method == "POST" and path == "/imports":
            return self._enqueue(payload or {})
        if method == "GET" and path.startswith("/imports/"):
            return 200, self.jobs[path.rsplit("/", 1)[-1]]
        if method == "GET" and "/cutoffs/" in path:
            return self._entity(path)
        if method == "GET" and path.endswith("/capability-report"):
            slug = path.split("/")[2]
            return (200, self.reports[slug]) if slug in self.reports else (404, {"detail": "no"})
        if method == "GET" and path == "/datasets":
            return 200, list(self.datasets.values())
        if method == "GET" and path.startswith("/datasets/"):
            slug = path.split("/")[2]
            return (200, self.datasets[slug]) if slug in self.datasets else (404, {"detail": "nope"})
        raise AssertionError(f"unrouted call {method} {url}")

    def _entity(self, path: str):
        """``/datasets/{slug}/cutoffs/{cutoff}/{prsms|proteoforms}[/{id}][?page…]``."""
        route, _, query = path.partition("?")
        parts = route.split("/")
        rows = self.entities.get((parts[2], parts[5]), {})
        if len(parts) == 7:
            return (200, rows[parts[6]]) if parts[6] in rows else (404, {"detail": "not found"})
        q = dict(urllib.parse.parse_qsl(query))
        page, size = int(q["page"]), int(q["page_size"])
        ordered = sorted(rows.values(), key=lambda r: r["prsm_id"])
        return 200, {"items": ordered[(page - 1) * size: page * size],
                     "total": len(ordered), "page": page, "page_size": size}

    def _enqueue(self, payload: dict):
        src = payload["source_path"]
        if not self.accepts.get(src, True):
            return 400, {"detail": f"layout not supported: {src}"}
        self.job_seq += 1
        job_id = f"job-{self.job_seq}"
        slug = payload["slug"]
        self.jobs[job_id] = {"job_id": job_id, "status": "success", "dataset_slug": slug}
        self.datasets.setdefault(slug, {
            "slug": slug, "name": payload["name"], "source_path": src,
            "analysis_mode": "TOP_DOWN",
            "cutoffs": [{"kind": "prsm", "protein_count": 28,
                         "proteoform_count": 51, "prsm_count": 131}],
        })
        self.reports.setdefault(slug, _report())
        return 202, {"job_id": job_id, "status": "queued"}


def _report() -> dict:
    return {"views": [
        {"view_id": "spectra", "title": "Spectra", "route": "/datasets/{slug}",
         "availability": "AVAILABLE"},
        {"view_id": "td.prsms", "title": "Top-Down PrSMs",
         "route": "/datasets/{slug}/{cutoff}/prsms", "availability": "AVAILABLE"},
        {"view_id": "td.proteins", "title": "Top-Down proteins",
         "route": "/datasets/{slug}/{cutoff}/proteins", "availability": "DISABLED"},
    ]}


@pytest.fixture
def viewer(monkeypatch):
    fake = FakeViewer()
    monkeypatch.setattr(vc, "_request", fake)
    monkeypatch.setenv("VIEWER_TD_URL", "http://127.0.0.1:7004")
    monkeypatch.setenv("VIEWER_TD_PUBLIC_BASE_URL", "https://viewer.example.org:443")
    return fake


def node(**kw):
    return SimpleNamespace(**{
        "node_id": "01a0-abc", "tool": "toppic", "status": "COMPLETED",
        "output_dir": "/ws/jobs/t1/td/20260915T1000-x-abc/td__1234/toppic",
        "job_group_id": "1234", "parent_node_id": "p", **kw})


# ── Base URLs ────────────────────────────────────────────────────────────────

def test_the_link_uses_the_public_base_not_the_api_base(viewer):
    assert vc.api_base() == "http://127.0.0.1:7004"
    assert vc.dataset_url("s") == "https://viewer.example.org:443/datasets/s"


def test_a_configured_api_base_makes_the_public_base_mandatory(monkeypatch):
    """Falling back here would hand the user `http://viewer-td:8000/...` — a
    compose service name, which is a dead link that looks like a working one.
    (Ported with the rest of the contract from the retired viewer_manager.)"""
    monkeypatch.setenv("VIEWER_TD_URL", "http://viewer-td:8000")
    monkeypatch.delenv("VIEWER_TD_PUBLIC_BASE_URL", raising=False)
    with pytest.raises(vc.ViewerError) as exc:
        vc.public_base()
    assert exc.value.code == "VIEWER_MISCONFIGURED"
    assert "VIEWER_TD_PUBLIC_BASE_URL" in str(exc.value)


def test_with_neither_configured_dev_gets_the_local_port(monkeypatch):
    monkeypatch.delenv("VIEWER_TD_URL", raising=False)
    monkeypatch.delenv("VIEWER_TD_PUBLIC_BASE_URL", raising=False)
    assert vc.public_base() == "http://127.0.0.1:7000"
    assert vc.dataset_url("s") == "http://127.0.0.1:7000/datasets/s"


def test_a_base_url_keeps_its_path_prefix_and_loses_its_trailing_slashes(monkeypatch):
    monkeypatch.setenv("VIEWER_TD_PUBLIC_BASE_URL", "http://viewer:8000/proxy///")
    assert vc.dataset_url("abc") == "http://viewer:8000/proxy/datasets/abc"


# Ported from `a8e74e01:tests/runtime/test_viewer_manager_public_url.py` —
# the contract left the repo with viewer_manager.py in viz-a, but the reasons
# did not: a base URL missing its port is a half-written config, and one
# carrying userinfo or a query is carrying a secret into a link.
@pytest.mark.parametrize("bad", [
    "ftp://viewer:8000",
    "http:///missing-host",
    "http://viewer:not-a-port",
    "http://viewer",                        # no explicit port
    "http://user:secret@viewer:8000",
    "http://viewer:8000?secret=value",
    "http://viewer:8000#fragment",
    "http://viewer:8000?",
    "http://viewer:8000#",
    "http://view er:8000",
    "http://viewer:8000/a b",
    " http://viewer:8000",
    "http://viewer:8000\n",
    "http://viewer:8000/a" + chr(0x85) + "b",
])
@pytest.mark.parametrize("env", ["VIEWER_TD_URL", "VIEWER_TD_PUBLIC_BASE_URL"])
def test_a_malformed_base_is_refused_without_echoing_it(monkeypatch, env, bad):
    monkeypatch.setenv("VIEWER_TD_URL", "http://viewer:8000")
    monkeypatch.setenv("VIEWER_TD_PUBLIC_BASE_URL", "http://public:9000")
    monkeypatch.setenv(env, bad)
    with pytest.raises(vc.ViewerError) as exc:
        vc.public_base()
    assert exc.value.code == "VIEWER_MISCONFIGURED"
    assert bad not in str(exc.value)
    assert "secret" not in str(exc.value)


# ── Slugs ────────────────────────────────────────────────────────────────────

def test_a_node_always_maps_to_the_same_slug():
    assert vc.slug_for_node("01A0-ABC.x") == vc.slug_for_node("01a0-abc.x")
    assert vc.slug_for_node("01a0/abc") == "node-01a0-abc"
    assert len(vc.slug_for_node("z" * 400)) <= 160


def test_two_paths_do_not_collide_on_one_slug():
    a = vc.slug_for_path("/ws/run-a/toppic")
    b = vc.slug_for_path("/ws/run-b/toppic")
    assert a != b and a.startswith("toppic-")


# ── Which directory gets offered ─────────────────────────────────────────────

def test_a_pipeline_step_offers_the_run_directory_before_its_own(viewer):
    cands = vc.node_candidates(node())
    assert Path(cands[0][0]).name == "td__1234"          # siblings: spectra live there
    assert any(Path(p).name == "toppic" for p, _ in cands)
    assert {t for _, t in cands} == {"TD_TOPPIC_NATIVE", "TD_TOPPIC_HTML"}


def test_a_standalone_step_never_offers_its_parent(viewer):
    """Without a run group the parent is the workspace's job tree, which holds
    every other run in the thread — not a dataset."""
    cands = vc.node_candidates(node(job_group_id=None))
    assert all(Path(p).name == "toppic" for p, _ in cands)


def test_msconvert_offers_only_its_own_output(viewer):
    cands = vc.node_candidates(node(tool="msconvert", output_dir="/ws/a/msconvert"))
    assert cands == [(str(Path("/ws/a/msconvert")), "MZML_ONLY")]


def test_a_declared_type_is_widened_only_within_the_toppic_pair(viewer):
    """A caller cannot be expected to know whether a TopPIC directory holds the
    HTML tree or the native XML — so those two widen to each other. Nothing
    else does, and in particular nothing falls back to "let the viewer decide":
    a 2026-09-15 real-model run pointed at a FragPipe `search/` directory, the
    auto-detect found an mzML in it, and the agent handed the user a
    spectra-only dataset as if the identifications were in it."""
    assert vc.path_candidates("/d", "TD_TOPPIC_HTML") == [
        ("/d", "TD_TOPPIC_HTML"), ("/d", "TD_TOPPIC_NATIVE")]
    assert vc.path_candidates("/d", "MZML_ONLY") == [("/d", "MZML_ONLY")]
    assert vc.path_candidates("/d", "BU_DIA_NN") == []      # G4FIX-1: DIA-NN 1.8 has no all_report.parquet
    assert all(t is not None for _, t in vc.path_candidates("/d", "RAW_ONLY"))


def test_a_tool_with_no_viewer_gets_an_explanation_not_a_request(viewer):
    for tool in ("msfragger-closed", "maxquant", "mspathfindert", "topfd"):
        assert vc.node_candidates(node(tool=tool)) == []
        assert vc.no_view_hint(node(tool=tool))
    assert viewer.calls == []


def test_a_node_that_never_produced_anything_has_no_candidates(viewer):
    assert vc.node_candidates(node(output_dir=None)) == []


# ── Import ───────────────────────────────────────────────────────────────────

def test_importing_twice_imports_once(viewer):
    cands = [("/ws/a", "MZML_ONLY")]
    first = vc.prepare(candidates=cands, slug="s", name="n")
    second = vc.prepare(candidates=cands, slug="s", name="n")
    assert first["url"] == second["url"]
    assert sum(1 for m, p, _ in viewer.calls if m == "POST" and p == "/imports") == 1


def test_a_refused_layout_falls_through_to_the_next_candidate(viewer):
    viewer.accepts["/ws/run"] = False
    result = vc.prepare(
        candidates=[("/ws/run", "TD_TOPPIC_NATIVE"), ("/ws/run/toppic", "TD_TOPPIC_HTML")],
        slug="s", name="n")
    assert result["slug"] == "s"
    posted = [p["source_path"] for m, path, p in viewer.calls
              if m == "POST" and path == "/imports"]
    assert posted == ["/ws/run", "/ws/run/toppic"]


def test_when_every_candidate_is_refused_the_reasons_are_reported(viewer):
    viewer.accepts = {"/ws/run": False, "/ws/run/toppic": False}
    with pytest.raises(vc.ViewerError) as exc:
        vc.prepare(candidates=[("/ws/run", "TD_TOPPIC_NATIVE"),
                               ("/ws/run/toppic", "TD_TOPPIC_HTML")],
                   slug="s", name="n")
    assert exc.value.code == "UNSUPPORTED_LAYOUT"
    assert "layout not supported" in str(exc.value)


def test_a_failed_import_job_surfaces_its_error(viewer, monkeypatch):
    def failing(method, url, payload=None, timeout=30.0):
        if method == "POST":
            viewer.jobs["j"] = {"job_id": "j", "status": "failed",
                                "error": "PrSM detail files missing"}
            return 202, {"job_id": "j"}
        if "/imports/" in url:
            return 200, viewer.jobs["j"]
        return 404, {"detail": "nope"}
    monkeypatch.setattr(vc, "_request", failing)
    with pytest.raises(vc.ViewerError) as exc:
        vc.prepare(candidates=[("/ws/a", None)], slug="s", name="n")
    assert exc.value.code == "IMPORT_FAILED"
    assert "PrSM detail files missing" in str(exc.value)


@pytest.mark.parametrize("message", [
    r"'D:\work\jobs\.viewer-stage\n1' is not in the subpath of 'C:\project'",
    "'/other/jobs/.viewer-stage/n1' is not in the subpath of '/project'",
    "'/other/jobs' is not in the subpath of '/project' OR one path is relative and the other is absolute.",
])
def test_an_import_outside_the_viewer_root_has_an_actionable_refusal(
        viewer, monkeypatch, message):
    real = viewer.__call__

    def outside_root(method, url, payload=None, timeout=30.0):
        status, body = real(method, url, payload, timeout)
        if method == "POST" and url.endswith("/imports"):
            viewer.jobs[body["job_id"]] = {"status": "failed", "error": message}
        return status, body

    monkeypatch.setattr(vc, "_request", outside_root)
    with pytest.raises(vc.ViewerError) as exc:
        vc.prepare(candidates=[("/other/jobs", "TD_TOPPIC_NATIVE"),
                               ("/other/jobs", "TD_TOPPIC_HTML")], slug="s", name="n")
    assert exc.value.code == "IMPORT_PATH_OUTSIDE_ROOT"
    assert exc.value.retryable is False
    assert "目录" in str(exc.value) and "表格" in str(exc.value)
    assert "subpath" not in str(exc.value) and ".viewer-stage" not in str(exc.value)
    assert viewer.job_seq == 1


def test_data_already_imported_under_another_slug_is_reused_not_reimported(
        viewer, monkeypatch):
    """The viewer fingerprints a dataset's metadata and refuses a second copy,
    naming the slug that already holds it. That data IS viewable — handing back
    the existing dataset is the answer; deleting someone else's is not."""
    viewer.datasets["twin"] = {"slug": "twin", "name": "twin",
                               "source_path": "/ws/a", "analysis_mode": "TOP_DOWN",
                               "cutoffs": [{"kind": "prsm", "prsm_count": 7}]}
    viewer.reports["twin"] = _report()
    real = viewer.__call__

    def refuse_as_duplicate(method, url, payload=None, timeout=30.0):
        status, body = real(method, url, payload, timeout)
        if method == "POST" and url.endswith("/imports"):
            viewer.jobs[body["job_id"]] = {
                "job_id": body["job_id"], "status": "failed",
                "error": "fingerprint matches an existing dataset (slug=twin, name=twin)."}
            viewer.datasets.pop(payload["slug"], None)
        return status, body
    monkeypatch.setattr(vc, "_request", refuse_as_duplicate)
    result = vc.prepare(candidates=[("/ws/a", None)], slug="wanted", name="n")
    assert result["slug"] == "twin"
    assert result["url"].endswith("/datasets/twin")


def test_an_unreachable_viewer_is_retryable_and_says_so(monkeypatch):
    import urllib.error

    def boom(*a, **kw):
        raise urllib.error.URLError("Connection refused")
    monkeypatch.setattr(vc.urllib.request, "urlopen", boom)
    monkeypatch.setenv("VIEWER_TD_URL", "http://127.0.0.1:7004")
    with pytest.raises(vc.ViewerError) as exc:
        vc.get_dataset("s")
    assert exc.value.code == "VIEWER_UNREACHABLE" and exc.value.retryable
    assert vc.is_healthy() is False


# ── What comes back ──────────────────────────────────────────────────────────

def test_the_summary_lists_openable_views_and_drops_disabled_ones(viewer):
    result = vc.prepare(candidates=[("/ws/a", None)], slug="s", name="n")
    ids = [v["id"] for v in result["views"]]
    assert ids == ["spectra", "td.prsms"]            # td.proteins is DISABLED
    assert result["views"][1]["url"] == \
        "https://viewer.example.org:443/datasets/s/prsm/prsms"
    assert result["counts"] == {"proteins": 28, "proteoforms": 51, "prsms": 131}
    assert result["cutoff"] == "prsm"


def test_a_deep_link_carries_the_cutoff_and_the_entity(viewer):
    vc.prepare(candidates=[("/ws/a", None)], slug="s", name="n")
    assert vc.deep_link("s", "prsms", "91") == \
        "https://viewer.example.org:443/datasets/s/prsm/prsms/91"
    assert vc.deep_link("s", "spectra") == "https://viewer.example.org:443/datasets/s"
    assert vc.deep_link("s") == "https://viewer.example.org:443/datasets/s"


def test_asking_for_a_view_this_dataset_does_not_have_names_the_ones_it_does(viewer):
    vc.prepare(candidates=[("/ws/a", None)], slug="s", name="n")
    with pytest.raises(vc.ViewerError) as exc:
        vc.deep_link("s", "peptides")
    assert exc.value.code == "VIEW_NOT_AVAILABLE"
    assert "td.prsms" in str(exc.value)


def test_a_deep_link_into_an_unimported_dataset_says_so(viewer):
    with pytest.raises(vc.ViewerError) as exc:
        vc.deep_link("never-imported", "prsms")
    assert exc.value.code == "DATASET_NOT_FOUND"


# ── Listing this thread's datasets ───────────────────────────────────────────

def test_the_thread_listing_comes_from_the_output_paths_not_from_bookkeeping(viewer):
    viewer.datasets = {
        "a": {"slug": "a", "name": "a", "source_path": "/ws/.msryzen/runs/r1/toppic"},
        "b": {"slug": "b", "name": "b", "source_path": "/ws/.msryzen/runs/r2/toppic"},
        "c": {"slug": "c", "name": "c", "source_path": "/ws/.msryzen/runs/r3/diann"},
    }
    slugs = [d["slug"] for d in vc.thread_datasets(
        "t-1", run_dirs=["/ws/.msryzen/runs/r1", "/ws/.msryzen/runs/r3"],
    )]
    assert slugs == ["c", "a"]                       # newest first, t-2 excluded
    assert vc.thread_datasets("", run_dirs=["/ws/.msryzen/runs/r1"]) == []
    assert vc.thread_datasets("t-1") == []
    assert vc.thread_datasets("t-1", run_dirs=[]) == []


def test_a_thread_id_with_path_characters_cannot_widen_the_match(viewer):
    """Caller-supplied run_dirs must stay scoped on a boundary: a sibling run like
    ``r10`` must never match ``r1`` even in the same workspace."""
    viewer.datasets = {
        "a": {"slug": "a", "name": "a", "source_path": "/ws/.msryzen/runs/r1/toppic"},
        "sib": {"slug": "sib", "name": "sib", "source_path": "/ws/.msryzen/runs/r10/toppic"},
    }
    assert [d["slug"] for d in vc.thread_datasets("t/1/x", run_dirs=["/ws/.msryzen/runs/r1"])] == ["a"]


# ── Which TopPIC row a link opens (B29) ──────────────────────────────────────
#
# The real case: TopPIC's proteoform table says "Prsm ID 279" for scan 4828,
# its prsm table (the one the viewer imports) says 279 is scan 4826 and 4828 is
# 281. A link built from the proteoform table opened a different match.

def _prsm(prsm_id, scan, *, pf=900, mass=11000.0, e=1e-10, shifts=0, acc="sp|P0|X_MOUSE"):
    return {"prsm_id": prsm_id, "ms2_scans": str(scan), "proteoform_mass": mass,
            "e_value": e, "proteoform_id": pf,
            "annotated_protein": {"sequence_name": acc, "proteoform_mass": "0",
                                  "unexpected_shift_number": str(shifts)}}


@pytest.fixture
def toppic(viewer):
    viewer.datasets["s"] = {"slug": "s", "analysis_mode": "TOP_DOWN",
                            "cutoffs": [{"kind": "prsm", "prsm_count": 600}]}
    viewer.reports["s"] = _report()
    # More than one list page (the viewer caps a page at 500), sorted by id.
    rows = {str(i): _prsm(i, 10000 + i) for i in range(1, 601) if i not in (279, 281)}
    rows["279"] = _prsm(279, 4826, pf=184, mass=10933.8422, e=9.429e-10, shifts=1,
                        acc="sp|Q9CQ75|NDUA2_MOUSE_2_99")
    rows["281"] = _prsm(281, 4828, pf=185, mass=0.0, e=1.38e-12, shifts=2,
                        acc="sp|Q9CQ75|NDUA2_MOUSE_2_99")
    rows["550"] = _prsm(550, 4900)
    rows["551"] = _prsm(551, 4900)                   # one scan, two matches
    viewer.entities[("s", "prsms")] = rows
    viewer.entities[("s", "proteoforms")] = {
        "184": {"id": 184, "proteoform_id": 14, "sequence_name": "sp|Q9CQ75|NDUA2_MOUSE_2_99",
                "proteoform_mass": 10933.8422,
                "prsms": [{"prsm_id": 279, "ms2_scans": "4826", "e_value": 9.429e-10}]},
        "185": {"id": 185, "proteoform_id": 63, "sequence_name": "sp|Q9CQ75|NDUA2_MOUSE_2_99",
                "proteoform_mass": 0.0,
                "prsms": [{"prsm_id": 281, "ms2_scans": "4828", "e_value": 1.38e-12}]},
    }
    return viewer


def test_an_entity_link_carries_a_summary_of_the_row_it_opens(toppic):
    result = vc.check_entity("s", "prsms", "279")
    assert result == {"entity_id": "279", "summary": {
        "prsm_id": 279, "scan": "4826", "protein_accession": "sp|Q9CQ75|NDUA2_MOUSE_2_99",
        "proteoform_mass": 10933.8422, "e_value": 9.429e-10, "mass_shift_count": 1}}
    # The viewer stores an unknown mass as 0; that is not a mass to quote.
    assert vc.check_entity("s", "prsms", "281")["summary"]["proteoform_mass"] is None


def test_a_scan_resolves_to_the_viewers_prsm_id_across_pages(toppic):
    result = vc.check_entity("s", "prsms", scan="4828")
    assert result["entity_id"] == "281" and result["summary"]["mass_shift_count"] == 2
    assert vc.check_entity("s", "prsms", scan="10590")["entity_id"] == "590"
    pages = [p for m, p, _ in toppic.calls if p.startswith("/datasets/s/cutoffs/prsm/prsms?")]
    assert any("page=2" in p for p in pages) and all("page_size=500" in p for p in pages)


def test_a_scan_and_an_id_that_disagree_are_refused_with_the_right_id(toppic):
    with pytest.raises(vc.ViewerError) as exc:
        vc.check_entity("s", "prsms", "279", scan="4828")
    assert exc.value.code == "SCAN_MISMATCH"
    assert "scan 4826" in str(exc.value) and "281" in str(exc.value)
    assert [c["prsm_id"] for c in exc.value.data["candidates"]] == [281]
    # Agreeing is fine.
    assert vc.check_entity("s", "prsms", "281", scan="4828")["entity_id"] == "281"


def test_an_id_the_dataset_does_not_have_is_refused_not_linked(toppic):
    for missing in ("99999", "abc"):
        with pytest.raises(vc.ViewerError) as exc:
            vc.check_entity("s", "prsms", missing)
        assert exc.value.code == "ENTITY_NOT_FOUND"
        assert "_prsm.tsv" in str(exc.value)
    with pytest.raises(vc.ViewerError) as exc:
        vc.check_entity("s", "prsms", scan="1")
    assert exc.value.code == "ENTITY_NOT_FOUND"


def test_one_scan_with_several_matches_returns_the_candidates(toppic):
    with pytest.raises(vc.ViewerError) as exc:
        vc.check_entity("s", "prsms", scan="4900")
    assert exc.value.code == "AMBIGUOUS_SCAN"
    assert [c["prsm_id"] for c in exc.value.data["candidates"]] == [550, 551]


def test_a_proteoform_link_uses_the_viewers_own_proteoform_id(toppic):
    result = vc.check_entity("s", "proteoforms", scan="4828")
    assert result["entity_id"] == "185"
    assert result["summary"]["prsms"] == [{"prsm_id": 281, "scan": "4828", "e_value": 1.38e-12}]
    # TopPIC's "Proteoform ID" (63) is not a viewer page.
    with pytest.raises(vc.ViewerError) as exc:
        vc.check_entity("s", "proteoforms", "63")
    assert exc.value.code == "ENTITY_NOT_FOUND" and "Proteoform ID" in str(exc.value)
    with pytest.raises(vc.ViewerError) as exc:
        vc.check_entity("s", "proteoforms", "184", scan="4828")
    assert exc.value.code == "SCAN_MISMATCH" and "185" in str(exc.value)


def test_only_topPIC_entity_views_are_checked(toppic):
    assert vc.check_entity("s", "prsms") == {}
    assert vc.check_entity("s", "spectra", "5") == {}
    with pytest.raises(vc.ViewerError) as exc:
        vc.check_entity("s", "spectra", scan="4828")
    assert exc.value.code == "INVALID_ARGUMENT"


# ── Hub, Saved Import Recipes & Agent Format Adaptation (cjb1) ───────────────

def test_viewer_hub_info_reports_online_and_offline_states(monkeypatch):
    monkeypatch.setenv("VIEWER_TD_URL", "http://127.0.0.1:7004")
    monkeypatch.setenv("VIEWER_TD_PUBLIC_BASE_URL", "https://viewer.example.org:443")
    vc._RECIPE_PROBE_CACHE.clear()

    def online(method, url, payload=None, timeout=30.0):
        if url.endswith("/health"):
            return 200, {"status": "ok"}
        if url.endswith("/import-recipes"):
            return 200, [{"recipe_id": "r1", "name": "DIA-NN TSV", "version": 2}]
        raise AssertionError(f"unexpected {method} {url}")

    monkeypatch.setattr(vc, "_request", online)
    hub = vc.viewer_hub_info()
    assert hub["available"] is True
    assert hub["datasets_url"] == "https://viewer.example.org:443/datasets"
    assert hub["agent_cases_url"] == "https://viewer.example.org:443/agent-import-cases"
    assert hub["agent_import_enabled"] is True
    assert hub["recipe_count"] == 1

    monkeypatch.setattr(vc, "_request", lambda *a, **kw: (503, {}))
    offline = vc.viewer_hub_info()
    assert offline["available"] is False
    assert offline["recipe_count"] == 0


def test_match_import_recipe_matches_id_exact_name_and_tool_family():
    recipes = [
        {"recipe_id": "fragpipe-psm", "name": "FragPipe Closed Search", "version": 1},
        {"recipe_id": "fragpipe-psm", "name": "FragPipe Closed Search", "version": 3},
        {"recipe_id": "diann-tsv", "name": "DIA-NN 1.8 Report TSV", "version": 2},
    ]
    by_id = vc.match_import_recipe(None, recipes=recipes, recipe_id="fragpipe-psm")
    assert by_id is not None and by_id["version"] == 3

    by_family = vc.match_import_recipe("msfragger-closed", recipes=recipes)
    assert by_family is not None and by_family["recipe_id"] == "fragpipe-psm" and by_family["version"] == 3

    by_diann = vc.match_import_recipe("diann", recipes=recipes)
    assert by_diann is not None and by_diann["recipe_id"] == "diann-tsv"

    assert vc.match_import_recipe("maxquant", recipes=recipes) is None


def test_prepare_with_recipe_approves_ready_for_review_with_if_match_and_summarizes(monkeypatch):
    import io
    import json as _json

    monkeypatch.setenv("VIEWER_TD_URL", "http://127.0.0.1:7004")
    monkeypatch.setenv("VIEWER_TD_PUBLIC_BASE_URL", "https://viewer.example.org:443")
    seen_requests: list[tuple[str, str, dict[str, str], dict | None]] = []

    class _Resp:
        def __init__(self, status: int, body: object) -> None:
            self.status = status
            self._raw = _json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=30.0):
        headers = {k.lower(): v for k, v in req.header_items()}
        payload = _json.loads(req.data.decode("utf-8")) if req.data else None
        seen_requests.append((req.get_method(), req.full_url, headers, payload))
        url = req.full_url
        if req.get_method() == "POST" and url.endswith("/api/v1/import-recipes/diann-tsv/from-path"):
            return _Resp(202, {"case_id": "case-42", "status": "RUNNING"})
        if req.get_method() == "GET" and url.endswith("/api/v1/agent-import-cases/case-42"):
            return _Resp(200, {"case_id": "case-42", "status": "READY_FOR_REVIEW", "version": 4})
        if req.get_method() == "POST" and url.endswith("/api/v1/agent-import-cases/case-42/review/approve"):
            assert headers.get("if-match") == "4"
            return _Resp(200, {"case_id": "case-42", "status": "SUCCESS", "dataset_slug": "bu-diann-42"})
        if req.get_method() == "GET" and url.endswith("/api/v1/datasets/bu-diann-42"):
            return _Resp(200, {
                "slug": "bu-diann-42",
                "name": "diann 01a0",
                "analysis_mode": "BOTTOM_UP",
                "source_software": "DIA-NN",
                "bu_runs": [{"protein_count": 120, "peptide_count": 850, "match_count": 2400}],
            })
        if req.get_method() == "GET" and url.endswith("/api/v1/datasets/bu-diann-42/capability-report"):
            return _Resp(200, {
                "views": [
                    {"view_id": "bu.proteins", "title": "Proteins", "route": "/datasets/{slug}/proteins", "availability": "AVAILABLE"},
                    {"view_id": "bu.peptides", "title": "Peptides", "route": "/datasets/{slug}/peptides", "availability": "AVAILABLE"},
                ],
            })
        raise AssertionError(f"unexpected {req.get_method()} {url}")

    monkeypatch.setattr(vc.urllib.request, "urlopen", fake_urlopen)
    out = vc.prepare_with_recipe(
        recipe={"recipe_id": "diann-tsv", "name": "DIA-NN TSV", "version": 2},
        source_path="/ws/jobs/t1/bu/r1/diann",
        name="diann 01a0",
    )
    assert out["slug"] == "bu-diann-42"
    assert out["url"] == "https://viewer.example.org:443/datasets/bu-diann-42"
    assert out["counts"] == {"runs": 1, "proteins": 120, "peptides": 850, "matches": 2400}
    assert out["via_recipe"] == {"recipe_id": "diann-tsv", "name": "DIA-NN TSV", "version": 2}
    approve_calls = [r for r in seen_requests if r[1].endswith("/review/approve")]
    assert len(approve_calls) == 1 and approve_calls[0][2].get("if-match") == "4"
    _ = io  # keep import clean


def test_start_format_adaptation_builds_case_url_and_maps_disabled(monkeypatch):
    monkeypatch.setenv("VIEWER_TD_URL", "http://127.0.0.1:7004")
    monkeypatch.setenv("VIEWER_TD_PUBLIC_BASE_URL", "https://viewer.example.org:443")

    def create_ok(method, url, payload=None, timeout=30.0):
        assert method == "POST" and url.endswith("/api/v1/agent-import-cases/from-path")
        assert payload["format_name"] == "msfragger"
        assert payload["data_type"] == "BOTTOM_UP"
        return 201, {"case_id": "case-99", "status": "CREATED", "version": 1}

    monkeypatch.setattr(vc, "_request", create_ok)
    res = vc.start_format_adaptation(
        source_path="/ws/stage",
        format_name="msfragger",
        data_type="BOTTOM_UP",
    )
    assert res["case_id"] == "case-99"
    assert res["url"] == "https://viewer.example.org:443/agent-import-cases/case-99"
    assert "cases_url" not in res

    monkeypatch.setattr(vc, "_request", lambda *a, **kw: (404, {"detail": "Not Found"}))
    with pytest.raises(vc.ViewerError) as exc:
        vc.start_format_adaptation(source_path="/ws/stage", format_name="msfragger")
    assert exc.value.code == "AGENT_IMPORT_DISABLED"


def test_thread_datasets_includes_workspace_autosearch_imports(viewer, tmp_path):
    ws = tmp_path / "project_ws"
    run1 = ws / layout.PRODUCT_RUNS_DIR / "run1"
    trial = run1 / "final" / "trial_003"
    trial.mkdir(parents=True)
    other_trial = ws / layout.PRODUCT_RUNS_DIR / "run2" / "final" / "trial_001"
    other_trial.mkdir(parents=True)
    viewer.datasets = {
        "auto-1": {"slug": "auto-1", "name": "trial_003", "source_path": str(trial)},
        "auto-other": {"slug": "auto-other", "name": "trial_001", "source_path": str(other_trial)},
        "other": {"slug": "other", "name": "other", "source_path": "/elsewhere/run"},
    }
    rows = vc.thread_datasets("t-1", run_dirs=[str(run1)])
    assert [r["slug"] for r in rows] == ["auto-1"]


@pytest.mark.parametrize("raised", [TimeoutError("timed out"), "connect"])
def test_a_viewer_that_answers_too_slowly_is_a_timeout_not_unreachable(monkeypatch, raised):
    import urllib.error

    def slow(*a, **kw):
        if raised == "connect":
            raise urllib.error.URLError(TimeoutError("timed out"))
        raise raised

    monkeypatch.setattr(vc.urllib.request, "urlopen", slow)
    monkeypatch.setenv("VIEWER_TD_URL", "http://127.0.0.1:7004")
    with pytest.raises(vc.ViewerError) as exc:
        vc.get_dataset("s")
    assert exc.value.code == "VIEWER_TIMEOUT" and exc.value.retryable

    with pytest.raises(vc.ViewerError) as exc_hdr:
        vc._request_headers("POST", "http://127.0.0.1:7004/api/v1/x", {"If-Match": "1"}, payload={"a": 1})
    assert exc_hdr.value.code == "VIEWER_TIMEOUT" and exc_hdr.value.retryable


def test_send_request_injects_desktop_token_when_set(monkeypatch) -> None:
    seen: list[dict[str, str]] = []

    class _FakeResp:
        status = 200

        def read(self) -> bytes:
            return b'{"ok": true}'

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def fake_urlopen(req, timeout=None):
        seen.append({k.lower(): v for k, v in req.header_items()})
        return _FakeResp()

    monkeypatch.setattr(vc.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setenv("STUDIO_DESKTOP_TOKEN", "viewer-secret-token")

    status, body = vc._send_request("GET", "http://127.0.0.1:7004/api/v1/datasets", None, 5.0)
    assert status == 200 and body == {"ok": True}
    assert seen[-1].get("x-topdown-token") == "viewer-secret-token"

    # Also applies when caller supplies extra headers.
    vc._send_request("POST", "http://127.0.0.1:7004/api/v1/imports", {"a": 1}, 5.0, headers={"X-Custom": "1"})
    assert seen[-1].get("x-topdown-token") == "viewer-secret-token"
    assert seen[-1].get("x-custom") == "1"


def test_send_request_omits_desktop_token_when_unset(monkeypatch) -> None:
    seen: list[dict[str, str]] = []

    class _FakeResp:
        status = 200

        def read(self) -> bytes:
            return b"[]"

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def fake_urlopen(req, timeout=None):
        seen.append({k.lower(): v for k, v in req.header_items()})
        return _FakeResp()

    monkeypatch.setattr(vc.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.delenv("STUDIO_DESKTOP_TOKEN", raising=False)

    status, body = vc._send_request("GET", "http://127.0.0.1:7004/api/v1/datasets", None, 5.0)
    assert status == 200 and body == []
    assert "x-topdown-token" not in seen[-1]
