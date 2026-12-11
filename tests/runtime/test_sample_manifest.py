"""P3-A1: the sample manifest data model (design section 2): validation, versions, immutability,
confirmation, the tab reference, the exchange formats."""
from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

import pytest

from tests.helpers.state import make_job_store
from topdown_agent.runtime import sample_manifest as sm
from topdown_agent.runtime import sample_manifest_io as sio

ROOT = "/proj/ws"


def row(file: str, **kw) -> dict:
    return {"file": file, **kw}


def codes(rows, plexes=None, root=ROOT) -> list[str]:
    try:
        sm.prepare(rows, plexes, root)
    except sm.ManifestError as exc:
        return [e["code"] for e in exc.errors]
    return []


# ── validation: one case per refusal, and the names that must be accepted ────

def test_a_valid_manifest_passes_and_defaults_the_key_from_the_file_name() -> None:
    rows, plexes, h = sm.prepare([row("data/HeLa.rep1.mzML"), row(f"{ROOT}/data/Ctrl.raw")], None, ROOT)
    assert [r["sample_key"] for r in rows] == ["HeLa.rep1", "Ctrl"]      # a dot is allowed
    assert rows[1]["file"] == "data/Ctrl.raw"                            # inside the project: relative
    assert plexes == {} and len(h) == 64


@pytest.mark.parametrize("key", ["样本一", "对照.重复2", "A_1", "x+y,z-1", "7"])
def test_chinese_dotted_and_plain_keys_are_accepted(key: str) -> None:
    assert codes([row("a.raw", sample_key=key)]) == []


@pytest.mark.parametrize("key", ["a b", "a/b", "a\\b", "_x", ".x", "x.", "CON", "nul.txt", "a" * 129, "a\tb"])
def test_bad_keys_are_refused(key: str) -> None:
    assert "SAMPLE_KEY_INVALID" in codes([row("a.raw", sample_key=key)]) or \
           "FIELD_INVALID" in codes([row("a.raw", sample_key=key)])


CASES = {
    "SAMPLE_KEY_DUPLICATE": ([row("a.raw", sample_key="S1"), row("b.raw", sample_key="s1")], None),
    "FILE_DUPLICATE": ([row("a.raw", sample_key="x"), row("./a.raw", sample_key="y")], None),
    "FILE_MISSING": ([{"sample_key": "x"}], None),
    "FILE_INVALID": ([row("../outside.raw")], None),
    "PLEX_UNDEFINED": ([row("a.raw", plex="p1")], None),
    "EXPERIMENT_PARTIAL": ([row("a.raw", experiment="e1"), row("b.raw")], None),
    "DATA_TYPE_INVALID": ([row("a.raw", data_type="WGS")], None),
    "MANIFEST_EMPTY": ([], None),
    "ROW_FIELD_UNKNOWN": ([row("a.raw", colour="red")], None),
    "FIELD_INVALID": ([row("a.raw", condition="x\ty")], None),
    "PLEX_INVALID": ([row("a.raw", plex="p1")], {"p1": {"brand": "TMT", "channels": []}}),
    "PLEX_SPEC_MISMATCH": (
        [row("a.raw", plex="p1"), row("b.raw", plex="p2")],
        {"p1": {"brand": "TMT", "channels": ["126", "127N", "127C"], "reference": "126"},
         "p2": {"brand": "TMT", "channels": ["126", "127N"], "reference": "126"}}),
}


@pytest.mark.parametrize("code", sorted(CASES))
def test_each_refusal_has_its_code(code: str) -> None:
    rows, plexes = CASES[code]
    assert code in codes(rows, plexes)


def test_two_plexes_of_one_spec_are_accepted_and_the_errors_carry_row_numbers() -> None:
    plexes = {"p1": {"brand": "TMT", "channels": ["126", "127N"], "reference": "126"},
              "p2": {"brand": "TMT", "channels": ["126", "127N"], "reference": "126"}}
    assert codes([row("a.raw", plex="p1"), row("b.raw", plex="p2")], plexes) == []
    with pytest.raises(sm.ManifestError) as ei:
        sm.prepare([row("a.raw"), row("b.raw", sample_key="a")], None, ROOT)
    assert ei.value.errors[0]["row"] == 2


@pytest.mark.parametrize("spelling", [r"C:\Data\a.raw", "c:/data/A.RAW", r"\\?\C:\Data\a.raw",
                                      r"C:\Data\..\Data\a.raw", r"c:\DATA\a.raw"])
def test_a_windows_file_written_five_ways_is_one_file(spelling: str) -> None:
    got = codes([row(r"C:\Data\a.raw", sample_key="x"), row(spelling, sample_key="y")], root=r"D:\other")
    assert got == ["FILE_DUPLICATE"], (spelling, got)


def test_a_file_inside_a_windows_project_is_stored_relative_whatever_the_case() -> None:
    rows, _, _ = sm.prepare([row(r"d:\Work\Proj\raw\S1.d")], None, r"D:\work\proj")
    assert rows[0]["file"] == "raw/S1.d" and rows[0]["sample_key"] == "S1"   # ".d" is the run, not a name


def test_content_hash_follows_content_and_order_only() -> None:
    a = sm.prepare([row("a.raw"), row("b.raw")], None, ROOT)[2]
    assert sm.prepare([row("a.raw"), row("b.raw")], {}, ROOT)[2] == a
    assert sm.prepare([row("b.raw"), row("a.raw")], None, ROOT)[2] != a
    assert sm.prepare([row("a.raw", experiment="e"), row("b.raw", experiment="e")], None, ROOT)[2] != a


@pytest.mark.parametrize("ref", [None, [], {}, {"manifest_id": "", "version": 1}, {"manifest_id": "m", "version": 0},
                                 {"manifest_id": "m", "version": True}, {"manifest_id": "m", "version": 1, "excluded": "S1"},
                                 {"manifest_id": "m", "version": 1, "excluded": [1]}])
def test_a_malformed_tab_reference_is_refused(ref) -> None:
    with pytest.raises(sm.ManifestError) as ei:
        sm.parse_ref(ref)
    assert ei.value.code == "SAMPLES_REF_INVALID"


# ── the database ────────────────────────────────────────────────────────────

@pytest.fixture
async def store(tmp_path: Path):
    s = await make_job_store(tmp_path)
    yield s
    await s.close()


ROWS = [row("a.raw", sample_key="S1"), row("b.raw", sample_key="S2"), row("c.raw", sample_key="S3")]


async def test_create_then_new_versions_with_the_optimistic_check(store) -> None:
    m = await sm.create_manifest(store, project_key=ROOT, name="exp1", rows=ROWS)
    assert (m["version"], m["status"]) == (1, "confirmed")             # a user's own list is confirmed
    v2 = await sm.create_version(store, m["manifest_id"], base_version=1, rows=ROWS + [row("d.raw", sample_key="S4")])
    assert v2["version"] == 2 and v2["created"] is True
    with pytest.raises(sm.ManifestError) as ei:                        # based on the old one
        await sm.create_version(store, m["manifest_id"], base_version=1, rows=ROWS)
    assert ei.value.code == "MANIFEST_VERSION_CONFLICT" and ei.value.status == 409
    same = await sm.create_version(store, m["manifest_id"], base_version=2,
                                   rows=ROWS + [row("d.raw", sample_key="S4")])
    assert same["version"] == 2 and same["created"] is False           # same content: no new version
    got = await sm.get_version(store, m["manifest_id"], 1)
    assert [r["sample_key"] for r in got["rows"]] == ["S1", "S2", "S3"]


async def test_a_name_is_unique_inside_a_project_only(store) -> None:
    await sm.create_manifest(store, project_key=ROOT, name="exp1", rows=ROWS)
    with pytest.raises(sm.ManifestError) as ei:
        await sm.create_manifest(store, project_key=ROOT, name="exp1", rows=ROWS)
    assert ei.value.code == "MANIFEST_NAME_EXISTS"
    await sm.create_manifest(store, project_key="/other", name="exp1", rows=ROWS)
    assert [m["name"] for m in await sm.list_manifests(store, ROOT)] == ["exp1"]


async def test_the_agents_version_is_proposed_and_only_decide_confirms_it(store) -> None:
    m = await sm.create_manifest(store, project_key=ROOT, name="inferred", rows=ROWS, origin="agent")
    assert m["status"] == "proposed"
    listing = (await sm.list_manifests(store, ROOT))[0]
    assert listing["latest"]["status"] == "proposed" and listing["latest_confirmed_version"] is None
    out = await sm.decide(store, m["manifest_id"], 1, to="confirmed", actor="ui:alice")
    assert out["status"] == "confirmed"
    v = await sm.get_version(store, m["manifest_id"], 1)
    assert v["status"] == "confirmed" and v["decided_by"] == "ui:alice" and v["confirmed_at"]
    with pytest.raises(sm.ManifestError) as ei:                        # once
        await sm.decide(store, m["manifest_id"], 1, to="discarded", actor="x")
    assert ei.value.code == "MANIFEST_STATE_ILLEGAL"


async def test_a_discarded_version_is_not_taken_for_the_same_content(store) -> None:
    m = await sm.create_manifest(store, project_key=ROOT, name="n", rows=ROWS, origin="agent")
    await sm.decide(store, m["manifest_id"], 1, to="discarded", actor="u")
    again = await sm.create_version(store, m["manifest_id"], base_version=1, rows=ROWS, origin="user")
    assert again["version"] == 2 and again["status"] == "confirmed"


async def _raw(store, sql: str, *args) -> None:
    async with store.transaction() as db:
        await db.execute(sql, args)


@pytest.mark.parametrize("col,val", [("rows_json", "[]"), ("plexes_json", "{}"), ("content_hash", "x"),
                                     ("origin", "user"), ("version", 9), ("created_at", "x")])
async def test_no_writer_can_change_what_a_version_says(store, col: str, val) -> None:
    """Rule 17: the immutability is in the database, so a writer that is not the module goes red too."""
    m = await sm.create_manifest(store, project_key=ROOT, name="n", rows=ROWS)
    with pytest.raises(sqlite3.DatabaseError, match="immutable"):
        await _raw(store, f"UPDATE sample_manifest_versions SET {col} = ? WHERE manifest_id = ?", val, m["manifest_id"])


async def test_a_decided_status_cannot_flip_and_nothing_is_deleted(store) -> None:
    m = await sm.create_manifest(store, project_key=ROOT, name="n", rows=ROWS)       # confirmed
    with pytest.raises(sqlite3.DatabaseError, match="cannot change"):
        await _raw(store, "UPDATE sample_manifest_versions SET status='discarded' WHERE manifest_id = ?", m["manifest_id"])
    with pytest.raises(sqlite3.DatabaseError, match="never deleted"):
        await _raw(store, "DELETE FROM sample_manifest_versions WHERE manifest_id = ?", m["manifest_id"])
    with pytest.raises(sqlite3.DatabaseError, match="never deleted"):
        await _raw(store, "DELETE FROM sample_manifests WHERE manifest_id = ?", m["manifest_id"])


async def test_resolve_ref_applies_the_exclusions_and_refuses_what_is_not_there(store) -> None:
    m = await sm.create_manifest(store, project_key=ROOT, name="n", rows=ROWS)
    mid = m["manifest_id"]
    r = await sm.resolve_ref(store, {"manifest_id": mid, "version": 1, "excluded": ["s2", "ghost"]})
    assert [x["sample_key"] for x in r["enabled_rows"]] == ["S1", "S3"]       # case-insensitive
    assert r["excluded_unknown"] == ["ghost"]
    for ref in ({"manifest_id": "nope", "version": 1}, {"manifest_id": mid, "version": 7}):
        with pytest.raises(sm.ManifestError) as ei:
            await sm.resolve_ref(store, ref)
        assert ei.value.code == "SAMPLES_REF_INVALID"
    p = await sm.create_manifest(store, project_key=ROOT, name="p", rows=ROWS, origin="agent")
    await sm.decide(store, p["manifest_id"], 1, to="discarded", actor="u")
    with pytest.raises(sm.ManifestError):
        await sm.resolve_ref(store, {"manifest_id": p["manifest_id"], "version": 1})


async def test_one_damaged_manifest_fails_only_itself(store) -> None:
    """A version whose stored JSON is broken: the listing still answers, the reference to it is refused
    with a code, the others are fine (self-check: one bad manifest must not take anything down)."""
    good = await sm.create_manifest(store, project_key=ROOT, name="good", rows=ROWS)
    await _raw(store, "INSERT INTO sample_manifests (manifest_id, project_root_id, name, created_at) "
                      "VALUES ('sm-bad', (SELECT root_id FROM roots WHERE abs_path = ?), 'bad', '2026-01-01')", ROOT)
    await _raw(store, "INSERT INTO sample_manifest_versions (manifest_id, version, status, origin, rows_json, "
                      "plexes_json, content_hash, created_at) VALUES ('sm-bad', 1, 'confirmed', 'user', '{\"oops\": 1}', '{}', 'h', 'x')")
    listing = {m["name"]: m for m in await sm.list_manifests(store, ROOT)}
    assert listing["bad"]["latest"]["corrupt"] is True and listing["bad"]["latest"]["n_rows"] is None
    assert listing["good"]["latest"]["n_rows"] == 3
    with pytest.raises(sm.ManifestError) as ei:
        await sm.resolve_ref(store, {"manifest_id": "sm-bad", "version": 1})
    assert ei.value.code == "SAMPLES_REF_INVALID"
    await sm.resolve_ref(store, {"manifest_id": good["manifest_id"], "version": 1})


async def test_two_writers_cannot_both_take_the_same_version_number(store) -> None:
    m = await sm.create_manifest(store, project_key=ROOT, name="n", rows=ROWS)
    mine = [row(f"x{i}.raw", sample_key=f"X{i}") for i in range(2)]
    results = await asyncio.gather(
        *[sm.create_version(store, m["manifest_id"], base_version=1, rows=ROWS + [r]) for r in mine],
        return_exceptions=True)
    ok = [r for r in results if isinstance(r, dict)]
    bad = [r for r in results if isinstance(r, sm.ManifestError)]
    assert len(ok) == 1 and len(bad) == 1 and bad[0].code == "MANIFEST_VERSION_CONFLICT"


async def test_check_doc_refs_judges_only_a_changed_reference(store) -> None:
    m = await sm.create_manifest(store, project_key=ROOT, name="n", rows=ROWS)
    good = {"manifest_id": m["manifest_id"], "version": 1, "excluded": []}
    gone = {"manifest_id": "sm-gone", "version": 1, "excluded": []}
    doc = lambda ref: {"tabs": [{"tab_id": "t", "panel": "bottom-up", "samples": ref}]}   # noqa: E731
    await sm.check_doc_refs(store, doc(good), None)
    with pytest.raises(sm.ManifestError):
        await sm.check_doc_refs(store, doc(gone), doc(good))
    await sm.check_doc_refs(store, doc(gone), doc(gone))                # unchanged: a whole-document write goes on


# ── exchange formats ────────────────────────────────────────────────────────

FP = ("D:\\data\\itraq_1.mzML\texp1\t1\tDDA\n"
      "D:\\data\\itraq_2.mzML\texp1\t2\tDDA\n"
      "D:\\data\\ctl.mzML\texp2\t1\tDDA")        # FragPipe: no newline at the end


def test_a_fragpipe_manifest_goes_in_and_comes_out_byte_for_byte() -> None:
    rows, plexes, fmt = sio.parse(FP)
    assert fmt == "fragpipe" and plexes == {}
    nrows, _, _ = sm.prepare(rows, plexes, "/elsewhere")
    assert [r["sample_key"] for r in nrows] == ["itraq_1", "itraq_2", "ctl"]
    assert nrows[0]["condition"] == "exp1" and nrows[0]["bio_rep"] == "1"
    assert sio.export_fragpipe(nrows, "/elsewhere") == FP


def test_a_fragpipe_manifest_whose_runs_share_a_name_is_refused_not_renamed() -> None:
    rows, _, _ = sio.parse("/a/x/S1.mzML\te\t1\tDDA\n/a/y/S1.mzML\te\t2\tDDA")
    assert "SAMPLE_KEY_DUPLICATE" in codes(rows)


def test_samples_tsv_round_trips_with_plexes() -> None:
    plexes = {"p1": {"brand": "TMT", "channels": ["126", "127N"], "reference": "126", "samples": {"126": "ref"}}}
    rows = [row("a.raw", sample_key="样本1", experiment="e1", condition="treated", bio_rep="1",
                tech_rep="2", fraction="3", plex="p1", data_type="DDA"),
            row("b.raw", sample_key="S.2", experiment="e1", plex="p1")]
    n1, p1, h1 = sm.prepare(rows, plexes, ROOT)
    text = sio.export_samples_tsv(n1, p1)
    r2, pl2, _ = sio.parse(text)
    n2, p2, h2 = sm.prepare(r2, pl2, ROOT)
    assert h1 == h2 and n1 == n2 and p1 == p2


def test_samples_tsv_columns_by_name_comments_and_the_refusals() -> None:
    rows, _, fmt = sio.parse("# a note\r\nfile\tsample_key\r\n\r\na.raw\tS1\r\nb.raw\t\r\n")
    assert fmt == "samples.tsv" and rows == [{"file": "a.raw", "sample_key": "S1"}, {"file": "b.raw", "sample_key": ""}]
    assert [r["sample_key"] for r in sm.prepare(rows, None, ROOT)[0]] == ["S1", "b"]
    for bad, why in [("file\tcolour\na.raw\tred", "未知列"), ("file\tsample_key\na.raw", "列"),
                     ("a.raw\tS1", "无法识别"), ("", "空")]:
        with pytest.raises(sm.ManifestError) as ei:
            sio.parse(bad)
        assert why in ei.value.message, (bad, ei.value.message)


@pytest.mark.parametrize("bom", [False, True])
@pytest.mark.parametrize("enc", ["utf-8", "gbk"])
def test_decoding_bom_and_gbk_valid_and_cut(bom: bool, enc: str) -> None:
    text = "file\tsample_key\n数据/样本一.raw\t样本一\n"
    data = text.encode(enc)
    if bom and enc == "utf-8":
        data = b"\xef\xbb\xbf" + data
    assert sio.decode_bytes(data) == text
    cut = data[: data.rindex("一".encode(enc)) + 1]      # ends inside the last character
    with pytest.raises(sm.ManifestError) as ei:
        sio.decode_bytes(cut)
    assert ei.value.code == "SAMPLES_DECODE"           # refused, never read with replacement characters


def test_an_import_with_one_bad_line_writes_nothing_and_names_the_line() -> None:
    with pytest.raises(sm.ManifestError) as ei:
        sio.parse("file\tsample_key\na.raw\tS1\nb.raw\n")
    assert ei.value.errors[0]["row"] == 3


# ── fix1: experiment charset, key keeps Unicode, REPLACE/trace-column freeze, dedupe ──────

@pytest.mark.parametrize("exp", ["对照组", "a b", "_x", "a/b", "x."])
def test_experiment_is_ascii_like_the_downstream_name_rule(exp: str) -> None:
    from topdown_agent.runtime.samples import _EXPERIMENT_NAME
    assert not _EXPERIMENT_NAME.fullmatch(exp) or exp == "x."   # "x." is the one the downstream accepts
    assert "EXPERIMENT_INVALID" in codes([row("a.raw", sample_key="S1", experiment=exp)])


@pytest.mark.parametrize("exp", ["e1", "ctrl.1", "A,B+c-d"])
def test_experiment_accepts_the_ascii_set(exp: str) -> None:
    assert codes([row("a.raw", sample_key="S1", experiment=exp)]) == []


def test_sample_key_still_allows_chinese() -> None:
    assert codes([row("a.raw", sample_key="对照.重复2", experiment="e1")]) == []


@pytest.mark.parametrize("col,val", [("confirmed_at", "x"), ("decided_by", "agent-shell"), ("note", "x")])
async def test_trace_columns_freeze_once_decided(store, col: str, val: str) -> None:
    m = await sm.create_manifest(store, project_key=ROOT, name="n", rows=ROWS)       # confirmed
    with pytest.raises(sqlite3.DatabaseError):
        await _raw(store, f"UPDATE sample_manifest_versions SET {col} = ? WHERE manifest_id = ?", val, m["manifest_id"])


async def test_insert_or_replace_cannot_overwrite_a_version_or_a_manifest(store) -> None:
    m = await sm.create_manifest(store, project_key=ROOT, name="n", rows=ROWS)
    mid = m["manifest_id"]
    with pytest.raises(sqlite3.DatabaseError):
        await _raw(store, "INSERT OR REPLACE INTO sample_manifest_versions (manifest_id, version, status, origin, "
                          "rows_json, plexes_json, content_hash, created_at) VALUES (?, 1, 'confirmed', 'user', "
                          "'[]', '{}', 'x', 'x')", mid)
    with pytest.raises(sqlite3.DatabaseError):
        await _raw(store, "INSERT OR REPLACE INTO sample_manifests (manifest_id, project_root_id, name, created_at) "
                          "VALUES (?, (SELECT root_id FROM roots WHERE abs_path = ?), 'other', 'x')", mid, ROOT)
    with pytest.raises(sqlite3.DatabaseError):
        await _raw(store, "INSERT OR REPLACE INTO sample_manifests (manifest_id, project_root_id, name, created_at) "
                          "VALUES ('new-id', (SELECT root_id FROM roots WHERE abs_path = ?), 'n', 'x')", ROOT)
    v = await sm.get_version(store, mid, 1)
    assert v["status"] == "confirmed" and len(v["rows"]) == 3


async def test_a_users_identical_content_confirms_the_agents_proposal(store) -> None:
    m = await sm.create_manifest(store, project_key=ROOT, name="n", rows=ROWS, origin="agent")
    assert m["status"] == "proposed"
    again = await sm.create_version(store, m["manifest_id"], base_version=1, rows=ROWS, origin="user", actor="alice")
    assert again["version"] == 1 and again["status"] == "confirmed" and again["created"] is False
    v = await sm.get_version(store, m["manifest_id"], 1)
    assert v["status"] == "confirmed" and v["decided_by"] == "alice" and v["confirmed_at"]


async def test_an_agents_identical_content_does_not_confirm_its_own_proposal(store) -> None:
    m = await sm.create_manifest(store, project_key=ROOT, name="n", rows=ROWS, origin="agent")
    again = await sm.create_version(store, m["manifest_id"], base_version=1, rows=ROWS, origin="agent")
    assert again["status"] == "proposed" and again["created"] is False
