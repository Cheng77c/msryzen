"""P3-C1: one data-kinds table; the upload whitelist and the backend spectra
typing are derived from it, and /uploads keeps the user's file name."""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from topdown_agent.api import uploads
from topdown_agent.data_kinds import TABLE_PATH, data_kinds, spectra_types, upload_extensions
from topdown_agent.service import binding

ROOT = Path(__file__).resolve().parents[2]
EXT_LITERAL = re.compile(r"^\.[A-Za-z0-9]{1,8}$")
# Not a data kind: the server's own scratch directory name inside the upload root.
NOT_KINDS = {".chunks"}


def _table_exts() -> set[str]:
    return {e.lower() for k in data_kinds() for e in k.extensions}


def test_table_is_well_formed() -> None:
    kinds = [k.kind for k in data_kinds()]
    assert len(kinds) == len(set(kinds))
    exts = [e.lower() for k in data_kinds() for e in k.extensions]
    assert len(exts) == len(set(exts)), "an extension belongs to exactly one kind"
    assert all(EXT_LITERAL.match(e) for e in exts)
    assert all(k.extensions and k.description for k in data_kinds())


def test_upload_whitelist_is_derived_from_the_table() -> None:
    assert uploads.ALLOWED_EXTENSIONS == upload_extensions() == _table_exts()


def test_backend_spectra_typing_is_derived_from_the_table() -> None:
    assert binding._RAW_TYPES == spectra_types()
    for k in data_kinds():
        for ext in k.extensions:
            want = k.kind if k.spectra else "file"
            assert binding.raw_type_of(f"sample{ext}") == want
            assert binding.raw_type_of(f"SAMPLE{ext.upper()}") == want


@pytest.mark.parametrize("ext", sorted(_table_exts()))
def test_every_table_extension_is_accepted_by_upload(api_client: TestClient, ext: str) -> None:
    r = api_client.post("/uploads", files={"file": (f"sample{ext}", b"x", "application/octet-stream")})
    assert r.status_code == 200, r.text


def test_extension_outside_the_table_is_refused(api_client: TestClient) -> None:
    r = api_client.post("/uploads", files={"file": ("a.exe", b"x", "application/octet-stream")})
    assert r.status_code == 400


def _literals(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {n.value for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and EXT_LITERAL.match(n.value)}


@pytest.mark.parametrize("src", ["topdown_agent/api/uploads.py", "topdown_agent/service/binding.py"])
def test_no_private_extension_list_in_backend_sources(src: str) -> None:
    stray = {v for v in _literals(ROOT / src) if v.lower() not in NOT_KINDS}
    assert not stray, f"{src} lists extensions of its own: {sorted(stray)}; they belong in {TABLE_PATH.name}"


def test_no_private_extension_list_in_frontend_slots() -> None:
    text = (ROOT / "agent-chat-ui/src/components/thread/panels/workbench/lib/dataSlots.ts").read_text(encoding="utf-8")
    stray = set(re.findall(r"""["'](\.[A-Za-z0-9]{1,8})["']""", text))
    assert not stray, f"dataSlots.ts lists extensions of its own: {sorted(stray)}"


# Sources outside the three derived places that still name extensions. Each is a
# SUBSET of the table, not a copy: a consumer lists only the kinds its own tool or
# widget accepts (e.g. msconvert takes no fasta), so equality would be wrong. What
# must hold is that nothing here names a data kind the table does not know. Extras
# are per-file and are tool outputs or logs, never data a user brings.
SUBSET_SOURCES = {
    "agent-chat-ui/src/components/thread/panels/bottom-up/plugins/dataReqs.ts": set(),
    "agent-chat-ui/src/components/thread/sweeps-panel/start-sweep-form.tsx": set(),
    "agent-chat-ui/src/components/thread/panels/workbench/WorkbenchPanel.tsx": set(),
    "topdown_agent/workspace/__init__.py": {".log", ".out", ".err"},
    "topdown_agent/agent/tools/run_workflow.py": set(),
    "topdown_agent/templates/semantic_preflight.py": set(),
    "topdown_agent/service/hookkit.py": {".meta", ".pbf"},
}


@pytest.mark.parametrize("src", sorted(SUBSET_SOURCES))
def test_private_extension_lists_are_subsets_of_the_table(src: str) -> None:
    text = (ROOT / src).read_text(encoding="utf-8")
    named = {e.lower() for e in re.findall(r"""["'](\.[A-Za-z0-9]{1,8})["']""", text)}
    stray = named - _table_exts() - SUBSET_SOURCES[src]
    assert not stray, f"{src} names extensions the table does not know: {sorted(stray)}"


# ── file names ──────────────────────────────────────────────────────────────

def test_chinese_name_is_kept(api_client: TestClient) -> None:
    r = api_client.post("/uploads", files={"file": ("样本 一号.mzML", b"x", "application/octet-stream")})
    assert r.status_code == 200
    assert r.json()["filename"] == "样本 一号.mzML"
    assert Path(r.json()["path"]).name == "样本 一号.mzML"


def test_two_chinese_names_do_not_collapse_into_one(api_client: TestClient) -> None:
    a = api_client.post("/uploads", files={"file": ("样本一.mzML", b"A", "application/octet-stream")}).json()
    b = api_client.post("/uploads", files={"file": ("样本二.mzML", b"B", "application/octet-stream")}).json()
    assert a["filename"] != b["filename"]
    assert Path(a["path"]).read_bytes() == b"A" and Path(b["path"]).read_bytes() == b"B"


@pytest.mark.parametrize("raw,expected", [
    ("../../etc/x.mzML", "x.mzML"),
    ("C:\\Users\\me\\run 1.raw", "run 1.raw"),
    ('a<b>:c"d|e?f*.txt', "a_b__c_d_e_f_.txt"),
])
def test_unsafe_parts_are_stripped_not_the_name(raw: str, expected: str) -> None:
    assert uploads._sanitize_filename(raw) == expected


def _chunked(client: TestClient, name: str, parts: list[bytes], upload_id: str | None = None):
    r = None
    for i, part in enumerate(parts):
        data = {"chunk": str(i), "totalChunks": str(len(parts)), "filename": name}
        if upload_id:
            data["uploadId"] = upload_id
        r = client.post("/uploads", files={"file": ("p", part, "application/octet-stream")}, data=data)
        if r.status_code == 200:
            upload_id = r.json()["uploadId"]
    return r, upload_id


def test_same_name_in_one_upload_is_a_conflict_not_an_overwrite(api_client: TestClient) -> None:
    r1, uid = _chunked(api_client, "样本.raw", [b"first-", b"file"])
    assert r1.status_code == 200
    first = Path(r1.json()["path"])
    r2, _ = _chunked(api_client, "样本.RAW", [b"second"], upload_id=uid)   # same name, other case
    assert r2.status_code == 409
    assert r2.json()["code"] == "filename_conflict"
    assert first.read_bytes() == b"first-file"
    assert sorted(p.name for p in first.parent.iterdir()) == ["样本.raw"]   # no renamed copy either
    assert not (first.parent.parent / ".chunks" / uid).exists()


def test_single_shot_same_name_twice_keeps_both(api_client: TestClient) -> None:
    a = api_client.post("/uploads", files={"file": ("样本.fasta", b"A", "application/octet-stream")}).json()
    b = api_client.post("/uploads", files={"file": ("样本.fasta", b"B", "application/octet-stream")}).json()
    assert a["path"] != b["path"]
    assert Path(a["path"]).read_bytes() == b"A" and Path(b["path"]).read_bytes() == b"B"
    assert a["filename"] == b["filename"] == "样本.fasta"


# ── file-name length is bytes, not characters ───────────────────────────────

def _name_of_bytes(n: int) -> str:
    """A '.mzML' name that is exactly n UTF-8 bytes, stem made of 3-byte characters."""
    stem = n - len(".mzML")
    return "样" * (stem // 3) + "a" * (stem % 3) + ".mzML"


@pytest.mark.parametrize("chunked", [False, True])
def test_one_hundred_chinese_characters_are_refused_in_writing(api_client: TestClient, chunked: bool) -> None:
    data = {"chunk": 0, "totalChunks": 1, "uploadId": "u1"} if chunked else {}
    r = api_client.post("/uploads", data=data,
                        files={"file": ("样" * 100 + ".mzML", b"x", "application/octet-stream")})
    assert r.status_code == 400
    assert "文件名过长" in r.json()["error"] and "字节" in r.json()["error"] and "缩短" in r.json()["error"]


def test_name_of_exactly_255_bytes_is_kept_and_256_is_refused(api_client: TestClient) -> None:
    ok = api_client.post("/uploads", files={"file": (_name_of_bytes(255), b"x", "application/octet-stream")})
    assert ok.status_code == 200 and len(ok.json()["filename"].encode()) == 255
    assert api_client.post("/uploads", files={"file": (_name_of_bytes(256), b"x", "a/b")}).status_code == 400


def test_a_disk_refusal_is_a_written_error_not_a_500_crash(api_client: TestClient, monkeypatch) -> None:
    def boom(*a, **k):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(uploads, "_store_single", boom)
    r = api_client.post("/uploads", files={"file": ("a.mzML", b"x", "application/octet-stream")})
    assert r.status_code == 500 and "文件写入失败" in r.json()["error"]
