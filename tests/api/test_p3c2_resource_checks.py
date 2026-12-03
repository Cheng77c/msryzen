"""G3-5 through the plan: ``/dag/preflight`` and ``/dag/submit`` give one conclusion on the
reference files (P3-C2). A malformed PTM file, FASTA or annotation is refused by both, naming
the file and the line; a domain finding is a warning in the preflight and the run goes on."""
from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from topdown_agent.service.resource_check import HINT_CODES
from tests.api.test_p07_submit_refusals import _good, _jobs, _thread


def _body(tid: str, ws: Path, tool: str, params: dict | None = None, **extra) -> dict:
    return {"thread_id": tid, "steps": [{"step_id": "a", "tool": tool, "params": params or {}}],
            "edges": [], "raw_paths": [str(_good(ws))], **extra}


def _both(client: TestClient, body: dict):
    return client.post("/dag/preflight", json=body), client.post("/dag/submit", json=body)


def _codes(pre, sub) -> tuple[set[str], str]:
    j = sub.json()
    return ({e["code"] for e in pre.json().get("errors", [])},
            j.get("message", "") + " " + " ".join(j.get("codes") or []))


CASES = {
    "fasta_empty_record": ("msconvert", {}, "fasta", ">sp|P1|A\n>sp|P2|B\nMSTN\n",
                           "FASTA_INVALID", "db.fasta", "第 1 行"),
    "fasta_illegal_chars": ("msconvert", {}, "fasta", ">sp|P1|A\nMKV12$\n",
                            "FASTA_INVALID", "db.fasta", "第 2 行"),
    "fasta_no_header": ("msconvert", {}, "fasta", "MKVLAAG\n", "FASTA_INVALID", "db.fasta", "第 1 行"),
    "ptm_five_columns": ("toppic", {"variable_ptm_file_name": "@"}, "ptm",
                         "Acetyl,42.010565,K,N-term\n", "PTM_FILE_INVALID", "ptm.txt", "第 1 行"),
    "ptm_fixed_mod_file": ("toppic", {"fixed_mod": "@"}, "ptm",
                           "Carbamidomethyl,57.02,C,sideways,4\n", "PTM_FILE_INVALID", "ptm.txt", "第 1 行"),
    "ptm_mod_file_B": ("toppic", {"mod_file_name": "@"}, "ptm",
                       "# c\nPhospho,abc,STY,any,21\n", "PTM_FILE_INVALID", "ptm.txt", "第 2 行"),
    "annotation_one_column": ("tmtintegrator", {}, "annotation", "126\n127N\n",
                              "ANNOTATION_INVALID", "annot.tsv", "第 1 行"),
    "annotation_comma": ("tmtintegrator", {}, "annotation", "126,ctrl\n127N,treat\n",
                         "ANNOTATION_INVALID", "annot.tsv", "第 1 行"),
    "annotation_three_columns": ("tmtintegrator", {}, "annotation", "126 ctrl 1\n",
                                 "ANNOTATION_INVALID", "annot.tsv", "第 1 行"),
}
_NAMES = {"fasta": "db.fasta", "ptm": "ptm.txt", "annotation": "annot.tsv"}


def _request(ws: Path, tid: str, case: str, text: str | None = None):
    tool, params, kind, body_text, *_ = CASES[case]
    f = ws / _NAMES[kind]
    f.write_text(body_text if text is None else text)
    params = {k: (str(f) if v == "@" else v) for k, v in params.items()}
    extra = {"fasta_path": str(f)} if kind == "fasta" else {}
    if kind == "annotation":
        params["annotation_file"] = str(f)
    return _body(tid, ws, tool, params, **extra)


@pytest.mark.parametrize("case", list(CASES))
def test_a_malformed_reference_file_is_refused_by_preflight_and_submit(api_client: TestClient, case: str) -> None:
    tid = f"t-rc-{case}"
    ws = _thread(api_client, tid)
    *_, code, fname, line = CASES[case]
    pre, sub = _both(api_client, _request(ws, tid, case))
    pre_codes, sub_text = _codes(pre, sub)
    assert code in pre_codes, pre.json()
    msg = next(e["message"] for e in pre.json()["errors"] if e["code"] == code)
    assert fname in msg and line in msg and "TopPIC" not in msg.split("：", 1)[0], msg
    assert sub.status_code == 400 and code in sub_text and fname in sub_text, sub.text
    assert _jobs(ws) == []


def test_wellformed_reference_files_are_accepted(api_client: TestClient) -> None:
    ws = _thread(api_client, "t-rc-ok")
    f = ws / "db.fasta"
    f.write_text(">sp|P1|A\nMKVLAAG\n>sp|P2|B\nMSTNPK\n")
    pre, sub = _both(api_client, _body("t-rc-ok", ws, "msconvert", fasta_path=str(f)))
    assert pre.json()["valid"] is True and not {w["code"] for w in pre.json()["warnings"]} & set(HINT_CODES) and sub.status_code == 200, sub.text


def test_a_domain_finding_is_a_hint_and_the_run_goes_on(api_client: TestClient) -> None:
    ws = _thread(api_client, "t-rc-hint")
    f = ws / "db.fasta"
    f.write_text(">P1\nMKV\n>P1\nMSTN\n")           # duplicate ID: well formed
    pre, sub = _both(api_client, _body("t-rc-hint", ws, "msconvert", fasta_path=str(f)))
    j = pre.json()
    assert j["valid"] is True and "FASTA_DUPLICATE_ID" in {w["code"] for w in j["warnings"]}, j
    assert sub.status_code == 200 and _jobs(ws), sub.text
    # the same hint reaches the agent: the submission's reference carries it
    assert "重复" in sub.json()["pre_ref"].get("resource_notes", ""), sub.json()


def test_the_check_runs_off_the_event_loop(api_client: TestClient, monkeypatch) -> None:
    import threading
    from topdown_agent.service import resource_check as rc
    seen: list[str] = []
    real = rc.check_fasta
    monkeypatch.setattr(rc, "check_fasta", lambda *a, **k: (seen.append(threading.current_thread().name), real(*a, **k))[1])
    ws = _thread(api_client, "t-rc-thr")
    f = ws / "db.fasta"
    f.write_text(">P1\nMKV\n")
    _both(api_client, _body("t-rc-thr", ws, "msconvert", fasta_path=str(f)))
    assert seen and all(n != "MainThread" for n in seen)
