"""P2-Q4 fix round 3 through the real entries: a rewrite of a key several parameters render
(``digest_mass_range``) goes through preflight (the record itself is checked in tests/runtime/test_p2q4_fix3.py); one that cannot be rendered is
refused."""
from __future__ import annotations

from fastapi.testclient import TestClient

from tests.api.test_p07_submit_refusals import _thread
from tests.api.test_p2q4_fix2 import _fragger_body


def test_a_rewrite_of_the_mass_range_passes_preflight(api_client: TestClient) -> None:
    ws = _thread(api_client, "t-fix3-range")
    pre = api_client.post("/dag/preflight", json=_fragger_body(
        "t-fix3-range", ws, "digest_mass_range = 600 4000")).json()
    assert "PARAM_EXTRA_CONFLICT" not in [e["code"] for e in pre["errors"]], pre
    assert pre["valid"] is True, pre


def test_a_rewrite_of_a_key_no_parameter_stands_for_is_not_refused(api_client: TestClient) -> None:
    ws = _thread(api_client, "t-fix3-key")
    pre = api_client.post("/dag/preflight", json=_fragger_body(
        "t-fix3-key", ws, "precursor_mass_lower = -50")).json()
    assert "PARAM_EXTRA_CONFLICT" not in [e["code"] for e in pre["errors"]], pre
    assert pre["valid"] is True, pre


def test_a_range_that_contradicts_its_parameter_is_refused_at_submission(api_client: TestClient) -> None:
    ws = _thread(api_client, "t-fix3-clash")
    body = _fragger_body("t-fix3-clash", ws, "digest_mass_range = 600 4000")
    next(s for s in body["steps"] if s["tool"] == "msfragger-closed")["params"]["digest_min_mass"] = 700.0
    sub = api_client.post("/dag/submit", json=body)
    assert sub.status_code == 400 and "PARAM_EXTRA_CONFLICT" in sub.text, sub.text


# ── sync with R1-PROD PD-2: "the refused files are the one thing in the way" sees the params check

def _with_cut_file(api_client: TestClient, tid: str, extra: str) -> dict:
    from tests.api.test_p07_submit_refusals import HEAD
    ws = _thread(api_client, tid)
    body = _fragger_body(tid, ws, extra)
    cut = ws / "cut.mzML"
    cut.write_bytes(HEAD)
    body["raw_paths"].append(str(cut))
    body["submitting"] = True
    r = api_client.post("/dag/preflight", json=body)
    assert r.status_code == 400, r.text
    return r.json()


def test_a_cut_file_with_an_unrenderable_extra_param_cannot_be_resubmitted_by_dropping_the_file(
        api_client: TestClient) -> None:
    out = _with_cut_file(api_client, "t-sync-conflict", "digest_mass_range = 500")
    codes = [e["code"] for e in out["errors"]]
    assert "INPUT_TRUNCATED" in codes and "PARAM_EXTRA_CONFLICT" in codes, out
    assert out["bad_files"] and out["resubmit_without_bad_files"] is False, out


def test_a_cut_file_with_a_legal_extra_param_rewrite_can_be_resubmitted(api_client: TestClient) -> None:
    out = _with_cut_file(api_client, "t-sync-legal", "digest_mass_range = 600 4000")
    codes = [e["code"] for e in out["errors"]]
    assert "PARAM_EXTRA_CONFLICT" not in codes and "INPUT_TRUNCATED" in codes, out
    assert out["resubmit_without_bad_files"] is True, out
