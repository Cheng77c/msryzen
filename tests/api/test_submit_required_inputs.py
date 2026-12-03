"""A submission whose later step needs an input nothing will supply is refused up front (DEC-357 R2).

The second stage of a two-stage workflow reads a sequence database. The run is given spectra
only. Before, it was accepted and the stage failed once the first had finished; now the
submission names the step and the missing binding. An input that an earlier stage produces
is still accepted."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from tests.api.test_p07_submit_refusals import _good, _thread

_FIRST = {"step_id": "decon", "tool": "topfd"}
_SECOND = {"step_id": "search", "tool": "toppic"}


def _body(tid: str, steps: list[dict], edges: list[dict], datasets: list[Path]) -> dict:
    return {"thread_id": tid, "steps": steps, "edges": edges,
            "raw_paths": [str(p) for p in datasets]}


def _two_stage(tid: str, datasets: list[Path]) -> dict:
    return _body(tid, [_FIRST, _SECOND], [{"from": "decon", "to": "search"}], datasets)


def test_a_later_step_needing_a_fasta_is_refused_when_only_spectra_are_given(
        api_client: TestClient) -> None:
    ws = _thread(api_client, "t-req-1")
    resp = api_client.post("/dag/submit", json=_two_stage("t-req-1", [_good(ws)]))
    assert resp.status_code != 200, resp.text
    text = resp.text
    assert "search" in text and "database" in text and "MISSING_INPUT" in text
    assert ".fasta" in text and "datasets" in text


def test_the_same_workflow_with_a_fasta_among_the_datasets_is_accepted(
        api_client: TestClient) -> None:
    ws = _thread(api_client, "t-req-2")
    fasta = ws / "db.fasta"
    fasta.write_text(">p1\nMKTAYIAKQR\n")
    resp = api_client.post("/dag/submit", json=_two_stage("t-req-2", [_good(ws), fasta]))
    assert resp.status_code == 200, resp.text


def test_inputs_the_earlier_stages_produce_are_accepted(api_client: TestClient) -> None:
    ws = _thread(api_client, "t-req-3")
    fasta = ws / "db.fasta"
    fasta.write_text(">p1\nMKTAYIAKQR\n")
    steps = [{"step_id": "convert", "tool": "msconvert"}, _FIRST, _SECOND]
    edges = [{"from": "convert", "to": "decon"}, {"from": "decon", "to": "search"}]
    resp = api_client.post("/dag/submit", json=_body("t-req-3", steps, edges, [_good(ws), fasta]))
    assert resp.status_code == 200, resp.text
