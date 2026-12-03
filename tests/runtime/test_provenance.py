"""A finished run leaves an RO-Crate beside its outputs (design §10.5)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from topdown_agent.runtime import identity, provenance
from topdown_agent.runtime.run_records import write_json_atomic, write_manifest

PROFILE = "https://w3id.org/ro/wfrun/process/0.6"
RAW = b"spectra"


def _node(base: Path, step_id: str, node_id: str, tool: str, *, status: str,
          inputs: list[Path], outputs: list[str], binary: Path) -> Path:
    d = base / step_id
    d.mkdir(parents=True)
    for name in outputs:
        (d / name).write_text(name)
    obs_outputs = [{"path": str(d / n), "exists": True, "kind": "file"} for n in outputs]
    manifest = write_manifest(d, "r1", identity.build_manifest(
        "r1", str(binary), [str(p) for p in inputs], obs_outputs))
    write_json_atomic(d / ".run" / "execution.json", {
        "manifest": manifest,
        "binary": str(binary),
        "inputs": [str(p) for p in inputs],
        "argv": [tool, *map(str, inputs)],
        "params_effective": {"threads": 2, "mode": "fast"},
        "observation": {
            "env": {"tool_version": "1.2"},
            "outputs": [{"path": str(d / n), "exists": True, "kind": "file"} for n in outputs]
                       + [{"path": str(d / ".run" / "status.json"), "exists": True}],
        },
    })
    write_json_atomic(d / ".run" / "status.json", {
        "status": status, "tool": tool, "node_id": node_id,
        "started_at": "2026-09-11T00:00:00+00:00", "finished_at": "2026-09-11T00:01:00+00:00",
        "error_message": "boom" if status == "FAILED" else None,
    })
    return d


def make_two_step_run(root: Path) -> Path:
    """s1 (alpha, completed) reads a raw file outside the run; s2 (beta, failed)
    reads s1's output."""
    raw = root / "raw" / "sample.mzML"
    raw.parent.mkdir(parents=True)
    raw.write_bytes(RAW)
    binary = root / "bin" / "alpha"
    binary.parent.mkdir()
    binary.write_bytes(b"#!alpha")
    base = root / "wf__abcd1234"
    s1 = _node(base, "s1", "n1", "alpha", status="COMPLETED",
               inputs=[raw], outputs=["a.out"], binary=binary)
    s2 = _node(base, "s2", "n2", "beta", status="FAILED",
               inputs=[s1 / "a.out"], outputs=[], binary=root / "bin" / "missing")
    write_json_atomic(base / ".run" / "run.json", {
        "job_group_id": "abcd1234ffff", "template_id": "wf",
        "started_at": "2026-09-11T00:00:00+00:00", "finished_at": "2026-09-11T00:02:00+00:00",
        "failed_at": "s2",
        "steps": [
            {"step_id": "s1", "tool": "alpha", "status": "COMPLETED", "node_id": "n1",
             "output_dir": str(s1)},
            {"step_id": "s2", "tool": "beta", "status": "FAILED", "node_id": "n2",
             "output_dir": str(s2), "error": "boom"},
        ],
    })
    return base


def _refs(obj: Any) -> list[str]:
    """Every `{"@id": ...}` reference anywhere in a JSON-LD value."""
    if isinstance(obj, list):
        return [r for item in obj for r in _refs(item)]
    if isinstance(obj, dict):
        if set(obj) == {"@id"}:
            return [obj["@id"]]
        return [r for v in obj.values() for r in _refs(v)]
    return []


def assert_references_resolve(crate: dict) -> None:
    graph = crate["@graph"]
    ids = [e["@id"] for e in graph]
    assert len(ids) == len(set(ids)), "duplicate @id"
    dangling = {r for e in graph for r in _refs(e)
                if r not in ids and r != "https://w3id.org/ro/crate/1.1"}
    assert not dangling, dangling


def test_a_two_step_run_becomes_a_process_run_crate(tmp_path: Path) -> None:
    base = make_two_step_run(tmp_path)
    path = provenance.write_crate(base)
    assert path == base / "ro-crate-metadata.json"
    crate = json.loads(path.read_text())
    assert crate["@context"] == "https://w3id.org/ro/crate/1.1/context"
    assert_references_resolve(crate)
    by_id = {e["@id"]: e for e in crate["@graph"]}

    assert by_id["ro-crate-metadata.json"]["about"] == {"@id": "./"}
    root = by_id["./"]
    assert root["@type"] == "Dataset" and root["name"] == "wf"
    assert root["conformsTo"] == {"@id": PROFILE}

    actions = [e for e in crate["@graph"] if e["@type"] == "CreateAction"]
    assert [a["@id"] for a in actions] == ["#run-n1", "#run-n2"]
    assert root["mentions"] == [{"@id": "#run-n1"}, {"@id": "#run-n2"}]
    ok, bad = by_id["#run-n1"], by_id["#run-n2"]
    assert ok["actionStatus"] == "http://schema.org/CompletedActionStatus"
    assert bad["actionStatus"] == "http://schema.org/FailedActionStatus"
    assert bad["error"] == "boom" and "error" not in ok
    assert ok["startTime"] == "2026-09-11T00:00:00+00:00"
    assert ok["endTime"] == "2026-09-11T00:01:00+00:00"

    # Claimed outputs, relative to the crate; nothing under .run/.
    assert ok["result"] == [{"@id": "s1/a.out"}]
    assert root["hasPart"] == [{"@id": "s1/a.out"}]
    assert not any(".run/" in r for a in actions for r in _refs(a["result"]))

    # The raw input is referenced where it lies, with its checksum.
    raw_id = (tmp_path / "raw" / "sample.mzML").as_uri()
    assert {"@id": raw_id} in ok["object"]
    assert by_id[raw_id]["sha256"] == hashlib.sha256(RAW).hexdigest()
    assert by_id[raw_id]["contentSize"] == len(RAW)
    # s2 read s1's result: the same entity, which is what chains the steps.
    assert {"@id": "s1/a.out"} in bad["object"]

    values = {by_id[r["@id"]]["name"]: by_id[r["@id"]]["value"]
              for r in ok["object"] if by_id[r["@id"]]["@type"] == "PropertyValue"}
    assert values["threads"] == "2" and values["mode"] == "fast"
    assert json.loads(values["argv"]) == ["alpha", str(tmp_path / "raw" / "sample.mzML")]

    alpha = by_id[ok["instrument"]["@id"]]
    assert alpha["@type"] == "SoftwareApplication" and alpha["softwareVersion"] == "1.2"
    assert alpha["sha256"] == hashlib.sha256(b"#!alpha").hexdigest()
    assert "sha256" not in by_id[bad["instrument"]["@id"]]  # binary gone: key left out


def test_building_a_crate_hashes_no_file(tmp_path: Path, monkeypatch) -> None:
    """The digests are the ones taken when the run closed (its manifest)."""
    base = make_two_step_run(tmp_path)
    opened: list[str] = []

    def counting_open(path, *args, **kwargs):  # type: ignore[no-untyped-def]
        opened.append(str(path))
        return open(path, *args, **kwargs)

    monkeypatch.setattr(provenance, "open", counting_open, raising=False)
    provenance.build_crate(base)
    assert opened.count(str(tmp_path / "raw" / "sample.mzML")) == 0


def test_a_run_without_its_manifest_gets_no_crate_and_no_exception(tmp_path: Path) -> None:
    assert provenance.write_crate(tmp_path) is None
    assert not (tmp_path / "ro-crate-metadata.json").exists()


def test_a_node_outside_any_workflow_gets_its_own_crate(tmp_path: Path) -> None:
    base = make_two_step_run(tmp_path)
    path = provenance.write_node_crate(base / "s1")
    assert path == base / "s1" / "ro-crate-metadata.json"
    crate = json.loads(path.read_text())
    assert_references_resolve(crate)
    by_id = {e["@id"]: e for e in crate["@graph"]}
    assert [e["@id"] for e in crate["@graph"] if e["@type"] == "CreateAction"] == ["#run-n1"]
    assert by_id["#run-n1"]["result"] == [{"@id": "a.out"}]
    assert provenance.write_node_crate(tmp_path / "never-ran") is None
