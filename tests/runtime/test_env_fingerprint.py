"""P5-E1: environment fingerprint, whitelist and privacy (design §4.2-4.4)."""
from __future__ import annotations

import json
import os
import socket
import threading
from pathlib import Path

import pytest

from topdown_agent.runtime import env_fingerprint as fp
from topdown_agent.runtime import run_records

FAKE_KEY = "sk-FAKEKEY-0123456789abcdef"
FAKE_USER = "Zebrafish9"
FAKE_HOST = "LAB-PC7-secret"


@pytest.fixture(autouse=True)
def _fresh():
    fp._reset_for_tests()
    yield
    fp._reset_for_tests()


@pytest.fixture
def planted(monkeypatch):
    monkeypatch.setenv("TOPDOWN_FAKE_KEY", FAKE_KEY)
    monkeypatch.setenv("USERNAME", FAKE_USER)
    monkeypatch.setenv("USER", FAKE_USER)
    monkeypatch.setattr(socket, "gethostname", lambda: FAKE_HOST)
    monkeypatch.setattr("platform.node", lambda: FAKE_HOST)


def _leaky_sources(monkeypatch):
    """A collector that goes wrong: dumps the environment and the host name into its own group."""
    real_hw, real_sys = fp._hardware, fp._system
    monkeypatch.setattr(fp, "_hardware", lambda: {**real_hw(), "env": dict(os.environ),
                                                  "hostname": socket.gethostname(), "user": FAKE_USER})
    monkeypatch.setattr(fp, "_system", lambda: {**real_sys(), "node": socket.gethostname(),
                                                "environ_dump": json.dumps(dict(os.environ))})


def _run(node: Path) -> str:
    fp.write_node_env(node, tool={"name": "t", "version": "1", "source": "bundled",
                                  "program": f"/home/{FAKE_USER}/t", "size": 1, "mtime_ns": 2})
    return (node / ".run" / fp.ENV_FILE).read_text(encoding="utf-8")


def test_planted_secrets_never_appear(tmp_path, planted, monkeypatch):
    _leaky_sources(monkeypatch)
    text = _run(tmp_path / "n")
    for needle in (FAKE_KEY, FAKE_USER, FAKE_HOST, "environ_dump", "TOPDOWN_FAKE_KEY"):
        assert needle not in text


def test_17_without_whitelist_the_same_run_leaks(tmp_path, planted, monkeypatch):
    """Rule 17: the guard is only worth anything if removing it turns this red."""
    _leaky_sources(monkeypatch)
    monkeypatch.setattr(fp, "whitelist", lambda value, tree: value)
    text = _run(tmp_path / "n")
    assert FAKE_KEY in text and FAKE_HOST in text


def test_real_output_contains_only_whitelisted_keys(tmp_path, planted):
    text = _run(tmp_path / "n")
    doc = json.loads(text)
    assert fp.whitelist(doc, fp._TREE) == doc
    assert doc["tool"]["program"] == "~/t"            # the planted user is the home owner here
    for group in ("app", "system", "locale", "hardware", "storage", "runtimes", "packages"):
        assert group in doc["base"]
    assert "security" not in doc["base"]


def test_path_features_are_booleans_and_numbers_only(tmp_path):
    node = tmp_path / "项目 one"
    node.mkdir()
    (node / "x.txt").write_text("1")
    feats = fp.path_features(node)
    assert feats["non_ascii"] and feats["has_space"] and feats["has_cjk"]
    assert feats["longest_under_node"] >= len(str(node / "x.txt"))
    assert all(isinstance(v, (bool, int, str, type(None), dict)) for v in feats.values())
    assert "ascii_workdir_configured" not in feats
    assert "ascii_workdir_root_length" not in feats
    assert str(tmp_path) not in json.dumps(feats)


def test_unreadable_field_is_null_with_error_class(monkeypatch):
    def boom():
        raise PermissionError("nope")
    monkeypatch.setattr(fp, "_packages", boom)
    b = fp.compute_base()
    assert b["packages"] is None and b["errors"]["packages"] == "PermissionError"


def test_write_failure_never_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(run_records, "write_json_atomic", lambda *a, **k: (_ for _ in ()).throw(OSError("full")))
    fp.write_node_env(tmp_path / "n")           # must not raise
    monkeypatch.setattr(fp, "node_document", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    fp.write_node_env(tmp_path / "n")


def test_base_is_cached_and_recomputed_when_supply_generation_changes(monkeypatch):
    calls = []
    monkeypatch.setattr(fp, "compute_base", lambda ws=None: calls.append(1) or {"schema": 1})
    gen = [1]
    monkeypatch.setattr(fp, "_supply_generation", lambda: gen[0])
    fp.base(); fp.base()
    assert len(calls) == 1 and fp.ready_at() is not None
    gen[0] = 2
    fp.base()
    assert len(calls) == 2


def test_start_node_env_runs_off_the_calling_thread(tmp_path, monkeypatch):
    seen = {}
    real = fp.write_node_env
    def spy(*a, **k):
        seen["thread"] = threading.current_thread()
        return real(*a, **k)
    monkeypatch.setattr(fp, "write_node_env", spy)
    prog = tmp_path / "prog"
    prog.write_text("x")
    t = fp.start_node_env(tmp_path / "n", tool="toppic", version="1.8", program=str(prog), configured=True,
                         bundled_tools=frozenset())
    t.join(60)
    assert seen["thread"] is not threading.current_thread()
    doc = json.loads((tmp_path / "n" / ".run" / "env.json").read_text())
    assert doc["tool"]["name"] == "toppic" and doc["tool"]["source"] == "configured"
    assert doc["tool"]["size"] == 1


def test_tool_program_is_not_hashed(tmp_path):
    from topdown_agent.runtime.redaction import Redactor
    prog = tmp_path / "p"
    prog.write_bytes(b"abc")
    ident = fp.tool_identity("t", "1", str(prog), "installed", Redactor())
    assert set(ident) == {"name", "version", "source", "program", "size", "mtime_ns"}


def test_volume_of_a_node_directory_that_does_not_exist_yet(tmp_path):
    vol = fp._volume(str(tmp_path / "not" / "yet" / "there"))
    assert vol["total"] > 0 and vol["drive_type"] in ("fixed", "network")
    assert fp.path_features(tmp_path / "not" / "yet")["drive_type"] is not None


@pytest.mark.parametrize("stage", ["redactor", "resolve", "bundle", "identity"])
def test_worker_initialization_failure_is_contained(tmp_path, monkeypatch, caplog, stage):
    from topdown_agent.service import tool_supply

    uncaught = []
    writes = []

    def boom(*args, **kwargs):
        raise ValueError("synthetic initialization failure")

    with monkeypatch.context() as patch:
        patch.setattr(threading, "excepthook", uncaught.append)
        patch.setattr(fp, "write_node_env", lambda *a, **k: writes.append(1))
        patch.setattr(tool_supply, "is_bundled", lambda *a: False)
        if stage == "redactor":
            patch.setattr(fp.Redactor, "from_env", boom)
        elif stage == "resolve":
            patch.setattr(fp.Path, "resolve", boom)
        elif stage == "bundle":
            patch.setattr(tool_supply, "is_bundled", boom)
        # A NUL in program exercises the actual tool_identity/os.stat ValueError.
        program = "bad\x00program" if stage == "identity" else None
        thread = fp.start_node_env(tmp_path / "n", tool="t", version=None,
                                   program=program, configured=False)
        assert thread is not None
        thread.join(10)
        assert not thread.is_alive()
    assert not uncaught, "worker initialization escaped to threading.excepthook"
    assert not writes
    assert any(r.levelname == "WARNING" and "env fingerprint" in r.message
               for r in caplog.records)
