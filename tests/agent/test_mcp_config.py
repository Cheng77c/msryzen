"""`.msryzen/state/registry/mcp-servers.json` — validation, credentials, atomic writes."""
from __future__ import annotations

import json
import os
import threading

import pytest

from topdown_agent.agent.mcp import config


def write(root, doc) -> None:
    (root / config.SERVERS_FILE).write_text(json.dumps(doc), encoding="utf-8")


@pytest.fixture
def root(tmp_path):
    d = tmp_path / ".msryzen/state/registry"
    d.mkdir(parents=True)
    return d


def entry(**kw) -> dict:
    return {"transport": "stdio", "command": "/usr/bin/true",
            "expose": ["search"], **kw}


def test_a_missing_file_is_the_one_honest_empty_answer(root):
    loaded = config.load(root)
    assert loaded.servers == {} and loaded.invalid == {}


@pytest.mark.parametrize("text,fragment", [
    ("{not json", "malformed JSON"),
    ("[]", "top level must be an object"),
    ('{"schema_version": 2, "servers": {}}', "schema_version"),
    ('{"schema_version": 1, "servers": []}', "servers must be an object"),
])
def test_a_malformed_file_reports_why_instead_of_reading_as_empty(root, text, fragment):
    (root / config.SERVERS_FILE).write_text(text, encoding="utf-8")
    loaded = config.load(root)
    assert loaded.servers == {}
    assert fragment in loaded.invalid["<file>"]


def test_non_utf8_mcp_config_is_invalid_and_cannot_be_overwritten(root):
    path = root / config.SERVERS_FILE
    path.write_bytes(b"{\xff}")
    loaded = config.load(root)
    assert loaded.servers == {}
    assert "malformed JSON" in loaded.invalid["<file>"]
    with pytest.raises(config.ConfigError, match="missing or malformed"):
        config.set_enabled("tu", False, root)
    assert path.read_bytes() == b"{\xff}"


def test_one_bad_server_does_not_hide_the_good_ones(root):
    write(root, {"schema_version": 1, "servers": {
        "good": entry(), "bad": {"transport": "stdio", "expose": ["x"]}}})
    loaded = config.load(root)
    assert set(loaded.servers) == {"good"}
    assert "command is required" in loaded.invalid["bad"]


@pytest.mark.parametrize("name", ["has.dot", "", "a" * 65, "has space", "a/b"])
def test_a_name_that_would_blur_the_approval_key_is_refused(root, name):
    """The key is `mcp_call.<server>.<tool>`, so a dotted name makes two
    different calls share one approval category."""
    write(root, {"schema_version": 1, "servers": {name: entry()}})
    assert name not in config.load(root).servers


def test_a_dotted_tool_name_is_refused_too(root):
    write(root, {"schema_version": 1, "servers": {"tu": entry(expose=["a.b"])}})
    assert "tu" in config.load(root).invalid


def test_wildcard_expose_is_refused_with_its_reason(root):
    """Allowed by the design sketch; incompatible with the ruling's "an
    unexposed tool is refused outright", because whether a wildcard covers a
    tool is only knowable after listing, and `decide()` answers before that."""
    write(root, {"schema_version": 1, "servers": {"tu": entry(expose=["*"])}})
    reason = config.load(root).invalid["tu"]
    assert "decidable" in reason


def test_expose_is_required(root):
    write(root, {"schema_version": 1, "servers": {
        "tu": {"transport": "stdio", "command": "/usr/bin/true"}}})
    assert "expose is required" in config.load(root).invalid["tu"]


@pytest.mark.parametrize("bad,fragment", [
    ({"transport": "streamable_http"}, "stdio only"),
    ({"command": "python"}, "absolute"),
    ({"timeout_s": 0}, "timeout_s"),
    ({"timeout_s": 10_000}, "timeout_s"),
    ({"timeout_s": "60"}, "must be a number"),
    ({"enabled": "yes"}, "true or false"),
    ({"args": "x"}, "args must be a list"),
    ({"policy": {"other": {"risk": "low"}}}, "expose does not list"),
    ({"policy": {"search": {"risk": "none"}}}, "risk must be one of"),
    ({"read_only": True}, "read_only is fixed at False"),
    ({"transport_typo": 1}, "unknown field"),
])
def test_each_malformed_field_names_itself(root, bad, fragment):
    write(root, {"schema_version": 1, "servers": {"tu": {**entry(), **bad}}})
    assert fragment in config.load(root).invalid["tu"]


# ── credentials ─────────────────────────────────────────────────────────────

def test_env_takes_only_references_never_literals(root):
    write(root, {"schema_version": 1, "servers": {
        "tu": entry(env={"TOKEN": "sk-literal-secret"})}})
    assert "environment reference" in config.load(root).invalid["tu"]


def test_env_references_resolve_from_the_process_environment(root, monkeypatch):
    write(root, {"schema_version": 1, "servers": {
        "tu": entry(env={"TOOLUNIVERSE_API_TOKEN": "${TU_TOKEN}"})}})
    server = config.load(root).servers["tu"]
    assert server.env == {"TOOLUNIVERSE_API_TOKEN": "TU_TOKEN"}

    monkeypatch.setenv("TU_TOKEN", "s3cret")
    assert config.resolve_env(server) == {"TOOLUNIVERSE_API_TOKEN": "s3cret"}

    monkeypatch.delenv("TU_TOKEN")
    with pytest.raises(config.ConfigError, match="TU_TOKEN"):
        config.resolve_env(server)


# ── writes ──────────────────────────────────────────────────────────────────

def test_set_enabled_lands_atomically_and_keeps_the_rest(root):
    write(root, {"schema_version": 1, "servers": {
        "tu": entry(policy={"search": {"risk": "low"}}), "gx": entry()}})
    config.set_enabled("tu", False, root)
    doc = json.loads((root / config.SERVERS_FILE).read_text())
    assert doc["servers"]["tu"]["enabled"] is False
    assert doc["servers"]["tu"]["policy"] == {"search": {"risk": "low"}}
    assert "enabled" not in doc["servers"]["gx"]
    assert not list(root.glob("*.tmp")), "temp file left behind"
    assert config.load(root).servers["tu"].enabled is False


def test_set_enabled_refuses_an_unknown_server(root):
    write(root, {"schema_version": 1, "servers": {"tu": entry()}})
    with pytest.raises(config.ConfigError, match="unknown MCP server"):
        config.set_enabled("nope", True, root)


def test_set_enabled_refuses_to_repair_a_malformed_file(root):
    """Rewriting it would turn "malformed" into "absent" — the one thing §2.2
    says must never happen."""
    (root / config.SERVERS_FILE).write_text("{oops", encoding="utf-8")
    with pytest.raises(config.ConfigError, match="malformed"):
        config.set_enabled("tu", True, root)
    assert (root / config.SERVERS_FILE).read_text() == "{oops"


def test_concurrent_switches_both_survive(root):
    write(root, {"schema_version": 1, "servers": {
        f"s{i}": entry() for i in range(8)}})
    errors: list[BaseException] = []

    def flip(i: int) -> None:
        try:
            config.set_enabled(f"s{i}", False, root)
        except BaseException as exc:      # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=flip, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    doc = json.loads((root / config.SERVERS_FILE).read_text())
    assert all(doc["servers"][f"s{i}"]["enabled"] is False for i in range(8))


def test_the_written_file_is_not_world_readable(root):
    write(root, {"schema_version": 1, "servers": {"tu": entry()}})
    config.set_enabled("tu", False, root)
    mode = os.stat(root / config.SERVERS_FILE).st_mode & 0o777
    assert mode == 0o600
