"""Assertions on the two `langgraph.json` files this repo ships.

Pure file checks — no server is started. See
`docs/design/m9-session-state.md` §2.3 (TTL) and §3 (Standalone).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_DEV = _ROOT / "langgraph.json"
_STANDALONE = _ROOT / "langgraph.standalone.json"
_JUBAO = _ROOT / "deploy" / "jubao" / "langgraph.json"

#: Below this the base image ships a langgraph-api with no
#: DELTA_CHANNEL_SUPPORT, and `api_version` is what picks the base image tag.
MIN_API_VERSION = (0, 9)


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", [_DEV, _JUBAO], ids=["dev", "jubao"])
def test_no_ttl_section(path: Path) -> None:
    """A thread is the user's experiment record; nothing deletes it on a timer.

    The old `{"strategy": "delete", "default_ttl": 43200}` never fired under
    `langgraph dev` (the inmem runtime's TTL sweeper is a stub) — it was a
    mine that would go off the day this moved to a Postgres runtime, deleting
    every thread older than 30 days. Cleaning history is an explicit action.
    """
    assert "ttl" not in _load(path).get("checkpointer", {})


@pytest.mark.parametrize("path", [_DEV, _JUBAO], ids=["dev", "jubao"])
def test_keeps_the_custom_sqlite_checkpointer(path: Path) -> None:
    """Both of these run `langgraph dev`; the SQLite checkpointer is the point."""
    checkpointer = _load(path)["checkpointer"]
    assert checkpointer["path"].endswith("checkpointer.py:generate_checkpointer")


# ── Standalone Server config (docs/design/m9-session-state.md §3) ────────────


def test_standalone_config_drops_the_checkpointer_section() -> None:
    """`checkpointer` compiles to the `LANGGRAPH_CHECKPOINTER` env var, and the
    server honours it regardless of runtime — leaving it in would put sessions
    in a container-local SQLite file instead of the platform's Postgres."""
    assert "checkpointer" not in _load(_STANDALONE)


def test_standalone_config_pins_api_version_at_least_0_9() -> None:
    raw = _load(_STANDALONE)["api_version"]
    assert tuple(int(p) for p in raw.split(".")[:2]) >= MIN_API_VERSION


def test_the_two_configs_agree_on_everything_else() -> None:
    """Anti-drift: the standalone file is the dev file minus one key."""
    dev = _load(_DEV)
    standalone = _load(_STANDALONE)
    assert set(dev) - set(standalone) == {"checkpointer"}
    assert set(standalone) - set(dev) == set()
    assert all(dev[k] == standalone[k] for k in standalone), {
        k: (dev[k], standalone[k]) for k in standalone if dev[k] != standalone[k]
    }


@pytest.mark.parametrize(
    "path", [_DEV, _STANDALONE, _JUBAO], ids=["dev", "standalone", "jubao"]
)
def test_config_passes_the_cli_validator(path: Path) -> None:
    """What `langgraph build -c <file>` runs before it writes a Dockerfile.

    Also pins the base image tag, which is the half of the fix that keeps the
    DeltaChannel bug out of built images.
    """
    cli_config = pytest.importorskip("langgraph_cli.config")
    raw = _load(path)
    validated = cli_config.validate_config(raw)
    assert cli_config.docker_tag(validated) == (
        f"langchain/langgraph-api:{raw['api_version']}-py{raw['python_version']}"
    )


@pytest.mark.parametrize(
    "path",
    [_DEV, _STANDALONE, _JUBAO, _ROOT / "deploy" / "desktop" / "verify" / "langgraph.verify.json"],
    ids=["dev", "standalone", "jubao", "desktop-verify"],
)
def test_cors_exposes_the_download_headers(path: Path) -> None:
    """A cross-origin page can read the saved file's name only if CORS exposes it."""
    cors = _load(path)["http"]["cors"]
    assert {"Content-Disposition", "X-Diag-Omitted"} <= set(cors["expose_headers"])
    assert cors["allow_origins"] == ["*"] and cors["allow_headers"] == ["*"]
