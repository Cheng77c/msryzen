"""Importing a test's helper script must not rewrite the environment of the run.

tests/e2e/test_complex_bu.py imports scripts that set STUDIO_WORKSPACE and
STUDIO_DB_PATH at import (setdefault / assignment, pointing at a developer's e2e
workspace). Every xdist worker imports every test module while collecting, so
every worker then ran its whole session with those values: tests/api and others
that fall back to the default state DB shared one database across workers
("UNIQUE constraint failed", "database is locked", "no such table") and wrote
into the e2e workspace. tests/conftest.py puts the environment back after
collection.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from tests.conftest import _ENV_AT_START


def test_collecting_the_suite_does_not_change_the_state_environment():
    for key in ("STUDIO_WORKSPACE", "STUDIO_STATE_DIR", "STUDIO_DB_PATH"):
        assert os.environ.get(key) == _ENV_AT_START.get(key), key


def test_importing_agent_behavior_scripts_does_not_mutate_studio_env(tmp_path: Path) -> None:
    """Importing scripts/e2e/agent_behavior modules must not mutate STUDIO_* env vars."""
    repo_root = Path(__file__).resolve().parents[1]
    script_dir = repo_root / "scripts" / "e2e" / "agent_behavior"
    modules = sorted(
        f"scripts.e2e.agent_behavior.{p.stem}"
        for p in script_dir.glob("*.py")
        if p.stem != "__init__"
    )
    assert modules

    fake_env = tmp_path / "should_not_load.env"
    fake_env.write_text(
        "STUDIO_WORKSPACE=/tmp/env-leak-probe-ws\n"
        "STUDIO_DB_PATH=/tmp/env-leak-probe-db\n"
        "STUDIO_STATE_DIR=/tmp/env-leak-probe-state\n",
        encoding="utf-8",
    )
    child_env = {k: v for k, v in os.environ.items() if not k.startswith("STUDIO_")}
    child_env["STUDIO_ENV_FILE"] = str(fake_env)
    child_env["PYTHONPATH"] = str(repo_root)

    probe = (
        "import importlib, json, os, sys\n"
        "mods = json.loads(sys.argv[1])\n"
        "base = {k: v for k, v in os.environ.items() if k.startswith('STUDIO_')}\n"
        "leaks = {}\n"
        "for mod in mods:\n"
        "    importlib.import_module(mod)\n"
        "    cur = {k: v for k, v in os.environ.items() if k.startswith('STUDIO_')}\n"
        "    diff = {k: cur.get(k) for k in set(base) | set(cur) if cur.get(k) != base.get(k)}\n"
        "    if diff:\n"
        "        leaks[mod] = diff\n"
        "        for k in list(os.environ):\n"
        "            if k.startswith('STUDIO_') and k not in base:\n"
        "                del os.environ[k]\n"
        "        os.environ.update(base)\n"
        "print(json.dumps(leaks, sort_keys=True))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe, json.dumps(modules)],
        cwd=str(repo_root),
        env=child_env,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    leaks = json.loads(proc.stdout.strip().splitlines()[-1])
    assert leaks == {}, f"STUDIO_* mutated on import: {leaks}"
