"""deploy/hosts/: the host start scripts as templates, with no credential in them (L6 §7.2)."""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

HOSTS = Path(__file__).resolve().parents[2] / "deploy" / "hosts"
TEMPLATES = ("container/launch.sh.tmpl", "container/devctl.sh", "bare/deploy.sh.tmpl",
             "presets.example.json", "README.md", "SYNC-CHECKLIST.md")
#: A literal credential: a provider key, or a key/token/secret/password variable given a value
#: that is not a reference to another variable or file.
_SECRET = re.compile(r"sk-|(?:api[_-]?key|token|secret|passw(?:or)?d)\s*[:=]\s*[\"']?(?![\"'$<{])\S{8,}",
                     re.IGNORECASE)


def test_every_template_is_there() -> None:
    assert sorted(str(p.relative_to(HOSTS)) for p in HOSTS.rglob("*") if p.is_file()) == sorted(TEMPLATES)


@pytest.mark.parametrize("name", TEMPLATES)
def test_no_template_holds_a_credential(name: str) -> None:
    hits = [line for line in (HOSTS / name).read_text().splitlines() if _SECRET.search(line)]
    assert hits == []


def test_the_secret_pattern_catches_a_written_out_key() -> None:
    assert _SECRET.search("export LLM_API_KEY=abcdef0123456789")
    assert _SECRET.search("api_key: sk-abc")
    assert not _SECRET.search('export LLM_API_KEY="${LLM_API_KEY:?}"')


@pytest.mark.parametrize("name", ["container/launch.sh.tmpl", "bare/deploy.sh.tmpl"])
def test_the_start_templates_take_the_key_from_an_env_file_and_log_json(name: str) -> None:
    text = (HOSTS / name).read_text()
    assert "SECRETS_ENV_FILE" in text
    assert "STUDIO_STATE_DIR" in text
    assert "LOG_JSON=true" in text and "LANGSMITH_TRACING=false" in text
    for variable in ("VIEWER_TD_URL", "VIEWER_TD_PUBLIC_BASE_URL"):
        assert re.search(rf"{variable}=\"?\$\{{{variable}:\?", text), variable
    for removed in ("LLM_MODEL", "LLM_BASE_URL", "ANNOTATE_LLM_"):
        assert removed not in text, removed


def test_the_presets_example_is_a_valid_presets_file(monkeypatch: pytest.MonkeyPatch) -> None:
    from topdown_agent.runtime import demo_presets

    monkeypatch.setenv("STUDIO_DEMO_PRESETS", str(HOSTS / "presets.example.json"))
    config = demo_presets.load_config()
    assert config is not None and config.presets
    assert {p["id"] for p in config.presets} == {p["id"] for p in json.loads(
        (HOSTS / "presets.example.json").read_text())["presets"]}


_IGNORING_TERM_STUB = (
    "import signal, time\n"
    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    "print('READY', flush=True)\n"
    "while True:\n"
    "    time.sleep(60)\n"
)


def _prepare_bare_deploy(tmp_path: Path) -> tuple[Path, Path, Path]:
    root = tmp_path / "reviewer"
    for name in ("tools", "runtime", "run", "logs", "state", "sessions", "app"):
        (root / name).mkdir(parents=True, exist_ok=True)
    deploy_sh = root / "tools" / "deploy.sh"
    shutil.copy2(HOSTS / "bare" / "deploy.sh.tmpl", deploy_sh)
    deploy_sh.chmod(0o755)
    (root / "runtime" / "deploy.env").write_text(
        "\n".join(
            [
                f"REVIEWER_ROOT={root}",
                f"SECRETS_ENV_FILE={root / 'runtime' / 'unused-creds'}",
                "PYTHON=/usr/bin/python3",
                "NODE=/usr/bin/node",
                "PUBLIC_API=http://127.0.0.1:50004",
                f"SESSIONS={root / 'sessions'}",
                "VIEWER_TD_URL=http://127.0.0.1:50332",
                "VIEWER_TD_PUBLIC_BASE_URL=http://127.0.0.1:50005",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return root, deploy_sh, root / "run"


def _ps_started_at(pid: int) -> str:
    raw = subprocess.check_output(["ps", "-p", str(pid), "-o", "lstart="], text=True)
    return " ".join(raw.split())


@contextlib.contextmanager
def _frontend_stub(app_dir: Path, code: str, *extra_args: str) -> Iterator[subprocess.Popen[str]]:
    next_marker = str(app_dir / "agent-chat-ui" / "node_modules" / "next" / "dist" / "bin" / "next")
    proc = subprocess.Popen(
        [sys.executable, "-c", code, next_marker, *extra_args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "READY"
        yield proc
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def _run_deploy_stop(root: Path, deploy_sh: Path, timeout_s: str | None = None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.pop("STOP_TERM_TIMEOUT_S", None)
    env["REVIEWER_ROOT"] = str(root)
    env["DEPLOY_SETTINGS"] = str(root / "runtime" / "deploy.env")
    if timeout_s is not None:
        env["STOP_TERM_TIMEOUT_S"] = timeout_s
    return subprocess.run(
        ["bash", str(deploy_sh), "stop"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_stop_one_escalates_to_kill_when_process_ignores_term(tmp_path: Path) -> None:
    root, deploy_sh, run_dir = _prepare_bare_deploy(tmp_path)
    with _frontend_stub(root / "app", _IGNORING_TERM_STUB) as proc:
        (run_dir / "frontend.pid").write_text(f"{proc.pid}\n{_ps_started_at(proc.pid)}\n", encoding="utf-8")
        res = _run_deploy_stop(root, deploy_sh, timeout_s="0.5")
        assert res.returncode == 0, res.stderr
        assert "escalated to KILL" in res.stderr
        assert proc.wait(timeout=2) == -signal.SIGKILL


def test_stop_one_terminates_cleanly_on_term_without_kill(tmp_path: Path) -> None:
    root, deploy_sh, run_dir = _prepare_bare_deploy(tmp_path)
    stub = (
        "import signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_DFL)\n"
        "print('READY', flush=True)\n"
        "while True:\n"
        "    time.sleep(60)\n"
    )
    with _frontend_stub(root / "app", stub) as proc:
        (run_dir / "frontend.pid").write_text(f"{proc.pid}\n{_ps_started_at(proc.pid)}\n", encoding="utf-8")
        res = _run_deploy_stop(root, deploy_sh, timeout_s="1")
        assert res.returncode == 0, res.stderr
        assert "escalated to KILL" not in res.stderr
        assert proc.wait(timeout=2) == -signal.SIGTERM


def test_stop_one_refuses_kill_when_pidfile_start_time_mismatches(tmp_path: Path) -> None:
    root, deploy_sh, run_dir = _prepare_bare_deploy(tmp_path)
    with _frontend_stub(root / "app", _IGNORING_TERM_STUB) as proc:
        (run_dir / "frontend.pid").write_text(f"{proc.pid}\nMon Jan 1 00:00:00 1970\n", encoding="utf-8")
        res = _run_deploy_stop(root, deploy_sh, timeout_s="0.5")
        assert res.returncode != 0
        assert "PID mismatch" in res.stderr
        assert "escalated to KILL" not in res.stderr
        assert proc.poll() is None


def test_stop_one_refuses_kill_when_start_time_mismatches_after_term_timeout(tmp_path: Path) -> None:
    root, deploy_sh, run_dir = _prepare_bare_deploy(tmp_path)
    pidfile = run_dir / "frontend.pid"
    stub = (
        "import os, pathlib, signal, sys, threading, time\n"
        "got = threading.Event()\n"
        "signal.signal(signal.SIGTERM, lambda *_: got.set())\n"
        "print('READY', flush=True)\n"
        "got.wait(60)\n"
        "pathlib.Path(sys.argv[2]).write_text(f'{os.getpid()}\\nMon Jan 1 00:00:00 1970\\n')\n"
        "time.sleep(25)\n"
    )
    with _frontend_stub(root / "app", stub, str(pidfile)) as proc:
        pidfile.write_text(f"{proc.pid}\n{_ps_started_at(proc.pid)}\n", encoding="utf-8")
        res = _run_deploy_stop(root, deploy_sh, timeout_s="0.5")
        assert res.returncode != 0
        assert "PID mismatch" in res.stderr
        assert "escalated to KILL" not in res.stderr
        assert proc.poll() is None


def test_stop_one_refuses_kill_when_cmdline_changes_after_term_timeout(tmp_path: Path) -> None:
    root, deploy_sh, run_dir = _prepare_bare_deploy(tmp_path)
    stub = (
        "import os, signal, sys, threading\n"
        "got = threading.Event()\n"
        "signal.signal(signal.SIGTERM, lambda *_: got.set())\n"
        "print('READY', flush=True)\n"
        "got.wait(60)\n"
        "os.execvp(sys.executable, [sys.executable, '-c', 'import time; time.sleep(25)'])\n"
    )
    with _frontend_stub(root / "app", stub) as proc:
        (run_dir / "frontend.pid").write_text(f"{proc.pid}\n{_ps_started_at(proc.pid)}\n", encoding="utf-8")
        res = _run_deploy_stop(root, deploy_sh, timeout_s="0.5")
        assert res.returncode != 0
        assert "PID mismatch" in res.stderr
        assert "escalated to KILL" not in res.stderr
        assert proc.poll() is None


def test_stop_one_respects_stop_term_timeout_env(tmp_path: Path) -> None:
    assert re.search(r"\$\{STOP_TERM_TIMEOUT_S:-20\}", (HOSTS / "bare" / "deploy.sh.tmpl").read_text())
    delayed_exit_stub = (
        "import signal, sys, threading, time\n"
        "got = threading.Event()\n"
        "signal.signal(signal.SIGTERM, lambda *_: got.set())\n"
        "print('READY', flush=True)\n"
        "if got.wait(60):\n"
        "    time.sleep(float(sys.argv[2]))\n"
        "    sys.exit(0)\n"
    )
    delay = "5"  # shared by both runs: only the configured timeout may separate them
    root_short, deploy_short, run_short = _prepare_bare_deploy(tmp_path / "short")
    with _frontend_stub(root_short / "app", delayed_exit_stub, delay) as proc:
        (run_short / "frontend.pid").write_text(f"{proc.pid}\n{_ps_started_at(proc.pid)}\n", encoding="utf-8")
        started = time.monotonic()
        res = _run_deploy_stop(root_short, deploy_short, timeout_s="0.3")
        elapsed = time.monotonic() - started
        assert res.returncode == 0, res.stderr
        assert "escalated to KILL" in res.stderr
        assert elapsed < float(delay) / 2, elapsed  # a hard-coded multi-second TERM wait would not pass
        assert proc.wait(timeout=2) == -signal.SIGKILL

    root_long, deploy_long, run_long = _prepare_bare_deploy(tmp_path / "long")
    with _frontend_stub(root_long / "app", delayed_exit_stub, delay) as proc:
        (run_long / "frontend.pid").write_text(f"{proc.pid}\n{_ps_started_at(proc.pid)}\n", encoding="utf-8")
        started = time.monotonic()
        res = _run_deploy_stop(root_long, deploy_long, timeout_s="60")
        elapsed = time.monotonic() - started
        assert res.returncode == 0, res.stderr
        assert "escalated to KILL" not in res.stderr
        assert elapsed >= float(delay) - 0.5, elapsed  # it really waited for the delayed exit
        assert proc.wait(timeout=2) == 0


def test_stop_one_rejects_invalid_stop_term_timeout(tmp_path: Path) -> None:
    root, deploy_sh, run_dir = _prepare_bare_deploy(tmp_path)
    stub = (
        "import signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "print('READY', flush=True)\n"
        "time.sleep(20)\n"
    )
    with _frontend_stub(root / "app", stub) as proc:
        (run_dir / "frontend.pid").write_text(f"{proc.pid}\n{_ps_started_at(proc.pid)}\n", encoding="utf-8")
        res = _run_deploy_stop(root, deploy_sh, timeout_s="invalid")
        assert res.returncode != 0
        assert "STOP_TERM_TIMEOUT_S" in res.stderr
        assert "escalated to KILL" not in res.stderr
        assert proc.poll() is None


@pytest.mark.parametrize("bad", ["0", "0.0", "0.0001", "99999999999999999", "3601"])
def test_stop_one_rejects_non_positive_or_oversized_stop_term_timeout(tmp_path: Path, bad: str) -> None:
    root, deploy_sh, run_dir = _prepare_bare_deploy(tmp_path)
    stub = (
        "import signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "print('READY', flush=True)\n"
        "time.sleep(20)\n"
    )
    with _frontend_stub(root / "app", stub) as proc:
        (run_dir / "frontend.pid").write_text(f"{proc.pid}\n{_ps_started_at(proc.pid)}\n", encoding="utf-8")
        res = _run_deploy_stop(root, deploy_sh, timeout_s=bad)
        assert res.returncode != 0
        assert "STOP_TERM_TIMEOUT_S" in res.stderr
        assert "escalated to KILL" not in res.stderr
        assert proc.poll() is None
