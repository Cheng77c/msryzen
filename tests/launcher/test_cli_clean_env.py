"""Verify launcher CLI runs cleanly without triggering backend sandbox checks."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def test_launcher_cli_version_emits_no_sandbox_warning_and_avoids_sandbox_import(tmp_path: Path) -> None:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(tmp_path / "home"),
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "STUDIO_STATE_DIR": str(tmp_path / "empty-state"),
        # Keep the interpreter's own import path so site dependencies resolve; only the env is cleaned.
        "PYTHONPATH": os.pathsep.join([str(REPO), *(p for p in sys.path if p)]),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    proc = subprocess.run(
        [sys.executable, "-m", "topdown_agent.launcher", "--version"],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    combined = proc.stdout + proc.stderr
    assert "sandbox:" not in combined
    assert "deny_read" not in combined

    import_probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, topdown_agent.launcher, topdown_agent.tools_doctor; "
                "assert 'topdown_agent.service.sandbox' not in sys.modules, 'sandbox imported by launcher'"
            ),
        ],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert import_probe.returncode == 0, import_probe.stderr


def test_doctor_failed_model_probe_emits_no_sandbox_warning_and_avoids_sandbox_import(
    tmp_path: Path,
) -> None:
    import yaml

    from tests.models.conftest import OPENAI_RECORD, record_dict

    state_root = tmp_path / "state"
    cfg_dir = state_root / "msryzen" / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    rec = record_dict(OPENAI_RECORD, base_url="http://127.0.0.1:1/v1", api_key="none")
    (cfg_dir / "models.yaml").write_text(
        yaml.safe_dump({"version": 1, "models": {"main": rec, "aux": rec}}, sort_keys=False),
        encoding="utf-8",
    )

    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(tmp_path / "home"),
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "XDG_STATE_HOME": str(state_root),
        "PYTHONPATH": os.pathsep.join([str(REPO), *(p for p in sys.path if p)]),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    proc = subprocess.run(
        [sys.executable, "-m", "topdown_agent.launcher", "doctor"],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    combined = proc.stdout + proc.stderr
    assert "[FAIL] 模型 main：" in combined
    assert "sandbox:" not in combined
    assert "deny_read" not in combined

    probe_code = (
        "import sys; from pathlib import Path; "
        "from topdown_agent.config import preflight; "
        "preflight._probe_profile = lambda _role: (_ for _ in ()).throw(RuntimeError('boom')); "
        f"report = preflight.check_models_doctor(Path({str(state_root / 'msryzen')!r}), env_getter=lambda _n: None); "
        "lines = preflight.format_models_doctor(report); "
        "assert lines and lines[0].startswith('[FAIL]'), lines; "
        "assert 'topdown_agent.service.sandbox' not in sys.modules, 'sandbox imported on failed model probe'"
    )
    import_probe = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert import_probe.returncode == 0, import_probe.stderr

