"""Shared helpers for skill contract and card structure tests."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILLS_ROOT = REPO_ROOT / "topdown_agent" / "skills"
TESTS_SKILLS_ROOT = Path(__file__).resolve().parent


def write_skill_card(
    skills_dir: Path,
    name: str,
    frontmatter: str,
    body: str,
) -> Path:
    """Create ``<skills_dir>/<name>/SKILL.md`` and return the skill directory."""
    skill_dir = skills_dir / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    text = f"---\n{frontmatter.strip()}\n---\n\n{body.lstrip()}"
    (skill_dir / "SKILL.md").write_text(text, encoding="utf-8")
    return skill_dir


def write_skill_script(skill_dir: Path, filename: str, source: str) -> Path:
    """Create ``<skill_dir>/scripts/<filename>`` and return its path."""
    scripts_dir = skill_dir / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    path = scripts_dir / filename
    path.write_text(source, encoding="utf-8")
    return path


def run_python_script(
    script: Path,
    args: list[str],
    *,
    cwd: Path,
    pythonpath: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a skill script as a subprocess with an explicit ``PYTHONPATH``."""
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(cwd),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }
    if pythonpath is not None:
        env["PYTHONPATH"] = pythonpath
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
