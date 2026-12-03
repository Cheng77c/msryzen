"""Every backend module imports on this platform (design §8, stage 1 of §9).

desk-T8 measured native Windows: 223 of 277 modules failed to import, all
through one top-level `import termios`. POSIX-only modules are now imported
inside the functions that use them; this scan is what keeps it that way — one
new top-level `import fcntl` anywhere and it fails on Windows again.

Runs in a fresh interpreter so the modules this session already imported
cannot hide a failure.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

#: Skill scripts meant to run from their own directory, where `_common` sits
#: next to them. They fail the same way on Linux; not a platform problem.
_RUN_AS_SCRIPTS = {
    f"topdown_agent.skills.scientific-visualization.scripts.{m}"
    for m in ("export_plan", "figure_export", "image_metadata", "palette_audit",
              "style_presets", "style_preview")
}

_SCAN = r"""
import importlib, io, contextlib, json, os, sys, traceback
root = sys.argv[1]
mods = []
for dp, dn, fn in os.walk(os.path.join(root, "topdown_agent")):
    dn[:] = [d for d in dn if d != "__pycache__"]
    for f in fn:
        if f.endswith(".py"):
            rel = os.path.relpath(os.path.join(dp, f), root)[:-3].replace(os.sep, ".")
            mods.append(rel[:-9] if rel.endswith(".__init__") else rel)
failed = {}
for m in sorted(mods):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            importlib.import_module(m)
    except BaseException as e:
        failed[m] = f"{type(e).__name__}: {e}"[:300]
print(json.dumps({"n": len(mods), "failed": failed}))
"""


def test_every_module_imports(tmp_path: Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(REPO),
           "STUDIO_STATE_DIR": str(tmp_path / "state"),
           "STUDIO_WORKSPACE": str(tmp_path / "ws")}
    (tmp_path / "ws").mkdir()
    proc = subprocess.run([sys.executable, "-c", _SCAN, str(REPO)], cwd=REPO, env=env,
                          capture_output=True, text=True, encoding="utf-8", timeout=600)
    assert proc.returncode == 0, proc.stderr[-3000:]
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    assert report["n"] > 250  # the walk found the package, not an empty tree
    unexpected = {m: why for m, why in report["failed"].items() if m not in _RUN_AS_SCRIPTS}
    assert unexpected == {}
