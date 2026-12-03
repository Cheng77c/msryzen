"""Record what the OLD builders did, once, from a checkout of the old code.

    PYTHONPATH=<old checkout> python tests/service/stepplan_golden/capture.py OUT.json

For every case in cases.py: the argv the builder returned and every side
effect it had while building — each process it started (subprocess.run: argv,
cwd), each symlink, directory and copy — in order. Processes are recorded,
not run; file effects are recorded and carried out, because the builders read
the disk they changed. Paths are written relative to the case root.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases import CASES, materialize, params_for  # noqa: E402

from topdown_agent.service import specs  # noqa: E402


def main(out_json: str) -> None:
    golden = {}
    base = Path(tempfile.mkdtemp(prefix="stepplan-golden-"))
    for case, (tool, *_rest) in CASES.items():
        root = base / case
        inputs, out = materialize(root, case)
        spec = specs.TOOL_SPECS[tool] if tool in specs.TOOL_SPECS else None
        build = spec.build_command if spec else getattr(specs, tool)
        params = params_for(spec or specs.TOOL_SPECS[_legacy_tool(tool)], case)
        effects: list[list] = []
        real = (subprocess.run, os.symlink, Path.symlink_to, Path.mkdir, shutil.copy2)

        pkg = str(Path(specs.__file__).resolve().parent.parent)

        def rel(x) -> str:
            return (str(x).replace(str(root), "{root}").replace(sys.executable, "{python}")
                    .replace(pkg, "{pkg}"))

        def fake_run(cmd, *a, **kw):
            effects.append(["run", [rel(c) for c in cmd], rel(kw.get("cwd"))])
            return subprocess.CompletedProcess(cmd, 0, "", "")

        def fake_symlink(src, dst, *a, **kw):
            effects.append(["symlink", rel(src), rel(dst)])
            return real[1](src, dst, *a, **kw)

        def fake_mkdir(self, *a, **kw):
            if str(self).startswith(str(root)):
                effects.append(["mkdir", rel(self)])
            return real[3](self, *a, **kw)

        def fake_copy2(src, dst, *a, **kw):
            effects.append(["copy", rel(src), rel(dst)])
            return real[4](src, dst, *a, **kw)

        # Path.symlink_to goes through os.symlink: patching both would count it twice.
        subprocess.run, os.symlink, Path.symlink_to, Path.mkdir, shutil.copy2 = (
            fake_run, fake_symlink, real[2], fake_mkdir, fake_copy2)
        try:
            argv = build(dict(params), inputs, out)
        finally:
            subprocess.run, os.symlink, Path.symlink_to, Path.mkdir, shutil.copy2 = real
        golden[case] = {"argv": [rel(a) for a in argv], "effects": effects}
    shutil.rmtree(base)
    Path(out_json).write_text(json.dumps(golden, indent=1, ensure_ascii=False) + "\n",
                              encoding="utf-8")
    print(f"{len(golden)} cases -> {out_json}")


def _legacy_tool(name: str) -> str:
    return {"_build_freequant_command": "freequant", "_build_labelquant_command": "labelquant",
            "_build_philosopher_database_command": "philosopher-database",
            "_build_proteinprophet_command": "proteinprophet"}[name]


if __name__ == "__main__":
    main(sys.argv[1])
