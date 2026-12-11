"""The step plans are the old `bash -c` chains, step for step (desk-S2B1).

`stepplan_golden/golden.json` holds what the builders did before they
returned plans — recorded from master e2062a8b by `stepplan_golden/capture.py`:
the argv (`["bash", "-c", "a && ( cd D && b )"]` or a plain one) and every side
effect of *building* it, in order (the processes it started, the symlinks,
directories and copies it made).

For each case the plan built now must:

* name no shell: no step is `bash`, `sh` or `-c` anything;
* run, as its main steps, exactly the argvs of the old chain — word for word,
  in order, each in the directory the old chain `cd`-ed into;
* have, once its preparation and local steps are carried out, exactly the old
  build-time side effects, in the same order — the processes started with the
  same argv in the same directory;
* start nothing while it is built.

The report experiment input-directory update is applied explicitly to the
expected commands and local effects below; the historical capture stays intact.
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.helpers.tool_dirs import tool_dir
from topdown_agent.platform_layer import IS_WINDOWS, fs, proc
from topdown_agent.service import beneath_io, specs, stepplan, toolsandbox
from topdown_agent.service.executors.script import WrapperDryRunResult, dry_run

sys.path.insert(0, str(Path(__file__).resolve().parent / "stepplan_golden"))
from cases import CASES, materialize, params_for  # noqa: E402

GOLDEN = json.loads((Path(__file__).parent / "stepplan_golden" / "golden.json")
                    .read_text(encoding="utf-8"))
#: Platform scripts the golden names under the directory they lived in when it was recorded.
MOVED = {
    "{pkg}/service/specs_resources/easypqp_lib_export.py":
        (tool_dir("easypqp") / "resources" / "easypqp_lib_export.py").resolve().as_posix(),
    "{pkg}/service/specs_resources/nonempty_file.py":
        (tool_dir("philosopher-report") / "resources" / "nonempty_file.py").resolve().as_posix(),
}


def expected_golden(case):
    text = json.dumps(GOLDEN[case])
    for old, new in MOVED.items():
        text = text.replace(old, new)
    expected = json.loads(text)
    if case == "peptideprophet":
        expected["argv"][2] = expected["argv"][2].replace("--output interact-PXD ", "--output interact ")
    if case == "philosopher-report-experiments":
        for experiment in ("A", "B"):
            directory = "{root}/out/" + experiment
            expected["argv"][2] = expected["argv"][2].replace(
                "--pepxml " + directory + " ", "--pepxml " + directory + "/pepxml ")
        effects = []
        for effect in expected["effects"]:
            if effect[0] == "symlink":
                parent, name = effect[-1].rsplit("/", 1)
                effect[-1] = parent + "/pepxml/" + name
            effects.append(effect)
            if effect[0] == "mkdir":
                effects.append(["mkdir", effect[1] + "/pepxml"])
        expected["effects"] = effects
    return expected


def old_steps(argv: list[str]) -> list[tuple[str | None, list[str]]]:
    """[(cwd, argv)] of an old command: a plain argv, or the chain in `bash -c`."""
    if argv[:2] != ["bash", "-c"]:
        return [(None, argv)]
    assert len(argv) == 3
    tokens = shlex.split(argv[2])
    steps: list[tuple[str | None, list[str]]] = []
    cwd: str | None = None
    cur: list[str] = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t == "(":
            assert tokens[i + 1] == "cd" and tokens[i + 3] == "&&", tokens[i:i + 4]
            cwd = tokens[i + 2]
            i += 4
            continue
        if t in ("&&", ")"):
            if cur:
                steps.append((cwd, cur))
            cur = []
            if t == ")":
                cwd = None
        else:
            cur.append(t)
        i += 1
    if cur:
        steps.append((cwd, cur))
    return steps


class _Recorder:
    """The recording capture.py used, on the same entry points (Path.symlink_to
    is covered through os.symlink, which it calls)."""

    def __init__(self, root: Path, monkeypatch, *, runs_allowed: bool) -> None:
        self.root, self.effects = root, []
        real_symlink = os.symlink
        real_mkdir, real_copy2 = Path.mkdir, shutil.copy2
        real_mkdir_p, real_copy_beneath = beneath_io.mkdir_p, beneath_io.copy_into_beneath
        real_ensure_root = beneath_io.ensure_root_dir
        rel = self.rel

        def fake_run(cmd, *a, **kw):
            if not runs_allowed:
                raise AssertionError(f"a builder started a process: {cmd!r}")
            self.effects.append(["run", [rel(c) for c in cmd], rel(kw.get("cwd"))])
            return subprocess.CompletedProcess(cmd, 0, "", "")

        def fake_symlink(src, dst, *a, **kw):
            self.effects.append(["symlink", rel(src), rel(dst)])
            return real_symlink(src, dst, *a, **kw)

        def fake_mkdir(path, *a, **kw):
            if str(path).startswith(str(root)) and ".run" not in Path(path).parts:
                self.effects.append(["mkdir", rel(path)])
            return real_mkdir(path, *a, **kw)

        def fake_copy2(src, dst, *a, **kw):
            self.effects.append(["copy", rel(src), rel(dst)])
            return real_copy2(src, dst, *a, **kw)

        def fake_mkdir_p(dst_root, dst_rel, *a, **kw):
            if not isinstance(dst_root, int):
                dst = Path(dst_root) / dst_rel
                if str(dst).startswith(str(root)) and ".run" not in dst.parts:
                    self.effects.append(["mkdir", rel(dst)])
            return real_mkdir_p(dst_root, dst_rel, *a, **kw)

        def fake_copy_beneath(src, dst_root, dst_rel, *a, **kw):
            if not isinstance(dst_root, int):
                dst = Path(dst_root) / dst_rel
                if ".run" not in dst.parts:
                    self.effects.append(["copy", rel(src), rel(dst)])
            return real_copy_beneath(src, dst_root, dst_rel, *a, **kw)

        def fake_ensure_root(path, *a, **kw):
            existed = os.path.lexists(path)
            res = real_ensure_root(path, *a, **kw)
            if existed and str(path).startswith(str(root)) and ".run" not in Path(path).parts:
                self.effects.append(["mkdir", rel(path)])
            return res

        monkeypatch.setattr(subprocess, "run", fake_run)
        if not runs_allowed:
            # Nor through the launcher: the old builders' processes now go
            # there when they run at all (hookkit.run_step_now).
            def no_launch(argv, *a, **kw):
                raise AssertionError(f"a builder started a process: {list(argv)!r}")
            monkeypatch.setattr(proc, "run_sync", no_launch)
        monkeypatch.setattr(os, "symlink", fake_symlink)
        if IS_WINDOWS:
            # The same link step makes hard links there, not os.symlink (desk-WLINK).
            real_link = fs.link_or_copy

            def fake_link(src, dst):
                self.effects.append(["symlink", rel(src), rel(dst)])
                return real_link(src, dst)
            monkeypatch.setattr(fs, "link_or_copy", fake_link)
        monkeypatch.setattr(Path, "mkdir", fake_mkdir)
        monkeypatch.setattr(shutil, "copy2", fake_copy2)
        monkeypatch.setattr(beneath_io, "mkdir_p", fake_mkdir_p)
        monkeypatch.setattr(beneath_io, "copy_into_beneath", fake_copy_beneath)
        monkeypatch.setattr(beneath_io, "ensure_root_dir", fake_ensure_root)

    def rel(self, x) -> str:
        pkg = str(Path(specs.__file__).resolve().parent.parent)
        out = (str(x).replace(str(self.root), "{root}").replace(sys.executable, "{python}")
               .replace(pkg, "{pkg}"))
        # The golden chains were recorded on Linux. A Windows path joins with
        # `\`; the steps are the same steps (no golden word holds a backslash).
        return out.replace(os.sep, "/") if os.sep != "/" else out


def _build(case: str, tmp_path: Path, monkeypatch):
    tool = CASES[case][0]
    spec = specs.TOOL_SPECS[tool]
    root = tmp_path / case
    inputs, out = materialize(root, case)
    params = params_for(spec, case)
    if toolsandbox.is_wrapper_pack(spec):
        res = dry_run(spec, dict(params), inputs, out)
        rec = _Recorder(root, monkeypatch, runs_allowed=False)
        spec.build_command(dict(params), inputs, out)
        return res, rec
    rec = _Recorder(root, monkeypatch, runs_allowed=False)
    plan = spec.build_command(dict(params), inputs, out)
    return plan, rec


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_plan_is_the_old_chain_step_for_step(case, tmp_path, monkeypatch):
    plan, rec = _build(case, tmp_path, monkeypatch)
    if isinstance(plan, WrapperDryRunResult):
        runs = [stepplan.run(s["run"], s.get("cwd")) for s in plan.steps if s.get("run")]
        main_steps = [stepplan.run(s["run"], s.get("cwd")) for s in plan.steps if s.get("run") and not s.get("prepare")]
    else:
        assert isinstance(plan, stepplan.StepPlan), type(plan)
        runs = [s for s in plan.steps if isinstance(s, stepplan.Run)]
        main_steps = list(plan.main)

    # No shell anywhere: bash is not a step and no step hands a script to one.
    for s in runs:
        assert Path(s.argv[0]).name not in ("bash", "sh", "bash.exe"), s
        assert "-c" not in s.argv[:2], s

    # Compare every command in order, with the explicit report input-layout update.
    new_main = [(None if s.cwd is None else rec.rel(s.cwd), [rec.rel(a) for a in s.argv])
                for s in main_steps]
    # "{sep}" stands for os.pathsep — a classpath (opair's PairScans call) is
    # ":"-joined on POSIX, ";"-joined on Windows. "{fptools}" stands for
    # specs._fragpipe_tools_root() — opair's fragpipe_jar_path/batmass_jar_path
    # fallbacks (not ParamDefs, so not pinned to the Linux literal the way
    # dotnet_bin/glycan_residues_file etc. are) resolve under the bundle's
    # tools\fragpipe-tools on Windows, not /opt/fragpipe-tools. No other golden
    # entry has a multi-path -cp or reads that fallback, so neither
    # substitution ever touches them.
    # rec.rel() (used to build new_main) turns os.sep into "/" in every live
    # token; _fragpipe_tools_root()'s "..\tools\fragpipe-tools" needs the same
    # normalization to compare equal, since it is a literal, not os.sep-built.
    from topdown_agent.service import roots
    raw_fp = roots.resolve_ref("fragpipe", "") or ""
    fptools = raw_fp.replace(os.sep, "/") if os.sep != "/" else raw_fp
    golden_argv = [a.replace("{sep}", os.pathsep).replace("{fptools}", fptools)
                   for a in expected_golden(case)["argv"]]
    assert new_main == old_steps(golden_argv)


def _wrapper_effects(
    plan: WrapperDryRunResult,
    out_dir: Path,
    rec: _Recorder,
    expected: list[list[str]],
) -> list[list[str]]:
    effects: list[list[str]] = []
    seen_dirs: set[str] = set()
    for step in plan.steps:
        if "mkdir" in step:
            path_rel = rec.rel(step["mkdir"])
            effects.append(["mkdir", path_rel])
            seen_dirs.add(path_rel)
        elif "link" in step:
            effects.append(["symlink", rec.rel(step["to"]), rec.rel(step["link"])])
        elif step.get("run") and step.get("prepare"):
            effects.append(["run", [rec.rel(a) for a in step["run"]], rec.rel(step.get("cwd"))])
    copy_srcs = {e[2]: e[1] for e in expected if e[0] == "copy"}
    for rel, val in sorted(plan.files.items()):
        dst_rel = rec.rel(out_dir / rel)
        if val.startswith("-> "):
            effects.append(["symlink", rec.rel(val[3:]), dst_rel])
        elif val == "<dir>" and (path_rel := rec.rel(out_dir / rel.rstrip("/"))) not in seen_dirs:
            effects.append(["mkdir", path_rel])
        elif dst_rel in copy_srcs:
            src_path = rec.root / copy_srcs[dst_rel].removeprefix("{root}/")
            assert not (out_dir / rel).is_symlink()
            assert val == src_path.read_text(encoding="utf-8")
            effects.append(["copy", copy_srcs[dst_rel], dst_rel])
    return effects


@pytest.mark.parametrize("case", sorted(CASES))
def test_carrying_out_the_preparation_is_what_building_used_to_do(case, tmp_path, monkeypatch):
    plan, rec = _build(case, tmp_path, monkeypatch)
    if isinstance(plan, WrapperDryRunResult):
        expected = expected_golden(case)["effects"]
        if ["mkdir", "{root}/out"] in expected:
            assert ["mkdir", "{root}/out"] in rec.effects
        assert _wrapper_effects(plan, tmp_path / case / "out", rec, expected) == [
            e for e in expected if e != ["mkdir", "{root}/out"]
        ]
        return
    # Building left only what never started a process (config files, the output
    # directory); now the plan's preparation and local steps, in order.
    for step in plan.steps:
        if isinstance(step, stepplan.Run):
            if step.prepare:
                rec.effects.append(["run", [rec.rel(a) for a in step.argv], rec.rel(step.cwd)])
        else:
            stepplan.do_local(step)
    assert rec.effects == expected_golden(case)["effects"]


def test_the_comparison_sees_a_chain_that_differs(tmp_path, monkeypatch):
    """Known positive for the parser: one word changed is a different step list."""
    old = GOLDEN["peptideprophet"]["argv"]
    assert old_steps(old) != old_steps([old[0], old[1], old[2].replace("--nodecoys", "--decoys")])
    assert len(old_steps(GOLDEN["philosopher-report-experiments"]["argv"])) == 12
    assert {c for c, _ in old_steps(GOLDEN["philosopher-report-experiments"]["argv"])} == {
        None, "{root}/out/A", "{root}/out/B"}
