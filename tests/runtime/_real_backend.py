"""A stand-in backend for tests/runtime/test_closeout_real_backend.py.

Run as ``python _real_backend.py <state dir> <workspace> <node_out> <mode> [thread]``: the real
``JobManager`` + ``RunHandle`` + ``run_tool_process`` (the production chain,
minus the registry) submit one node whose tool is a real child process. The test
then SIGKILLs this process — the backend dying under a running tool. This process
is the one that opens the state directory (and holds its one-backend lock) and
registers the thread's workspace; the test opens it only after this one is gone.

modes: ``outputs_then_sleep``  the tool writes its required outputs, then runs on
       ``two_steps``           step 1 writes a file and exits 0, step 2 runs on
Each tool step writes its pid to ``<node_out>/step<N>.pid`` before it waits.
"""
from __future__ import annotations

import asyncio
import inspect
import sys
import uuid
from pathlib import Path

from topdown_agent.db.bootstrap import open_state
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.runtime.store import JobStore
from topdown_agent.runtime.thread_store import ThreadStore
from topdown_agent.service import stepplan
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.service import RunHandle
from topdown_agent.service.specs import OutputDecl, ToolSpec

PY = sys.executable


def _sleeper(n: int, out: Path) -> list[str]:
    return [PY, "-c", f"import os,time; open({str(out / f'step{n}.pid')!r},'w').write(str(os.getpid())); time.sleep(300)"]


def _writer(out: Path, name: str) -> list[str]:
    return [PY, "-c", f"open({str(out / name)!r},'w').write('x')"]


def make_spec(mode: str) -> ToolSpec:
    def build(params, inputs, out):
        out = Path(out)
        if mode == "two_steps":
            return stepplan.StepPlan((stepplan.run(_writer(out, "s1.out")), stepplan.run(_sleeper(2, out))))
        return stepplan.StepPlan((stepplan.run([PY, "-c",
            f"import os,time; open({str(out / 's1.out')!r},'w').write('x'); "
            f"open({str(out / 'step1.pid')!r},'w').write(str(os.getpid())); time.sleep(300)"]),))
    return ToolSpec(
        name="toppic", default_binary=PY, version="0", supported_input_extensions=(), param_defs={},
        expected_output_patterns=("*.out",), build_command=build,
        hooks={"parse_progress": lambda *a: None, "validate_inputs": lambda i, p: None},
        outputs=(OutputDecl("*.out", required=True),))


class RealService:
    def __init__(self, mode: str) -> None:
        self._spec = make_spec(mode)

    async def submit(self, tool, input_specs, output_dir, params=None, **kw) -> RunHandle:
        run_id = uuid.uuid4().hex
        cancel = asyncio.Event()

        def on_identity(identity) -> None:
            handle._set_identity(identity)

        # (on_identity exists from P0-3b on; the harness also runs on the older code)
        extra = ({"on_identity": on_identity}
                 if "on_identity" in inspect.signature(run_tool_process).parameters else {})
        task = asyncio.create_task(run_tool_process(
            self._spec, tuple(input_specs), Path(output_dir),
            {"binary_path": PY, "run_id": run_id}, ToolServiceConfig(kill_grace_seconds=1.0),
            cancel_requested=cancel, **extra))
        handle = RunHandle(run_id, tool, None, task, str(Path(output_dir) / f"{tool}_stdout.log"), cancel)
        handle._attach()
        return handle

    async def verify_outputs(self, tool, output_dir, params, input_paths):
        """What ``ToolService.verify_outputs`` did before P0-3b (recovery replayed the
        verdict with the exit code taken as 0). Kept so this harness shows the old
        code's answer; the current JobManager never calls it."""
        from topdown_agent.service.claiming import claim_outputs, judge
        claimed = claim_outputs(self._spec, Path(output_dir))
        verdict = judge(self._spec, 0, claimed, Path(output_dir))
        return None if verdict.status != "completed" else (claimed, verdict.warnings, {})

    def list_tools(self):
        return []


def real_input(directory: Path) -> InputSpec:
    """A primary input that exists: staging copies a submitted input into the node,
    so a made-up path such as ``/x.msalign`` ends the submit before the tool starts."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "x.msalign"
    path.write_text("x", encoding="utf-8")
    return InputSpec(path=str(path), input_type=InputType.PRIMARY, name="m")


#: The thread the stand-in backend submits for when the test names none.
THREAD = "t-real-backend"


async def main(state: str, workspace: str, out: str, mode: str, thread_id: str = THREAD) -> None:
    database = await open_state(Path(state))
    store = JobStore(database)
    threads = ThreadStore(database)
    if await threads.get_thread(thread_id) is None:     # a seeded conversation keeps its workspace
        await threads.set_workspace(thread_id, workspace)
    jm = JobManager(RealService(mode), Path(workspace), store, LineageStore())
    ref = await jm.submit_step(
        tool="toppic", input_specs=[real_input(Path(workspace))],
        output_dir=out, params={}, thread_id=thread_id)
    print(ref.node_id, flush=True)
    await asyncio.sleep(600)


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:6]))
