"""Child of test_proc_uvloop.py: uvloop is the event loop policy (as under ``langgraph dev``);
supervised spawns with cancels run on the main loop while threads call ``run_sync`` through its
three callers (tools doctor, hookkit, the TopPIC runner). Prints one JSON line. Only starts
its own short processes (/bin/true, sh)."""
import asyncio
import collections
import json
import os
import random
import sys
import threading
import time

import uvloop

if __name__ == "__main__":
    uvloop.install()
if repo_root := os.environ.get("REPO_ROOT"):
    sys.path.insert(0, repo_root)
from topdown_agent import tools_doctor, wine_prefix
from topdown_agent.platform_layer import proc  # noqa: E402
from topdown_agent.runtime.experimentalist.stages.execute import SubprocessToppicRunner  # noqa: E402
from topdown_agent.service import hookkit, stepplan  # noqa: E402
from topdown_agent.service.limits import ResourceLimits  # noqa: E402

DUR = float(sys.argv[1]) if __name__ == "__main__" and len(sys.argv) > 1 else 0.0
ENV = {"PATH": os.environ.get("PATH", "")}
CMDS = [["/bin/true"], ["/bin/sh", "-c", "echo hi; sleep 0.02"], ["/bin/sh", "-c", "exit 3"]]
stats: collections.Counter = collections.Counter()
errors: dict[str, str] = {}
lock = threading.Lock()
stop_at = time.time() + DUR
FD_BEFORE = len(os.listdir("/proc/self/fd")) if os.path.isdir("/proc/self/fd") else 0


def note(key: str, exc: BaseException | None = None) -> None:
    with lock:
        stats[key] += 1
        if exc is not None:
            errors.setdefault(key, repr(exc)[:200])


async def one(logfd: int | None) -> None:
    async def body() -> None:
        limits = ResourceLimits(wall_seconds=30) if random.random() < .5 else None
        h = await proc.spawn(proc.Kind.TASK, random.choice(CMDS), env=ENV, cwd="/tmp", limits=limits,
                             stdin=proc.DEVNULL, stdout=proc.PIPE if logfd is None else logfd,
                             stderr=proc.STDOUT)
        drain = asyncio.ensure_future(_drain(h.stdout)) if h.stdout is not None else None
        try:
            await asyncio.wait_for(h.wait(), 10)
        finally:
            if h.returncode is not None:
                h.release_pipes()
            await h.stop()
            if drain is not None:
                drain.cancel()
    t = asyncio.ensure_future(body())
    delay = random.choice([None, None, 0.0, 0.002, 0.01, 0.03])
    if delay is not None:
        await asyncio.sleep(delay)
        t.cancel()
    try:
        await t
        note("spawn_ok")
    except asyncio.CancelledError:
        note("spawn_cancelled")
    except BaseException as exc:  # noqa: BLE001
        cause = exc.__cause__ if isinstance(exc, proc.SpawnFailed) else exc
        note("EBADF" if getattr(cause, "errno", None) == 9 else "spawn_error:" + type(exc).__name__, exc)


async def _drain(stream) -> None:
    while await stream.read(4096):
        pass


def doctor() -> None:
    got = tools_doctor._run(["/bin/true"], timeout=20, env=ENV)
    assert got is not None and got[0] == 0, got


def hook() -> None:
    hookkit.run_step_now(stepplan.Run(argv=("/bin/true",), cwd="/tmp"))


def toppic() -> None:
    res = SubprocessToppicRunner(binary="/bin/echo", env=ENV).run(["x", "hi"], cwd=__import__("pathlib").Path("/tmp"), timeout=20)
    assert res.returncode == 0 and "hi" in res.stdout, res


def wine_prefix_run() -> None:
    res = wine_prefix._run_via_proc(["/bin/true"], ENV, __import__("pathlib").Path("/tmp"), 20)
    assert res.returncode == 0 and not res.timed_out, res


async def lane(i: int) -> None:
    with open(f"/tmp/uvloop-stress-{os.getpid()}-{i}.log", "w") as log:   # this child's own file
        while time.time() < stop_at:
            await asyncio.gather(*[one(log.fileno() if i % 2 == 0 else None) for _ in range(6)])
            os.fstat(log.fileno())              # canary: a stray close of this fd shows here
            log.write("x")
            log.flush()
    os.unlink(log.name)


async def caller(name: str, fn) -> None:
    while time.time() < stop_at:
        try:
            await asyncio.to_thread(fn)
            note(name + "_ok")
        except BaseException as exc:  # noqa: BLE001
            note(name + "_FAIL", exc)


async def main() -> None:
    if not os.environ.get("UVLOOP_STRESS_NO_REGISTER"):     # the backend's lifespan does this
        proc.register_main_loop(asyncio.get_running_loop())
    await asyncio.gather(*[lane(i) for i in range(8)], caller("doctor", doctor),
                         caller("hookkit", hook), caller("toppic", toppic),
                         caller("wine_prefix", wine_prefix_run),
                         caller("doctor2", doctor), caller("hookkit2", hook), caller("toppic2", toppic),
                         caller("doctor3", doctor), caller("hookkit3", hook))


if __name__ == "__main__":
    asyncio.run(main())
    print(json.dumps({"stats": dict(stats), "errors": errors,
                      "fd_before": FD_BEFORE, "fd_after": len(os.listdir("/proc/self/fd"))}))
