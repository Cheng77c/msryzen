"""winlaunch with fault injection, for tests only (never in a release).

    python -I winlaunch_faults.py <winlaunch.py> ARGS...

Runs the given winlaunch.py; with WINLAUNCH_FAULT=assign in the launcher's own
environment, joining the job fails the way a refused nesting does
(ERROR_ACCESS_DENIED), so the spawn_failed path — "end what was created, then
report" — can be exercised on a real machine.

With ``--x-fault pause_before_job`` among the arguments (the launcher's environment
is fixed by proc.spawn, so the fault travels in argv), the launcher stops right after
CreateProcess(SUSPENDED) and before it joins the job, and sleeps: the way a launcher
that dies there leaves a suspended orphan outside the job, holding the launcher's
stdout/stderr (WIN-HANG-1 review N2, X4).
"""
import importlib.util
import os
import sys
import time


def _run() -> None:
    path = sys.argv.pop(1)
    fault = os.environ.get("WINLAUNCH_FAULT")
    if "--x-fault" in sys.argv:
        i = sys.argv.index("--x-fault")
        fault = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    spec = importlib.util.spec_from_file_location("winlaunch", path)
    winlaunch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(winlaunch)

    if fault == "pause_before_job":
        def assign_to_job(job, process):
            time.sleep(3600)

        winlaunch.assign_to_job = assign_to_job

    if fault == "assign":
        def assign_to_job(job, process):
            raise winlaunch.WinError("AssignProcessToJobObject", 5)

        winlaunch.assign_to_job = assign_to_job

    winlaunch._exit(winlaunch.main())


if __name__ == "__main__":
    _run()
