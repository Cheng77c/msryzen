"""winlaunch's platform-free half: the command line, the notification filter,
the environment file and the result object — desktop/winbridge/protocol_test.go,
case for case (desk-S4C). The Windows half runs on winpc
(tests/runtime/test_platform_proc_windows.py, scripts/desk_s4c/winpc.sh)."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from topdown_agent.platform_layer import winlaunch as w

BASE = ["--control-handle", "12", "--status-handle", "16", "--env-file", r"C:\e.json"]


def with_base(*extra: str) -> list[str]:
    return [*BASE, *extra]


def parse_err(want: str, *args: str) -> None:
    with pytest.raises(w.UsageError) as err:
        w.parse_args(list(args))
    assert want in str(err.value), (args, str(err.value))


def test_parse_full_task():
    o = w.parse_args(with_base("--kind", "task", "--mem-limit", "1048576", "--cpu-seconds=5",
                               "--wall-seconds", "2.5", "--disk-watch", r"C:\out", "--disk-min-free", "100",
                               "--cwd", r"C:\w", "--", r"C:\p\tool.exe", "-x", "--kind"))
    assert (o.kind, o.control_handle, o.status_handle, o.mem_limit, o.cpu_seconds, o.wall_seconds,
            o.disk_watch, o.disk_min_free, o.cwd, o.token) == \
        ("task", 12, 16, 1 << 20, 5, 2.5, r"C:\out", 100, r"C:\w", "auto")
    # everything after -- belongs to the program, even what looks like a flag
    assert o.argv == [r"C:\p\tool.exe", "-x", "--kind"]


def test_parse_refusals():
    parse_err("need a control channel", "--kind", "task", "--status-handle", "3", "--env-file", "e", "--", r"C:\a.exe")
    parse_err("need somewhere to report", "--kind", "task", "--parent-pid", "3", "--env-file", "e", "--", r"C:\a.exe")
    parse_err("--env-file is required", "--kind", "task", "--parent-pid", "3", "--result", "r", "--", r"C:\a.exe")
    parse_err("absolute path", *with_base("--kind", "task", "--", "tool.exe"))
    parse_err("absolute path", *with_base("--kind", "task", "--", r"\tool.exe"))
    parse_err("takes no limits", *with_base("--kind", "service", "--mem-limit", "5", "--", r"C:\pg.exe"))
    parse_err("takes no limits", *with_base("--kind", "host", "--wall-seconds", "5", "--", r"C:\a.exe"))
    parse_err("go together", *with_base("--kind", "task", "--disk-watch", "C:\\", "--", r"C:\a.exe"))
    parse_err("no per-file size limit", *with_base("--kind", "task", "--file-size-limit", "5", "--", r"C:\a.exe"))
    parse_err("want task", *with_base("--kind", "daemon", "--", r"C:\a.exe"))
    parse_err("--token", *with_base("--kind", "task", "--token", "admin", "--", r"C:\a.exe"))
    parse_err("unknown argument", *with_base("--kind", "task", "--frobnicate", "--", r"C:\a.exe"))
    parse_err("missing -- COMMAND", *with_base("--kind", "task"))
    parse_err("must not be negative", *with_base("--kind", "task", "--wall-seconds", "-1", "--", r"C:\a.exe"))


def test_the_t4_legacy_invocation_is_not_carried_over():
    # tdbridge.exe's T4 form (no --kind) serves only the frozen WSL path
    parse_err("--kind is required", "--result", r"C:\r.json", "--", "tool.exe")


def test_accepted_program_paths():
    for p in (r"C:\x.exe", "C:/x.exe", r"\\server\share\x.exe", r"d:\中文 目录\x.exe"):
        assert w.is_windows_abs(p), p
    for p in ("x.exe", r"\x.exe", "/opt/x", "C:x.exe", "１:\\x"):
        assert not w.is_windows_abs(p), p


# The filter the lifecycle job depends on: a job without a limit of its own
# ignores every limit message (they come from jobs nested below it).
@pytest.mark.parametrize("msg,own,reason,act", [
    (w.MSG_JOB_MEMORY_LIMIT, (False, False), w.LIMIT_MEM, False),
    (w.MSG_PROCESS_MEMORY_LIMIT, (False, False), w.LIMIT_MEM, False),
    (w.MSG_END_OF_JOB_TIME, (False, False), w.LIMIT_CPU, False),
    (w.MSG_JOB_MEMORY_LIMIT, (True, False), w.LIMIT_MEM, True),
    (w.MSG_END_OF_JOB_TIME, (True, False), w.LIMIT_CPU, False),
    (w.MSG_END_OF_JOB_TIME, (False, True), w.LIMIT_CPU, True),
    (w.MSG_JOB_MEMORY_LIMIT, (False, True), w.LIMIT_MEM, False),
    (4, (True, True), "", False),                      # ACTIVE_PROCESS_ZERO
])
def test_limit_from_message(msg, own, reason, act):
    assert w.limit_from_message(msg, own) == (reason, act)


def test_host_never_acts_on_a_childs_memory_notification():
    host = w.parse_args(with_base("--kind", "host", "--", r"C:\a.exe"))
    assert host.own() == (False, False)
    assert w.limit_from_message(w.MSG_JOB_MEMORY_LIMIT, host.own())[1] is False


def test_read_env_file(tmp_path):
    p = tmp_path / "env.json"
    p.write_text(json.dumps({"PATH": r"C:\x;C:\y", "中文": "值 空格", "EMPTY": ""}), encoding="utf-8")
    assert list(w.read_env_file(str(p)).items()) == [("EMPTY", ""), ("PATH", r"C:\x;C:\y"), ("中文", "值 空格")]
    for bad in ('{"A=B": "c"}', '["A"]', '{"A": 1}', '{"": "x"}'):
        p.write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError):
            w.read_env_file(str(p))


def test_result_object_has_tdbridges_fields():
    o = w.parse_args(with_base("--kind", "task", "--mem-limit", "8", "--", r"C:\a.exe"))
    r = w.new_result(o)
    # what the Windows suites read
    for key in ("kind", "reason", "exit_code", "windows_job_commit_peak_bytes", "total_processes",
                "tree_cleared", "active_after", "caller_elevated", "job_messages",
                "ignored_child_limit_notifications", "file_size_limit", "wall_seconds", "cpu_user_seconds",
                "leftover_at_main_exit", "mem_limit_bytes"):
        assert key in r, key
    assert r["file_size_limit"] == "unsupported" and r["exit_code"] is None
    # tdbridge omits limits that were not set
    assert "cpu_limit_seconds" not in r and "wall_limit_seconds" not in r


def test_a_usage_error_exits_2_before_anything_starts():
    cp = subprocess.run([sys.executable, "-I", w.__file__, *with_base("--kind", "task", "--file-size-limit", "5",
                                                                       "--", r"C:\a.exe")],
                        capture_output=True, text=True)
    assert cp.returncode == 2 and "no per-file size limit" in cp.stderr


def test_the_launcher_imports_the_standard_library_only():
    # -I: no PYTHONPATH, no site-packages of the backend; it must still import
    cp = subprocess.run([sys.executable, "-I", "-c",
                         f"import importlib.util as u, sys; s = u.spec_from_file_location('wl', {w.__file__!r}); "
                         "m = u.module_from_spec(s); s.loader.exec_module(m); "
                         "print(sorted(n for n in sys.modules if n.split('.')[0] in ('topdown_agent', 'psutil')))"],
                        capture_output=True, text=True)
    assert cp.returncode == 0 and cp.stdout.strip() == "[]", (cp.stdout, cp.stderr)


# ── the command line as is (desk-S2B2 → S4C: Git Bash) ─────────────────────

def test_command_line_is_passed_on_verbatim():
    line = r'"C:\\g\\bash.exe" "--norc" "-c" "echo *; cat @notes.txt; {echo,hi}"'
    o = w.parse_args(with_base("--kind", "task", "--command-line", line, "--", r"C:\g\bash.exe"))
    assert w.command_line_of(o) == line and o.argv == [r"C:\g\bash.exe"]
    # without it: the MSVCRT quoting, which leaves *, @file and {a,b} bare
    o = w.parse_args(with_base("--kind", "task", "--", r"C:\g\bash.exe", "-c", "echo *"))
    assert w.command_line_of(o) == r'C:\g\bash.exe -c "echo *"'
    o = w.parse_args(with_base("--kind", "task", "--", r"C:\g\bash.exe", "-c", "{echo,hi}"))
    assert w.command_line_of(o) == r"C:\g\bash.exe -c {echo,hi}"


def test_command_line_takes_only_the_program_after_the_separator():
    parse_err("only the program", *with_base("--kind", "task", "--command-line", "x", "--", r"C:\a.exe", "y"))
    parse_err("must not be empty", *with_base("--kind", "task", "--command-line", " ", "--", r"C:\a.exe"))


def test_compute_trees_opt_out_of_speed_throttling():
    # winpc (hybrid CPU): the backend's import took 11.2 s in a hidden service tree against 6.1 s
    # from a shell. The Windows half (the real process-information flag) is
    # test_a_task_or_service_tree_is_not_speed_throttled; here only which kinds get it.
    # analysis kernels (session/shared) compute for the user too; only the idle host stays throttleable
    assert set(w.UNTHROTTLED_KINDS) == {w.TASK, w.SERVICE, w.SESSION, w.SHARED}
    assert w.HOST not in w.UNTHROTTLED_KINDS
