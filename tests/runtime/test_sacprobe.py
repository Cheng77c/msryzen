"""desk-S4D: the shell's Smart App Control probe (platform_layer/sacprobe.py).

The Windows calls themselves (LoadLibraryExW, winreg, wevtapi) are exercised
on winpc by scripts/desk_s4d/; here the logic around them, with stand-ins.
"""
from __future__ import annotations

import json
import os
import types

import pytest

from topdown_agent.platform_layer import sacprobe


class _Key:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _winreg(value=None, error: Exception | None = None):
    def open_key(*_a):
        if error:
            raise error
        return _Key()
    return types.SimpleNamespace(HKEY_LOCAL_MACHINE=0, KEY_READ=0, OpenKey=open_key,
                                 QueryValueEx=lambda _k, name: (value, 4))


@pytest.mark.parametrize("value", [0, 1, 2])
def test_state_is_the_registry_value_read_by_the_backends_sac_module(value):
    # sacprobe loads desk-S3's service/sac.py by path; the raw value, not just "enforced"
    sac = sacprobe._sac()
    assert sac.policy_state(_winreg(value)) == value
    assert sac.enforced(_winreg(value)) is (value == 1)
    assert sacprobe.read_state(types.SimpleNamespace(policy_state=lambda: value)) == (value, None)


def test_state_unreadable_is_unknown_not_an_error():
    sac = sacprobe._sac()
    assert sac.policy_state(_winreg(error=FileNotFoundError(2, "no such key"))) is None
    assert sac.enforced(_winreg(error=FileNotFoundError(2, "no such key"))) is False
    assert sacprobe.read_state(types.SimpleNamespace(policy_state=lambda: None)) == (
        None, "the registry value cannot be read")


def test_the_probe_loads_sac_without_the_backend_packages():
    # the bundled interpreter runs the probe with -I and has none of the backend's dependencies:
    # loading sac.py must not import topdown_agent.service (whose __init__ needs them)
    import subprocess
    import sys
    code = ("import sys; sys.modules['pydantic'] = None; "
            "import runpy; m = runpy.run_path(sys.argv[1]); sac = m['_sac'](); "
            "print(sac.ERROR_CODE, 'topdown_agent.service' in sys.modules)")
    out = subprocess.run([sys.executable, "-I", "-c", code, sacprobe.__file__],
                         capture_output=True, text=True, timeout=60)
    assert out.stdout.strip() == "BLOCKED_BY_SMART_APP_CONTROL False", out.stderr


def test_candidates_are_every_pyd_dll_exe_under_the_roots(tmp_path):
    for rel in ["venv/Lib/a.pyd", "venv/Lib/b.PYD", "git/usr/bin/c.exe", "pg/lib/d.dll", "app/x.py", "e.dll.txt",
                "venv/pyvenv.cfg", "venv/Scripts/python.exe", "venv/Scripts/pythonw.exe", "venv/Scripts/litellm.exe",
                "venv/Scripts/f.dll", "tools/Scripts/g.exe"]:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"MZ")
    found = sorted(p.replace(str(tmp_path), "").replace("\\", "/") for p in sacprobe.candidates([str(tmp_path)]))
    # a venv's console-script launchers are skipped; its interpreter and a Scripts\ outside a venv are not
    assert found == ["/git/usr/bin/c.exe", "/pg/lib/d.dll", "/tools/Scripts/g.exe", "/venv/Lib/a.pyd",
                     "/venv/Lib/b.PYD", "/venv/Scripts/f.dll", "/venv/Scripts/python.exe", "/venv/Scripts/pythonw.exe"]


@pytest.mark.parametrize("workers", [1, 4])
def test_map_sorts_policy_refusals_from_other_failures(workers):
    errors = {"ok.pyd": 0, "sac.pyd": 4551, "hash.dll": 577, "x86.dll": 193}
    r = sacprobe.map_files(list(errors), errors.__getitem__, workers)
    assert r["files"] == 4
    assert r["blocked"] == [{"path": "sac.pyd", "error": 4551}, {"path": "hash.dll", "error": 577}]
    assert r["other"] == [{"path": "x86.dll", "error": 193}]


@pytest.mark.parametrize("workers", [1, 4])
def test_map_progress_file_is_atomic_throttled_and_ends_at_total(tmp_path, monkeypatch, workers):
    prog = tmp_path / "p.json"
    writes = []
    real_replace = sacprobe.os.replace

    def spy(src, dst):
        real_replace(src, dst)
        writes.append(json.loads(prog.read_text()))

    monkeypatch.setattr(sacprobe.os, "replace", spy)
    clock = [0.0]
    monkeypatch.setattr(sacprobe.time, "monotonic", lambda: clock[0])

    def load(p):
        clock[0] += 0.1  # 50 files = 5 s of fake time
        return 0

    r = sacprobe.map_files([f"f{i}.dll" for i in range(50)], load, workers, progress=str(prog))
    assert r["files"] == 50
    dones = [w["done"] for w in writes]
    assert all(w["total"] == 50 for w in writes)
    assert dones == sorted(dones) and dones[0] == 0 and dones[-1] == 50
    assert len(writes) < 15, "throttled to about once per second, not once per file"
    assert not (tmp_path / "p.json.tmp").exists()


def test_map_progress_is_optional_and_stdout_unchanged(tmp_path, monkeypatch, capsys):
    (tmp_path / "a.dll").write_bytes(b"")
    monkeypatch.setattr(sacprobe, "_win_loader", lambda: (lambda p: 0))
    monkeypatch.setattr(sacprobe, "read_state", lambda: (1, None))
    prog = tmp_path / "prog.json"
    assert sacprobe.main(["map", "--root", str(tmp_path), "--progress", str(prog)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert set(out) == {"state", "files", "blocked", "other", "seconds"} and out["files"] == 1
    assert json.loads(prog.read_text()) == {"done": 1, "total": 1}
    assert sacprobe.main(["map", "--root", str(tmp_path)]) == 0


def test_candidates_skip_the_named_dirs_so_a_second_pass_covers_the_rest(tmp_path):
    for rel in ["python/python.exe", "venv/Lib/a.pyd", "pg/bin/postgres.exe", "git/usr/bin/bash.exe", "tools/x/y.dll",
                "viewer/venv/Lib/v.pyd", "top.dll"]:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"MZ")
    startup = ["python", "pg", "viewer", "venv", "chatui"]
    first = sacprobe.candidates([str(tmp_path / d) for d in startup])
    rest = sacprobe.candidates([str(tmp_path)], skip=[str(tmp_path / d) for d in startup])
    rel = lambda ps: sorted(p.replace(str(tmp_path), "").replace("\\", "/") for p in ps)  # noqa: E731
    assert rel(first) == ["/pg/bin/postgres.exe", "/python/python.exe", "/venv/Lib/a.pyd", "/viewer/venv/Lib/v.pyd"]
    assert rel(rest) == ["/git/usr/bin/bash.exe", "/tools/x/y.dll", "/top.dll"]
    assert sorted(first + rest) == sorted(sacprobe.candidates([str(tmp_path)]))


def test_map_cli_takes_skip_root_and_low_priority(tmp_path, monkeypatch, capsys):
    for rel in ["venv/a.dll", "git/b.dll"]:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(b"")
    seen = []
    monkeypatch.setattr(sacprobe, "_win_loader", lambda: (lambda p: seen.append(p) or 0))
    monkeypatch.setattr(sacprobe, "read_state", lambda: (1, None))
    lowered = []
    monkeypatch.setattr(sacprobe, "_lower_priority", lambda: lowered.append(True))
    argv = ["map", "--root", str(tmp_path), "--skip-root", str(tmp_path / "venv")]
    assert sacprobe.main(argv) == 0
    assert [p.replace(str(tmp_path), "").replace("\\", "/") for p in seen] == ["/git/b.dll"]
    assert lowered == [], "normal priority unless asked"
    assert sacprobe.main([*argv, "--low-priority"]) == 0
    assert lowered == [True]


def test_lower_priority_sets_below_normal_and_never_raises(monkeypatch):
    calls = []
    fake = types.SimpleNamespace(
        windll=types.SimpleNamespace(kernel32=types.SimpleNamespace(
            GetCurrentProcess=lambda: -1, SetPriorityClass=lambda h, c: calls.append((h, c)) or 1)))
    monkeypatch.setitem(__import__("sys").modules, "ctypes", fake)
    sacprobe._lower_priority()
    assert calls == [(-1, 0x4000)]  # BELOW_NORMAL_PRIORITY_CLASS
    monkeypatch.setitem(__import__("sys").modules, "ctypes", types.SimpleNamespace())  # no windll (Linux): silently nothing
    sacprobe._lower_priority()


EVENT = """<Event xmlns='http://schemas.microsoft.com/win/2004/08/events/event'><System>
<EventID>3033</EventID><TimeCreated SystemTime='2026-09-25T13:49:18.759Z'/></System><EventData>
<Data Name='File Name'>\\Device\\HarddiskVolume3\\Users\\u\\venv\\_tiktoken.cp312-win_amd64.pyd</Data>
<Data Name='Process Name'>\\Device\\HarddiskVolume3\\Users\\u\\python\\python.exe</Data></EventData></Event>"""


def test_events_are_parsed():
    r = sacprobe.read_events(24, 10, reader=lambda h, n: [EVENT])
    assert r["readable"] is True
    assert r["events"] == [{"time": "2026-09-25T13:49:18.759Z", "id": 3033,
                            "file": "\\Device\\HarddiskVolume3\\Users\\u\\venv\\_tiktoken.cp312-win_amd64.pyd",
                            "process": "\\Device\\HarddiskVolume3\\Users\\u\\python\\python.exe"}]


def test_events_unreadable_say_why_and_never_raise():
    def denied(_h, _n):
        raise PermissionError(5, "Access is denied")
    r = sacprobe.read_events(24, 10, reader=denied)
    assert r == {"readable": False, "error": "PermissionError: [Errno 5] Access is denied", "events": []}


def test_cli_prints_one_ascii_json_line(capsys, monkeypatch):
    monkeypatch.setattr(sacprobe, "read_state", lambda: (None, "the registry value cannot be read"))
    assert sacprobe.main(["state"]) == 0
    out = capsys.readouterr().out
    assert out.isascii() and out.count("\n") == 1
    assert json.loads(out) == {"state": None, "error": "the registry value cannot be read"}


# ── spool: the install-time overlap (map while the payload is still being extracted) ─────────────────
import threading  # noqa: E402
import time  # noqa: E402


def _batch(spool, n, *paths):
    """What the shell does: write the batch under another name, then rename it (complete or absent)."""
    tmp = spool / f"q-{n:04d}.tmp"
    tmp.write_text("\n".join(paths) + "\n", encoding="utf-8")
    tmp.rename(spool / f"q-{n:04d}.lst")


def _rel(root):
    """The probe is handed paths relative to its root and loads root + path: tests see the relative part."""
    prefix = os.path.join(str(root), "")
    return lambda p: p[len(prefix):] if p.startswith(prefix) else p


def _run_spool(spool, load, **kw):
    out = {}
    root = kw.pop("root", spool)
    rel = _rel(root)
    t = threading.Thread(target=lambda: out.update(
        sacprobe.spool_map(str(spool), lambda p: load(rel(p)), root=str(root), poll=0.005, **kw)))
    t.start()
    return t, out


def test_registry_state_matches_the_backends_sac_module_names_and_values():
    sac = sacprobe._sac()
    assert (sacprobe.POLICY_KEY, sacprobe.POLICY_VALUE) == (sac.POLICY_KEY, sac.POLICY_VALUE)
    for v in (0, 1, 2):
        assert sacprobe.registry_state(_winreg(v)) == v == sac.policy_state(_winreg(v))
    assert sacprobe.registry_state(_winreg(error=FileNotFoundError(2, "no key"))) is None


def test_spool_maps_batches_as_they_arrive_and_finishes_at_end(tmp_path):
    mapped = []
    errors = {"a.pyd": 0, "b.dll": 4551, "c.dll": 193, "d.exe": 577}

    def load(p):
        mapped.append(p)
        return errors[p]

    t, out = _run_spool(tmp_path, load, workers=2)
    _batch(tmp_path, 1, "a.pyd", "b.dll")
    deadline = time.monotonic() + 5
    while len(mapped) < 2 and time.monotonic() < deadline:   # mapped BEFORE END exists: that is the overlap
        time.sleep(0.005)
    assert sorted(mapped) == ["a.pyd", "b.dll"] and t.is_alive() and not (tmp_path / "END").exists()
    _batch(tmp_path, 2, "c.dll", "d.exe")
    (tmp_path / "END").write_text("")
    t.join(5)
    assert not t.is_alive()
    assert out["files"] == 4 and out["aborted"] is False
    rel = _rel(tmp_path)
    assert sorted(rel(b["path"]) for b in out["blocked"]) == ["b.dll", "d.exe"]
    assert [{**o, "path": rel(o["path"])} for o in out["other"]] == [{"path": "c.dll", "error": 193}]


def test_spool_end_with_batches_already_there_still_maps_all_of_them(tmp_path):
    # END is read before the directory is listed: a batch written just before END is never missed
    for i in range(3):
        _batch(tmp_path, i, f"f{i}.dll")
    (tmp_path / "END").write_text("")
    r = sacprobe.spool_map(str(tmp_path), lambda p: 0, root=str(tmp_path), workers=4, poll=0.005)
    assert r["files"] == 3 and r["blocked"] == []


def test_spool_ignores_a_batch_that_is_not_complete_yet(tmp_path):
    (tmp_path / "q-0001.tmp").write_text("half.dll\n", encoding="utf-8")   # not renamed yet
    (tmp_path / "END").write_text("")
    r = sacprobe.spool_map(str(tmp_path), lambda p: 0, root=str(tmp_path), workers=1, poll=0.005)
    assert r["files"] == 0


def test_spool_abort_stops_without_mapping_the_rest(tmp_path):
    gate = threading.Event()
    mapped = []

    def load(p):
        mapped.append(p)
        gate.wait(5)
        return 0

    t, out = _run_spool(tmp_path, load, workers=1)
    _batch(tmp_path, 1, *[f"f{i}.dll" for i in range(20)])
    deadline = time.monotonic() + 5
    while not mapped and time.monotonic() < deadline:
        time.sleep(0.005)
    (tmp_path / "ABORT").write_text("")
    time.sleep(0.05)
    gate.set()
    t.join(5)
    assert not t.is_alive() and out["aborted"] is True
    assert len(mapped) < 20, "queued files that had not started are cancelled"


def test_spool_directory_removed_means_abort_not_a_hang(tmp_path):
    spool = tmp_path / "gone"
    spool.mkdir()
    t, out = _run_spool(spool, lambda p: 0, workers=1)
    spool.rmdir()
    t.join(5)
    assert not t.is_alive() and out["aborted"] is True


def test_spool_progress_carries_state_and_a_growing_total(tmp_path):
    prog = tmp_path / "progress.json"
    spool = tmp_path / "s"
    spool.mkdir()
    t, out = _run_spool(spool, lambda p: 0, workers=2, progress=str(prog), state=1)
    deadline = time.monotonic() + 5
    while not prog.exists() and time.monotonic() < deadline:
        time.sleep(0.005)
    assert json.loads(prog.read_text()) == {"state": 1, "done": 0, "total": 0}, "written at start: the shell reads the state from it"
    _batch(spool, 1, "a.dll", "b.dll", "c.dll")
    (spool / "END").write_text("")
    t.join(5)
    assert json.loads(prog.read_text()) == {"state": 1, "done": 3, "total": 3}


def test_spool_cli_state_0_answers_at_once_without_a_channel(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sacprobe, "registry_state", lambda: 0)
    monkeypatch.setattr(sacprobe, "_win_loader", lambda: pytest.fail("SAC off: nothing is loaded"))
    assert sacprobe.main(["spool", "--spool", str(tmp_path / "never-created"), "--root", str(tmp_path)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out == {"state": 0, "files": 0, "blocked": [], "other": [], "aborted": False, "seconds": 0.0}


def test_spool_cli_enforced_maps_and_prints_one_json_line(tmp_path, monkeypatch, capsys):
    mapped = []
    monkeypatch.setattr(sacprobe, "registry_state", lambda: 1)
    rel = _rel(tmp_path / "root")
    monkeypatch.setattr(sacprobe, "_win_loader", lambda: (lambda p: mapped.append(rel(p)) or (4551 if rel(p) == "x.dll" else 0)))
    monkeypatch.setattr(sacprobe, "SPOOL_POLL_S", 0.005)
    spool = tmp_path / "spool"
    spool.mkdir()
    _batch(spool, 1, "x.dll", "y.pyd")
    (spool / "END").write_text("")
    argv = ["spool", "--spool", str(spool), "--workers", "2"]
    with pytest.raises(SystemExit):   # --root is required: without it nothing could be checked
        sacprobe.main(argv)
    capsys.readouterr()
    assert sacprobe.main([*argv, "--root", str(tmp_path / "root")]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["state"] == 1 and out["files"] == 2
    assert out["blocked"] == [{"path": os.path.join(str(tmp_path / "root"), "x.dll"), "error": 4551}]
    assert sorted(mapped) == ["x.dll", "y.pyd"]


def test_map_skip_files_leaves_out_what_the_overlap_already_mapped(tmp_path, monkeypatch, capsys):
    for rel in ["venv/a.dll", "venv/b.pyd", "git/c.exe"]:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(b"")
    done = tmp_path / "done.txt"
    done.write_text(str(tmp_path / "venv" / "a.dll") + "\n", encoding="utf-8")
    seen = []
    monkeypatch.setattr(sacprobe, "_win_loader", lambda: (lambda p: seen.append(p) or 0))
    monkeypatch.setattr(sacprobe, "read_state", lambda: (1, None))
    assert sacprobe.main(["map", "--root", str(tmp_path / "venv"), "--root", str(tmp_path / "git"), "--skip-files", str(done)]) == 0
    assert sorted(p.replace(str(tmp_path), "").replace("\\", "/") for p in seen) == ["/git/c.exe", "/venv/b.pyd"]
    assert json.loads(capsys.readouterr().out)["files"] == 2


# ── spool: a batch file may only name files under the root it was started with (review M1) ───────────
def _spool_once(tmp_path, entries, *, root=None, load=None):
    """One batch, then END; returns (what was loaded, the result)."""
    root = root or (tmp_path / "root")
    root.mkdir(exist_ok=True)
    spool = tmp_path / "spool"
    spool.mkdir(exist_ok=True)
    loaded = []
    _batch(spool, 1, *entries)
    (spool / "END").write_text("")
    r = sacprobe.spool_map(str(spool), lambda p: loaded.append(p) or (load(p) if load else 0), root=str(root),
                           workers=2, poll=0.005)
    return loaded, r


@pytest.mark.parametrize("entry", [
    "/etc/passwd.dll", "\\\\host\\share\\x.dll", "\\Windows\\x.dll", "C:\\Windows\\x.dll", "C:x.dll", "a.dll:stream",
    "../outside.dll", "sub/../../outside.dll", "sub\\..\\..\\outside.dll", "..", "sub/..",
])
def test_spool_rejects_entries_that_are_not_relative_paths_inside_the_root(tmp_path, entry):
    loaded, r = _spool_once(tmp_path, [entry, "ok.dll"])
    assert [os.path.basename(p) for p in loaded] == ["ok.dll"], "the forged entry is never loaded"
    assert r["files"] == 2 and r["blocked"] == [], "counted, so the shell sees a count that no longer matches what it sent"
    (bad,) = r["other"]
    assert bad["path"] == entry and bad["error"] == -1 and bad["reason"]


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="needs symlinks")
def test_spool_rejects_a_symlink_that_leads_out_of_the_root(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "evil.dll").write_bytes(b"MZ")
    root = tmp_path / "root"
    root.mkdir()
    try:
        os.symlink(outside, root / "link", target_is_directory=True)
    except OSError:
        pytest.skip("cannot create symlinks here")
    loaded, r = _spool_once(tmp_path, ["link/evil.dll", "fine.dll"], root=root)
    assert [os.path.basename(p) for p in loaded] == ["fine.dll"]
    assert [o["path"] for o in r["other"]] == ["link/evil.dll"]


def test_spool_maps_nested_relative_entries_and_reports_the_joined_path(tmp_path):
    loaded, r = _spool_once(tmp_path, ["venv/Lib/a.pyd", "venv\\Lib\\b.pyd"], load=lambda p: 4551)
    assert sorted(loaded) == sorted(os.path.join(str(tmp_path / "root"), x) for x in ["venv/Lib/a.pyd", "venv\\Lib\\b.pyd"])
    assert r["files"] == 2 and len(r["blocked"]) == 2 and r["other"] == []
    assert all(b["path"].startswith(str(tmp_path / "root")) for b in r["blocked"]), "the shell strips the root it knows"
