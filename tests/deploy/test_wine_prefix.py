from __future__ import annotations

import os
import stat
import threading
from pathlib import Path

import pytest

from topdown_agent import wine_prefix
from topdown_agent.platform_layer import file_lock


def _make_fake_wine_bin(root: Path, *, with_wineserver: bool = True) -> Path:
    bin_dir = root / "wine" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    wine = bin_dir / "wine"
    wine.write_bytes(b"\x7fELFfake-wine")
    wine.chmod(0o755)
    if with_wineserver:
        server = bin_dir / "wineserver"
        server.write_bytes(b"\x7fELFfake-wineserver")
        server.chmod(0o755)
    return bin_dir


def _populate_prefix(prefix: Path) -> None:
    (prefix / "drive_c").mkdir(parents=True, exist_ok=True)
    (prefix / "dosdevices").mkdir(parents=True, exist_ok=True)
    (prefix / "system.reg").write_text("WINE REGISTRY Version 2\n", encoding="utf-8")
    (prefix / "user.reg").write_text("WINE REGISTRY Version 2\n", encoding="utf-8")
    (prefix / ".update-timestamp").write_text("123456\n", encoding="utf-8")


def _success_runner(calls: list[dict[str, object]]):
    def run(argv, env, cwd, timeout):
        calls.append({"argv": list(argv), "env": dict(env), "cwd": cwd, "timeout": timeout})
        if "wineboot" in argv:
            _populate_prefix(Path(env["WINEPREFIX"]))
        return wine_prefix.RunOutcome(returncode=0)

    return run


def test_ensure_prefix_creates_missing_parent_0700_and_is_idempotent(tmp_path: Path) -> None:
    bin_dir = _make_fake_wine_bin(tmp_path)
    prefix = tmp_path / "deep" / "state" / "wine-prefix"
    calls: list[dict[str, object]] = []

    first = wine_prefix.ensure_prefix(bin_dir, prefix, runner=_success_runner(calls))
    second = wine_prefix.ensure_prefix(bin_dir, prefix, runner=_success_runner(calls))

    assert first.status == wine_prefix.STATUS_CREATED
    assert first.ok is True
    assert first.prefix == prefix
    assert stat.S_IMODE(prefix.parent.stat().st_mode) == 0o700
    assert second.status == wine_prefix.STATUS_EXISTED
    assert second.ok is True
    assert [call["argv"][-2:] for call in calls] == [
        ["wineboot", "--init"],
        [str(bin_dir / "wineserver"), "-w"],
    ]


def test_ensure_prefix_supports_spaces_unicode_and_readonly_wine_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_dir = _make_fake_wine_bin(tmp_path / "install dir \u6d4b\u8bd5")
    prefix = tmp_path / "state \u72b6\u6001" / "wine \u524d\u7f00"
    monkeypatch.delenv("HOME", raising=False)
    monkeypatch.setenv("DISPLAY", ":99")
    calls: list[dict[str, object]] = []

    bin_dir.chmod(0o555)
    try:
        result = wine_prefix.ensure_prefix(bin_dir, prefix, runner=_success_runner(calls))
    finally:
        bin_dir.chmod(0o755)

    assert result.status == wine_prefix.STATUS_CREATED
    assert result.ok is True
    env = calls[0]["env"]
    assert isinstance(env, dict)
    assert env["WINEPREFIX"] == str(prefix)
    assert env["HOME"] == str(prefix.parent)
    assert env["WINEDEBUG"] == "-all"
    assert env["WINEDLLOVERRIDES"] == "mshtml=d"
    assert "DISPLAY" not in env
    assert calls[0]["cwd"] == prefix.parent


def test_ensure_prefix_concurrent_callers_create_once_and_wait(tmp_path: Path) -> None:
    bin_dir = _make_fake_wine_bin(tmp_path, with_wineserver=False)
    prefix = tmp_path / "state" / "wine-prefix"
    entered = threading.Event()
    release = threading.Event()
    boot_count = 0
    boot_lock = threading.Lock()

    def slow_runner(argv, env, cwd, timeout):
        nonlocal boot_count
        with boot_lock:
            boot_count += 1
        entered.set()
        assert release.wait(timeout=5.0)
        _populate_prefix(Path(env["WINEPREFIX"]))
        return wine_prefix.RunOutcome(returncode=0)

    results: list[wine_prefix.PrefixResult] = []

    def worker() -> None:
        results.append(wine_prefix.ensure_prefix(bin_dir, prefix, timeout=10.0, runner=slow_runner))

    first_thread = threading.Thread(target=worker)
    second_thread = threading.Thread(target=worker)
    first_thread.start()
    assert entered.wait(timeout=5.0)
    second_thread.start()
    release.set()
    first_thread.join(timeout=5.0)
    second_thread.join(timeout=5.0)

    assert boot_count == 1
    assert sorted(result.status for result in results) == [
        wine_prefix.STATUS_CREATED,
        wine_prefix.STATUS_EXISTED,
    ]
    assert all(result.ok for result in results)


def test_ensure_prefix_recreates_half_created_prefix_after_interrupted_wineboot(tmp_path: Path) -> None:
    bin_dir = _make_fake_wine_bin(tmp_path, with_wineserver=False)
    prefix = tmp_path / "state" / "wine-prefix"

    def crash_runner(argv, env, cwd, timeout):
        target = Path(env["WINEPREFIX"])
        (target / "drive_c").mkdir(parents=True, exist_ok=True)
        (target / "system.reg").write_text("partial", encoding="utf-8")
        return wine_prefix.RunOutcome(returncode=137, output="killed")

    failed = wine_prefix.ensure_prefix(bin_dir, prefix, runner=crash_runner)
    assert failed.status == wine_prefix.STATUS_FAILED
    assert failed.ok is False
    assert "137" in failed.reason
    assert wine_prefix.is_prefix_ready(prefix) is False

    calls: list[dict[str, object]] = []
    recovered = wine_prefix.ensure_prefix(bin_dir, prefix, runner=_success_runner(calls))
    assert recovered.status == wine_prefix.STATUS_CREATED
    assert recovered.ok is True
    assert wine_prefix.is_prefix_ready(prefix) is True
    assert len(calls) == 1


def test_ensure_prefix_refuses_to_wipe_directory_with_unrecognized_files(tmp_path: Path) -> None:
    bin_dir = _make_fake_wine_bin(tmp_path, with_wineserver=False)
    prefix = tmp_path / "state" / "wine-prefix"
    prefix.mkdir(parents=True)
    user_file = prefix / "important.txt"
    user_file.write_text("keep me", encoding="utf-8")
    calls: list[dict[str, object]] = []

    result = wine_prefix.ensure_prefix(bin_dir, prefix, runner=_success_runner(calls))

    assert result.status == wine_prefix.STATUS_FAILED
    assert result.ok is False
    assert "unrecognized entries" in result.reason
    assert user_file.read_text(encoding="utf-8") == "keep me"
    assert calls == []


def test_ensure_prefix_rejects_symlink_and_regular_file(tmp_path: Path) -> None:
    bin_dir = _make_fake_wine_bin(tmp_path, with_wineserver=False)
    target = tmp_path / "real-dir"
    target.mkdir()
    link = tmp_path / "state" / "link-prefix"
    link.parent.mkdir()
    link.symlink_to(target)

    file_prefix = tmp_path / "state" / "file-prefix"
    file_prefix.write_text("not a dir", encoding="utf-8")

    link_res = wine_prefix.ensure_prefix(bin_dir, link, runner=_success_runner([]))
    file_res = wine_prefix.ensure_prefix(bin_dir, file_prefix, runner=_success_runner([]))

    assert link_res.status == wine_prefix.STATUS_FAILED
    assert "symlink" in link_res.reason
    assert file_res.status == wine_prefix.STATUS_FAILED
    assert "not a directory" in file_res.reason


@pytest.mark.parametrize(
    ("outcome", "expected_fragment"),
    [
        (wine_prefix.RunOutcome(returncode=None, timed_out=True), "timed out"),
        (wine_prefix.RunOutcome(returncode=2, output="line1\nfatal error"), "exit code 2: fatal error"),
        (wine_prefix.RunOutcome(returncode=0), "without creating"),
    ],
    ids=["timeout", "nonzero-exit", "missing-files"],
)
def test_ensure_prefix_reports_wineboot_failures(
    tmp_path: Path,
    outcome: wine_prefix.RunOutcome,
    expected_fragment: str,
) -> None:
    bin_dir = _make_fake_wine_bin(tmp_path, with_wineserver=False)
    prefix = tmp_path / "state" / "wine-prefix"

    result = wine_prefix.ensure_prefix(
        bin_dir,
        prefix,
        runner=lambda argv, env, cwd, timeout: outcome,
    )

    assert result.status == wine_prefix.STATUS_FAILED
    assert result.ok is False
    assert expected_fragment in result.reason


def test_ensure_prefix_reports_missing_wine_and_oserror(tmp_path: Path) -> None:
    missing_res = wine_prefix.ensure_prefix(tmp_path / "missing-bin", tmp_path / "state" / "wine-prefix")
    assert missing_res.status == wine_prefix.STATUS_FAILED
    assert "wine executable not found" in missing_res.reason

    bin_dir = _make_fake_wine_bin(tmp_path, with_wineserver=False)

    def raise_oserror(argv, env, cwd, timeout):
        raise OSError("exec format error")

    err_res = wine_prefix.ensure_prefix(bin_dir, tmp_path / "state" / "wine-prefix", runner=raise_oserror)
    assert err_res.status == wine_prefix.STATUS_FAILED
    assert "exec format error" in err_res.reason


def test_ensure_prefix_reports_lock_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bin_dir = _make_fake_wine_bin(tmp_path, with_wineserver=False)
    prefix = tmp_path / "state" / "wine-prefix"

    def fail_lock(path, *, timeout=None):
        raise file_lock.LockTimeout("locked elsewhere")

    monkeypatch.setattr(wine_prefix.file_lock, "exclusive", fail_lock)

    result = wine_prefix.ensure_prefix(bin_dir, prefix, lock_timeout=0.1, runner=_success_runner([]))

    assert result.status == wine_prefix.STATUS_FAILED
    assert "timed out waiting for prefix lock" in result.reason


@pytest.mark.parametrize(
    ("setup_kind", "expected"),
    [
        ("missing", False),
        ("empty", False),
        ("no_user_reg", False),
        ("empty_system_reg", False),
        ("init_marker", False),
        ("complete", True),
    ],
)
def test_is_prefix_ready_truth_table(tmp_path: Path, setup_kind: str, expected: bool) -> None:
    prefix = tmp_path / "state" / "wine-prefix"
    prefix.parent.mkdir(parents=True, exist_ok=True)
    if setup_kind == "empty":
        prefix.mkdir()
    elif setup_kind == "no_user_reg":
        _populate_prefix(prefix)
        (prefix / "user.reg").unlink()
    elif setup_kind == "empty_system_reg":
        _populate_prefix(prefix)
        (prefix / "system.reg").write_text("", encoding="utf-8")
    elif setup_kind == "init_marker":
        _populate_prefix(prefix)
        (prefix.parent / f".{prefix.name}.initializing").touch()
    elif setup_kind == "complete":
        _populate_prefix(prefix)

    assert wine_prefix.is_prefix_ready(prefix) is expected
    assert os.path.isabs(str(prefix))
