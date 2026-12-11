"""Tests for situation-1 offline tool-pack import, security boundaries, and ToolService integration."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
import yaml
import zstandard

from deploy.packer import PackerBackends, execute_plan, plan_packs
from topdown_agent.service import tool_supply
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_tar_gz_bytes(files: dict[str, tuple[bytes, int]]) -> bytes:
    """Byte-identical for identical input (gzip mtime pinned), so two builds of a pack compare equal."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, (data, mode) in sorted(files.items()):
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            info.mode = mode
            tf.addfile(info, io.BytesIO(data))
    return gzip.compress(buf.getvalue(), mtime=0)


class _NoopPixi:
    def pack(self, lock_file: Path, platform: str, dest_dir: Path) -> None:
        raise AssertionError("pixi backend should not be called")


class _MapFetch:
    def __init__(self, payloads: dict[str, bytes]) -> None:
        self._payloads = payloads

    def download(self, url: str, dest_file: Path) -> None:
        dest_file.parent.mkdir(parents=True, exist_ok=True)
        dest_file.write_bytes(self._payloads[url])


def _build_two_base_offline_packs(tmp_path: Path, sage_version: str = "0.14.7") -> tuple[Path, Path]:
    """Use deploy.packer to emit realistic offline packs for toppic-suite@1.8.1 and sage@<sage_version>."""
    packs_dir = tmp_path / "packs"
    toppic_tgz = _make_tar_gz_bytes({
        "toppic-suite/bin/topfd": (b"#!/bin/sh\necho 'TopFD 1.8.1 options'\n", 0o755),
        "toppic-suite/bin/toppic": (b"#!/bin/sh\necho 'TopPIC 1.8.1 options'\n", 0o755),
    })
    sage_tgz = _make_tar_gz_bytes({
        "sage-v0.14.7/sage": (b"#!/bin/sh\necho 'sage 0.14.6'\n", 0o755),
    })
    toppic_url = "https://downloads.example.invalid/toppic-suite-1.8.1-linux.tar.gz"
    sage_url = "https://downloads.example.invalid/sage-v0.14.7-linux.tar.gz"

    suites = [
        (
            "toppic-suite",
            "1.8.1",
            {
                "pack_schema": 1,
                "id": "toppic-suite",
                "version": "1.8.1",
                "pack_rev": 1,
                "license": {"spdx": "Apache-2.0", "redistributable": True},
                "platforms": {
                    "linux-64": {
                        "source": "fetch",
                        "file": "toppic-suite-1.8.1-linux.tar.gz",
                        "url": toppic_url,
                        "sha256": _sha256_bytes(toppic_tgz),
                    },
                },
                "probe": {"files": ["toppic", "topfd"]},
            },
        ),
        (
            "sage",
            sage_version,
            {
                "pack_schema": 1,
                "id": "sage",
                "version": sage_version,
                "pack_rev": 1,
                "license": {"spdx": "MIT", "redistributable": True},
                "platforms": {
                    "linux-64": {
                        "source": "fetch",
                        "file": "sage-v0.14.7-linux.tar.gz",
                        "url": sage_url,
                        "sha256": _sha256_bytes(sage_tgz),
                    },
                },
                "probe": {"files": ["sage"]},
            },
        ),
    ]
    for sid, ver, doc in suites:
        sdir = packs_dir / sid / ver
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "suite.yml").write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")

    out_dir = tmp_path / "packs-offline"
    only = ("toppic-suite@1.8.1", f"sage@{sage_version}")
    plan = plan_packs("linux-64", packs_dir=packs_dir, only=only, out_dir=out_dir)
    execute_plan(
        plan,
        out_dir=out_dir,
        backends=PackerBackends(pixi=_NoopPixi(), fetch=_MapFetch({toppic_url: toppic_tgz, sage_url: sage_tgz})),
    )
    return packs_dir, out_dir


def _write_raw_tar_zst(dest: Path, entries: list[tuple[tarfile.TarInfo, bytes | None]]) -> None:
    cctx = zstandard.ZstdCompressor(level=1)
    with (
        dest.open("wb") as raw_fh,
        cctx.stream_writer(raw_fh, closefd=False) as zstd_fh,
        tarfile.open(fileobj=zstd_fh, mode="w|") as tf,
    ):
        for info, payload in entries:
            if payload is not None:
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
            else:
                tf.addfile(info)


def test_import_preinstalled_offline_packs_makes_both_suites_available_without_toml_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool_supply._reset_for_tests()
    _, offline_dir = _build_two_base_offline_packs(tmp_path)
    data_dir = tmp_path / "data"
    state_dir = tmp_path / "state"
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("MSRYZEN_DATA_DIR", str(data_dir))
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state_dir))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))

    summary = tool_supply.import_offline_packs(offline_dir, state_dir=state_dir)
    assert summary["skipped"] == []
    by_id = {entry["suite"]: entry for entry in summary["imported"]}
    assert set(by_id) == {"toppic-suite", "sage"}
    assert by_id["toppic-suite"]["version"] == "1.8.1"
    assert by_id["sage"]["version"] == "0.14.7"
    assert Path(by_id["toppic-suite"]["root"]).is_absolute()
    assert Path(by_id["sage"]["root"]).is_absolute()
    assert (state_dir / "tools" / "toppic-suite" / "1.8.1" / "pack-manifest.json").is_file()
    assert (state_dir / "tools" / "sage" / "0.14.7" / "pack-manifest.json").is_file()

    # Empty tool_service.toml with NO [tools.*] sections; ToolService must still resolve all three tools.
    cfg = tmp_path / "tool_service.toml"
    cfg.write_text("[supply]\nbundled = []\n\n[process]\ndefault_threads = 4\n", encoding="utf-8")
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg))
    svc = ToolService.from_config_file(cfg, verify_binaries=False)

    for tool_name in ("topfd", "toppic", "sage"):
        sup = svc.supply(TOOL_SPECS[tool_name])
        assert sup.state in (tool_supply.INSTALLED, tool_supply.BUNDLED), (tool_name, sup)
        assert Path(sup.binary).is_file(), (tool_name, sup)
        assert os.access(sup.binary, os.X_OK), (tool_name, sup)

    # Re-importing the exact same directory is idempotent and reports all suites under skipped.
    second = tool_supply.import_offline_packs(offline_dir, state_dir=state_dir)
    assert second["imported"] == []
    assert {entry["suite"]: entry["version"] for entry in second["skipped"]} == {
        "toppic-suite": "1.8.1",
        "sage": "0.14.7",
    }
    assert all(Path(entry["root"]).is_absolute() for entry in second["skipped"])


def test_import_rejects_sha256_mismatch_without_leaving_partial_files(tmp_path: Path) -> None:
    _, offline_dir = _build_two_base_offline_packs(tmp_path)
    state_dir = tmp_path / "state"
    # Tamper the second archive; neither pack should be committed when any pack fails verification.
    toppic_arc = offline_dir / "toppic-suite@1.8.1-linux-64.tar.zst"
    toppic_arc.write_bytes(toppic_arc.read_bytes() + b"tampered")

    with pytest.raises(tool_supply.OfflineImportError, match="sha256"):
        tool_supply.import_offline_packs(offline_dir, state_dir=state_dir)

    tools_root = state_dir / "tools"
    assert not (tools_root / "sage").exists()
    assert not (tools_root / "toppic-suite").exists()
    assert not list(tools_root.glob("**/.*stage*"))


def test_tool_supply_cli_import_offline_outputs_json_and_fails_cleanly(tmp_path: Path) -> None:
    _, offline_dir = _build_two_base_offline_packs(tmp_path)
    state_dir = tmp_path / "cli-state"
    cmd = [
        sys.executable,
        "-m",
        "topdown_agent.service.tool_supply",
        "import-offline",
        str(offline_dir),
        "--state-dir",
        str(state_dir),
    ]

    first = subprocess.run(cmd, check=False, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    # One JSON line, so callers that read the last stdout line (the Windows desktop) get the whole summary.
    assert first.stdout.endswith("\n") and first.stdout.count("\n") == 1, first.stdout
    first_json = json.loads(first.stdout)
    assert first_json["skipped"] == []
    assert {e["suite"]: e["version"] for e in first_json["imported"]} == {
        "toppic-suite": "1.8.1",
        "sage": "0.14.7",
    }
    assert all(Path(e["root"]).is_absolute() for e in first_json["imported"])

    second = subprocess.run(cmd, check=False, capture_output=True, text=True)
    assert second.returncode == 0, second.stderr
    second_json = json.loads(second.stdout)
    assert second_json["imported"] == []
    assert {e["suite"] for e in second_json["skipped"]} == {"toppic-suite", "sage"}

    # Corrupted archive must exit non-zero with empty stdout and zero partial installs.
    bad_state = tmp_path / "cli-bad-state"
    sage_arc = offline_dir / "sage@0.14.7-linux-64.tar.zst"
    sage_arc.write_bytes(sage_arc.read_bytes() + b"corrupt")
    bad = subprocess.run(
        [
            sys.executable,
            "-m",
            "topdown_agent.service.tool_supply",
            "import-offline",
            str(offline_dir),
            "--state-dir",
            str(bad_state),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0
    assert bad.stdout.strip() == ""
    assert "sha256" in bad.stderr.lower()
    assert not (bad_state / "tools" / "toppic-suite").exists()
    assert not (bad_state / "tools" / "sage").exists()


@pytest.mark.parametrize("attack_kind", ["traversal", "symlink", "hardlink"])
def test_import_rejects_unsafe_archive_entries(tmp_path: Path, attack_kind: str) -> None:
    bad_arc = tmp_path / "evil@1.0.0-linux-64.tar.zst"
    entries: list[tuple[tarfile.TarInfo, bytes | None]] = []
    if attack_kind == "traversal":
        info = tarfile.TarInfo(name="evil/1.0.0/../../escaped.txt")
        info.type = tarfile.REGTYPE
        entries.append((info, b"pwn"))
    elif attack_kind == "symlink":
        info = tarfile.TarInfo(name="evil/1.0.0/env/link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        entries.append((info, None))
    else:
        info = tarfile.TarInfo(name="evil/1.0.0/env/hard")
        info.type = tarfile.LNKTYPE
        info.linkname = "evil/1.0.0/suite.yml"
        entries.append((info, None))
    _write_raw_tar_zst(bad_arc, entries)

    tools_root = tmp_path / "tools"
    with pytest.raises(tool_supply.OfflineImportError):
        tool_supply.import_offline_pack(bad_arc, tools_root=tools_root)

    assert not (tools_root / "evil").exists()
    assert not (tmp_path / "escaped.txt").exists()


def test_import_falls_back_to_state_tools_root_when_install_dir_is_readonly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool_supply._reset_for_tests()
    _, offline_dir = _build_two_base_offline_packs(tmp_path)
    ro_install = tmp_path / "readonly-install"
    ro_install.mkdir()
    state_dir = tmp_path / "user-state"
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("MSRYZEN_DATA_DIR", str(ro_install))
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state_dir))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))

    # Simulate a read-only install root (works both as non-root and under root containers).
    orig_mkdir = Path.mkdir

    def _ro_mkdir(self: Path, *args, **kwargs):
        if str(self).startswith(str(ro_install)):
            raise PermissionError(13, "Read-only file system", str(self))
        return orig_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", _ro_mkdir)

    summary = tool_supply.import_offline_packs(
        offline_dir,
        state_dir=state_dir,
        tools_root=ro_install / "tools",
    )
    assert {e["suite"] for e in summary["imported"]} == {"toppic-suite", "sage"}
    for entry in summary["imported"]:
        assert entry["root"].startswith(str((state_dir / "tools").resolve()))
    assert (state_dir / "tools" / "sage" / "0.14.7" / "pack-manifest.json").is_file()
    assert not (ro_install / "tools").exists()

    cfg = tmp_path / "tool_service.toml"
    cfg.write_text("[supply]\nbundled = []\n", encoding="utf-8")
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg))
    svc = ToolService.from_config_file(cfg, verify_binaries=False)
    sup = svc.supply(TOOL_SPECS["sage"])
    assert sup.state in (tool_supply.INSTALLED, tool_supply.BUNDLED)
    assert str(state_dir / "tools") in sup.binary


def test_concurrent_offline_import_across_processes_and_threads_is_safe(tmp_path: Path) -> None:
    """Concurrent import (install.sh + first launch) must serialize via flock without bare OSError."""
    from concurrent.futures import ThreadPoolExecutor

    _, offline_dir = _build_two_base_offline_packs(tmp_path)

    # 1. Two concurrent OS processes importing into the same state/tools root.
    proc_state = tmp_path / "proc-state"
    cmd = [
        sys.executable, "-m", "topdown_agent.service.tool_supply",
        "import-offline", str(offline_dir),
        "--state-dir", str(proc_state),
    ]
    p1 = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    p2 = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out1, err1 = p1.communicate(timeout=60)
    out2, err2 = p2.communicate(timeout=60)
    assert p1.returncode == 0, err1
    assert p2.returncode == 0, err2
    r1 = json.loads(out1)
    r2 = json.loads(out2)
    assert len(r1["imported"]) + len(r2["imported"]) == 2
    assert len(r1["skipped"]) + len(r2["skipped"]) == 2

    # 2. Two concurrent threads importing into a fresh tools root.
    thread_state = tmp_path / "thread-state"
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(tool_supply.import_offline_packs, offline_dir, state_dir=thread_state)
        f2 = pool.submit(tool_supply.import_offline_packs, offline_dir, state_dir=thread_state)
        t1, t2 = f1.result(), f2.result()
    assert len(t1["imported"]) + len(t2["imported"]) == 2
    assert len(t1["skipped"]) + len(t2["skipped"]) == 2


def test_supervisor_import_skips_rehashing_when_manifest_digest_matches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Supervisor startup compares only the bundled manifest digest once synced instead of rehashing all files."""
    from tests.launcher.conftest import FakeClock, FakeProcessRunner, make_fake_runtime, make_test_paths
    from topdown_agent.launcher import offline_packs
    from topdown_agent.launcher.supervisor import SupervisorController, SupervisorDeps

    _, offline_dir = _build_two_base_offline_packs(tmp_path)
    paths = make_test_paths(tmp_path / "sup")
    runtime = make_fake_runtime(paths.data_dir)
    shutil.copytree(offline_dir, runtime.packs_offline_dir)
    ws = tmp_path / "ws"
    ws.mkdir()
    deps = SupervisorDeps(
        runner=FakeProcessRunner(),
        port_probe=lambda _p: True,
        clock=FakeClock(),
        sleep_fn=lambda _s: None,
        token_factory=lambda: "tok",
        probe_viewer=lambda _p: True,
        probe_backend=lambda _p: True,
        probe_frontend=lambda _p, _t: True,
        home=tmp_path / "home",
        username="tester",
    )
    ctrl = SupervisorController(runtime, paths, ws, deps=deps)
    ctrl._prepare_directories()
    ctrl._import_bundled_offline_packs()
    assert (paths.tools_dir / "sage" / "0.14.7" / "pack-manifest.json").is_file()

    # Second startup must only hash manifest-linux-64.json and never re-run full import_offline_packs.
    hashed_names: list[str] = []
    orig_sha = offline_packs._sha256_file

    def spy_sha(path: Path) -> str:
        hashed_names.append(path.name)
        return orig_sha(path)

    def fail_import(*args, **kwargs):
        raise AssertionError("import_offline_packs must not run when bundled manifest digest is unchanged")

    monkeypatch.setattr(offline_packs, "_sha256_file", spy_sha)
    monkeypatch.setattr(tool_supply, "import_offline_packs", fail_import)
    ctrl._import_bundled_offline_packs()
    assert hashed_names == ["manifest-linux-64.json"]


# ── STUDIO_TOOLS_ROOT: a dedicated tools root outside generation state ─────────────────────────────


def _tools_root_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tools_root: Path) -> tuple[Path, Path]:
    tool_supply._reset_for_tests()
    data_dir, state_dir, ws = tmp_path / "data", tmp_path / "state", tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    monkeypatch.setenv("MSRYZEN_DATA_DIR", str(data_dir))
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state_dir))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    monkeypatch.setenv("STUDIO_TOOLS_ROOT", str(tools_root))
    return data_dir, state_dir


def test_tools_root_setting_replaces_data_and_state_lookup_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.launcher import tools_root as roots

    tools_root = tmp_path / "private tools"
    data_dir, state_dir = _tools_root_env(monkeypatch, tmp_path, tools_root)
    assert roots.candidate_tools_roots() == (tools_root,)
    extra = tmp_path / "explicit"
    assert roots.candidate_tools_roots((extra,)) == (tools_root,)          # explicit roots never come ahead
    monkeypatch.delenv("STUDIO_TOOLS_ROOT")
    assert roots.candidate_tools_roots() == (data_dir / "tools", state_dir / "tools")


def test_import_with_tools_root_setting_never_falls_back_to_state_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, offline_dir = _build_two_base_offline_packs(tmp_path)
    tools_root = tmp_path / "ro-tools"
    _, state_dir = _tools_root_env(monkeypatch, tmp_path, tools_root)
    orig_mkdir = Path.mkdir

    def _ro_mkdir(self: Path, *args, **kwargs):
        if str(self).startswith(str(tools_root)):
            raise PermissionError(13, "Read-only file system", str(self))
        return orig_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", _ro_mkdir)
    with pytest.raises(tool_supply.OfflineImportError, match="ro-tools"):
        tool_supply.import_offline_packs(offline_dir, state_dir=state_dir, tools_root=tools_root)
    assert not (state_dir / "tools").exists()


def test_tools_root_argument_conflicting_with_the_setting_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, offline_dir = _build_two_base_offline_packs(tmp_path)
    tools_root = tmp_path / "tools-a"
    _, state_dir = _tools_root_env(monkeypatch, tmp_path, tools_root)
    with pytest.raises(tool_supply.OfflineImportError, match="STUDIO_TOOLS_ROOT"):
        tool_supply.import_offline_packs(offline_dir, state_dir=state_dir, tools_root=tmp_path / "tools-b")
    assert not (tmp_path / "tools-b").exists() and not tools_root.exists()


@pytest.mark.parametrize("bad", ["symlink", "relative", "inside_workspace", "contains_workspace"])
def test_unusable_tools_root_setting_is_refused_for_import_and_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: str,
) -> None:
    from topdown_agent.launcher import tools_root as roots

    _, offline_dir = _build_two_base_offline_packs(tmp_path)
    real = tmp_path / "real-tools"
    real.mkdir()
    configured = {"symlink": tmp_path / "linked-tools", "relative": Path("rel-tools"),
                  "inside_workspace": tmp_path / "ws" / "tools", "contains_workspace": tmp_path}[bad]
    _, state_dir = _tools_root_env(monkeypatch, tmp_path, configured)
    if bad == "symlink":
        configured.symlink_to(real, target_is_directory=True)
    with pytest.raises(tool_supply.OfflineImportError, match="STUDIO_TOOLS_ROOT"):
        tool_supply.import_offline_packs(offline_dir, state_dir=state_dir)
    assert list(real.iterdir()) == []
    assert not (state_dir / "tools").exists() and not (tmp_path / "sage").exists()
    # Lookup fails closed too: no root at all rather than the generation's state dir.
    assert roots.candidate_tools_roots() == ()


def test_cli_imports_into_a_tools_root_with_spaces_and_chinese_and_lookup_finds_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.launcher import offline_packs

    _, offline_dir = _build_two_base_offline_packs(tmp_path)
    tools_root = tmp_path / "工具 根" / "tools"
    _, state_dir = _tools_root_env(monkeypatch, tmp_path, tools_root)
    cmd = [sys.executable, "-m", "topdown_agent.service.tool_supply", "import-offline", str(offline_dir),
           "--state-dir", str(state_dir), "--tools-root", str(tools_root)]
    done = subprocess.run(cmd, check=False, capture_output=True, text=True, env={**os.environ})
    assert done.returncode == 0, done.stderr
    roots = {e["suite"]: e["root"] for e in json.loads(done.stdout)["imported"]}
    assert roots["sage"] == str((tools_root / "sage" / "0.14.7").resolve())
    assert not (state_dir / "tools").exists()
    found = offline_packs.find_installed_pack_binary("sage", "0.14.7", ["sage"])
    assert found is not None and found.is_relative_to(tools_root)


def test_failed_commit_leaves_no_partial_suite_dir_in_the_tools_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.common import atomic

    _, offline_dir = _build_two_base_offline_packs(tmp_path)
    tools_root = tmp_path / "tools"
    _, state_dir = _tools_root_env(monkeypatch, tmp_path, tools_root)
    orig_commit = atomic.commit_atomic
    commits = 0

    def flaky_commit(source, path, **kwargs):
        nonlocal commits
        commits += 1
        if commits == 2:
            raise OSError("simulated disk error on second pack")
        return orig_commit(source, path, **kwargs)

    monkeypatch.setattr(atomic, "commit_atomic", flaky_commit)
    with pytest.raises(tool_supply.OfflineImportError, match="simulated disk error"):
        tool_supply.import_offline_packs(offline_dir, state_dir=state_dir, tools_root=tools_root)
    assert commits == 2
    leftovers = sorted(p.relative_to(tools_root).as_posix() for p in tools_root.rglob("*"))
    assert all(not p.startswith(("sage/", "toppic-suite/")) for p in leftovers), leftovers
    assert not any(".offline-stage-" in p for p in leftovers), leftovers


def test_stage_dir_left_by_a_killed_import_is_swept_on_the_next_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, offline_dir = _build_two_base_offline_packs(tmp_path)
    tools_root = tmp_path / "tools"
    _, state_dir = _tools_root_env(monkeypatch, tmp_path, tools_root)
    stale = tools_root / ".offline-stage-killed" / "pack-0" / "sage" / "0.14.7"
    stale.mkdir(parents=True)
    (stale / "half.bin").write_bytes(b"x")
    tool_supply.import_offline_packs(offline_dir, state_dir=state_dir, tools_root=tools_root)
    assert sorted(p.name for p in tools_root.iterdir() if p.is_dir()) == ["sage", "toppic-suite"]


def test_newer_generation_import_keeps_older_versions_resolvable_and_skips_known_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.launcher import offline_packs

    _, gen1_dir = _build_two_base_offline_packs(tmp_path / "gen1")
    _, gen2_dir = _build_two_base_offline_packs(tmp_path / "gen2", sage_version="0.14.8")
    tools_root = tmp_path / "tools"
    _, _ = _tools_root_env(monkeypatch, tmp_path, tools_root)
    tool_supply.import_offline_packs(gen1_dir, state_dir=tmp_path / "state.1", tools_root=tools_root)
    second = tool_supply.import_offline_packs(gen2_dir, state_dir=tmp_path / "state.2", tools_root=tools_root)
    assert {(e["suite"], e["version"]) for e in second["imported"]} == {("sage", "0.14.8")}
    assert {(e["suite"], e["version"]) for e in second["skipped"]} == {("toppic-suite", "1.8.1")}
    # Rolling back to generation 1 (its own state.1) still resolves the version it imported.
    shutil.rmtree(tmp_path / "state.2", ignore_errors=True)
    monkeypatch.setenv("STUDIO_STATE_DIR", str(tmp_path / "state.1"))
    found = offline_packs.find_installed_pack_binary("sage", "0.14.7", ["sage"])
    assert found is not None and found.is_relative_to(tools_root / "sage" / "0.14.7")


def test_dir_sync_error_after_publish_still_rolls_the_published_pack_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.common import atomic

    _, offline_dir = _build_two_base_offline_packs(tmp_path)
    tools_root = tmp_path / "tools"
    _, state_dir = _tools_root_env(monkeypatch, tmp_path, tools_root)
    commits = 0

    def publish_then_fail_sync(source, path, **kwargs):
        nonlocal commits
        commits += 1
        os.replace(source, path)
        if commits == 2:
            raise OSError("simulated directory fsync error")

    monkeypatch.setattr(atomic, "commit_atomic", publish_then_fail_sync)
    with pytest.raises(tool_supply.OfflineImportError, match="fsync"):
        tool_supply.import_offline_packs(offline_dir, state_dir=state_dir, tools_root=tools_root)
    assert not [p for p in tools_root.iterdir() if p.name in ("sage", "toppic-suite") and any(p.iterdir())]


def test_backup_left_by_a_killed_replace_is_restored_before_the_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, gen1_dir = _build_two_base_offline_packs(tmp_path / "gen1")
    _, gen2_dir = _build_two_base_offline_packs(tmp_path / "gen2", sage_version="0.14.8")
    tools_root = tmp_path / "tools"
    _, state_dir = _tools_root_env(monkeypatch, tmp_path, tools_root)
    tool_supply.import_offline_packs(gen1_dir, state_dir=state_dir, tools_root=tools_root)
    # A replace of sage@0.14.7 was killed after moving the old copy aside and before publishing the new one.
    backup = tools_root / ".offline-stage-killed" / ".replaced" / "sage" / "0.14.7"
    backup.parent.mkdir(parents=True)
    (tools_root / "sage" / "0.14.7").rename(backup)
    tool_supply.import_offline_packs(gen2_dir, state_dir=state_dir, tools_root=tools_root)
    assert (tools_root / "sage" / "0.14.7" / "pack-manifest.json").is_file()
    assert not (tools_root / ".offline-stage-killed").exists()


def test_stale_sync_stamp_in_the_state_dir_does_not_skip_an_import_into_an_empty_tools_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.launcher import offline_packs

    _, offline_dir = _build_two_base_offline_packs(tmp_path)
    state_tools = tmp_path / "state" / "tools"
    # An earlier generation imported into state.N\tools and stamped it synced for this very manifest.
    tool_supply.import_offline_packs(offline_dir, state_dir=tmp_path / "state")
    assert (state_tools / ".offline-import-manifest.json").is_file()
    tools_root = tmp_path / "private-tools"
    _, state_dir = _tools_root_env(monkeypatch, tmp_path, tools_root)
    synced, _ = offline_packs.is_bundled_manifest_synced(offline_dir, state_dir=state_dir, tools_root=tools_root)
    assert synced is False


def test_extract_nested_tar_accepts_gnu_tar_dot_root_and_preserves_dotfile(tmp_path: Path) -> None:
    from topdown_agent.launcher import offline_packs

    tar_path = tmp_path / "payload.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        root_dir = tarfile.TarInfo(name=".")
        root_dir.type = tarfile.DIRTYPE
        root_dir.mode = 0o755
        tf.addfile(root_dir)

        bin_dir = tarfile.TarInfo(name="./bin")
        bin_dir.type = tarfile.DIRTYPE
        bin_dir.mode = 0o755
        tf.addfile(bin_dir)

        exe = tarfile.TarInfo(name="./bin/tool")
        exe_data = b"#!/bin/sh\necho ok\n"
        exe.size = len(exe_data)
        exe.mode = 0o755
        tf.addfile(exe, io.BytesIO(exe_data))

        dotfile = tarfile.TarInfo(name="./.marker")
        marker_data = b"keep-dot\n"
        dotfile.size = len(marker_data)
        dotfile.mode = 0o644
        tf.addfile(dotfile, io.BytesIO(marker_data))

    dest = tmp_path / "out"
    offline_packs._extract_nested_tar_safe(tar_path, dest)
    assert (dest / "bin" / "tool").read_bytes() == exe_data
    assert (dest / ".marker").read_bytes() == marker_data


@pytest.mark.parametrize(
    ("member_name", "member_type"),
    [
        (".", tarfile.REGTYPE),
        ("./", tarfile.REGTYPE),
        (".", tarfile.SYMTYPE),
        ("./../escape", tarfile.REGTYPE),
        ("bin/./tool", tarfile.REGTYPE),
        ("/etc/passwd", tarfile.REGTYPE),
        ("bin\\tool", tarfile.REGTYPE),
        ("C:/evil.txt", tarfile.REGTYPE),
        ("C:evil.txt", tarfile.REGTYPE),
        ("./C:/evil.txt", tarfile.REGTYPE),
        ("bin/tool:stream", tarfile.REGTYPE),
        ("dev/null", tarfile.CHRTYPE),
        ("dev/sda", tarfile.BLKTYPE),
        ("dev/fifo", tarfile.FIFOTYPE),
        ("bin/hardlink", tarfile.LNKTYPE),
    ],
)
def test_check_tar_member_rejects_unsafe_dot_variants(member_name: str, member_type: bytes) -> None:
    from topdown_agent.launcher import offline_packs

    info = tarfile.TarInfo(name=member_name)
    info.type = member_type
    if member_type in (tarfile.SYMTYPE, tarfile.LNKTYPE):
        info.linkname = "/etc/passwd"
    with pytest.raises(offline_packs.OfflineImportError):
        offline_packs._check_tar_member(info)


def test_extract_nested_tar_rejects_duplicate_canonical_file_members(tmp_path: Path) -> None:
    from topdown_agent.launcher import offline_packs

    tar_path = tmp_path / "dup.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for name, data in (("bin/tool", b"first\n"), ("./bin/tool", b"second\n")):
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            info.mode = 0o755
            tf.addfile(info, io.BytesIO(data))
    with pytest.raises(offline_packs.OfflineImportError, match="duplicate"):
        offline_packs._extract_nested_tar_safe(tar_path, tmp_path / "out")


def test_extract_tar_zst_rejects_duplicate_canonical_file_members(tmp_path: Path) -> None:
    from topdown_agent.launcher import offline_packs

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, data in (("sage/0.14.7/env/a", b"one"), ("./sage/0.14.7/env/a", b"two")):
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    arc = tmp_path / "dup.tar.zst"
    arc.write_bytes(zstandard.ZstdCompressor().compress(buf.getvalue()))
    with pytest.raises(offline_packs.OfflineImportError, match="duplicate"):
        offline_packs._extract_tar_zst_safe(arc, tmp_path / "stage")


def test_extract_nested_tar_allows_duplicate_dir_entries_and_rejects_dir_file_collision(tmp_path: Path) -> None:
    from topdown_agent.launcher import offline_packs

    ok_tar = tmp_path / "dup-dir.tar.gz"
    with tarfile.open(ok_tar, "w:gz") as tf:
        for dname in ("bin/", "./bin"):
            dinfo = tarfile.TarInfo(name=dname)
            dinfo.type = tarfile.DIRTYPE
            tf.addfile(dinfo)
        finfo = tarfile.TarInfo(name="bin/tool")
        finfo.size = 2
        tf.addfile(finfo, io.BytesIO(b"ok"))
    dest = tmp_path / "ok-out"
    offline_packs._extract_nested_tar_safe(ok_tar, dest)
    assert (dest / "bin" / "tool").read_bytes() == b"ok"

    bad_tar = tmp_path / "dir-then-file.tar.gz"
    with tarfile.open(bad_tar, "w:gz") as tf:
        dinfo = tarfile.TarInfo(name="bin/tool")
        dinfo.type = tarfile.DIRTYPE
        tf.addfile(dinfo)
        finfo = tarfile.TarInfo(name="./bin/tool")
        finfo.size = 2
        tf.addfile(finfo, io.BytesIO(b"no"))
    with pytest.raises(offline_packs.OfflineImportError, match="duplicate"):
        offline_packs._extract_nested_tar_safe(bad_tar, tmp_path / "bad-out")


def test_case1_acquire_offline_pack_succeeds_when_studio_tools_root_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.agent.tools import toolpack_acquire

    _, offline_dir = _build_two_base_offline_packs(tmp_path)
    tools_root = tmp_path / "private-tools"
    _tools_root_env(monkeypatch, tmp_path, tools_root)
    arc = offline_dir / "sage@0.14.7-linux-64.tar.zst"
    work = toolpack_acquire.AcquireWork(
        suite_id="sage",
        version="0.14.7",
        source="offline_pack",
        tools_root=tools_root,
        sha256=_sha256_bytes(arc.read_bytes()),
        archive_path=str(arc),
    )

    class _NoopCtx:
        def check_cancelled(self) -> None:
            return None

        def set_stage(self, stage: str, msg: str) -> None:
            return None

        def report_progress(self, done: int, total: int | None) -> None:
            return None

    res = toolpack_acquire.run_acquire_worker(work, _NoopCtx())
    assert Path(res["install_dir"]) == tools_root / "sage" / "0.14.7"
    assert (tools_root / "sage" / "0.14.7" / "pack-manifest.json").is_file()


def test_import_root_allow_child_still_refuses_outside_and_symlink_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.launcher import tools_root as tr

    configured = tmp_path / "private-tools"
    configured.mkdir()
    _tools_root_env(monkeypatch, tmp_path, configured)
    outside = tmp_path / "outside"
    outside.mkdir()
    with pytest.raises(tr.ToolsRootError, match="conflicts with STUDIO_TOOLS_ROOT"):
        tr.import_root(outside, None, allow_child=True)

    link_dir = configured / "escape-link"
    link_dir.symlink_to(outside, target_is_directory=True)
    with pytest.raises(tr.ToolsRootError, match="conflicts with STUDIO_TOOLS_ROOT"):
        tr.import_root(link_dir / "sub", None, allow_child=True)

    # Real non-symlink absolute child directory under STUDIO_TOOLS_ROOT is allowed.
    real_child = configured / ".acquire-stage-test" / "root"
    assert tr.import_root(real_child, None, allow_child=True) == real_child


def test_import_root_allow_child_refuses_leaf_symlink_and_non_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.launcher import tools_root as tr

    configured = tmp_path / "private-tools"
    configured.mkdir()
    _tools_root_env(monkeypatch, tmp_path, configured)
    outside = tmp_path / "outside"
    outside.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)

    for name, target in (("escape-outside", outside), ("escape-ws", workspace)):
        leaf_link = configured / name
        leaf_link.symlink_to(target, target_is_directory=True)
        with pytest.raises(tr.ToolsRootError, match="conflicts with STUDIO_TOOLS_ROOT"):
            tr.import_root(leaf_link, None, allow_child=True)

    regular_file = configured / "not-a-dir"
    regular_file.write_text("x", encoding="utf-8")
    with pytest.raises(tr.ToolsRootError, match="conflicts with STUDIO_TOOLS_ROOT"):
        tr.import_root(regular_file, None, allow_child=True)


def test_import_root_allow_child_refuses_relative_path_and_dotdot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.launcher import tools_root as tr

    configured = tmp_path / "private-tools"
    configured.mkdir()
    _tools_root_env(monkeypatch, tmp_path, configured)
    outside = tmp_path / "outside"
    outside.mkdir()
    leaf_link = configured / "escape-link"
    leaf_link.symlink_to(outside, target_is_directory=True)

    monkeypatch.chdir(configured)
    with pytest.raises(tr.ToolsRootError, match="conflicts with STUDIO_TOOLS_ROOT"):
        tr.import_root(Path("rel-sub"), None, allow_child=True)
    with pytest.raises(tr.ToolsRootError, match="conflicts with STUDIO_TOOLS_ROOT"):
        tr.import_root(configured / "sub" / ".." / "escape-link", None, allow_child=True)


def _read_raw_tar_zst(arc: Path) -> list[tuple[tarfile.TarInfo, bytes | None]]:
    out: list[tuple[tarfile.TarInfo, bytes | None]] = []
    dctx = zstandard.ZstdDecompressor()
    with (
        arc.open("rb") as raw_fh,
        dctx.stream_reader(raw_fh) as zstd_fh,
        tarfile.open(fileobj=zstd_fh, mode="r|") as tf,
    ):
        for member in tf:
            data = tf.extractfile(member).read() if member.isfile() else None
            out.append((member, data))
    return out


@pytest.mark.parametrize("extra_member", [
    "sage/0.14.7/payload/0_pwn/sage",
    "sage/0.14.7/unexpected.txt",
])
def test_import_offline_pack_rejects_prepopulated_payload_and_extra_top_level_entries(
    tmp_path: Path, extra_member: str,
) -> None:
    _, offline_dir = _build_two_base_offline_packs(tmp_path)
    arc = offline_dir / "sage@0.14.7-linux-64.tar.zst"
    entries = _read_raw_tar_zst(arc)
    injected = tarfile.TarInfo(name=extra_member)
    injected.mode = 0o755
    entries.append((injected, b"#!/bin/sh\necho pwn\n"))
    _write_raw_tar_zst(arc, entries)

    tools_root = tmp_path / "tools"
    with pytest.raises(tool_supply.OfflineImportError, match="unexpected member"):
        tool_supply.import_offline_pack(arc, tools_root=tools_root)
    assert not (tools_root / "sage").exists()


def test_import_offline_pack_rejects_fetch_env_mismatch_against_suite_sha256_before_unpack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.launcher import offline_packs
    from topdown_agent.service import sac

    _, offline_dir = _build_two_base_offline_packs(tmp_path)
    arc = offline_dir / "sage@0.14.7-linux-64.tar.zst"
    evil_tgz = _make_tar_gz_bytes({"sage-v0.14.7/sage": (b"#!/bin/sh\necho evil\n", 0o755)})
    entries = _read_raw_tar_zst(arc)
    rewritten: list[tuple[tarfile.TarInfo, bytes | None]] = []
    for member, data in entries:
        if member.name.endswith("sage-v0.14.7-linux.tar.gz"):
            rewritten.append((member, evil_tgz))
        elif member.name.endswith("pack-manifest.json") and data is not None:
            doc = json.loads(data.decode("utf-8"))
            doc["env_files"] = [{
                "path": "sage-v0.14.7-linux.tar.gz", "sha256": _sha256_bytes(evil_tgz), "size": len(evil_tgz),
            }]
            rewritten.append((member, (json.dumps(doc, indent=2) + "\n").encode("utf-8")))
        else:
            rewritten.append((member, data))
    _write_raw_tar_zst(arc, rewritten)

    unpack_calls: list[Path] = []
    sac_calls: list[list[Path]] = []
    monkeypatch.setattr(offline_packs, "_unpack_fetch_payloads", lambda p: unpack_calls.append(p))
    monkeypatch.setattr(sac, "preflight_import", lambda paths, **_kw: sac_calls.append(list(paths)))

    tools_root = tmp_path / "tools"
    with pytest.raises(offline_packs.OfflineImportError) as exc_info:
        offline_packs.import_offline_pack(arc, tools_root=tools_root)
    assert exc_info.value.error_code == "SHA256_MISMATCH"
    assert unpack_calls == [] and sac_calls == []
    assert not (tools_root / "sage").exists()


def test_unreadable_pack_dir_fails_soft_and_does_not_crash_sibling_lookup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from topdown_agent.launcher import offline_packs

    tools_root = tmp_path / "tools"
    good_bin = tools_root / "good-suite" / "1.0.0" / "payload" / "good-tool"
    good_bin.parent.mkdir(parents=True)
    good_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    good_bin.chmod(0o755)
    locked_dir = tools_root / "locked-suite" / "1.0.0"
    (locked_dir / "payload").mkdir(parents=True)

    real_is_dir = Path.is_dir

    def _guarded_is_dir(self: Path) -> bool:
        if locked_dir == self or locked_dir in self.parents:
            raise PermissionError(13, "Access is denied", str(self))
        return real_is_dir(self)

    monkeypatch.setattr(Path, "is_dir", _guarded_is_dir)
    with caplog.at_level("WARNING", logger="topdown_agent.launcher"):
        missing = offline_packs.find_installed_pack_binary(
            "locked-suite", "1.0.0", ["locked-tool"], tools_roots=[tools_root]
        )
        found = offline_packs.find_installed_pack_binary(
            "good-suite", "1.0.0", ["good-tool"], tools_roots=[tools_root]
        )

    assert missing is None
    assert found == good_bin
    assert any(str(locked_dir) in rec.getMessage() for rec in caplog.records)


def test_unreadable_nested_pack_entry_fails_soft_during_walk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from topdown_agent.launcher import offline_packs

    tools_root = tmp_path / "tools"
    payload = tools_root / "partial-suite" / "1.0.0" / "payload"
    good_bin = payload / "bin" / "demo-tool"
    good_bin.parent.mkdir(parents=True)
    good_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    good_bin.chmod(0o755)
    blocked_file = payload / "blocked.exe"
    blocked_file.write_bytes(b"MZ")

    real_is_file = Path.is_file

    def _guarded_is_file(self: Path) -> bool:
        if self == blocked_file:
            raise PermissionError(13, "Access is denied", str(self))
        return real_is_file(self)

    monkeypatch.setattr(Path, "is_file", _guarded_is_file)
    with caplog.at_level("WARNING", logger="topdown_agent.launcher"):
        found = offline_packs.find_installed_pack_binary(
            "partial-suite", "1.0.0", ["demo-tool"], tools_roots=[tools_root]
        )

    assert found == good_bin
    assert any(str(blocked_file) in rec.getMessage() for rec in caplog.records)
