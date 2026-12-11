"""Red/green tests for on-demand Windows Smart App Control (SAC) preflight on case 1 & 2 imports."""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import tarfile
import types
import zipfile
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import yaml
import zstandard

from tests.api.conftest import _FakeService
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import toolpack, toolpack_acquire
from topdown_agent.api import tools_setup_adopt
from topdown_agent.db.bootstrap import open_state
from topdown_agent.launcher import manifest as manifest_mod
from topdown_agent.launcher import offline_packs
from topdown_agent.launcher.paths import LauncherPaths
from topdown_agent.platform_layer import sacprobe
from topdown_agent.runtime.tool_tasks import ToolTaskManager
from topdown_agent.service import sac, tool_discovery, tool_settings, tool_supply

_TERMINAL = {"completed", "failed", "cancelled"}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for rel, data in entries.items():
            zf.writestr(rel, data)
    return buf.getvalue()


def _make_offline_archive(
    dest: Path,
    *,
    suite_id: str,
    version: str,
    env_files: dict[str, bytes],
    backend: str = "fetch",
) -> Path:
    suite_doc = {
        "pack_schema": 1,
        "id": suite_id,
        "version": version,
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {"win-64": {"source": backend}},
    }
    suite_bytes = yaml.safe_dump(suite_doc, sort_keys=False).encode("utf-8")
    manifest = {
        "schema_version": 1,
        "id": suite_id,
        "version": version,
        "pack_rev": 1,
        "pack_key": f"{suite_id}@{version}+r1",
        "platform": "win-64",
        "backend": backend,
        "suite_sha256": _sha256(suite_bytes),
        "env_files": [
            {"path": rel, "sha256": _sha256(raw), "size": len(raw)}
            for rel, raw in sorted(env_files.items())
        ],
    }
    manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")
    prefix = f"{suite_id}/{version}"
    entries: list[tuple[str, bytes, int]] = [
        (f"{prefix}/suite.yml", suite_bytes, 0o644),
        (f"{prefix}/pack-manifest.json", manifest_bytes, 0o644),
        *((f"{prefix}/env/{rel}", raw, 0o755) for rel, raw in sorted(env_files.items())),
    ]
    cctx = zstandard.ZstdCompressor(level=1)
    with (
        dest.open("wb") as raw_fh,
        cctx.stream_writer(raw_fh, closefd=False) as zstd_fh,
        tarfile.open(fileobj=zstd_fh, mode="w|") as tf,
    ):
        for rel, payload, mode in entries:
            info = tarfile.TarInfo(name=rel)
            info.size = len(payload)
            info.mode = mode
            tf.addfile(info, io.BytesIO(payload))
    return dest


def _write_offline_dir(tmp_path: Path, *, suite_id: str, version: str, env_files: dict[str, bytes]) -> Path:
    offline_dir = tmp_path / "packs-offline"
    offline_dir.mkdir(parents=True, exist_ok=True)
    fname = f"{suite_id}@{version}-win-64.tar.zst"
    arc = _make_offline_archive(offline_dir / fname, suite_id=suite_id, version=version, env_files=env_files)
    arc_sha = _sha256(arc.read_bytes())
    manifest_doc = {
        "schema_version": 1,
        "platform": "win-64",
        "packages": [{"id": suite_id, "version": version, "status": "packaged", "filename": fname, "sha256": arc_sha}],
    }
    manifest_bytes = json.dumps(manifest_doc, indent=2).encode("utf-8")
    (offline_dir / "manifest-win-64.json").write_bytes(manifest_bytes)
    sums = f"{arc_sha}  {fname}\n{_sha256(manifest_bytes)}  manifest-win-64.json\n"
    (offline_dir / "sha256SUMS-win-64").write_text(sums, encoding="utf-8")
    return offline_dir


def _stub_sac(
    monkeypatch: pytest.MonkeyPatch,
    *,
    is_windows: bool,
    state: int | None | Exception,
    loader_fn: Any,
) -> None:
    monkeypatch.setattr(sac, "on_windows", lambda: is_windows)
    if isinstance(state, Exception):
        def _bad_state(*_a: Any, **_kw: Any) -> int:
            raise state
        monkeypatch.setattr(sac, "strict_policy_state", _bad_state)
    else:
        monkeypatch.setattr(sac, "strict_policy_state", lambda *_a, **_kw: state)
    if isinstance(loader_fn, Exception):
        def _bad_map(_paths: list[str], _timeout: float, st: int) -> dict[str, Any]:
            raise sac.SacPreflightError(
                sac.PREFLIGHT_ERROR_CODE,
                f"Windows 智能应用控制预检执行失败，已拒绝导入：{loader_fn}",
                next_step=sac._PROBE_ERROR_NEXT_STEP,
                state=st,
            )
        monkeypatch.setattr(sac, "_map_via_subprocess", _bad_map)
    else:
        monkeypatch.setattr(
            sac,
            "_map_via_subprocess",
            lambda paths, timeout, st: sac._map_via_loader(paths, loader_fn, timeout, st),
        )


def _write_test_suite(
    suite_id: str,
    *,
    version: str = "1.0.0",
    platform: dict[str, Any] | None = None,
    prog_name: str | None = None,
) -> Path:
    binary_name = prog_name or f"{suite_id}.exe"
    suite_dir = tool_settings.user_packs_dir() / suite_id / version
    tool_dir = suite_dir / "tools" / suite_id
    tool_dir.mkdir(parents=True, exist_ok=True)
    entry = platform or {"source": "link"}
    suite = {
        "pack_schema": 1,
        "id": suite_id,
        "version": version,
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {"linux-64": entry, "win-64": entry},
        "requires_types": ["_formats>=1"],
        "probe": {"files": [binary_name]},
    }
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(suite, sort_keys=False), encoding="utf-8")
    meta = {
        "id": suite_id,
        "label": f"Pack {suite_id}",
        "summary": "Synthetic SAC test pack",
        "family": ["utility"],
        "binary": {"program": binary_name},
        "supported_input_extensions": [".fasta"],
        "inputs": [{"role": "database", "extensions": [".fasta"], "required": True}],
        "outputs": [{"pattern": "*_out.tsv", "required": True}],
        "params": [{"name": "threads", "type": "int", "default": 1, "min": 1, "max": 64, "core": True,
                    "description": "Threads"}],
        "run": {"kind": "steps", "steps": {"inputs": {"database": {"suffixes": [".fasta"], "required": True}},
                                           "steps": [{"args": ["binary", "input:database", "output_dir"]}]}},
    }
    (tool_dir / "meta.yml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    return suite_dir


class _Resp:
    def __init__(self, body: bytes) -> None:
        self._buf = io.BytesIO(body)

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self) -> _Resp:
        return self

    def __exit__(self, *_a: object) -> None:
        self._buf.close()


async def _wait_task(mgr: ToolTaskManager, task_id: str) -> Any:
    snap = None
    for _ in range(500):
        snap = await mgr.get_async(task_id)
        if snap is not None and snap.status in _TERMINAL:
            return snap
        await asyncio.sleep(0.01)
    return snap


# ── Unit tests: service.sac.preflight_import ─────────────────────────────────


@pytest.mark.parametrize("state", [1, 2])
@pytest.mark.parametrize("err_code", [4551, 577])
def test_windows_sac_active_unsigned_binary_rejected(tmp_path: Path, state: int, err_code: int) -> None:
    exe = tmp_path / "unsigned.exe"
    exe.write_bytes(b"MZ")
    with pytest.raises(sac.SacPreflightError) as exc_info:
        sac.preflight_import(
            [tmp_path],
            label="demo@1.0.0",
            is_windows=lambda: True,
            state_reader=lambda: state,
            loader=lambda _p: err_code,
        )
    err = exc_info.value
    assert err.error_code == sac.ERROR_CODE
    assert err.state == state
    assert err.blocked_paths == (str(exe),)
    assert "智能应用控制" in str(err) and "unsigned.exe" in str(err)
    assert err.next_step


def test_windows_sac_active_signed_binary_passes(tmp_path: Path) -> None:
    exe = tmp_path / "signed.exe"
    exe.write_bytes(b"MZ")
    seen: list[str] = []
    res = sac.preflight_import(
        [tmp_path],
        label="demo@1.0.0",
        is_windows=lambda: True,
        state_reader=lambda: 1,
        loader=lambda p: seen.append(p) or 0,
    )
    assert seen == [str(exe)]
    assert (res.state, res.skipped, res.files, res.blocked) == (1, False, 1, ())


def test_windows_sac_active_no_executable_binaries_skips_loader(tmp_path: Path) -> None:
    jar = tmp_path / "tool.jar"
    jar.write_bytes(b"PK")
    res = sac.preflight_import(
        [jar],
        label="demo@1.0.0",
        is_windows=lambda: True,
        state_reader=lambda: 1,
        loader=lambda _p: pytest.fail("loader must not run when no executable binary is present"),
    )
    assert (res.state, res.skipped, res.files) == (1, True, 0)


def test_windows_sac_off_passes_without_probing(tmp_path: Path) -> None:
    exe = tmp_path / "unsigned.exe"
    exe.write_bytes(b"MZ")
    res = sac.preflight_import(
        [exe],
        label="demo@1.0.0",
        is_windows=lambda: True,
        state_reader=lambda: 0,
        loader=lambda _p: pytest.fail("loader must not run when SAC is off"),
    )
    assert (res.state, res.skipped, res.files) == (0, True, 0)


def test_linux_never_calls_state_reader_or_loader(tmp_path: Path) -> None:
    exe = tmp_path / "unsigned.exe"
    exe.write_bytes(b"MZ")
    res = sac.preflight_import(
        [exe],
        label="demo@1.0.0",
        is_windows=lambda: False,
        state_reader=lambda: pytest.fail("state_reader must not run on Linux"),
        loader=lambda _p: pytest.fail("loader must not run on Linux"),
    )
    assert (res.state, res.skipped, res.files) == (None, True, 0)


@pytest.mark.parametrize("mode", ["state_raises", "loader_raises", "loader_unknown_neg1", "bad_state", "missing_path"])
def test_probe_error_fails_closed(tmp_path: Path, mode: str) -> None:
    exe = tmp_path / "app.exe"
    exe.write_bytes(b"MZ")
    target = tmp_path / "absent.exe" if mode == "missing_path" else exe

    def _state() -> int | None:
        if mode == "state_raises":
            raise RuntimeError("registry unavailable")
        if mode == "bad_state":
            return 99
        return 1

    def _loader(_p: str) -> int:
        if mode == "loader_raises":
            raise OSError("LoadLibraryExW failed unexpectedly")
        if mode == "loader_unknown_neg1":
            return -1
        return 0

    with pytest.raises(sac.SacPreflightError) as exc_info:
        sac.preflight_import([target], label="demo@1.0.0", is_windows=lambda: True, state_reader=_state, loader=_loader)
    err = exc_info.value
    assert err.error_code == sac.PREFLIGHT_ERROR_CODE
    assert err.next_step


def test_windows_sac_active_non_policy_other_code_passes(tmp_path: Path) -> None:
    dll = tmp_path / "x86.dll"
    dll.write_bytes(b"MZ")
    res = sac.preflight_import(
        [dll],
        label="demo@1.0.0",
        is_windows=lambda: True,
        state_reader=lambda: 1,
        loader=lambda _p: 193,
    )
    assert res.blocked == () and res.files == 1 and len(res.other) == 1


# ── Case 1: offline_packs.py ─────────────────────────────────────────────────


def test_offline_pack_windows_sac_blocked_fails_closed_without_committing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("STUDIO_TOOLS_ROOT", raising=False)
    payload = _zip_bytes({"bin/demo.exe": b"MZ"})
    offline_dir = _write_offline_dir(tmp_path, suite_id="demo-suite", version="1.0.0", env_files={"demo.zip": payload})
    tools_root = tmp_path / "tools"
    state_dir = tmp_path / "state"
    _stub_sac(monkeypatch, is_windows=True, state=1, loader_fn=lambda _p: 4551)

    with pytest.raises(offline_packs.OfflineImportError) as exc_info:
        offline_packs.import_offline_packs(offline_dir, state_dir=state_dir, tools_root=tools_root, platform="win-64")
    assert exc_info.value.error_code == sac.ERROR_CODE
    assert not (tools_root / "demo-suite").exists()


def test_offline_pack_windows_sac_off_and_linux_pass_without_probing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("STUDIO_TOOLS_ROOT", raising=False)
    payload = _zip_bytes({"bin/demo.exe": b"MZ"})
    arc = _make_offline_archive(
        tmp_path / "demo-suite@1.0.0-win-64.tar.zst",
        suite_id="demo-suite",
        version="1.0.0",
        env_files={"demo.zip": payload},
    )

    _stub_sac(monkeypatch, is_windows=True, state=0, loader_fn=RuntimeError("must not probe when SAC off"))
    res_off = offline_packs.import_offline_pack(arc, tools_root=tmp_path / "tools-off")
    assert res_off.status == "imported"

    _stub_sac(monkeypatch, is_windows=False, state=RuntimeError("must not read state on Linux"),
              loader_fn=RuntimeError("must not probe on Linux"))
    res_linux = offline_packs.import_offline_pack(arc, tools_root=tmp_path / "tools-linux")
    assert res_linux.status == "imported"


def test_offline_pack_probe_error_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STUDIO_TOOLS_ROOT", raising=False)
    payload = _zip_bytes({"bin/demo.exe": b"MZ"})
    arc = _make_offline_archive(
        tmp_path / "demo-suite@1.0.0-win-64.tar.zst",
        suite_id="demo-suite",
        version="1.0.0",
        env_files={"demo.zip": payload},
    )
    tools_root = tmp_path / "tools"
    _stub_sac(monkeypatch, is_windows=True, state=1, loader_fn=RuntimeError("probe crashed"))

    with pytest.raises(offline_packs.OfflineImportError) as exc_info:
        offline_packs.import_offline_pack(arc, tools_root=tools_root)
    assert exc_info.value.error_code == sac.PREFLIGHT_ERROR_CODE
    assert not (tools_root / "demo-suite").exists()


# ── Case 1: toolpack_acquire.py (via register_toolpack) ──────────────────────


@pytest.mark.asyncio
async def test_acquire_fetch_windows_sac_blocked_and_probe_error_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    studio = tmp_path / "studio"
    ws = tmp_path / "ws"
    studio.mkdir()
    ws.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio))
    monkeypatch.setenv("MSRYZEN_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("STUDIO_TOOLS_ROOT", raising=False)

    payload = _zip_bytes({"bin/sac-fetch.exe": b"MZ"})
    url = "https://downloads.example.org/sac-fetch-1.0.0.zip"
    _write_test_suite(
        "sac-fetch",
        platform={"source": "fetch", "url": url, "file": "sac-fetch-1.0.0.zip", "sha256": _sha256(payload)},
    )
    monkeypatch.setattr(toolpack_acquire, "_open_download_stream", lambda _u: _Resp(payload))
    adapter = AgentAdapter(Mock(), _FakeService(), ws)
    tool = toolpack.build_toolpack_tools(adapter)[0]

    async with await open_state(tmp_path / "state") as db:
        mgr = ToolTaskManager(db=db)
        monkeypatch.setattr(toolpack_acquire, "task_manager", lambda: mgr)

        _stub_sac(monkeypatch, is_windows=True, state=1, loader_fn=lambda _p: 4551)
        sub_blk = json.loads(await tool.ainvoke(
            {"action": "acquire", "suite": "sac-fetch"}, config={"configurable": {"thread_id": "t-sac"}},
        ))
        snap_blk = await _wait_task(mgr, sub_blk["data"]["task_id"])
        assert (snap_blk.status, snap_blk.error_code) == ("failed", sac.ERROR_CODE), snap_blk
        assert not (tmp_path / "data" / "tools" / "sac-fetch").exists()

        _stub_sac(monkeypatch, is_windows=True, state=1, loader_fn=RuntimeError("probe crashed"))
        sub_err = json.loads(await tool.ainvoke(
            {"action": "acquire", "suite": "sac-fetch"}, config={"configurable": {"thread_id": "t-sac"}},
        ))
        snap_err = await _wait_task(mgr, sub_err["data"]["task_id"])
        assert (snap_err.status, snap_err.error_code) == ("failed", sac.PREFLIGHT_ERROR_CODE), snap_err
        assert not (tmp_path / "data" / "tools" / "sac-fetch").exists()

        _stub_sac(monkeypatch, is_windows=True, state=0, loader_fn=RuntimeError("must not probe"))
        sub_ok = json.loads(await tool.ainvoke(
            {"action": "acquire", "suite": "sac-fetch"}, config={"configurable": {"thread_id": "t-sac"}},
        ))
        snap_ok = await _wait_task(mgr, sub_ok["data"]["task_id"])
        assert snap_ok.status == "completed", snap_ok
        assert (tmp_path / "data" / "tools" / "sac-fetch" / "1.0.0" / "payload" / "bin" / "sac-fetch.exe").is_file()


@pytest.mark.asyncio
async def test_acquire_offline_pack_windows_sac_blocked_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    studio = tmp_path / "studio"
    ws = tmp_path / "ws"
    studio.mkdir()
    ws.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio))
    monkeypatch.setenv("MSRYZEN_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("STUDIO_TOOLS_ROOT", raising=False)

    payload = _zip_bytes({"bin/sac-off.exe": b"MZ"})
    arc = _make_offline_archive(
        tmp_path / "sac-off@1.0.0-win-64.tar.zst",
        suite_id="sac-off",
        version="1.0.0",
        env_files={"sac-off.zip": payload},
    )
    _write_test_suite("sac-off", platform={"source": "pixi"})
    adapter = AgentAdapter(Mock(), _FakeService(), ws)
    tool = toolpack.build_toolpack_tools(adapter)[0]

    async with await open_state(tmp_path / "state") as db:
        mgr = ToolTaskManager(db=db)
        monkeypatch.setattr(toolpack_acquire, "task_manager", lambda: mgr)
        _stub_sac(monkeypatch, is_windows=True, state=1, loader_fn=lambda _p: 4551)
        sub = json.loads(await tool.ainvoke(
            {"action": "acquire", "suite": "sac-off", "archive_path": str(arc)},
            config={"configurable": {"thread_id": "t-sac-off"}},
        ))
        snap = await _wait_task(mgr, sub["data"]["task_id"])
    assert (snap.status, snap.error_code) == ("failed", sac.ERROR_CODE), snap
    assert not (tmp_path / "data" / "tools" / "sac-off").exists()


# ── Case 2: toolpack_link.py + toolpack_onboard.py ───────────────────────────


@pytest.mark.asyncio
async def test_link_action_sac_preflight_enforced_off_linux_and_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    studio = tmp_path / "studio"
    ws = tmp_path / "ws"
    studio.mkdir()
    ws.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio))
    monkeypatch.setenv("MSRYZEN_DATA_DIR", str(tmp_path / "data"))

    _write_test_suite("sac-link", prog_name="sac-link.exe")
    prog = tmp_path / "opt" / "sac-link.exe"
    prog.parent.mkdir(parents=True)
    prog.write_bytes(b"MZ")
    prog.chmod(0o755)
    adapter = AgentAdapter(Mock(), _FakeService(), ws)
    tool = toolpack.build_toolpack_tools(adapter)[0]

    # Windows + SAC enforced + blocked binary -> fail-closed, settings untouched.
    _stub_sac(monkeypatch, is_windows=True, state=1, loader_fn=lambda _p: 4551)
    res_blk = json.loads(await tool.ainvoke(
        {"action": "link", "suite": "sac-link", "program_path": str(prog)},
        config={"configurable": {"thread_id": "t-link"}},
    ))
    assert res_blk["ok"] is False and res_blk["error_code"] == sac.ERROR_CODE, res_blk
    assert "智能应用控制" in res_blk["message"]
    assert tool_settings.read_paths().get("sac-link") is None

    # Probe error -> fail-closed, settings untouched.
    _stub_sac(monkeypatch, is_windows=True, state=1, loader_fn=RuntimeError("probe boom"))
    res_err = json.loads(await tool.ainvoke(
        {"action": "link", "suite": "sac-link", "program_path": str(prog)},
        config={"configurable": {"thread_id": "t-link"}},
    ))
    assert res_err["ok"] is False and res_err["error_code"] == sac.PREFLIGHT_ERROR_CODE, res_err
    assert tool_settings.read_paths().get("sac-link") is None

    # Windows + SAC off -> succeeds without probing.
    _stub_sac(monkeypatch, is_windows=True, state=0, loader_fn=RuntimeError("must not probe"))
    res_off = json.loads(await tool.ainvoke(
        {"action": "link", "suite": "sac-link", "program_path": str(prog)},
        config={"configurable": {"thread_id": "t-link"}},
    ))
    assert res_off["ok"] is True and res_off["kind"] == "toolpack_linked", res_off
    assert tool_settings.read_paths().get("sac-link") == str(prog)

    # Linux -> never reads SAC state or probes.
    tool_settings.set_path("sac-link", None)
    _stub_sac(monkeypatch, is_windows=False, state=RuntimeError("must not read state"),
              loader_fn=RuntimeError("must not probe"))
    res_linux = json.loads(await tool.ainvoke(
        {"action": "link", "suite": "sac-link", "program_path": str(prog)},
        config={"configurable": {"thread_id": "t-link"}},
    ))
    assert res_linux["ok"] is True and res_linux["kind"] == "toolpack_linked", res_linux


# ── Case 2: api/tools_setup_adopt.py ─────────────────────────────────────────


def _setup_adopt_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filename: str,
) -> tuple[Path, LauncherPaths, Any]:
    data_dir = tmp_path / "data"
    state_dir = tmp_path / "state"
    bin_dir = tmp_path / "bin"
    ws = tmp_path / "ws"
    for d in (data_dir, state_dir, bin_dir, ws):
        d.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    monkeypatch.setenv("MSRYZEN_DATA_DIR", str(data_dir))
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state_dir))

    prog = tmp_path / "host" / filename
    prog.parent.mkdir(parents=True, exist_ok=True)
    prog.write_bytes(b"MZ-test-binary")
    prog.chmod(0o755)
    sha = _sha256(prog.read_bytes())

    spec = manifest_mod.RestrictedToolSpec(
        name="custom-win-tool",
        version="1.0.0",
        acquire="import",
        accepted_sha256=(sha,),
        requires=(),
        license_url="https://example.org/license",
        official_url="https://example.org/tool",
    )
    paths = LauncherPaths(
        data_dir=data_dir,
        state_dir=state_dir,
        run_dir=bin_dir,
        run_dir_from_xdg=False,
        pg_sock_dir=bin_dir,
        pg_sock_fallback=False,
    )
    monkeypatch.setattr(tools_setup_adopt, "resolve_backend_launcher_paths", lambda: paths)
    monkeypatch.setattr(
        tools_setup_adopt,
        "manifest_for_scan",
        lambda _p: types.SimpleNamespace(restricted={"custom-win-tool": spec}),
    )
    monkeypatch.setattr(
        tool_discovery,
        "program",
        lambda name, **_kw: types.SimpleNamespace(files=(filename,)) if name == "custom-win-tool" else None,
    )
    monkeypatch.setattr(tool_supply, "is_startable", lambda _p: True)
    monkeypatch.setattr(tool_supply, "bound_tools", lambda _n: ["custom-win-tool"])
    monkeypatch.setattr(tools_setup_adopt, "reload_managed_config_nonblocking", lambda *_a, **_kw: None)
    return prog, paths, spec


def test_adopt_one_windows_sac_blocked_probe_error_off_and_linux(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    prog, paths, _spec = _setup_adopt_fixture(tmp_path, monkeypatch, "vendor.exe")
    body = tools_setup_adopt.AdoptRestrictedBody(path=str(prog))

    _stub_sac(monkeypatch, is_windows=True, state=1, loader_fn=lambda _p: 4551)
    with pytest.raises(tools_setup_adopt._AdoptApiError) as exc_blk:
        tools_setup_adopt._adopt_one_sync("custom-win-tool", body, None)
    assert exc_blk.value.status_code == 422
    assert exc_blk.value.payload["error_code"] == sac.ERROR_CODE
    assert tool_settings.read_paths(paths.state_dir / "registry").get("custom-win-tool") is None

    _stub_sac(monkeypatch, is_windows=True, state=2, loader_fn=RuntimeError("probe crashed"))
    with pytest.raises(tools_setup_adopt._AdoptApiError) as exc_err:
        tools_setup_adopt._adopt_one_sync("custom-win-tool", body, None)
    assert exc_err.value.status_code == 422
    assert exc_err.value.payload["error_code"] == sac.PREFLIGHT_ERROR_CODE
    assert tool_settings.read_paths(paths.state_dir / "registry").get("custom-win-tool") is None

    _stub_sac(monkeypatch, is_windows=True, state=0, loader_fn=RuntimeError("must not probe"))
    ok_off = tools_setup_adopt._adopt_one_sync("custom-win-tool", body, None)
    assert ok_off["ok"] is True

    _stub_sac(monkeypatch, is_windows=False, state=RuntimeError("must not read"),
              loader_fn=RuntimeError("must not probe"))
    ok_linux = tools_setup_adopt._adopt_one_sync("custom-win-tool", body, None)
    assert ok_linux["ok"] is True


def test_adopt_detected_windows_sac_blocked_skips_and_jar_skips_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    prog_exe, paths, spec = _setup_adopt_fixture(tmp_path, monkeypatch, "vendor.exe")
    _stub_sac(monkeypatch, is_windows=True, state=1, loader_fn=lambda _p: 577)
    ok_row, skip_row = tools_setup_adopt._try_adopt_verified_candidate(paths, spec, str(prog_exe))
    assert ok_row is None
    assert skip_row is not None and skip_row["error_code"] == sac.ERROR_CODE
    assert tool_settings.read_paths(paths.state_dir / "registry").get("custom-win-tool") is None

    prog_jar, _paths2, _spec2 = _setup_adopt_fixture(tmp_path / "jar_case", monkeypatch, "vendor.jar")
    _stub_sac(monkeypatch, is_windows=True, state=1, loader_fn=RuntimeError("jar has no PE binary"))
    ok_jar = tools_setup_adopt._adopt_one_sync(
        "custom-win-tool", tools_setup_adopt.AdoptRestrictedBody(path=str(prog_jar)), None,
    )
    assert ok_jar["ok"] is True


@pytest.mark.asyncio
async def test_set_tool_path_api_windows_sac_blocked_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.api import tools_meta

    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    prog = tmp_path / "bin" / "custom.exe"
    prog.parent.mkdir(parents=True)
    prog.write_bytes(b"MZ")
    spec = types.SimpleNamespace(name="custom-tool", label="Custom Tool", default_binary="custom.exe")

    async def _fake_target(_name: str, _tid: str | None) -> Any:
        return spec

    monkeypatch.setattr(tools_meta, "_supply_target", _fake_target)
    monkeypatch.setattr(tools_meta, "_service", lambda: None)
    _stub_sac(monkeypatch, is_windows=True, state=1, loader_fn=lambda _p: 4551)
    resp = await tools_meta.set_tool_path("custom-tool", tools_meta.PathBody(path=str(prog)))
    assert resp.status_code == 422
    payload = json.loads(resp.body)
    assert payload["error_code"] == sac.ERROR_CODE and payload["next_step"]
    assert tool_settings.read_paths().get("custom-tool") is None


# ── Review r1 red tests (P0, P1, P2) ─────────────────────────────────────────


class _FailingWinreg:
    HKEY_LOCAL_MACHINE = 0
    KEY_READ = 0

    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    def OpenKey(self, *_a: Any) -> Any:
        raise self._exc


def test_p0_real_policy_state_failing_winreg_fails_closed(tmp_path: Path) -> None:
    exe = tmp_path / "app.exe"
    exe.write_bytes(b"MZ")
    failing = _FailingWinreg(PermissionError(5, "Access is denied"))

    # Real policy_state() returns None on failing winreg; preflight must NOT fail-open.
    with pytest.raises(sac.SacPreflightError) as exc_info:
        sac.preflight_import(
            [exe],
            label="demo@1.0.0",
            is_windows=lambda: True,
            state_reader=lambda: sac.policy_state(failing),
            loader=lambda _p: 0,
        )
    assert exc_info.value.error_code == sac.PREFLIGHT_ERROR_CODE
    assert "智能应用控制" in str(exc_info.value) and "智能应用控制" in exc_info.value.next_step


def test_p0_strict_registry_reader_raises_and_bool_none_states_fail_closed(tmp_path: Path) -> None:
    exe = tmp_path / "app.exe"
    exe.write_bytes(b"MZ")
    failing = _FailingWinreg(OSError(5, "registry unreadable"))

    with pytest.raises(OSError):
        sacprobe.registry_state_strict(failing)

    for bad_state in (None, True, False):
        with pytest.raises(sac.SacPreflightError) as exc_info:
            sac.preflight_import(
                [exe],
                label="demo@1.0.0",
                is_windows=lambda: True,
                state_reader=lambda s=bad_state: s,
                loader=lambda _p: 0,
            )
        assert exc_info.value.error_code == sac.PREFLIGHT_ERROR_CODE


def test_p1_preflight_loader_timeout_fails_closed(tmp_path: Path) -> None:
    import threading

    exe = tmp_path / "slow.exe"
    exe.write_bytes(b"MZ")
    release = threading.Event()

    def _hanging_loader(_p: str) -> int:
        release.wait(timeout=5.0)
        return 0

    try:
        with pytest.raises(sac.SacPreflightError) as exc_info:
            sac.preflight_import(
                [exe],
                label="demo@1.0.0",
                is_windows=lambda: True,
                state_reader=lambda: 1,
                loader=_hanging_loader,
                timeout_seconds=0.05,
            )
        assert exc_info.value.error_code == sac.PREFLIGHT_ERROR_CODE
        assert "超时" in str(exc_info.value)
    finally:
        release.set()


def test_p1_preflight_subprocess_timeout_and_block_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess

    exe = tmp_path / "bin.exe"
    exe.write_bytes(b"MZ")

    def _timeout_run(*_a: Any, **_kw: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd=["python", "sacprobe.py"], timeout=0.05)

    monkeypatch.setattr(sac.subprocess, "run", _timeout_run)
    with pytest.raises(sac.SacPreflightError) as exc_to:
        sac.preflight_import(
            [exe], label="demo@1.0.0", is_windows=lambda: True, state_reader=lambda: 1, timeout_seconds=0.05,
        )
    assert exc_to.value.error_code == sac.PREFLIGHT_ERROR_CODE
    assert "超时" in str(exc_to.value)

    out_json = json.dumps({"state": 1, "files": 1, "blocked": [{"path": str(exe), "error": 4551}], "other": []})
    monkeypatch.setattr(
        sac.subprocess,
        "run",
        lambda *_a, **_kw: types.SimpleNamespace(returncode=0, stdout=out_json + "\n", stderr=""),
    )
    with pytest.raises(sac.SacPreflightError) as exc_blk:
        sac.preflight_import([exe], label="demo@1.0.0", is_windows=lambda: True, state_reader=lambda: 1)
    assert exc_blk.value.error_code == sac.ERROR_CODE


@pytest.mark.parametrize("win_err", [2, 5, 32, 126, -1])
def test_p1_non_arch_win32_errors_fail_closed(tmp_path: Path, win_err: int) -> None:
    dll = tmp_path / "lib.dll"
    dll.write_bytes(b"MZ")
    with pytest.raises(sac.SacPreflightError) as exc_info:
        sac.preflight_import(
            [dll],
            label="demo@1.0.0",
            is_windows=lambda: True,
            state_reader=lambda: 1,
            loader=lambda _p: win_err,
        )
    assert exc_info.value.error_code == sac.PREFLIGHT_ERROR_CODE


@pytest.mark.parametrize("arch_err", [193, 216])
def test_p1_arch_mismatch_errors_allowed(tmp_path: Path, arch_err: int) -> None:
    dll = tmp_path / "x86.dll"
    dll.write_bytes(b"MZ")
    res = sac.preflight_import(
        [dll],
        label="demo@1.0.0",
        is_windows=lambda: True,
        state_reader=lambda: 1,
        loader=lambda _p: arch_err,
    )
    assert res.blocked == () and res.files == 1


@pytest.mark.asyncio
async def test_p1_set_tool_path_runs_sac_preflight_before_version_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.api import tools_meta

    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    prog = tmp_path / "vendor" / "tool.exe"
    prog.parent.mkdir(parents=True)
    prog.write_bytes(b"MZ")
    prog.chmod(0o755)

    spec = types.SimpleNamespace(name="demo-ordered", label="Demo Ordered", default_binary="tool.exe")
    probe = tool_discovery.ProbeSpec(
        id="demo-ordered",
        label="Demo Ordered",
        files=("tool.exe",),
        version=tool_discovery.ProbeVersion(cmd=("{program}", "--version"), regex=r"(\d+\.\d+)"),
    )

    async def _fake_target(_name: str, _tid: str | None) -> Any:
        return spec

    version_probe_calls: list[str] = []

    def _fail_version_probe(*_a: Any, **_kw: Any) -> Any:
        version_probe_calls.append("called")
        return tool_discovery.ProbeVersionResult(False, None, None, "PROBE_VERSION_UNREADABLE", "blocked at spawn")

    monkeypatch.setattr(tools_meta, "_supply_target", _fake_target)
    monkeypatch.setattr(tools_meta, "_service", lambda: None)
    monkeypatch.setattr(tool_supply, "known_id", lambda _n: "demo-ordered")
    monkeypatch.setattr(tool_supply, "bound_tools", lambda _k: ["demo-ordered"])
    monkeypatch.setattr(tool_discovery, "program", lambda k, **_kw: probe if k == "demo-ordered" else None)
    monkeypatch.setattr(tool_supply, "is_startable", lambda _p: True)
    monkeypatch.setattr(tool_supply, "verify_probe_version", _fail_version_probe)
    _stub_sac(monkeypatch, is_windows=True, state=1, loader_fn=lambda _p: 4551)

    resp = await tools_meta.set_tool_path("demo-ordered", tools_meta.PathBody(path=str(prog)))
    assert version_probe_calls == [], "SAC preflight must run before verify_probe_version executes the binary"
    assert resp.status_code == 422
    payload = json.loads(resp.body)
    assert payload["error_code"] == sac.ERROR_CODE and "智能应用控制" in payload["next_step"]


def test_p2_companion_dlls_scanned_in_dedicated_dir_and_skipped_in_shared_dir(tmp_path: Path) -> None:
    app_dir = tmp_path / "mytool" / "bin"
    app_dir.mkdir(parents=True)
    exe = app_dir / "main.exe"
    dll = app_dir / "companion.dll"
    exe.write_bytes(b"MZ")
    dll.write_bytes(b"MZ")

    with pytest.raises(sac.SacPreflightError) as exc_info:
        sac.preflight_import(
            [exe],
            label="mytool",
            is_windows=lambda: True,
            state_reader=lambda: 1,
            loader=lambda p: 4551 if p.endswith("companion.dll") else 0,
        )
    assert exc_info.value.error_code == sac.ERROR_CODE
    assert str(dll) in exc_info.value.blocked_paths

    dl_dir = tmp_path / "Downloads"
    dl_dir.mkdir()
    dl_exe = dl_dir / "signed.exe"
    unrelated = dl_dir / "other.dll"
    dl_exe.write_bytes(b"MZ")
    unrelated.write_bytes(b"MZ")
    seen: list[str] = []
    res = sac.preflight_import(
        [dl_exe],
        label="signed",
        is_windows=lambda: True,
        state_reader=lambda: 1,
        loader=lambda p: seen.append(p) or (4551 if p.endswith("other.dll") else 0),
    )
    assert seen == [str(dl_exe)] and res.blocked == ()


def test_p2_bat_wrapper_preflights_referenced_binary_and_companions(tmp_path: Path) -> None:
    suite_dir = tmp_path / "suite"
    bin_dir = suite_dir / "bin"
    bin_dir.mkdir(parents=True)
    bat = suite_dir / "run.bat"
    engine = bin_dir / "engine.exe"
    helper = bin_dir / "helper.dll"
    bat.write_text('@echo off\n"%~dp0bin\\engine.exe" %*\n', encoding="utf-8")
    engine.write_bytes(b"MZ")
    helper.write_bytes(b"MZ")

    with pytest.raises(sac.SacPreflightError) as exc_info:
        sac.preflight_import(
            [bat],
            label="suite",
            is_windows=lambda: True,
            state_reader=lambda: 1,
            loader=lambda p: 4551 if p.endswith("helper.dll") else 0,
        )
    assert exc_info.value.error_code == sac.ERROR_CODE
    assert str(helper) in exc_info.value.blocked_paths


def test_p2_public_win_loader_single_constants_and_cli_next_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    assert callable(sacprobe.win_loader)
    assert sac.POLICY_KEY is sacprobe.POLICY_KEY
    assert sac.POLICY_VALUE is sacprobe.POLICY_VALUE

    monkeypatch.delenv("STUDIO_TOOLS_ROOT", raising=False)
    payload = _zip_bytes({"bin/demo.exe": b"MZ"})
    offline_dir = _write_offline_dir(tmp_path, suite_id="demo-cli", version="1.0.0", env_files={"demo.zip": payload})
    _stub_sac(monkeypatch, is_windows=True, state=1, loader_fn=lambda _p: 4551)

    rc = offline_packs.main_tool_supply_cli([
        "import-offline", str(offline_dir),
        "--state-dir", str(tmp_path / "state"),
        "--tools-root", str(tmp_path / "tools"),
        "--platform", "win-64",
    ])
    err_out = capsys.readouterr().err
    assert rc == 1
    assert "智能应用控制" in err_out and "NEXT STEP:" in err_out


def test_p2_supervisor_propagates_offline_import_next_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.launcher.paths import LauncherError
    from topdown_agent.launcher.supervisor import SupervisorController

    app_dir = tmp_path / "app"
    offline_dir = app_dir / "packs-offline"
    offline_dir.mkdir(parents=True)
    sup = object.__new__(SupervisorController)
    sup.runtime = types.SimpleNamespace(app_dir=app_dir, packs_offline_dir=offline_dir)
    sup.paths = LauncherPaths(
        data_dir=tmp_path / "data", state_dir=tmp_path / "state",
        run_dir=tmp_path / "run", run_dir_from_xdg=False,
        pg_sock_dir=tmp_path / "run", pg_sock_fallback=False,
    )
    monkeypatch.setattr(offline_packs, "is_bundled_manifest_synced", lambda *_a, **_kw: (False, None))

    def _fail_import(*_a: Any, **_kw: Any) -> Any:
        raise offline_packs.OfflineImportError("被拦截", error_code=sac.ERROR_CODE, next_step="请获取签名版本")

    monkeypatch.setattr(tool_supply, "import_offline_packs", _fail_import)
    with pytest.raises(LauncherError, match="请获取签名版本"):
        sup._import_bundled_offline_packs()


@pytest.mark.parametrize(
    "win_dir",
    [r"C:\Users\alice\suite", r"C:\new\tab", r"C:\new\tools\suite", r"C:\Program Files\My Tools"],
)
def test_r2_wrapper_targets_windows_backslash_paths_preserve_escapes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, win_dir: str,
) -> None:
    import ntpath

    bat = tmp_path / "run.bat"
    bat.write_text('@echo off\n"%~dp0bin\\engine.exe" %*\n', encoding="utf-8")
    expected = ntpath.join(win_dir, "bin", "engine.exe")
    monkeypatch.setattr(sac.os, "sep", "\\")
    monkeypatch.setattr(sac.os.path, "abspath", lambda _p: ntpath.join(win_dir, "run.bat"))
    monkeypatch.setattr(sac.os.path, "dirname", ntpath.dirname)
    monkeypatch.setattr(sac.os.path, "isabs", ntpath.isabs)
    monkeypatch.setattr(sac.os.path, "normpath", ntpath.normpath)
    monkeypatch.setattr(sac.os.path, "join", ntpath.join)
    monkeypatch.setattr(sac.os.path, "islink", lambda _p: False)
    monkeypatch.setattr(sac.os.path, "isfile", lambda p: p == expected)
    assert sac._wrapper_targets(str(bat)) == [expected]
