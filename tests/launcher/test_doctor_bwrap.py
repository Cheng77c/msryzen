"""Red/green tests for Linux bwrap/userns doctor checks and case-4 remediation guidance."""
from __future__ import annotations

import io
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import yaml

from tests.launcher.conftest import FakeProcessRunner, make_fake_runtime, make_test_paths
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import toolpack
from topdown_agent.config.settings import LauncherEnv
from topdown_agent.launcher import doctor as doctor_mod
from topdown_agent.launcher.commands import CommandDeps, cmd_doctor
from topdown_agent.launcher.doctor import CheckStatus, DoctorCheck, register_doctor_hook
from topdown_agent.launcher.paths import LauncherPaths, resolve_pg_socket_dir
from topdown_agent.platform_layer import bwrap_probe, launcher_posix
from topdown_agent.service import toolsandbox, user_packs
from topdown_agent.service.service import ToolService


def _prepare_doctor_env(tmp_path: Path) -> LauncherPaths:
    base = make_test_paths(tmp_path)
    pg_sock_dir, pg_sock_fallback = resolve_pg_socket_dir(base.run_dir, base.state_dir)
    paths = LauncherPaths(
        data_dir=base.data_dir,
        state_dir=base.state_dir,
        run_dir=base.run_dir,
        run_dir_from_xdg=base.run_dir_from_xdg,
        pg_sock_dir=pg_sock_dir,
        pg_sock_fallback=pg_sock_fallback,
    )
    make_fake_runtime(paths.data_dir, with_sha256=True)
    launcher_posix.ensure_private_dir(paths.run_dir)
    return paths


def test_doctor_reports_fail_with_guidance_when_bwrap_missing(tmp_path: Path) -> None:
    paths = _prepare_doctor_env(tmp_path)

    saved = dict(doctor_mod._REGISTERED_HOOKS)
    register_doctor_hook("tools", lambda _ctx: [DoctorCheck("tools", CheckStatus.PASS, "ok")])
    register_doctor_hook("models", lambda _ctx: [DoctorCheck("models", CheckStatus.PASS, "ok")])
    try:
        out = io.StringIO()
        rc = cmd_doctor(
            paths,
            LauncherEnv(),
            deps=CommandDeps(
                runner=FakeProcessRunner(),
                port_probe=lambda _p: True,
                bwrap_probe_fn=lambda: (False, "bubblewrap (bwrap) is not installed"),
                out=out,
            ),
        )
    finally:
        doctor_mod._REGISTERED_HOOKS.clear()
        doctor_mod._REGISTERED_HOOKS.update(saved)

    text = out.getvalue()
    assert rc == 1, text
    assert "[FAIL] bwrap:" in text
    assert "bubblewrap" in text and "apt" in text
    assert "apparmor_restrict_unprivileged_userns" in text


def test_doctor_reports_fail_with_apparmor_guidance_when_bwrap_userns_blocked(tmp_path: Path) -> None:
    paths = _prepare_doctor_env(tmp_path)

    saved = dict(doctor_mod._REGISTERED_HOOKS)
    register_doctor_hook("tools", lambda _ctx: [DoctorCheck("tools", CheckStatus.PASS, "ok")])
    register_doctor_hook("models", lambda _ctx: [DoctorCheck("models", CheckStatus.PASS, "ok")])
    try:
        out = io.StringIO()
        rc = cmd_doctor(
            paths,
            LauncherEnv(),
            deps=CommandDeps(
                runner=FakeProcessRunner(),
                port_probe=lambda _p: True,
                bwrap_probe_fn=lambda: (
                    False,
                    "bubblewrap cannot create namespace: bwrap: setting up uid map: Permission denied",
                ),
                out=out,
            ),
        )
    finally:
        doctor_mod._REGISTERED_HOOKS.clear()
        doctor_mod._REGISTERED_HOOKS.update(saved)

    text = out.getvalue()
    assert rc == 1, text
    assert "[FAIL] bwrap:" in text
    assert "Permission denied" in text
    assert "apparmor_restrict_unprivileged_userns" in text


def test_doctor_reports_pass_when_bwrap_userns_works(tmp_path: Path) -> None:
    paths = _prepare_doctor_env(tmp_path)

    saved = dict(doctor_mod._REGISTERED_HOOKS)
    register_doctor_hook("tools", lambda _ctx: [DoctorCheck("tools", CheckStatus.PASS, "ok")])
    register_doctor_hook("models", lambda _ctx: [DoctorCheck("models", CheckStatus.PASS, "ok")])
    try:
        out = io.StringIO()
        rc = cmd_doctor(
            paths,
            LauncherEnv(),
            deps=CommandDeps(
                runner=FakeProcessRunner(),
                port_probe=lambda _p: True,
                bwrap_probe_fn=lambda: (True, "bwrap"),
                out=out,
            ),
        )
    finally:
        doctor_mod._REGISTERED_HOOKS.clear()
        doctor_mod._REGISTERED_HOOKS.update(saved)

    text = out.getvalue()
    assert rc == 0, text
    assert "[PASS] bwrap:" in text


def _write_case4_draft(ws: Path, name: str = "demo-bwrap-tool") -> str:
    rel = f".msryzen/toolpacks/{name}"
    ver_dir = ws / rel / "1.0.0"
    tool_dir = ver_dir / "tools" / name
    ex_dir = tool_dir / "example"
    ex_dir.mkdir(parents=True, exist_ok=True)
    suite = {
        "pack_schema": 1,
        "id": name,
        "version": "1.0.0",
        "pack_rev": 1,
        "license": {"spdx": "GPL-3.0-or-later", "redistributable": True},
        "platforms": {"linux-64": {"source": "link"}},
        "probe": {"files": ["sort"]},
    }
    meta = {
        "id": name,
        "label": "Demo Bwrap Tool",
        "summary": "Sort lines of a text file.",
        "family": ["utility"],
        "binary": {"program": shutil.which("sort") or "/usr/bin/sort"},
        "supported_input_extensions": [".txt"],
        "inputs": [{"role": "input", "extensions": [".txt"], "required": True}],
        "outputs": [{"pattern": "*_sorted.txt", "required": True}],
        "params": [
            {"name": "reverse", "type": "bool", "default": False, "core": True, "description": "Reverse order."},
        ],
        "run": {
            "kind": "argv",
            "argv": {
                "param_style": "gnu",
                "param_flags": {"reverse": "-r"},
                "inputs": [{"role": "input", "extensions": [".txt"], "required": True}],
                "output": {"flag": "-o", "name": "{stem}_sorted.txt"},
            },
        },
    }
    (ver_dir / "suite.yml").write_text(yaml.safe_dump(suite, sort_keys=False), encoding="utf-8")
    (tool_dir / "meta.yml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    (ex_dir / "sample.txt").write_text("b\na\n", encoding="utf-8")
    (ex_dir / "example.yaml").write_text(yaml.safe_dump({"inputs": ["sample.txt"]}, sort_keys=False), encoding="utf-8")
    return rel


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["verify", "check"])
async def test_case4_verify_and_check_surface_bwrap_guidance_when_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    monkeypatch.setenv("STUDIO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("MSRYZEN_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    draft_rel = _write_case4_draft(ws)

    orig_which = shutil.which
    monkeypatch.setattr(shutil, "which", lambda name, *a, **kw: None if name == "bwrap" else orig_which(name, *a, **kw))
    monkeypatch.setattr(toolsandbox, "_BWRAP_PROBE_CACHE", {})

    adapter = AgentAdapter(Mock(), ToolService.auto(), ws)
    rt = toolpack.build_toolpack_tools(adapter)[0]
    raw = await rt.ainvoke({"action": action, "path": draft_rel}, config={"configurable": {"thread_id": "t1"}})
    res = json.loads(raw)

    assert res["ok"] is False
    assert res["error_code"] == "EXAMPLE_RUN_FAILED"
    combined = json.dumps(res, ensure_ascii=False)
    assert "bubblewrap" in combined and "apt" in combined
    assert "apparmor_restrict_unprivileged_userns" in combined
    assert "apt" in res["next_step"] or "bubblewrap" in res["next_step"]


@pytest.mark.asyncio
async def test_case4_check_surfaces_apparmor_guidance_when_userns_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    monkeypatch.setenv("STUDIO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("MSRYZEN_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    draft_rel = _write_case4_draft(ws)

    monkeypatch.setattr(toolsandbox, "available", lambda: True)
    monkeypatch.setattr(
        toolsandbox,
        "bwrap_functional",
        lambda: (False, "bubblewrap cannot create namespace: bwrap: setting up uid map: Permission denied"),
    )

    adapter = AgentAdapter(Mock(), ToolService.auto(), ws)
    rt = toolpack.build_toolpack_tools(adapter)[0]
    raw = await rt.ainvoke({"action": "check", "path": draft_rel}, config={"configurable": {"thread_id": "t2"}})
    res = json.loads(raw)

    assert res["ok"] is False
    assert res["error_code"] == "EXAMPLE_RUN_FAILED"
    combined = json.dumps(res, ensure_ascii=False)
    assert "SANDBOX_UNAVAILABLE" in combined
    assert "apparmor_restrict_unprivileged_userns" in combined
    assert "bubblewrap" in res["next_step"] or "apparmor_restrict_unprivileged_userns" in res["next_step"]


def test_bwrap_probe_uses_clearenv_and_isolated_default_run(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "--clearenv" in bwrap_probe.BWRAP_PROBE_ARGV

    seen: dict[str, Any] = {}

    def _fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen["argv"] = list(argv)
        seen["kwargs"] = dict(kwargs)
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    ok, detail = bwrap_probe.probe_bwrap(which=lambda _name: "/usr/bin/bwrap")
    assert (ok, detail) == (True, "bwrap")
    assert "--clearenv" in seen["argv"]
    assert seen["kwargs"].get("env") == {}
    assert seen["kwargs"].get("stdin") is subprocess.DEVNULL
    assert seen["kwargs"].get("cwd") == "/"


def test_bwrap_functional_does_not_cache_negative_probe_result(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(toolsandbox, "_BWRAP_PROBE_CACHE", {})
    orig_which = shutil.which
    monkeypatch.setattr(
        shutil, "which", lambda name, *a, **kw: "/usr/bin/bwrap" if name == "bwrap" else orig_which(name, *a, **kw),
    )
    outcomes = iter([
        (False, "bubblewrap cannot create namespace: setting up uid map: Permission denied"),
        (True, "bwrap"),
        (False, "unexpected re-probe after positive cache"),
    ])
    calls = 0

    def _fake_probe(**_kwargs: Any) -> tuple[bool, str]:
        nonlocal calls
        calls += 1
        return next(outcomes)

    monkeypatch.setattr(bwrap_probe, "probe_bwrap", _fake_probe)

    first = toolsandbox.bwrap_functional()
    second = toolsandbox.bwrap_functional()
    third = toolsandbox.bwrap_functional()
    assert first[0] is False
    assert second == (True, "bwrap")
    assert third == (True, "bwrap")
    assert calls == 2


def test_startup_probe_uses_bwrap_functional_and_includes_guidance_when_userns_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    exe = tmp_path / "demo_bin"
    exe.write_text("#!/bin/sh\necho 1.0\n", encoding="utf-8")
    exe.chmod(0o755)
    spec = SimpleNamespace(name="demo-userns", default_binary=str(exe), launcher=None, runtime="")

    monkeypatch.setattr(toolsandbox, "available", lambda: True)
    monkeypatch.setattr(
        toolsandbox,
        "bwrap_functional",
        lambda: (False, "bubblewrap cannot create namespace: bwrap: setting up uid map: Permission denied"),
    )

    report = user_packs.startup_probe(spec, str(tmp_path), lambda _s: (str(exe), None))
    assert report["ran"] is False
    assert report["ok"] is None
    assert "Permission denied" in report["reason"]
    assert "apparmor_restrict_unprivileged_userns" in report["reason"]


def test_doctor_bwrap_check_accepts_injected_probe_without_host_bwrap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _prepare_doctor_env(tmp_path)
    orig_which = shutil.which
    monkeypatch.setattr(shutil, "which", lambda name, *a, **kw: None if name == "bwrap" else orig_which(name, *a, **kw))

    saved = dict(doctor_mod._REGISTERED_HOOKS)
    register_doctor_hook("tools", lambda _ctx: [DoctorCheck("tools", CheckStatus.PASS, "ok")])
    register_doctor_hook("models", lambda _ctx: [DoctorCheck("models", CheckStatus.PASS, "ok")])
    try:
        out = io.StringIO()
        rc = cmd_doctor(
            paths,
            LauncherEnv(),
            deps=CommandDeps(
                runner=FakeProcessRunner(),
                port_probe=lambda _p: True,
                bwrap_probe_fn=lambda: (True, "bwrap"),
                out=out,
            ),
        )
    finally:
        doctor_mod._REGISTERED_HOOKS.clear()
        doctor_mod._REGISTERED_HOOKS.update(saved)

    text = out.getvalue()
    assert rc == 0, text
    assert "[PASS] bwrap:" in text
