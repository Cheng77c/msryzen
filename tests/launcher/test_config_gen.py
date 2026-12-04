"""Unit tests for langgraph config generation and service environment construction."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.launcher.conftest import make_fake_runtime, make_test_paths
from topdown_agent.launcher.config_gen import (
    LaunchContext,
    build_service_specs,
    generate_langgraph_config,
    validate_required_service_env,
)
from topdown_agent.launcher.paths import LauncherError
from topdown_agent.launcher.ports import PortSet


def test_generate_langgraph_config_absolutizes_paths_and_strips_env(tmp_path: Path) -> None:
    install_dir = tmp_path / "安装 目录"
    runtime = make_fake_runtime(install_dir)
    out = tmp_path / "run" / "langgraph.generated.json"
    cfg = generate_langgraph_config(runtime.app_dir, out)

    assert "env" not in cfg
    app_resolved = str(runtime.app_dir.resolve())
    assert cfg["dependencies"] == [app_resolved]
    assert cfg["graphs"]["topdown_agent"] == f"{(runtime.app_dir / 'studio_entry.py').resolve()}:graph"
    assert cfg["http"]["app"] == f"{(runtime.app_dir / 'topdown_agent/api/app.py').resolve()}:app"
    assert (
        cfg["checkpointer"]["path"]
        == f"{(runtime.app_dir / 'topdown_agent/agent/checkpointer.py').resolve()}:generate_checkpointer"
    )
    persisted = json.loads(out.read_text(encoding="utf-8"))
    assert persisted == cfg


def test_build_service_specs_sets_required_clean_env_and_supports_tool_hook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("UNRELATED_HOST_SECRET", "must-not-leak")
    monkeypatch.setenv("NEXT_PUBLIC_API_URL", "http://evil.invalid")
    paths = make_test_paths(tmp_path / "路径 空间")
    runtime = make_fake_runtime(paths.data_dir)
    workspace = tmp_path / "工作区 dir"
    workspace.mkdir()
    ports = PortSet.from_base(51010)
    token = "a" * 64

    ctx = LaunchContext(
        runtime=runtime,
        paths=paths,
        ports=ports,
        workspace=workspace,
        token=token,
        home=tmp_path / "home",
        username="tester",
    )
    specs = build_service_specs(ctx)
    be_env = specs["backend"].env
    fe_env = specs["frontend"].env
    vw_env = specs["viewer"].env

    assert be_env["STUDIO_SANDBOX_PROFILE"] == "desktop"
    assert be_env["STUDIO_DESKTOP_TOKEN"] == token
    assert fe_env["DESKTOP_TOKEN"] == token
    assert be_env["VIEWER_TD_URL"] == "http://127.0.0.1:51015"
    assert be_env["VIEWER_TD_PUBLIC_BASE_URL"] == "http://127.0.0.1:51013"
    assert fe_env["TOPDOWN_BACKEND_URL"] == "http://127.0.0.1:51014"
    assert be_env["TOOL_SERVICE_CONFIG"] == str(paths.run_dir / "tool_service.toml")
    assert be_env["MSRYZEN_DATA_DIR"] == str(paths.data_dir)
    assert be_env["TOOL_SERVICE_CONFIG"] != str(runtime.tool_service_toml)
    assert (paths.run_dir / "tool_service.toml").is_file()
    assert be_env["STUDIO_WORKSPACE"] == str(workspace)
    assert be_env["WINEPREFIX"] == str(paths.wine_prefix_dir)
    assert be_env["WINEDEBUG"] == "-all"
    assert be_env["WINEDLLOVERRIDES"] == "mshtml=d"
    assert "NEXT_PUBLIC_API_URL" not in fe_env
    assert "NEXT_PUBLIC_API_URL" not in be_env
    assert "UNRELATED_HOST_SECRET" not in be_env
    assert "UNRELATED_HOST_SECRET" not in fe_env
    assert "UNRELATED_HOST_SECRET" not in vw_env
    assert "%20" in vw_env["DATABASE_URL"]
    assert vw_env["DATA_ROOT"] == str(workspace)

    custom_toml = paths.run_dir / "tool_service.toml"
    custom_specs = build_service_specs(
        LaunchContext(
            runtime=runtime,
            paths=paths,
            ports=ports,
            workspace=workspace,
            token=token,
            home=tmp_path / "home",
            username="tester",
            tool_config_builder=lambda _rt, _p: custom_toml,
        )
    )
    assert custom_specs["backend"].env["TOOL_SERVICE_CONFIG"] == str(custom_toml)


@pytest.mark.parametrize(
    ("mutate_be", "mutate_fe", "expected_msg"),
    [
        ({"STUDIO_SANDBOX_PROFILE": None}, {}, "STUDIO_SANDBOX_PROFILE"),
        ({"STUDIO_SANDBOX_PROFILE": "sandbox"}, {}, "STUDIO_SANDBOX_PROFILE"),
        ({"STUDIO_DESKTOP_TOKEN": None}, {}, "STUDIO_DESKTOP_TOKEN"),
        ({}, {"DESKTOP_TOKEN": None}, "DESKTOP_TOKEN"),
        ({"STUDIO_DESKTOP_TOKEN": "tok-a"}, {"DESKTOP_TOKEN": "tok-b"}, "must match"),
        ({}, {"NEXT_PUBLIC_API_URL": "http://127.0.0.1:51004"}, "NEXT_PUBLIC_API_URL"),
    ],
)
def test_validate_required_service_env_fails_when_must_have_var_missing_or_wrong(
    mutate_be: dict[str, str | None],
    mutate_fe: dict[str, str | None],
    expected_msg: str,
) -> None:
    """T-5 red check: removing or corrupting any required env invariant fails validation."""
    be = {"STUDIO_SANDBOX_PROFILE": "desktop", "STUDIO_DESKTOP_TOKEN": "valid-token"}
    fe = {"DESKTOP_TOKEN": "valid-token"}
    validate_required_service_env(be, fe)

    for key, val in mutate_be.items():
        if val is None:
            be.pop(key, None)
        else:
            be[key] = val
    for key, val in mutate_fe.items():
        if val is None:
            fe.pop(key, None)
        else:
            fe[key] = val

    with pytest.raises(LauncherError, match=expected_msg):
        validate_required_service_env(be, fe)


def test_build_service_specs_forwards_model_env_refs_and_proxies_with_local_no_proxy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import yaml

    from tests.models.conftest import OPENAI_RECORD, record_dict

    paths = make_test_paths(tmp_path / "路径 空间")
    runtime = make_fake_runtime(paths.data_dir)
    workspace = tmp_path / "工作区 dir"
    workspace.mkdir()
    cfg_dir = paths.state_dir / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    main_rec = record_dict(OPENAI_RECORD, api_key="env:MY_MAIN_MODEL_KEY")
    aux_rec = record_dict(OPENAI_RECORD, api_key="env:MY_AUX_MODEL_KEY")
    (cfg_dir / "models.yaml").write_text(
        yaml.safe_dump({"version": 1, "models": {"main": main_rec, "aux": aux_rec}}, sort_keys=False),
        encoding="utf-8",
    )

    monkeypatch.setenv("MY_MAIN_MODEL_KEY", "sk-main-test")
    monkeypatch.setenv("MY_AUX_MODEL_KEY", "sk-aux-test")
    monkeypatch.setenv("UNRELATED_HOST_SECRET", "must-not-leak")
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.internal:8080")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.internal:8443")
    monkeypatch.setenv("ALL_PROXY", "socks5://proxy.internal:1080")
    monkeypatch.setenv("http_proxy", "http://proxy-lower.internal:8080")
    monkeypatch.setenv("https_proxy", "http://proxy-lower.internal:8443")
    monkeypatch.setenv("all_proxy", "socks5://proxy-lower.internal:1080")
    monkeypatch.setenv("NO_PROXY", "corp.internal")
    monkeypatch.setenv("no_proxy", "corp-lower.internal")

    ctx = LaunchContext(
        runtime=runtime,
        paths=paths,
        ports=PortSet.from_base(51010),
        workspace=workspace,
        token="a" * 64,
        home=tmp_path / "home",
        username="tester",
    )
    specs = build_service_specs(ctx)
    be_env = specs["backend"].env
    fe_env = specs["frontend"].env
    vw_env = specs["viewer"].env

    assert be_env["MY_MAIN_MODEL_KEY"] == "sk-main-test"
    assert be_env["MY_AUX_MODEL_KEY"] == "sk-aux-test"
    assert be_env["HTTP_PROXY"] == "http://proxy.internal:8080"
    assert be_env["HTTPS_PROXY"] == "http://proxy.internal:8443"
    assert be_env["ALL_PROXY"] == "socks5://proxy.internal:1080"
    assert be_env["http_proxy"] == "http://proxy-lower.internal:8080"
    assert be_env["https_proxy"] == "http://proxy-lower.internal:8443"
    assert be_env["all_proxy"] == "socks5://proxy-lower.internal:1080"
    assert set(be_env["NO_PROXY"].split(",")) >= {"corp.internal", "127.0.0.1", "localhost"}
    assert set(be_env["no_proxy"].split(",")) >= {"corp-lower.internal", "127.0.0.1", "localhost"}
    assert "UNRELATED_HOST_SECRET" not in be_env
    for leaked in ("MY_MAIN_MODEL_KEY", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY"):
        assert leaked not in fe_env
        assert leaked not in vw_env


def test_build_service_specs_adds_local_no_proxy_when_proxy_set_without_no_proxy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import urllib.request

    for name in (
        "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY",
        "http_proxy", "https_proxy", "no_proxy", "all_proxy",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9999")

    paths = make_test_paths(tmp_path)
    runtime = make_fake_runtime(paths.data_dir)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    ctx = LaunchContext(
        runtime=runtime,
        paths=paths,
        ports=PortSet.from_base(51010),
        workspace=workspace,
        token="a" * 64,
        home=tmp_path / "home",
        username="tester",
    )
    be_env = build_service_specs(ctx)["backend"].env
    assert set(be_env["NO_PROXY"].split(",")) >= {"127.0.0.1", "localhost"}
    assert set(be_env["no_proxy"].split(",")) >= {"127.0.0.1", "localhost"}
    monkeypatch.setenv("NO_PROXY", be_env["NO_PROXY"])
    monkeypatch.setenv("no_proxy", be_env["no_proxy"])
    assert urllib.request.proxy_bypass_environment("127.0.0.1")
    assert urllib.request.proxy_bypass_environment("localhost")

