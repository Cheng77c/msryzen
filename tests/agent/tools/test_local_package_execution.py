import json
from pathlib import Path
import shlex
from types import SimpleNamespace
import zipfile

import pytest

from topdown_agent.agent import bash_rules, permissions
from topdown_agent.agent.tools import bash_ops


def wheel(root, *, missing=False):
    path = root / "neutral_local-0.1-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("neutral_local.py", "VALUE = 7\n")
        info = "neutral_local-0.1.dist-info/"
        archive.writestr(info + "WHEEL", "Wheel-Version: 1.0\nGenerator: neutral\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        archive.writestr(info + "METADATA", "Metadata-Version: 2.1\nName: neutral-local\nVersion: 0.1\n"
                         + ("Requires-Dist: neutral-required-component\n" if missing else ""))
        archive.writestr(info + "RECORD", "")
    return path


@pytest.fixture
async def offline_runtime(tmp_path, monkeypatch):
    from topdown_agent.service import netproxy
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "sandbox")
    monkeypatch.setattr(bash_ops, "network_allowed", lambda: True)
    policy = tmp_path / "network.toml"
    policy.write_text('[network]\nenabled = true\nallow = ["pypi.org", "files.pythonhosted.org"]\n')
    socket = tmp_path / "proxy.sock"
    server = await netproxy.serve(socket, netproxy.PolicyFile(policy))
    monkeypatch.setenv(netproxy.ENV_PROXY_SOCKET, str(socket))
    planned = []
    original = bash_ops.build_bwrap_argv

    def plan(**kwargs):
        argv = original(**kwargs)
        planned.append((kwargs["allow_network"], argv))
        return argv

    monkeypatch.setattr(bash_ops, "build_bwrap_argv", plan)
    try:
        yield planned
    finally:
        server.close()
        await server.wait_closed()
        socket.unlink(missing_ok=True)


@pytest.mark.parametrize("kind", ["wheel", "source", "wheel_missing", "source_missing"])
async def test_actual_local_install_and_dependency_detail(tmp_path, monkeypatch, offline_runtime, kind):
    monkeypatch.setattr(bash_rules, "network_profile", lambda: "off")
    if kind.startswith("wheel"):
        source = wheel(tmp_path, missing=kind.endswith("missing"))
        relative = "./" + source.name
        module = "neutral_local"
    else:
        source = tmp_path / "source"; source.mkdir()
        (source / "neutral_source.py").write_text("VALUE = 7\n")
        (source / "setup.py").write_text(
            ("import neutral_build_component\n" if kind.endswith("missing") else "")
            + "from setuptools import setup\nsetup(name='neutral-source', version='0.1', py_modules=['neutral_source'])\n")
        relative = "./source"
        module = "neutral_source"
    command = f"python3 -m pip install --no-index --no-build-isolation {relative} --target ./installed"
    decision = permissions.decide("bash", {"commands": command}, {"approval_mode": "interactive"}, workspace_root=str(tmp_path))
    assert decision.behavior == "ask", decision
    verdict = bash_rules.evaluate(command, workspace_root=str(tmp_path))
    approved = permissions.decide("bash", {"commands": command},
        {"approval_mode": "interactive", "approved_categories": [verdict.commands[0].grant]}, workspace_root=str(tmp_path))
    assert approved.behavior == "allow", approved
    probe = ("import os,socket,sys; sys.path.insert(0,'installed'); "
             f"import {module}; print('INSTALLED', {module}.VALUE); "
             "assert not os.getenv('HTTP_PROXY') and not os.getenv('HTTPS_PROXY'); "
             "\ntry:\n s=socket.socket(); s.settimeout(.2); s.connect(('1.1.1.1',9))\nexcept OSError: print('NETWORK_OFF')\nelse: raise AssertionError('network available')")
    # The registered bash entry is what the agent actually calls.
    tool = bash_ops.build_bash_tools(SimpleNamespace(_workspace_root=tmp_path))[0]
    result = await tool.ainvoke({"commands": command + " && python3 -c " + shlex.quote(probe), "max_runtime_s": 60})
    assert offline_runtime and all(not allow for allow, _ in offline_runtime)
    assert all("--unshare-net" in argv for _, argv in offline_runtime)
    assert all("/run/td/net.sock" not in argv for _, argv in offline_runtime)
    if kind.endswith("missing"):
        component = "neutral_build_component" if kind.startswith("source") else "neutral-required-component"
        assert component in result, result
        assert "Dependency preparation: missing components:" in result, result
        assert relative in result and "Prepare compatible local wheels" in result
        assert not (tmp_path / "installed" / (module + ".py")).exists()
    else:
        assert "INSTALLED 7" in result and "NETWORK_OFF" in result, result
        assert (tmp_path / "installed" / (module + ".py")).is_file()


@pytest.mark.parametrize("remote", ["--index-url https://example.org/simple", "--find-links https://example.org/wheels"])
def test_remote_options_are_refused_before_local_artifact_execution(tmp_path, monkeypatch, remote):
    wheel(tmp_path)
    monkeypatch.setattr(bash_rules, "network_profile", lambda: "off")
    command = f"pip install --no-index {remote} ./neutral_local-0.1-py3-none-any.whl --target ./installed"
    decision = permissions.decide("bash", {"commands": command},
        {"approval_mode": "auto", "approved_categories": ["tool:bash"]}, workspace_root=str(tmp_path))
    assert decision.behavior == "deny"
    assert not (tmp_path / "installed").exists()


@pytest.mark.parametrize("local_install", [False, True])
async def test_network_bridge_scope_preserves_other_commands(tmp_path, offline_runtime, local_install):
    if local_install:
        source = wheel(tmp_path)
        command = f"python3 -m pip install --no-index ./{source.name} --target ./installed && curl --version"
    else:
        command = "python3 -c 'print(7)'"
    tool = bash_ops.build_bash_tools(SimpleNamespace(_workspace_root=tmp_path))[0]
    result = await tool.ainvoke({"commands": command, "max_runtime_s": 60})
    assert "exit code 0" in result, result
    assert offline_runtime and all(allow is (not local_install) for allow, _ in offline_runtime)
    assert all(("/run/td/net.sock" in argv) is (not local_install) for _, argv in offline_runtime)
