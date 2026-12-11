"""With STUDIO_TOOLS_ROOT set, every launcher consumer of the tools root sees that root and nothing else."""
from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from tests.launcher.conftest import FakeProcessRunner, make_test_paths
from topdown_agent import tools_doctor
from topdown_agent.config.settings import LauncherEnv
from topdown_agent.launcher import doctor_tools
from topdown_agent.launcher.config_gen import discover_installed_modules, render_tool_service_toml
from topdown_agent.launcher.doctor import DoctorContext
from topdown_agent.launcher.manifest import RestrictedToolSpec
from topdown_agent.launcher.tool_import import imported_restricted_version
from topdown_agent.runtime import tool_discovery_view as dv
from topdown_agent.service import tool_settings


@pytest.fixture
def configured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    ws, root = tmp_path / "ws", tmp_path / "private tools"
    ws.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
    monkeypatch.setenv("STUDIO_TOOLS_ROOT", str(root))
    monkeypatch.delenv("MSRYZEN_DATA_DIR", raising=False)
    monkeypatch.delenv("STUDIO_STATE_DIR", raising=False)
    return root


def test_launcher_tools_dir_is_the_configured_root(tmp_path: Path, configured: Path, monkeypatch) -> None:
    paths = make_test_paths(tmp_path / "l")
    assert paths.tools_dir == configured
    monkeypatch.delenv("STUDIO_TOOLS_ROOT")
    assert paths.tools_dir == paths.data_dir / "tools"


def test_config_gen_writes_only_the_configured_root(tmp_path: Path, configured: Path) -> None:
    paths = make_test_paths(tmp_path / "l")
    parsed = tomllib.loads(render_tool_service_toml(discover_installed_modules(paths.data_dir), paths))
    assert parsed["supply"]["tools_root"] == str(configured)


def test_launcher_doctor_probes_only_the_configured_root(tmp_path: Path, configured: Path, monkeypatch) -> None:
    paths = make_test_paths(tmp_path / "l")
    seen: list[tuple[Path, ...]] = []

    def spy(*, tools_roots, runtimes=None, workspace=None):
        seen.append(tuple(tools_roots))
        return (), ()

    monkeypatch.setattr(tools_doctor, "derive_suite_probes", spy)
    ctx = DoctorContext(paths=paths, runtime=None, status=None, env=LauncherEnv(), runner=FakeProcessRunner())
    doctor_tools.check_launcher_tools(ctx)
    assert seen == [(configured,)]


def test_restricted_import_under_the_configured_root_is_imported_not_linked(tmp_path: Path, configured: Path) -> None:
    paths = make_test_paths(tmp_path / "l")
    binary = configured / "demo-tool-4.4" / "demo.jar"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"jar")
    tool_settings.set_path("demo-tool", str(binary), root=paths.state_dir / "registry")
    spec = RestrictedToolSpec(name="demo-tool", version="4.4", acquire="import", accepted_sha256=("0" * 64,),
                              requires=(), license_url="https://example.org/l", official_url="https://example.org/")
    installed, version, _, linked = dv.restricted_install_state(paths, spec)
    assert installed and not linked
    assert version == imported_restricted_version(paths, "demo-tool") == "4.4"
