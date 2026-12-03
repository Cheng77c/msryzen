"""Local operations keep approval while running without an egress bridge."""
import pytest

from topdown_agent.agent import bash_rules as br


@pytest.mark.parametrize("command", [
    "pip --version", "python -m pip list", "python -I -mpip show wheel",
    "pip check", "conda list", "npm --version",
])
def test_readonly_package_inspection_is_offline(tmp_path, monkeypatch, command):
    monkeypatch.setattr(br, "network_profile", lambda: "off")
    result = br.evaluate(command, workspace_root=str(tmp_path))
    assert not result.network
    assert result.read_only
    assert result.decision == "allow"


@pytest.mark.parametrize("command", [
    "pip install --no-index ./local.whl --target ./packages",
    "python -I -mpip install --no-index --no-build-isolation ./source --target ./packages",
    "pip wheel --no-index --no-build-isolation --find-links ./wheels ./source",
])
def test_local_package_operations_keep_approval(tmp_path, monkeypatch, command):
    monkeypatch.setattr(br, "network_profile", lambda: "off")
    result = br.evaluate(command, workspace_root=str(tmp_path))
    assert not result.network
    assert not result.read_only
    assert result.decision == "ask"


@pytest.mark.parametrize("command", [
    "pip install ./local.whl", "pip install --no-index https://example.org/x.whl",
    "pip install --no-index --find-links https://example.org ./local.whl",
    "pip install --no-index --extra-index-url https://example.org ./local.whl",
    "pip list --outdated", "python -m pip list --uptodate",
])
def test_remote_package_resolution_stays_refused(tmp_path, monkeypatch, command):
    monkeypatch.setattr(br, "network_profile", lambda: "off")
    result = br.evaluate(command, workspace_root=str(tmp_path))
    assert result.network
    assert result.decision == "deny"
