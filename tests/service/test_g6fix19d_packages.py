from topdown_agent import path_bounds
from topdown_agent.runtime import demo_sessions
from topdown_agent.service import sandbox


def test_demo_package_directory_uses_shared_path_bounds(tmp_path, monkeypatch):
    monkeypatch.setattr(demo_sessions, 'is_demo_workspace', lambda workspace: True)
    calls = []
    original = path_bounds.is_within

    def observe(root, candidate):
        calls.append((root, candidate))
        return original(root, candidate)

    monkeypatch.setattr(path_bounds, 'is_within', observe)
    assert sandbox.session_package_dir(str(tmp_path), '/synthetic/shared') == str(tmp_path / '.studio-packages')
    assert calls == [(tmp_path.resolve(), tmp_path.resolve() / '.studio-packages')]
