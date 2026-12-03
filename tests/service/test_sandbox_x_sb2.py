"""X-SB2 follow-ups for the sandbox deny-read bookkeeping."""
from __future__ import annotations

from unittest.mock import patch

from topdown_agent.service import sandbox as sandbox_mod
from topdown_agent.service.sandbox import check_deployment_root

# ── X-SB2 follow-ups ─────────────────────────────────────────────────────────


def test_deploy_root_warning_uses_path_boundary_for_sibling_prefix(caplog, tmp_path, monkeypatch):
    root, sibling = tmp_path / "app", tmp_path / "app-evil"
    root.mkdir()
    sibling.mkdir()
    monkeypatch.setenv("STUDIO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.delenv("SECRETS_ENV_FILE", raising=False)
    cand = str(sibling / "missing-cred")
    with patch.object(sandbox_mod, "DEPLOYMENT_ROOT", str(root)), \
            patch.object(sandbox_mod, "_active_credential_paths", lambda: [cand]), caplog.at_level("WARNING"):
        check_deployment_root()
    msg = "\n".join(r.getMessage() for r in caplog.records)
    assert cand in msg and "../" not in msg


def test_patched_secret_list_does_not_count_backups_as_a_credential(caplog, tmp_path, monkeypatch):
    state = tmp_path / "state"
    (state / "backups").mkdir(parents=True)
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state))
    monkeypatch.delenv("SECRETS_ENV_FILE", raising=False)
    with patch.object(sandbox_mod, "product_secret_paths", lambda: [str(state / "backups")]):
        paths = sandbox_mod._active_credential_paths()
    assert str(state / "backups") not in paths
