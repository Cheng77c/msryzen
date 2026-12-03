"""Key references and 0600 secret files (L10 §3.4, §3.3 rule 8)."""
from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from tests.models.conftest import FAKE_KEY, env_getter
from topdown_agent.models.secrets import (
    KeyRef,
    SecretError,
    parse_key_ref,
    read_secret,
    resolve_api_key,
    secrets_dir,
    write_secret,
)


def test_write_secret_uses_private_modes(tmp_path: Path) -> None:
    write_secret(tmp_path, "main", "value-1")
    directory = secrets_dir(tmp_path)
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    assert stat.S_IMODE(directory.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE((directory / "main").stat().st_mode) == 0o600
    assert read_secret(tmp_path, "main") == "value-1"


@pytest.mark.parametrize("mode", [0o644, 0o640, 0o604, 0o400, 0o700])
def test_secret_perm_not_0600_rejected(state_dir: Path, mode: int) -> None:
    os.chmod(secrets_dir(state_dir) / "anthropic-main", mode)
    with pytest.raises(SecretError) as info:
        read_secret(state_dir, "anthropic-main")
    assert FAKE_KEY not in str(info.value)


def test_secret_with_mode_0600_loads(state_dir: Path) -> None:
    assert read_secret(state_dir, "anthropic-main") == FAKE_KEY


def test_secret_owned_by_another_user_is_rejected(state_dir: Path) -> None:
    if os.getuid() != 0:
        pytest.skip("changing file ownership needs root")
    os.chown(secrets_dir(state_dir) / "anthropic-main", 65534, 65534)
    with pytest.raises(SecretError, match="not owned"):
        read_secret(state_dir, "anthropic-main")


def test_secret_symlink_is_rejected(state_dir: Path, tmp_path: Path) -> None:
    target = tmp_path / "elsewhere"
    target.write_text("leaked", encoding="utf-8")
    os.chmod(target, 0o600)
    (secrets_dir(state_dir) / "linked").symlink_to(target)
    with pytest.raises(SecretError, match="symlink"):
        read_secret(state_dir, "linked")


def test_empty_secret_is_rejected(tmp_path: Path) -> None:
    write_secret(tmp_path, "blank", "\n")
    with pytest.raises(SecretError, match="empty"):
        read_secret(tmp_path, "blank")


@pytest.mark.parametrize(
    ("ref", "expected"),
    [("none", KeyRef("none")), ("secret:anthropic-main", KeyRef("secret", "anthropic-main")),
     ("env:TEST_MODEL_KEY", KeyRef("env", "TEST_MODEL_KEY"))],
)
def test_key_reference_parses(ref: str, expected: KeyRef) -> None:
    assert parse_key_ref(ref) == expected


@pytest.mark.parametrize("ref", ["", "sk-ant-raw-key", "secret:", "secret:../x", "secret:a/b", "env:1BAD", "file:/x"])
def test_malformed_key_reference_is_rejected(ref: str) -> None:
    with pytest.raises(ValueError):
        parse_key_ref(ref)


def test_write_secret_rejects_path_like_name(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        write_secret(tmp_path, "../outside", "v")
    assert not (tmp_path / "secrets" / "outside").exists()


def test_resolve_reads_env_through_injected_getter(state_dir: Path) -> None:
    assert resolve_api_key(KeyRef("env", "TEST_MODEL_KEY"), state_dir=state_dir, env_getter=env_getter) == (
        "env-test-key-1111"
    )
    assert resolve_api_key(KeyRef("none"), state_dir=state_dir, env_getter=env_getter) is None
    with pytest.raises(SecretError):
        resolve_api_key(KeyRef("env", "MISSING"), state_dir=state_dir, env_getter=env_getter)
