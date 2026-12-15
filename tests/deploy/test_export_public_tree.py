"""Tests for deploy/linux/export_public_tree.py and checked-in public-tree configs."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

# The exporter reads commits through the git binary.
pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs the git binary")

REPO = Path(__file__).resolve().parents[2]
DEPLOY_LINUX = REPO / "deploy" / "linux"


def _load_exporter():
    spec = importlib.util.spec_from_file_location("export_public_tree", DEPLOY_LINUX / "export_public_tree.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _init_git_repo(repo_dir: Path, files: dict[str, bytes], *, author_name: str = "Test Bot") -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        target = repo_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", author_name], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.email", "noreply@example.com"], cwd=repo_dir, check=True)
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=repo_dir, check=True)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()


def _write_configs(
    base_dir: Path,
    *,
    include: list[str],
    excludes: list[tuple[str, str]] = (),
    allows: list[tuple[str, str, str]] = (),
) -> tuple[Path, Path]:
    cfg_lines = ["include = ["]
    for pat in include:
        cfg_lines.append(f'  "{pat}",')
    cfg_lines.append("]")
    for pat, reason in excludes:
        cfg_lines.extend(["", "[[exclude]]", f'pattern = "{pat}"', f'reason = "{reason}"'])
    cfg_path = base_dir / "public-tree.toml"
    cfg_path.write_text("\n".join(cfg_lines) + "\n", encoding="utf-8")

    allow_lines: list[str] = []
    if not allows:
        allow_lines.append("allow = []")
    else:
        for path, rule, reason in allows:
            allow_lines.extend(
                ["", "[[allow]]", f'path = "{path}"', f'rule = "{rule}"', f'reason = "{reason}"']
            )
    allow_path = base_dir / "public-tree-allowlist.toml"
    allow_path.write_text("\n".join(allow_lines) + "\n", encoding="utf-8")
    return cfg_path, allow_path


def test_export_reads_commit_not_working_tree_and_emits_manifest(tmp_path: Path) -> None:
    ept = _load_exporter()
    repo = tmp_path / "repo"
    sha = _init_git_repo(
        repo,
        {
            "README.md": b"Hello MSRyzen\n",
            "src/app.py": b"print('clean')\n",
            "internal/plan.md": b"internal plan\n",
        },
    )
    # Modify working tree and add untracked leak after commit; exporter must ignore both.
    (repo / "README.md").write_text("DIRTY WORKING TREE " + "/share" + "/jubao\n", encoding="utf-8")
    (repo / "src" / "untracked_secret.txt").write_text("AKIA" + "IOSFODNN7EXAMPLE\n", encoding="utf-8")

    cfg, allow = _write_configs(
        tmp_path,
        include=["README.md", "src/**"],
        excludes=[("internal/**", "Internal process notes.")],
    )
    out_dir = tmp_path / "exported"
    manifest_path = tmp_path / "manifest.json"
    result = ept.export_public_tree(
        ept.ExportOptions(
            repo=repo,
            commit=sha,
            out_dir=out_dir,
            config_path=cfg,
            allowlist_path=allow,
            manifest_path=manifest_path,
        )
    )

    assert result.unallowed_hits == ()
    assert result.file_count == 2
    assert result.excluded_count == 1
    assert (out_dir / "README.md").read_bytes() == b"Hello MSRyzen\n"
    assert not (out_dir / "src" / "untracked_secret.txt").exists()
    assert not (out_dir / "internal").exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["commit"] == sha
    assert manifest["file_count"] == 2
    by_path = {entry["path"]: entry["sha256"] for entry in manifest["files"]}
    assert by_path["README.md"] == hashlib.sha256(b"Hello MSRyzen\n").hexdigest()
    assert by_path["src/app.py"] == hashlib.sha256(b"print('clean')\n").hexdigest()


@pytest.mark.parametrize(
    ("rel_path", "payload", "expected_rule", "secret_marker"),
    [
        ("config/.env.prod", b"TOKEN=1\n", "secret_env_file", None),
        ("config/api.auth.header", b"x-key: abc\n", "secret_auth_header_file", None),
        ("config/providers.local.yaml", b"models: {}\n", "secret_providers_file", None),
        (
            "src/key.txt",
            ("-----BEGIN RSA " + "PRIVATE KEY-----\nMIIE\n").encode(),
            "secret_private_key",
            "PRIVATE KEY",
        ),
        (
            "src/key.py",
            ('API_KEY = "' + "sk-" + "proj-AbCdEfGhIjKlMnOpQrStUv1234" + '"\n').encode(),
            "secret_api_key",
            "AbCdEfGhIjKlMnOpQrStUv1234",
        ),
        (
            "src/aws.py",
            ('AWS = "' + "AKIA" + "IOSFODNN7EXAMPLE" + '"\n').encode(),
            "secret_aws_key",
            "IOSFODNN7EXAMPLE",
        ),
        (
            "src/gh.py",
            ('GH = "' + "ghp_" + "1234567890abcdefghij1234567890" + '"\n').encode(),
            "secret_github_token",
            "1234567890abcdefghij1234567890",
        ),
        (
            "src/auth.py",
            ('HDR = "' + "Bearer " + "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9" + '"\n').encode(),
            "secret_bearer_token",
            "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9",
        ),
        ("src/host.py", ("HOST = 'x." + "bohrium" + ".tech'\n").encode(), "internal_bohrium", None),
        ("src/path.py", ("P = '" + "/share" + "/jubao/x'\n").encode(), "internal_share_jubao", None),
        ("src/data.py", ("P = '" + "/data" + "/topdown-agent/x'\n").encode(), "internal_data_topdown", None),
        ("src/root.py", ("P = '" + "/root" + "/secret'\n").encode(), "internal_root_path", None),
        ("src/dev.py", ("H = '" + "td-" + "dev3'\n").encode(), "internal_td_dev", None),
        ("src/bench.py", ("B = '" + "cai" + "2019'\n").encode(), "internal_cai2019", None),
        ("src/gw.py", ("G = '" + "st" + "kx'\n").encode(), "internal_stkx", None),
        ("src/gw2.py", ("G = '" + "kha" + "la'\n").encode(), "internal_khala", None),
        ("src/proxy.py", ("P = 'http://127.0.0.1" + ":10838'\n").encode(), "internal_proxy_port", None),
        ("src/ip.py", ("IP = '" + "10.0." + "0.1'\n").encode(), "internal_private_ip", None),
        ("src/mail.py", ("M = 'alice" + "@company-real.org'\n").encode(), "personal_email", None),
        ("src/big.bin", b"A" * 2048, "file_too_large", None),
    ],
)
def test_scanner_refuses_violations_leaves_out_empty_and_never_prints_secrets(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    rel_path: str,
    payload: bytes,
    expected_rule: str,
    secret_marker: str | None,
) -> None:
    ept = _load_exporter()
    repo = tmp_path / "repo"
    sha = _init_git_repo(repo, {rel_path: payload, "README.md": b"ok\n"})
    cfg, allow = _write_configs(tmp_path, include=["**"])
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    rc = ept.main(
        [
            "--repo",
            str(repo),
            "--commit",
            sha,
            "--out",
            str(out_dir),
            "--config",
            str(cfg),
            "--allowlist",
            str(allow),
            "--max-file-bytes",
            "1024",
        ]
    )

    captured = capsys.readouterr()
    assert rc == 1
    assert list(out_dir.iterdir()) == []
    assert expected_rule in captured.err
    assert rel_path in captured.err
    if secret_marker is not None:
        assert secret_marker not in captured.err
        assert secret_marker not in captured.out


def test_scanner_catches_git_author_personal_name(tmp_path: Path) -> None:
    ept = _load_exporter()
    repo = tmp_path / "repo"
    sha = _init_git_repo(
        repo,
        {"notes.txt": b"Written by Alice Researcher yesterday\n"},
        author_name="Alice Researcher",
    )
    cfg, allow = _write_configs(tmp_path, include=["**"])
    out_dir = tmp_path / "out"
    result = ept.export_public_tree(
        ept.ExportOptions(
            repo=repo,
            commit=sha,
            out_dir=out_dir,
            config_path=cfg,
            allowlist_path=allow,
        )
    )
    assert not out_dir.exists()
    assert any(hit.rule == "personal_name" and hit.path == "notes.txt" for hit in result.unallowed_hits)


def test_allowlist_permits_documented_hit_and_exports(tmp_path: Path) -> None:
    ept = _load_exporter()
    repo = tmp_path / "repo"
    sha = _init_git_repo(repo, {"tests/test_ip.py": ("IP = '" + "10.0." + "0.1'\n").encode()})
    cfg, allow = _write_configs(
        tmp_path,
        include=["**"],
        allows=[("tests/test_ip.py", "internal_private_ip", "Synthetic RFC1918 fixture for SSRF test.")],
    )
    out_dir = tmp_path / "out"
    result = ept.export_public_tree(
        ept.ExportOptions(
            repo=repo,
            commit=sha,
            out_dir=out_dir,
            config_path=cfg,
            allowlist_path=allow,
        )
    )
    assert result.unallowed_hits == ()
    assert len(result.allowed_hits) == 1
    assert (out_dir / "tests" / "test_ip.py").is_file()


def test_checked_in_public_tree_configs_are_valid() -> None:
    ept = _load_exporter()
    cfg = ept.load_export_config(DEPLOY_LINUX / "public-tree.toml")
    allow = ept.load_allowlist(DEPLOY_LINUX / "public-tree-allowlist.toml")
    assert len(cfg.include) >= 10
    assert len(cfg.exclude) >= 10
    assert all(rule.reason for rule in cfg.exclude)
    assert all(entry.reason for entry in allow)


def test_checked_in_public_tree_includes_packs_and_excludes_unlisted_roots() -> None:
    ept = _load_exporter()
    cfg = ept.load_export_config(DEPLOY_LINUX / "public-tree.toml")
    selected, excluded = ept.select_paths(
        [
            "packs/_formats/types.yaml",
            "packs/example-suite/1.0/suite.yml",
            "unlisted-root/notes.txt",
        ],
        cfg,
    )
    assert selected == [
        "packs/_formats/types.yaml",
        "packs/example-suite/1.0/suite.yml",
    ]
    assert excluded == 1


def test_checked_in_public_tree_includes_templates_policy_json() -> None:
    ept = _load_exporter()
    cfg = ept.load_export_config(DEPLOY_LINUX / "public-tree.toml")
    selected, excluded = ept.select_paths(["templates/policy.json"], cfg)
    assert selected == ["templates/policy.json"]
    assert excluded == 0


@pytest.mark.parametrize(
    "archive_name",
    [
        "alpha-tool@1.2.0-linux-64.tar.zst",
        "sage@0.14.7-win-64.tar.zst",
        "demo@1.0.0.tar.gz",
        "pkg@2.1.0-linux-x86-64.tar.xz",
        "pkg@1.2.0-linux-64.tar.bz2",
        "pkg@0.5.0-win-64.zip",
        "pkg@1.0.0-linux-64.tgz",
        "pkg@v1.0.0-win-64.zip",
    ],
)
def test_scanner_ignores_versioned_package_archive_filenames(archive_name: str) -> None:
    ept = _load_exporter()
    payload = f'ARCHIVE = "{archive_name}"\n'.encode()
    hits = ept.scan_blob(
        "tests/test_pkg.py",
        payload,
        max_file_bytes=ept.DEFAULT_MAX_FILE_BYTES,
        author_pattern=None,
    )
    assert hits == []


@pytest.mark.parametrize(
    "email_text",
    [
        "alice" + "@company-real.org",
        "bob" + "@gmail.com",
        "a" + "@b.com",
        "alice" + "@163.com",
        "alice" + "@example-corp.zip",
        "alice" + "@163.zip",
        "alice" + "@1-mail.company.zip",
        "alice" + "@1.0-mail.company.zip",
        "alpha-tool@1.2.0-linux-64.tar.zst " + "alice" + "@company-real.org",
    ],
)
def test_scanner_still_catches_real_and_short_emails(email_text: str) -> None:
    ept = _load_exporter()
    payload = f'CONTACT = "{email_text}"\n'.encode()
    hits = ept.scan_blob(
        "src/contact.py",
        payload,
        max_file_bytes=ept.DEFAULT_MAX_FILE_BYTES,
        author_pattern=None,
    )
    assert [hit.rule for hit in hits] == ["personal_email"]


@pytest.mark.parametrize(
    "domain_prefix",
    [
        "1" + "-a" * 25 + ".com",
        "1.0" + "-a" * 25 + ".com",
    ],
)
def test_scanner_email_check_is_linear_on_repeated_hyphen_labels(domain_prefix: str) -> None:
    ept = _load_exporter()
    payload = ("CONTACT = 'a" + "@" + domain_prefix + "'\n").encode()
    start = time.monotonic()
    hits = ept.scan_blob(
        "src/contact.py",
        payload,
        max_file_bytes=ept.DEFAULT_MAX_FILE_BYTES,
        author_pattern=None,
    )
    elapsed = time.monotonic() - start
    assert [hit.rule for hit in hits] == ["personal_email"]
    assert elapsed < 0.2, f"email scan took {elapsed:.3f}s (expected < 0.2s)"
