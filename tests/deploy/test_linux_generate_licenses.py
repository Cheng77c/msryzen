"""Tests for deploy/linux/generate_licenses.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

LINUX_DEPLOY_DIR = Path(__file__).resolve().parents[2] / "deploy" / "linux"
if str(LINUX_DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(LINUX_DEPLOY_DIR))

import generate_licenses as gl


def _make_fake_env(
    env_dir: Path,
    *,
    pip_pkgs: list[tuple[str, str, str, str | None]],
    conda_pkgs: list[tuple[str, str, str]],
) -> None:
    site = env_dir / "lib" / "python3.12" / "site-packages"
    for name, version, lic_header, license_text in pip_pkgs:
        dist = site / f"{name.replace('-', '_')}-{version}.dist-info"
        dist.mkdir(parents=True, exist_ok=True)
        (dist / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n{lic_header}\n",
            encoding="utf-8",
        )
        if license_text is not None:
            (dist / "LICENSE").write_text(license_text, encoding="utf-8")

    meta_dir = env_dir / "conda-meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    for name, version, lic in conda_pkgs:
        (meta_dir / f"{name}-{version}-0.json").write_text(
            json.dumps({"name": name, "version": version, "license": lic}),
            encoding="utf-8",
        )


def test_generate_license_bundle_collects_all_ecosystems(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "LICENSE").write_text("Apache License 2.0\n", encoding="utf-8")
    (repo / "NOTICE").write_text("MSRyzen Notice\n", encoding="utf-8")

    core_env = tmp_path / "core"
    _make_fake_env(
        core_env,
        pip_pkgs=[
            ("httpx", "0.28.1", "License-Expression: BSD-3-Clause", "BSD 3-Clause"),
            ("mystery", "0.1.0", "License: UNKNOWN", None),
        ],
        conda_pkgs=[
            ("python", "3.12.11", "PSF-2.0"),
            ("nodejs", "22.14.0", "MIT"),
            ("postgresql", "18.1", "PostgreSQL"),
            ("readline", "8.3", "GPL-3.0-only"),
        ],
    )

    viewer_env = tmp_path / "viewer-env"
    _make_fake_env(
        viewer_env,
        pip_pkgs=[("psycopg", "3.3.3", "License-Expression: LGPL-3.0-only", "LGPL 3.0")],
        conda_pkgs=[("python", "3.12.11", "PSF-2.0")],
    )

    node_pkg_dir = tmp_path / "node_modules" / "elkjs"
    node_pkg_dir.mkdir(parents=True)
    (node_pkg_dir / "LICENSE.md").write_text("Eclipse Public License 2.0\n", encoding="utf-8")
    node_json = tmp_path / "node-licenses.json"
    node_json.write_text(
        json.dumps(
            {
                "EPL-2.0": [
                    {
                        "name": "elkjs",
                        "versions": ["0.11.1"],
                        "paths": [str(node_pkg_dir)],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "licenses"
    manifest = gl.generate_license_bundle(
        repo_root=repo,
        core_env=core_env,
        viewer_env=viewer_env,
        out_dir=out_dir,
        node_licenses_json=node_json,
    )

    assert (out_dir / "LICENSE").read_text(encoding="utf-8") == "Apache License 2.0\n"
    assert (out_dir / "NOTICE").read_text(encoding="utf-8") == "MSRyzen Notice\n"
    assert (out_dir / "runtime" / "python-License.txt").read_text(encoding="utf-8").startswith("Python 3.12.11")
    assert (out_dir / "runtime" / "nodejs-License.txt").read_text(encoding="utf-8").startswith("Node.js 22.14.0")
    assert (out_dir / "runtime" / "postgresql-License.txt").read_text(encoding="utf-8").startswith("PostgreSQL 18.1")
    assert (out_dir / "python-core" / "httpx" / "LICENSE").is_file()
    assert (out_dir / "python-viewer" / "psycopg" / "LICENSE").is_file()
    assert (out_dir / "node" / "elkjs" / "LICENSE.md").is_file()

    notices_text = (out_dir / "THIRD-PARTY-NOTICES.txt").read_text(encoding="utf-8")
    assert "httpx 0.28.1 | BSD-3-Clause" in notices_text
    assert "psycopg 3.3.3 | LGPL-3.0-only" in notices_text
    assert "elkjs 0.11.1 | EPL-2.0" in notices_text

    flagged_names = {item["name"] for item in manifest["flagged"]}
    assert flagged_names == {"mystery", "readline", "psycopg", "elkjs"}
    assert manifest["counts"] == {
        "python_core": 2,
        "python_viewer": 1,
        "conda_core": 4,
        "conda_viewer": 1,
        "node_chatui": 1,
    }


def test_inner_build_passes_pnpm_store_dir_to_licenses_list() -> None:
    script = (LINUX_DEPLOY_DIR / "inner-build.sh").read_text(encoding="utf-8")
    license_lines = [line for line in script.splitlines() if "licenses list" in line]
    assert len(license_lines) == 1
    assert '--config.store-dir="$PNPM_STORE_DIR"' in license_lines[0]


def test_generate_license_bundle_requires_root_license_and_notice(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    core_env = tmp_path / "core"
    viewer_env = tmp_path / "viewer-env"
    _make_fake_env(core_env, pip_pkgs=[], conda_pkgs=[])
    _make_fake_env(viewer_env, pip_pkgs=[], conda_pkgs=[])

    with pytest.raises(FileNotFoundError, match="LICENSE"):
        gl.generate_license_bundle(
            repo_root=repo,
            core_env=core_env,
            viewer_env=viewer_env,
            out_dir=tmp_path / "out",
        )


def test_generate_license_bundle_includes_unimod_bundled_data_and_full_dsl(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "LICENSE").write_text("Apache License 2.0\n", encoding="utf-8")
    (repo / "NOTICE").write_text("MSRyzen Notice\n", encoding="utf-8")

    core_env = tmp_path / "core"
    viewer_env = tmp_path / "viewer-env"
    _make_fake_env(core_env, pip_pkgs=[], conda_pkgs=[("python", "3.12.11", "PSF-2.0")])
    _make_fake_env(viewer_env, pip_pkgs=[], conda_pkgs=[])

    out_dir = tmp_path / "licenses"
    manifest = gl.generate_license_bundle(
        repo_root=repo,
        core_env=core_env,
        viewer_env=viewer_env,
        out_dir=out_dir,
    )

    notices_text = (out_dir / "THIRD-PARTY-NOTICES.txt").read_text(encoding="utf-8")
    assert "Bundled data:" in notices_text
    assert "Copyright (C) 2002-2006 Unimod" in notices_text
    assert "https://www.unimod.org/dsl.txt" in notices_text
    assert "DESIGN SCIENCE LICENSE" in notices_text
    assert "0. PREAMBLE." in notices_text
    assert "3. COPYING AND DISTRIBUTION." in notices_text
    assert "7. NO WARRANTY." in notices_text
    assert "END OF TERMS AND CONDITIONS" in notices_text

    dsl_file = out_dir / "bundled-data" / "unimod-DSL.txt"
    assert dsl_file.is_file()
    dsl_content = dsl_file.read_text(encoding="utf-8")
    assert gl.DESIGN_SCIENCE_LICENSE_TEXT in dsl_content
    assert manifest["bundled_data"][0]["license"] == "Design Science License (DSL)"
    assert manifest["bundled_data"][0]["source_url"] == "https://www.unimod.org/dsl.txt"


def test_bundled_data_section_detects_missing_dsl_text(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "LICENSE").write_text("Apache License 2.0\n", encoding="utf-8")
    (repo / "NOTICE").write_text("MSRyzen Notice\n", encoding="utf-8")
    core_env = tmp_path / "core"
    viewer_env = tmp_path / "viewer-env"
    _make_fake_env(core_env, pip_pkgs=[], conda_pkgs=[])
    _make_fake_env(viewer_env, pip_pkgs=[], conda_pkgs=[])

    monkeypatch.setattr(gl, "DESIGN_SCIENCE_LICENSE_TEXT", "")
    with pytest.raises(ValueError, match="Design Science License"):
        gl.generate_license_bundle(
            repo_root=repo,
            core_env=core_env,
            viewer_env=viewer_env,
            out_dir=tmp_path / "licenses",
        )
