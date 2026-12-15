"""Tests for the tool-free Windows bundle packaging and offline pack integration."""
from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import tomllib
from pathlib import Path

from ci import check_tool_name_mentions as mentions
from deploy.packer.planner import load_preinstall_entries, plan_packs
from topdown_agent.service.service import ToolService

REPO = Path(__file__).resolve().parents[2]
BUILD_SCRIPT = REPO / "deploy" / "windows" / "bundle" / "build-bundle.sh"
BUNDLE_TOOL = REPO / "deploy" / "windows" / "bundle" / "bundle_tool.py"
VCRT_BUNDLE = REPO / "deploy" / "windows" / "bundle" / "vcrt_bundle.py"
NATIVE_TS = REPO / "desktop" / "src" / "main" / "runtime" / "native.ts"
WIN_README = REPO / "deploy" / "windows" / "README.md"
BUILDLIB = REPO / "deploy" / "windows" / "vm" / "buildlib.py"
BUILD_AT_COMMIT = REPO / "deploy" / "windows" / "vm" / "build-at-commit.sh"
PREINSTALL_YML = REPO / "packs" / "_release" / "preinstall.yml"


def _load_bundle_tool():
    spec = importlib.util.spec_from_file_location("bundle_tool_p6b", BUNDLE_TOOL)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_native_ts_and_windows_bundle_scripts_contain_no_tool_names() -> None:
    """Platform packaging scripts, VM build helpers, and native.ts must contain zero registered tool names."""
    rx = mentions.pattern(mentions.tool_names(REPO))
    targets = (NATIVE_TS, BUILD_SCRIPT, BUNDLE_TOOL, VCRT_BUNDLE, WIN_README, BUILDLIB, BUILD_AT_COMMIT)
    offenders: dict[str, list[str]] = {}
    for path in targets:
        hits = sorted({m.lower() for m in rx.findall(path.read_text(encoding="utf-8"))})
        if hits:
            offenders[path.relative_to(REPO).as_posix()] = hits
    assert offenders == {}, f"Unexpected tool-name mentions found: {offenders}"


def test_build_bundle_uses_cross_platform_packer_for_offline_packs() -> None:
    """build-bundle.sh uses deploy.packer for packs-offline/ and drops the legacy tools stage."""
    script = BUILD_SCRIPT.read_text(encoding="utf-8")
    all_stages = re.search(r'^ALL="([^"]+)"', script, re.M)
    assert all_stages is not None
    stages = all_stages.group(1).split()
    assert "packs" in stages
    assert "tools" not in stages
    assert "python3 -m deploy.packer --platform win-64" in script
    assert '--out "$B/packs-offline"' in script
    assert 'tool-config "$B"' in script
    assert "packs_stage()" in script
    assert "tools_stage()" not in script


def test_bundle_tool_drops_legacy_tool_constants_and_commands() -> None:
    """bundle_tool.py removes per-tool tables and tool-bundling commands."""
    bt = _load_bundle_tool()
    removed = (
        "BUNDLED_TOOLS",
        "BUNDLED_LIBS",
        "JAR_TOOLS",
        "TOOL_LAUNCHERS",
        "TOOL_PARAMS",
        "ENV",
        "prune_tools",
        "check_tools",
        "jar_check",
        "split_check",
        "install_timsdata",
        "check_timsdata",
        "diann_extract",
        "easypqp_env",
        "zip_member",
    )
    still_present = [name for name in removed if hasattr(bt, name)]
    assert still_present == [], f"Legacy tool helpers still present: {still_present}"


def test_tool_config_writes_tool_free_deployment_toml(tmp_path: Path) -> None:
    """tool-config emits [process], [process.limits], and shared runtimes without any [tools.*]."""
    bt = _load_bundle_tool()
    root = tmp_path / "bundle"
    (root / "app").mkdir(parents=True)
    (root / "jre" / "bin").mkdir(parents=True)
    (root / "jre" / "bin" / "java.exe").write_bytes(b"MZ")
    (root / "dotnet6").mkdir(parents=True)
    (root / "dotnet6" / "dotnet.exe").write_bytes(b"MZ")

    bt.tool_config(str(root))
    win_toml = root / "app" / "tool_service.windows.toml"
    parsed = tomllib.loads(win_toml.read_text(encoding="utf-8"))
    repo_cfg = tomllib.loads((REPO / "tool_service.toml").read_text(encoding="utf-8"))

    assert "tools" not in parsed
    assert "bundled" not in parsed.get("supply", {})
    assert parsed["process"]["limits"] == repo_cfg["process"]["limits"]
    assert parsed["supply"]["java"] == "../jre/bin/java.exe"
    assert parsed["supply"]["dotnet"] == "../dotnet6/dotnet.exe"

    cfg = ToolService.from_config_file(win_toml).config
    assert cfg.binaries == {}
    assert cfg.tool_limits == {}
    assert cfg.bundled_tools is None
    assert cfg.limits_default == repo_cfg["process"]["limits"]
    assert set(cfg.runtimes) == {"java", "dotnet"}


def test_packs_meta_and_manifest_omit_legacy_tools_map(tmp_path: Path, monkeypatch) -> None:
    """packs-meta summarizes manifest-win-64.json and manifest omits legacy bundle.json['tools']."""
    bt = _load_bundle_tool()
    root = tmp_path / "bundle"
    packs_dir = root / "packs-offline"
    packs_dir.mkdir(parents=True)
    (packs_dir / "manifest-win-64.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "platform": "win-64",
                "packages": [
                    {
                        "id": "demo-pack",
                        "version": "1.0.0",
                        "pack_key": "demo-pack@1.0.0+r1",
                        "status": "packaged",
                        "filename": "demo-pack@1.0.0-win-64.tar.zst",
                        "sha256": "a" * 64,
                    },
                ],
                "skipped": [],
            },
        ),
        encoding="utf-8",
    )
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    bt.packs_meta(str(packs_dir), str(meta_dir / "packs.json"))
    monkeypatch.setattr(bt.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": "abc123\n"})())
    bt.manifest(str(root), str(meta_dir), "9.9.9")

    bj = json.loads((root / "bundle.json").read_text(encoding="utf-8"))
    assert "tools" not in bj
    assert bj["components"]["packs_offline"]["dir"] == "packs-offline"
    assert bj["components"]["packs_offline"]["platform"] == "win-64"
    assert len(bj["components"]["packs_offline"]["packages"]) == 1
    assert bj["components"]["packs_offline"]["packages"][0]["pack_key"] == "demo-pack@1.0.0+r1"
    assert bj["components"]["packs_offline"]["preinstall_override"] is None

    bt.packs_meta(str(packs_dir), str(meta_dir / "packs.json"), "custom-pack@2.0.0")
    bt.manifest(str(root), str(meta_dir), "9.9.9")
    bj = json.loads((root / "bundle.json").read_text(encoding="utf-8"))
    assert bj["components"]["packs_offline"]["preinstall_override"] == "custom-pack@2.0.0"


def test_win64_preinstall_pack_plan_has_verified_source_metadata() -> None:
    """The Windows preinstalled pack plan resolves cleanly via deploy.packer."""
    win_packs = load_preinstall_entries("win-64", packs_dir=REPO / "packs")
    assert win_packs == ("toppic-suite@1.8.1", "sage@0.14.7")

    plan = plan_packs("win-64", packs_dir=REPO / "packs", only=win_packs)
    by_id = {item.suite_id: item for item in plan.packages}
    assert set(by_id) == {"toppic-suite", "sage"}
    sage = by_id["sage"]
    assert sage.platform == "win-64"
    assert sage.backend == "fetch"
    assert sage.fetch is not None
    assert sage.fetch.url.startswith("https://")
    assert len(sage.fetch.sha256) == 64
    manual = by_id["toppic-suite"].manual
    assert by_id["toppic-suite"].backend == "manual"
    assert manual is not None and manual.file and len(manual.sha256 or "") == 64
    assert manual.keep, "the manual Windows pack must declare what it keeps"


def test_preinstall_manifest_is_read_only_by_deploy_packer() -> None:
    """build-bundle.sh selects packs through deploy.packer --preinstall and verifies the output against it."""
    bt = _load_bundle_tool()
    readers = ("validate_preinstall_manifest", "read_preinstall_packs", "preinstall_cmd")
    duplicates = [n for n in readers if hasattr(bt, n)]
    assert duplicates == [], f"bundle_tool.py must not re-implement the preinstall.yml reader: {duplicates}"
    script = BUILD_SCRIPT.read_text(encoding="utf-8")
    assert 'bundle_tool.py" preinstall' not in script
    assert '--packs-dir "$REPO/packs" "${sel[@]}" "${manual[@]}" --execute --out "$B/packs-offline"' in script
    assert "local manual=(--require-manual)" in script
    assert 'manual+=(--manual-archives "$MANUAL_ARCHIVES")' in script
    absolutized = 'MANUAL_ARCHIVES=$(cd -- "$MANUAL_ARCHIVES" >/dev/null'
    assert absolutized in script, "MANUAL_ARCHIVES must be made absolute before use"
    failure = script.split("offline pack build failed")[-1].split("\n", 1)[0]
    assert "MANUAL_ARCHIVES" not in failure, "the generic failure message must not blame MANUAL_ARCHIVES"
    assert 'grep -Eq "manual archive|user-supplied archive"' in script
    assert 'cd -- "$MANUAL_ARCHIVES" >/dev/null && pwd' in script
    vm = (REPO / "deploy/windows/vm/build-at-commit.sh").read_text(encoding="utf-8")
    build_call = 'cd "$SRC" && PYTHONHASHSEED'
    assert vm.index('MANUAL_ARCHIVES=$(cd -- "$MANUAL_ARCHIVES" >/dev/null && pwd)') < vm.index(build_call)
    assert '--packs-dir "$REPO/packs" "${sel[@]}" --verify "$B/packs-offline"' in script


def _packs_selection_harness(tmp_path: Path) -> Path:
    script = BUILD_SCRIPT.read_text(encoding="utf-8")
    fn = re.search(r"^packs_selection\(\) \{\n.*?^\}\n", script, re.M | re.S)
    assert fn is not None, "packs_selection() helper missing in build-bundle.sh"
    harness = tmp_path / "run.sh"
    harness.write_text(
        "set -euo pipefail\n"
        'note() { printf "NOTE: %s\\n" "$*"; }\n'
        'die() { printf "DIE: %s\\n" "$*" >&2; exit 1; }\n'
        + fn.group(0)
        + "packs_selection\n",
        encoding="utf-8",
    )
    return harness


def test_build_bundle_selects_preinstall_by_default_and_echoes_dev_override(tmp_path: Path) -> None:
    """packs_selection() passes --preinstall by default; a dev-flagged PREINSTALL_PACKS becomes an echoed --only."""
    harness = _packs_selection_harness(tmp_path)
    default_run = subprocess.run(["bash", str(harness)], capture_output=True, text=True, check=True)
    assert default_run.stdout.split() == ["--preinstall"]

    override_run = subprocess.run(
        ["bash", str(harness)],
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": "/usr/bin:/bin", "PREINSTALL_PACKS": "custom-pack@2.0.0", "PREINSTALL_PACKS_DEV": "1"},
    )
    assert override_run.stdout.split() == ["--only", "custom-pack@2.0.0"]
    assert "PREINSTALL_PACKS override" in override_run.stderr
    assert "custom-pack@2.0.0" in override_run.stderr


def test_build_bundle_refuses_preinstall_override_without_dev_flag(tmp_path: Path) -> None:
    """A release build must match preinstall.yml: PREINSTALL_PACKS alone stops the build."""
    harness = _packs_selection_harness(tmp_path)
    run = subprocess.run(
        ["bash", str(harness)],
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": "/usr/bin:/bin", "PREINSTALL_PACKS": "custom-pack@2.0.0"},
    )
    assert run.returncode != 0
    assert run.stdout == ""
    assert "PREINSTALL_PACKS_DEV=1" in run.stderr


def test_build_bundle_records_preinstall_override_in_bundle_json() -> None:
    """packs_stage hands the override (empty for release builds) to packs-meta for bundle.json."""
    script = BUILD_SCRIPT.read_text(encoding="utf-8")
    assert 'packs-meta "$B/packs-offline" "$META/packs.json" "${PREINSTALL_PACKS:-}"' in script


def test_build_bundle_verifies_shared_vcrt_dir_against_pinned_hashes() -> None:
    """build-bundle.sh verifies vcrt/ hashes in vcrt, check, manifest, and ship stages."""
    script = BUILD_SCRIPT.read_text(encoding="utf-8")
    assert 'vcrt-check "$B" "$HERE/vcrt-redist.sha256"' in script
    assert 'vcrt/ ' in script
    assert r'\"shared_dir\": \"vcrt\"' in script
