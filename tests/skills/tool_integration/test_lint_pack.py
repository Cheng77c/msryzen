"""Unit tests for tool-integration lint_pack.py (L5S sections 2.5, 2.8, Attack A8)."""
from __future__ import annotations

import importlib.util
import json
import stat
import subprocess
import sys
from pathlib import Path

from tests.helpers.user_pack import write_user_pack
from topdown_agent.service import user_packs
from topdown_agent.service.packs import loader as pack_loader

SCRIPT = Path(__file__).resolve().parents[3] / "topdown_agent/skills/tool-integration/scripts/lint_pack.py"

PLATFORM_ERROR_CODES = {
    "PATH_OUT_OF_SCOPE",
    "DEMO_SETTINGS_READ_ONLY",
    "TOOLPACK_INVALID",
    "TOOLPACK_NAME_TAKEN",
    "TOOLPACK_IN_USE",
    "TOOLPACK_START_FAILED",
    "WRITES_BESIDE_INPUTS",
    "MODIFIES_INPUTS",
    "EXAMPLE_RUN_FAILED",
    "TRIAL_RUN_REQUIRED",
}


def _run(ws: Path, *args: str) -> tuple[int, dict]:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=ws,
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", "PYTHONPATH": ""},
    )
    return proc.returncode, json.loads(proc.stdout) if proc.stdout.strip() else {}


def _base_manifest(name: str = "demo-lint") -> dict:
    return {
        "id": name,
        "label": "Demo Lint",
        "summary": "Minimal tool pack",
        "family": ["bottom-up"],
        "binary": {"program": "/bin/true"},
        "supported_input_extensions": [".tsv"],
        "inputs": [{"role": "primary", "extensions": [".tsv"], "type": "file", "required": True}],
        "outputs": [{"pattern": "*.out", "type": "file"}],
        "params": [
            {"name": "threads", "type": "int", "default": 1, "core": True, "description": "Worker threads"},
        ],
        "run": {
            "kind": "argv",
            "argv": {
                "param_style": "gnu",
                "inputs": [{"role": "primary", "extensions": [".tsv"], "required": True}],
                "output": {"flag": "-o", "name": "{stem}.out"},
            },
        },
    }


def _steps_run(args: list[str]) -> dict:
    return {
        "kind": "steps",
        "steps": {
            "inputs": {"primary": {"suffixes": [".tsv"], "required": True}},
            "steps": [{"args": args}],
        },
    }


def _write_pack(ws: Path, name: str, data: dict, *, tool_files: dict[str, str] | None = None) -> Path:
    suite_dir = write_user_pack(
        ws / ".msryzen" / "toolpacks",
        name,
        "1.0",
        tools={name: data},
        tool_files={name: tool_files} if tool_files else None,
    )
    # A probe folder with unrelated text, so PROBE_FILES_NOT_FOUND stays out of these cases.
    probe = ws / ".msryzen" / "integrations" / name
    probe.mkdir(parents=True, exist_ok=True)
    (probe / "help.txt").write_text("usage: unrelated tool\n", encoding="utf-8")
    return suite_dir


def _locate_pack(spec):
    return (spec.default_binary, getattr(spec, "launcher", None))


def test_lint_missing_unreadable_legacy_and_schema_invalid(tmp_path: Path) -> None:
    rc, env = _run(tmp_path, str(tmp_path / "does-not-exist"))
    assert rc == 1 and env["error_code"] == "MANIFEST_NOT_FOUND"
    bad_pack = tmp_path / ".msryzen" / "toolpacks" / "broken-yaml" / "1.0"
    bad_pack.mkdir(parents=True)
    (bad_pack / "suite.yml").write_text("pack_schema: [unclosed\n", encoding="utf-8")
    rc2, env2 = _run(tmp_path, str(bad_pack))
    assert rc2 == 1 and env2["error_code"] == "MANIFEST_UNREADABLE"

    legacy = tmp_path / ".msryzen" / "toolpacks" / "legacy-demo"
    legacy.mkdir(parents=True)
    (legacy / "tool.yaml").write_text("schema_version: 2\nname: legacy-demo\n", encoding="utf-8")
    rc3, env3 = _run(tmp_path, str(legacy))
    assert rc3 == 1 and env3["error_code"] == "LEGACY_PACK_FORMAT"

    bad_schema = _base_manifest("bad-schema")
    bad_schema["params"][0]["type"] = "bogus_type"
    pack4 = _write_pack(tmp_path, "bad-schema", bad_schema)
    rc4, env4 = _run(tmp_path, str(pack4))
    assert rc4 == 1 and env4["error_code"] == "SCHEMA_INVALID"
    assert "params.0.type" in env4["field"]


def test_lint_clean_pack_has_zero_warnings(tmp_path: Path) -> None:
    pack = _write_pack(tmp_path, "demo-lint", _base_manifest())
    rc, env = _run(tmp_path, str(pack))
    assert rc == 0 and env["ok"], env
    assert env["data"]["warnings"] == []


def test_mode_switch_exposed_positive_and_negative(tmp_path: Path) -> None:
    data = _base_manifest("mode-switch")
    data["params"].append(
        {"name": "dry_run", "type": "bool", "default": False, "description": "Dry-run check only"}
    )
    pack = _write_pack(tmp_path, "mode-switch", data)
    rc, env = _run(tmp_path, str(pack))
    assert rc == 0 and [w["code"] for w in env["data"]["warnings"]] == ["MODE_SWITCH_EXPOSED"]
    spec = pack_loader.load_suite(pack, origin="workspace", strict=True)["mode-switch"]
    assert spec.name == "mode-switch"

    clean = _base_manifest("mode-clean")
    clean["params"].append(
        {"name": "strict_fdr", "type": "bool", "default": True, "description": "Filter PSMs below FDR"}
    )
    pack2 = _write_pack(tmp_path, "mode-clean", clean)
    rc2, env2 = _run(tmp_path, str(pack2))
    assert rc2 == 0 and env2["data"]["warnings"] == []


def test_result_setting_hardcoded_positive_and_negative(tmp_path: Path) -> None:
    data = _base_manifest("hardcoded-cfg")
    data["run"] = _steps_run(["binary", "pack:search.cfg", "input:primary", "opt:--threads=int:threads"])
    pack = _write_pack(tmp_path, "hardcoded-cfg", data, tool_files={"search.cfg": "fdr=0.01\n"})
    rc, env = _run(tmp_path, str(pack))
    assert rc == 0 and "RESULT_SETTING_HARDCODED" in [w["code"] for w in env["data"]["warnings"]]

    paramed = _base_manifest("param-cfg")
    paramed["params"].append(
        {"name": "config_file", "type": "str", "default": "pack:search.cfg", "description": "Override search config"}
    )
    paramed["run"] = _steps_run(["binary", "opt:--cfg=str:config_file", "input:primary", "opt:--threads=int:threads"])
    pack2 = _write_pack(tmp_path, "param-cfg", paramed, tool_files={"search.cfg": "fdr=0.01\n"})
    rc2, env2 = _run(tmp_path, str(pack2))
    assert rc2 == 0 and env2["data"]["warnings"] == []


def test_wrapper_flag_undefined_positive_and_negative(tmp_path: Path) -> None:
    wrapper_src = (
        "#!/usr/bin/env python3\nimport argparse\n"
        "ap = argparse.ArgumentParser()\nap.add_argument('--threads')\nap.parse_known_args()\n"
    )
    data = _base_manifest("wrap-bad")
    data["binary"] = {"program": "scripts/wrap.py"}
    data["params"].append({"name": "bogus", "type": "int", "default": 2, "description": "Bogus flag"})
    data["run"] = _steps_run(["binary", "input:primary", "opt:--threads=int:threads", "opt:--bogus=int:bogus"])
    pack_dir = _write_pack(tmp_path, "wrap-bad", data, tool_files={"scripts/wrap.py": wrapper_src})
    wrapper = pack_dir / "tools" / "wrap-bad" / "scripts" / "wrap.py"
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)
    rc, env = _run(tmp_path, str(pack_dir))
    assert rc == 0 and "WRAPPER_FLAG_UNDEFINED" in [w["code"] for w in env["data"]["warnings"]]

    ok_data = _base_manifest("wrap-ok")
    ok_data["binary"] = {"program": "scripts/wrap.py"}
    pack_ok = _write_pack(tmp_path, "wrap-ok", ok_data, tool_files={"scripts/wrap.py": wrapper_src})
    wrapper_ok = pack_ok / "tools" / "wrap-ok" / "scripts" / "wrap.py"
    wrapper_ok.chmod(wrapper_ok.stat().st_mode | stat.S_IXUSR)
    rc2, env2 = _run(tmp_path, str(pack_ok))
    assert rc2 == 0 and env2["data"]["warnings"] == []


def test_pack_too_large_positive_and_negative(tmp_path: Path) -> None:
    pack = _write_pack(tmp_path, "big-pack", _base_manifest("big-pack"))
    (pack / "weights.bin").write_bytes(b"0" * 2048)
    rc, env = _run(tmp_path, str(pack), "--max-mb", "0.001")
    assert rc == 0 and [w["code"] for w in env["data"]["warnings"]] == ["PACK_TOO_LARGE"]
    rc2, env2 = _run(tmp_path, str(pack))
    assert rc2 == 0 and env2["data"]["warnings"] == []


def test_attack_a8_lint_warnings_are_disjoint_from_platform_errors(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("lint_pack_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    expected_codes = {
        "MODE_SWITCH_EXPOSED",
        "RESULT_SETTING_HARDCODED",
        "WRAPPER_FLAG_UNDEFINED",
        "PACK_TOO_LARGE",
        "PROBE_FILES_NOT_FOUND",
    }
    assert set(mod.LINT_WARNING_CODES) == expected_codes
    assert mod.LINT_WARNING_CODES.isdisjoint(PLATFORM_ERROR_CODES)

    reg_root = tmp_path / "reg_root"
    reg_root.mkdir()
    cases: list[Path] = []

    m1 = _base_manifest("a8-mode")
    m1["params"].append({"name": "version_check", "type": "bool", "default": False, "description": "Show version"})
    cases.append(_write_pack(tmp_path, "a8-mode", m1))

    m2 = _base_manifest("a8-const")
    m2["run"] = _steps_run(["binary", "const:--fixed-cutoff=0.01", "input:primary", "opt:--threads=int:threads"])
    cases.append(_write_pack(tmp_path, "a8-const", m2))

    m3 = _base_manifest("a8-wrap")
    m3["binary"] = {"program": "scripts/w.py"}
    m3["params"].append({"name": "extra", "type": "int", "default": 1, "description": "Extra"})
    m3["run"] = _steps_run(["binary", "input:primary", "opt:--threads=int:threads", "opt:--extra=int:extra"])
    p3 = _write_pack(
        tmp_path,
        "a8-wrap",
        m3,
        tool_files={
            "scripts/w.py": (
                "#!/usr/bin/env python3\nimport argparse\n"
                "ap = argparse.ArgumentParser()\nap.add_argument('--threads')\nap.parse_known_args()\n"
            ),
        },
    )
    sc = p3 / "tools" / "a8-wrap" / "scripts" / "w.py"
    sc.chmod(sc.stat().st_mode | stat.S_IXUSR)
    cases.append(p3)

    p4 = _write_pack(tmp_path, "a8-size", _base_manifest("a8-size"))
    (p4 / "blob.bin").write_bytes(b"x" * 2048)
    cases.append(p4)

    seen_codes: set[str] = set()
    for pack_dir in cases:
        rc, env = _run(tmp_path, str(pack_dir), "--max-mb", "0.001")
        assert rc == 0 and env["ok"], env
        codes = [w["code"] for w in env["data"]["warnings"]]
        assert codes, f"expected lint warnings for {pack_dir.parent.name}"
        seen_codes.update(codes)
        assert set(codes).isdisjoint(PLATFORM_ERROR_CODES)
        # Every pack triggering a lint warning must still pass strict platform inspection.
        loaded = pack_loader.load_suite(pack_dir, origin="workspace", strict=True)
        assert pack_dir.parent.name in loaded
        insp = user_packs.inspect(str(pack_dir), _locate_pack, root=reg_root)
        assert insp.report["ok"] is True, insp.errors_en
        assert not insp.errors_en and not insp.warnings_en
    # PROBE_FILES_NOT_FOUND is exercised in test_probe_text_isolation.py; these packs all have a probe folder.
    assert seen_codes == expected_codes - {"PROBE_FILES_NOT_FOUND"}
