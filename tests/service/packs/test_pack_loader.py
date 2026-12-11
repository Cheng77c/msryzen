"""Tests for the tool-pack schema, loader, direct builder, and gates."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from topdown_agent.service.toolpacks import ToolpackError

REPO = Path(__file__).resolve().parents[3]


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _suite_doc(
    suite_id: str = "demo-suite",
    version: str = "1.0.0",
    *,
    platforms: dict[str, Any] | None = None,
    pack_schema: Any = 1,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "pack_schema": pack_schema,
        "id": suite_id,
        "version": version,
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": platforms if platforms is not None else {
            "linux-64": {"source": "fetch", "url": "https://example.invalid/demo-linux.tar.gz"},
            "win-64": {"source": "fetch", "url": "https://example.invalid/demo-win.zip"},
        },
        "requires_types": ["_formats>=1"],
    }
    if extra:
        doc.update(extra)
    return doc


def _meta_doc(tool_id: str = "demo-tool", *, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "id": tool_id,
        "label": "Demo Tool",
        "summary": "Minimal tool for pack loader tests",
        "family": ["top-down", "convert"],
        "binary": {"program": "demo-bin"},
        "supported_input_extensions": [".mzML"],
        "inputs": [{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
        "outputs": [{"pattern": "out.tsv", "type": "file", "required": True}],
        "params": [
            {
                "name": "threads",
                "type": "int",
                "default": 1,
                "core": True,
                "min": 1,
                "description": "Worker threads",
            },
        ],
        "run": {
            "form": "command",
            "kind": "argv",
            "argv": {
                "param_style": "gnu",
                "inputs": [{"role": "spectra", "extensions": [".mzML"]}],
                "output": {"name": "out.tsv"},
            },
        },
    }
    if extra:
        doc.update(extra)
    return doc


def _write_pack(
    packs_root: Path,
    suite: dict[str, Any],
    tools: dict[str, dict[str, Any]],
    *,
    hooks: dict[str, str] | None = None,
) -> Path:
    suite_dir = packs_root / str(suite["id"]) / str(suite["version"])
    suite_dir.mkdir(parents=True, exist_ok=True)
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(suite, sort_keys=False), encoding="utf-8")
    for tid, meta in tools.items():
        tdir = suite_dir / "tools" / tid
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "meta.yml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
        if hooks and tid in hooks:
            (tdir / "hooks.py").write_text(hooks[tid], encoding="utf-8")
    return suite_dir


def _full_v1_suite() -> dict[str, Any]:
    return _suite_doc(
        extra={
            "panel": "top-down",
            "requires_app": ">=0.9.0",
            "unsupported": {"linux-aarch64": "upstream provides x86_64 binaries only"},
            "runtime": ["java>=21"],
            "probe": {
                "files": ["demo-bin", "demo-bin.exe"],
                "uninstall_names": ["Demo Suite"],
                "version": {"cmd": ["demo-bin", "--version"], "regex": r"demo ([\d.]+)"},
                "reported_as": {"0.9.9": "1.0.0"},
            },
            "acquire": {
                "file": "demo-1.0.0.zip",
                "sha256": "0" * 64,
                "url": "https://example.invalid/download",
                "instructions": "Download and import.",
            },
        },
    )


def _full_v1_meta() -> dict[str, Any]:
    return _meta_doc(
        extra={
            "inputs": [
                {"role": "spectra", "type": "mzml", "extensions": [".mzML"], "where": {"merged": False}},
            ],
            "graph_requires": [{"ancestor_capability": "spectra_producer", "message": "Needs spectra"}],
            "params": [
                {
                    "name": "decoy", "type": "bool", "default": False, "core": True,
                    "flag": "--decoy", "description": "Enable decoy search",
                },
                {
                    "name": "cutoff_type", "type": "enum", "core": True, "enum_values": ["EVALUE", "FDR"],
                    "default_when": {"decoy": True, "value": "FDR"}, "description": "Cutoff mode",
                },
                {"name": "extra_cmdline", "type": "str", "default": "", "description": "Passthrough"},
            ],
            "extra": {
                "allowed": True, "check": "help", "protected": ["decoy", "cutoff_type"],
                "param": "extra_cmdline", "style": "argv",
            },
            "resources": {
                "threads": {"param": "threads", "min": 1},
                "memory": {"min_mb": 2048},
                "jvm_heap": {
                    "base_mb": 2048,
                    "terms": [{"source": "input_mb", "role": "database", "per_unit_mb": 4.0}],
                    "env": "MSRYZEN_HEAP_MB",
                },
                "progress": {"tty": True, "patterns": [{"regex": r"progress (?P<percent>\d+)%"}]},
                "staging": {"copy_reason": "writes_beside_inputs"},
                "dotnet": {"invariant_globalization": True},
            },
            "exit": {
                "accept_nonzero_if_outputs": True, "exit_code_is_hash": False,
                "failure_sources": ["err/*.txt"], "log_noise": [r"^WARN: harmless"],
            },
            "dag": {
                "fanout": {"auto_inputs": True, "with_upstream": True},
                "reuse": {"completed_runs": True, "blocked_by_params": ["extra_cmdline"]},
                "multi_parent": "optional",
            },
            "checks": [{"id": "custom.log_check", "file": "checks/log.yml"}],
            "platform_overrides": {"win-64": {"quoting": "cmd", "path_style": "windows"}},
            "modifications": {"params": ["decoy"], "evidence": "none"},
        },
    )


def test_pack_loader_preserves_all_v1_schema_fields_on_toolspec_pack(tmp_path: Path) -> None:
    """All suite/meta fields validate and attach verbatim to ToolSpec.pack without breaking legacy build."""
    from topdown_agent.service import packs

    suite, meta = _full_v1_suite(), _full_v1_meta()
    _write_pack(tmp_path, suite, {"demo-tool": meta})
    spec = packs.load_builtin(tmp_path, platform="linux-64")["demo-tool"]

    assert spec.pack is not None
    assert spec.pack.suite_id == "demo-suite"
    assert spec.pack.suite_version == "1.0.0"
    assert spec.pack.pack_rev == 1
    assert spec.pack.pack_schema == 1
    assert spec.pack.pack_key == "demo-suite@1.0.0+r1"
    assert spec.pack.meta["graph_requires"] == meta["graph_requires"]
    assert spec.pack.meta["platform_overrides"] == meta["platform_overrides"]
    assert spec.pack.meta["checks"] == meta["checks"]
    assert spec.pack.meta["resources"]["jvm_heap"] == meta["resources"]["jvm_heap"]
    assert spec.pack.meta["run"]["form"] == "command"
    assert spec.pack.meta["inputs"][0]["where"] == {"merged": False}
    assert spec.pack.meta["params"][1]["default_when"] == {"decoy": True, "value": "FDR"}
    assert spec.tty_output is True
    assert spec.accept_nonzero_exit_if_output_valid is True
    assert spec.invariant_globalization is True
    assert spec.auto_fanout_inputs is True
    assert spec.copy_reason == "writes_beside_inputs"


def test_duplicate_tool_across_suites_fails_closed(tmp_path: Path) -> None:
    """Attack 1: the same tool name across two suites must fail loading."""
    from topdown_agent.service import packs

    packs_root = tmp_path / "packs"
    _write_pack(packs_root, _suite_doc("dup-suite-a", "1.0.0"), {"dup-tool": _meta_doc("dup-tool")})
    _write_pack(packs_root, _suite_doc("dup-suite-b", "1.0.0"), {"dup-tool": _meta_doc("dup-tool")})

    with pytest.raises(ToolpackError, match="dup-tool"):
        packs.load_builtin(packs_root, platform="linux-64")


@pytest.mark.parametrize(
    ("suite_mut", "meta_mut", "match"),
    [
        ({"pack_schema": 2}, {}, "pack_schema"),
        ({"pack_schema": "1"}, {}, "pack_schema"),
        ({"unexpected_suite_key": True}, {}, "unexpected_suite_key"),
        ({}, {"unexpected_meta_key": 123}, "unexpected_meta_key"),
        ({}, {"exit": {"bogus_exit_key": True}}, "bogus_exit_key"),
        ({}, {"resources": {"bogus_res": 1}}, "bogus_res"),
        ({}, {"run": {"form": "unknown-form", "kind": "argv", "argv": {}}}, "unknown-form"),
    ],
)
def test_unknown_pack_schema_or_unknown_keys_rejected(
    tmp_path: Path,
    suite_mut: dict[str, Any],
    meta_mut: dict[str, Any],
    match: str,
) -> None:
    """Attack 2: unknown pack_schema generation or unknown keys fail closed."""
    from topdown_agent.service import packs

    suite = _suite_doc(extra=suite_mut)
    meta = _meta_doc(extra=meta_mut)
    _write_pack(tmp_path, suite, {"demo-tool": meta})

    with pytest.raises(ToolpackError, match=match):
        packs.load_builtin(tmp_path, platform="linux-64")


@pytest.mark.parametrize("origin", ["user", "workspace"])
def test_non_builtin_pack_with_hooks_py_is_rejected(tmp_path: Path, origin: str) -> None:
    """Attack 3: user and workspace packs containing hooks.py are always refused."""
    from topdown_agent.service import packs

    suite_dir = _write_pack(
        tmp_path,
        _suite_doc("ext-suite", "1.0.0"),
        {"ext-tool": _meta_doc("ext-tool")},
        hooks={"ext-tool": "def validate_inputs(inputs, params):\n    return None\n"},
    )
    with pytest.raises(ToolpackError, match=r"hooks\.py"):
        packs.load_suite(suite_dir, origin=origin, strict=True, platform="linux-64", packs_root=tmp_path)


@pytest.mark.parametrize("origin", ["user", "workspace"])
def test_non_builtin_pack_with_symlinked_hooks_py_is_rejected(tmp_path: Path, origin: str) -> None:
    """Attack 3: even a broken symlink named hooks.py in a non-builtin pack is refused."""
    from topdown_agent.service import packs

    suite_dir = _write_pack(
        tmp_path,
        _suite_doc("sym-suite", "1.0.0"),
        {"sym-tool": _meta_doc("sym-tool")},
    )
    (suite_dir / "tools" / "sym-tool" / "hooks.py").symlink_to(tmp_path / "nonexistent.py")
    with pytest.raises(ToolpackError, match=r"hooks\.py"):
        packs.load_suite(suite_dir, origin=origin, strict=True, platform="linux-64", packs_root=tmp_path)


def test_linux_only_pack_not_registered_on_windows_host(tmp_path: Path) -> None:
    """Attack 4: a suite declaring only linux-64 is omitted when host platform is win-64."""
    from topdown_agent.service import packs

    _write_pack(
        tmp_path,
        _suite_doc("linux-only", "1.0.0", platforms={"linux-64": {"source": "link"}}),
        {"linux-tool": _meta_doc("linux-tool")},
    )
    _write_pack(
        tmp_path,
        _suite_doc(
            "dual-plat",
            "2.0.0",
            platforms={"linux-64": {"source": "link"}, "win-64": {"source": "link"}},
        ),
        {"dual-tool": _meta_doc("dual-tool")},
    )
    win_specs = packs.load_builtin(tmp_path, platform="win-64")
    linux_specs = packs.load_builtin(tmp_path, platform="linux-64")

    assert "linux-tool" not in win_specs
    assert "dual-tool" in win_specs
    assert set(linux_specs) == {"linux-tool", "dual-tool"}


def test_gate_scripts_enumerate_packs_and_skip_suite_dirs(tmp_path: Path) -> None:
    """Attack 5: both tool-name gates pick up tools in packs/ and scan packs/_formats/ only."""
    mentions = _load_module("test_p2a_mentions", REPO / "ci" / "check_tool_name_mentions.py")
    literals = _load_module("test_p2a_literals", REPO / "ci" / "check_tool_name_literals.py")

    _write_pack(
        tmp_path / "packs",
        _suite_doc("alpha-suite", "1.0.0"),
        {
            "alpha-tool": _meta_doc(
                "alpha-tool",
                extra={"binary": {"program": "alpha-bin"}, "viewer": {"recipe_aliases": ["alpha-alias"]}},
            ),
        },
    )
    pkg = tmp_path / "topdown_agent"
    for top in ("service", "runtime", "templates", "agent"):
        (pkg / top).mkdir(parents=True, exist_ok=True)
    (pkg / "service" / "bad.py").write_text('def f(t):\n    return t == "alpha-tool"\n', encoding="utf-8")
    (tmp_path / "packs" / "_formats").mkdir(parents=True, exist_ok=True)
    (tmp_path / "packs" / "_formats" / "types.yaml").write_text("note: alpha-alias\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], check=True)

    assert {"alpha-tool", "alpha-bin", "alpha-alias"} <= mentions.tool_names(tmp_path)
    assert "alpha-tool" in literals.tool_names(tmp_path)

    found_mentions = mentions.count(tmp_path)
    assert found_mentions.get("packs/_formats/types.yaml") == 1
    assert found_mentions.get("topdown_agent/service/bad.py") == 1
    assert not any(k.startswith("packs/alpha-suite/") for k in found_mentions)

    _found_lit, over = literals.check(tmp_path)
    assert over == ["topdown_agent/service/bad.py: 1 tool-name uses, baseline allows 0"]


def test_builtin_packs_register_identical_tool_set_on_linux_and_windows() -> None:
    """Linux and Windows hosts register the same builtin pack tool set."""
    from topdown_agent.service import packs

    linux_names = set(packs.load_builtin(platform="linux-64"))
    win_names = set(packs.load_builtin(platform="win-64"))
    assert linux_names == win_names


@pytest.mark.parametrize(
    ("family", "match"),
    [
        (["unknown-head"], r"family\.0.*unknown-head"),
        (["top-down", "bogus-sub"], r"family\.1.*bogus-sub"),
    ],
)
def test_unknown_family_key_in_meta_rejected_with_field_path(
    tmp_path: Path,
    family: list[str],
    match: str,
) -> None:
    """meta.yml referencing an unknown family vocabulary key fails loading with field path."""
    from topdown_agent.service import packs

    _write_pack(
        tmp_path,
        _suite_doc("fam-suite", "1.0.0"),
        {"fam-tool": _meta_doc("fam-tool", extra={"family": family})},
    )
    with pytest.raises(ToolpackError, match=match):
        packs.load_builtin(tmp_path, platform="linux-64")


def test_families_vocabulary_schema_and_loader_reject_invalid_files(tmp_path: Path) -> None:
    """families.yml schema rejects bad versions, duplicate keys, and missing files."""
    from topdown_agent.service import packs

    missing = tmp_path / "missing_families.yml"
    with pytest.raises(ToolpackError, match="missing families.yml"):
        packs.load_families(missing)

    dup_path = tmp_path / "dup_families.yml"
    dup_path.write_text(
        yaml.safe_dump({
            "schema_version": 1,
            "families": [
                {"key": "top-down", "label_zh": "top-down", "order": 1},
                {"key": "top-down", "label_zh": "dup", "order": 2},
            ],
        }),
        encoding="utf-8",
    )
    with pytest.raises(ToolpackError, match=r"families\.1\.key.*duplicate"):
        packs.load_families(dup_path)

    bad_ver = packs.families_problems({"schema_version": 2, "families": []})
    assert any("schema_version" in msg for msg in bad_ver)


def test_companion_executables_schema_validates_suite_entries(tmp_path: Path) -> None:
    """suite.yml companion_executables accepts unique non-empty names and rejects duplicates/empties."""
    from topdown_agent.service import packs

    ok_suite = _suite_doc("comp-suite", "1.0.0", extra={"companion_executables": ["helper-a", "helper-b"]})
    assert packs.suite_problems(ok_suite) == []

    dup_suite = _suite_doc("comp-suite", "1.0.0", extra={"companion_executables": ["helper-a", "helper-a"]})
    assert packs.suite_problems(dup_suite)

    empty_suite = _suite_doc("comp-suite", "1.0.0", extra={"companion_executables": [""]})
    assert packs.suite_problems(empty_suite)


def test_loader_reads_pack_root_families_vocabulary_when_present(tmp_path: Path) -> None:
    """load_builtin validates meta.yml family against <packs_root>/_formats/families.yml when present."""
    from topdown_agent.service import packs

    fmt_dir = tmp_path / "_formats"
    fmt_dir.mkdir(parents=True)
    (fmt_dir / "families.yml").write_text(
        yaml.safe_dump({
            "schema_version": 1,
            "families": [{"key": "custom-only", "label_zh": "自定义", "order": 1}],
        }),
        encoding="utf-8",
    )
    _write_pack(
        tmp_path,
        _suite_doc("custom-suite", "1.0.0"),
        {"custom-tool": _meta_doc("custom-tool", extra={"family": ["custom-only"]})},
    )
    loaded = packs.load_builtin(tmp_path, platform="linux-64")
    assert "custom-tool" in loaded

    _write_pack(
        tmp_path,
        _suite_doc("other-suite", "1.0.0"),
        {"other-tool": _meta_doc("other-tool", extra={"family": ["top-down"]})},
    )
    with pytest.raises(ToolpackError, match=r"family\.0.*top-down"):
        packs.load_builtin(tmp_path, platform="linux-64")


def test_user_pack_suggests_next_resolves_builtin_tools_consistently(tmp_path: Path) -> None:
    """User/workspace packs with suggests_next naming builtin tools pass draft check, scan, and load."""
    from tests.helpers.user_pack import write_user_pack
    from topdown_agent.service import toolpacks
    from topdown_agent.service.packs import user_scan

    packs_root = tmp_path / "user_packs"
    suite_dir = write_user_pack(
        packs_root,
        "suggest-suite",
        "1.0.0",
        tools={"suggest-tool": {"suggests_next": ["toppic", "percolator"]}},
    )
    errors, overflow = toolpacks.validate_draft_pack(suite_dir)
    assert (errors, overflow) == ((), 0)

    loaded_scan, invalid, _invalid_roots = user_scan.scan_packs_root(packs_root, origin="user")
    assert invalid == {}
    assert "suggest-tool" in loaded_scan
    assert loaded_scan["suggest-tool"].suggests_next == ("toppic", "percolator")

    loaded_direct = toolpacks.load_user_pack(packs_root, "suggest-tool")
    assert loaded_direct is not None and loaded_direct.suggests_next == ("toppic", "percolator")


def test_malformed_sibling_suite_in_user_root_does_not_break_valid_user_pack(tmp_path: Path) -> None:
    """An invalid sibling suite.yml under a user root must not prevent loading unrelated valid user packs."""
    from tests.helpers.user_pack import write_user_pack
    from topdown_agent.service import toolpacks
    from topdown_agent.service.packs import user_scan

    packs_root = tmp_path / "user_packs"
    good_suite = write_user_pack(packs_root, "good-suite", "1.0.0", tools={"good-tool": {}})
    bad_suite = packs_root / "broken-suite" / "1.0.0"
    bad_suite.mkdir(parents=True)
    (bad_suite / "suite.yml").write_text("pack_schema: [unclosed\n", encoding="utf-8")

    loaded = user_scan.load_unreviewed_suite(good_suite, root=packs_root, origin="user", strict=True)
    assert "good-tool" in loaded
    assert toolpacks.load_user_pack(packs_root, "good-tool") is not None


def test_symlinked_sibling_in_user_root_is_never_followed_when_loading_user_pack(tmp_path: Path) -> None:
    """Loading a user pack must not follow or YAML-parse symlinks sitting beside it in the user root."""
    from tests.helpers.user_pack import write_user_pack
    from topdown_agent.service.packs import user_scan

    outside = tmp_path / "outside_target" / "1.0.0"
    outside.mkdir(parents=True)
    (outside / "suite.yml").write_text("not: [valid: yaml\n", encoding="utf-8")

    packs_root = tmp_path / "user_packs"
    good_suite = write_user_pack(packs_root, "clean-suite", "1.0.0", tools={"clean-tool": {}})
    (packs_root / "evil-link").symlink_to(outside.parent)

    loaded = user_scan.load_unreviewed_suite(good_suite, root=packs_root, origin="user", strict=True)
    assert "clean-tool" in loaded


@pytest.mark.parametrize(
    "hybrid_run",
    [
        {
            "form": "wrapper",
            "kind": "argv",
            "script": "scripts/nonexistent.py",
            "mount_roots": [{"root": "r1"}],
            "argv": {
                "param_style": "gnu",
                "inputs": [{"role": "spectra", "extensions": [".mzML"], "required": True}],
                "output": {"name": "{stem}.out"},
            },
        },
        {
            "form": "wrapper",
            "kind": "steps",
            "script": "scripts/nonexistent.py",
            "steps": {"steps": [{"args": ["binary", "input:spectra"]}]},
        },
    ],
    ids=["wrapper_plus_argv", "wrapper_plus_steps"],
)
def test_wrapper_form_mixed_with_kind_is_rejected_fail_closed(
    tmp_path: Path,
    hybrid_run: dict[str, Any],
) -> None:
    """D11: run.form='wrapper' cannot coexist with run.kind='argv'|'steps' to bypass wrapper checks."""
    from topdown_agent.service import packs

    meta = _meta_doc("hybrid-tool", extra={"run": hybrid_run})
    problems = packs.meta_problems(meta, origin="user")
    assert any("kind" in p and "wrapper" in p for p in problems), problems

    suite_dir = _write_pack(tmp_path, _suite_doc("hybrid-suite", "1.0.0"), {"hybrid-tool": meta})
    with pytest.raises(ToolpackError, match="wrapper"):
        packs.load_suite(suite_dir, origin="user", strict=True, platform="linux-64")


@pytest.mark.parametrize(
    ("bad_run", "match"),
    [
        (
            {
                "kind": "argv",
                "script": "scripts/run.py",
                "argv": {"param_style": "gnu", "inputs": [{"role": "spectra", "extensions": [".mzML"]}]},
            },
            "script",
        ),
        (
            {
                "kind": "argv",
                "interpreter": "python",
                "argv": {"param_style": "gnu", "inputs": [{"role": "spectra", "extensions": [".mzML"]}]},
            },
            "interpreter",
        ),
        (
            {
                "kind": "steps",
                "args": ["--flag"],
                "steps": {"steps": [{"args": ["binary"]}]},
            },
            "args",
        ),
        (
            {
                "form": "command",
                "kind": "steps",
                "steps": {"steps": [{"args": ["binary"]}]},
            },
            "form",
        ),
        (
            {
                "form": "steps",
                "kind": "argv",
                "argv": {"param_style": "gnu", "inputs": [{"role": "spectra", "extensions": [".mzML"]}]},
            },
            "form",
        ),
    ],
    ids=["argv_script", "argv_interpreter", "steps_args", "command_plus_steps", "steps_plus_argv"],
)
def test_non_wrapper_wrapper_keys_and_conflicting_form_kind_rejected(
    tmp_path: Path,
    bad_run: dict[str, Any],
    match: str,
) -> None:
    """D11: non-wrapper runs reject script/interpreter/args and conflicting form vs kind."""
    from topdown_agent.service import packs

    meta = _meta_doc("bad-run-tool", extra={"run": bad_run})
    problems = packs.meta_problems(meta, origin="user")
    assert any(match in p for p in problems), problems

    suite_dir = _write_pack(tmp_path, _suite_doc("bad-run-suite", "1.0.0"), {"bad-run-tool": meta})
    with pytest.raises(ToolpackError, match=match):
        packs.load_suite(suite_dir, origin="user", strict=True, platform="linux-64")
