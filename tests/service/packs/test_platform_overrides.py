"""Tests for meta.yml platform_overrides schema validation, merge semantics, and host parity."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from topdown_agent import platform_layer
from topdown_agent.service import pack_check, packs
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.toolpacks import ToolpackError


def _suite_doc(
    suite_id: str = "demo-suite",
    version: str = "1.0.0",
    *,
    platforms: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "pack_schema": 1,
        "id": suite_id,
        "version": version,
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": platforms if platforms is not None else {
            "linux-64": {"source": "link"},
            "win-64": {"source": "link"},
        },
        "requires_types": ["_formats>=1"],
    }


def _meta_doc(tool_id: str = "demo-tool", *, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "id": tool_id,
        "label": "Demo Tool",
        "summary": "Synthetic tool for platform_overrides tests",
        "family": ["top-down", "convert"],
        "binary": {"program": "demo-bin", "launcher": "wine"},
        "supported_input_extensions": [".mzML"],
        "inputs": [{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
        "outputs": [{"pattern": "out.tsv", "type": "file", "required": True}],
        "params": [
            {"name": "threads", "type": "int", "default": 4, "core": True, "min": 1, "description": "Threads"},
            {"name": "verbose", "type": "bool", "default": True, "core": True, "description": "Verbose"},
            {"name": "tags", "type": "str_list", "default": ["a", "b"], "description": "Tags"},
        ],
        "run": {
            "form": "command",
            "kind": "argv",
            "argv": {
                "param_style": "gnu",
                "inputs": [{"role": "spectra", "extensions": [".mzML"]}],
                "output": {"name": "out.tsv", "flag": "-o"},
            },
        },
        "resources": {
            "threads": {"param": "threads", "min": 1},
            "wine": {"path_limit": 250, "display": True},
            "dotnet": {"invariant_globalization": True, "version": [6, 8]},
            "progress": {
                "tty": True,
                "patterns": [{"regex": r"step (?P<current>\d+)/(?P<total>\d+)"}],
            },
        },
        "exit": {
            "accept_nonzero_if_outputs": True,
            "exit_code_is_hash": True,
            "log_noise": [r"^WINE_NOISE", r"^MONO_NOISE"],
            "known_failures": [{"pattern": r"wine-oom", "note": "Wine OOM"}],
        },
    }
    if extra:
        doc.update(extra)
    return doc


def _write_pack(packs_root: Path, suite: dict[str, Any], tools: dict[str, dict[str, Any]]) -> Path:
    suite_dir = packs_root / str(suite["id"]) / str(suite["version"])
    suite_dir.mkdir(parents=True, exist_ok=True)
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(suite, sort_keys=False), encoding="utf-8")
    for tid, meta in tools.items():
        tdir = suite_dir / "tools" / tid
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "meta.yml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    return suite_dir


def _comparable_spec(spec: Any) -> dict[str, Any]:
    skip = {"pack", "build_command"}
    return {f.name: getattr(spec, f.name) for f in dataclasses.fields(spec) if f.name not in skip}


def test_existing_migrated_packs_identical_on_linux_and_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Migrated builtin packs without platform_overrides register identically on Linux and Windows hosts."""
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", False)
    assert packs.host_platform() == "linux-64"
    linux_specs = packs.load_builtin()

    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    assert packs.host_platform() == "win-64"
    win_specs = packs.load_builtin()

    assert set(linux_specs) == set(win_specs)
    assert {"toppic", "topfd", "sage"} <= set(linux_specs)
    for name in ("toppic", "topfd", "sage"):
        assert _comparable_spec(linux_specs[name]) == _comparable_spec(win_specs[name])
        assert linux_specs[name].pack is not None and win_specs[name].pack is not None
        assert dict(linux_specs[name].pack.meta) == dict(win_specs[name].pack.meta)


def test_scalar_override_and_null_clear_per_platform(tmp_path: Path) -> None:
    """Scalars override base values; null clears optional keys like binary.launcher and resources.wine."""
    meta = _meta_doc(
        extra={
            "platform_overrides": {
                "win-64": {
                    "binary": {"program": "demo-bin.exe", "launcher": None},
                    "resources": {"wine": None, "dotnet": None},
                    "exit": {"accept_nonzero_if_outputs": False, "exit_code_is_hash": False},
                },
            },
        },
    )
    _write_pack(tmp_path, _suite_doc(), {"demo-tool": meta})

    linux_spec = packs.load_builtin(tmp_path, platform="linux-64")["demo-tool"]
    win_spec = packs.load_builtin(tmp_path, platform="win-64")["demo-tool"]

    assert linux_spec.default_binary == "demo-bin"
    assert linux_spec.launcher == "wine"
    assert linux_spec.wine == {"path_limit": 250, "display": True}
    assert linux_spec.invariant_globalization is True
    assert linux_spec.accept_nonzero_exit_if_output_valid is True
    assert linux_spec.exit_code_is_hash is True

    assert win_spec.default_binary == "demo-bin.exe"
    assert win_spec.launcher is None
    assert win_spec.wine is None
    assert win_spec.invariant_globalization is False
    assert win_spec.accept_nonzero_exit_if_output_valid is False
    assert win_spec.exit_code_is_hash is False
    assert win_spec.pack is not None
    assert "wine" not in win_spec.pack.meta["resources"]
    assert "launcher" not in win_spec.pack.meta["binary"]
    assert win_spec.pack.meta["platform_overrides"] == meta["platform_overrides"]


def test_mapping_deep_merges_one_level_and_replaces_deeper_or_lists(tmp_path: Path) -> None:
    """Mappings merge one level by key; lists and depth-2 mappings replace as a whole."""
    meta = _meta_doc(
        extra={
            "binary": {"under": {"root": "demo_root", "path": "bin/demo"}, "launcher": "wine"},
            "platform_overrides": {
                "win-64": {
                    "binary": {"under": {"path": "bin/demo.exe"}},
                    "resources": {
                        "wine": {"path_limit": 259},
                        "threads": {"min": 2},
                        "progress": {"tty": False},
                    },
                    "run": {
                        "argv": {
                            "param_style": "equals",
                            # Depth-2 mapping inside run.argv replaces whole (drops flag: -o).
                            "output": {"name": "win_out.tsv"},
                        },
                    },
                    "exit": {
                        "log_noise": [r"^WIN_ONLY"],
                        "known_failures": [{"pattern": r"win-err", "note": "Win err"}],
                    },
                },
            },
        },
    )
    _write_pack(tmp_path, _suite_doc(), {"demo-tool": meta})

    win_spec = packs.load_builtin(tmp_path, platform="win-64")["demo-tool"]
    assert win_spec.binary_under == ("demo_root", "bin/demo.exe")
    assert win_spec.launcher == "wine"
    assert win_spec.wine == {"path_limit": 259, "display": True}
    assert win_spec.tty_output is False
    assert win_spec.progress_patterns == (r"step (?P<current>\d+)/(?P<total>\d+)",)
    assert win_spec.log_noise == (r"^WIN_ONLY",)
    assert len(win_spec.known_failures) == 1 and win_spec.known_failures[0].pattern == r"win-err"
    assert win_spec.pack is not None
    assert win_spec.pack.meta["resources"]["threads"] == {"param": "threads", "min": 2}
    assert win_spec.pack.meta["run"]["argv"]["output"] == {"name": "win_out.tsv"}

    spectra = tmp_path / "sample.mzML"
    spectra.write_text("<mzML/>", encoding="utf-8")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    argv = win_spec.build_command({"binary_path": "demo.exe", "threads": 2}, (spectra,), out_dir)
    # Output flag was replaced (positional win_out.tsv, no "-o"), param_style is equals (-threads=2).
    assert "-o" not in argv
    assert str(out_dir / "win_out.tsv") in argv
    assert "-threads=2" in argv


def test_params_default_override_applies_and_validates_types(tmp_path: Path) -> None:
    """params overrides update defaults by param name without changing param types or constraints."""
    meta = _meta_doc(
        extra={
            "platform_overrides": {
                "win-64": {
                    "params": {
                        "threads": 2,
                        "verbose": False,
                        "tags": ["win"],
                    },
                },
            },
        },
    )
    _write_pack(tmp_path, _suite_doc(), {"demo-tool": meta})

    linux_spec = packs.load_builtin(tmp_path, platform="linux-64")["demo-tool"]
    win_spec = packs.load_builtin(tmp_path, platform="win-64")["demo-tool"]

    assert linux_spec.param_defs["threads"].default == 4
    assert linux_spec.param_defs["verbose"].default is True
    assert linux_spec.param_defs["tags"].default == ("a", "b")

    assert win_spec.param_defs["threads"].default == 2
    assert win_spec.param_defs["threads"].type == "int"
    assert win_spec.param_defs["threads"].min_value == 1
    assert win_spec.param_defs["verbose"].default is False
    assert win_spec.param_defs["tags"].default == ("win",)


def test_params_default_override_rejects_invalid_type_or_range(tmp_path: Path) -> None:
    """Overriding a param default with a wrong type or out-of-range value fails on load."""
    bad_type = _meta_doc(extra={"platform_overrides": {"win-64": {"params": {"threads": "two"}}}})
    _write_pack(tmp_path / "bad_type", _suite_doc(), {"demo-tool": bad_type})
    with pytest.raises(ToolpackError, match="threads"):
        packs.load_builtin(tmp_path / "bad_type", platform="win-64")

    bad_range = _meta_doc(extra={"platform_overrides": {"win-64": {"params": {"threads": 0}}}})
    _write_pack(tmp_path / "bad_range", _suite_doc(), {"demo-tool": bad_range})
    with pytest.raises(ToolpackError, match="threads"):
        packs.load_builtin(tmp_path / "bad_range", platform="win-64")


@pytest.mark.parametrize(
    ("override_doc", "base_drop", "load_platform", "match"),
    [
        # Forbidden identity / contract keys.
        ({"win-64": {"id": "other-tool"}}, (), "win-64", "id"),
        ({"win-64": {"version": "9.9.9"}}, (), "win-64", "version"),
        ({"win-64": {"inputs": [{"role": "spectra", "type": "raw", "extensions": [".raw"]}]}}, (), "win-64", "inputs"),
        ({"win-64": {"outputs": [{"pattern": "out.tsv", "type": "mzml", "required": True}]}}, (), "win-64", "outputs"),
        # Unknown platform key.
        ({"darwin-arm64": {"binary": {"program": "x"}}}, (), "linux-64", "darwin-arm64"),
        # Schema-invalid typo keys inside allowed sections.
        ({"win-64": {"binary": {"progam": "x.exe"}}}, (), "win-64", "progam"),
        ({"win-64": {"resources": {"wien": {"path_limit": 250}}}}, (), "win-64", "wien"),
        ({"win-64": {"exit": {"bogus_flag": True}}}, (), "win-64", "bogus_flag"),
        ({"win-64": {"run": {"argvs": ["x"]}}}, (), "win-64", "argvs"),
        # Attempting to override param schema/type instead of default.
        ({"win-64": {"params": {"threads": {"type": "str"}}}}, (), "win-64", "params"),
        # Section absent from base declaration (rejected to catch typos/drift).
        ({"win-64": {"resources": {"wine": None}}}, ("resources",), "win-64", "resources"),
        ({"win-64": {"exit": {"exit_code_is_hash": False}}}, ("exit",), "win-64", "exit"),
        # Key inside section absent from base declaration (even when loading on the other platform).
        ({"win-64": {"resources": {"staging": {"modifies_inputs": True}}}}, (), "linux-64", "staging"),
        ({"win-64": {"run": {"argv": {"param_flags": {"threads": "-t"}}}}}, (), "linux-64", "param_flags"),
        ({"win-64": {"params": {"threds": 2}}}, (), "linux-64", "threds"),
        # Container type mismatch between base and override.
        ({"win-64": {"resources": {"threads": 2}}}, (), "win-64", "threads"),
        # Builtin absolute binary path smuggled via override.
        ({"win-64": {"binary": {"program": r"C:\tools\demo.exe"}}}, (), "linux-64", "absolute"),
    ],
)
def test_invalid_or_unknown_platform_overrides_rejected(
    tmp_path: Path,
    override_doc: dict[str, Any],
    base_drop: tuple[str, ...],
    load_platform: str,
    match: str,
) -> None:
    """Forbidden keys, typos, missing base keys, and type mismatches fail closed on load."""
    meta = _meta_doc(extra={"platform_overrides": override_doc})
    for key in base_drop:
        meta.pop(key, None)
    _write_pack(tmp_path, _suite_doc(), {"demo-tool": meta})

    with pytest.raises(ToolpackError, match=match):
        packs.load_builtin(tmp_path, platform=load_platform)


def test_config_file_executor_uses_platform_overrides(tmp_path: Path) -> None:
    """config_file executor renders platform-overridden config filename, binary, and param defaults."""
    meta = _meta_doc(
        tool_id="cfg-tool",
        extra={
            "binary": {"program": "cfg-tool"},
            "params": [
                {"name": "threads", "type": "int", "default": 8, "core": True, "min": 1, "description": "Threads"},
            ],
            "run": {
                "form": "config",
                "kind": "argv",
                "argv": {
                    "param_style": "gnu",
                    "inputs": [{"role": "spectra", "extensions": [".mzML"], "config_only": True}],
                    "output": {"name": "out.tsv"},
                },
                "config": {
                    "format": "json",
                    "filename": "linux_cfg.json",
                    "fields": [
                        {"key": "spectra", "from": "input:spectra"},
                        {"key": "threads", "from": "param:threads"},
                    ],
                },
            },
            "platform_overrides": {
                "win-64": {
                    "binary": {"program": "cfg-tool.exe"},
                    "run": {"config": {"filename": "win_cfg.json"}},
                    "params": {"threads": 2},
                },
            },
        },
    )
    meta.pop("resources")
    meta.pop("exit")
    _write_pack(tmp_path, _suite_doc("cfg-suite"), {"cfg-tool": meta})

    spectra = tmp_path / "run1.mzML"
    spectra.write_text("<mzML/>", encoding="utf-8")

    for plat, exp_bin, exp_cfg, exp_threads in (
        ("linux-64", "cfg-tool", "linux_cfg.json", 8),
        ("win-64", "cfg-tool.exe", "win_cfg.json", 2),
    ):
        spec = packs.load_builtin(tmp_path, platform=plat)["cfg-tool"]
        out_dir = tmp_path / f"out-{plat}"
        out_dir.mkdir()
        params = {"binary_path": spec.default_binary, "threads": spec.param_defs["threads"].default}
        argv = spec.build_command(params, (spectra,), out_dir)
        assert argv == [exp_bin, str(out_dir / exp_cfg)]
        rendered = json.loads((out_dir / exp_cfg).read_text(encoding="utf-8"))
        assert rendered == {"spectra": str(spectra), "threads": exp_threads}


def _msconvert_pack_meta() -> dict[str, Any]:
    return {
        "id": "msconvert",
        "label": "msconvert",
        "summary": "Convert vendor raw formats to mzML",
        "family": ["convert"],
        "binary": {"under": {"root": "proteowizard", "path": "msconvert.exe"}, "launcher": "wine"},
        "supported_input_extensions": [".raw"],
        "inputs": [{"role": "spectra", "type": "raw", "extensions": [".raw"], "multiple": True}],
        "outputs": [{"pattern": "*.mzML", "type": "mzml", "required": True}],
        "params": [
            {"name": "verbose", "type": "bool", "default": True, "core": True, "description": "Verbose logging"},
            {
                "name": "filter",
                "type": "str",
                "default": "peakPicking true 1-",
                "core": True,
                "description": "Spectrum list filter",
            },
        ],
        "resources": {
            "wine": {"path_limit": 250, "display": True},
            "progress": {
                "tty": True,
                "patterns": [{"regex": r"writing spectra:\s+(?P<current>\d+)/(?P<total>\d+)"}],
            },
        },
        "run": {
            "form": "steps",
            "kind": "steps",
            "steps": {
                "inputs": {"spectra": {"suffixes": [".raw"], "required": True}},
                "steps": [
                    {
                        "args": [
                            "const:wine", "binary", "inputs:spectra",
                            "const:--mzML", "const:-o", "output_dir",
                            "switch:-v=verbose", "const:--64", "const:-z",
                            "flag:--filter=str:filter",
                        ],
                    },
                ],
                "chain": "none",
            },
        },
        "platform_overrides": {
            "win-64": {
                "binary": {"launcher": None},
                "resources": {"wine": None, "progress": {"tty": False}},
                "run": {
                    "steps": {
                        "steps": [
                            {
                                "args": [
                                    "binary", "inputs:spectra",
                                    "const:--mzML", "const:-o", "output_dir",
                                    "switch:-v=verbose", "const:--64", "const:-z",
                                    "flag:--filter=str:filter",
                                ],
                            },
                        ],
                    },
                },
            },
        },
    }


def test_msconvert_wine_vs_windows_equivalence_with_platform_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Declarative msconvert pack using platform_overrides matches real msconvert argv on Linux and Windows."""
    real_spec = TOOL_SPECS["msconvert"]
    _write_pack(tmp_path, _suite_doc("pwiz-suite", real_spec.version), {"msconvert": _msconvert_pack_meta()})

    raw_file = tmp_path / "sample.raw"
    raw_file.write_bytes(b"RAW\x00fixture")
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    base_real_params: dict[str, Any] = {
        "binary_path": real_spec.default_binary,
        "output_format": "mzML",
        "precision": 64,
        "zlib": True,
        "verbose": True,
        "filters": ["peakPicking true 1-"],
    }

    # Linux host (host_platform() -> linux-64): Wine launcher active.
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", False)
    linux_launcher = pack_check.effective_launcher(None, real_spec.launcher)
    assert linux_launcher == "wine"
    real_linux_argv = real_spec.build_command(
        {**base_real_params, "launcher_path": linux_launcher}, (raw_file,), out_dir,
    )
    pack_linux = packs.load_builtin(tmp_path)["msconvert"]
    assert pack_linux.launcher == "wine"
    assert pack_linux.wine == {"path_limit": 250, "display": True}
    assert pack_linux.tty_output is True
    assert pack_linux.progress_patterns == real_spec.progress_patterns
    assert pack_linux.build_command(
        {"binary_path": real_spec.default_binary, "launcher_path": linux_launcher}, (raw_file,), out_dir,
    ) == real_linux_argv

    # Windows host (host_platform() -> win-64): native .exe, no Wine launcher or Wine constraints.
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    win_launcher = pack_check.effective_launcher(None, real_spec.launcher)
    assert win_launcher is None
    real_win_argv = real_spec.build_command(
        {**base_real_params, "launcher_path": win_launcher}, (raw_file,), out_dir,
    )
    pack_win = packs.load_builtin(tmp_path)["msconvert"]
    assert pack_win.launcher is None
    assert pack_win.wine is None
    assert pack_win.tty_output is False
    assert pack_win.progress_patterns == real_spec.progress_patterns
    assert pack_win.build_command(
        {"binary_path": real_spec.default_binary, "launcher_path": win_launcher}, (raw_file,), out_dir,
    ) == real_win_argv
