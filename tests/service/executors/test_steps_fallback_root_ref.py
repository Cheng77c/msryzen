"""Red/unit tests for declarative steps ``fallback_root_ref`` parameter fallback."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from topdown_agent.service import roots
from topdown_agent.service.declarative import DeclarationError
from topdown_agent.service.executors import steps
from topdown_agent.service.models import ParamError
from topdown_agent.service.packs import loader as pack_loader
from topdown_agent.service.packs import schema as pack_schema
from topdown_agent.service.toolpacks import ToolpackError


def _synth_meta(
    tool_id: str,
    *,
    args: list[Any],
    params: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "id": tool_id,
        "label": f"Synth {tool_id}",
        "summary": "Synthetic pack for fallback_root_ref steps tests",
        "family": ["convert"],
        "binary": {"program": tool_id},
        "supported_input_extensions": [".dat"],
        "inputs": [{"role": "data", "type": "file", "extensions": [".dat"]}],
        "outputs": [{"pattern": "*.out", "type": "file", "required": True}],
        "params": params or [
            {
                "name": "archive_path",
                "type": "file",
                "default": {"root": "bundle", "path": "lib/app.jar"},
                "core": True,
            },
        ],
        "run": {
            "form": "steps",
            "kind": "steps",
            "steps": {
                "inputs": {"data": {"suffixes": [".dat"]}},
                "steps": [{"args": args}],
                "chain": "none",
            },
        },
    }


def _load_synth(tmp_path: Path, tool_id: str, meta_doc: dict[str, Any]) -> Any:
    suite_dir = tmp_path / "packs" / f"{tool_id}-suite" / "1.0.0"
    tool_dir = suite_dir / "tools" / tool_id
    tool_dir.mkdir(parents=True, exist_ok=True)
    suite_doc = {
        "pack_schema": 1,
        "id": f"{tool_id}-suite",
        "version": "1.0.0",
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {"linux-64": {"source": "link"}, "win-64": {"source": "link"}},
        "requires_types": ["_formats>=1"],
    }
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(suite_doc, sort_keys=False), encoding="utf-8")
    (tool_dir / "meta.yml").write_text(yaml.safe_dump(meta_doc, sort_keys=False), encoding="utf-8")
    return pack_loader.load_suite(suite_dir, origin="builtin", strict=True, platform="linux-64")[tool_id]


def test_fallback_root_ref_flag_and_positional_resolve_empty_none_and_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(roots, "configured_roots", lambda r=None: dict(r or {"bundle": "/opt/bundle"}))
    flag_meta = _synth_meta(
        "synth-root-flag",
        args=[
            "binary",
            {
                "flag": "-cp",
                "param": "archive_path",
                "fallback_root_ref": {"root": "bundle", "path": "lib/app.jar"},
            },
            "input:data",
        ],
    )
    pos_meta = _synth_meta(
        "synth-root-pos",
        args=[
            "binary",
            "const:-cp",
            {
                "param": "archive_path",
                "fallback_root_ref": {"root": "bundle", "path": "lib/app.jar"},
            },
            "input:data",
        ],
    )
    flag_spec = _load_synth(tmp_path, "synth-root-flag", flag_meta)
    pos_spec = _load_synth(tmp_path, "synth-root-pos", pos_meta)
    dat = tmp_path / "a.dat"
    dat.write_text("x\n", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()

    expected_fallback = str(Path("/opt/bundle") / "lib/app.jar")
    for spec in (flag_spec, pos_spec):
        assert spec.build_command({"binary_path": "java", "archive_path": "/custom/x.jar"}, (dat,), out) == [
            "java", "-cp", "/custom/x.jar", str(dat),
        ]
        for empty_params in (
            {"binary_path": "java", "archive_path": ""},
            {"binary_path": "java", "archive_path": "   "},
            {"binary_path": "java", "archive_path": None},
            {"binary_path": "java"},
        ):
            assert spec.build_command(empty_params, (dat,), out) == [
                "java", "-cp", expected_fallback, str(dat),
            ]


def test_fallback_root_ref_uses_live_roots_and_unconfigured_placeholder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Load pack while root is unconfigured so param_defs default captures UNCONFIGURED.
    monkeypatch.setattr(roots, "configured_roots", lambda r=None: dict(r or {}))
    meta = _synth_meta(
        "synth-root-live",
        args=[
            "binary",
            {
                "flag": "-cp",
                "param": "archive_path",
                "fallback_root_ref": {"root": "bundle", "path": "lib/app.jar"},
            },
            "input:data",
        ],
    )
    spec = _load_synth(tmp_path, "synth-root-live", meta)
    dat = tmp_path / "a.dat"
    dat.write_text("x\n", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()

    assert spec.build_command({"binary_path": "java", "archive_path": ""}, (dat,), out) == [
        "java", "-cp", roots.UNCONFIGURED, str(dat),
    ]
    # Reconfiguring roots after spec load must resolve live rather than returning stale UNCONFIGURED.
    monkeypatch.setattr(roots, "configured_roots", lambda r=None: dict(r or {"bundle": "/srv/tools"}))
    assert spec.build_command({"binary_path": "java"}, (dat,), out) == [
        "java", "-cp", str(Path("/srv/tools") / "lib/app.jar"), str(dat),
    ]


def test_fallback_root_ref_works_in_conditional_group_and_rejects_non_string(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(roots, "configured_roots", lambda r=None: dict(r or {"bundle": "/opt/bundle"}))
    meta = _synth_meta(
        "synth-root-cond",
        params=[
            {
                "name": "archive_path",
                "type": "file",
                "default": {"root": "bundle", "path": "lib/app.jar"},
                "core": True,
            },
            {"name": "enable_extra", "type": "bool", "default": False},
        ],
        args=[
            "binary",
            {
                "when": {"enable_extra": True},
                "args": [
                    {
                        "flag": "--lib",
                        "param": "archive_path",
                        "fallback_root_ref": {"root": "bundle", "path": "lib/app.jar"},
                    },
                ],
            },
            "input:data",
        ],
    )
    spec = _load_synth(tmp_path, "synth-root-cond", meta)
    dat = tmp_path / "a.dat"
    dat.write_text("x\n", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()

    assert spec.build_command({"binary_path": "bin", "enable_extra": False}, (dat,), out) == ["bin", str(dat)]
    assert spec.build_command(
        {"binary_path": "bin", "enable_extra": True, "archive_path": ""}, (dat,), out,
    ) == ["bin", "--lib", str(Path("/opt/bundle") / "lib/app.jar"), str(dat)]

    with pytest.raises(ParamError, match="archive_path must be a string path"):
        spec.build_command({"binary_path": "bin", "enable_extra": True, "archive_path": 42}, (dat,), out)


@pytest.mark.parametrize(
    "bad_piece",
    [
        {"param": "archive_path", "fallback_root_ref": {"root": "bundle"}},
        {"param": "archive_path", "fallback_root_ref": {"path": "lib/app.jar"}},
        {"param": "archive_path", "fallback_root_ref": {"root": "bundle", "path": "../escape.jar"}},
        {"param": "archive_path", "fallback_root_ref": {"root": "bundle", "path": "/abs/app.jar"}},
        {"param": "archive_path", "fallback_root_ref": {"root": "bundle", "path": "C:\\bad.jar"}},
        {"param": "archive_path", "fallback_root_ref": {"root": "../bad", "path": "lib/app.jar"}},
        {"param": "archive_path", "fallback_root_ref": {"root": "bad/root", "path": "lib/app.jar"}},
        {"param": "archive_path", "fallback_root_ref": {"root": "bundle\n", "path": "lib/app.jar"}},
        {"param": "archive_path", "fallback_root_ref": {"root": "undeclared_root", "path": "lib/app.jar"}},
        {"param": "undeclared_param", "fallback_root_ref": {"root": "bundle", "path": "lib/app.jar"}},
        {"param": "archive_path", "flag": "", "fallback_root_ref": {"root": "bundle", "path": "lib/app.jar"}},
        {"param": "archive_path", "extra_key": 1, "fallback_root_ref": {"root": "bundle", "path": "lib/app.jar"}},
        {"fallback_root_ref": {"root": "bundle", "path": "lib/app.jar"}},
    ],
)
def test_fallback_root_ref_rejects_invalid_declarations_at_load_time(bad_piece: Any) -> None:
    meta = _synth_meta("synth-root-bad", args=["binary", bad_piece, "input:data"])
    assert pack_schema.meta_problems(meta, origin="builtin"), f"expected rejection for {bad_piece!r}"


def test_fallback_root_ref_rejects_redundant_switch_and_duplicate_binding(tmp_path: Path) -> None:
    redundant = _synth_meta(
        "synth-root-dup-flag",
        args=[
            "binary",
            "const:-cp",
            {
                "flag": "-cp",
                "param": "archive_path",
                "fallback_root_ref": {"root": "bundle", "path": "lib/app.jar"},
            },
            "input:data",
        ],
    )
    with pytest.raises((DeclarationError, ToolpackError)):
        _load_synth(tmp_path, "synth-root-dup-flag", redundant)

    duplicate = _synth_meta(
        "synth-root-dup-bind",
        args=[
            "binary",
            {
                "flag": "-cp",
                "param": "archive_path",
                "fallback_root_ref": {"root": "bundle", "path": "lib/app.jar"},
            },
            {
                "flag": "-cp",
                "param": "archive_path",
                "fallback_root_ref": {"root": "bundle", "path": "lib/app.jar"},
            },
            "input:data",
        ],
    )
    with pytest.raises((DeclarationError, ToolpackError)):
        _load_synth(tmp_path, "synth-root-dup-bind", duplicate)


def test_fallback_root_ref_referenced_declarations_and_published_schema() -> None:
    adapter = {
        "inputs": {"data": {"suffixes": [".dat"]}},
        "steps": [
            {
                "args": [
                    "binary",
                    {
                        "flag": "-cp",
                        "param": "archive_path",
                        "fallback_root_ref": {"root": "bundle", "path": "lib/app.jar"},
                    },
                    "input:data",
                ],
            },
        ],
    }
    used_params, used_inputs = steps.referenced_declarations(adapter)
    assert "archive_path" in used_params
    assert "data" in used_inputs

    published = pack_schema.published_meta_json_schema()
    variants = published["$defs"]["steps_arg_item"]["oneOf"]
    assert any(
        isinstance(v, dict) and "fallback_root_ref" in (v.get("properties") or {})
        for v in variants
    )
    skill_schema = json.loads(
        (Path(__file__).resolve().parents[3] / "topdown_agent/skills/tool-integration/schema.json")
        .read_text(encoding="utf-8"),
    )
    skill_variants = skill_schema["meta"]["$defs"]["steps_arg_item"]["oneOf"]
    assert any(
        isinstance(v, dict) and "fallback_root_ref" in (v.get("properties") or {})
        for v in skill_variants
    )


def test_fallback_root_ref_requires_pack_declared_root_and_rejects_trailing_newline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Load-time validation fails closed on undeclared roots and trailing-newline root names."""
    monkeypatch.setattr(roots, "configured_roots", lambda r=None: dict(r or {"bundle": "/opt/bundle"}))

    # Pack with zero declared roots must reject fallback_root_ref even for a syntactically valid root name.
    no_roots_meta = _synth_meta(
        "synth-no-roots",
        params=[{"name": "archive_path", "type": "str", "default": "", "core": True}],
        args=[
            "binary",
            {"param": "archive_path", "fallback_root_ref": {"root": "bundle", "path": "lib/app.jar"}},
            "input:data",
        ],
    )
    problems = pack_schema.meta_problems(no_roots_meta, origin="builtin")
    assert any("undeclared root" in p for p in problems), problems

    # Roots declared via binary.under or requires.resources are accepted.
    under_meta = _synth_meta(
        "synth-root-under",
        params=[{"name": "archive_path", "type": "str", "default": "", "core": True}],
        args=[
            "binary",
            {"param": "archive_path", "fallback_root_ref": {"root": "bundle", "path": "lib/app.jar"}},
            "input:data",
        ],
    )
    under_meta["binary"] = {"under": {"root": "bundle", "path": "bin/tool"}}
    assert pack_schema.meta_problems(under_meta, origin="builtin") == []

    req_meta = _synth_meta(
        "synth-root-req",
        params=[{"name": "archive_path", "type": "str", "default": "", "core": True}],
        args=[
            "binary",
            {"param": "archive_path", "fallback_root_ref": {"root": "bundle", "path": "lib/app.jar"}},
            "input:data",
        ],
    )
    req_meta["requires"] = {"resources": [{"root": "bundle", "path": "lib/app.jar"}]}
    assert pack_schema.meta_problems(req_meta, origin="builtin") == []

    # Direct compile_piece also rejects trailing newline in root identifier.
    with pytest.raises(DeclarationError, match="valid root identifier"):
        steps.build_callbacks(
            None,
            "synth-nl",
            {
                "inputs": {"data": {"suffixes": [".dat"]}},
                "steps": [
                    {
                        "args": [
                            "binary",
                            {"param": "archive_path", "fallback_root_ref": {"root": "bundle\n", "path": "lib/app.jar"}},
                            "input:data",
                        ],
                    },
                ],
                "chain": "none",
            },
        )

    # Whitespace around an explicit non-blank value is stripped before emission.
    loaded = _load_synth(tmp_path, "synth-root-req", req_meta)
    dat = tmp_path / "a.dat"
    dat.write_text("x\n", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    assert loaded.build_command({"binary_path": "bin", "archive_path": "  /custom/x.jar  "}, (dat,), out) == [
        "bin", "/custom/x.jar", str(dat),
    ]
