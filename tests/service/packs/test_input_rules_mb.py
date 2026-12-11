"""Unit tests for MB declarative param-path and slot-param rules (B5, B6, B7, B8)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.service.packs.test_input_rules import load_synth, unwrap_body
from topdown_agent.service import checks, input_rules
from topdown_agent.service.models import InputError, ParamError
from topdown_agent.service.toolpacks import ToolpackError

# ── B5: as: param:* slots aligned with path_params & error_type ──────────────


def test_b5_param_slot_defers_to_path_params_when_and_workspace_resolution(tmp_path: Path) -> None:
    """When path_params owns a param-backed slot, its when/workspace rules gate both existence and checks."""
    spec = load_synth(
        tmp_path / "pack-b5-ws",
        tool_id="demo-b5-ws",
        inputs=[
            {"role": "spectra", "type": "mzml", "extensions": [".mzML"], "exists": "none"},
            {
                "role": "annotation",
                "type": "annotation_tsv",
                "extensions": [],
                "as": "param:annotation_file",
                "checks": [
                    {
                        "id": "head.contains_any",
                        "markers": ["126"],
                        "message": "annotation '{name}' missing channel marker",
                    },
                ],
            },
        ],
        params=[
            {"name": "perform_isoquant", "type": "bool", "default": False, "core": True},
            {"name": "annotation_file", "type": "str", "default": "", "core": True},
        ],
        extra={
            "input_rules": {
                "path_params": [
                    {
                        "param": "annotation_file",
                        "mode": "file",
                        "base": "workspace",
                        "when": {"perform_isoquant": True},
                        "error_type": "input",
                        "message": "annotation_file does not exist: {path}",
                    },
                ],
            },
        },
    )
    ws = tmp_path / "ws"
    (ws / "ann").mkdir(parents=True)
    ok_ann = ws / "ann" / "ok.txt"
    ok_ann.write_text("126 control\n", encoding="utf-8")
    bad_ann = ws / "ann" / "bad.txt"
    bad_ann.write_text("999 empty\n", encoding="utf-8")
    mz = tmp_path / "run.mzML"

    # When perform_isoquant is False, path_params is inactive and must not fail via param slot fallback.
    checks.validate_inputs(spec, (mz,), {"perform_isoquant": False, "annotation_file": "ann/gone.txt"})

    # When active with a relative path, workspace resolution feeds both existence and slot content checks.
    checks.validate_inputs(
        spec,
        (mz,),
        {"perform_isoquant": True, "annotation_file": "ann/ok.txt", "_workspace_root": str(ws)},
    )

    with pytest.raises(InputError) as exc_missing:
        checks.validate_inputs(
            spec,
            (mz,),
            {"perform_isoquant": True, "annotation_file": "ann/gone.txt", "_workspace_root": str(ws)},
        )
    assert unwrap_body(str(exc_missing.value), "demo-b5-ws") == (
        f"annotation_file does not exist: {ws / 'ann' / 'gone.txt'}"
    )

    with pytest.raises(InputError) as exc_bad_content:
        checks.validate_inputs(
            spec,
            (mz,),
            {"perform_isoquant": True, "annotation_file": "ann/bad.txt", "_workspace_root": str(ws)},
        )
    assert unwrap_body(str(exc_bad_content.value), "demo-b5-ws") == "annotation 'bad.txt' missing channel marker"


def _b5_order_spec(tmp_path: Path, order: str) -> Any:
    slug = order.replace("_", "-")
    return load_synth(
        tmp_path / f"pack-b5-{slug}",
        tool_id=f"demo-b5-{slug}",
        inputs=[
            {"role": "spectra", "type": "mzml", "extensions": [".mzML"], "exists": "none"},
            {
                "role": "database",
                "type": "fasta",
                "extensions": [],
                "as": "param:database_path",
                "checks": [
                    {
                        "id": "fasta.has_decoys",
                        "prefix_param": "decoy_prefix",
                        "message": "database_path '{name}' has no decoy sequences ({prefix})",
                    },
                ],
            },
        ],
        params=[
            {"name": "first_path", "type": "str", "default": "", "core": True},
            {"name": "database_path", "type": "str", "default": "", "core": True},
            {"name": "after_path", "type": "str", "default": "", "core": True},
            {"name": "decoy_prefix", "type": "str", "default": "rev_", "core": True},
        ],
        extra={
            "input_rules": {
                "order": order,
                "path_params": [
                    {"param": "first_path", "mode": "path", "message": "first_path missing: {path}"},
                    {"param": "database_path", "mode": "path", "message": "database_path does not exist: {path}"},
                    {"param": "after_path", "mode": "path", "message": "after_path missing: {path}"},
                ],
            },
        },
    )


@pytest.mark.parametrize("order", ["by_slot", "per_input"])
def test_b5_param_slot_content_check_aligns_with_path_params_order_and_param_error(
    tmp_path: Path,
    order: str,
) -> None:
    """Param-backed slot checks run in path_params order and keep ParamError unless overridden."""
    spec = _b5_order_spec(tmp_path, order)
    mz = tmp_path / "s.mzML"
    first_ok = tmp_path / "first.txt"
    first_ok.write_text("ok\n", encoding="utf-8")
    target_only = tmp_path / "target.fasta"
    target_only.write_text(">sp|P1\nACDE\n", encoding="utf-8")
    with_decoy = tmp_path / "td.fasta"
    with_decoy.write_text(">sp|P1\nACDE\n>rev_sp|P1\nEDCA\n", encoding="utf-8")
    after_ok = tmp_path / "after.txt"
    after_ok.write_text("ok\n", encoding="utf-8")
    missing_first = tmp_path / "no_first.txt"
    missing_db = tmp_path / "no_db.fasta"
    missing_after = tmp_path / "no_after.txt"

    checks.validate_inputs(
        spec,
        (mz,),
        {"first_path": str(first_ok), "database_path": str(with_decoy), "after_path": str(after_ok)},
    )

    slug = order.replace("_", "-")
    # first_path comes before database_path in path_params even though database is declared in inputs[].
    with pytest.raises(ParamError) as exc_first:
        checks.validate_inputs(
            spec,
            (mz,),
            {"first_path": str(missing_first), "database_path": str(missing_db)},
        )
    assert unwrap_body(str(exc_first.value), f"demo-b5-{slug}") == f"first_path missing: {missing_first}"

    # database_path missing raises ParamError with path_params message (not hardcoded InputError).
    with pytest.raises(ParamError) as exc_db_missing:
        checks.validate_inputs(
            spec,
            (mz,),
            {"first_path": str(first_ok), "database_path": str(missing_db), "after_path": str(missing_after)},
        )
    assert unwrap_body(str(exc_db_missing.value), f"demo-b5-{slug}") == f"database_path does not exist: {missing_db}"

    # database_path content check runs right after database_path exists, BEFORE after_path, and raises ParamError.
    with pytest.raises(ParamError) as exc_no_decoys:
        checks.validate_inputs(
            spec,
            (mz,),
            {"first_path": str(first_ok), "database_path": str(target_only), "after_path": str(missing_after)},
        )
    assert unwrap_body(str(exc_no_decoys.value), f"demo-b5-{slug}") == (
        "database_path 'target.fasta' has no decoy sequences (rev_)"
    )


def test_b5_param_slot_own_exists_respects_mode_message_and_error_type(tmp_path: Path) -> None:
    """An as: param:* slot without path_params honors its own exists config and error_type."""
    spec = load_synth(
        tmp_path / "pack-b5-slot-exists",
        tool_id="demo-b5-slot",
        inputs=[
            {"role": "spectra", "type": "mzml", "extensions": [".mzML"], "exists": "none"},
            {
                "role": "database",
                "type": "fasta",
                "extensions": [],
                "as": "param:fasta_path",
                "exists": {
                    "mode": "path",
                    "error_type": "param",
                    "message": "fasta_path missing or not found: '{path}'",
                },
                "checks": [
                    {
                        "id": "fasta.header",
                        "message": "fasta_path '{name}' is not FASTA",
                    },
                ],
            },
            {
                "role": "optional_ref",
                "type": "file",
                "extensions": [],
                "as": "param:optional_ref",
                "exists": "none",
            },
        ],
        params=[
            {"name": "fasta_path", "type": "str", "default": "", "core": True},
            {"name": "optional_ref", "type": "str", "default": "", "core": True},
        ],
    )
    mz = tmp_path / "s.mzML"
    missing = tmp_path / "ghost.fasta"
    bad_fa = tmp_path / "bad.fasta"
    bad_fa.write_text("not a fasta\n", encoding="utf-8")
    good_fa = tmp_path / "good.fasta"
    good_fa.write_text(">seq1\nACDE\n", encoding="utf-8")

    # optional_ref has exists: "none", so a nonexistent value passes.
    checks.validate_inputs(spec, (mz,), {"fasta_path": str(good_fa), "optional_ref": str(tmp_path / "absent.txt")})

    with pytest.raises(ParamError) as exc_missing:
        checks.validate_inputs(spec, (mz,), {"fasta_path": str(missing)})
    assert unwrap_body(str(exc_missing.value), "demo-b5-slot") == f"fasta_path missing or not found: '{missing}'"

    with pytest.raises(ParamError) as exc_header:
        checks.validate_inputs(spec, (mz,), {"fasta_path": str(bad_fa)})
    assert unwrap_body(str(exc_header.value), "demo-b5-slot") == "fasta_path 'bad.fasta' is not FASTA"


def test_b5_red_duplicate_exists_on_param_slot_and_path_params_fails_closed(tmp_path: Path) -> None:
    """Declaring both slot.exists and input_rules.path_params for the same param fails at load time (D2/D11)."""
    with pytest.raises(ToolpackError, match="path_params"):
        load_synth(
            tmp_path,
            tool_id="demo-b5-dup",
            inputs=[
                {"role": "spectra", "type": "mzml", "extensions": [".mzML"]},
                {
                    "role": "database",
                    "type": "fasta",
                    "extensions": [],
                    "as": "param:database_path",
                    "exists": "file",
                },
            ],
            params=[{"name": "database_path", "type": "str", "default": "", "core": True}],
            extra={"input_rules": {"path_params": [{"param": "database_path", "mode": "path"}]}},
        )


# ── B6: path_params relative_note only for relative values ───────────────────


def test_b6_path_params_relative_note_emitted_only_for_relative_values(tmp_path: Path) -> None:
    """relative_note renders into {relative_note} for relative values and becomes empty for absolute values."""
    spec = load_synth(
        tmp_path / "pack-b6",
        tool_id="demo-b6",
        inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "exists": "none"}],
        params=[{"name": "annotation_file", "type": "str", "default": "", "core": True}],
        extra={
            "input_rules": {
                "path_params": [
                    {
                        "param": "annotation_file",
                        "mode": "path",
                        "base": "workspace",
                        "error_type": "input",
                        "relative_note": " (value {value}, resolved against workspace)",
                        "message": "annotation_file does not exist: {path}{relative_note}; supply an existing path",
                    },
                ],
            },
        },
    )
    ws = tmp_path / "ws"
    (ws / "ann").mkdir(parents=True)
    ok = ws / "ann" / "ok.txt"
    ok.write_text("126 s1\n", encoding="utf-8")
    mz = tmp_path / "a.mzML"

    checks.validate_inputs(spec, (mz,), {"annotation_file": "ann/ok.txt", "_workspace_root": str(ws)})
    checks.validate_inputs(spec, (mz,), {"annotation_file": str(ok), "_workspace_root": str(ws)})

    # Relative missing value includes relative_note.
    with pytest.raises(InputError) as exc_rel:
        checks.validate_inputs(spec, (mz,), {"annotation_file": "ann/gone.txt", "_workspace_root": str(ws)})
    assert unwrap_body(str(exc_rel.value), "demo-b6") == (
        f"annotation_file does not exist: {ws / 'ann' / 'gone.txt'}"
        " (value ann/gone.txt, resolved against workspace); supply an existing path"
    )

    # Absolute missing value omits relative_note.
    abs_missing = ws / "ann" / "gone.txt"
    with pytest.raises(InputError) as exc_abs:
        checks.validate_inputs(spec, (mz,), {"annotation_file": str(abs_missing), "_workspace_root": str(ws)})
    assert unwrap_body(str(exc_abs.value), "demo-b6") == (
        f"annotation_file does not exist: {abs_missing}; supply an existing path"
    )

    # Absolute path with redundant separator is still absolute -> no relative_note.
    with pytest.raises(InputError) as exc_abs_slash:
        checks.validate_inputs(spec, (mz,), {"annotation_file": f"{ws}//ann/gone.txt", "_workspace_root": str(ws)})
    assert unwrap_body(str(exc_abs_slash.value), "demo-b6") == (
        f"annotation_file does not exist: {abs_missing}; supply an existing path"
    )


def test_b6_relative_note_without_custom_message_appends_to_default(tmp_path: Path) -> None:
    """When message is omitted, relative_note appends to default detail only for relative inputs."""
    spec = load_synth(
        tmp_path / "pack-b6-def",
        tool_id="demo-b6-def",
        inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "exists": "none"}],
        params=[{"name": "annotation_file", "type": "str", "default": "", "core": True}],
        extra={
            "input_rules": {
                "path_params": [
                    {
                        "param": "annotation_file",
                        "mode": "path",
                        "base": "workspace",
                        "relative_note": " (from {value})",
                    },
                ],
            },
        },
    )
    ws = tmp_path / "ws"
    ws.mkdir()
    mz = tmp_path / "a.mzML"

    with pytest.raises(ParamError) as exc_rel:
        checks.validate_inputs(spec, (mz,), {"annotation_file": "missing.txt", "_workspace_root": str(ws)})
    assert unwrap_body(str(exc_rel.value), "demo-b6-def") == (
        f"annotation_file: {ws / 'missing.txt'} does not exist (from missing.txt)"
    )

    with pytest.raises(ParamError) as exc_abs:
        checks.validate_inputs(spec, (mz,), {"annotation_file": str(ws / "missing.txt"), "_workspace_root": str(ws)})
    assert unwrap_body(str(exc_abs.value), "demo-b6-def") == (
        f"annotation_file: {ws / 'missing.txt'} does not exist"
    )


@pytest.mark.parametrize(
    ("entry", "needle"),
    [
        ({"param": "annotation_file", "message": "missing {path}{relative_note}"}, "relative_note"),
        (
            {"param": "annotation_file", "relative_note": " (rel)", "message": "missing {path}"},
            "relative_note",
        ),
        (
            {"param": "annotation_file", "relative_note": " ({bogus})", "message": "{path}{relative_note}"},
            "bogus",
        ),
        (
            {"param": "annotation_file", "relative_note": " ({relative_note})", "message": "{path}{relative_note}"},
            "relative_note",
        ),
        ({"param": "annotation_file", "relative_note": ""}, "relative_note"),
    ],
)
def test_b6_red_invalid_relative_note_declarations_fail_closed(
    tmp_path: Path,
    entry: dict[str, Any],
    needle: str,
) -> None:
    """Invalid relative_note declarations fail closed at load time (T-5 red test)."""
    with pytest.raises(ToolpackError, match=needle):
        load_synth(
            tmp_path,
            tool_id="demo-b6-bad",
            inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
            params=[{"name": "annotation_file", "type": "str", "default": "", "core": True}],
            extra={"input_rules": {"path_params": [entry]}},
        )


# ── B7: keyed path-list parameter (<key>=<path>, exists per entry, {key}) ────


def _b7_spec(tmp_path: Path) -> Any:
    return load_synth(
        tmp_path / "pack-b7",
        tool_id="demo-b7",
        inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "exists": "none"}],
        params=[
            {"name": "perform_isoquant", "type": "bool", "default": False, "core": True},
            {"name": "annotation_by_group", "type": "str_list", "default": [], "core": True},
        ],
        extra={
            "input_rules": {
                "path_params": [
                    {
                        "param": "annotation_by_group",
                        "keyed": True,
                        "mode": "path",
                        "base": "workspace",
                        "when": {"perform_isoquant": True},
                        "error_type": "input",
                        "relative_note": " (value {value})",
                        "format_message": "annotation_by_group entry '{entry}': expected '<group>=<file>'",
                        "message": (
                            "annotation_by_group: the file of group '{key}' does not exist: "
                            "{path}{relative_note}"
                        ),
                    },
                ],
            },
        },
    )


def test_b7_keyed_path_list_validates_format_exists_workspace_and_relative_note(tmp_path: Path) -> None:
    """Keyed path_params parses <key>=<path>, checks each entry's existence, and supports {key} & relative_note."""
    spec = _b7_spec(tmp_path)
    ws = tmp_path / "ws"
    (ws / "ann").mkdir(parents=True)
    p1 = ws / "ann" / "p1.txt"
    p1.write_text("126 a\n", encoding="utf-8")
    p_eq = ws / "ann" / "a=b.txt"
    p_eq.write_text("126 b\n", encoding="utf-8")
    mz = tmp_path / "s.mzML"
    active = {"perform_isoquant": True, "_workspace_root": str(ws)}

    # Inactive or empty passes.
    checks.validate_inputs(spec, (mz,), {"perform_isoquant": False, "annotation_by_group": ["bad"]})
    checks.validate_inputs(spec, (mz,), {**active, "annotation_by_group": []})

    # Valid relative, absolute, whitespace-trimmed, and '=' inside path all pass.
    checks.validate_inputs(
        spec,
        (mz,),
        {**active, "annotation_by_group": [" g1 = ann/p1.txt ", f"g2={p1}", "g3=ann/a=b.txt"]},
    )

    # Malformed entries fail with format_message.
    for bad in ("rep", "=ann/p1.txt", "rep=", "   =ann/p1.txt", "rep=   "):
        with pytest.raises(InputError) as exc_fmt:
            checks.validate_inputs(spec, (mz,), {**active, "annotation_by_group": [bad]})
        assert unwrap_body(str(exc_fmt.value), "demo-b7") == (
            f"annotation_by_group entry '{bad}': expected '<group>=<file>'"
        )

    # Non-list value fails closed (does not iterate string characters).
    with pytest.raises(InputError):
        checks.validate_inputs(spec, (mz,), {**active, "annotation_by_group": "g1=ann/p1.txt"})

    # Missing relative entry includes {key}, resolved {path}, and {relative_note}.
    with pytest.raises(InputError) as exc_rel_miss:
        checks.validate_inputs(
            spec,
            (mz,),
            {**active, "annotation_by_group": ["g1=ann/p1.txt", "rep=ann/gone.txt"]},
        )
    assert unwrap_body(str(exc_rel_miss.value), "demo-b7") == (
        f"annotation_by_group: the file of group 'rep' does not exist: {ws / 'ann' / 'gone.txt'} (value ann/gone.txt)"
    )

    # Missing absolute entry includes {key} and {path} without {relative_note}.
    gone_abs = ws / "ann" / "gone.txt"
    with pytest.raises(InputError) as exc_abs_miss:
        checks.validate_inputs(spec, (mz,), {**active, "annotation_by_group": [f"rep={gone_abs}"]})
    assert unwrap_body(str(exc_abs_miss.value), "demo-b7") == (
        f"annotation_by_group: the file of group 'rep' does not exist: {gone_abs}"
    )

    # Duplicate keys still check every entry (first missing entry is not shadowed).
    with pytest.raises(InputError) as exc_dup:
        checks.validate_inputs(
            spec,
            (mz,),
            {**active, "annotation_by_group": [f"rep={gone_abs}", f"rep={p1}"]},
        )
    assert "group 'rep'" in unwrap_body(str(exc_dup.value), "demo-b7")

    # Workspace containment applies to keyed entries too.
    outside = tmp_path / "outside.txt"
    outside.write_text("126 x\n", encoding="utf-8")
    for escaped in ("rep=../outside.txt", f"rep={outside}"):
        with pytest.raises(InputError) as exc_esc:
            checks.validate_inputs(spec, (mz,), {**active, "annotation_by_group": [escaped]})
        assert "outside the workspace" in unwrap_body(str(exc_esc.value), "demo-b7")


def test_b7_keyed_default_error_type_is_param_error(tmp_path: Path) -> None:
    """Without error_type, keyed path_params defaults to ParamError for both format and missing errors."""
    spec = load_synth(
        tmp_path / "pack-b7-def",
        tool_id="demo-b7-def",
        inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "exists": "none"}],
        params=[{"name": "groups", "type": "str_list", "default": [], "core": True}],
        extra={"input_rules": {"path_params": [{"param": "groups", "keyed": True, "mode": "file"}]}},
    )
    mz = tmp_path / "s.mzML"

    with pytest.raises(ParamError) as exc_fmt:
        checks.validate_inputs(spec, (mz,), {"groups": ["bad"]})
    assert "expected '<key>=<path>'" in unwrap_body(str(exc_fmt.value), "demo-b7-def")

    missing = tmp_path / "gone.txt"
    with pytest.raises(ParamError) as exc_miss:
        checks.validate_inputs(spec, (mz,), {"groups": [f"g1={missing}"]})
    assert "g1" in unwrap_body(str(exc_miss.value), "demo-b7-def")
    assert str(missing) in unwrap_body(str(exc_miss.value), "demo-b7-def")


@pytest.mark.parametrize(
    ("params_cfg", "entry", "needle"),
    [
        (
            [{"name": "single", "type": "str", "default": "", "core": True}],
            {"param": "single", "keyed": True},
            "str_list",
        ),
        (
            [{"name": "single", "type": "str", "default": "", "core": True}],
            {"param": "single", "format_message": "bad {entry}"},
            "keyed",
        ),
        (
            [{"name": "single", "type": "str", "default": "", "core": True}],
            {"param": "single", "message": "missing {key}: {path}"},
            "key",
        ),
        (
            [{"name": "single", "type": "str", "default": "", "core": True}],
            {"param": "single", "relative_note": " ({key})", "message": "{path}{relative_note}"},
            "key",
        ),
        (
            [{"name": "groups", "type": "str_list", "default": [], "core": True}],
            {"param": "groups", "keyed": True, "format_message": "bad {path}"},
            "path",
        ),
        (
            [{"name": "groups", "type": "str_list", "default": [], "core": True}],
            {"param": "groups", "keyed": True, "unknown_key": True},
            "unknown_key",
        ),
    ],
)
def test_b7_red_invalid_keyed_declarations_fail_closed(
    tmp_path: Path,
    params_cfg: list[dict[str, Any]],
    entry: dict[str, Any],
    needle: str,
) -> None:
    """Invalid keyed path_params declarations fail closed at load time (T-5 red test)."""
    with pytest.raises(ToolpackError, match=needle):
        load_synth(
            tmp_path,
            tool_id="demo-b7-bad",
            inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
            params=params_cfg,
            extra={"input_rules": {"path_params": [entry]}},
        )


# ── B8: slot-level requires_param {param, in, message} with {name} ───────────


def _b8_spec(tmp_path: Path, order: str) -> Any:
    slug = order.replace("_", "-")
    return load_synth(
        tmp_path / f"pack-b8-{slug}",
        tool_id=f"demo-b8-{slug}",
        inputs=[
            {
                "role": "spectra",
                "type": "raw",
                "extensions": [".raw"],
                "required": False,
                "multiple": True,
                "exists": "none",
                "requires_param": {
                    "param": "ms_instrument",
                    "in": ["ThermoAstral", "ThermoOrbitrap"],
                    "message": (
                        "Tool: {name} is a {suffix_lower} file but resolves to {param}={value}; "
                        "set {param} to one of {allowed}"
                    ),
                },
            },
            {
                "role": "spectra_bruker_d",
                "type": "bruker_d",
                "extensions": [".d"],
                "required": False,
                "multiple": True,
                "exists": "none",
                "requires_param": {
                    "param": "ms_instrument",
                    "in": ["BrukerTIMS", "BrukerTOF"],
                    "message": (
                        "Tool: {name} is a {suffix_lower} file but resolves to {param}={value}; "
                        "set {param} to one of {allowed} (or pick a TIMS run type)"
                    ),
                },
            },
            {
                "role": "spectra_mzml",
                "type": "mzml",
                "extensions": [".mzML"],
                "required": False,
                "multiple": True,
                "exists": "none",
            },
        ],
        params=[
            {
                "name": "lcms_run_type",
                "type": "enum",
                "enum_values": ["Standard", "TIMS-DDA"],
                "default": "Standard",
                "core": True,
            },
            {
                "name": "ms_instrument",
                "type": "enum",
                "enum_values": ["ThermoOrbitrap", "BrukerTOF", "BrukerTIMS", "ThermoAstral", "SciexTOF"],
                "core": True,
                "default_when": [
                    {"lcms_run_type": {"in": ["TIMS-DDA"]}, "value": "BrukerTIMS"},
                    {"lcms_run_type": {"set": True}, "value": "ThermoOrbitrap"},
                ],
            },
        ],
        extra={
            "input_rules": {
                "order": order,
                "groups": [{"group": "spectra", "count": {"min": 1}}],
            },
        },
    )


@pytest.mark.parametrize("order", ["by_slot", "per_input"])
def test_b8_slot_requires_param_enforces_effective_param_with_name_placeholder(
    tmp_path: Path,
    order: str,
) -> None:
    """Slot requires_param validates effective (default_when-resolved) param values and renders {name}."""
    spec = _b8_spec(tmp_path, order)
    raw = tmp_path / "s1.raw"
    bruker = tmp_path / "c.d"
    mzml = tmp_path / "x.mzML"

    # Matching defaults & vendor-neutral mzML pass.
    checks.validate_inputs(spec, (raw,), {})
    checks.validate_inputs(spec, (bruker,), {"lcms_run_type": "TIMS-DDA"})
    checks.validate_inputs(spec, (mzml,), {})
    checks.validate_inputs(spec, (mzml,), {"ms_instrument": "BrukerTOF"})

    slug = order.replace("_", "-")
    # .d with default Standard -> ThermoOrbitrap fails naming c.d.
    with pytest.raises(InputError) as exc_d:
        checks.validate_inputs(spec, (bruker,), {})
    assert unwrap_body(str(exc_d.value), f"demo-b8-{slug}") == (
        "Tool: c.d is a .d file but resolves to ms_instrument=ThermoOrbitrap; "
        "set ms_instrument to one of BrukerTIMS, BrukerTOF (or pick a TIMS run type)"
    )

    # .raw with explicit BrukerTOF fails naming s1.raw.
    with pytest.raises(InputError) as exc_raw_explicit:
        checks.validate_inputs(spec, (raw,), {"ms_instrument": "BrukerTOF"})
    assert unwrap_body(str(exc_raw_explicit.value), f"demo-b8-{slug}") == (
        "Tool: s1.raw is a .raw file but resolves to ms_instrument=BrukerTOF; "
        "set ms_instrument to one of ThermoAstral, ThermoOrbitrap"
    )

    # .raw with TIMS-DDA (default_when -> BrukerTIMS) fails naming s1.raw and BrukerTIMS.
    with pytest.raises(InputError) as exc_raw_tims:
        checks.validate_inputs(spec, (raw,), {"lcms_run_type": "TIMS-DDA"})
    assert unwrap_body(str(exc_raw_tims.value), f"demo-b8-{slug}") == (
        "Tool: s1.raw is a .raw file but resolves to ms_instrument=BrukerTIMS; "
        "set ms_instrument to one of ThermoAstral, ThermoOrbitrap"
    )

    # Under per_input order, when both .d and .raw violate ms_instrument, the first input wins.
    if order == "per_input":
        with pytest.raises(InputError) as exc_d_first:
            checks.validate_inputs(spec, (bruker, raw), {"ms_instrument": "SciexTOF"})
        assert "c.d" in unwrap_body(str(exc_d_first.value), f"demo-b8-{slug}")
        with pytest.raises(InputError) as exc_raw_first:
            checks.validate_inputs(spec, (raw, bruker), {"ms_instrument": "SciexTOF"})
        assert "s1.raw" in unwrap_body(str(exc_raw_first.value), f"demo-b8-{slug}")


def test_b8_slot_requires_param_list_when_error_type_and_standalone_activation(tmp_path: Path) -> None:
    """requires_param activates input_rules on its own, supports list form, when, error_type, and fails on unset."""
    spec = load_synth(
        tmp_path / "pack-b8-list",
        tool_id="demo-b8-list",
        inputs=[
            {
                "role": "spectra",
                "type": "raw",
                "extensions": [".raw"],
                "requires_param": [
                    {
                        "param": "mode",
                        "in": ["a", "b"],
                        "message": "{name} needs mode in {allowed}, got {value}",
                    },
                    {
                        "param": "submode",
                        "in": ["x"],
                        "when": {"mode": "b"},
                        "error_type": "param",
                        "message": "{name} in mode b needs submode x",
                    },
                ],
            },
        ],
        params=[
            {"name": "mode", "type": "str", "core": True},
            {"name": "submode", "type": "str", "core": True},
        ],
    )
    assert input_rules.has_input_rules(spec)
    raw = tmp_path / "f.raw"
    raw.write_text("data", encoding="utf-8")

    # Unset param fails closed.
    with pytest.raises(InputError) as exc_unset:
        checks.validate_inputs(spec, (raw,), {})
    assert unwrap_body(str(exc_unset.value), "demo-b8-list") == "f.raw needs mode in a, b, got "

    # mode=a skips second rule (when doesn't match).
    checks.validate_inputs(spec, (raw,), {"mode": "a"})

    # mode=b activates second rule with error_type=param.
    with pytest.raises(ParamError) as exc_sub:
        checks.validate_inputs(spec, (raw,), {"mode": "b", "submode": "y"})
    assert unwrap_body(str(exc_sub.value), "demo-b8-list") == "f.raw in mode b needs submode x"

    checks.validate_inputs(spec, (raw,), {"mode": "b", "submode": "x"})


@pytest.mark.parametrize(
    ("slot_cfg", "needle"),
    [
        (
            {
                "role": "spectra",
                "type": "raw",
                "extensions": [".raw"],
                "requires_param": {"param": "ghost_param", "in": ["a"]},
            },
            "ghost_param",
        ),
        (
            {
                "role": "spectra",
                "type": "raw",
                "extensions": [".raw"],
                "requires_param": {"param": "mode", "in": ["a"], "when": {"ghost_when": True}},
            },
            "ghost_when",
        ),
        (
            {
                "role": "spectra",
                "type": "raw",
                "extensions": [".raw"],
                "requires_param": {"param": "mode", "in": []},
            },
            "in",
        ),
        (
            {
                "role": "spectra",
                "type": "raw",
                "extensions": [".raw"],
                "requires_param": {"param": "mode", "in": ["a"], "message": "bad {bogus}"},
            },
            "bogus",
        ),
        (
            {
                "role": "spectra",
                "type": "raw",
                "extensions": [".raw"],
                "requires_param": {"param": "mode", "in": ["a"], "unknown_key": True},
            },
            "unknown_key",
        ),
        (
            {
                "role": "db",
                "type": "fasta",
                "extensions": [],
                "as": "param:db_path",
                "requires_param": {"param": "mode", "in": ["a"]},
            },
            "requires_param",
        ),
    ],
)
def test_b8_red_invalid_requires_param_declarations_fail_closed(
    tmp_path: Path,
    slot_cfg: dict[str, Any],
    needle: str,
) -> None:
    """Invalid slot requires_param declarations fail closed at load time (T-5 red test)."""
    inputs_cfg = [slot_cfg]
    if slot_cfg.get("as"):
        inputs_cfg = [{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}, slot_cfg]
    with pytest.raises(ToolpackError, match=needle):
        load_synth(
            tmp_path,
            tool_id="demo-b8-bad",
            inputs=inputs_cfg,
            params=[
                {"name": "mode", "type": "str", "default": "a", "core": True},
                {"name": "db_path", "type": "str", "default": "", "core": True},
            ],
        )
