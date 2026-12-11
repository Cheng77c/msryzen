"""Tests for declarative steps mechanisms: keep_null, guard templates, extra_token, outdir, and input_head."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
import yaml

from topdown_agent.service import hookkit, safe_regex
from topdown_agent.service.declarative import DeclarationError
from topdown_agent.service.executors import steps
from topdown_agent.service.models import InputError, ParamError
from topdown_agent.service.packs import loader as pack_loader
from topdown_agent.service.packs import schema as pack_schema


def _synth_meta(
    tool_id: str,
    *,
    steps_decl: dict[str, Any],
    params: list[dict[str, Any]],
    inputs: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
    supported_exts: list[str] | None = None,
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "id": tool_id,
        "label": f"Synth {tool_id}",
        "summary": "Synthetic pack for declarative steps tests",
        "family": ["convert"],
        "binary": {"program": tool_id},
        "supported_input_extensions": supported_exts or [".dat"],
        "inputs": inputs,
        "outputs": [{"pattern": "*.out", "type": "file", "required": True}],
        "params": params,
        "run": {"form": "steps", "kind": "steps", "steps": steps_decl},
    }
    if extra is not None:
        meta["extra"] = extra
    return meta


def _load_synth_pack(tmp_path: Path, tool_id: str, meta_doc: dict[str, Any]) -> Any:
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


# ── A1: keep_null ────────────────────────────────────────────────────────────


def test_keep_null_preserves_explicit_none_while_missing_uses_default(tmp_path: Path) -> None:
    meta = _synth_meta(
        "synth-null",
        params=[
            {"name": "emit_primary", "type": "bool", "default": True, "core": True},
            {"name": "emit_secondary", "type": "bool", "default": False, "core": True},
            {"name": "min_score", "type": "float", "default": 0.0, "core": True},
            {"name": "unlisted_flag", "type": "bool", "default": True},
        ],
        inputs=[{"role": "data", "type": "file", "extensions": [".dat"]}],
        steps_decl={
            "keep_null": ["emit_primary", "min_score"],
            "inputs": {"data": {"suffixes": [".dat"]}},
            "build_guards": [
                {
                    "code": "LEVEL_REQUIRED",
                    "when": {"emit_primary": {"truthy": False}, "emit_secondary": {"truthy": False}},
                    "error": "param",
                    "message": "need emit_primary or emit_secondary",
                },
                {
                    "code": "NULL_SCORE",
                    "when": {"min_score": None},
                    "error": "param",
                    "message": "min_score must not be null",
                },
            ],
            "steps": [
                {
                    "args": [
                        "binary",
                        {"when": {"emit_primary": {"truthy": True}}, "args": ["const:--primary"]},
                        {"when": {"emit_secondary": {"truthy": True}}, "args": ["const:--secondary"]},
                        {"when": {"unlisted_flag": {"truthy": True}}, "args": ["const:--unlisted"]},
                        {"when": {"min_score": {"gt": 0}}, "args": ["flag:--min=float:min_score"]},
                        "input:data",
                    ],
                },
            ],
            "chain": "none",
        },
    )
    spec = _load_synth_pack(tmp_path, "synth-null", meta)
    dat = tmp_path / "a.dat"
    dat.write_text("x\n", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()

    # Missing keys fall back to static defaults (emit_primary=True, min_score=0.0).
    assert spec.build_command({"binary_path": "bin"}, (dat,), out) == ["bin", "--primary", "--unlisted", str(dat)]

    # Explicit None on a keep_null param stays None in effective and matches truthy:false.
    with pytest.raises(
        ParamError,
        match=r"^step 'synth-null' \[LEVEL_REQUIRED\]: need emit_primary or emit_secondary$",
    ):
        spec.build_command({"binary_path": "bin", "emit_primary": None}, (dat,), out)

    # Explicit None on emit_primary suppresses its conditional arg when emit_secondary satisfies the guard.
    argv = spec.build_command({"binary_path": "bin", "emit_primary": None, "emit_secondary": True}, (dat,), out)
    assert argv == ["bin", "--secondary", "--unlisted", str(dat)]

    # Explicit None on min_score matches {min_score: null} guard.
    with pytest.raises(ParamError, match=r"^step 'synth-null' \[NULL_SCORE\]: min_score must not be null$"):
        spec.build_command({"binary_path": "bin", "min_score": None}, (dat,), out)

    # Explicit None on an unlisted param still falls back to its static default in effective.
    argv_unlisted = spec.build_command({"binary_path": "bin", "unlisted_flag": None}, (dat,), out)
    assert argv_unlisted == ["bin", "--primary", "--unlisted", str(dat)]


def test_keep_null_does_not_alter_ctx_value_semantics(tmp_path: Path) -> None:
    meta = _synth_meta(
        "synth-null-val",
        params=[{"name": "tag", "type": "str", "default": "fallback", "core": True}],
        inputs=[{"role": "data", "type": "file", "extensions": [".dat"]}],
        steps_decl={
            "keep_null": ["tag"],
            "inputs": {"data": {"suffixes": [".dat"]}},
            "steps": [{"args": ["binary", "opt:--tag=str:tag", "input:data"]}],
            "chain": "none",
        },
    )
    spec = _load_synth_pack(tmp_path, "synth-null-val", meta)
    dat = tmp_path / "a.dat"
    dat.write_text("x\n", encoding="utf-8")

    assert spec.build_command({"binary_path": "bin"}, (dat,), tmp_path) == ["bin", "--tag", "fallback", str(dat)]
    assert spec.build_command({"binary_path": "bin", "tag": None}, (dat,), tmp_path) == ["bin", str(dat)]


@pytest.mark.parametrize(
    "bad_keep_null",
    [
        "flag_a",
        [""],
        [123],
        ["flag_a", "flag_a"],
        ["undeclared_param"],
    ],
)
def test_keep_null_schema_rejects_invalid_declarations(bad_keep_null: Any) -> None:
    meta = _synth_meta(
        "synth-bad-kn",
        params=[{"name": "flag_a", "type": "bool", "default": True, "core": True}],
        inputs=[{"role": "data", "type": "file", "extensions": [".dat"]}],
        steps_decl={
            "keep_null": bad_keep_null,
            "inputs": {"data": {"suffixes": [".dat"]}},
            "steps": [{"args": ["binary", "switch:--a=flag_a", "input:data"]}],
            "chain": "none",
        },
    )
    assert pack_schema.meta_problems(meta, origin="builtin")


# ── A2: Guard message templates ──────────────────────────────────────────────


def test_build_guard_messages_render_params_all_names_and_group_names(tmp_path: Path) -> None:
    meta = _synth_meta(
        "synth-tpl",
        supported_exts=[".tsv", ".dat"],
        params=[
            {"name": "ref_path", "type": "str", "default": "", "core": True},
            {"name": "mode", "type": "str", "default": "strict", "core": True},
        ],
        inputs=[
            {"role": "tables", "type": "file", "extensions": [".tsv"], "required": False, "multiple": True},
            {"role": "aux", "type": "file", "extensions": [".dat"], "required": False, "multiple": True},
        ],
        steps_decl={
            "inputs": {
                "tables": {"suffixes": [".tsv"], "required": False},
                "aux": {"suffixes": [".dat"], "required": False},
            },
            "build_guards": [
                {
                    "code": "NO_TABLES",
                    "when": {"missing_input": "tables"},
                    "error": "input",
                    "message": "needs tables in {{mode={mode}}}; got {all_names} (aux={aux_names})",
                },
                {
                    "code": "REF_MISSING",
                    "when": {"ref_path": {"non_blank": True}},
                    "missing_path": "ref_path",
                    "error": "input",
                    "message": "ref_path does not exist: {ref_path}",
                },
            ],
            "steps": [
                {
                    "args": [
                        "binary", "opt:--ref=str:ref_path", "opt:--mode=str:mode",
                        "inputs:tables", "inputs:aux",
                    ],
                },
            ],
            "chain": "none",
        },
    )
    spec = _load_synth_pack(tmp_path, "synth-tpl", meta)
    out = tmp_path / "out"
    out.mkdir()
    aux_file = tmp_path / "x.dat"
    extra_file = tmp_path / "other.txt"
    tsv_file = tmp_path / "ok.tsv"
    for f in (aux_file, extra_file, tsv_file):
        f.write_text("x\n", encoding="utf-8")

    with pytest.raises(InputError) as exc_info:
        spec.build_command({"binary_path": "bin"}, (aux_file, extra_file), out)
    assert str(exc_info.value) == (
        "step 'synth-tpl' [NO_TABLES]: needs tables in {mode=strict}; "
        "got ['x.dat', 'other.txt'] (aux=['x.dat'])"
    )

    missing_ref = str(tmp_path / "missing.tsv")
    with pytest.raises(InputError) as ref_exc:
        spec.build_command({"binary_path": "bin", "ref_path": missing_ref}, (tsv_file,), out)
    assert str(ref_exc.value) == f"step 'synth-tpl' [REF_MISSING]: ref_path does not exist: {missing_ref}"


@pytest.mark.parametrize(
    "bad_msg",
    [
        "got {unknown_placeholder}",
        "bad format {mode:.2f}",
        "bad conv {mode!r}",
        "unmatched { brace",
        "stray } brace",
        "unknown group {nope_names}",
    ],
)
def test_build_guard_template_rejected_at_parse_and_schema_time(bad_msg: str) -> None:
    steps_decl = {
        "inputs": {"data": {"suffixes": [".dat"]}},
        "build_guards": [{"when": {"mode": "bad"}, "error": "param", "message": bad_msg}],
        "steps": [{"args": ["binary", "opt:--mode=str:mode", "input:data"]}],
        "chain": "none",
    }
    meta = _synth_meta(
        "synth-bad-tpl",
        params=[{"name": "mode", "type": "str", "default": "ok", "core": True}],
        inputs=[{"role": "data", "type": "file", "extensions": [".dat"]}],
        steps_decl=steps_decl,
    )
    assert pack_schema.meta_problems(meta, origin="builtin")
    with pytest.raises(DeclarationError):
        steps.build_callbacks(None, "synth-bad-tpl", {"kind": "steps", **steps_decl})


# ── A3: extra_token guard condition ──────────────────────────────────────────


def _hatch_meta() -> dict[str, Any]:
    return _synth_meta(
        "synth-hatch",
        params=[
            {"name": "work_sub", "type": "str", "default": "", "core": True},
            {"name": "extra_cmdline", "type": "str", "default": ""},
        ],
        inputs=[{"role": "data", "type": "file", "extensions": [".dat"]}],
        extra={"param": "extra_cmdline", "style": "argv"},
        steps_decl={
            "inputs": {"data": {"suffixes": [".dat"]}},
            "build_guards": [
                {
                    "code": "FORBID_TEMP",
                    "when": {
                        "extra_token": {
                            "param": "extra_cmdline",
                            "matches": r"(?i)^\s*--temp(?:\s|=|$)",
                        },
                    },
                    "error": "input",
                    "message": "extra_cmdline may not override --temp",
                },
                {
                    "code": "FORBID_CFG",
                    "when": {
                        "extra_token": {
                            "param": "extra_cmdline",
                            "matches": r"(?i)^\s*--cfg(?:\s|=|$)",
                        },
                    },
                    "error": "input",
                    "message": "extra_cmdline may not load --cfg",
                },
            ],
            "steps": [
                {
                    "args": [
                        "binary",
                        "input:data",
                        {"outdir": "--temp=work_sub", "default": "sub_tmp"},
                        "extra:extra_cmdline",
                    ],
                },
            ],
            "chain": "none",
        },
    )


def test_extra_token_guard_matches_argv_tokens_before_side_effects(tmp_path: Path) -> None:
    spec = _load_synth_pack(tmp_path, "synth-hatch", _hatch_meta())
    dat = tmp_path / "a.dat"
    dat.write_text("x\n", encoding="utf-8")

    for idx, bad_extra in enumerate(("--temp /elsewhere", "--TEMP=/elsewhere", "'--temp x'")):
        out = tmp_path / f"out_{idx}"
        with pytest.raises(
            InputError,
            match=r"^step 'synth-hatch' \[FORBID_TEMP\]: extra_cmdline may not override --temp$",
        ):
            spec.build_command({"binary_path": "bin", "extra_cmdline": bad_extra}, (dat,), out)
        # Guards must run before outdir creates any directory on disk.
        assert not out.exists()

    out_cfg = tmp_path / "out_cfg"
    with pytest.raises(InputError, match=r"^step 'synth-hatch' \[FORBID_CFG\]: extra_cmdline may not load --cfg$"):
        spec.build_command({"binary_path": "bin", "extra_cmdline": "--cfg x.cfg"}, (dat,), out_cfg)
    assert not out_cfg.exists()

    out_ok = tmp_path / "out_ok"
    argv = spec.build_command({"binary_path": "bin", "extra_cmdline": "--tempfoo 1"}, (dat,), out_ok)
    assert argv == ["bin", str(dat), "--temp", str(out_ok / "sub_tmp"), "--tempfoo", "1"]
    assert (out_ok / "sub_tmp").is_dir()

    # Unbalanced quotes in extra_cmdline fail closed.
    out_quote = tmp_path / "out_quote"
    with pytest.raises(ParamError, match="not shell-parsable"):
        spec.build_command({"binary_path": "bin", "extra_cmdline": "--foo 'unclosed"}, (dat,), out_quote)
    assert not out_quote.exists()


@pytest.mark.parametrize(
    "bad_clause",
    [
        {"param": "extra_cmdline"},
        {"matches": "--temp"},
        {"param": "extra_cmdline", "matches": "--temp", "unknown_k": 1},
        {"param": "extra_cmdline", "matches": "[unclosed"},
        {"param": "extra_cmdline", "matches": "a" * 1025},
        {"param": "extra_cmdline", "matches": r"(a)\1"},
        {"param": "undeclared", "matches": "--temp"},
    ],
)
def test_extra_token_schema_rejects_invalid_or_unsafe_clauses(bad_clause: dict[str, Any]) -> None:
    meta = _synth_meta(
        "synth-bad-et",
        params=[{"name": "extra_cmdline", "type": "str", "default": "", "core": True}],
        inputs=[{"role": "data", "type": "file", "extensions": [".dat"]}],
        steps_decl={
            "inputs": {"data": {"suffixes": [".dat"]}},
            "build_guards": [{"when": {"extra_token": bad_clause}, "error": "input", "message": "blocked"}],
            "steps": [{"args": ["binary", "extra:extra_cmdline", "input:data"]}],
            "chain": "none",
        },
    )
    assert pack_schema.meta_problems(meta, origin="builtin")


def test_extra_token_catastrophic_backtracking_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(safe_regex, "DEFAULT_REGEX_TIMEOUT_SECONDS", 0.05)
    cb = steps.build_callbacks(
        None,
        "demo",
        {
            "kind": "steps",
            "inputs": {"data": {"suffixes": [".dat"]}},
            "build_guards": [
                {
                    "code": "SLOW",
                    "when": {"extra_token": {"param": "extra_cmdline", "matches": r"(a|aa)+$"}},
                    "error": "input",
                    "message": "blocked",
                },
            ],
            "steps": [{"args": ["binary", "extra:extra_cmdline", "input:data"]}],
        },
    )
    dat = tmp_path / "a.dat"
    dat.write_text("x\n", encoding="utf-8")
    with pytest.raises(ParamError, match="timed out"):
        cb["build_command"]({"binary_path": "bin", "extra_cmdline": f"{'a' * 40}!"}, (dat,), tmp_path / "out")


# ── A4: outdir piece ─────────────────────────────────────────────────────────


def _outdir_meta() -> dict[str, Any]:
    return _synth_meta(
        "synth-outdir",
        params=[
            {"name": "work_dir", "type": "str", "default": "", "core": True},
            {"name": "extra_cmdline", "type": "str", "default": ""},
        ],
        inputs=[{"role": "data", "type": "file", "extensions": [".dat"]}],
        extra={"param": "extra_cmdline", "style": "argv"},
        steps_decl={
            "inputs": {"data": {"suffixes": [".dat"]}},
            "steps": [
                {
                    "args": [
                        "binary",
                        "input:data",
                        {
                            "outdir": "--temp=work_dir",
                            "default": "scratch_dir",
                            "code": "WORK_DIR_OUTSIDE",
                            "message": "work_dir must stay inside ({output_dir}), got {value}",
                        },
                        "extra:extra_cmdline",
                    ],
                },
            ],
            "chain": "none",
        },
    )


def test_outdir_creates_contained_paths_and_skips_disk_on_preview(tmp_path: Path) -> None:
    spec = _load_synth_pack(tmp_path, "synth-outdir", _outdir_meta())
    dat = tmp_path / "a.dat"
    dat.write_text("x\n", encoding="utf-8")

    # Default subdir when param is empty.
    out_def = tmp_path / "out_def"
    assert spec.build_command({"binary_path": "bin"}, (dat,), out_def) == [
        "bin", str(dat), "--temp", str(out_def / "scratch_dir"),
    ]
    assert (out_def / "scratch_dir").is_dir()

    # Relative nested path.
    out_rel = tmp_path / "out_rel"
    assert spec.build_command({"binary_path": "bin", "work_dir": "sub/q"}, (dat,), out_rel) == [
        "bin", str(dat), "--temp", str(out_rel / "sub" / "q"),
    ]
    assert (out_rel / "sub" / "q").is_dir()

    # Absolute path inside output_dir.
    out_abs = tmp_path / "out_abs"
    inside_abs = str(out_abs / "abs_inner")
    assert spec.build_command({"binary_path": "bin", "work_dir": inside_abs}, (dat,), out_abs) == [
        "bin", str(dat), "--temp", inside_abs,
    ]
    assert (out_abs / "abs_inner").is_dir()

    # Preview validates containment and renders argv without creating anything on disk.
    out_prev = tmp_path / "out_preview"
    with hookkit.preview():
        argv_prev = spec.build_command({"binary_path": "bin"}, (dat,), out_prev)
    assert argv_prev == ["bin", str(dat), "--temp", str(out_prev / "scratch_dir")]
    assert not out_prev.exists()


def test_outdir_refuses_escapes_symlinks_and_aborts_on_later_piece_error(tmp_path: Path) -> None:
    spec = _load_synth_pack(tmp_path, "synth-outdir", _outdir_meta())
    dat = tmp_path / "a.dat"
    dat.write_text("x\n", encoding="utf-8")

    for idx, bad in enumerate(("../outside", "/elsewhere/t", "sub/../../escape")):
        out_bad = tmp_path / f"out_bad_{idx}"
        with pytest.raises(InputError) as exc:
            spec.build_command({"binary_path": "bin", "work_dir": bad}, (dat,), out_bad)
        assert str(exc.value) == (
            f"step 'synth-outdir' [WORK_DIR_OUTSIDE]: work_dir must stay inside ({out_bad}), got {bad}"
        )
        assert not out_bad.exists()

    # Preview also refuses escapes fail-closed.
    out_prev_bad = tmp_path / "out_prev_bad"
    with hookkit.preview(), pytest.raises(InputError, match="WORK_DIR_OUTSIDE"):
        spec.build_command({"binary_path": "bin", "work_dir": "../outside"}, (dat,), out_prev_bad)
    assert not out_prev_bad.exists()

    # Symlink inside output_dir pointing outside is refused.
    outside_target = tmp_path / "outside_real"
    outside_target.mkdir()
    out_sym = tmp_path / "out_sym"
    out_sym.mkdir()
    (out_sym / "escape_link").symlink_to(outside_target)
    with pytest.raises(InputError, match="WORK_DIR_OUTSIDE"):
        spec.build_command({"binary_path": "bin", "work_dir": "escape_link/child"}, (dat,), out_sym)
    assert not (outside_target / "child").exists()

    # Later piece failure prevents outdir side effect from landing on disk.
    out_late = tmp_path / "out_late"
    with pytest.raises(ParamError, match="not shell-parsable"):
        spec.build_command({"binary_path": "bin", "extra_cmdline": "'unclosed"}, (dat,), out_late)
    assert not out_late.exists()


def test_outdir_refuses_output_dir_itself_and_non_string_values(tmp_path: Path) -> None:
    spec = _load_synth_pack(tmp_path, "synth-outdir", _outdir_meta())
    dat = tmp_path / "a.dat"
    dat.write_text("x\n", encoding="utf-8")
    out = tmp_path / "out_root"
    for idx, root_alias in enumerate((".", str(out), "sub/..", f"{out}/")):
        with pytest.raises(InputError, match="WORK_DIR_OUTSIDE"):
            spec.build_command({"binary_path": "bin", "work_dir": root_alias}, (dat,), out)
        assert not out.exists(), idx
    for bad_type in (5, ["sub"], True):
        with pytest.raises(ParamError, match="work_dir"):
            spec.build_command({"binary_path": "bin", "work_dir": bad_type}, (dat,), out)
        assert not out.exists()


@pytest.mark.parametrize(
    "bad_piece",
    [
        {"outdir": "--temp=work_dir", "default": "../escape"},
        {"outdir": "--temp=work_dir", "default": "/abs/path"},
        {"outdir": "--temp=work_dir", "default": "."},
        {"outdir": "--temp=work_dir", "unknown_key": 1},
        {"outdir": "--temp=work_dir", "message": "bad {unknown_ph}"},
        {"outdir": "--temp=undeclared", "default": "sub"},
        {"outdir": "--temp"},
        {"outdir": "--temp=work_dir", "default": "sub", "message": "bad {nope_names}"},
    ],
)
def test_outdir_rejects_invalid_declarations_at_schema_and_compile_time(bad_piece: Any) -> None:
    steps_decl = {
        "inputs": {"data": {"suffixes": [".dat"]}},
        "steps": [{"args": ["binary", "input:data", bad_piece]}],
        "chain": "none",
    }
    meta = _synth_meta(
        "synth-bad-od",
        params=[{"name": "work_dir", "type": "str", "default": "", "core": True}],
        inputs=[{"role": "data", "type": "file", "extensions": [".dat"]}],
        steps_decl=steps_decl,
    )
    assert pack_schema.meta_problems(meta, origin="builtin")


@pytest.mark.parametrize(
    "bad_piece",
    [
        {"outdir": "--temp"},
        {"outdir": "--temp=work_dir", "default": "../escape"},
        {"outdir": "--temp=work_dir", "message": "bad {unknown_ph}"},
        "outdir:--temp=work_dir",
        {
            "when": {"has_input": "data"},
            "args": [
                {
                    "when": {"has_input": "data"},
                    "args": [{"outdir": "--temp=work_dir", "message": "nested {unknown_ph}"}],
                },
            ],
        },
    ],
)
def test_outdir_invalid_piece_rejected_by_build_callbacks(bad_piece: Any) -> None:
    adapter = {
        "kind": "steps",
        "inputs": {"data": {"suffixes": [".dat"]}},
        "steps": [{"args": ["binary", "input:data", bad_piece]}],
    }
    with pytest.raises(DeclarationError):
        steps.build_callbacks(None, "synth-bad-od", adapter)


# ── A5: input_head condition ─────────────────────────────────────────────────


def test_input_head_matches_bounded_prefix_and_handles_missing_files(tmp_path: Path) -> None:
    meta = _synth_meta(
        "synth-head",
        params=[{"name": "skip_aux", "type": "bool", "default": False, "core": True}],
        inputs=[{"role": "spectra", "type": "file", "extensions": [".dat"]}],
        steps_decl={
            "inputs": {"spectra": {"suffixes": [".dat"]}},
            "steps": [
                {
                    "args": [
                        "binary",
                        "switch:-x=skip_aux",
                        {
                            "when": {
                                "skip_aux": False,
                                "input_head": {"group": "spectra", "contains": "ALT_FORMAT", "max_bytes": 64},
                            },
                            "args": ["const:-x"],
                        },
                        "input:spectra",
                    ],
                },
            ],
            "chain": "none",
        },
    )
    spec = _load_synth_pack(tmp_path, "synth-head", meta)
    out = tmp_path / "out"
    out.mkdir()

    # Marker within max_bytes triggers -x when skip_aux is False.
    f_marked = tmp_path / "marked.dat"
    f_marked.write_text("#ALT_FORMAT generated header\nBODY\n", encoding="utf-8")
    assert spec.build_command({"binary_path": "bin"}, (f_marked,), out) == ["bin", "-x", str(f_marked)]

    # When skip_aux is already True, -x is emitted only once.
    argv_skip = spec.build_command({"binary_path": "bin", "skip_aux": True}, (f_marked,), out)
    assert argv_skip == ["bin", "-x", str(f_marked)]

    # Marker beyond max_bytes is NOT read (proves bounded reader).
    f_late = tmp_path / "late.dat"
    f_late.write_text(("A" * 128) + "ALT_FORMAT\n", encoding="utf-8")
    assert spec.build_command({"binary_path": "bin"}, (f_late,), out) == ["bin", str(f_late)]

    # Non-existent synthetic file path returns False cleanly instead of crashing.
    f_ghost = tmp_path / "ghost.dat"
    assert spec.build_command({"binary_path": "bin"}, (f_ghost,), out) == ["bin", str(f_ghost)]


@pytest.mark.parametrize(
    "bad_head",
    [
        {"group": "spectra"},
        {"contains": "MARKER"},
        {"group": "spectra", "contains": ""},
        {"group": "spectra", "contains": "M", "max_bytes": 0},
        {"group": "spectra", "contains": "M", "max_bytes": -5},
        {"group": "spectra", "contains": "M", "max_bytes": True},
        {"group": "spectra", "contains": "M", "max_bytes": 2_000_000},
        {"group": "spectra", "contains": "M", "extra_k": 1},
        {"group": "undeclared_group", "contains": "M"},
    ],
)
def test_input_head_schema_rejects_invalid_clauses(bad_head: dict[str, Any]) -> None:
    meta = _synth_meta(
        "synth-bad-ih",
        params=[{"name": "opt_a", "type": "bool", "default": False, "core": True}],
        inputs=[{"role": "spectra", "type": "file", "extensions": [".dat"]}],
        steps_decl={
            "inputs": {"spectra": {"suffixes": [".dat"]}},
            "steps": [
                {
                    "args": [
                        "binary",
                        "switch:-a=opt_a",
                        {"when": {"input_head": bad_head}, "args": ["const:-x"]},
                        "input:spectra",
                    ],
                },
            ],
            "chain": "none",
        },
    )
    assert pack_schema.meta_problems(meta, origin="builtin")


def test_input_head_works_on_step_level_when(tmp_path: Path) -> None:
    meta = _synth_meta(
        "synth-step-head",
        params=[{"name": "tag", "type": "str", "default": "v1", "core": True}],
        inputs=[{"role": "spectra", "type": "file", "extensions": [".dat"]}],
        steps_decl={
            "inputs": {"spectra": {"suffixes": [".dat"]}},
            "steps": [
                {
                    "when": {"input_head": {"group": "spectra", "contains": "NEEDS_PRE", "max_bytes": 64}},
                    "args": ["binary", "const:--prep", "input:spectra"],
                },
                {"args": ["binary", "flag:--tag=str:tag", "input:spectra"]},
            ],
            "chain": "bash",
        },
    )
    spec = _load_synth_pack(tmp_path, "synth-step-head", meta)
    f_plain = tmp_path / "plain.dat"
    f_plain.write_text("NORMAL\n", encoding="utf-8")
    f_pre = tmp_path / "pre.dat"
    f_pre.write_text("#NEEDS_PRE\n", encoding="utf-8")

    assert spec.build_command({"binary_path": "bin"}, (f_plain,), tmp_path) == ["bin", "--tag", "v1", str(f_plain)]
    plan = spec.build_command({"binary_path": "bin"}, (f_pre,), tmp_path)
    assert [step.argv for step in plan.steps] == [
        ("bin", "--prep", str(f_pre)),
        ("bin", "--tag", "v1", str(f_pre)),
    ]


def _head_guard_meta() -> dict[str, Any]:
    return _synth_meta(
        "synth-head-guard",
        params=[{"name": "tag", "type": "str", "default": "v1", "core": True}],
        inputs=[{"role": "spectra", "type": "file", "extensions": [".dat"]}],
        steps_decl={
            "inputs": {"spectra": {"suffixes": [".dat"]}},
            "build_guards": [
                {
                    "code": "NO_MARKER",
                    "when": {"input_head": {"group": "spectra", "contains": "FORBIDDEN", "max_bytes": 64}},
                    "error": "input",
                    "message": "marker found in {spectra_names}",
                },
            ],
            "steps": [{"args": ["binary", "opt:--tag=str:tag", "input:spectra"]}],
            "chain": "none",
        },
    )


def test_input_head_guard_fails_closed_on_unreadable_or_non_regular_inputs(tmp_path: Path) -> None:
    spec = _load_synth_pack(tmp_path, "synth-head-guard", _head_guard_meta())
    out = tmp_path / "out"
    plain = tmp_path / "plain.dat"
    plain.write_text("NORMAL\n", encoding="utf-8")
    assert spec.build_command({"binary_path": "bin"}, (plain,), out) == ["bin", "--tag", "v1", str(plain)]
    marked = tmp_path / "marked.dat"
    marked.write_text("FORBIDDEN\n", encoding="utf-8")
    with pytest.raises(InputError, match=r"\[NO_MARKER\]: marker found in \['marked.dat'\]"):
        spec.build_command({"binary_path": "bin"}, (marked,), out)

    ghost = tmp_path / "ghost.dat"
    as_dir = tmp_path / "dir.dat"
    as_dir.mkdir()
    fifo = tmp_path / "pipe.dat"
    os.mkfifo(fifo)
    for bad in (ghost, as_dir, fifo):
        with pytest.raises(InputError, match="NO_MARKER"):
            spec.build_command({"binary_path": "bin"}, (bad,), out)


def test_referenced_declarations_credits_extra_token_outdir_and_input_head() -> None:
    adapter = {
        "kind": "steps",
        "keep_null": ["flag_p"],
        "inputs": {"spectra": {"suffixes": [".dat"]}},
        "build_guards": [
            {
                "when": {"extra_token": {"param": "extra_cmdline", "matches": "--bad"}},
                "error": "input",
                "message": "blocked",
            },
        ],
        "steps": [
            {
                "when": {"input_head": {"group": "spectra", "contains": "HDR"}},
                "args": [
                    "binary",
                    "switch:--f=flag_p",
                    {"outdir": "--temp=work_dir", "default": "sub"},
                ],
            },
        ],
    }
    used_params, used_inputs = steps.referenced_declarations(adapter)
    assert used_params == {"extra_cmdline", "flag_p", "work_dir"}
    assert used_inputs == {"spectra"}
