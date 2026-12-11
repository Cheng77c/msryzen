"""Regression tests for M-F2 review and gate rework (message_templates, bounds, error_type, hooks)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from tests.service.packs.test_input_rules import load_synth
from tests.service.packs.test_progress_patterns import _load_progress_synth
from topdown_agent.service import checks, input_rules, message_templates
from topdown_agent.service.models import InputError, ParamError
from topdown_agent.service.packs.schema import PackMeta
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.toolpacks import ToolpackError

# ── Item 1 [P1]: msfragger-closed validate_inputs must not swallow ParamError ─


def _msfragger_fixtures(tmp_path: Path) -> tuple[Path, Path]:
    mz = tmp_path / "sample.mzML"
    mz.write_text("<mzML/>", encoding="utf-8")
    fa = tmp_path / "decoy.fasta"
    fa.write_text(">sp|P1\nACDE\n>rev_sp|P1\nEDCA\n", encoding="utf-8")
    return mz, fa


def test_msfragger_validate_inputs_raises_param_error_on_bad_fixed_mods(tmp_path: Path) -> None:
    """fixed_mods with an unknown key must raise ParamError in wrapper execution, not be swallowed."""
    from topdown_agent.service.executors import script as wrapper_exec
    mz, fa = _msfragger_fixtures(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    spec = TOOL_SPECS["msfragger-closed"]
    params = {n: p.default for n, p in spec.param_defs.items() if p.default is not None}
    params.update(
        binary_path="/opt/MSFragger-4.4.jar", database_path=str(fa),
        fixed_mods="foo = 1", _workspace_root=str(tmp_path),
    )
    with pytest.raises(ParamError):
        wrapper_exec.dry_run(spec, params, (mz,), out)


def test_msfragger_validate_inputs_raises_param_error_on_bad_extra_params(tmp_path: Path) -> None:
    """Malformed extra_params must raise ParamError in wrapper execution, not be swallowed."""
    from topdown_agent.service.executors import script as wrapper_exec
    mz, fa = _msfragger_fixtures(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    spec = TOOL_SPECS["msfragger-closed"]
    params = {n: p.default for n, p in spec.param_defs.items() if p.default is not None}
    params.update(
        binary_path="/opt/MSFragger-4.4.jar", database_path=str(fa),
        extra_params="garbage", _workspace_root=str(tmp_path),
    )
    with pytest.raises(ParamError):
        wrapper_exec.dry_run(spec, params, (mz,), out)


# ── Item 2 [P2]: message_templates validation and rendering ──────────────────


@pytest.mark.parametrize(
    ("template", "allowed"),
    [
        ("{path.__class__.__mro__}", {"path"}),
        ("{x[0]}", {"x"}),
        ("{x:>2000000000}", {"x"}),
        ("{x!r}", {"x"}),
        ("{a{b}}", {"a", "b"}),
        ("{unclosed", {"unclosed"}),
        ("stray}", set()),
        ("{}", {"x"}),
        ("{unknown}", {"path"}),
    ],
)
def test_message_templates_rejects_disallowed_syntax(template: str, allowed: set[str]) -> None:
    """validate_template rejects attribute access, indexing, format specs, conversions, nesting, and unknowns."""
    errs = message_templates.validate_template(template, allowed, field_path="test.message")
    assert errs
    assert all(e.startswith("test.message:") for e in errs)


def test_message_templates_accepts_and_renders_flat_placeholders_and_escaped_braces() -> None:
    """validate_template accepts flat {name} tokens and escaped {{}}/render_template never runs str.format."""
    tmpl = "Missing {role} at {path} (count={count}, set={{5, 10}})"
    assert message_templates.validate_template(tmpl, {"role", "path", "count"}) == []
    rendered = message_templates.render_template(tmpl, {"role": "fasta", "path": "/tmp/a.fa", "count": 0})
    assert rendered == "Missing fasta at /tmp/a.fa (count=0, set={5, 10})"
    # Disallowed syntax is never interpreted by str.format even if called directly.
    with pytest.raises(ValueError):
        message_templates.render_template("{x:>2000000000}", {"x": "a"})
    with pytest.raises(ValueError):
        message_templates.render_template("missing {ghost}", {"x": "a"})


@pytest.mark.parametrize(
    ("inputs_override", "extra_override", "match"),
    [
        (
            [
                {
                    "role": "spectra",
                    "type": "mzml",
                    "extensions": [".mzML"],
                    "exists": {"mode": "path", "message": "bad {path.__class__.__mro__}"},
                },
            ],
            {},
            "exists.message",
        ),
        (
            [
                {
                    "role": "spectra",
                    "type": "mzml",
                    "extensions": [".mzML"],
                    "required_when": {"when": {"threads": 1}, "message": "need {foo}"},
                },
            ],
            {},
            "required_when.message",
        ),
        (
            [
                {
                    "role": "spectra",
                    "type": "mzml",
                    "extensions": [".mzML"],
                    "sibling_dir": {"name": ".meta", "message": "pad {dir:>9999999}"},
                },
            ],
            {},
            "sibling_dir.message",
        ),
        (
            [{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
            {"input_rules": {"unique_basenames": {"message": "dup {name[0]}"}}},
            "unique_basenames.message",
        ),
        (
            [{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
            {"input_rules": {"reject_unmatched": {"message": "bad {name!r}"}}},
            "reject_unmatched.message",
        ),
        (
            [{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
            {
                "param_rules": {
                    "requires": [
                        {
                            "params": ["threads"],
                            "code": "BAD_TMPL",
                            "message": "bad {threads:>2000000000}",
                        },
                    ],
                },
            },
            "param_rules.requires",
        ),
    ],
)
def test_input_and_param_rule_templates_rejected_at_load_time(
    tmp_path: Path,
    inputs_override: list[dict[str, Any]],
    extra_override: dict[str, Any],
    match: str,
) -> None:
    """All input_rules and param_rules message templates are checked with message_templates at load time."""
    with pytest.raises(ToolpackError, match=match):
        load_synth(tmp_path, inputs=inputs_override, extra=extra_override)


# ── Item 3 [P2]: progress message template safety & runtime fallback ─────────


def test_progress_message_format_spec_rejected_at_load_time(tmp_path: Path) -> None:
    """Format specs like {percent:.1f} are rejected at load time so optional groups cannot crash monitor."""
    with pytest.raises(ToolpackError, match="resources.progress.patterns"):
        _load_progress_synth(
            tmp_path,
            tool_id="demo-bad-fmt",
            patterns=[{"regex": r"p=(?P<percent>\d+)?", "message": "pct {percent:.1f}"}],
        )


def test_progress_message_optional_group_and_runtime_fallback(tmp_path: Path) -> None:
    """Missing optional group renders cleanly; bypassed broken template falls back to raw line."""
    spec = _load_progress_synth(
        tmp_path,
        tool_id="demo-opt-prog",
        patterns=[
            {
                "regex": r"^step (?P<current>\d+)(?: of (?P<total>\d+))?",
                "message": "Step {current}/{total}",
            },
        ],
    )
    prog = checks.parse_progress(spec, "step 3", {}, "", 2.5)
    assert prog is not None
    assert prog.message == "Step 3/"

    # Simulate a bypassed broken template (unknown placeholder) -> must fall back to raw line, not raise.
    broken_meta = dict(spec.pack.meta)
    broken_meta["resources"] = {
        "progress": {"patterns": [{"regex": r"^step (?P<current>\d+)", "message": "bad {missing}"}]},
    }
    broken_pack = PackMeta(
        suite_id=spec.pack.suite_id,
        suite_version=spec.pack.suite_version,
        pack_rev=spec.pack.pack_rev,
        pack_schema=spec.pack.pack_schema,
        pack_key=spec.pack.pack_key,
        suite_dir=spec.pack.suite_dir,
        tool_dir=spec.pack.tool_dir,
        suite=spec.pack.suite,
        meta=MappingProxyType(broken_meta),
    )
    broken_spec = replace(spec, pack=broken_pack)
    fallback = checks.parse_progress(broken_spec, "step 7 raw line", {}, "", 3.0)
    assert fallback is not None
    assert fallback.message == "step 7 raw line"


# ── Item 4 [P2]: msalign_has_ion_blocks bounded byte and line reads ──────────


def test_msalign_has_ion_blocks_enforces_byte_and_line_caps(tmp_path: Path) -> None:
    """msalign_has_ion_blocks stops at max_bytes and ignores overlong newline-less lines."""
    beyond = tmp_path / "beyond.msalign"
    beyond.write_bytes((b"# comment\n" * 200) + b"BEGIN IONS\nID=1\nEND IONS\n")
    assert input_rules.msalign_has_ion_blocks(beyond, max_bytes=256) is False
    assert input_rules.msalign_has_ion_blocks(beyond, max_bytes=4096) is True

    overlong = tmp_path / "overlong.msalign"
    # A line exceeding max_line_bytes that ends with BEGIN IONS must NOT match as a BEGIN IONS marker.
    overlong.write_bytes((b"A" * 512) + b"BEGIN IONS\nEND IONS\n")
    assert input_rules.msalign_has_ion_blocks(overlong, max_bytes=4096, max_line_bytes=128) is False


# ── Item 5 [P2]: error_type: input | param override ──────────────────────────


def test_error_type_override_on_input_and_param_rules(tmp_path: Path) -> None:
    """Rules honor explicit error_type: input|param while keeping defaults unchanged."""
    spec = load_synth(
        tmp_path / "pack-errtype",
        tool_id="demo-errtype",
        inputs=[
            {
                "role": "spectra",
                "type": "mzml",
                "extensions": [".mzML"],
                "count": {"min": 1, "error_type": "param", "message": "spectra missing"},
                "exists": "none",
            },
        ],
        params=[
            {"name": "threads", "type": "int", "default": 1, "core": True},
            {"name": "mode", "type": "str"},
        ],
        extra={
            "param_rules": {
                "requires": [
                    {
                        "params": ["mode"],
                        "when": {"threads": {"gt": 1}},
                        "code": "NEED_MODE",
                        "error_type": "input",
                        "message": "mode needed",
                    },
                ],
            },
        },
    )
    with pytest.raises(ParamError, match="spectra missing"):
        checks.validate_inputs(spec, (), {})

    with pytest.raises(InputError, match="mode needed"):
        checks.validate_inputs(spec, (tmp_path / "a.mzML",), {"threads": 2})

    with pytest.raises(ToolpackError, match="bogus"):
        load_synth(
            tmp_path / "pack-bad-errtype",
            tool_id="demo-bad-et",
            inputs=[
                {
                    "role": "spectra",
                    "type": "mzml",
                    "extensions": [".mzML"],
                    "count": {"min": 1, "error_type": "bogus"},
                },
            ],
        )
