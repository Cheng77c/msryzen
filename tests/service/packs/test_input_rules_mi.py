"""Unit, parity, security, and load-time tests for MI list_params (B10) and unique_column (R2)."""
from __future__ import annotations

import os
import signal
from pathlib import Path
from typing import Any

import pytest

from tests.service.packs.test_input_rules import load_synth, unwrap_body
from topdown_agent.service import checks
from topdown_agent.service.models import InputError, ParamError
from topdown_agent.service.toolpacks import ToolpackError

_EXP_ENTRY_REGEX = r"(?:[A-Za-z0-9][A-Za-z0-9_.,+-]*\s*=\s*(?P<pattern>.+)|(?P<pattern>[^=]+))"


def _experiments_spec(tmp_path: Path, *, order: str = "by_slot") -> tuple[Any, str]:
    slug = order.replace("_", "-")
    tool_id = f"demo-mi-exp-{slug}"
    spec = load_synth(
        tmp_path / f"pack-exp-{slug}",
        tool_id=tool_id,
        inputs=[
            {"role": "pepxml", "type": "pepxml", "extensions": [".pepXML", ".pep.xml"], "exists": "none"},
            {"role": "fasta", "type": "fasta", "extensions": [".fasta", ".fa", ".fas"], "exists": "none"},
        ],
        params=[
            {"name": "experiments", "type": "str_list", "default": [], "core": True},
        ],
        extra={
            "input_rules": {
                "order": order,
                "list_params": [
                    {
                        "param": "experiments",
                        "entry_regex": _EXP_ENTRY_REGEX,
                        "error_type": "input",
                        "format_message": (
                            "philosopher-report {param} entry '{entry}': expected "
                            "'<experiment>=<run glob>' or '<run glob>'; an experiment name is "
                            "letters, digits and _ . , + -"
                        ),
                        "coverage": {
                            "role": "pepxml",
                            "strip_suffixes": [".mod.pep.xml", ".pep.xml", ".pepxml"],
                            "strip_prefixes": ["interact-"],
                            "strip_suffix_regex": r"_rank\d+",
                            "case_sensitive": False,
                            "prefix_boundary": True,
                            "message": (
                                "philosopher-report {param}: no entry matches run(s) "
                                "{unmatched}; entries are {entries}.{hint}"
                            ),
                            "hints": [
                                {
                                    "when": {
                                        "input_count": {"exact": 1},
                                        "entry_count": {"min": 2},
                                    },
                                    "text": (
                                        " Only one pepXML arrived: the upstream peptideprophet step "
                                        "ran with combine=true, which merges every run into one file. "
                                        "Set combine=false on that step so each run keeps its own "
                                        "interact-<run>.pep.xml."
                                    ),
                                },
                            ],
                        },
                    },
                ],
            },
        },
    )
    return spec, tool_id


def _ann_unique_spec(
    tmp_path: Path,
    *,
    tool_id: str = "demo-mi-ann",
    base: str = "absolute",
    mode: str = "file",
    unique_extra: dict[str, Any] | None = None,
) -> Any:
    unique_cfg: dict[str, Any] = {
        "column": 1,
        "max_split": 1,
        "comment_prefix": "#",
        "message": (
            "ionquant {param}: sample name '{value}' is in both {first_path} and {second_path}; "
            "FragPipe requires annotation sample names to be unique across plexes"
        ),
        **(unique_extra or {}),
    }
    return load_synth(
        tmp_path / f"pack-{tool_id}",
        tool_id=tool_id,
        inputs=[
            {"role": "spectra", "type": "mzml", "extensions": [".mzML"], "exists": "none"},
        ],
        params=[
            {"name": "perform_isoquant", "type": "bool", "default": False, "core": True},
            {"name": "annotation_by_group", "type": "str_list", "default": [], "core": True},
        ],
        extra={
            "input_rules": {
                "path_params": [
                    {
                        "param": "annotation_by_group",
                        "mode": mode,
                        "base": base,
                        "when": {"perform_isoquant": True},
                        "keyed": True,
                        "error_type": "input",
                        "format_message": "ionquant {param} entry '{entry}': expected '<group>=<file>'",
                        "message": "ionquant {param}: the file of group '{key}' does not exist: {path}",
                        "unique_column": unique_cfg,
                    },
                ],
            },
        },
    )


# ── B10: list_params entry format, glob/prefix coverage, and conditional hint ─


@pytest.mark.parametrize("order", ["by_slot", "per_input"])
def test_b10_experiments_verbatim_golden_refusal_bodies(tmp_path: Path, order: str) -> None:
    """B10 reproduces all four philosopher-report experiments refusal bodies verbatim."""
    spec, tool_id = _experiments_spec(tmp_path, order=order)
    fa = tmp_path / "db.fasta"
    r1 = tmp_path / "interact-r1.pep.xml"
    r2 = tmp_path / "interact-r2.pep.xml"
    combined = tmp_path / "interact-combined.pep.xml"

    # bad:experiment-entry-empty-pattern
    with pytest.raises(InputError) as exc_empty:
        checks.validate_inputs(spec, (r1, fa), {"experiments": ["A="]})
    assert unwrap_body(str(exc_empty.value), tool_id) == (
        "philosopher-report experiments entry 'A=': expected '<experiment>=<run glob>' "
        "or '<run glob>'; an experiment name is letters, digits and _ . , + -"
    )

    # bad:experiment-entry-malformed
    with pytest.raises(InputError) as exc_bad:
        checks.validate_inputs(spec, (r1, fa), {"experiments": ["bad name=r1*"]})
    assert unwrap_body(str(exc_bad.value), tool_id) == (
        "philosopher-report experiments entry 'bad name=r1*': expected '<experiment>=<run glob>' "
        "or '<run glob>'; an experiment name is letters, digits and _ . , + -"
    )

    # bad:experiment-matches-no-run (no hint when >1 pepXML)
    with pytest.raises(InputError) as exc_unmatched:
        checks.validate_inputs(spec, (r1, r2, fa), {"experiments": ["A=r1*"]})
    assert unwrap_body(str(exc_unmatched.value), tool_id) == (
        "philosopher-report experiments: no entry matches run(s) ['r2']; entries are ['A=r1*']."
    )

    # bad:experiment-combined-pepxml-hint (1 pepXML + >=2 entries triggers conditional hint)
    with pytest.raises(InputError) as exc_hint:
        checks.validate_inputs(spec, (combined, fa), {"experiments": ["A=r1*", "B=r2*"]})
    assert unwrap_body(str(exc_hint.value), tool_id) == (
        "philosopher-report experiments: no entry matches run(s) ['combined']; "
        "entries are ['A=r1*', 'B=r2*']. Only one pepXML arrived: the upstream peptideprophet "
        "step ran with combine=true, which merges every run into one file. Set combine=false "
        "on that step so each run keeps its own interact-<run>.pep.xml."
    )


@pytest.mark.parametrize("bad_entry", ["-A=r1*", "", "   ", "=r1*"])
def test_b10_entry_regex_rejects_malformed_edge_cases(tmp_path: Path, bad_entry: str) -> None:
    """Leading-dash names, blank entries, and missing keys before '=' fail format validation."""
    spec, tool_id = _experiments_spec(tmp_path)
    fa = tmp_path / "db.fasta"
    r1 = tmp_path / "interact-r1.pep.xml"
    with pytest.raises(InputError) as exc_info:
        checks.validate_inputs(spec, (r1, fa), {"experiments": [bad_entry]})
    assert f"entry '{bad_entry}':" in unwrap_body(str(exc_info.value), tool_id)


def test_b10_coverage_handles_stems_casefold_globs_and_boundary_prefix(tmp_path: Path) -> None:
    """Stem stripping, case-insensitive globs, and boundary-prefix matching cover valid inputs."""
    spec, tool_id = _experiments_spec(tmp_path)
    fa = tmp_path / "db.fasta"

    # Empty or None param skips validation.
    checks.validate_inputs(spec, (tmp_path / "interact-r1.pep.xml", fa), {})
    checks.validate_inputs(spec, (tmp_path / "interact-r1.pep.xml", fa), {"experiments": []})

    # Named globs with whitespace, bare globs, ranks, .mod.pep.xml, raw .pepXML, case folding.
    checks.validate_inputs(
        spec,
        (
            tmp_path / "interact-r1_rank1.pep.xml",
            tmp_path / "interact-r1_rank2.pep.xml",
            tmp_path / "interact-r2.mod.pep.xml",
            tmp_path / "Day30a_1.pepXML",
            fa,
        ),
        {"experiments": ["  A = r1 ", " B=r2* ", "day30a_*"]},
    )

    # Boundary-prefix match: a1_c matches A1, ctrl_treat_mix matches ctrl.
    checks.validate_inputs(
        spec,
        (tmp_path / "interact-a1_c.pep.xml", tmp_path / "interact-ctrl_treat_mix.pep.xml", fa),
        {"experiments": ["e=A1", "c=ctrl"]},
    )

    # Non-boundary suffix (a1x or a10_c) must NOT match A1.
    with pytest.raises(InputError) as exc_non_boundary:
        checks.validate_inputs(
            spec,
            (tmp_path / "interact-a1x.pep.xml", tmp_path / "interact-a10_c.pep.xml", fa),
            {"experiments": ["e=A1"]},
        )
    assert unwrap_body(str(exc_non_boundary.value), tool_id) == (
        "philosopher-report experiments: no entry matches run(s) ['a10_c', 'a1x']; entries are ['e=A1']."
    )


def test_b10_group_coverage_case_sensitive_when_and_param_hint(tmp_path: Path) -> None:
    """list_params supports group target, case_sensitive globs, when gating, and param-based hints."""
    spec = load_synth(
        tmp_path / "pack-mi-opts",
        tool_id="demo-mi-opts",
        inputs=[
            {"role": "reads", "type": "mzml", "extensions": [".mzML"], "exists": "none"},
            {"role": "reads_alt", "type": "mzxml", "extensions": [".mzXML"], "exists": "none"},
        ],
        params=[
            {"name": "enable_map", "type": "bool", "default": False, "core": True},
            {"name": "merged_mode", "type": "bool", "default": False, "core": True},
            {"name": "tag_globs", "type": "str_list", "default": [], "core": True},
        ],
        extra={
            "input_rules": {
                "list_params": [
                    {
                        "param": "tag_globs",
                        "when": {"enable_map": True},
                        "entry_regex": r"[A-Za-z0-9_]+:(?P<glob>[^:]+)",
                        "coverage": {
                            "group": "reads",
                            "pattern_group": "glob",
                            "case_sensitive": True,
                            "prefix_boundary": False,
                            "message": "unmatched={unmatched} count={input_count}/{entry_count}{hint}",
                            "hints": [
                                {
                                    "when": {"params": {"merged_mode": True}, "unmatched_count": {"min": 1}},
                                    "text": " (disable merged_mode)",
                                },
                            ],
                        },
                    },
                ],
            },
        },
    )
    a_mzml = tmp_path / "Alpha.mzML"
    b_mzxml = tmp_path / "Beta.mzXML"

    # Gated off by when: malformed entry is ignored.
    checks.validate_inputs(spec, (a_mzml, b_mzxml), {"enable_map": False, "tag_globs": ["bad"]})

    # Active and case-sensitive: exact case passes (uses default path.stem).
    checks.validate_inputs(
        spec,
        (a_mzml, b_mzxml),
        {"enable_map": True, "tag_globs": ["g1:Alpha*", "g2:Beta"]},
    )

    # Wrong case fails with ParamError (default error_type) and param-triggered hint.
    with pytest.raises(ParamError) as exc_case:
        checks.validate_inputs(
            spec,
            (a_mzml, b_mzxml),
            {"enable_map": True, "merged_mode": True, "tag_globs": ["g1:alpha*", "g2:Beta"]},
        )
    assert unwrap_body(str(exc_case.value), "demo-mi-opts") == "unmatched=['Alpha'] count=2/2 (disable merged_mode)"


def test_b10_format_only_and_coverage_only_modes(tmp_path: Path) -> None:
    """list_params works with entry_regex alone or coverage alone (bare globs)."""
    spec = load_synth(
        tmp_path / "pack-mi-modes",
        tool_id="demo-mi-modes",
        inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "exists": "none"}],
        params=[
            {"name": "tags", "type": "str_list", "default": [], "core": True},
            {"name": "globs", "type": "str_list", "default": [], "core": True},
        ],
        extra={
            "input_rules": {
                "list_params": [
                    {"param": "tags", "entry_regex": r"[A-Z]{2}\d+", "format_message": "bad tag '{entry}'"},
                    {"param": "globs", "coverage": {"role": "spectra", "message": "missed {unmatched}"}},
                ],
            },
        },
    )
    s1 = tmp_path / "run1.mzML"
    checks.validate_inputs(spec, (s1,), {"tags": ["AB12"], "globs": ["run*"]})

    with pytest.raises(ParamError) as exc_tag:
        checks.validate_inputs(spec, (s1,), {"tags": ["bad"]})
    assert unwrap_body(str(exc_tag.value), "demo-mi-modes") == "bad tag 'bad'"

    with pytest.raises(ParamError) as exc_glob:
        checks.validate_inputs(spec, (s1,), {"globs": ["other*"]})
    assert unwrap_body(str(exc_glob.value), "demo-mi-modes") == "missed ['run1']"


# ── R2: path_params[].unique_column cross-file uniqueness & security ─────────


def test_r2_unique_column_verbatim_ionquant_duplicate_sample_names(tmp_path: Path) -> None:
    """unique_column reproduces ionquant bad:duplicate-sample-names verbatim and allows valid sets."""
    spec = _ann_unique_spec(tmp_path, tool_id="demo-mi-ann-abs", base="absolute")
    ann = tmp_path / "ann"
    ann.mkdir()
    p1 = ann / "p1.txt"
    p2 = ann / "p2.txt"
    p3 = ann / "p3.txt"
    p1.write_text("# header comment\n\n126 a\n127N b\n128C\n", encoding="utf-8")
    p2.write_text("126 a\n127N c\n", encoding="utf-8")
    p3.write_text("# 126 a\n126 d\n127N d\n", encoding="utf-8")
    mz = tmp_path / "a.mzML"

    # Distinct across files (and repeated sample 'd' inside p3 alone, plus '# 126 a' comment) passes.
    checks.validate_inputs(
        spec,
        (mz,),
        {"perform_isoquant": True, "annotation_by_group": [f"rep={p1}", f"other={p3}"]},
    )

    # Same file referenced by two groups does not conflict with itself.
    checks.validate_inputs(
        spec,
        (mz,),
        {"perform_isoquant": True, "annotation_by_group": [f"rep={p1}", f"same={p1}"]},
    )

    # When condition inactive -> skipped even with duplicates.
    checks.validate_inputs(
        spec,
        (mz,),
        {"perform_isoquant": False, "annotation_by_group": [f"rep={p1}", f"other={p2}"]},
    )

    # Duplicate across p1 and p2 reproduces the exact refusal body with InputError.
    with pytest.raises(InputError) as exc_dup:
        checks.validate_inputs(
            spec,
            (mz,),
            {"perform_isoquant": True, "annotation_by_group": [f"rep={p1}", f"other={p2}"]},
        )
    assert unwrap_body(str(exc_dup.value), "demo-mi-ann-abs") == (
        f"ionquant annotation_by_group: sample name 'a' is in both {p1} and {p2}; "
        "FragPipe requires annotation sample names to be unique across plexes"
    )


def test_r2_unique_column_custom_sep_and_case_insensitive(tmp_path: Path) -> None:
    """unique_column supports custom delimiter and case-insensitive uniqueness."""
    spec = _ann_unique_spec(
        tmp_path,
        tool_id="demo-mi-ann-tsv",
        base="workspace",
        unique_extra={"sep": "\t", "max_split": 2, "case_sensitive": False},
    )
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "p1.tsv").write_text("126\tSample_A\textra\n", encoding="utf-8")
    (ws / "p2.tsv").write_text("126\tsample_a\textra2\n", encoding="utf-8")
    mz = ws / "a.mzML"

    with pytest.raises(InputError) as exc_ci:
        checks.validate_inputs(
            spec,
            (mz,),
            {
                "perform_isoquant": True,
                "annotation_by_group": ["g1=p1.tsv", "g2=p2.tsv"],
                "_workspace_root": str(ws),
            },
        )
    assert "sample name 'sample_a'" in unwrap_body(str(exc_ci.value), "demo-mi-ann-tsv")


@pytest.mark.skipif(not hasattr(os, "mkfifo") or not hasattr(signal, "SIGALRM"), reason="POSIX FIFO/SIGALRM only")
def test_r2_unique_column_refuses_fifo_without_blocking(tmp_path: Path) -> None:
    """unique_column uses the hardened non-blocking regular-file reader and refuses FIFOs."""
    spec = _ann_unique_spec(tmp_path, tool_id="demo-mi-fifo", base="workspace", mode="path")
    ws = tmp_path / "ws"
    ws.mkdir()
    p1 = ws / "p1.txt"
    p1.write_text("126 a\n", encoding="utf-8")
    fifo = ws / "pipe.txt"
    os.mkfifo(fifo)
    mz = ws / "a.mzML"

    def _timeout(_signum: int, _frame: object) -> None:
        raise TimeoutError("unique_column blocked on FIFO")

    prev = signal.signal(signal.SIGALRM, _timeout)
    signal.alarm(2)
    try:
        with pytest.raises(InputError) as exc_fifo:
            checks.validate_inputs(
                spec,
                (mz,),
                {
                    "perform_isoquant": True,
                    "annotation_by_group": ["g1=p1.txt", "g2=pipe.txt"],
                    "_workspace_root": str(ws),
                },
            )
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev)

    body = unwrap_body(str(exc_fifo.value), "demo-mi-fifo")
    assert "not a regular file" in body
    assert "pipe.txt" in body


def test_r2_unique_column_refuses_symlinks_and_outside_workspace(tmp_path: Path) -> None:
    """unique_column refuses leaf symlinks, parent symlinks, and outside-workspace files fail-closed."""
    spec = _ann_unique_spec(tmp_path, tool_id="demo-mi-sym", base="absolute", mode="path")
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    good = ws / "p1.txt"
    good.write_text("126 a\n", encoding="utf-8")
    secret = outside / "secret.txt"
    secret.write_text("126 b\n", encoding="utf-8")
    leaf_link = ws / "link.txt"
    leaf_link.symlink_to(secret)
    in_ws_link = ws / "in_ws_link.txt"
    in_ws_link.symlink_to(good)
    dir_link = ws / "dir_link"
    dir_link.symlink_to(outside)
    mz = ws / "a.mzML"

    # With _workspace_root: leaf symlink, dir symlink, in-workspace symlink, and outside file all fail closed.
    for target in (leaf_link, dir_link / "secret.txt", in_ws_link, secret):
        with pytest.raises(InputError) as exc_ws:
            checks.validate_inputs(
                spec,
                (mz,),
                {
                    "perform_isoquant": True,
                    "annotation_by_group": [f"g1={good}", f"g2={target}"],
                    "_workspace_root": str(ws),
                },
            )
        body = unwrap_body(str(exc_ws.value), "demo-mi-sym")
        assert "cannot inspect" in body
        assert "path refused" in body.lower()

    # Even without _workspace_root: symlinks are still refused by no-follow open.
    with pytest.raises(InputError) as exc_nows:
        checks.validate_inputs(
            spec,
            (mz,),
            {
                "perform_isoquant": True,
                "annotation_by_group": [f"g1={good}", f"g2={leaf_link}"],
            },
        )
    assert "symlink" in unwrap_body(str(exc_nows.value), "demo-mi-sym")


def test_r2_unique_column_refuses_oversized_file_fail_closed(tmp_path: Path) -> None:
    """A file exceeding max_bytes fails closed instead of silently truncating duplicates."""
    spec = _ann_unique_spec(
        tmp_path,
        tool_id="demo-mi-maxbytes",
        base="workspace",
        unique_extra={"max_bytes": 16},
    )
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "small.txt").write_text("126 a\n", encoding="utf-8")
    (ws / "big.txt").write_text("126 b\n127N c\n128C a\n", encoding="utf-8")
    mz = ws / "a.mzML"

    with pytest.raises(InputError) as exc_big:
        checks.validate_inputs(
            spec,
            (mz,),
            {
                "perform_isoquant": True,
                "annotation_by_group": ["g1=small.txt", "g2=big.txt"],
                "_workspace_root": str(ws),
            },
        )
    assert "max_bytes" in unwrap_body(str(exc_big.value), "demo-mi-maxbytes")


# ── Load-time fail-closed validation (D11) ───────────────────────────────────


@pytest.mark.parametrize(
    ("slug", "input_rules_cfg", "match"),
    [
        (
            "lp-unknown-key",
            {"list_params": [{"param": "items", "entry_regex": "a", "bogus": True}]},
            "bogus",
        ),
        (
            "lp-cov-unknown-key",
            {"list_params": [{"param": "items", "coverage": {"role": "spectra", "bogus": 1}}]},
            "bogus",
        ),
        (
            "lp-hint-unknown-key",
            {
                "list_params": [
                    {
                        "param": "items",
                        "coverage": {
                            "role": "spectra",
                            "hints": [{"when": {"input_count": {"exact": 1}, "bogus": 1}, "text": "hi"}],
                        },
                    },
                ],
            },
            "bogus",
        ),
        (
            "lp-undeclared-param",
            {"list_params": [{"param": "ghost", "entry_regex": ".+"}]},
            "undeclared param",
        ),
        (
            "lp-non-str-list",
            {"list_params": [{"param": "scalar", "entry_regex": ".+"}]},
            "str_list",
        ),
        (
            "lp-neither-regex-nor-cov",
            {"list_params": [{"param": "items"}]},
            r"list_params\.0:.*not valid under any",
        ),
        (
            "lp-unsafe-backref",
            {"list_params": [{"param": "items", "entry_regex": r"(\w+)=\1"}]},
            "backreferences",
        ),
        (
            "lp-ignore-case-without-regex",
            {"list_params": [{"param": "items", "ignore_case": True, "coverage": {"role": "spectra"}}]},
            "ignore_case",
        ),
        (
            "lp-pattern-group-missing",
            {
                "list_params": [
                    {
                        "param": "items",
                        "entry_regex": r"[A-Z]+",
                        "coverage": {"role": "spectra", "pattern_group": "glob"},
                    },
                ],
            },
            "pattern_group",
        ),
        (
            "lp-undeclared-role",
            {"list_params": [{"param": "items", "coverage": {"role": "missing_role"}}]},
            "undeclared input role",
        ),
        (
            "lp-unknown-group",
            {"list_params": [{"param": "items", "coverage": {"group": "missing_group"}}]},
            "unknown input group",
        ),
        (
            "lp-bad-suffix-regex",
            {"list_params": [{"param": "items", "coverage": {"role": "spectra", "strip_suffix_regex": "(unclosed"}}]},
            "strip_suffix_regex",
        ),
        (
            "lp-hint-missing-placeholder",
            {
                "list_params": [
                    {
                        "param": "items",
                        "coverage": {
                            "role": "spectra",
                            "message": "unmatched {unmatched}",
                            "hints": [{"when": {"input_count": {"exact": 1}}, "text": " hint"}],
                        },
                    },
                ],
            },
            r"must reference '\{hint\}'",
        ),
        (
            "lp-hint-placeholder-without-hints",
            {
                "list_params": [
                    {
                        "param": "items",
                        "coverage": {"role": "spectra", "message": "unmatched {unmatched}{hint}"},
                    },
                ],
            },
            r"unknown placeholder '\{hint\}'",
        ),
        (
            "lp-hint-bad-bounds",
            {
                "list_params": [
                    {
                        "param": "items",
                        "coverage": {
                            "role": "spectra",
                            "hints": [{"when": {"input_count": {"min": 3, "max": 1}}, "text": "bad"}],
                        },
                    },
                ],
            },
            "min",
        ),
        (
            "lp-hint-undeclared-param",
            {
                "list_params": [
                    {
                        "param": "items",
                        "coverage": {
                            "role": "spectra",
                            "hints": [{"when": {"params": {"nope": True}}, "text": "bad"}],
                        },
                    },
                ],
            },
            "undeclared param",
        ),
        (
            "uc-unknown-key",
            {
                "path_params": [
                    {"param": "items", "keyed": True, "unique_column": {"column": 1, "bogus": 1}},
                ],
            },
            "bogus",
        ),
        (
            "uc-without-keyed",
            {"path_params": [{"param": "scalar", "unique_column": {"column": 1}}]},
            r"unique_column: requires keyed: true",
        ),
        (
            "uc-with-dir-mode",
            {"path_params": [{"param": "items", "keyed": True, "mode": "dir", "unique_column": {"column": 1}}]},
            r"unique_column: cannot combine with mode 'dir'",
        ),
        (
            "uc-max-split-lt-column",
            {"path_params": [{"param": "items", "keyed": True, "unique_column": {"column": 2, "max_split": 1}}]},
            "max_split",
        ),
        (
            "uc-bad-placeholder",
            {
                "path_params": [
                    {
                        "param": "items",
                        "keyed": True,
                        "unique_column": {"column": 1, "message": "bad {nope}"},
                    },
                ],
            },
            "nope",
        ),
    ],
)
def test_mi_load_time_rejects_invalid_and_unknown_declarations(
    tmp_path: Path,
    slug: str,
    input_rules_cfg: dict[str, Any],
    match: str,
) -> None:
    """Every malformed MI declaration or unknown key fails closed at pack load time (D11)."""
    with pytest.raises(ToolpackError, match=match):
        load_synth(
            tmp_path / f"pack-{slug}",
            tool_id=f"demo-{slug}",
            inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "exists": "none"}],
            params=[
                {"name": "items", "type": "str_list", "default": [], "core": True},
                {"name": "scalar", "type": "str", "default": "", "core": True},
            ],
            extra={"input_rules": input_rules_cfg},
        )
