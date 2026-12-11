"""R1 review red tests for MI: DoS bounds, registered data roots, echo sanitization, and edge cases."""
from __future__ import annotations

import fnmatch
import time
from pathlib import Path

import pytest

from tests.service.executors.test_steps_md_r1 import make_thread_store, seed_thread, state_env
from tests.service.packs.test_input_rules import load_synth, unwrap_body
from tests.service.packs.test_input_rules_mi import _ann_unique_spec, _experiments_spec
from topdown_agent.service import checks, input_rules, input_rules_checks, input_rules_lists
from topdown_agent.service.models import InputError, ParamError

# ── P1 DoS: cumulative budget, entry/input/comparison caps ───────────────────


def test_r1_p1_list_params_cumulative_regex_budget_prevents_linear_dos(tmp_path: Path) -> None:
    """Repeated moderately slow entries must hit the cumulative time budget instead of scaling linearly."""
    spec = load_synth(
        tmp_path / "pack-r1-dos-cum",
        tool_id="demo-r1-dos-cum",
        inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "exists": "none"}],
        params=[{"name": "items", "type": "str_list", "default": [], "core": True}],
        extra={
            "input_rules": {
                "list_params": [
                    {"param": "items", "entry_regex": r"(?:a|aa)+cd|a+bc"},
                ],
            },
        },
    )
    # Each entry takes ~0.08s backtracking branch 1 before matching branch 2 (well under the 0.25s
    # per-call timeout), so 12 entries succeed in ~1.0s without a cumulative time budget.
    payload = ["a" * 27 + "bc"] * 12
    mz = tmp_path / "r1.mzML"
    t0 = time.monotonic()
    with pytest.raises(ParamError, match=r"time budget|timed out"):
        checks.validate_inputs(spec, (mz,), {"items": payload})
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0


def test_r1_p1_list_params_enforces_entry_input_and_comparison_caps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Excessive entry count, input count, or stem*pattern comparisons fail closed with actionable errors."""
    spec = load_synth(
        tmp_path / "pack-r1-caps",
        tool_id="demo-r1-caps",
        inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "exists": "none"}],
        params=[{"name": "globs", "type": "str_list", "default": [], "core": True}],
        extra={
            "input_rules": {
                "list_params": [
                    {"param": "globs", "coverage": {"role": "spectra"}},
                ],
            },
        },
    )
    mz_files = tuple(tmp_path / f"r{i}.mzML" for i in range(6))

    monkeypatch.setattr(input_rules_lists, "MAX_LIST_ENTRIES", 3)
    with pytest.raises(ParamError, match=r"too many entries"):
        checks.validate_inputs(spec, mz_files[:1], {"globs": ["r*", "a*", "b*", "c*"]})

    monkeypatch.setattr(input_rules_lists, "MAX_LIST_ENTRIES", 100)
    monkeypatch.setattr(input_rules_lists, "MAX_COVERAGE_INPUTS", 4)
    with pytest.raises(ParamError, match=r"too many inputs"):
        checks.validate_inputs(spec, mz_files, {"globs": ["r*"]})

    monkeypatch.setattr(input_rules_lists, "MAX_COVERAGE_INPUTS", 100)
    monkeypatch.setattr(input_rules_lists, "MAX_COVERAGE_COMPARISONS", 10)
    with pytest.raises(ParamError, match=r"comparison limit"):
        checks.validate_inputs(spec, mz_files[:4], {"globs": ["x1", "x2", "x3"]})


# ── P1 External data roots: unique_column uses host read policy ──────────────


async def test_r1_p1_unique_column_allows_registered_external_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Annotation files under a registered external data root are readable; unregistered and symlinks fail."""
    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_TOOL_SANDBOX_DISABLED", "1")
    ws = tmp_path / "ws"
    ws.mkdir()
    reg_dir = tmp_path / "reg_ann"
    reg_dir.mkdir()
    unreg_dir = tmp_path / "unreg_ann"
    unreg_dir.mkdir()

    p1 = reg_dir / "p1.txt"
    p2_ok = reg_dir / "p2_ok.txt"
    p2_dup = reg_dir / "p2_dup.txt"
    p_unreg = unreg_dir / "p_unreg.txt"
    p1.write_text("126 s1\n127N s2\n", encoding="utf-8")
    p2_ok.write_text("126 s3\n127N s4\n", encoding="utf-8")
    p2_dup.write_text("126 s1\n127N s4\n", encoding="utf-8")
    p_unreg.write_text("126 s5\n", encoding="utf-8")

    store = await make_thread_store(tmp_path)
    try:
        await seed_thread(store, "t-mi-ext", ws)
        await store.add_data_roots("t-mi-ext", [str(reg_dir.resolve())])
    finally:
        await store.close()

    spec = _ann_unique_spec(tmp_path, tool_id="demo-r1-ext", base="absolute", mode="path")
    mz = ws / "a.mzML"

    # Distinct annotation files inside registered external data root pass.
    checks.validate_inputs(
        spec,
        (mz,),
        {
            "perform_isoquant": True,
            "annotation_by_group": [f"g1={p1}", f"g2={p2_ok}"],
            "_workspace_root": str(ws),
        },
    )

    # Duplicate across registered external data root files is detected with exact message.
    with pytest.raises(InputError) as exc_dup:
        checks.validate_inputs(
            spec,
            (mz,),
            {
                "perform_isoquant": True,
                "annotation_by_group": [f"g1={p1}", f"g2={p2_dup}"],
                "_workspace_root": str(ws),
            },
        )
    assert unwrap_body(str(exc_dup.value), "demo-r1-ext") == (
        f"ionquant annotation_by_group: sample name 's1' is in both {p1} and {p2_dup}; "
        "FragPipe requires annotation sample names to be unique across plexes"
    )

    # Unregistered external directory and symlinks pointing to registered roots are still refused.
    sym_to_reg = ws / "link_to_reg.txt"
    sym_to_reg.symlink_to(p2_ok)
    for bad in (p_unreg, sym_to_reg):
        with pytest.raises(InputError, match=r"cannot inspect"):
            checks.validate_inputs(
                spec,
                (mz,),
                {
                    "perform_isoquant": True,
                    "annotation_by_group": [f"g1={p1}", f"g2={bad}"],
                    "_workspace_root": str(ws),
                },
            )


# ── P1 Echo sanitization: strip ANSI/control chars and cap length ────────────


def test_r1_p1_unique_column_sanitizes_and_caps_echoed_duplicate_value(tmp_path: Path) -> None:
    """Duplicate column values echoed in error messages strip ANSI/control chars and cap length."""
    spec = _ann_unique_spec(tmp_path, tool_id="demo-r1-echo", base="absolute")
    ann = tmp_path / "ann"
    ann.mkdir()
    p1 = ann / "p1.txt"
    p2 = ann / "p2.txt"
    evil = "\x1b[31m" + "S" * 500 + "\x07\x1b[0m"
    p1.write_text(f"126 {evil}\n", encoding="utf-8")
    p2.write_text(f"126 {evil}\n", encoding="utf-8")
    mz = tmp_path / "a.mzML"

    with pytest.raises(InputError) as exc_info:
        checks.validate_inputs(
            spec,
            (mz,),
            {"perform_isoquant": True, "annotation_by_group": [f"g1={p1}", f"g2={p2}"]},
        )
    msg = str(exc_info.value)
    assert "\x1b" not in msg
    assert "\x07" not in msg
    assert "[31m" not in msg
    assert "..." in msg
    assert len(msg) < 600


# ── P2 Exact 1 MiB boundary and cross-file count / total-bytes limits ────────


def test_r1_p2_unique_column_allows_exact_1mib_and_rejects_1mib_plus_1(tmp_path: Path) -> None:
    """Default max_bytes (1 MiB) accepts a file of exactly 1 MiB and rejects 1 MiB + 1 byte."""
    spec = _ann_unique_spec(tmp_path, tool_id="demo-r1-1mib", base="absolute")
    ann = tmp_path / "ann"
    ann.mkdir()
    limit = input_rules_checks.HEAD_CONTAINS_MAX_BYTES
    header_a = b"126 s1\n"
    pad_a = b"#" + b"x" * (limit - len(header_a) - 2) + b"\n"
    exact_1mib = ann / "exact.txt"
    exact_1mib.write_bytes(header_a + pad_a)
    assert exact_1mib.stat().st_size == limit

    other = ann / "other.txt"
    other.write_text("126 s2\n", encoding="utf-8")
    mz = tmp_path / "a.mzML"

    # Exactly 1 MiB passes without off-by-one refusal.
    checks.validate_inputs(
        spec,
        (mz,),
        {"perform_isoquant": True, "annotation_by_group": [f"g1={exact_1mib}", f"g2={other}"]},
    )

    # 1 MiB + 1 byte fails closed.
    over_1mib = ann / "over.txt"
    over_1mib.write_bytes(header_a + pad_a + b"y")
    assert over_1mib.stat().st_size == limit + 1
    with pytest.raises(InputError, match=r"max_bytes"):
        checks.validate_inputs(
            spec,
            (mz,),
            {"perform_isoquant": True, "annotation_by_group": [f"g1={over_1mib}", f"g2={other}"]},
        )


def test_r1_p2_unique_column_enforces_cross_file_count_and_total_bytes_caps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """unique_column refuses excessive distinct file count and excessive cumulative bytes across files."""
    spec = _ann_unique_spec(tmp_path, tool_id="demo-r1-uc-caps", base="absolute")
    ann = tmp_path / "ann"
    ann.mkdir()
    files = []
    for idx in range(4):
        f = ann / f"p{idx}.txt"
        f.write_text(f"126 sample_{idx}_" + "x" * 40 + "\n", encoding="utf-8")
        files.append(f)
    mz = tmp_path / "a.mzML"
    entries = [f"g{i}={f}" for i, f in enumerate(files)]

    monkeypatch.setattr(input_rules_lists, "MAX_UNIQUE_COLUMN_FILES", 2)
    with pytest.raises(InputError, match=r"too many files"):
        checks.validate_inputs(spec, (mz,), {"perform_isoquant": True, "annotation_by_group": entries})

    monkeypatch.setattr(input_rules_lists, "MAX_UNIQUE_COLUMN_FILES", 100)
    monkeypatch.setattr(input_rules_lists, "MAX_UNIQUE_COLUMN_TOTAL_BYTES", 100)
    with pytest.raises(InputError, match=r"total bytes"):
        checks.validate_inputs(spec, (mz,), {"perform_isoquant": True, "annotation_by_group": entries})


# ── P2 strip: false, both timeout branches, non-list, and non-str entries ────


def test_r1_p2_list_params_strip_false_preserves_pattern_whitespace(tmp_path: Path) -> None:
    """strip: false must not silently strip the captured pattern group."""
    spec = load_synth(
        tmp_path / "pack-r1-strip",
        tool_id="demo-r1-strip",
        inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "exists": "none"}],
        params=[{"name": "rules", "type": "str_list", "default": [], "core": True}],
        extra={
            "input_rules": {
                "list_params": [
                    {
                        "param": "rules",
                        "strip": False,
                        "entry_regex": r"k:(?P<pattern>.+)",
                        "coverage": {"role": "spectra", "message": "missed {unmatched}"},
                    },
                ],
            },
        },
    )
    plain = tmp_path / "foo.mzML"
    spaced = tmp_path / " foo.mzML"

    # With strip: false, captured pattern " foo" matches " foo" and must NOT match "foo".
    checks.validate_inputs(spec, (spaced,), {"rules": ["k: foo"]})
    with pytest.raises(ParamError) as exc_miss:
        checks.validate_inputs(spec, (plain,), {"rules": ["k: foo"]})
    assert unwrap_body(str(exc_miss.value), "demo-r1-strip") == "missed ['foo']"


def test_r1_p2_list_params_timeout_branches_non_list_and_non_string_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both entry_regex and strip_suffix_regex timeout branches, non-list, and non-str entries fail closed."""
    spec_exp, tool_id = _experiments_spec(tmp_path)
    fa = tmp_path / "db.fasta"
    r1 = tmp_path / "interact-r1.pep.xml"

    # Non-list param value fails closed.
    with pytest.raises(InputError, match=r"expected a list"):
        input_rules.validate_pack_inputs(spec_exp, (r1, fa), {"experiments": "A=r1*"}, step=tool_id)

    # Non-string element fails closed via format_message.
    with pytest.raises(InputError) as exc_non_str:
        input_rules.validate_pack_inputs(spec_exp, (r1, fa), {"experiments": [123]}, step=tool_id)
    assert "entry '123':" in unwrap_body(str(exc_non_str.value), tool_id)

    # entry_regex single-call timeout branch.
    spec_entry_to = load_synth(
        tmp_path / "pack-r1-to-entry",
        tool_id="demo-r1-to-entry",
        inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "exists": "none"}],
        params=[{"name": "items", "type": "str_list", "default": [], "core": True}],
        extra={"input_rules": {"list_params": [{"param": "items", "entry_regex": r"(?:a|aa)+cd|a+bc"}]}},
    )
    monkeypatch.setattr(input_rules_lists, "LIST_VALIDATION_BUDGET_SECONDS", 0.05)
    with pytest.raises(ParamError, match=r"timed out|time budget"):
        checks.validate_inputs(spec_entry_to, (tmp_path / "r1.mzML",), {"items": ["a" * 35 + "X"]})

    # strip_suffix_regex timeout branch.
    spec_suf_to = load_synth(
        tmp_path / "pack-r1-to-suf",
        tool_id="demo-r1-to-suf",
        inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "exists": "none"}],
        params=[{"name": "globs", "type": "str_list", "default": [], "core": True}],
        extra={
            "input_rules": {
                "list_params": [
                    {
                        "param": "globs",
                        "coverage": {"role": "spectra", "strip_suffix_regex": r"(?:a|aa)+cd"},
                    },
                ],
            },
        },
    )
    evil_stem = tmp_path / ("a" * 30 + "X.mzML")
    with pytest.raises(ParamError, match=r"timed out|time budget"):
        checks.validate_inputs(spec_suf_to, (evil_stem,), {"globs": ["*"]})


# ── R2 P1: entry/glob length caps, outer glob precompile, inner deadline ─────


def test_r2_p1_list_params_rejects_oversized_entries_and_globs_fast(tmp_path: Path) -> None:
    """Oversized entries and globs (e.g. 40 x 5KB globs) fail closed immediately instead of burning CPU."""
    spec = load_synth(
        tmp_path / "pack-r2-len",
        tool_id="demo-r2-len",
        inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "exists": "none"}],
        params=[{"name": "rules", "type": "str_list", "default": [], "core": True}],
        extra={
            "input_rules": {
                "list_params": [
                    {
                        "param": "rules",
                        "entry_regex": r"[A-Za-z0-9_]+=(?P<pattern>.+)",
                        "coverage": {"role": "spectra"},
                    },
                ],
            },
        },
    )
    mz = tmp_path / "run_alpha_beta_gamma.mzML"

    # 40 x 5KB globs: must be rejected immediately by entry length cap, well under 1.0s.
    big_globs = [f"g{i}=" + ("*a" * 2500) + "z" for i in range(40)]
    t0 = time.monotonic()
    with pytest.raises(ParamError, match=r"entry length|exceeds limit"):
        checks.validate_inputs(spec, (mz,), {"rules": big_globs})
    assert time.monotonic() - t0 < 1.0

    # Entry within entry-length cap (<= 512) whose extracted glob exceeds glob cap (> 256) fails closed.
    over_glob = "g=" + ("a" * 300)
    with pytest.raises(ParamError, match=r"glob pattern length|exceeds limit"):
        checks.validate_inputs(spec, (mz,), {"rules": [over_glob]})


def test_r2_p1_coverage_precompiles_globs_once_and_enforces_inner_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Globs are translated once outside the input loop and inner iterations enforce deadline."""
    spec = load_synth(
        tmp_path / "pack-r2-glob",
        tool_id="demo-r2-glob",
        inputs=[{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "exists": "none"}],
        params=[{"name": "globs", "type": "str_list", "default": [], "core": True}],
        extra={
            "input_rules": {
                "list_params": [{"param": "globs", "coverage": {"role": "spectra"}}],
            },
        },
    )
    inputs = tuple(tmp_path / f"run{i}.mzML" for i in range(5))

    # 1) Precompile once per distinct glob (3 calls, not 5 * 3 = 15).
    calls: list[str] = []
    real_translate = fnmatch.translate

    def _counting_translate(pat: str) -> str:
        calls.append(pat)
        return real_translate(pat)

    monkeypatch.setattr(fnmatch, "translate", _counting_translate)
    checks.validate_inputs(spec, inputs, {"globs": ["run0", "run1", "run*"]})
    assert len(calls) == 3

    # 2) Inner-loop deadline enforced on a single input across multiple globs (deterministic clock).
    monkeypatch.setattr(fnmatch, "translate", real_translate)
    ticks = iter([0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 10.0, 10.0, 10.0])
    monkeypatch.setattr(input_rules_lists.time, "monotonic", lambda: next(ticks, 10.0))
    with pytest.raises(ParamError, match=r"time budget|timed out"):
        checks.validate_inputs(spec, (inputs[0],), {"globs": ["nope1", "nope2", "nope3", "nope4", "nope5"]})

    # 3) glob_re.match TimeoutError is caught fail-closed and receives bounded remaining timeout.
    monkeypatch.setattr(input_rules_lists.time, "monotonic", time.monotonic)
    monkeypatch.setattr(input_rules_lists, "LIST_VALIDATION_BUDGET_SECONDS", 0.05)
    seen_timeouts: list[float] = []

    class _SlowGlob:
        def match(self, _text: str, *, timeout: float | None = None) -> None:
            assert timeout is not None
            seen_timeouts.append(timeout)
            raise TimeoutError("simulated glob timeout")

    monkeypatch.setattr(input_rules_lists.regex, "compile", lambda _pat: _SlowGlob())
    with pytest.raises(ParamError, match=r"timed out"):
        checks.validate_inputs(spec, (inputs[0],), {"globs": ["run*"]})
    assert seen_timeouts and 0 < seen_timeouts[0] <= 0.05 + 1e-6
