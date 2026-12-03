"""P0-4 fix round 1 (opus review B1, B2, N-items; coordinator's list).

Real runner, real builders, stub programs. Each test is red on 17e3f5b5 (before the
round) and green after."""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest

from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import specs as S
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.stepplan import StepPlan
from topdown_agent.service.stepplan import run as step

CFG = ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)


def _stub(code: str, *args: str) -> StepPlan:
    return StepPlan((step([sys.executable, "-c", code, *args]),))


def _defaults(spec) -> dict:
    return {n: d.default for n, d in spec.param_defs.items() if d.default is not None}


def _inputs(*paths: Path) -> tuple[InputSpec, ...]:
    return tuple(InputSpec(path=str(p), input_type=InputType.PRIMARY, name=p.stem) for p in paths)


# ── B1: the builder's copies of input tables are not the program's products ──

def _report_dir(tmp: Path) -> Path:
    rep = tmp / "in" / "report"
    rep.mkdir(parents=True)
    (rep / "psm.tsv").write_text("Spectrum\tPeptide\tAssigned Modifications\nx.1.1.2\tPEPTIDE\t\n")
    (rep / "peptide.tsv").write_text("Peptide\tProtein\nPEPTIDE\tP1\n")
    (rep / "protein.tsv").write_text("Protein\nP1\n")
    return rep


def _mzml(tmp: Path) -> Path:
    mz = tmp / "in" / "s1" / "sample1.mzML"
    mz.parent.mkdir(parents=True)
    mz.write_text("<mzML/>")
    return mz


def _real_builder_then(base, program: str):
    """The tool's REAL builder (its copies happen), then a program that does nothing
    ... or whatever `program` says; the builder's own plan is dropped."""
    orig = base.build_command

    def build(p, i, o):
        orig(p, i, o)
        return _stub(program)
    return dataclasses.replace(base, build_command=build)


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["ionquant", "opair"])
async def test_a_program_that_writes_nothing_is_not_rescued_by_the_builders_copies(
    tmp_path: Path, name: str,
) -> None:
    rep = _report_dir(tmp_path)
    mz = _mzml(tmp_path)
    base = {"ionquant": S.TOOL_SPECS["ionquant"], "opair": S.TOOL_SPECS["opair"]}[name]
    ins = (mz, rep / "psm.tsv") if name == "ionquant" else (rep / "psm.tsv", mz, rep / "peptide.tsv")
    spec = _real_builder_then(base, "print('did nothing')")
    r = await run_tool_process(spec, _inputs(*ins), tmp_path / f"{name}_out",
                               {**_defaults(base), "binary_path": "x", "run_id": name}, CFG)
    assert r.status == "failed" and r.error_code == "OUTPUT_VALIDATION_FAILED", (r.status, r.output_files)
    assert r.output_files == ()
    assert "before the program ran" in r.error_message


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["ionquant", "opair"])
async def test_a_program_that_rewrites_the_copy_or_writes_its_table_is_a_product(
    tmp_path: Path, name: str,
) -> None:
    rep = _report_dir(tmp_path)
    mz = _mzml(tmp_path)
    base = {"ionquant": S.TOOL_SPECS["ionquant"], "opair": S.TOOL_SPECS["opair"]}[name]
    ins = (mz, rep / "psm.tsv") if name == "ionquant" else (rep / "psm.tsv", mz, rep / "peptide.tsv")
    out = tmp_path / f"{name}_out"
    target = "ion.tsv" if name == "ionquant" else "psm.tsv"        # O-Pair rewrites psm.tsv in place
    spec = _real_builder_then(
        base, f"import time; time.sleep(0.02); open(r'{out / target}','w').write('quantified\\n1\\n')")
    r = await run_tool_process(spec, _inputs(*ins), out,
                               {**_defaults(base), "binary_path": "x", "run_id": name}, CFG)
    assert r.status == "completed", r.error_message
    assert str(out / target) in r.output_files


# ── B2: tools that skip what already exists, run again in a reused directory ──

_SKIPPER = (
    "import sys, pathlib;"
    "p = pathlib.Path(sys.argv[1]);"
    "ow = any(a.lower() == '-overwrite:true' for a in sys.argv[2:]);"
    "e = p.exists() and not ow;"
    "print(f\"Target results file '{p}' exists; skipping target search.\" if e else 'Running target search');"
    "e or p.write_text('Scan\\n1\\n')"
)


@pytest.mark.asyncio
async def test_mspathfindert_rerun_in_the_same_directory_searches_again(tmp_path: Path) -> None:
    """The stub skips unless `-overwrite:true` is on its command line, as the real
    program does; the REAL builder decides whether the flag is there."""
    from tests.service.test_mspathfindert import _defaults as mspf_defaults
    from tests.service.test_mspathfindert import _seed_inputs
    base = S.TOOL_SPECS["mspathfindert"]
    spec_in, fas, ft = _seed_inputs(tmp_path)
    out = tmp_path / "mspf_out"
    orig = base.build_command

    def build(p, i, o):
        real = orig(p, i, o)
        argv = [a for st in real.steps if hasattr(st, "argv") and not getattr(st, "prepare", False)
                for a in st.argv] if hasattr(real, "steps") else list(real)
        return _stub(_SKIPPER, str(Path(o) / "sample_IcTarget.tsv"), *argv)

    spec = dataclasses.replace(base, build_command=build)
    for k in (1, 2):
        r = await run_tool_process(spec, _inputs(spec_in, fas, ft), out,
                                   {**mspf_defaults(), "run_id": f"m{k}"}, CFG)
        assert r.status == "completed", (k, r.error_code, r.error_message)


def test_overwrite_defaults_to_true_p04() -> None:
    assert S.TOOL_SPECS["mspathfindert"].param_defs["overwrite"].default is True


@pytest.mark.asyncio
async def test_a_cache_the_tool_will_not_regenerate_is_a_product_when_declared_reusable(tmp_path: Path) -> None:
    """PbfGen: 'already exists; will not re-generate', exit 0, nothing written."""
    out = tmp_path / "pbf_out"
    code = ("import pathlib; p = pathlib.Path(r'%s'); e = p.exists();"
            "print(f'{p} already exists; will not re-generate' if e else 'converting');"
            "e or p.write_bytes(b'pbf-bytes')" % (out / "s.pbf"))

    def build(p, i, o):
        return _stub(code)

    def spec_for(reuse_ok: bool):
        return dataclasses.replace(
            S.TOOL_SPECS["pbfgen"], build_command=build,
            outputs=(S.OutputDecl("*.pbf", "pbf", required=True, reuse_ok=reuse_ok),))

    first = await run_tool_process(spec_for(True), (), out, {"binary_path": "x", "run_id": "p1"}, CFG)
    assert first.status == "completed"
    second = await run_tool_process(spec_for(True), (), out, {"binary_path": "x", "run_id": "p2"}, CFG)
    assert second.status == "completed", second.error_message
    assert second.output_files == (str(out / "s.pbf"),)
    assert any("already existing" in w or "reused" in w for w in second.warnings)
    assert second.metadata["judgement"]["reused_outputs"] == ["s.pbf"]
    # Without the declaration the same rerun is the refusal it was: no silent staleness.
    third = await run_tool_process(spec_for(False), (), out, {"binary_path": "x", "run_id": "p3"}, CFG)
    assert third.status == "failed"
    # An existing but EMPTY cache is not accepted even when reuse is declared.
    (out / "s.pbf").write_bytes(b"")
    fourth = await run_tool_process(spec_for(True), (), out, {"binary_path": "x", "run_id": "p4"}, CFG)
    assert fourth.status == "failed"


def test_pbfgen_declares_its_cache_reusable() -> None:
    assert [o.reuse_ok for o in S.TOOL_SPECS["pbfgen"].outputs if o.pattern == "*.pbf"] == [True]


# ── N2: an earlier run's error file is not this run's reason ──

@pytest.mark.asyncio
async def test_an_old_error_file_in_a_reused_directory_is_not_quoted(tmp_path: Path) -> None:
    from topdown_agent.service import failure_words
    out = tmp_path / "mq"
    writes = ("import pathlib; d = pathlib.Path(r'%s') / 'combined' / 'proc'; d.mkdir(parents=True, exist_ok=True);"
              "(d / 'x.error.txt').write_text('id\\t0\\nerror\\tOLD run: disk full\\n'); raise SystemExit(3)" % out)
    quiet = "raise SystemExit(3)"
    mode = {"code": writes}
    base = dataclasses.replace(S.TOOL_SPECS["maxquant"], build_command=lambda p, i, o: _stub(mode["code"]),
                               outputs=(S.OutputDecl("never", required=False),), required_any=())
    first = await run_tool_process(base, (), out, {"binary_path": "x", "run_id": "a"}, CFG)
    assert "OLD run: disk full" in first.error_message and failure_words.MARKER in first.error_message
    mode["code"] = quiet
    second = await run_tool_process(base, (), out, {"binary_path": "x", "run_id": "b"}, CFG)
    assert second.status == "failed"
    assert "OLD run" not in second.error_message, second.error_message


# ── N3: the failure digest is bounded ──

def test_the_failure_digest_is_bounded() -> None:
    from topdown_agent.agent import adapter
    line = "- node abcd1234 (toppic) FAILED · NON_ZERO_EXIT: x · 工具原话: " + "w" * 700 + "\n    → 用 bash 读 /p/.run/status.json"
    lines = [line] * 60
    out = adapter.cap_failure_lines(lines)
    assert len(out) <= adapter.FAILURE_LINES_MAX + 1
    assert sum(len(x) for x in out) <= adapter.FAILURE_BLOCK_CHARS + 200
    assert f"另有 {60 - (len(out) - 1)} 个较早的失败节点未列出" in out[0]
    assert adapter.cap_failure_lines(lines[:3]) == lines[:3]          # short digests are untouched
    huge = ["- n\n" + "z" * 50000]
    assert len(adapter.cap_failure_lines(huge)[0]) <= adapter.FAILURE_LINE_CHARS


# ── N7: credentials in the tool's words are masked ──

SECRET_LOG = [
    "2026-10-03 ERROR - cannot fetch https://alice:hunter2@example.org/db.fasta",
    "Error: request failed token=abc123XYZ789 and password: s3cretPW",
    "ERROR api_key=sk-ABCDEFGHIJKLMNOPQRSTUV Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig",
    "FATAL: secret=\"my secret value\" AKIAABCDEFGHIJKLMNOP",
]
LEAKS = ["hunter2", "abc123XYZ789", "s3cretPW", "sk-ABCDEFGHIJKLMNOPQRSTUV", "eyJhbGciOiJIUzI1NiJ9",
         "my secret value", "AKIAABCDEFGHIJKLMNOP"]


def test_credentials_are_masked_in_the_quote() -> None:
    from types import SimpleNamespace

    from topdown_agent.service import failure_words
    words = failure_words.tool_words(SimpleNamespace(), "/nowhere", SECRET_LOG)
    assert words
    for leak in LEAKS:
        assert leak not in words, leak
    assert "alice" in words and "***" in words          # the structure stays, the secret goes


@pytest.mark.asyncio
async def test_credentials_do_not_reach_error_message_or_the_summary(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from topdown_agent.runtime.tree_builder import concise_error
    code = "import sys\n" + "".join(f"print({line!r})\n" for line in SECRET_LOG) + "sys.exit(1)"
    spec = dataclasses.replace(S.TOOL_SPECS["msconvert"] if False else S.TOOL_SPECS["opair"],
                               build_command=lambda p, i, o: _stub(code))
    r = await run_tool_process(spec, (), tmp_path / "o", {"binary_path": "x", "run_id": "s"}, CFG)
    summary = concise_error(SimpleNamespace(status="FAILED", error_code=r.error_code,
                                            error_message=r.error_message))
    for leak in LEAKS:
        assert leak not in r.error_message, leak
        assert leak not in str(summary), leak
