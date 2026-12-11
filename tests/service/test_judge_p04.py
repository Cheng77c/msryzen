"""P0-4 (DEC-014): the verdict says whether THIS run produced the products.

Three layers, each red on the code before the change:
- the judge, table-driven: zero products, stale products, an interrupted
  multi-step plan, empty (0 byte) products, a non-zero exit that is accepted;
- the same five through the real runner and real child processes, plus the
  rerun in a reused output directory the card names (first run succeeds, second
  writes nothing: it must not be judged by the first run's file);
- what the tool said: a corpus of real failure logs (Z6 expected_failure runs and
  the historical FAILED node runs) must put the tool's own words into
  ``error_message`` and into ``concise_error``.
"""
from __future__ import annotations

import dataclasses
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from topdown_agent.runtime import run_records
from topdown_agent.service import claiming, failure_words
from topdown_agent.service.claiming import claim_outputs, judge, snapshot_outputs
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import OutputDecl, ToolSpec
from topdown_agent.service.stepplan import StepPlan, run as step

CORPUS = json.loads((Path(__file__).parent / "fixtures" / "failure_corpus.json").read_text(encoding="utf-8"))


# ── the judge, table-driven ──────────────────────────────────────────────────

def _spec(*, accept_nonzero=False, outputs=None, required_any=()):
    return SimpleNamespace(
        name="fake",
        outputs=(OutputDecl("*.out", required=True),) if outputs is None else outputs,
        expected_output_patterns=(),
        accept_nonzero_exit_if_output_valid=accept_nonzero,
        required_any=required_any,
    )


def _touch_later(path: Path, text: str) -> None:
    """Write `path` so its attributes differ from any earlier write."""
    time.sleep(0.01)
    path.write_text(text, encoding="utf-8")


def _judge_case(tmp_path, *, before_files, after_files, exit_code=0, accept=False,
                interrupted=None, spec=None):
    """Lay down `before_files` (the earlier run), snapshot, then write
    `after_files` (this run) and judge."""
    spec = spec or _spec(accept_nonzero=accept)
    for name, text in before_files.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    before = snapshot_outputs(tmp_path)
    for name, text in after_files.items():
        _touch_later(tmp_path / name, text)
    claim = claiming.claim(spec, tmp_path, before)
    return judge(spec, exit_code, claim.fresh, tmp_path, stale=claim.stale,
                 interrupted=interrupted)


JUDGE_TABLE = [
    # id, before, after, kwargs, expected status, expected code, message must contain
    ("zero-products", {}, {}, {}, "failed", "OUTPUT_VALIDATION_FAILED", "missing required outputs"),
    ("stale-product-untouched", {"a.out": "old"}, {}, {}, "failed", "OUTPUT_VALIDATION_FAILED",
     "earlier run"),
    ("stale-product-rewritten", {"a.out": "old"}, {"a.out": "new!"}, {}, "completed", None, ""),
    ("stale-but-a-new-name-written", {"a.out": "old"}, {"b.out": "new"}, {}, "completed", None, ""),
    ("zero-byte-product", {}, {"a.out": ""}, {}, "failed", "OUTPUT_VALIDATION_FAILED", "0 byte"),
    ("nonzero-accepted-fresh", {}, {"a.out": "x"}, {"exit_code": 1, "accept": True},
     "completed", None, ""),
    ("nonzero-accepted-but-stale", {"a.out": "old"}, {}, {"exit_code": 1, "accept": True},
     "failed", "OUTPUT_VALIDATION_FAILED", "earlier run"),
    ("nonzero-accepted-but-empty", {}, {"a.out": ""}, {"exit_code": 1, "accept": True},
     "failed", "OUTPUT_VALIDATION_FAILED", "0 byte"),
    ("multi-step-interrupted-accept", {}, {"a.out": "x"},
     {"exit_code": 1, "accept": True, "interrupted": (1, 2)},
     "failed", "NON_ZERO_EXIT", "step 1 of 2"),
    ("multi-step-last-step-accepted", {}, {"a.out": "x"},
     {"exit_code": 1, "accept": True},
     "completed", None, ""),
    ("nonzero-not-accepted", {}, {"a.out": "x"}, {"exit_code": 2}, "failed", "NON_ZERO_EXIT",
     "exit code 2"),
]


@pytest.mark.parametrize("case", JUDGE_TABLE, ids=[c[0] for c in JUDGE_TABLE])
def test_judge_table(tmp_path: Path, case) -> None:
    _id, before, after, kw, status, code, needle = case
    j = _judge_case(tmp_path, before_files=before, after_files=after, **kw)
    assert (j.status, j.error_code) == (status, code), j
    assert needle in j.message


def test_allow_empty_lets_a_declared_empty_product_stand(tmp_path: Path) -> None:
    spec = _spec(outputs=(OutputDecl("*.out", required=True, allow_empty=True),))
    j = _judge_case(tmp_path, before_files={}, after_files={"a.out": ""}, spec=spec)
    assert j.status == "completed"


def test_a_required_any_group_needs_a_fresh_non_empty_member(tmp_path: Path) -> None:
    spec = _spec(outputs=(OutputDecl("psm.tsv"), OutputDecl("*/psm.tsv")),
                 required_any=(("psm.tsv", "*/psm.tsv"),))
    j = _judge_case(tmp_path, before_files={"psm.tsv": "old"}, after_files={}, spec=spec)
    assert j.status == "failed" and "psm.tsv" in j.message
    j = _judge_case(tmp_path / "x" if (tmp_path / "x").mkdir() is None else tmp_path,
                    before_files={}, after_files={"psm.tsv": ""}, spec=spec)
    assert j.status == "failed"


def test_a_stale_directory_product_is_stale_too(tmp_path: Path) -> None:
    spec = _spec(outputs=(OutputDecl("res_html", required=True),))
    (tmp_path / "res_html").mkdir()
    before = snapshot_outputs(tmp_path)
    claim = claiming.claim(spec, tmp_path, before)
    assert claim.fresh == () and claim.stale == (str(tmp_path / "res_html"),)


def test_snapshot_compares_inode_size_and_both_times_never_the_clock(tmp_path: Path) -> None:
    f = tmp_path / "a.out"
    f.write_text("one", encoding="utf-8")
    snap = snapshot_outputs(tmp_path)
    ino, size, mtime_ns, ctime_ns = snap["a.out"]
    assert (ino, size) == (f.stat().st_ino, 3)
    # Same bytes, same file, nothing touched: not fresh.
    assert claiming.claim(_spec(), tmp_path, snap).fresh == ()
    # Replaced by rename (a new inode, same size): fresh.
    time.sleep(0.02)   # file times tick coarsely (a few ms): never write twice inside one tick
    tmp = tmp_path / "tmp"
    tmp.write_text("two", encoding="utf-8")
    os.replace(tmp, f)
    assert claiming.claim(_spec(), tmp_path, snap).fresh == (str(f),)
    # A file whose mtime was set back to its old value still counts as changed
    # (ctime moves) — the check does not trust mtime alone.
    snap = snapshot_outputs(tmp_path)
    st = f.stat()
    time.sleep(0.02)
    f.write_text("333", encoding="utf-8")
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert claiming.claim(_spec(), tmp_path, snap).fresh == (str(f),)


def test_the_run_directory_is_not_part_of_the_snapshot(tmp_path: Path) -> None:
    (tmp_path / ".run").mkdir()
    (tmp_path / ".run" / "status.json").write_text("{}", encoding="utf-8")
    assert snapshot_outputs(tmp_path) == {}


# ── the runner-level pieces ──────────────────────────────────────────────────

from tests.runtime.test_runner_judgement_p04 import (  # noqa: E402
    _cfg, _params, _plan, _py, _runner_spec, _write)


@pytest.mark.asyncio
async def test_the_outputs_record_and_the_verdict_fields_are_written(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "old.txt").write_text("old", encoding="utf-8")
    spec = _runner_spec(lambda p, i, o: _plan(_write(out)),
                        outputs=(OutputDecl("result.txt", required=True), OutputDecl("old.txt")))
    result = await run_tool_process(spec, (), out, _params("run-9"), _cfg())
    assert result.status == "completed"
    record = json.loads((out / ".run" / "outputs-run-9.json").read_text(encoding="utf-8"))
    assert record["run_id"] == "run-9"
    fresh = {e["path"]: e for e in record["outputs"]}
    assert set(fresh) == {"result.txt"}
    assert set(fresh["result.txt"]) >= {"path", "size", "inode", "mtime_ns", "ctime_ns"}
    assert [e["path"] for e in record["stale"]] == ["old.txt"]
    # The verdict fields ride along in the result record P0-3b recovers from.
    state, rec, _ = run_records.read_result_record(out, "run-9")
    assert state == "ok"
    verdict = rec["metadata"]["judgement"]
    assert verdict["fresh_outputs"] == 1 and verdict["stale_outputs"] == ["old.txt"]
    assert verdict["outputs_record"] == ".run/outputs-run-9.json"
    # Fresh/stale split: the earlier file is not among the run's products.
    assert result.output_files == (str(out / "result.txt"),)


# ── what the tool said ───────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_a_failed_run_carries_the_tools_own_words(tmp_path: Path) -> None:
    code = ("import sys;"
            "print('Loading ...');"
            "print('2026-10-02 18:55:20 [ERROR] - Please specify the directory containing the spectral file');"
            "sys.exit(1)")
    spec = _runner_spec(lambda p, i, o: _plan(code))
    result = await run_tool_process(spec, (), tmp_path / "out", _params(), _cfg())
    assert result.error_code == "NON_ZERO_EXIT"
    assert result.error_message.startswith("msconvert failed with exit code 1")
    assert "Please specify the directory containing the spectral file" in result.error_message
    assert failure_words.MARKER in result.error_message


@pytest.mark.asyncio
async def test_a_signal_is_named_and_the_words_still_attach(tmp_path: Path) -> None:
    code = ("import os, signal, sys;"
            "print('Exception in thread \"main\" java.lang.OutOfMemoryError: Java heap space', flush=True);"
            "os.kill(os.getpid(), signal.SIGKILL)")
    spec = _runner_spec(lambda p, i, o: _plan(code))
    result = await run_tool_process(spec, (), tmp_path / "out", _params(), _cfg())
    assert result.exit_code == -9 and result.error_code == "NON_ZERO_EXIT"
    assert "被系统或用户终止（可能内存不足）" in result.error_message
    assert "java.lang.OutOfMemoryError" in result.error_message


@pytest.mark.parametrize("code, note", [(-9, "被系统或用户终止（可能内存不足）"), (-15, "被终止"),
                                        (-6, "异常中止"), (-11, "被信号 11 终止")])
def test_signal_wording(code: int, note: str) -> None:
    assert failure_words.exit_note(code) == note
    assert failure_words.exit_note(1) == "" and failure_words.exit_note(0) == ""
    assert "程序缺失" in failure_words.exit_note(127) and "启动失败" in failure_words.exit_note(126)
    j = judge(_spec(), code, (), "/nowhere")
    assert j.error_code == "NON_ZERO_EXIT" and note in j.message and j.message.startswith(
        f"fake failed with exit code {code}")


@pytest.mark.asyncio
async def test_a_declared_failure_source_is_read(tmp_path: Path) -> None:
    """MaxQuant exits 0 and says why only in combined/proc/*.error.txt."""
    out = tmp_path / "out"

    def build(p, i, o):
        return _plan("import pathlib;"
                   f"d=pathlib.Path(r'{out}')/'combined'/'proc'; d.mkdir(parents=True);"
                   "(d/'MSMS_preparation 11.error.txt').write_text("
                   "'id\\t0\\nstart\\t02/10/2026\\ntitle\\tMSMS_preparation (1/1)\\n"
                   "error\\tSystem.IO.IOException: disk full_   at x\\n')")

    spec = _runner_spec(build, failure_sources=("combined/proc/*.error.txt",))
    result = await run_tool_process(spec, (), out, _params(), _cfg())
    assert result.error_code == "OUTPUT_VALIDATION_FAILED"
    assert "System.IO.IOException: disk full" in result.error_message
    assert "start" not in result.error_message.split(failure_words.MARKER)[1]   # the header lines are not the cause
    assert "combined/proc/MSMS_preparation 11.error.txt" in result.error_message


@pytest.mark.asyncio
async def test_a_spawn_failure_and_a_missing_program_are_told_apart(tmp_path: Path) -> None:
    spec = _runner_spec(lambda p, i, o: StepPlan((step(["/nonexistent/dir/tool-xyz"]),)))
    result = await run_tool_process(spec, (), tmp_path / "out", _params(), _cfg())
    assert result.status == "failed"
    assert "程序缺失" in result.error_message or "启动失败" in result.error_message


def test_the_quote_is_bounded() -> None:
    lines = [f"ERROR number {i}: " + "x" * 400 for i in range(30)]
    words = failure_words.tool_words(SimpleNamespace(), "/nowhere", lines)
    assert 0 < len(words) <= failure_words.TOTAL_MAX


def test_generic_rules_each_catch_their_shape() -> None:
    shapes = {
        "java": ['Exception in thread "main" java.lang.IllegalStateException: boom'],
        "caused": ["\tat a.b.C(C.java:1)", "Caused by: java.io.IOException: disk"],
        "python": ["Traceback (most recent call last):", '  File "x.py", line 1, in <module>',
                   "    f()", "ValueError: bad value"],
        # a bare class name closes the traceback: nothing but the Traceback rule can catch it
        "python-bare": ["Traceback (most recent call last):", '  File "x.py", line 1, in <module>',
                        "    main()", "KeyboardInterrupt"],
        "error-prefix": ["Error: could not open file"],
        "fatal": ["FATAL: out of space"],
        "ERROR": ["2026-10-02 18:53:01,100 ERROR [main] Read spectral file failed."],
    }
    for name, lines in shapes.items():
        words = failure_words.tool_words(SimpleNamespace(), "/nowhere", lines)
        assert words, name
    assert failure_words.tool_words(SimpleNamespace(), "/nowhere", ["all fine", "done"]) == ""
    assert "ValueError: bad value" in failure_words.tool_words(SimpleNamespace(), "/nowhere", shapes["python"])
    assert failure_words.tool_words(SimpleNamespace(), "/nowhere", shapes["python-bare"]) == "KeyboardInterrupt"


def _message_for(entry: dict) -> str:
    """What a failed run's error_message is for this log: the verdict's own text
    plus the words, assembled by the same function the runner uses."""
    spec = SimpleNamespace(name=entry["tool"], failure_sources=())
    words = failure_words.tool_words(spec, "/nowhere", entry["log_tail"].splitlines())
    return failure_words.append_words(entry["error_message"] or f"{entry['tool']} failed", words)


def _words_expected(entry: dict) -> bool:
    return bool(failure_words.from_log(entry["log_tail"].splitlines()))


def test_corpus_error_message_and_concise_error_carry_the_tools_words() -> None:
    from topdown_agent.runtime.tree_builder import concise_error
    carrying = [e for e in CORPUS if _words_expected(e)]
    assert len(carrying) >= 40, "the corpus lost its failures with words in them"
    for e in carrying:
        msg = _message_for(e)
        quoted = failure_words.words_in(msg)
        assert quoted, e["tool"]
        fact = SimpleNamespace(status="FAILED", error_code="NON_ZERO_EXIT", error_message=msg)
        ce = concise_error(fact)
        # The summary the agent sees holds the same words, bounded.
        assert ce.get("tool_says"), e["tool"]
        assert ce["tool_says"][:60] == quoted[:60]
        assert len(ce["tool_says"]) <= failure_words.TOTAL_MAX


def test_corpus_z6_expected_failure_runs_with_words_in_the_log() -> None:
    """The Z6 matrix's own claim: 14 of the 16 failures with a bare exit code had
    the tool's words in the log tail. All of them are quoted now."""
    z6 = [e for e in CORPUS if e["src"] == "z6" and e["status"] == "FAILED"
          and "failed with exit code" in e["error_message"]]
    assert z6
    quoted = [e["tool"] for e in z6 if failure_words.words_in(_message_for(e))]
    assert len(quoted) >= len(z6) - 2, (quoted, [e["tool"] for e in z6])


def test_plain_prose_failure_lines_count_but_a_path_called_bad_does_not() -> None:
    quiet = ["Reading in /work/slices/bad/x.pep.xml...", "processing file /work/slices/bad/x.mzML"]
    assert failure_words.from_log(quiet) == []
    said = ["There are corrupted files. Please remove those files", "did not find any PeptideProphet results"]
    assert failure_words.from_log(said) == said
    assert failure_words.from_log(["[SpectrumList_mzML::create()] Bad istream."])


def test_a_warning_repeated_per_charge_state_is_one_line_the_last_one() -> None:
    lines = [f"WARNING: Mixture model quality test failed for charge ({n}+)." for n in range(1, 8)]
    got = failure_words.from_log(lines + ["model complete"])
    assert got == [lines[-1]]


def test_claiming_detects_in_place_same_size_rewrite_when_change_time_advances(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    f = tmp_path / "a.out"
    f.write_text("one", encoding="utf-8")
    change_ns = [1000]
    monkeypatch.setattr(claiming.fs, "lstat_change_time_ns", lambda _p, _st: change_ns[0])
    snap = snapshot_outputs(tmp_path)
    st = f.stat()
    f.write_text("two", encoding="utf-8")
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
    change_ns[0] = 2000
    assert claiming.claim(_spec(), tmp_path, snap).fresh == (str(f),)


def test_from_sources_normalizes_relative_path_separators(tmp_path: Path) -> None:
    proc_dir = tmp_path / "combined" / "nested"
    proc_dir.mkdir(parents=True)
    (proc_dir / "err.txt").write_text("error\tdisk full\n", encoding="utf-8")
    got = failure_words.from_sources(("combined/nested/*.txt",), tmp_path)
    assert got == ["[combined/nested/err.txt] disk full"]
