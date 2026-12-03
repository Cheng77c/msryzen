"""pepXML root closure checks shared by iProphet and PTMProphet."""
from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import threading

import pytest

from topdown_agent.service import checks
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS, _pepxml_tail_closed


_DOCUMENT = b"<msms_pipeline_analysis><msms_run_summary/></msms_pipeline_analysis>"


def _count_tail_steps(tail: bytes) -> tuple[bool, int]:
    """Count Python line events in _pepxml_tail_closed to check linear scaling without wall clocks."""
    steps = 0

    def trace(_frame, event, _arg):
        nonlocal steps
        if event == "line":
            steps += 1
        return trace

    previous = sys.gettrace()
    sys.settrace(trace)
    try:
        closed = _pepxml_tail_closed(tail)
    finally:
        sys.settrace(previous)
    return closed, steps


@pytest.mark.parametrize("tool", ["iprophet", "ptmprophet"])
async def test_unclosed_comment_returns_invalid_input_without_stalling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str,
) -> None:
    from tests import _trust_doubles
    from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
    from topdown_agent.service.service import ToolService

    small_tail = _DOCUMENT + b"<!--x-->" * 100 + b"<!--cut"
    large_tail = _DOCUMENT + b"<!--x-->" * 200 + b"<!--cut"
    pep = tmp_path / "truncated.pep.xml"
    pep.write_bytes(small_tail)
    assert pep.stat().st_size == 875

    small_closed, small_steps = _count_tail_steps(small_tail)
    large_closed, large_steps = _count_tail_steps(large_tail)
    assert small_closed is False and large_closed is False
    assert small_steps > 0 and large_steps <= small_steps * 3

    _trust_doubles.confirm(monkeypatch, tmp_path / "trust", _trust_doubles.STAND_IN)
    service = ToolService(ToolServiceConfig(binaries={
        tool: ToolBinaryConfig(binary=_trust_doubles.STAND_IN)}))
    loop = asyncio.get_running_loop()
    loop_thread = threading.current_thread()
    entered = asyncio.Event()
    release = threading.Event()
    worker_threads: list[threading.Thread] = []
    orig_validate = checks.validate_inputs

    def gated_validate(*args, **kwargs):
        current = threading.current_thread()
        worker_threads.append(current)
        loop.call_soon_threadsafe(entered.set)
        if current is not loop_thread:
            assert release.wait(timeout=30), "Event loop did not release worker thread"
        return orig_validate(*args, **kwargs)

    monkeypatch.setattr(checks, "validate_inputs", gated_validate)
    validation = asyncio.create_task(service.validate(tool, [str(pep)]))
    await asyncio.wait_for(entered.wait(), timeout=30)
    loop_ticked = asyncio.Event()
    loop.call_soon(loop_ticked.set)
    await loop_ticked.wait()
    loop_remained_responsive = not validation.done()
    release.set()
    result = await validation

    assert worker_threads and all(t is not loop_thread for t in worker_threads)
    assert loop_remained_responsive, "Validation blocked the event loop instead of running off-loop"
    assert result.valid is False
    assert any(e.code == "INVALID_INPUT" and "closing tag" in e.message
               for e in result.errors), result


@pytest.mark.parametrize("tool", ["iprophet", "ptmprophet"])
@pytest.mark.parametrize("tail", [
    b"<!--" + b"x" * 4096 + b"-->",
    b" " * 4096,
    b"<?audit " + b"x" * 8192 + b"?>",
    (b"<!-- ok -->\r\n<?audit done?>\t" * 400),
], ids=["long-comment", "4096-spaces", "long-pi", "mixed-misc"])
def test_complete_root_before_long_xml_tail_is_accepted(
    tmp_path: Path, tool: str, tail: bytes,
) -> None:
    pep = tmp_path / "complete.pep.xml"
    pep.write_bytes(_DOCUMENT + tail)
    checks.validate_inputs(TOOL_SPECS[tool], (pep,), {})


@pytest.mark.parametrize("tool", ["iprophet", "ptmprophet"])
@pytest.mark.parametrize("padding", range(4088, 4104))
def test_tail_delimiters_can_cross_chunk_boundaries(
    tmp_path: Path, tool: str, padding: int,
) -> None:
    pep = tmp_path / "boundary.pep.xml"
    pep.write_bytes(_DOCUMENT + b"<!--tail--><?audit ok?>" + b" " * padding)
    checks.validate_inputs(TOOL_SPECS[tool], (pep,), {})


@pytest.mark.parametrize("tool", ["iprophet", "ptmprophet"])
@pytest.mark.parametrize("tail", [
    b"unexpected",
    b"<!--cut",
    b"<?cut",
    b"<!--" + b"x" * 8192,
    b"<?audit " + b"x" * 8192,
    b"<!--ok--><?audit cut",
    b"</other>",
    b"<!--unclosed>",
    b"<?unclosed>",
], ids=["text", "cut-comment", "cut-pi", "long-cut-comment", "long-cut-pi",
        "comment-cut-pi", "other-tag", "comment-cut-at-gt", "pi-cut-at-gt"])
def test_incomplete_or_non_misc_tail_is_rejected(
    tmp_path: Path, tool: str, tail: bytes,
) -> None:
    pep = tmp_path / "incomplete.pep.xml"
    pep.write_bytes(_DOCUMENT + tail)
    with pytest.raises(InputError, match="closing tag"):
        checks.validate_inputs(TOOL_SPECS[tool], (pep,), {})


@pytest.mark.parametrize("tool", ["iprophet", "ptmprophet"])
@pytest.mark.parametrize("tail", [
    b"<?audit literal <?inner ?>",
    b"<?audit literal <?inner " + b"x" * 4094 + b"?>",
    b"<?audit literal <?inner ?><!--ok-->",
    b"<!-- </msms_pipeline_analysis> -->",
    b"<!-- </msms_pipeline_analysis> </msms_pipeline_analysis> --><?audit ok?>",
    b"<?audit </msms_pipeline_analysis> literal <?inner ?>",
], ids=["pi-data-opener-94-bytes", "pi-data-opener-long", "pi-then-comment",
        "root-text-in-comment", "multiple-root-texts-in-comment", "root-text-in-pi"])
def test_complete_misc_data_uses_the_first_forward_terminator(
    tmp_path: Path, tool: str, tail: bytes,
) -> None:
    pep = tmp_path / "misc-data.pep.xml"
    pep.write_bytes(_DOCUMENT + tail)
    checks.validate_inputs(TOOL_SPECS[tool], (pep,), {})


@pytest.mark.parametrize("tool", ["iprophet", "ptmprophet"])
@pytest.mark.parametrize("tail", [
    b"?>", b"-->",
    b"<?audit <?inner ?> trailing ?>",
    b"<!--ok--> trailing -->",
    b"<!-- </msms_pipeline_analysis> -->?>",
    b"<?audit </msms_pipeline_analysis> ?>-->",
], ids=["stray-pi-end", "stray-comment-end", "first-pi-end",
        "first-comment-end", "comment-then-stray-end", "pi-then-stray-end"])
def test_stray_or_extra_misc_terminators_are_rejected(
    tmp_path: Path, tool: str, tail: bytes,
) -> None:
    pep = tmp_path / "extra-end.pep.xml"
    pep.write_bytes(_DOCUMENT + tail)
    with pytest.raises(InputError, match="closing tag"):
        checks.validate_inputs(TOOL_SPECS[tool], (pep,), {})


@pytest.mark.parametrize("tool", ["iprophet", "ptmprophet"])
@pytest.mark.parametrize("body_offset", [16 << 20, 1 << 40], ids=["16MiB", "1TiB-sparse"])
@pytest.mark.parametrize("tail", [
    b"?>", b"-->",
    b"<!--" + b"x" * (1 << 20),
    b"<?audit " + b"x" * (1 << 20),
], ids=["stray-pi-end", "stray-comment-end", "long-cut-comment", "long-cut-pi"])
def test_rejected_tail_never_reads_outside_the_1mib_window(
    tmp_path: Path, monkeypatch, tool: str, body_offset: int, tail: bytes,
) -> None:
    pep = tmp_path / "bounded.pep.xml"
    with pep.open("wb") as fh:
        fh.write(b"<msms_pipeline_analysis>")
        fh.seek(body_offset)
        fh.write(b"</msms_pipeline_analysis>" + tail)
    size = pep.stat().st_size
    original = Path.open
    reads = []

    class TailReader:
        def __init__(self, fh):
            self.fh = fh

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.fh.close()

        def seek(self, *args):
            return self.fh.seek(*args)

        def tell(self):
            return self.fh.tell()

        def read(self, length):
            offset = self.fh.tell()
            assert 0 < length <= 4096, "pepXML reads must use bounded chunks"
            assert offset >= size - (1 << 20), "pepXML read outside the 1 MiB tail window"
            data = self.fh.read(length)
            reads.append((offset, len(data)))
            assert sum(n for _, n in reads) <= 1 << 20, "pepXML exceeded its total read budget"
            return data

    def watch(path, *args, **kwargs):
        fh = original(path, *args, **kwargs)
        return TailReader(fh) if path == pep else fh

    monkeypatch.setattr(Path, "open", watch)
    with pytest.raises(InputError, match="closing tag"):
        checks.validate_inputs(TOOL_SPECS[tool], (pep,), {})
    assert reads
    assert all(a > b for (a, _), (b, _) in zip(reads, reads[1:]))


@pytest.mark.parametrize("tool", ["iprophet", "ptmprophet"])
@pytest.mark.parametrize("outside", [False, True], ids=["at-window-edge", "outside-window"])
def test_root_closure_must_fit_inside_the_1mib_tail_window(
    tmp_path: Path, tool: str, outside: bool,
) -> None:
    pep = tmp_path / "window-edge.pep.xml"
    pep.write_bytes(_DOCUMENT + b" " * ((1 << 20) - len(b"</msms_pipeline_analysis>") + outside))
    if outside:
        with pytest.raises(InputError, match="closing tag"):
            checks.validate_inputs(TOOL_SPECS[tool], (pep,), {})
    else:
        checks.validate_inputs(TOOL_SPECS[tool], (pep,), {})


@pytest.mark.parametrize("tool", ["iprophet", "ptmprophet"])
@pytest.mark.parametrize("body,complete", [
    (_DOCUMENT + b"<!-- </msms_pipeline_analysis><?audit done?>", False),
    (_DOCUMENT + b"<!-- </msms_pipeline_analysis><?audit done?>-->", True),
    (_DOCUMENT + b"<!-- data <?audit done?>", False),
    (b"<msms_pipeline_analysis><msms_run_summary/>"
     b"<!-- </msms_pipeline_analysis><?audit done?>", False),
    (_DOCUMENT + b"<?audit </msms_pipeline_analysis><!-- done -->", False),
    (b"<msms_pipeline_analysis><msms_run_summary/>"
     b"<?audit </msms_pipeline_analysis><!-- done -->", False),
    (_DOCUMENT + b"<!-- <msms_pipeline_analysis/><?audit done?>", False),
    (_DOCUMENT + b"<?audit <msms_pipeline_analysis/><!-- done -->", False),
    (_DOCUMENT + b"<!-- </msms_pipeline_analysis><?audit done?>-->"
     b"<!-- </msms_pipeline_analysis><?audit done?>", False),
    (_DOCUMENT + b"<?audit literal <?inner </msms_pipeline_analysis>"
     b"<!-- done -->", False),
    (_DOCUMENT + b"<?audit <!-- </msms_pipeline_analysis> ?>", True),
    (_DOCUMENT + b"<!-- <?audit </msms_pipeline_analysis> -->", True),
    (_DOCUMENT + b"<?audit </msms_pipeline_analysis><?inner ?>", True),
], ids=["review-r3-112-bytes", "review-r3-closed-control",
        "review-r3-without-root-text", "review-r3-without-real-root",
        "unclosed-pi", "unclosed-pi-without-real-root",
        "self-closed-root-in-comment", "self-closed-root-in-pi",
        "closed-then-unclosed-comment", "unclosed-pi-with-inner-opener",
        "comment-opener-in-pi-data", "pi-opener-in-comment-data",
        "complete-pi-with-inner-opener"])
async def test_root_text_in_misc_preserves_validation_context(
    tmp_path: Path, monkeypatch, tool: str, body: bytes, complete: bool,
) -> None:
    from tests import _trust_doubles
    from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
    from topdown_agent.service.service import ToolService
    from topdown_agent.service.specs import _pepxml_closed

    pep = tmp_path / "context.pep.xml"
    pep.write_bytes(body)
    _trust_doubles.confirm(monkeypatch, tmp_path / "trust", _trust_doubles.STAND_IN)
    service = ToolService(ToolServiceConfig(binaries={
        tool: ToolBinaryConfig(binary=_trust_doubles.STAND_IN)}))
    result = await service.validate(tool, [str(pep)])
    assert result.valid is complete, result
    if complete:
        assert not result.errors
        checks.validate_inputs(TOOL_SPECS[tool], (pep,), {})
    else:
        assert any(e.code == "INVALID_INPUT" and "closing tag" in e.message
                   for e in result.errors), result
        with pytest.raises(InputError, match="closing tag"):
            checks.validate_inputs(TOOL_SPECS[tool], (pep,), {})
    assert _pepxml_closed(pep) is complete
