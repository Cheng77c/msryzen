"""Stopped conversion reports retain their explicit execution result."""
import json

import pytest

from tests.service.test_transition_streaming import source_table
from topdown_agent.service import library_conversion as conversion


@pytest.mark.parametrize("reason", ["cpu_limit", "wall_clock_limit", "memory_insufficient",
    "disk_insufficient", "reader_unbounded", "cancelled", "failed"])
@pytest.mark.parametrize("checkpoint", [False, True])
def test_stopped_report_has_false_ok(tmp_path, monkeypatch, reason, checkpoint):
    output = tmp_path / "converted.tsv"
    if checkpoint:
        source = source_table(tmp_path)
        monkeypatch.setattr(conversion, "_BATCH_ROWS", 1)
        with pytest.raises(RuntimeError, match="ordinary interruption"):
            conversion.convert_library(source, output, on_progress=lambda _: (
                _ for _ in ()).throw(RuntimeError("ordinary interruption")))
    report = conversion.stopped_report(output, reason, "original detail")
    assert report.get("ok") is False, report
    assert report["status"] == ("cancelled" if reason == "cancelled" else "failed")
    assert report["stop_reason"] == reason and report["error"] == "original detail"
    assert report["rows"] == int(checkpoint) and report["resumable"] is checkpoint
    if checkpoint:
        assert "resume=true" in report["next_action"]
        assert json.loads((conversion.state_dir(output) / "progress.json").read_text()) == report
