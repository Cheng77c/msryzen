"""P0-7: the inputs a run reads and the disk it writes to are checked before it exists (A4, A5)."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service import submit_guard

SPECTRUM = (b'<spectrum index="%d" id="scan=%d" defaultArrayLength="3">'
            b'<binaryDataArrayList count="2"><binaryDataArray encodedLength="8">'
            b'<binary>AAAAAAAAAAA=</binary></binaryDataArray></binaryDataArrayList></spectrum>')
HEAD = (b'<?xml version="1.0" encoding="utf-8"?>\n<mzML xmlns="http://psi.hupo.org/ms/mzml">'
        b'<run id="r"><spectrumList count="3">')
TAIL = b'</spectrumList></run></mzML>'


def _mzml(path: Path, *, eol: bytes = b"\n", cut: str = "") -> Path:
    body = HEAD + eol + eol.join(SPECTRUM % (i, i) for i in range(3)) + eol + TAIL + eol
    if cut == "between_spectra":          # whole spectra, then nothing
        body = HEAD + eol + eol.join(SPECTRUM % (i, i) for i in range(2)) + eol
    elif cut == "inside_array":           # cut in the middle of a binary array
        body = HEAD + eol + (SPECTRUM % (0, 0))[:-40]
    elif cut == "no_closing_tag":         # everything but the root's closing tag
        body = HEAD + eol + eol.join(SPECTRUM % (i, i) for i in range(3)) + eol + b"</spectrumList></run>"
    path.write_bytes(body)
    return path


@pytest.mark.parametrize("cut", ["between_spectra", "inside_array", "no_closing_tag"])
def test_a_truncated_mzml_is_refused_and_named(tmp_path: Path, cut: str) -> None:
    f = _mzml(tmp_path / "cut.mzML", cut=cut)
    issues = submit_guard.check_root_inputs([str(f)])
    assert [i.code for i in issues] == ["INPUT_TRUNCATED"], issues
    assert str(f) in issues[0].message


def test_a_complete_mzml_passes_with_unix_and_windows_line_endings(tmp_path: Path) -> None:
    assert submit_guard.check_root_inputs([str(_mzml(tmp_path / "lf.mzML"))]) == []
    assert submit_guard.check_root_inputs([str(_mzml(tmp_path / "crlf.mzML", eol=b"\r\n"))]) == []


def test_an_indexed_mzml_and_a_closed_mzxml_pass(tmp_path: Path) -> None:
    a = tmp_path / "idx.mzML"
    a.write_bytes(b"<indexedmzML>" + HEAD + TAIL + b"<indexList/></indexedmzML>\r\n")
    b = tmp_path / "x.mzXML"
    b.write_bytes(b"<mzXML><msRun scanCount='1'></msRun><index/></mzXML>\n")
    assert submit_guard.check_root_inputs([str(a), str(b)]) == []


def test_a_truncated_mzxml_is_refused(tmp_path: Path) -> None:
    b = tmp_path / "x.mzXML"
    b.write_bytes(b"<mzXML><msRun scanCount='3'><scan num='1'>")
    assert [i.code for i in submit_guard.check_root_inputs([str(b)])] == ["INPUT_TRUNCATED"]


def test_missing_empty_and_broken_link_are_each_their_own_answer(tmp_path: Path) -> None:
    empty = tmp_path / "empty.mzML"
    empty.write_bytes(b"")
    dangling = tmp_path / "dangling.raw"
    dangling.symlink_to(tmp_path / "gone.raw")
    issues = submit_guard.check_root_inputs([str(tmp_path / "nope.raw"), str(empty), str(dangling)])
    assert [i.code for i in issues] == ["INPUT_NOT_FOUND", "INPUT_EMPTY", "INPUT_NOT_FOUND"]


def test_a_link_to_a_good_file_is_followed(tmp_path: Path) -> None:
    real = _mzml(tmp_path / "real.mzML")
    link = tmp_path / "link.mzML"
    link.symlink_to(real)
    assert submit_guard.check_root_inputs([str(link)]) == []


def test_other_formats_are_only_checked_for_existing_and_not_empty(tmp_path: Path) -> None:
    gz = tmp_path / "a.mzML.gz"
    gz.write_bytes(b"\x1f\x8b not a closing tag")
    raw = tmp_path / "a.raw"
    raw.write_bytes(b"RAW")
    d = tmp_path / "run.d"
    d.mkdir()
    assert [i.code for i in submit_guard.check_root_inputs([str(gz), str(raw), str(d)])] == [
        "INPUT_EMPTY"]                                      # only the empty .d
    (d / "analysis.tdf").write_bytes(b"x")
    assert submit_guard.check_root_inputs([str(gz), str(raw), str(d)]) == []


# ── disk ─────────────────────────────────────────────────────────────────────

def test_the_floor_is_checked_against_free_space(tmp_path: Path) -> None:
    free = __import__("shutil").disk_usage(tmp_path).free
    ok = submit_guard.check_disk(tmp_path, [], min_free_bytes=1, probe_bytes=1024)
    assert ok == []
    low = submit_guard.check_disk(tmp_path, [], min_free_bytes=free + (1 << 40), probe_bytes=1024)
    assert [i.code for i in low] == ["DISK_LOW"]
    assert "需要约" in low[0].message and "只剩" in low[0].message and str(tmp_path) in low[0].message


def test_the_floor_grows_with_the_inputs(tmp_path: Path, monkeypatch) -> None:
    big = tmp_path / "big.raw"
    big.write_bytes(b"x" * 10)
    monkeypatch.setattr(submit_guard, "_size", lambda raw: 5 << 40)       # a 5 TB input
    low = submit_guard.check_disk(tmp_path, [str(big)], min_free_bytes=1, probe_bytes=1024)
    assert [i.code for i in low] == ["DISK_LOW"]


def test_the_probe_leaves_nothing_behind(tmp_path: Path) -> None:
    assert submit_guard.check_disk(tmp_path, [], min_free_bytes=1, probe_bytes=4096) == []
    assert list(tmp_path.iterdir()) == []


def test_a_probe_that_reads_back_zero_bytes_is_refused(tmp_path: Path, monkeypatch) -> None:
    """The quota failure the host has shown: the write "succeeds", the file is empty."""
    monkeypatch.setattr(Path, "read_bytes", lambda self: b"")
    issues = submit_guard.check_disk(tmp_path, [], min_free_bytes=1, probe_bytes=4096)
    assert [i.code for i in issues] == ["DISK_PROBE_FAILED"]
    assert "0 字节" in issues[0].message or "读回 0" in issues[0].message
    assert list(tmp_path.iterdir()) == []                   # and it cleaned up


def test_a_probe_that_reads_back_other_bytes_is_refused(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(Path, "read_bytes", lambda self: b"\x01" * 4096)
    issues = submit_guard.check_disk(tmp_path, [], min_free_bytes=1, probe_bytes=4096)
    assert [i.code for i in issues] == ["DISK_PROBE_FAILED"]
    assert "不一致" in issues[0].message


def test_a_probe_that_cannot_write_is_refused(tmp_path: Path) -> None:
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(0o500)
    try:
        if __import__("os").access(ro, __import__("os").W_OK):       # running as root
            pytest.skip("root can write anywhere")
        issues = submit_guard.check_disk(ro, [], min_free_bytes=1, probe_bytes=1024)
        assert [i.code for i in issues] == ["DISK_PROBE_FAILED"]
    finally:
        ro.chmod(0o700)


def test_the_settings_come_from_the_disk_section() -> None:
    from topdown_agent.service.models import ToolServiceConfig
    assert submit_guard.disk_settings(ToolServiceConfig()) == (
        submit_guard.DEFAULT_MIN_FREE_BYTES, submit_guard.DEFAULT_PROBE_BYTES)
    cfg = ToolServiceConfig(disk={"min_free_bytes": 7, "probe_bytes": 9})
    assert submit_guard.disk_settings(cfg) == (7, 9)
    assert submit_guard.disk_settings(None) == (
        submit_guard.DEFAULT_MIN_FREE_BYTES, submit_guard.DEFAULT_PROBE_BYTES)


def test_the_disk_section_is_read_from_the_toml(tmp_path: Path) -> None:
    from topdown_agent.service.service import ToolService
    toml = tmp_path / "tool_service.toml"
    toml.write_text("[disk]\nmin_free_bytes = 123\nprobe_bytes = 456\n")
    assert ToolService.from_config_file(toml).config.disk == {
        "min_free_bytes": 123, "probe_bytes": 456}


def test_missing_input_names_what_the_workspace_holds(tmp_path):
    ws = tmp_path / "ws"
    (ws / "数据").mkdir(parents=True)
    (ws / "数据" / "s1.mzML").write_text("x")
    asked = str(ws / "data" / "s1.mzML")
    [issue] = submit_guard.check_root_inputs([asked], workspace_root=ws)
    assert issue.code == "INPUT_NOT_FOUND" and issue.message.startswith(f"文件不存在：{asked}")
    assert "数据/" in issue.message and "same-named files: 数据/s1.mzML" in issue.message
    # without a workspace the message is what it always was
    [plain] = submit_guard.check_root_inputs([asked])
    assert plain.message == f"文件不存在：{asked}"


def test_several_missing_inputs_list_the_workspace_root_once(tmp_path):
    ws = tmp_path / "ws"
    (ws / "数据").mkdir(parents=True)
    paths = [str(ws / "x" / f"s{i}.mzML") for i in range(5)]
    issues = submit_guard.check_root_inputs(paths, workspace_root=ws)
    assert [i.message.count("workspace root holds") for i in issues] == [1, 0, 0, 0, 0]
