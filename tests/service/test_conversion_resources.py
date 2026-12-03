"""Neutral large-group and recoverable resource-stop contracts."""
import errno
import json
import sqlite3
import subprocess
import sys
import time

import pytest

from tests.service.test_transition_streaming import source_table
from topdown_agent.service import library_conversion as conversion


def test_page_headers_release_buffers_without_waiting_for_collection():
    import gc
    import tracemalloc
    from topdown_agent.service.conversion_io import _page_header

    was_enabled, was_tracing = gc.isenabled(), tracemalloc.is_tracing()
    gc.collect()
    gc.disable()
    if not was_tracing:
        tracemalloc.start()
    baseline = tracemalloc.get_traced_memory()[0]
    try:
        for _ in range(512):
            fields, size = _page_header(bytes([0x15, 0, 0x15, 0, 0x15, 0, 0]) + bytes(65529))
            assert fields == {1: 0, 2: 0, 3: 0} and size == 7
        retained = tracemalloc.get_traced_memory()[0] - baseline
    finally:
        if was_enabled:
            gc.enable()
        gc.collect()
        if not was_tracing:
            tracemalloc.stop()
    assert retained < 4 * 1024**2, {"retained_bytes": retained}


def test_large_group_streams_without_materializing_the_group(tmp_path, record_property):
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = source_table(tmp_path)
    table = pq.read_table(source).slice(0, 1)
    count = 1152
    table = pa.concat_tables([table] * count).combine_chunks()
    table = table.append_column("Annotation", pa.array(["A" * 65536] * count))
    pq.write_table(table, source, compression="zstd", use_dictionary=False,
                   data_page_size=128 * 1024, write_batch_size=8, row_group_size=count)
    del table
    info = pq.ParquetFile(source).metadata
    assert info.num_row_groups == 1 and info.row_group(0).total_byte_size > 64 * 1024**2
    output = tmp_path / "converted.tsv"
    script = """
import json, pathlib, resource, sys
import psutil, pyarrow.parquet
from topdown_agent.service import library_conversion as c
baseline = psutil.Process().memory_info().rss
print(json.dumps({'baseline': baseline, 'initial_high_water': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}), flush=True)
receipt = c.convert_library(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
print(json.dumps({'rows': receipt['output_rows']}), flush=True)
"""
    import psutil
    command = [sys.executable, "-c", script, str(source), str(output)]
    child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    baseline = json.loads(child.stdout.readline())
    peak = baseline["baseline"]
    deadline = time.monotonic() + 90
    try:
        while child.poll() is None and time.monotonic() < deadline:
            try:
                peak = max(peak, psutil.Process(child.pid).memory_info().rss)
            except psutil.NoSuchProcess:
                pass
            time.sleep(.01)
    finally:
        if child.poll() is None:
            assert psutil.Process(child.pid).cmdline() == command
            child.kill()
        stdout, stderr = child.communicate(timeout=5)
    assert child.returncode == 0, stderr
    measured = json.loads(stdout)
    measured.update(growth=peak-baseline["baseline"], **baseline)
    record_property("memory_measurement", json.dumps(measured))
    assert measured["rows"] == count
    assert measured["growth"] < 96 * 1024**2, measured
    assert conversion.verify_conversion(source, output)["verified"]


def test_empty_trailing_group_is_accepted(tmp_path):
    import pyarrow.parquet as pq

    source = source_table(tmp_path)
    table = pq.read_table(source)
    with pq.ParquetWriter(source, table.schema) as writer:
        writer.write_table(table)
        writer.write_table(table.slice(0, 0))
    assert pq.ParquetFile(source).metadata.num_row_groups == 2
    assert conversion.convert_library(source, tmp_path / "converted.tsv")["output_rows"] == 2


def test_page_allocation_failure_keeps_the_memory_stop_reason(tmp_path, monkeypatch):
    import pyarrow as pa

    source = source_table(tmp_path)

    class AllocationStop:
        def __init__(self, *_):
            pass

        def decompress(self, *_):
            raise pa.ArrowMemoryError("neutral page allocation stop")

    monkeypatch.setattr(pa, "Codec", AllocationStop)
    with pytest.raises(MemoryError) as stopped:
        conversion.convert_library(source, tmp_path / "converted.tsv")
    assert conversion.stop_reason(stopped.value) == "memory_insufficient"


@pytest.mark.parametrize("version", ["1.0", "2.0"])
@pytest.mark.parametrize("dictionary", [False, True])
def test_page_layouts_preserve_long_values(tmp_path, version, dictionary):
    import pyarrow.parquet as pq

    source = source_table(tmp_path, changes={"Annotation": ["A" * 70000, "B" * 110000]})
    table = pq.read_table(source)
    pq.write_table(table, source, data_page_version=version, use_dictionary=dictionary,
                   write_batch_size=1, data_page_size=1024)
    output = tmp_path / "converted.tsv"
    assert conversion.convert_library(source, output)["output_rows"] == 2
    assert conversion.verify_conversion(source, output)["verified"]


def test_oversized_page_reports_an_actionable_reader_stop(tmp_path, monkeypatch):
    source = source_table(tmp_path, changes={"Annotation": ["A" * 20000, "B" * 20000]})
    monkeypatch.setattr(conversion, "_ROW_GROUP_BYTES", 4096)
    with pytest.raises(ValueError) as stopped:
        conversion.convert_library(source, tmp_path / "converted.tsv")
    assert getattr(stopped.value, "stop_reason", None) == "reader_unbounded"
    assert "page" in str(stopped.value).lower() and "producer" in str(stopped.value).lower()


def full_database():
    error = sqlite3.OperationalError("neutral index space stop")
    error.sqlite_errorcode = sqlite3.SQLITE_FULL
    return error


@pytest.mark.parametrize("error,reason", [
    (MemoryError("neutral allocation stop"), "memory_insufficient"),
    (OSError(errno.ENOSPC, "neutral output space stop"), "disk_insufficient"),
    (OSError(errno.EDQUOT, "neutral quota stop"), "disk_insufficient"),
    (full_database(), "disk_insufficient"),
    (conversion.ConversionCancelled("neutral cancellation"), "cancelled"),
    (RuntimeError("neutral processing stop"), "failed"),
])
def test_stop_retains_durable_batch_and_resume_publishes_once(tmp_path, monkeypatch, error, reason):
    source = source_table(tmp_path)
    output = tmp_path / "converted.tsv"
    monkeypatch.setattr(conversion, "_BATCH_ROWS", 1)

    def stop(_):
        raise error

    with pytest.raises(type(error)):
        conversion.convert_library(source, output, on_progress=stop)
    report = json.loads((conversion.state_dir(output) / "progress.json").read_text())
    assert report.get("stop_reason") == reason, report
    assert report["rows"] == 1 and report["resumable"] and not output.exists()
    receipt = conversion.convert_library(source, output, resume=True)
    assert receipt["output_rows"] == 2 and conversion.verify_conversion(source, output)["verified"]
    published = (output.stat().st_ino, output.read_bytes())
    assert conversion.convert_library(source, output, resume=True)["verified"]
    assert (output.stat().st_ino, output.read_bytes()) == published


def test_sqlite_io_preserves_space_reason(tmp_path, monkeypatch):
    import ctypes
    from topdown_agent.service.conversion_io import Directory, SQLiteFiles

    with Directory(tmp_path) as parent, parent.temporary("index-") as directory:
        files = SQLiteFiles(directory / "index.sqlite3")
        callback = files._callback("xSync")

        def no_space(*_):
            raise OSError(errno.ENOSPC, "neutral index sync stop")

        monkeypatch.setattr(files, "xSync", no_space)
        invoke = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int)(callback)
        assert invoke(None, 0) == sqlite3.SQLITE_FULL
