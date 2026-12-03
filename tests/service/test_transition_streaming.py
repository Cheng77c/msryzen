"""Neutral flat-transition fixtures exercise semantics rather than filenames."""
import csv
import importlib
import json
from pathlib import Path
import subprocess
import sys
import time

import pytest


def source_table(tmp_path, names=None, *, metadata=True, changes=None):
    import pyarrow as pa
    import pyarrow.parquet as pq
    values = {"ModifiedPeptide": ["AC(UniMod:4)DEK", "PEPTIDEK"],
              "PrecursorCharge": [2, 3], "PrecursorMz": [412.25, 500.125],
              "Tr_recalibrated": [12.5, 28.0], "ProductMz": [201.125, 301.25],
              "LibraryIntensity": [0.25, 1.0], "Decoy": [False, True]}
    values = {(names or {}).get(k, k): v for k, v in values.items()}
    values.update(changes or {})
    table = pa.table(values)
    if metadata:
        table = table.replace_schema_metadata({b"rt_unit": b"minutes"})
    source = tmp_path / "transitions.data"
    pq.write_table(table, source)
    return source


@pytest.mark.parametrize("names", [
    {"ModifiedPeptide": "Modified.Sequence", "PrecursorCharge": "Precursor.Charge",
     "PrecursorMz": "Precursor.Mz", "ProductMz": "Product.Mz",
     "Tr_recalibrated": "RT", "LibraryIntensity": "Relative.Intensity"},
    {"ModifiedPeptide": "FullUniModPeptideName", "PrecursorCharge": "Charge",
     "ProductMz": "FragmentMz", "Tr_recalibrated": "NormalizedRetentionTime",
     "LibraryIntensity": "RelativeFragmentIntensity"},
    {"ModifiedPeptide": "modified_sequence", "PrecursorCharge": "precursor_charge",
     "PrecursorMz": "precursor_mz", "ProductMz": "product_mz",
     "Tr_recalibrated": "retention_time", "LibraryIntensity": "library_intensity"},
])
def test_semantically_equivalent_headers(tmp_path, names):
    from topdown_agent.service.library_conversion import convert_library
    source = source_table(tmp_path, names)
    out = tmp_path / "export.tsv"
    receipt = convert_library(source, out, rt_unit="minutes")
    assert receipt["output_rows"] == 2
    with out.open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert rows[0]["ModifiedPeptide"] == "AC(UniMod:4)DEK"
    assert rows[1]["Decoy"] == "1"


def test_unknown_unit_is_not_an_interpretation(tmp_path):
    from topdown_agent.service.library_conversion import convert_library
    source = source_table(tmp_path, metadata=False)
    with pytest.raises(ValueError, match="unit|Unit|RT"):
        convert_library(source, tmp_path / "export.tsv", rt_unit="arbitrary")


def test_empty_required_semantics_are_reported(tmp_path):
    from topdown_agent.service.library_conversion import convert_library
    source = source_table(tmp_path, changes={"ModifiedPeptide": ["", "PEPTIDEK"]})
    with pytest.raises(ValueError, match="ModifiedPeptide"):
        convert_library(source, tmp_path / "export.tsv", rt_unit="minutes")


def test_conversion_is_an_actual_registered_agent_entry():
    from unittest.mock import MagicMock
    from topdown_agent.agent.tools import build_agent_tools
    tools = {t.name: t for t in build_agent_tools(MagicMock())}
    assert "convert_library" in tools, "conversion must be directly callable by the agent"


@pytest.mark.parametrize("problem", ["conflict", "missing_unit", "null", "empty", "unit_conflict"])
def test_semantic_conflicts_and_unit_evidence(tmp_path, problem):
    from topdown_agent.service.library_conversion import convert_library
    change = {"Product.Mz": [1., 2.]} if problem == "conflict" else {}
    if problem == "null": change["ModifiedPeptide"] = [None, "PEPTIDEK"]
    if problem == "empty": change["Tr_recalibrated"] = [None, 1.]
    source = source_table(tmp_path, metadata=problem != "missing_unit", changes=change)
    with pytest.raises(ValueError, match="ambiguous|RT|Null|numeric"):
        convert_library(source, tmp_path / "export.tsv", rt_unit="seconds" if problem == "unit_conflict" else "minutes")


def test_documented_units_and_long_annotation_are_preserved(tmp_path):
    from topdown_agent.service.library_conversion import convert_library, verify_conversion
    annotation = "annotation" * 30000
    source = source_table(tmp_path, metadata=False, changes={"Annotation": [annotation, annotation]})
    out = tmp_path / "export.tsv"
    receipt = convert_library(source, out, rt_unit="seconds", rt_basis="Producer export specification: retention time is in seconds")
    assert receipt["source_rt_unit"] == receipt["output_rt_unit"] == "seconds"
    assert verify_conversion(source, out)["verified"]
    with out.open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert rows[0]["Annotation"] == annotation and rows[0]["Tr_recalibrated"] == "12.5"


def test_space_is_checked_before_creating_conversion_data(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from topdown_agent.service import library_conversion as conversion
    source = source_table(tmp_path)
    out = tmp_path / "export.tsv"
    monkeypatch.setattr(conversion.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    with pytest.raises(OSError, match="space insufficient"):
        conversion.convert_library(source, out)
    assert not out.exists() and not conversion.state_dir(out).exists()


def test_large_row_group_requires_a_bounded_producer_export(tmp_path, monkeypatch):
    from topdown_agent.service import library_conversion as conversion
    source = source_table(tmp_path, changes={"Annotation": ["A" * 20000, "B" * 20000]})
    monkeypatch.setattr(conversion, "_ROW_GROUP_BYTES", 4096, raising=False)
    with pytest.raises(ValueError, match="row.group|Row.group"):
        conversion.convert_library(source, tmp_path / "export.tsv")


def test_committed_batch_is_reused_after_interruption(tmp_path, monkeypatch):
    from topdown_agent.service import library_conversion as conversion
    source = source_table(tmp_path)
    out = tmp_path / "export.tsv"
    monkeypatch.setattr(conversion, "_BATCH_ROWS", 1)
    reports = []
    def fail(report):
        reports.append(report)
        raise RuntimeError("synthetic interruption after durable batch")
    with pytest.raises(RuntimeError, match="durable batch"):
        conversion.convert_library(source, out, on_progress=fail)
    assert reports[0]["rows"] == 1 and reports[0]["resumable"]
    assert not out.exists()
    receipt = conversion.convert_library(source, out, resume=True)
    assert receipt["source_rows"] == receipt["output_rows"] == 2
    assert receipt["source_precursors"] == 2
    assert conversion.verify_conversion(source, out)["verified"]


def test_failed_transaction_reports_only_durable_rows_and_can_resume(tmp_path, monkeypatch):
    import sqlite3
    from topdown_agent.service import library_conversion as conversion

    source = source_table(tmp_path)
    out = tmp_path / "export.tsv"
    connect = sqlite3.connect
    class Uncommitted(sqlite3.Connection):
        def commit(self):
            self.rollback()
            raise OSError("synthetic transaction not persisted")
        def __exit__(self, kind, value, trace):
            if kind is None and self.in_transaction:
                self.rollback()
                raise OSError("synthetic transaction not persisted")
            return super().__exit__(kind, value, trace)
    def fail_commit(path, *args, **kwargs):
        from urllib.parse import unquote, urlsplit
        actual = unquote(urlsplit(str(path)).path) if kwargs.get("uri") else path
        if Path(actual).parent == conversion.state_dir(out):
            kwargs["factory"] = Uncommitted
        return connect(path, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(conversion.sqlite3, "connect", fail_commit)
        with pytest.raises(OSError, match="not persisted"):
            conversion.convert_library(source, out)
    report = json.loads((conversion.state_dir(out) / "progress.json").read_text())
    assert report["rows"] == 0, "progress must describe the last durable checkpoint"
    assert conversion.convert_library(source, out, resume=True)["output_rows"] == 2
    assert conversion.verify_conversion(source, out)["verified"]


def test_final_output_placed_by_another_writer_is_preserved(tmp_path, monkeypatch):
    from topdown_agent.service import library_conversion as conversion
    source = source_table(tmp_path)
    out = tmp_path / "export.tsv"
    with pytest.raises(FileExistsError):
        conversion.convert_library(source, out, on_progress=lambda _: out.write_text("keep"))
    assert out.read_text() == "keep"


def test_resume_after_process_exit_during_final_publication(tmp_path):
    from topdown_agent.service import library_conversion as conversion
    source = source_table(tmp_path)
    out = tmp_path / "export.tsv"
    code = '''import os, pathlib, sys
from topdown_agent.service import library_conversion as c
original = c.progress
def progress(output, **values):
    if values.get("status") == "converted": os._exit(17)
    original(output, **values)
c.progress = progress
c.convert_library(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
'''
    result = subprocess.run([sys.executable, "-c", code, str(source), str(out)], timeout=30)
    assert result.returncode == 17 and out.is_file()
    receipt = conversion.convert_library(source, out, resume=True)
    assert receipt["output_rows"] == 2
    assert conversion.verify_conversion(source, out)["verified"]


def test_large_stream_has_bounded_resident_memory_and_disk_distincts(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import psutil
    from topdown_agent.service.library_conversion import state_dir
    source = tmp_path / "large.data"
    rows = 48_000
    with pq.ParquetWriter(source, pa.schema([
        ("ModifiedPeptide", pa.string()), ("PrecursorCharge", pa.int64()),
        ("PrecursorMz", pa.float64()), ("RT", pa.float64()),
        ("Product.Mz", pa.float64()), ("LibraryIntensity", pa.float64()),
        ("Annotation", pa.string())], metadata={b"rt_unit": b"minutes"})) as writer:
        for begin in range(0, rows, 240):
            count = min(240, rows - begin)
            writer.write_table(pa.table({
                "ModifiedPeptide": ["A" * 2048 + str(i) for i in range(begin, begin + count)],
                "PrecursorCharge": [2] * count, "PrecursorMz": [412.25] * count,
                "RT": [12.5] * count, "Product.Mz": [201.125] * count,
                "LibraryIntensity": [1.] * count, "Annotation": ["B" * 4096] * count,
            }))
    out = tmp_path / "large.tsv"
    probe = tmp_path / "memory_probe.py"
    result = tmp_path / "memory.json"
    probe.write_text(f'''
import json, pathlib, psutil
import pyarrow.parquet
from topdown_agent.service.library_conversion import convert_library
baseline = psutil.Process().memory_info().rss
pathlib.Path({str(result)!r}).write_text(json.dumps({{"baseline":baseline}}))
receipt = convert_library(pathlib.Path({str(source)!r}), pathlib.Path({str(out)!r}))
pathlib.Path({str(result)!r}).write_text(json.dumps({{"baseline":baseline,"rows":receipt["output_rows"],"distinct":receipt["output_precursors"]}}))
''')
    # A subprocess gives native Arrow/SQLite allocations the same observation
    # boundary as Python objects; a Python-only allocator trace would miss them.
    child = subprocess.Popen([sys.executable, str(probe)], cwd=Path(__file__).resolve().parents[2],
                             env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(Path(__file__).resolve().parents[2])},
                             stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    peak = 0
    exceeded = False
    try:
        while child.poll() is None:
            try: peak = max(peak, psutil.Process(child.pid).memory_info().rss)
            except psutil.NoSuchProcess: pass
            try: baseline = json.loads(result.read_text())["baseline"]
            except (FileNotFoundError, json.JSONDecodeError): baseline = None
            if baseline and peak - baseline >= 96 * 1024 * 1024:
                exceeded = True
                break
            time.sleep(.02)
    finally:
        if child.poll() is None:
            assert psutil.Process(child.pid).cmdline()[1] == str(probe)
            child.kill()
        error = child.communicate(timeout=5)[1].decode()
    assert not exceeded, {"rss_growth": peak - baseline, "peak": peak}
    assert child.returncode == 0, error
    measured = json.loads(result.read_text())
    growth = peak - measured["baseline"]
    result.write_text(json.dumps({**measured, "peak": peak, "rss_growth": growth,
                                 "output_bytes": out.stat().st_size,
                                 "distinct_index_bytes": (state_dir(out) / "ledger.sqlite3").stat().st_size}))
    assert growth < 96 * 1024 * 1024, {"rss_growth": growth, "peak": peak}
    assert out.stat().st_size > 3 * 96 * 1024 * 1024 - 16 * 1024 * 1024
    assert measured["rows"] == measured["distinct"] == rows
    assert (state_dir(out) / "ledger.sqlite3").stat().st_size > 64 * 1024 * 1024


def test_unsupported_unit_is_rejected_even_with_documentation(tmp_path):
    from topdown_agent.service.library_conversion import convert_library
    source = source_table(tmp_path, metadata=False)
    with pytest.raises(ValueError, match="unit|Unit|RT"):
        convert_library(source, tmp_path / "export.tsv", rt_unit="arbitrary", rt_basis="Producer uses an unspecified scale")
