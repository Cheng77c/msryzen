"""Reader budget follows what is resident at once, not every column's peak added up."""
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from topdown_agent.service import library_conversion as conversion
from topdown_agent.service.conversion_io import BoundedReadError, parquet_batch_plan

COLUMNS = 27
ROWS = 60_000
PAGE = 64 * 1024
BUDGET = 11 * 1024 * 1024   # between one-page-per-column residency and the summed per-column peaks


def wide_source(tmp_path):
    import random
    rng = random.Random(7)
    values = {"ModifiedPeptide": [f"PEPTIDE{i % 500}K" for i in range(ROWS)],
              "PrecursorCharge": [2 + i % 2 for i in range(ROWS)],
              "PrecursorMz": [400.0 + (i % 500) * 0.25 for i in range(ROWS)],
              "Tr_recalibrated": [rng.uniform(1, 90) for _ in range(ROWS)],
              "ProductMz": [200.0 + (i % 700) * 0.5 for i in range(ROWS)],
              "LibraryIntensity": [rng.random() for _ in range(ROWS)]}
    for i in range(COLUMNS - len(values)):
        values[f"Extra{i:02d}"] = [rng.random() for _ in range(ROWS)]
    table = pa.table(values).replace_schema_metadata({b"rt_unit": b"minutes"})
    source = tmp_path / "wide.data"
    pq.write_table(table, source, compression="zstd", row_group_size=ROWS,
                   data_page_size=PAGE, use_dictionary=False, write_batch_size=1024)
    assert pq.ParquetFile(source).metadata.num_columns == COLUMNS
    return source


def plan(source, budget):
    return parquet_batch_plan(source, pq.ParquetFile(source), budget=budget, batch_bytes=2 * 1024 * 1024,
                              batch_rows=4096, field_bytes=16 * 1024 * 1024)


def test_many_columns_are_not_rejected_by_added_up_page_peaks(tmp_path):
    assert plan(wide_source(tmp_path), BUDGET)


def test_budget_still_bounds_what_is_resident_at_once(tmp_path):
    with pytest.raises(BoundedReadError) as stopped:
        plan(wide_source(tmp_path), 2 * 1024 * 1024)
    assert stopped.value.stop_reason == "reader_unbounded"


def test_wide_table_converts_under_the_same_budget(tmp_path, monkeypatch):
    source = wide_source(tmp_path)
    monkeypatch.setattr(conversion, "_ROW_GROUP_BYTES", BUDGET)
    receipt = conversion.convert_library(source, tmp_path / "wide.tsv")
    assert receipt["output_rows"] == ROWS
    assert conversion.verify_conversion(source, tmp_path / "wide.tsv")["verified"]
