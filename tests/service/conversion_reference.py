"""Row-by-row transition semantics, retained verbatim as the reference for the batch path.

``reference_rows``/``reference_value`` are the per-row implementation that produced every
published TSV before the batch path existed. The batch path must render the same bytes,
the same precursor keys and the same first error for any record batch.
"""
import csv
import io
import json
import math

from topdown_agent.service.library_conversion import REQUIRED, _FIELD_BYTES


def reference_value(value) -> str:
    if value is None:
        raise ValueError("Null transition values need an explicit source interpretation")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite transition value")
    text = str(int(value)) if isinstance(value, bool) else str(value)
    if len(text.encode("utf-8")) > _FIELD_BYTES:
        raise ValueError("Field exceeds the bounded 16 MiB record limit")
    if any(c in text for c in "\t\r\n\x00"):
        raise ValueError("Control characters cannot be represented as an engine TSV field")
    return text


def reference_rows(batches, columns, *, unit="minutes", start=0):
    row_number = start
    integers = {"PrecursorCharge", "FragmentCharge", "FragmentSeriesNumber"}
    positive = integers | {"PrecursorMz", "ProductMz"}
    numeric = positive | {"Tr_recalibrated", "LibraryIntensity", "IonMobility"}
    for batch in batches:
        for row in batch.to_pylist():
            row_number += 1
            out = {}
            for key, value in row.items():
                field = columns[key]
                try:
                    if field in numeric:
                        if isinstance(value, bool) or not isinstance(value, (int, float)):
                            raise ValueError("requires a numeric source value")
                        if not math.isfinite(value):
                            raise ValueError("must be finite")
                        if field in positive and value <= 0:
                            raise ValueError("must be positive")
                        if field in integers:
                            if value != int(value):
                                raise ValueError("must be a positive integer")
                            value = int(value)
                        if field == "LibraryIntensity" and value < 0:
                            raise ValueError("must be nonnegative")
                        if field == "Tr_recalibrated" and unit != "irt" and value < 0:
                            raise ValueError("physical retention time must be nonnegative")
                    out[field] = reference_value(value)
                    if field in REQUIRED and not out[field].strip():
                        raise ValueError("required semantic value is empty")
                except ValueError as exc:
                    raise ValueError(f"Transition row {row_number}, {field}: {exc}") from exc
            if "Flags" in out and out["Flags"] != "0":
                raise ValueError("Nonzero encoded Flags need a compatible engine export")
            if "Decoy" in out:
                out["Decoy"] = {"true": "1", "false": "0"}.get(out["Decoy"].casefold(), out["Decoy"])
                if out["Decoy"] not in ("0", "1"):
                    raise ValueError("Decoy must be an explicit boolean or 0/1 value")
            if "FragmentType" in out and out["FragmentType"] not in ("b", "y"):
                raise ValueError("FragmentType requires explicit b/y annotations")
            yield out


def reference_precursor(row):
    return json.dumps([row["ModifiedPeptide"], row["PrecursorCharge"], row.get("Decoy")], separators=(",", ":"))


def reference_render(batch, columns, *, unit="minutes", start=0):
    """Return (tsv bytes, precursor keys, decoy count, error) exactly as the per-row writer did."""
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(columns.values()), delimiter="\t",
                            lineterminator="\n", quoting=csv.QUOTE_NONE, quotechar=None)
    keys, decoys, error = [], 0, None
    try:
        for row in reference_rows([batch], columns, unit=unit, start=start):
            writer.writerow(row)
            decoys += row.get("Decoy") == "1"
            keys.append(reference_precursor(row))
    except ValueError as exc:
        error = exc
    return stream.getvalue().encode("utf-8"), keys, decoys, error
