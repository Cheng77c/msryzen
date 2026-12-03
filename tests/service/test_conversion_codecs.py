"""Native Parquet reads and conversion agree for ordinary page codecs."""
import csv
import struct

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tests.service.test_transition_streaming import source_table
from topdown_agent.service import library_conversion as conversion


def _unsigned(value):
    result = bytearray()
    while value > 127:
        result.append((value & 127) | 128)
        value >>= 7
    result.append(value)
    return bytes(result)


def _compact(kind, value):
    """Encode only the CompactProtocol types used by these small fixtures."""
    if kind in (1, 2):
        return b""
    if kind in (5, 6):
        return _unsigned((value << 1) ^ (value >> 63))
    if kind == 8:
        return _unsigned(len(value)) + value
    if kind == 9:
        item_kind, items = value
        count = len(items)
        head = bytes([(min(count, 15) << 4) | item_kind])
        return head + (_unsigned(count) if count >= 15 else b"") + b"".join(
            _compact(item_kind, item) for item in items)
    assert kind == 12
    result, previous = bytearray(), 0
    for field, field_kind, item in value:
        delta = field - previous
        assert 0 < delta < 16
        result.append((delta << 4) | field_kind)
        result.extend(_compact(field_kind, item))
        previous = field
    return bytes(result) + b"\0"


def _legacy_lz4_table(table, path, *, version, dictionary, framed):
    """Parquet enum 5 uses Hadoop blocks, with raw blocks also read by Arrow.

    Arrow's Python writer emits enum 7 for compression='lz4'. Write enum 5
    independently so that the deprecated on-disk format is covered as well.
    All fields are required scalars; dictionary indices use single-value RLE.
    """
    body, schemas, chunks = bytearray(b"PAR1"), [], []
    total_raw = 0

    def compress(raw):
        codec = pa.Codec("lz4_raw")
        if not framed:
            return bytes(codec.compress(raw))
        blocks = []
        for start in range(0, len(raw), 1024):
            block = raw[start:start + 1024]
            encoded = bytes(codec.compress(block))
            blocks.append(struct.pack(">II", len(block), len(encoded)) + encoded)
        return b"".join(blocks)

    for field, column in zip(table.schema, table.columns):
        values, start = column.to_pylist(), len(body)
        text = pa.types.is_string(field.type)
        physical = 6 if text else 0 if pa.types.is_boolean(field.type) else 2 if pa.types.is_integer(field.type) else 5
        schema = [(1, 5, physical), (3, 5, 0), (4, 8, field.name.encode())]
        if text:
            schema.append((6, 5, 0))  # UTF8
        schemas.append(schema)
        raw_bytes = 0

        def page(kind, raw, details):
            nonlocal raw_bytes
            encoded = compress(raw)
            header = _compact(12, [(1, 5, kind), (2, 5, len(raw)),
                (3, 5, len(encoded)), ({0: 5, 2: 7, 3: 8}[kind], 12, details)])
            body.extend(header + encoded)
            raw_bytes += len(header) + len(raw)

        encoding = 0
        if text and dictionary:
            unique = list(dict.fromkeys(values))
            raw = b"".join(struct.pack("<I", len(v.encode())) + v.encode() for v in unique)
            page(2, raw, [(1, 5, len(unique)), (2, 5, 0)])
            width = max(1, (len(unique) - 1).bit_length())
            raw = bytes([width]) + b"".join(b"\x02" + unique.index(v).to_bytes(
                (width + 7) // 8, "little") for v in values)
            encoding = 8
        elif text:
            raw = b"".join(struct.pack("<I", len(v.encode())) + v.encode() for v in values)
        elif physical == 0:
            raw = bytes(sum(int(v) << bit for bit, v in enumerate(values[i:i + 8]))
                        for i in range(0, len(values), 8))
        else:
            raw = b"".join(struct.pack("<q" if physical == 2 else "<d", v) for v in values)
        data_offset = len(body)
        if version == "1.0":
            page(0, raw, [(1, 5, len(values)), (2, 5, encoding), (3, 5, 3), (4, 5, 3)])
        else:
            page(3, raw, [(1, 5, len(values)), (2, 5, 0), (3, 5, len(values)),
                (4, 5, encoding), (5, 5, 0), (6, 5, 0), (7, 1, True)])
        metadata = [(1, 5, physical), (2, 9, (5, [0, 3, 8] if encoding == 8 else [0, 3])),
            (3, 9, (8, [field.name.encode()])), (4, 5, 5), (5, 6, len(values)),
            (6, 6, raw_bytes), (7, 6, len(body) - start), (9, 6, data_offset)]
        if encoding == 8:
            metadata.append((11, 6, start))
        chunks.append([(2, 6, start), (3, 12, metadata)])
        total_raw += raw_bytes
    schema = [(4, 8, b"schema"), (5, 5, len(schemas))]
    group = [(1, 9, (12, chunks)), (2, 6, total_raw), (3, 6, table.num_rows)]
    footer = _compact(12, [(1, 5, 2), (2, 9, (12, [schema, *schemas])),
        (3, 6, table.num_rows), (4, 9, (12, [group])),
        (5, 9, (12, [[(1, 8, b"rt_unit"), (2, 8, b"minutes")]]))])
    path.write_bytes(body + footer + struct.pack("<I", len(footer)) + b"PAR1")


@pytest.mark.parametrize("version", ["1.0", "2.0"])
@pytest.mark.parametrize("dictionary", [False, True])
@pytest.mark.parametrize("codec", ["SNAPPY", "GZIP", "ZSTD", "BROTLI", "LZ4",
                                  "LZ4_RAW", "UNCOMPRESSED", "LZ4_LEGACY_RAW"])
def test_native_readable_page_codecs_convert(tmp_path, version, dictionary, codec):
    source = source_table(tmp_path)
    table = pa.concat_tables([pq.read_table(source)] * 6).combine_chunks()
    table = table.append_column("Annotation", pa.array(["Δ" * 2000 + str(i) for i in range(12)]))
    if codec in ("LZ4", "LZ4_LEGACY_RAW"):
        _legacy_lz4_table(table, source, version=version, dictionary=dictionary,
                          framed=codec == "LZ4")
    else:
        pq.write_table(table, source, data_page_version=version, use_dictionary=dictionary,
            compression={"LZ4_RAW": "lz4", "UNCOMPRESSED": "NONE"}.get(codec, codec.lower()),
            data_page_size=8192, write_batch_size=2)
    # A fixture is accepted only when the independent native reader agrees on
    # every value, before the conversion preflight sees any page payload.
    assert pq.read_table(source).to_pydict() == table.to_pydict()
    if codec not in ("LZ4", "LZ4_LEGACY_RAW"):
        expected_codec = "LZ4" if codec == "LZ4_RAW" else codec
        assert pq.ParquetFile(source).metadata.row_group(0).column(0).compression == expected_codec
    output = tmp_path / "converted.tsv"
    receipt = conversion.convert_library(source, output)
    assert receipt["output_rows"] == 12 and receipt["engine_read_verified"] is False
    assert conversion.verify_conversion(source, output)["verified"]
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert [row["Annotation"] for row in rows] == table["Annotation"].to_pylist()
    assert [row["ModifiedPeptide"] for row in rows] == table["ModifiedPeptide"].to_pylist()
    assert [int(row["Decoy"]) for row in rows] == [int(v) for v in table["Decoy"].to_pylist()]
