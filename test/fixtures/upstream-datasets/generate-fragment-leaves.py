"""Generate fragment-tree leaf files with pylance 15 and pyarrow 26."""

import argparse
import struct
from pathlib import Path

import lance
import pyarrow as pa
from lance.file import LanceFileWriter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    field = pa.field
    data_file = pa.struct([
        field("path", pa.string(), False),
        field("field_ids", pa.binary(), False),
        field("column_indices", pa.binary(), False),
        field("major_version", pa.uint32(), False),
        field("minor_version", pa.uint32(), False),
        field("file_size_bytes", pa.uint64(), False),
        field("base_id", pa.uint32()),
    ])
    overlay = pa.struct([
        field("data_file", data_file, False),
        field("overlay_meta", pa.binary(), False),
    ])
    schema = pa.schema([
        field("id", pa.uint64(), False),
        field("fragment_meta", pa.binary(), False),
        field("files", pa.list_(field("item", data_file, False)), False),
        field("overlays", pa.list_(field("item", overlay, False)), False),
    ])
    file = dict(path="base.lance", field_ids=struct.pack("<ii", 0, 1),
                column_indices=struct.pack("<ii", 0, 1), major_version=2,
                minor_version=2, file_size_bytes=100, base_id=None)
    legacy_file = dict(path="legacy.lance", field_ids=struct.pack("<ii", 0, 1),
                       column_indices=b"", major_version=0, minor_version=2,
                       file_size_bytes=200, base_id=7)
    bitmap = struct.pack("<IIHHIH", 12346, 1, 0, 0, 16, 1)
    overlay_meta = bytes([0x12, len(bitmap)]) + bitmap + bytes([0x18, 1])
    table = pa.Table.from_pylist([
        dict(id=0, fragment_meta=b"\x08\x00\x20\x03", files=[file],
             overlays=[dict(data_file=file, overlay_meta=overlay_meta)]),
        dict(id=3, fragment_meta=b"\x08\x00\x20\x01", files=[file, legacy_file], overlays=[]),
        dict(id=9, fragment_meta=b"\x08\x00", files=[], overlays=[]),
    ], schema=schema)
    for version in ("2.0", "2.2"):
        with LanceFileWriter(str(output / f"fragment-leaf-{version}.lance"), schema, version=version) as writer:
            writer.write_batch(table)
    legacy_rows = table.to_pylist()
    for row in legacy_rows:
        for item in row["files"]:
            item["base_id"] = 7
        for item in row["overlays"]:
            item["data_file"]["base_id"] = 7
    legacy_table = pa.Table.from_pylist(legacy_rows, schema=schema)
    lance.write_dataset(legacy_table, str(output / "fragment-leaf-legacy"), data_storage_version="legacy")


if __name__ == "__main__":
    main()
