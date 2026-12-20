"""Generate a Blob v2 fixture with pylance==15.0.0 and pyarrow==26.0.1."""

import argparse
from pathlib import Path

import lance
import pyarrow as pa
from lance.blob import blob_array, blob_field


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    values = [None, b"", b"a", b"ab", b"abc", b"abcd", b"123456789", b"abcdef"]
    field = blob_field("image", inline_size_threshold=2, dedicated_size_threshold=8, pack_file_size_threshold=7)
    table = pa.Table.from_arrays([blob_array(values)], schema=pa.schema([field]))
    lance.write_dataset(table, str(output / "v2.2-blobs"), data_storage_version="2.2")
    nested_values = blob_array([b"a", None, b"abc", b"123456789", b"abcd"])
    group = pa.StructArray.from_arrays(
        [nested_values.slice(0, 3)], fields=[field], mask=pa.array([False, False, True])
    )
    lists = pa.ListArray.from_arrays(
        pa.array([0, 2, 2, 5], type=pa.int32()), nested_values,
        type=pa.list_(pa.field("item", nested_values.type, metadata=field.metadata)),
        mask=pa.array([False, True, False]),
    )
    lance.write_dataset(
        pa.table({"group": group, "list": lists}), str(output / "v2.2-nested-blobs"), data_storage_version="2.2"
    )

    blobs = blob_array([b"\x01", None, b"\x02"])
    children = pa.ListArray.from_arrays(pa.array([0, 2, 2, 2, 3], type=pa.int32()), blobs)
    items = pa.StructArray.from_arrays(
        [children, pa.array(["a", "hidden", None, "b"])],
        fields=[pa.field("child", children.type, nullable=False), pa.field("tag", pa.string())],
        mask=pa.array([False, True, False, False]),
    )
    group = pa.ListArray.from_arrays(
        pa.array([0, 3, 3, 3, 4], type=pa.int32()), items, mask=pa.array([False, True, False, False])
    )
    lance.write_dataset(pa.table({"group": group}), str(output / "v2.2-masked-blob"), data_storage_version="2.2")


if __name__ == "__main__":
    main()
