"""Generate legacy nested FixedSizeList fixtures with pylance and pyarrow."""

import argparse
from pathlib import Path

import lance
import pyarrow as pa


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    pair = pa.struct([("tensor", pa.list_(pa.int32(), 2)), ("label", pa.string())])
    lists = pa.array(
        [[[1, 2], [3, None]], None, [], [[3, 4]], [[4, 5], [6, 7]]],
        type=pa.list_(pa.list_(pa.int32(), 2)),
    )
    rows = [
        [{"tensor": [1, 2], "label": "a"}], None, [],
        [{"tensor": None, "label": "b"}], [{"tensor": [4, 5], "label": None}],
    ]
    for version, name in [("0.1", "v0.2-fixed-lists"), ("2.0", "v2.0-fixed-lists")]:
        item = pa.field("item", pair, nullable=version == "0.1")
        table = pa.table({"lists": lists, "structs": pa.array(rows, type=pa.list_(item))})
        dataset = lance.write_dataset(
            table, str(output / name), data_storage_version=version, max_rows_per_group=2,
        )
        reference = dataset.to_table()
        with pa.OSFile(str(output / f"{name}.arrow"), "wb") as sink:
            with pa.ipc.new_file(sink, reference.schema) as writer:
                writer.write_table(reference)

    vector = pa.list_(pa.int32(), 2)
    required = pa.struct([pa.field("vector", vector, nullable=False)])
    optional = pa.struct([pa.field("vector", vector)])
    constants = pa.table({
        "vector": pa.array([None] * 5, type=vector),
        "nested": pa.array([None] * 5, type=pa.list_(vector, 2)),
        "masked": pa.array([None] * 5, type=required),
        "optional": pa.array([None, {"vector": None}, {"vector": [1, None]}, None, {"vector": [2, 3]}], type=optional),
        "lists": pa.array([None, [], [None], [[1, None], None], []], type=pa.list_(vector)),
        "masked_lists": pa.array([[None], None, [], [None, None], None], type=pa.list_(required)),
    })
    for version in ("2.1", "2.2"):
        lance.write_dataset(constants, str(output / f"v{version}-constant-tensors"), data_storage_version=version)


if __name__ == "__main__":
    main()
