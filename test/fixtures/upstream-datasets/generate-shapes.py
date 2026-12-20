"""Generate nested interoperability fixtures with pylance==15.0.0 and pyarrow==26.0.1."""

import argparse
import random
from pathlib import Path

import lance
import pyarrow as pa


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)

    pair = pa.struct([("a", pa.int32()), ("b", pa.string())])
    group = pa.struct([("a", pa.int32()), ("items", pa.list_(pa.int32()))])
    shapes = {
        "list_struct": pa.list_(pair),
        "list_list_struct": pa.list_(pa.list_(pair)),
        "list_struct_struct": pa.list_(pa.struct([("x", pair), ("n", pa.int32())])),
        "list_struct_list": pa.list_(group),
        "struct_list_struct": pa.struct([("events", pa.list_(pair)), ("n", pa.int32())]),
        "map_struct": pa.map_(pa.string(), pair),
        "map_struct_list": pa.map_(pa.string(), group),
        "map_list_struct": pa.map_(pa.string(), pa.list_(pair)),
        "list_map_struct": pa.list_(pa.map_(pa.string(), pair)),
        "struct_map_struct": pa.struct([("props", pa.map_(pa.string(), pair)), ("n", pa.int32())]),
        "map_map": pa.map_(pa.string(), pa.map_(pa.string(), pa.int32())),
        "struct_list_map": pa.struct([("props", pa.list_(pa.map_(pa.string(), pa.int32())))]),
    }
    rng = random.Random(29)

    def value(dtype, nullable=True):
        if nullable and rng.random() < .22:
            return None
        if pa.types.is_struct(dtype):
            return {field.name: value(field.type, field.nullable) for field in dtype}
        if pa.types.is_list(dtype):
            return [value(dtype.value_type, dtype.value_field.nullable) for _ in range(rng.randrange(4))]
        if pa.types.is_map(dtype):
            return [(f"k{i}", value(dtype.item_type, dtype.item_field.nullable)) for i in range(rng.randrange(4))]
        if pa.types.is_integer(dtype):
            return rng.choice([-3, 0, 1, 9])
        if pa.types.is_string(dtype):
            return rng.choice(["", "oak", "é", "abc"])
        raise ValueError(dtype)

    columns = {"id": pa.array(range(16), type=pa.int32())}
    for name, dtype in shapes.items():
        columns[name] = pa.array([value(dtype) for _ in range(16)], type=dtype)
    table = pa.table(columns)
    for version in ("2.2", "2.3"):
        name = f"v{version}-shapes"
        lance.write_dataset(table, str(output / name), data_storage_version=version)
        with pa.OSFile(str(output / f"{name}.arrow"), "wb") as sink:
            with pa.ipc.new_file(sink, table.schema) as writer:
                writer.write_table(table)

    nested = pa.list_(pa.struct([
        pa.field("tags", pa.map_(pa.string(), pa.list_(pa.string()))),
        pa.field("rank", pa.int16()),
    ]))
    empty_lists = pa.table({"nested": pa.array([
        [{"tags": [("k0", []), ("é1", None), ("k2", None)], "rank": -9}, None],
        [{"tags": [("k0", None)], "rank": 9}],
        [],
    ], type=nested)})
    name = "v2.3-empty-lists"
    lance.write_dataset(empty_lists, str(output / name), data_storage_version="2.3")
    with pa.OSFile(str(output / f"{name}.arrow"), "wb") as sink:
        with pa.ipc.new_file(sink, empty_lists.schema) as writer:
            writer.write_table(empty_lists)

    pair = pa.struct([pa.field("label", pa.string()), pa.field("rank", pa.int32(), nullable=False)])
    masked = pa.table({
        "masked": pa.array([None, None, None, None], type=pa.struct([pa.field("vector", pa.list_(pa.int32(), 2))])),
        "items": pa.array([[None], [{"label": "a", "rank": 1}, None], None, []], type=pa.list_(pair)),
    })
    name = "v2.3-masked-fixed"
    lance.write_dataset(masked, str(output / name), data_storage_version="2.3")
    with pa.OSFile(str(output / f"{name}.arrow"), "wb") as sink:
        with pa.ipc.new_file(sink, masked.schema) as writer:
            writer.write_table(masked)

    required_pair = pa.struct([
        pa.field("n", pa.int32(), nullable=False),
        pa.field("s", pa.string(), nullable=False),
    ])
    masked_struct = pa.table({"root": pa.array([
        None, None, {"pair": None}, {"pair": {"n": 7, "s": "x"}},
    ], type=pa.struct([pa.field("pair", required_pair)]))})
    name = "v2.3-masked-struct"
    lance.write_dataset(masked_struct, str(output / name), data_storage_version="2.3")
    with pa.OSFile(str(output / f"{name}.arrow"), "wb") as sink:
        with pa.ipc.new_file(sink, masked_struct.schema) as writer:
            writer.write_table(masked_struct)


if __name__ == "__main__":
    main()
