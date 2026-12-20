"""Generate small Lance datasets for the interoperability tests.

Run with pylance==15.0.0 and pyarrow==26.0.1. The output must not exist.
"""

import argparse
import random
from pathlib import Path

import lance
import pyarrow as pa


def random_nested_table(rng, version):
    pair = pa.struct([("a", pa.int32()), ("b", pa.string())])
    detail = pa.struct([("a", pa.int32()), ("nested", pair)])
    group = pa.struct([("a", pa.int32()), ("items", pa.list_(pa.int32()))])

    def number():
        return rng.choice([None, None, -3, 0, 2, 9])

    def text():
        return rng.choice([None, "", "oak", "é", "abc"])

    def obj():
        return None if rng.random() < .25 else {"a": number(), "b": text()}

    def seq(make_item):
        return None if rng.random() < .25 else [make_item() for _ in range(rng.randrange(4))]

    def make_detail():
        return None if rng.random() < .25 else {"a": number(), "nested": obj()}

    def make_group():
        return None if rng.random() < .25 else {"a": number(), "items": seq(number)}

    def properties():
        return None if rng.random() < .25 else [(f"k{i}", obj()) for i in range(rng.randrange(4))]

    data = {
        "id": pa.array(range(64), type=pa.int32()),
        "events": pa.array([seq(obj) for _ in range(64)], type=pa.list_(pair)),
        "detail": pa.array([make_detail() for _ in range(64)], type=detail),
        "group": pa.array([make_group() for _ in range(64)], type=group),
    }
    if version == "2.2":
        data["properties"] = pa.array([properties() for _ in range(64)], type=pa.map_(pa.string(), pair))
    return pa.table(data)


def write_masked_list(output):
    item = pa.struct([
        pa.field("items", pa.list_(pa.field("item", pa.int32(), nullable=False)), nullable=False),
    ])
    table = pa.table({"value": pa.array([
        [None, {"items": []}, {"items": [1, 2]}],
        [{"items": [3]}, None], None, [], [{"items": []}],
    ], type=pa.list_(item))})
    lance.write_dataset(table, str(output / "v2.2-masked-list"), data_storage_version="2.2")
    with pa.OSFile(str(output / "v2.2-masked-list.arrow"), "wb") as sink:
        with pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)


def write_nested_maps(output):
    map_type = pa.map_(pa.string(), pa.int32())
    items_type = pa.list_(pa.struct([("props", map_type)]))
    table = pa.table({
        "list_struct_map": pa.array([
            [{"props": [("a", 1), ("b", None)]}, None, {"props": None}], None, [], [{"props": []}],
        ], type=items_type),
        "struct_list_struct_map": pa.array([
            {"items": [{"props": [("a", 1)]}, None, {"props": None}]}, None,
            {"items": None}, {"items": []},
        ], type=pa.struct([("items", items_type)])),
        "struct_list_map": pa.array([
            {"items": [[("a", 1)], None, []]}, None, {"items": None}, {"items": []},
        ], type=pa.struct([("items", pa.list_(map_type))])),
    })
    lance.write_dataset(table, str(output / "v2.2-nested-maps"), data_storage_version="2.2")
    with pa.OSFile(str(output / "v2.2-nested-maps.arrow"), "wb") as sink:
        with pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)


def write_masked_fields(output):
    integer = pa.field("item", pa.int32(), nullable=False)
    group = pa.struct([
        pa.field("a", pa.int32(), nullable=False),
        pa.field("items", pa.list_(integer), nullable=False),
    ])
    groups = pa.list_(pa.field("item", group, nullable=True))
    inner_groups = pa.list_(pa.field("item", group, nullable=False))
    mapping = pa.map_(pa.string(), pa.field("value", group, nullable=True))
    fields = [
        pa.field("groups", groups, nullable=False),
        pa.field("mapping", mapping, nullable=False),
        pa.field("detail", pa.struct([pa.field("groups", inner_groups, nullable=False)])),
    ]
    arrays = [
        pa.array([[None, {"a": 1, "items": [2]}, {"a": 3, "items": []}], [], [None]], type=groups),
        pa.array([[("a", None), ("b", {"a": 1, "items": [2]})], [], [("c", None)]], type=mapping),
        pa.array([None, {"groups": [{"a": 4, "items": [5]}]}, {"groups": []}], type=fields[2].type),
    ]
    table = pa.Table.from_arrays(arrays, schema=pa.schema(fields))
    lance.write_dataset(table, str(output / "v2.2-masked-fields"), data_storage_version="2.2")
    with pa.OSFile(str(output / "v2.2-masked-fields.arrow"), "wb") as sink:
        with pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)


def write_constant_levels(output):
    value_type = pa.struct([("items", pa.list_(pa.int32())), ("a", pa.string())])
    mapping = pa.map_(pa.string(), value_type)
    values = [
        [("k0", None)], [("k0", None)], [("k0", {"items": [None, None], "a": "é"})],
        [("k0", {"items": [None], "a": "é"})], [("k0", {"items": None, "a": ""})],
        [("k0", None), ("k1", None)], [("k0", None), ("k1", {"items": None, "a": ""})],
        [("k0", {"items": [], "a": "é"})], [], [], [("k0", None)], [("k0", None)],
        [("k0", {"items": [None], "a": None}), ("k1", None)], [], [("k0", None)], [],
    ]
    table = pa.Table.from_arrays([pa.array(values, type=mapping)], schema=pa.schema([
        pa.field("value", mapping, nullable=False),
    ]))
    lance.write_dataset(table, str(output / "v2.2-constant-levels"), data_storage_version="2.2")
    with pa.OSFile(str(output / "v2.2-constant-levels.arrow"), "wb") as sink:
        with pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)


def write_legacy_struct_list(output):
    group = pa.struct([pa.field("items", pa.list_(pa.int32()))])
    groups = pa.list_(pa.field("item", group, nullable=False))
    table = pa.table({"groups": pa.array([
        [{"items": [1, None]}, {"items": []}], None, [], [{"items": None}, {"items": [3]}],
    ], type=groups)})
    lance.write_dataset(table, str(output / "v2.0-struct-list"), data_storage_version="2.0")
    with pa.OSFile(str(output / "v2.0-struct-list.arrow"), "wb") as sink:
        with pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)


def write_masked_struct(output):
    inner = pa.struct([
        pa.field("a", pa.int32(), nullable=False),
        pa.field("nested", pa.struct([pa.field("b", pa.int32(), nullable=False)]), nullable=False),
    ])
    outer = pa.struct([pa.field("inner", inner, nullable=False)])
    value = pa.array([
        None, {"inner": {"a": 1, "nested": {"b": 2}}}, None, {"inner": {"a": 3, "nested": {"b": 4}}},
    ], type=outer)
    direct_type = pa.struct([pa.field("inner", pa.struct([
        pa.field("nullable_value", pa.int32()), pa.field("label", pa.string(), nullable=False),
    ]), nullable=False)])
    direct = pa.array([
        {"inner": {"nullable_value": 1, "label": "a"}}, {"inner": {"nullable_value": None, "label": "b"}},
        {"inner": {"nullable_value": 2, "label": "c"}}, {"inner": {"nullable_value": None, "label": "d"}},
    ], type=direct_type)
    table = pa.Table.from_arrays([value, direct], schema=pa.schema([
        pa.field("value", outer), pa.field("direct", direct_type, nullable=False),
    ]))
    lance.write_dataset(table, str(output / "v2.2-masked-struct"), data_storage_version="2.2")
    with pa.OSFile(str(output / "v2.2-masked-struct.arrow"), "wb") as sink:
        with pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)


def write_legacy_lists(output):
    pair = pa.struct([pa.field('number', pa.int32()), pa.field('label', pa.string())])
    pairs = pa.list_(pa.field('item', pair, nullable=False))
    group = pa.struct([pa.field('items', pa.list_(pa.int32()))])
    table = pa.Table.from_arrays([
        pa.array([[1, None], None, [], [3], [4, 5]], type=pa.list_(pa.int32())),
        pa.array([[[1], []], None, [], [None, [3]], [[4, None]]], type=pa.list_(pa.list_(pa.int32()))),
        pa.array([[{'number': 1, 'label': 'a'}], None, [],
                  [{'number': None, 'label': 'b'}], [{'number': 4, 'label': None}]], type=pairs),
        pa.array([{'items': [1]}, {'items': None}, {'items': []},
                  {'items': [None, 3]}, {'items': [4]}], type=group),
    ], schema=pa.schema([
        pa.field('items', pa.list_(pa.int32())), pa.field('nested', pa.list_(pa.list_(pa.int32()))),
        pa.field('pairs', pairs), pa.field('group', group, nullable=False),
    ]))
    lance.write_dataset(table, str(output / 'v2.0-lists'), data_storage_version='2.0')
    with pa.OSFile(str(output / 'v2.0-lists.arrow'), 'wb') as sink:
        with pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)

    table = pa.table({
        "id": pa.array([1, 2, 3], type=pa.int32()),
        "name": pa.array(["oak", None, "élm"], type=pa.string()),
        "active": pa.array([True, None, False], type=pa.bool_()),
        "total": pa.array([2**53 + 1, None, -7], type=pa.int64()),
    })
    for version in ("2.0", "2.1", "2.2"):
        lance.write_dataset(table, str(output / f"v{version}"), data_storage_version=version)

    nested = pa.table({
        "id": pa.array([1, 2, 3, 4], type=pa.int32()),
        "items": pa.array([[1, None], None, [], [3]], type=pa.list_(pa.int32())),
        "detail": pa.array([
            {"city": "Oslo", "score": 1}, None,
            {"city": None, "score": 3}, {"city": "Lima", "score": None},
        ], type=pa.struct([("city", pa.string()), ("score", pa.int32())])),
        "attrs": pa.array([
            [("a", 1), ("b", None)], None, [], [("c", 3)],
        ], type=pa.map_(pa.string(), pa.int32())),
    })
    lance.write_dataset(nested, str(output / "v2.2-nested"), data_storage_version="2.2")
    for first in ("detail", "attrs", "items"):
        order = [first, *(name for name in nested.column_names if name != first)]
        lance.write_dataset(
            nested.select(order), str(output / f"v2.2-{first}-first"), data_storage_version="2.2"
        )

    pair = pa.struct([("a", pa.int32()), ("b", pa.string())])
    complex_table = pa.table({
        "events": pa.array([
            [{"a": 1, "b": "x"}, None], None, [], [{"a": None, "b": "y"}],
        ], type=pa.list_(pair)),
        "detail": pa.array([
            {"a": 1, "nested": {"b": "x", "c": 2}}, None,
            {"a": None, "nested": None}, {"a": 2, "nested": {"b": None, "c": 3}},
        ], type=pa.struct([("a", pa.int32()), ("nested", pa.struct([("b", pa.string()), ("c", pa.int64())]))])),
        "group": pa.array([
            {"a": 1, "items": [1, None]}, None, {"a": None, "items": None}, {"a": 2, "items": []},
        ], type=pa.struct([("a", pa.int32()), ("items", pa.list_(pa.int32()))])),
        "properties": pa.array([
            [("x", {"a": 1, "b": "x"}), ("y", None)], None, [], [("z", {"a": None, "b": "y"})],
        ], type=pa.map_(pa.string(), pair)),
    })
    for version in ("2.1", "2.2"):
        table = complex_table if version == "2.2" else complex_table.drop(["properties"])
        lance.write_dataset(table, str(output / f"v{version}-complex"), data_storage_version=version)

    fixed = pa.table({
        "vectors": pa.array([
            [[1, None], [0, 1]], None, [[2, 3], None], [[4, 5], [6, 7]],
        ], type=pa.list_(pa.list_(pa.int32(), 2), 2)),
    })
    for version in ("2.0", "2.1", "2.2"):
        lance.write_dataset(fixed, str(output / f"v{version}-fixed"), data_storage_version=version)

    rng = random.Random(0)
    random_nested_table(rng, "2.1")
    table = random_nested_table(rng, "2.2")
    lance.write_dataset(table, str(output / "v2.2-rle"), data_storage_version="2.2")
    with pa.OSFile(str(output / "v2.2-rle.arrow"), "wb") as sink:
        with pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)

    write_masked_list(output)
    write_nested_maps(output)
    write_masked_fields(output)
    write_constant_levels(output)
    write_legacy_struct_list(output)
    write_legacy_lists(output)
    write_masked_struct(output)

    offsets = pa.table({"offset": pa.array([i % 32 for i in range(1024)], type=pa.uint32())})
    with pa.OSFile(str(output / "lz4-deletions.arrow"), "wb") as sink:
        with pa.ipc.new_file(sink, offsets.schema, options=pa.ipc.IpcWriteOptions(compression="lz4")) as writer:
            writer.write_table(offsets)

    table = pa.table({"id": pa.array(range(5003), type=pa.int32())})
    dataset = lance.write_dataset(table, str(output / "v2.2-deletions"), data_storage_version="2.2")
    dataset.delete("id IN (3, 1001, 5001)")
    dataset.delete("id % 41 = 0")


if __name__ == "__main__":
    main()
