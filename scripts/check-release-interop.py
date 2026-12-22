"""Check TypeScript and released Lance readers and writers in both directions."""

import importlib.metadata
from decimal import Decimal
from pathlib import Path
import random
import shutil
import subprocess
import tempfile

import lance
import pyarrow as pa


def main():
    version = importlib.metadata.version("pylance")
    if int(version.split(".")[0]) < 15:
        raise RuntimeError("Install pylance>=15.0.0 for the compatibility check")
    print(f"Checking PyLance {version}", flush=True)

    root = Path(__file__).resolve().parent.parent
    with tempfile.TemporaryDirectory(prefix="lance-interop-") as directory:
        source = Path(directory) / "source"
        source.mkdir()

        def save_table(name, table):
            with pa.OSFile(str(source / f"{name}.arrow"), "wb") as sink:
                with pa.ipc.new_file(sink, table.schema) as writer:
                    writer.write_table(table)

        def save(name, data_type, values, packed=False, settings=None):
            metadata = {b"lance-encoding:packed": b"true"} if packed else None
            if settings:
                metadata = {**(metadata or {}), **settings}
            schema = pa.schema([pa.field("value", data_type, nullable=True, metadata=metadata)])
            array = values if isinstance(values, pa.Array) else pa.array(values, type=data_type)
            table = pa.Table.from_arrays([array], schema=schema)
            save_table(name, table)

        def tensor(item_type, size):
            return pa.list_(pa.field("item", item_type, nullable=True), size)

        random_values = random.Random(42)
        count = 8192
        save_table("random-mixed", pa.table({
            "id": pa.array(range(count), type=pa.int32()),
            "category": pa.array([f"category-{row // 512}" for row in range(count)]),
            "score": pa.array([random_values.random() for _ in range(count)], type=pa.float64()),
            "optional": pa.array([None if row % 7 == 0 else random_values.randrange(-1000, 1000)
                                  for row in range(count)], type=pa.int32()),
            "created": pa.array([None if row % 11 == 0 else 1_600_000_000_000 + row * 123
                                 for row in range(count)], type=pa.timestamp("ms")),
        }))

        save("long-runs", pa.int32(), [7] * 1000 + [9] * 1000)
        save("repeated-strings", pa.string(), [f"category-{row // 30}" for row in range(1000)])
        save("bitpacked-floats", pa.float64(), [row / 1000 for row in range(1000)])
        for unit in ("s", "ms", "us", "ns"):
            save(f"naive-timestamp-{unit}", pa.timestamp(unit), [0, 1234567, None, -1234567])
        for name, value_type, values in (
            ("date", pa.date32(), [18262, 19000]),
            ("timestamp", pa.timestamp("ns", "UTC"), [1577836800123456789, -123]),
        ):
            dictionary = pa.DictionaryArray.from_arrays(
                pa.array([1, None, 0, 1], type=pa.int8()), pa.array(values, type=value_type),
            )
            save(f"arrow-dict-{name}", dictionary.type, dictionary)

        save("compaction-rle", pa.int32(), [
            None if row % 31 == 0 else (row // 64) % 5 for row in range(4096)
        ])
        save("compaction-fixed-list", tensor(pa.float32(), 4), [
            None if row % 31 == 0 else [row, row + 0.5, row % 5, 1]
            for row in range(4096)
        ])

        save("compressed-tensor", tensor(pa.int32(), 128), [
            None if row % 11 == 0 else [col % 4 + row for col in range(128)]
            for row in range(40)
        ], settings={b"lance-encoding:compression": b"zstd"})

        for name, item_type, value in [
            ("bool", pa.bool_(), lambda row, col: (row + col) % 3 == 0),
            ("int", pa.int32(), lambda row, col: row * 100 + col),
            ("float", pa.float32(), lambda row, col: row * 0.125 + col * 0.25),
            ("null", pa.null(), lambda _row, _col: None),
        ]:
            for size in [1, 3, 13, 32]:
                for nullable in [False, True]:
                    values = [None if row % 19 == 0 else [
                        None if nullable and (row + col) % 7 == 0 else value(row, col)
                        for col in range(size)
                    ] for row in range(90)]
                    save(f"{name}-{size}-{nullable}", tensor(item_type, size), values)

            width = 8 if name == "bool" else 3
            child = pa.list_(pa.field("item", item_type, nullable=name != "bool"), width)
            packed_type = pa.struct([
                pa.field("tensor", child, nullable=False),
                pa.field("text", pa.string(), nullable=False),
                pa.field("nested", pa.struct([pa.field("number", pa.int32(), nullable=False)]), nullable=False),
            ])
            values = [None if row % 19 == 0 else {
                "tensor": [None if name != "bool" and (row + col) % 7 == 0 else value(row, col)
                           for col in range(width)],
                "text": str(row), "nested": {"number": 42},
            } for row in range(90)]
            save(f"packed-{name}", packed_type, values, packed=True)
            nested_type = pa.list_(pa.field("item", tensor(item_type, 3), nullable=True))
            save(f"list-{name}", nested_type, [None if row % 13 == 0 else [] if row % 7 == 0 else
                [[value(row, col) for col in range(3)], None] for row in range(90)])

        packed_scalar = pa.struct([
            pa.field("number", pa.int32(), nullable=False),
            pa.field("text", pa.string(), nullable=False),
        ])
        save("packed-simple", packed_scalar, [None if row % 19 == 0 else
             {"number": row, "text": str(row)} for row in range(90)], packed=True)
        fixed_struct = pa.struct([
            pa.field("number", pa.int32(), nullable=False),
            pa.field("score", pa.float32(), nullable=False),
        ])
        save("packed-fixed", fixed_struct, [None if row % 19 == 0 else
             {"number": row, "score": row / 8} for row in range(90)], packed=True)

        for shift in [40, 63, 80, 120]:
            values = [Decimal((1 << shift) + (row % 1025) * 17) for row in range(2050)]
            save(f"decimal-dictionary-{shift}", pa.decimal128(38, 0), values)
        for name, data_type, make_value in [
            ("bool", pa.bool_(), lambda row: row % 3 == 0),
            ("int32", pa.int32(), lambda row: (row % 129) * 7919 - 500_000),
            ("uint64", pa.uint64(), lambda row: (1 << 50) + (row % 129) * 7919),
            ("float", pa.float32(), lambda row: (row % 129) / 8),
            ("double", pa.float64(), lambda row: (row % 129) / 8),
            ("string", pa.string(), lambda row: f"category-{row % 129:03d}-shared-value"),
            ("large-string", pa.large_string(), lambda row: f"category-{row % 129:03d}-shared-value"),
            ("binary", pa.binary(), lambda row: bytes([row % 129, 0, 255])),
            ("large-binary", pa.large_binary(), lambda row: bytes([row % 129, 0, 255])),
            ("fixed-binary", pa.binary(4), lambda row: bytes([row % 129, 0, 255, 1])),
            ("date32", pa.date32(), lambda row: 18_000 + row % 129),
            ("time64", pa.time64("ns"), lambda row: 123_456_789 + row % 129),
            ("timestamp", pa.timestamp("ns", "UTC"), lambda row: 1_700_000_000_000_000_000 + row % 129),
            ("duration", pa.duration("us"), lambda row: -10_000 + row % 129),
        ]:
            values = [None if row % 31 == 0 else make_value(row) for row in range(2051)]
            save(f"stable-scalar-{name}", data_type, values)

        numbers = pa.list_(pa.int32())
        mapping = pa.map_(pa.string(), pa.int32())
        structured_map = pa.map_(pa.string(), pa.struct([
            pa.field("number", pa.int32()), pa.field("items", numbers),
        ]))
        save("nested-map", mapping, [None, [], [("a", 1), ("b", None)], [("c", -2)]])
        save("nested-struct-map", structured_map, [None, [], [
            ("a", {"number": 1, "items": [1, None, 3]}), ("b", None),
        ]])
        save("nested-list-map", pa.list_(mapping), [None, [], [None, [("a", 1), ("b", None)]], [[]]])
        save("nested-list-struct", pa.list_(pa.struct([
            pa.field("name", pa.string()), pa.field("items", numbers),
        ])), [None, [], [None, {"name": "a", "items": [1, None, 3]}, {"name": None, "items": []}]])
        save("nested-struct-map-list", pa.struct([pa.field("values", pa.map_(pa.string(), numbers))]),
             [None, {"values": None}, {"values": []}, {"values": [("a", [1, None]), ("b", None)]}])
        def supported(file, minor):
            if file.stem.startswith("compaction-"):
                return minor == 2
            if file.stem == "compressed-tensor":
                return minor == 3
            if minor == 1 and ("map" in file.stem or
                               file.stem.startswith("packed-") and file.stem != "packed-fixed"):
                return False
            return True

        def compare(file, dataset):
            with pa.memory_map(str(file)) as reader:
                expected = pa.ipc.open_file(reader).read_all()
            if any(pa.types.is_dictionary(column.type) for column in expected.columns):
                expected = pa.Table.from_arrays([
                    column.combine_chunks().dictionary_decode()
                    if pa.types.is_dictionary(column.type) else column
                    for column in expected.columns
                ], names=expected.column_names)
            try:
                actual = lance.dataset(str(dataset)).to_table()
            except Exception as error:
                raise AssertionError(f"Failed reading {file.name} from {dataset}") from error
            try:
                actual.validate(full=True)
            except Exception as error:
                raise AssertionError(f"Invalid Arrow output for {file.name} in {dataset}") from error
            if actual.equals(expected):
                return
            # Lance may preserve different field metadata or nullability in its schema.
            if not actual.cast(expected.schema).equals(expected):
                raise AssertionError(f"{file.stem} differs from its Arrow input")

        files = sorted(source.glob("*.arrow"))
        written = read = 0
        for minor in [1, 2, 3]:
            stable_source = Path(directory) / f"source-2-{minor}"
            stable_output = Path(directory) / f"output-2-{minor}"
            native = Path(directory) / f"native-2-{minor}"
            stable_source.mkdir()
            stable_output.mkdir()
            native.mkdir()
            stable_files = [file for file in files if supported(file, minor)]
            for file in stable_files:
                shutil.copyfile(file, stable_source / file.name)
            subprocess.run(["node", str(root / "scripts/check-release-interop.mjs"),
                            str(stable_source), str(stable_output), str(minor)], cwd=root, check=True)
            for file in stable_files:
                compare(file, stable_output / file.stem)
                written += 1
                # PyLance cannot encode Arrow dictionaries with temporal values.
                if file.stem.startswith("arrow-dict-"):
                    continue
                if file.stem.startswith("compaction-"):
                    dataset = lance.dataset(str(stable_output / file.stem))
                    nulls = dataset.to_table().column("value").null_count
                    count = dataset.count_rows()
                    assert nulls > 0
                    dataset.delete("value IS NULL")
                    remaining = lance.dataset(str(stable_output / file.stem)).to_table()
                    assert remaining.num_rows == count - nulls
                    assert remaining.column("value").null_count == 0
                    continue
                # Native packed structs containing nullable tensor items can panic during writing.
                if file.stem.startswith("packed-") and file.stem not in {"packed-simple", "packed-fixed"}:
                    continue
                with pa.memory_map(str(file)) as reader:
                    table = pa.ipc.open_file(reader).read_all()
                try:
                    lance.write_dataset(table, str(native / file.stem), data_storage_version=f"2.{minor}")
                except (KeyboardInterrupt, SystemExit):
                    raise
                except BaseException as error:
                    raise AssertionError(f"Failed writing native 2.{minor} {file.name}") from error
                read += 1
            subprocess.run(["node", str(root / "scripts/check-release-read.mjs"),
                            str(source), str(native)], cwd=root, check=True)
        print(f"Verified {written} TypeScript-written and {read} native-written datasets with PyLance {version}")


if __name__ == "__main__":
    main()
