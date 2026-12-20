"""Generate packed Struct fixtures with pylance==15.0.0 and pyarrow==26.0.1."""

import argparse
from pathlib import Path

import lance
import pyarrow as pa


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    cases = {
        "2.0": (
            pa.struct([
                pa.field("id", pa.int32(), nullable=False),
                pa.field("point", pa.list_(pa.field("item", pa.list_(pa.int32(), 3), nullable=False), 2), nullable=False),
            ]),
            [{"id": 1, "point": [[1, 2, 3], [4, 5, 6]]}, {"id": 2, "point": [[7, 8, 9], [10, 11, 12]]}],
            False,
        ),
        "2.1": (
            pa.struct([pa.field("id", pa.int32(), nullable=False), pa.field("score", pa.float32(), nullable=False)]),
            [None, {"id": 1, "score": 2.5}, {"id": 2, "score": -0.5}],
            True,
        ),
        "2.2": (
            pa.struct([
                pa.field("id", pa.int32(), nullable=False),
                pa.field("label", pa.string(), nullable=False),
                pa.field("point", pa.list_(pa.field("item", pa.int32(), nullable=True), 4), nullable=False),
            ]),
            [None, {"id": 1, "label": "oak", "point": [1, None, 3, 4]},
             {"id": 2, "label": "é", "point": [5, 6, 7, 8]}],
            True,
        ),
    }
    for version, (data_type, values, nullable) in cases.items():
        schema = pa.schema([pa.field("packed", data_type, nullable=nullable, metadata={b"lance-encoding:packed": b"true"})])
        table = pa.Table.from_arrays([pa.array(values, type=data_type)], schema=schema)
        name = f"v{version}-packed"
        dataset = lance.write_dataset(table, str(output / name), data_storage_version=version)
        with pa.OSFile(str(output / f"{name}.arrow"), "wb") as sink:
            with pa.ipc.new_file(sink, dataset.schema) as writer:
                writer.write_table(dataset.to_table())


if __name__ == "__main__":
    main()
