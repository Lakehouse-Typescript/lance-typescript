"""Generate nullable packed schema fixtures with pylance==15.0.0 and pyarrow==26.0.1."""

import argparse
from pathlib import Path

import lance
import pyarrow as pa


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([
        pa.field("packed", pa.struct([pa.field("a", pa.int32()), pa.field("b", pa.float64())]),
                 metadata={b"lance-encoding:packed": b"true"}),
    ])
    for version in ["2.0", "2.1", "2.2", "2.3"]:
        values = ([{"a": 1, "b": 2.5}, {"a": 2, "b": 4.5}] if version == "2.0"
                  else [{"a": 1, "b": 2.5}, None, {"a": 3, "b": 4.5}])
        table = pa.Table.from_pylist([{"packed": value} for value in values], schema=schema)
        lance.write_dataset(table, str(output / f"v{version}-packed-nullable-schema"), data_storage_version=version)


if __name__ == "__main__":
    main()
