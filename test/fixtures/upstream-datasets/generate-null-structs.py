"""Generate nullable Struct fixtures with pylance and pyarrow."""

import argparse
from pathlib import Path

import lance
import pyarrow as pa


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    value_type = pa.struct([("nothing", pa.null()), ("number", pa.int32())])
    values = [{"nothing": None, "number": 1}, None, {"nothing": None, "number": None},
              {"nothing": None, "number": 2}]
    table = pa.table({"value": pa.array(values, type=value_type)})
    for version in ["2.1", "2.2"]:
        lance.write_dataset(table, str(output / f"v{version}-null-struct"), data_storage_version=version)

    # Lance 2.0 stores these Structs as all-valid SimpleStruct markers, even when
    # their Arrow fields are nullable. Empty Lists also produce zero-row pages.
    item = pa.struct([
        pa.field("name", pa.string(), nullable=False),
        pa.field("count", pa.int32()),
    ])
    group = pa.struct([
        pa.field("detail", item),
        pa.field("items", pa.list_(item)),
    ])
    legacy = pa.table({
        "group": pa.array([
            {"detail": {"name": "", "count": None}, "items": []},
            {"detail": {"name": "oak", "count": 1}, "items": []},
            {"detail": {"name": "é", "count": 2}, "items": None},
            {"detail": {"name": "elm", "count": None},
             "items": [{"name": "ash", "count": 3}]},
        ], type=group),
        "entries": pa.array([[], [], [{"name": "", "count": 4}], None], type=pa.list_(item)),
    })
    name = "v2.0-nullable-struct-schema"
    dataset = lance.write_dataset(legacy, str(output / name), data_storage_version="2.0", max_rows_per_group=2)
    reference = dataset.to_table()
    with pa.OSFile(str(output / f"{name}.arrow"), "wb") as sink:
        with pa.ipc.new_file(sink, reference.schema) as writer:
            writer.write_table(reference)


if __name__ == "__main__":
    main()
