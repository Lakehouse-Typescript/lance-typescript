"""Generate nullable Null FixedSizeList fixtures with pylance and pyarrow."""

import argparse
from pathlib import Path

import lance
import pyarrow as pa


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)

    tensor = pa.list_(pa.null(), 2)
    nested = pa.list_(tensor, 2)
    struct = pa.struct([("tensor", tensor), ("label", pa.string())])
    table = pa.table({
        "tensor": pa.array([[None, None], None, [None, None], None], type=tensor),
        "nested": pa.array([[[None, None], None], None, [None, [None, None]], [None, None]], type=nested),
        "list": pa.array([[[None, None], None], None, [], [[None, None]]], type=pa.list_(tensor)),
        "struct": pa.array([{"tensor": [None, None], "label": "a"}, None,
                            {"tensor": None, "label": "b"}, {"tensor": [None, None], "label": None}], type=struct),
        "list_struct": pa.array([[{"tensor": [None, None], "label": "a"}],
                                 [{"tensor": None, "label": "b"}], None, []], type=pa.list_(struct)),
    })
    for version, name in [("2.1", "v2.1-null-tensors"), ("2.2", "v2.2-null-tensors")]:
        dataset = lance.write_dataset(
            table, str(output / name), data_storage_version=version, max_rows_per_group=2,
        )
        reference = dataset.to_table()
        with pa.OSFile(str(output / f"{name}.arrow"), "wb") as sink:
            with pa.ipc.new_file(sink, reference.schema) as writer:
                writer.write_table(reference)


if __name__ == "__main__":
    main()
