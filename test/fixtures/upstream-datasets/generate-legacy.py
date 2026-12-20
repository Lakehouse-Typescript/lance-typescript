"""Generate a legacy Lance 0.2 file fixture with pylance==15.0.0 and pyarrow==26.0.1."""

import argparse
from pathlib import Path

import lance
import pyarrow as pa


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    pair = pa.struct([("a", pa.int32()), ("b", pa.string())])
    table = pa.table({
        "id": pa.array([1, 2, 3, 4, 5, 6], type=pa.int32()),
        "flag": pa.array([True, None, False, True, False, None], type=pa.bool_()),
        "name": pa.array(["oak", None, "", "é", "oak", "x"], type=pa.string()),
        "bytes": pa.array([b"abc", None, b"", b"\x00", b"xyz", b"\xff"], type=pa.binary()),
        "values": pa.array([[1, None], None, [], [3], [4, 5], [6]], type=pa.list_(pa.int32())),
        "detail": pa.array([{"a": 1, "b": "x"}, None, {"a": None, "b": ""},
                            {"a": 4, "b": None}, None, {"a": 6, "b": "z"}], type=pair),
        "events": pa.array([[{"a": 1, "b": "x"}, None], None, [], [{"a": 4, "b": None}],
                            [None], [{"a": 6, "b": "z"}]], type=pa.list_(pair)),
        "fixed": pa.array([[1, 2], None, [3, None], [4, 5], [6, 7], [8, 9]],
                          type=pa.list_(pa.int32(), 2)),
        "dictionary": pa.array(["red", "blue", None, "red", "green", "blue"]).dictionary_encode(),
    })
    dataset = lance.write_dataset(table, str(output / "v0.2-legacy"),
                                  data_storage_version="0.1", max_rows_per_group=2)
    with pa.OSFile(str(output / "v0.2-legacy.arrow"), "wb") as sink:
        with pa.ipc.new_file(sink, dataset.schema) as writer:
            writer.write_table(dataset.to_table())


if __name__ == "__main__":
    main()
