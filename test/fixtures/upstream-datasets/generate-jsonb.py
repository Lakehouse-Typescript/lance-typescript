"""Generate a JSONB fixture with pylance==15.0.0 and pyarrow==26.0.1."""

import argparse
from pathlib import Path

import lance
import pyarrow as pa


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    values = [
        '{"z":null,"a":[true,false,0,-128,-129,256,65536]}',
        '{"unicode":"café 🦊","nested":{"b":2,"a":1}}',
        '[{},[],"",-0.25,1.5,1e20]',
        '"line\\nquote\\\""',
        'null', 'true', 'false', '-9223372036854775808', '18446744073709551615', None,
    ]
    table = pa.table({"value": pa.array(values, type=pa.json_())})
    dataset = lance.write_dataset(table, str(output / "v2.2-jsonb"), data_storage_version="2.2")
    with pa.OSFile(str(output / "v2.2-jsonb.arrow"), "wb") as sink:
        with pa.ipc.new_file(sink, dataset.schema) as writer:
            writer.write_table(dataset.to_table())


if __name__ == "__main__":
    main()
