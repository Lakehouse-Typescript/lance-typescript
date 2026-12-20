"""Generate temporal, binary, and Null fixtures with pylance 15 and pyarrow 26."""

import argparse
from datetime import date, timedelta
from pathlib import Path

import lance
import pyarrow as pa


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    count = 513

    def values(make):
        return [None if i % 13 == 0 else make(i) for i in range(count)]

    columns = {
        'date': pa.array(values(lambda i: date(2000, 1, 1) + timedelta(days=i)), type=pa.date32()),
        'time': pa.array(values(lambda i: i * 1000), type=pa.time64('us')),
        'duration': pa.array(values(lambda i: i * 10000), type=pa.duration('ns')),
        'binary': pa.array(values(lambda i: bytes([i % 256, 0, 255])), type=pa.binary()),
        'large_binary': pa.array(values(lambda i: bytes([i % 256]) * (i % 9)), type=pa.large_binary()),
    }
    for version in ('2.1', '2.2', '2.3'):
        fields = dict(columns)
        if version == '2.3':
            fields['nulls'] = pa.nulls(count)
        table = pa.table(fields)
        name = f'v{version}-temporal'
        lance.write_dataset(table, str(output / name), data_storage_version=version)
        with pa.OSFile(str(output / f'{name}.arrow'), 'wb') as sink:
            with pa.ipc.new_file(sink, table.schema) as writer:
                writer.write_table(table)


if __name__ == '__main__':
    main()
