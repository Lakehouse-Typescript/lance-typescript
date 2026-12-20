"""Generate opt-in Lance 2.3 fixtures with pylance 15 and pyarrow 26."""

import argparse
import math
from pathlib import Path

import lance
import pyarrow as pa


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    count = 1153
    pair = pa.struct([('number', pa.int32()), ('label', pa.string())])
    tensor = pa.list_(pa.list_(pa.float32(), 3), 2)
    fields = [
        pa.field('id', pa.int32()),
        pa.field('runs', pa.int64()),
        pa.field('text', pa.string(), metadata={b'lance-encoding:compression': b'fsst'}),
        pa.field('float', pa.float32(), metadata={b'lance-encoding:alp': b'on'}),
        pa.field('double', pa.float64(), metadata={b'lance-encoding:compression': b'pcodec'}),
        pa.field('tensor', tensor),
        pa.field('lists', pa.list_(pa.list_(pa.int32()))),
        pa.field('pairs', pa.list_(pair)),
    ]
    arrays = [
        pa.array(range(count), type=pa.int32()),
        pa.array([None if i % 31 == 0 else (i // 29) % 5 for i in range(count)], type=pa.int64()),
        pa.array([None if i % 23 == 0 else f'common prefix {i % 17} {"abc" * (i % 5)}' for i in range(count)]),
        pa.array([None if i % 19 == 0 else (i % 97) / 10 for i in range(count)], type=pa.float32()),
        pa.array([math.sin(i / 19) for i in range(count)], type=pa.float64()),
        pa.array([None if i % 17 == 0 else [[i / 10, None, 2.0], [3.0, i % 7, 4.0]]
                  for i in range(count)], type=tensor),
        pa.array([None if i % 11 == 0 else [[i % 5, None], [], None] for i in range(count)],
                 type=pa.list_(pa.list_(pa.int32()))),
        pa.array([None if i % 13 == 0 else [{'number': i % 7, 'label': f'key-{i % 5}'}, None]
                  for i in range(count)], type=pa.list_(pair)),
    ]
    table = pa.Table.from_arrays(arrays, schema=pa.schema(fields))
    lance.write_dataset(table, str(output / 'v2.3-planar'), data_storage_version='2.3')
    with pa.OSFile(str(output / 'v2.3-planar.arrow'), 'wb') as sink:
        with pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)


if __name__ == '__main__':
    main()
