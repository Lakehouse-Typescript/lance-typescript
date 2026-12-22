"""Generate the index compaction fixture with pylance==15.0.0 and pyarrow==26.0.1."""

import argparse
import random
from pathlib import Path

import lance
import pyarrow as pa


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    rng = random.Random(18)
    count = 1024
    vectors = pa.FixedSizeListArray.from_arrays(
        pa.array([rng.random() for _ in range(count * 8)], type=pa.float32()), 8
    )
    table = pa.table({
        "id": pa.array(range(count), type=pa.int32()),
        "category": pa.array([i % 4 for i in range(count)], type=pa.int32()),
        "body": pa.array(["apple pear" if i % 2 else "orange pear" for i in range(count)]),
        "vector": vectors,
    })
    dataset = lance.write_dataset(table, str(output), max_rows_per_file=512)
    for column, kind in [("id", "BTREE"), ("category", "BITMAP"), ("body", "INVERTED")]:
        dataset.create_scalar_index(column, kind, name=f"{column}_{kind}")
        dataset = lance.dataset(str(output))
    dataset.create_index("vector", "IVF_PQ", name="vector_pq", num_partitions=2, num_sub_vectors=2)


if __name__ == "__main__":
    main()
