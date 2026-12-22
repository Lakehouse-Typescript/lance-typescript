"""Generate the PyLance 15 float and repeated-string fixtures."""

from pathlib import Path

import lance
import pyarrow as pa


if __name__ == "__main__":
    output = Path(__file__).parent
    table = pa.table({
        "float": pa.array([row / 1000 for row in range(1000)], type=pa.float64()),
        "string": pa.array([f"category-{row // 30}" for row in range(1000)]),
    })
    for version in ("2.1", "2.2"):
        lance.write_dataset(table, str(output / f"v{version}"), data_storage_version=version)
