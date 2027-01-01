# Lance TypeScript

Write Arrow columns to a Lance dataset, then query it with SQL or search by text and vector similarity. From Node.js, you can scan one column at a time, build indexes and manage datasets in a catalog.

Node.js 22.15+ · [`lance-typescript` on npm](https://www.npmjs.com/package/lance-typescript) · [Quick start](#quick-start) · [Install from source](#install-from-source) · [Next step](#verify-a-nearest-neighbor) · [Features](https://github.com/Lakehouse-Typescript/lance-typescript/blob/main/FEATURES.md) · [Guide](https://github.com/Lakehouse-Typescript/lance-typescript/blob/main/GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES)

## Quick start

```sh
npm install lance-typescript arrow-typescript
```

Save this as `scores.mts`. It stores two scores in a temporary dataset, adds them up and removes the temporary directory.

```ts
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { tableFromArrays } from "arrow-typescript";
import { createLanceDataset } from "lance-typescript";
import { NodeLanceStorage } from "lance-typescript/node";

const dir = await mkdtemp(join(tmpdir(), "lance-"));
try {
  const table = tableFromArrays({ score: new Int32Array([12, 34]) });
  const dataset = await createLanceDataset(new NodeLanceStorage(dir), table);
  console.log("Rows:", String(await dataset.countRows()));
  let total = 0;
  for await (const score of dataset.scanPrimitiveColumn(0)) {
    total += Number(score);
  }
  console.log("Total:", total);
} finally {
  await rm(dir, { recursive: true, force: true });
}
```

Run `node --experimental-strip-types scores.mts`. You’ll see `Rows: 2` and `Total: 46`.

The `0` in `scanPrimitiveColumn(0)` is the field ID for `score`. For an existing dataset, find the ID in `dataset.schema`.

## Search vectors from ClickHouse

Pass a ClickHouse [Arrow IPC file or stream](docs/guide.md#search-vectors-from-arrow-ipc) to `createLanceDataset`. Set `vectorDimensions: { embedding: 3 }` to search a three-element `Array(Float32)` column as a vector and keep the other columns intact.

For large results, [stream an HTTP response body or Arrow batches](docs/guide.md#stream-arrow-batches-into-one-version) into a single dataset version.

## Verify a nearest neighbor

In the [ledger search example](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs/blob/main/docs/guides/ledger-search.md), Lance and Doris read the same ClickHouse export. Compare the nearest result with the SQL calculation using the original ledger ID.

## Install from source

From the repository root, install this checkout in a temporary project. The last command imports `createLanceDataset` from the archive and prints its name.

```sh
npm install
app=$(mktemp -d)
npm pack --silent --pack-destination "$app"
npm --prefix "$app" install "$app"/*.tgz
(cd "$app" && node --input-type=module -e "import { createLanceDataset } from 'lance-typescript'; console.log(createLanceDataset.name)")
```

## Guides

[Hybrid text and vector search](docs/guide.md#combine-text-and-vector-search) · [Search and index datasets](docs/guide.md) · [Read from S3](https://github.com/Lakehouse-Typescript/lance-typescript/blob/main/GUIDE.md#read-compressed-objects-from-s3) · [Inspect a file](https://github.com/Lakehouse-Typescript/lance-typescript/blob/main/GUIDE.md#inspect-a-single-file) · [Development](https://github.com/Lakehouse-Typescript/lance-typescript/blob/main/GUIDE.md#development)
