# Lance TypeScript — Vector search and full-text indexes for Node.js

Write Arrow columns to Lance datasets, scan rows and search with vectors, text or SQL. Use the TypeScript API to create indexes and manage datasets in a catalog.

Node.js 22.15+ · [`lance-typescript` on npm](https://www.npmjs.com/package/lance-typescript) · [Quick start](#quick-start) · [Features](https://github.com/Lakehouse-Typescript/lance-typescript/blob/main/FEATURES.md) · [Guide](https://github.com/Lakehouse-Typescript/lance-typescript/blob/main/GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES)

## Quick start

```sh
npm install lance-typescript arrow-typescript
```

Save this as `scores.mts`. It writes two scores to a temporary dataset, scans the score column and removes the directory on exit.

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

Run `node --experimental-strip-types scores.mts`. You’ll see `Rows: 2` and `Total: 46`. In this new dataset the score field has ID `0`. For existing datasets, look up the field ID in `dataset.schema`.

## Guides

[Hybrid text and vector search](docs/guide.md#combine-text-and-vector-search) · [Search and index datasets](docs/guide.md) · [Read from S3](https://github.com/Lakehouse-Typescript/lance-typescript/blob/main/GUIDE.md#read-compressed-objects-from-s3) · [Inspect a file](https://github.com/Lakehouse-Typescript/lance-typescript/blob/main/GUIDE.md#inspect-a-single-file) · [Development](https://github.com/Lakehouse-Typescript/lance-typescript/blob/main/GUIDE.md#development)
