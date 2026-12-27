# Lance TypeScript — Vector and full-text search

Read, write, and search Lance datasets in TypeScript and JavaScript with vector search, full-text queries, and SQL. Create indexes for repeated queries and manage datasets through the catalog APIs.

Node.js 22.15+ · [`lance-typescript` on npm][lh-pkg] · [Ecosystem][lh-hub]

[Quick start](#quick-start) · [Features](https://github.com/Lakehouse-Typescript/lance-typescript/blob/main/FEATURES.md) · [Guides](docs/index.md) · [Development](#development) · [License](LICENSE)

Arrow APIs use `Table`, `RecordBatch`, and `Schema` from `arrow-typescript`.
Rows are plain objects, list values are arrays, and maps are ordered pairs.
Timestamps expose integer ticks in the declared unit and decimals expose
unscaled `bigint` values.

## Quick start

Use Node.js 22.15 or newer. Create a temporary Lance table with two scores,
read them back, and remove the table when finished.

```sh
npm install lance-typescript arrow-typescript
```

Save this as `scores.mts` and run `node --experimental-strip-types scores.mts`.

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
  for await (const score of dataset.scanPrimitiveColumn(0)) {
    console.log(score);
  }
} finally {
  await rm(dir, { recursive: true, force: true });
}
```

The output is `Rows: 2`, followed by `12` and `34` on separate lines.
`countRows()` gives the dataset size. The scan uses the zero-based index
of `score` and yields one value at a time. You can compute a running total
inside the loop while keeping only the current sum in memory.

See the [quick-start and API guide](docs/guide.md) for storage setup, scans,
SQL, vector search, full-text indexes, table writes, and catalogs. The
[documentation index](docs/index.md) groups examples by task.

## Read compressed objects from S3

Install `npm install lance-typescript @aws-sdk/client-s3` for
`import { S3LanceStorage } from 'lance-typescript/s3'`. For a custom
`LanceCompressionCodecs` decoder, check `maxOutputLength` before allocating
and enforce it while expanding the data. The reader also checks the returned
byte count. An oversized result raises `UNSUPPORTED_FEATURE` and a result
shorter than its declared length raises `CORRUPT_FILE`.

## Inspect a single file

Use `lance-typescript/file` for `openLanceFile`, `openLanceV1File`,
`parseLanceFileFooter` and `LANCE_FOOTER_SIZE`. The same entry point exports
the random-access input types and file writers. Use `lance-typescript` for
dataset creation, opening and scans.

## Development

```sh
npm install
npm test
```

See the [build and package notes](docs/guide.md#build).

## License

Apache-2.0. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES).

[lh-pkg]: https://www.npmjs.com/package/lance-typescript
[lh-hub]: https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs

### Dataset buffer integrity

New dataset data files include an IEEE CRC-32 per encoded page and column
buffer in optional protobuf field 51001 of the page and column metadata.
Reads through the buffer APIs check the stored bytes before decoding and
raise `CORRUPT_FILE` on mismatch. Older files without checksums still read.
This covers the buffers read by a query. It does not validate unread columns,
external blobs or index files. Standalone file writers can request the same
metadata with `bufferChecksums: true`.
