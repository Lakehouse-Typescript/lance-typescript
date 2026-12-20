# lance-typescript

Read and write Lance data from TypeScript and JavaScript. The package includes
vector and full-text search, SQL queries, index creation, and catalog APIs.

[Quick start](#quick-start) · [Guides](docs/index.md) · [Development](#development) · [License](LICENSE)

## Quick start

Use Node.js 22.15 or newer. Install the package and open a local Lance table:

```sh
npm install lance-typescript
```

```ts
import { LanceDataset } from "lance-typescript";
import { NodeLanceStorage } from "lance-typescript/node";

const dataset = await LanceDataset.open(new NodeLanceStorage("./my-table"));
const score = dataset.schema.find((field) => field.name === "score");
const rowCount = await dataset.countRows();
console.log(`Rows: ${rowCount}`);

if (score === undefined) throw new Error("score field is missing");
for await (const value of dataset.scanPrimitiveColumn(score.id)) {
  console.log(value);
}
```

See the [quick-start and API guide](docs/guide.md) for storage setup, scans,
SQL, vector search, full-text indexes, table writes, and catalogs. The
[documentation index](docs/index.md) groups examples by task.

## Development

```sh
npm install
npm test
```

See the [build and package notes](docs/guide.md#build).

## License

Apache-2.0. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES).
