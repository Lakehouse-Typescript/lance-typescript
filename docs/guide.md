# lance-typescript

[Project overview](../README.md) · [Quick start](../README.md#quick-start) · [Features](../FEATURES.md) · [Guide](../GUIDE.md)

Read and write Lance data from TypeScript and JavaScript. The package includes
runtime-neutral storage APIs and adapters for Node.js, HTTP, S3, and Google Cloud
Storage.

[Quick start](#read-a-table) · [Documentation index](index.md) · [Development](#build) · [License](#license)

<details>
<summary>Contents</summary>

- [Install](#install)
- [Read a table](#read-a-table)
- [Read an HTTP-hosted table](#read-an-http-hosted-table)
- [Search vectors](#search-vectors)
- [Combine text and vector search](#combine-text-and-vector-search)
- [Run SQL queries](#run-sql-queries)
- [Tokenize text for full-text search](#tokenize-text-for-full-text-search)
- [Create a full-text index](#create-a-full-text-index)
- [Build an IVF_FLAT vector index](#build-an-ivf_flat-vector-index)
- [Build an IVF_HNSW_FLAT vector index](#build-an-ivf_hnsw_flat-vector-index)
- [Build an IVF_PQ vector index](#build-an-ivf_pq-vector-index)
- [Build an IVF_HNSW_PQ or IVF_HNSW_SQ vector index](#build-an-ivf_hnsw_pq-or-ivf_hnsw_sq-vector-index)
- [Build an IVF_SQ vector index](#build-an-ivf_sq-vector-index)
- [Build an IVF_RQ vector index](#build-an-ivf_rq-vector-index)
- [Build a BTree index](#build-a-btree-index)
- [Build a Bitmap index](#build-a-bitmap-index)
- [Build a Bloom Filter index](#build-a-bloom-filter-index)
- [Build a Zone Map index](#build-a-zone-map-index)
- [Read a Lance file](#read-a-lance-file)
- [Create a table](#create-a-table)
- [Update table metadata](#update-table-metadata)
- [Zone write seeds](#zone-write-seeds)
- [Write a Lance file](#write-a-lance-file)
- [Directory Catalog V1](#directory-catalog-v1)
- [Storage adapters](#storage-adapters)
- [Directory Catalog V2](#directory-catalog-v2)
- [REST Catalog](#rest-catalog)
- [Build](#build)
- [Specification layers](#specification-layers)
- [License](#license)

</details>


## Install

```sh
npm install lance-typescript
```

The Node.js storage adapter requires Node.js 22.15 or newer. The web adapter
uses the Fetch API and HTTP byte-range requests.

The S3 adapter uses the optional AWS SDK v3 S3 client:

```sh
npm install @aws-sdk/client-s3
```

The Google Cloud Storage adapter uses the Google Cloud Storage client:

```sh
npm install @google-cloud/storage
```

The Azure Blob Storage adapter uses the Azure Blob client:

```sh
npm install @azure/storage-blob @azure/identity
```

## Read a table

```ts
import { LanceDataset } from 'lance-typescript';
import { NodeLanceStorage } from 'lance-typescript/node';

const dataset = await LanceDataset.open(new NodeLanceStorage('./my-table'));
const score = dataset.schema.find((field) => field.name === 'score');
const numRows = await dataset.countRows();

if (score === undefined) throw new Error('score field is missing');
console.log(numRows);

for await (const value of dataset.scanPrimitiveColumn(score.id)) {
  console.log(value);
}
```

## Read an HTTP-hosted table

`FetchLanceStorage` reads files with HTTP byte ranges. Supply a callback that
lists the dataset files available on your server.

```ts
import { LanceDataset } from 'lance-typescript';
import { FetchLanceStorage } from 'lance-typescript/web';

const tableFiles = await (await fetch('https://storage.example/my-table/files.json')).json() as string[];
const storage = new FetchLanceStorage('https://storage.example/my-table/', {
  list: async (prefix) => tableFiles.filter((path) => path.startsWith(prefix + '/')),
});
const dataset = await LanceDataset.open(storage);
console.log(await dataset.countRows());
```

Connect a cloud object-store SDK with `ObjectStoreLanceStorage`. It maps caller-
provided operations for listing, object metadata, range reads, and conditional
object creation, and routes external base-path and Blob URI reads through the
same client:

```ts
import { LanceDataset, ObjectStoreLanceStorage } from 'lance-typescript';

const storage = new ObjectStoreLanceStorage({
  rootUri: 's3://bucket/my-table/',
  list: (rootUri, prefix) => objectStore.listKeys(rootUri, prefix),
  getSize: (location) => objectStore.getSize(location),
  readRange: (location, offset, length, options) =>
    objectStore.readRange(location, offset, length, options?.signal),
  writeIfAbsent: (rootUri, path, contents) =>
    objectStore.putIfAbsent(rootUri, path, contents),
  mutateIfUnchanged: (rootUri, path, expected, replacement) =>
    objectStore.compareAndSwap(rootUri, path, expected, replacement),
  deleteIfExists: (rootUri, path) => objectStore.deleteIfExists(rootUri, path),
});
const dataset = await LanceDataset.open(storage);
```

Range callbacks receive an `ObjectStoreLanceLocation` with `kind` set to
`root`, `basePath`, or `uri`, so the SDK can resolve each location with its
configured credentials and endpoint. Configure `listRecursive` when the SDK
provides recursive listing, and conditional mutation callbacks for atomic tag
and reference updates.

For AWS S3 or an S3-compatible endpoint, use the ready-to-configure adapter:

```ts
import { S3Client } from '@aws-sdk/client-s3';
import { LanceDataset } from 'lance-typescript';
import { S3LanceStorage } from 'lance-typescript/s3';

const storage = new S3LanceStorage({
  client: new S3Client({ region: 'us-east-1' }),
  bucket: 'my-bucket',
  prefix: 'my-table',
});
const dataset = await LanceDataset.open(storage);
```

The adapter paginates object listings, reads file ranges, and uses S3
conditional requests for immutable object creation and ETag-guarded updates.

For Google Cloud Storage, use the SDK adapter with a `Storage` client:

```ts
import { Storage } from '@google-cloud/storage';
import { LanceDataset } from 'lance-typescript';
import { GoogleCloudStorageLanceStorage } from 'lance-typescript/gcs';

const storage = new GoogleCloudStorageLanceStorage({
  client: new Storage(),
  bucket: 'my-bucket',
  prefix: 'my-table',
});
const dataset = await LanceDataset.open(storage);
```

The adapter paginates object listings, streams byte-range reads, and uses
generation preconditions for immutable creation and updates. External base paths
and Blob values can reference `gs://` locations through the same client.

For Azure Blob Storage, pass a configured `BlobServiceClient` and the container
that holds the table:

```ts
import { DefaultAzureCredential } from '@azure/identity';
import { BlobServiceClient } from '@azure/storage-blob';
import { LanceDataset } from 'lance-typescript';
import { AzureBlobLanceStorage } from 'lance-typescript/azure';

const client = new BlobServiceClient(
  'https://myaccount.blob.core.windows.net',
  new DefaultAzureCredential(),
);
const storage = new AzureBlobLanceStorage({
  client,
  container: 'my-container',
  prefix: 'my-table',
});
const dataset = await LanceDataset.open(storage);
```

The adapter supports `az://` table and external Blob locations, ranged reads,
conditional object updates, and streamed block uploads. Configure the Azure
client with the credentials and endpoint used by your application.

## Search vectors from Arrow IPC

ClickHouse sends `Array(Float32)` as an Arrow List. Declare the number of
coordinates to store that column as a searchable FixedSizeList. The other
columns keep their Arrow types, including Int64 IDs, fixed-scale decimals
and microsecond timestamps.

For example, save the result of this query as `orders.arrows`.

```sql
SELECT id, amount, label, embedding, created
FROM orders
ORDER BY id
SETTINGS output_format_arrow_string_as_string = 1
FORMAT ArrowStream
```

Create a new Lance dataset and look up the nearest order.

```ts
import { readFile } from 'node:fs/promises';
import { createLanceDataset, createLanceIvfFlatIndex } from 'lance-typescript';
import { NodeLanceStorage } from 'lance-typescript/node';

const storage = new NodeLanceStorage('./orders.lance');
const options = { vectorDimensions: { embedding: 3 } };
const dataset = await createLanceDataset(storage, await readFile('orders.arrows'), options);
const embedding = dataset.schema.find((field) => field.name === 'embedding');
if (!embedding) throw new Error('Expected an embedding column');
const indexed = await createLanceIvfFlatIndex(storage, embedding.id, { numPartitions: 1 });
const hits = await indexed.searchVector(embedding.id, [0, 1, 0], { k: 1 });
for (const row of hits) console.log(row.id, row.label, row._distance);
```

Both `createLanceDataset` and `appendLanceDataset` accept an Arrow Table,
a RecordBatch, or a complete Arrow IPC file or stream as a `Uint8Array` or
`ArrayBuffer`. A Node.js Buffer also works. A complete input produces
one fragment when it contains rows. For a large feed, [stream the
batches into one version](#stream-arrow-batches-into-one-version).

Use the same `vectorDimensions` on every append. Each named top-level
List, LargeList or FixedSizeList can hold Float16, Float32 or Float64.
Every present vector must contain exactly the declared number of finite
coordinates. A null parent in a nullable column represents an absent
embedding. Search ranks the present vectors. Lists outside the mapping
retain their original layout.

## Stream Arrow batches into one version

Pass a Node.js byte stream, a Web response body, or an async iterable of
Arrow IPC byte chunks to either writer. Use the Arrow **stream** format
for chunks and the complete `Uint8Array` for an Arrow **file**. An async
iterable of `RecordBatch` objects works directly, including another
Lance dataset’s `scanBatches(fieldIds)` result.

```ts
import { createReadStream } from 'node:fs';
import { appendLanceDataset, createLanceDataset } from 'lance-typescript';
import { NodeLanceStorage } from 'lance-typescript/node';

const storage = new NodeLanceStorage('./order-stream.lance');
const options = { vectorDimensions: { embedding: 3 } };
const initial = await createLanceDataset(storage, createReadStream('orders.arrows'), options);

async function addOrders(url: URL, signal: AbortSignal) {
  const response = await fetch(url, { signal });
  if (!response.ok || !response.body) throw new Error('Expected an ArrowStream response');
  return appendLanceDataset(storage, response.body, {
    ...options, signal, expectedVersion: initial.version,
  });
}
```

The writer finishes each nonempty batch as a fragment before requesting
the next batch. Memory follows the input chunk, the current batch, Arrow
dictionaries and the fragment metadata for the commit. Readers see the
previous version until the source finishes and the new manifest publishes.
A compatible concurrent append can reuse the staged files. Set
`expectedVersion` to require a specific starting version as in the example.

Use a consistent schema throughout the stream. A schema-only IPC stream
or a zero-row RecordBatch creates an empty dataset. An empty append keeps
the current version. If the source fails, a batch fails validation, or the
signal aborts before publication, readers keep their existing snapshot.
Storage adapters with `deleteIfExists` also support cleanup of staged files.

## Search vectors

Search a floating-point FixedSizeList field and return nearest rows as an Arrow
batch with a `_distance` column:

```ts
const embedding = dataset.schema.find((field) => field.name === 'embedding');
const title = dataset.schema.find((field) => field.name === 'title');
if (embedding === undefined || title === undefined) throw new Error('search fields are missing');

const matches = await dataset.searchVector(embedding.id, [0.12, 0.34, 0.56], {
  k: 10,
  nprobes: 16,
  fieldIds: [title.id],
});
for (const row of matches) console.log(row);
```

Search several vectors in one call and use the non-null `int32` `query_index`
column to identify each result group:

```ts
const matches = await dataset.searchVectorBatch(embedding.id, [
  [0.12, 0.34, 0.56],
  [0.89, 0.21, 0.43],
], { k: 10, nprobes: 16, fieldIds: [title.id] });
for (const row of matches) {
  console.log(row.query_index, row.title, row._distance);
}
```

Rows retain input query order, and each query's rows use the same ranking as
`searchVector`. The result table includes the selected fields, `_distance`, and
`query_index`. An empty query array returns an empty table with that schema.

Vector queries accept arrays, `Float32Array` and `Float64Array` with one finite
number per dimension. Single, batch and hybrid searches copy the coordinates
when called, so you can immediately reuse the input buffers. For large batches,
memory for the copies scales with the total number of coordinates.

Use `predicate` or `filter` to restrict rows before ranking, following the same scalar rules as
`scanBatches`.

```ts
const matches = await dataset.searchVector(embedding.id, new Float32Array([0.12, 0.34, 0.56]), {
  k: 10,
  fieldIds: [title.id],
  predicate: { fieldId: title.id, operator: 'eq', value: 'Lance' },
});
```

The search supports floating-point and `lance.bfloat16` FixedSizeList vectors.
It uses compatible V3 IVF_FLAT, IVF_PQ, IVF_SQ, IVF_RQ, IVF_HNSW_FLAT,
IVF_HNSW_PQ, or IVF_HNSW_SQ indexes, plus V4 IVF_RQ indexes with a PCA
pre-transform for L2 search,
probes covered partitions, and uses exact search for
unindexed fragments. IVF_PQ, IVF_SQ, IVF_RQ, IVF_HNSW_PQ, and IVF_HNSW_SQ rank
covered rows with approximate distances; IVF_FLAT and IVF_HNSW_FLAT score
reached candidates with the stored vectors.

On tables with stable row IDs, vector indexes store each vector's `_rowid`.
Search resolves the ID to its live position in the selected snapshot. For
older V3/V4 indexes where `_rowid` could also hold a physical address,
search scores the data directly with the index metric. Rebuild those
indexes to enable partition probing.

Set `refineFactor` to re-rank quantized candidates using the original vectors.
For example, `{ k: 10, refineFactor: 20 }` retrieves up to 200 candidates,
computes their full-vector distances, and returns the nearest 10. A factor of
1 also recomputes distances. The option applies to both single and batch
searches. When setting `ef` for HNSW, use at least `k * refineFactor`.
The candidate limit is 1,000,000.
Live vector rows updated through enabled data overlays are rescored from their
current values during indexed search.
The default `k` is 10; `nprobes` defaults to 20. HNSW queries can set `ef` to
tune graph exploration; its default is `max(256, k + floor(k / 2))`, capped
by the selected partition size. The default metric comes from the index when
available and is L2 for a full scan. Set it to `l2`, `cosine`, or `dot` to choose
a metric explicitly.
Cosine search scales finite vectors across the Float64 range. Zero-norm vectors
have an undefined (`NaN`) cosine distance.
Arrow schemas represent `lance.bfloat16` vector items as `FixedSizeBinary(2)`
with the `ARROW:extension:name=lance.bfloat16` marker. Table writes and scans
preserve the two stored bytes, and vector index training interprets them as
BFloat16 values.

### Tune IVF_FLAT recall and latency

For a 32-partition IVF_FLAT index, `nprobes: 1` searches the closest partition,
`nprobes: 8` searches a quarter of them, and `nprobes: 32` searches all of them.
The default of 20 searches five eighths. Try the following local benchmark
from the repository root after building the package.

```sh
node benchmarks/vector-search.mjs 40000 32 --recall
```

The arguments select 40,000 vectors and 32 dimensions. The benchmark warms
each setting, rotates the search order, and runs the same 20 held-out queries
at each probe count. It checks the full-probe results against an independent
squared-L2 scan. The JSON output includes three measures.

- `recallAt10` is the fraction of the 200 exact top-ten IDs retrieved across
  the 20 queries. Each ID counts once per query.
- `recallAt1` is the fraction of queries whose first result matches the exact
  nearest neighbor.
- `p50Ms` and `p95Ms` measure indexed search latency, including ID projection.
  The benchmark reports index construction separately.

For your own embeddings, use representative queries and a stable dataset
version. Collect the exact top ten from a full scan before building the index,
then repeat each query with the same metric, filters, and unique ID projection.
For an existing IVF_FLAT index, probing every partition also gives a reference.
Quantized indexes benefit from a separate full-vector baseline.
Choose the smallest probe count that meets your recall target and check its
p95 latency with a larger query sample. Repeat after substantial data changes.

## Write packed embeddings

Pass a row-major Float32 matrix from LiteLLM’s `embeddingMatrix` or the
`Float32Array[]` returned by LangChain’s `embedDocumentsFloat32` to
`lanceEmbeddingTable`. Pair the embeddings with Arrow columns in the same
row order. A `BigUint64Array` keeps large unsigned IDs exact.

```ts
import { createLanceDataset, lanceEmbeddingTable, LanceDataset } from 'lance-typescript';
import { NodeLanceStorage } from 'lance-typescript/node';

const matrix = { data: Float32Array.of(1, 1, 1, -1), rows: 2, dimensions: 2 };
const table = lanceEmbeddingTable(matrix, {
  id: BigUint64Array.of(9007199254740993n, 9007199254740994n),
  snapshot: ['1767225600123456789', '1767225600123456789'],
});
const storage = new NodeLanceStorage('./receipts');
await createLanceDataset(storage, table, { enableStableRowIds: true });
const receipts = await LanceDataset.open(storage);
const hits = await receipts.searchVector(2, Float32Array.of(1, 1), {
  k: 1, metric: 'cosine', fieldIds: [0, 1, -3],
});
console.log(hits.get(0)); // id 9007199254740993n, _rowid 0n, _distance 0
```

The final column is a required FixedSizeList of finite Float32 coordinates.
Its default name is `vector`. Pass a third argument to choose another name.
The helper copies the exact view of the embedding data, so the model can
reuse its output buffer immediately. The accompanying columns follow Arrow’s
usual buffer ownership rules. For an empty table, pass a matrix with zero
rows and the desired dimension. Use the same names, column types and width
when building a table for `appendLanceDataset`.

A Flight SQL result can supply the metadata columns directly. Pass an Arrow
`Table` or `RecordBatch` with one row per embedding. The result reuses its
column vectors, keeps the original batch boundaries and metadata, and adds a
fixed-width Float32 vector to each row. Compatible Arrow installations can
share tables and record batches directly, including when updating rows with
`updateLanceRows`. For a named set of columns, the helper copies vectors
from a second installation into local vectors.

```ts
const quotes = await flight.queryTable('SELECT * FROM fares ORDER BY seq');
const indexed = lanceEmbeddingTable(matrix, quotes, 'embedding');
await createLanceDataset(storage, indexed);
```

## Combine text and vector search

Use `dataset.searchHybrid` with the same text clauses and vectors accepted by
`searchFts` and `searchVector`. For a table with a string `body`, a three-dimensional
`embedding` and an integer `tenant`, retrieve up to 40 candidates per search and
return the best ten results for tenant 7.

```ts
const fields = new Map(dataset.schema.map((field) => [field.name, field.id]));
const rows = await dataset.searchHybrid({
  text: { fieldId: fields.get('body')!, query: { match: { terms: 'red apple' } } },
  vector: { fieldId: fields.get('embedding')!, query: [0.12, 0.34, 0.56] },
}, {
  predicate: { fieldId: fields.get('tenant')!, operator: 'eq', value: 7 },
  k: 10,
  candidateLimit: 40,
  fieldIds: [-3, fields.get('body')!],
});
for (const row of rows) console.log(row._rowid, row.body, row._relevance_score);
```

The two searches share a snapshot and apply the same `predicate` or `filter`
before selecting candidates. Both use compatible indexes and scan uncovered rows.
Each candidate contributes `1 / (rrfK + rank)` with ranks starting at one.
The result combines contributions for each matching row, orders by descending sum
and breaks ties by ascending physical row address. Project field ID `-3` for
`_rowid`, which uses stable row IDs when the dataset enables them.

The Arrow batch includes the requested fields, nullable float32 `_score` and
`_distance` from the two searches, and float64 `_relevance_score`.
A null source value means that row appeared only in the other candidate list.
The default `k` is 10 and `candidateLimit` defaults to `k`. Choose integers
with `1 <= k <= candidateLimit <= 1000000` and `0 <= rrfK <= 1000000`
(default 60). Vector options such as `nprobes`, `ef`, `metric` and `refineFactor`
apply to the candidate limit. Pass an `AbortSignal` as `signal` to cancel the search.

## Run SQL queries

Register a dataset by name and query it locally. The TypeScript query engine
supports field and wildcard projections, numeric literals, unary signs, and
the arithmetic operators `+`, `-`, `*`, `/`, and `%`. Use `AS` to name a
computed column. Integer arithmetic returns checked Int64 or UInt64 values;
floating-point expressions and division return Float64 values. The query
engine supports INNER and LEFT equality joins over top-level scalar keys with
qualified field references. Joins use in-memory hash matching on the columns
needed by each input. It also supports the comparisons `=`, `!=`, `<>`, `<`,
`<=`, `>`, `>=`, `BETWEEN`, `NOT BETWEEN`, `IN` and `NOT IN` value lists and scalar-field subqueries,
scalar comparisons against single-field subqueries (including correlated
subqueries), `EXISTS` and `NOT EXISTS` subqueries with correlated top-level
scalar field comparisons in their `WHERE` clauses, `IS NULL` and `IS NOT NULL`,
and Boolean `AND`, `OR`, and `NOT` expressions with parentheses. SQL filters
use SQL null semantics, and simple scalar predicates use the dataset's
index-aware scan path. Date and timestamp fields accept ISO strings or typed
`DATE` and `TIMESTAMP` literals in `WHERE` and `HAVING`. Timestamps accept offsets
and up to nine fractional digits. Unzoned literals use UTC. Comparisons keep the
literal's full precision. For example, a millisecond timestamp at midnight
matches `stamp < TIMESTAMP '1970-01-01 00:00:00.000500Z'` on January 1, 1970.
`ORDER BY` supports top-level
scalar fields, expressions, output aliases, `ASC`/`DESC`, and `NULLS FIRST`/`NULLS LAST`;
default null placement follows DataFusion. Grouped queries support scalar
`GROUP BY` keys, `COUNT`, `SUM`, `AVG`, `MIN`, `MAX`, and boolean comparisons in
`HAVING`. `COUNT` returns UInt64. For integer and floating-point inputs, `AVG`
returns Float64 and `SUM` returns checked Int64/UInt64 or Float64 values.
Integer inputs accumulate exactly across batches. `SUM` checks the final total
against the result type. `AVG` rounds the exact integer mean once to the
nearest Float64, with ties to even.
Decimal `SUM` and `AVG` on fields preserve exact decimal values and
widen the result precision. Decimal averages round half away from zero.
Grouped queries can order by group keys or aggregate expressions. Queries also
support `LIMIT` and `OFFSET`.

```ts
import { LanceQueryEngine } from 'lance-typescript';

const engine = new LanceQueryEngine({ batchSize: 512 });
engine.registerTable('documents', dataset);

const result = await engine.query(`
  SELECT title, score
  FROM documents
  WHERE score >= 0.9
  ORDER BY score DESC NULLS LAST
  LIMIT 100 OFFSET 10
`);
for (const row of result) console.log(row.title, row.score);
```

Aggregate rows with `GROUP BY`, then filter the grouped values with `HAVING`:

```ts
const grouped = await engine.query(`
  SELECT title, COUNT(*) AS row_count, AVG(score) AS average_score
  FROM documents
  WHERE score >= 0
  GROUP BY title
  HAVING COUNT(*) > 1
  ORDER BY title
`);
for (const row of grouped) console.log(row.title, row.row_count, row.average_score);
```

Use a scalar-field subquery in `IN` or `NOT IN` filters:

```ts
const matching = await engine.query(`
  SELECT title, score
  FROM documents
  WHERE title IN (
    SELECT title
    FROM documents
    WHERE score >= 0.9
  )
`);
for (const row of matching) console.log(row.title, row.score);
```

Use a correlated `EXISTS` subquery to select rows with a matching related row:

```ts
const withEvents = await engine.query(`
  SELECT document.id
  FROM documents AS document
  WHERE EXISTS (
    SELECT 1
    FROM events AS event
    WHERE event.document_id = document.id
  )
`);
```

Compare a field to a correlated scalar subquery result:

```ts
const latestScores = await engine.query(`
  SELECT document.id, document.score
  FROM documents AS document
  WHERE document.score = (
    SELECT event.score
    FROM events AS event
    WHERE event.document_id = document.id
    ORDER BY event.created_at DESC
    LIMIT 1
  )
`);
```

## Tokenize text for full-text search

`tokenizeLanceBaseText` exposes Lance's base tokenizers and analyzer filters
with `simple`, `whitespace`, `raw`, `ngram`, and `code` tokenization. It returns
token text, positions, position lengths, and UTF-8 byte offsets:

```ts
import { tokenizeLanceBaseText } from 'lance-typescript';

const tokens = tokenizeLanceBaseText('getUserName in San Francisco', {
  baseTokenizer: 'code',
  splitIdentifiers: true,
  preserveOriginal: true,
  lowerCase: true,
});
console.log(tokens);
```

Set `indexOperators` to include code operators, or configure `minNgramLength`,
`maxNgramLength`, and `prefixOnly` for n-grams. Analyzer options include
`language`, `stem`, `removeStopWords`, and `customStopWords`, alongside
lowercasing, ASCII folding, and the UTF-8 byte limit `maxTokenLength`.

FTS indexes use English stemming and stop-word removal by default for text
tokenizers. Both filters default off for `ngram` and `code`; set either option
explicitly to override the profile. The supported filter languages are Arabic,
Danish, Dutch, English, Finnish, French, German, Greek, Hungarian, Italian,
Norwegian, Portuguese, Romanian, Russian, Spanish, Swedish, Tamil, and Turkish.
`customStopWords` replaces the built-in list for the selected language. Removed
stop words keep their original position gaps, which phrase searches use.

## Create a full-text index

Build and publish a Lance FTS index for a top-level Utf8 or LargeUtf8 field:

```ts
import { createLanceFtsIndex, LanceDataset } from 'lance-typescript';
import { NodeLanceStorage } from 'lance-typescript/node';

const storage = new NodeLanceStorage('./my-table');
const dataset = await LanceDataset.open(storage);
const body = dataset.schema.find((field) => field.name === 'body');
if (body === undefined) throw new Error('body field is missing');

const indexedDataset = await createLanceFtsIndex(storage, body.id, {
  tokenizer: { baseTokenizer: 'simple' },
  withPosition: true,
});
console.log(indexedDataset.indices);

const matches = await indexedDataset.searchFts(body.id, {
  match: { terms: 'Lance columnar format', operator: 'or' },
}, { k: 10 });
console.log(matches);

const phraseMatches = await indexedDataset.searchFts(body.id, {
  phrase: { terms: 'columnar storage', slop: 1 },
}, { k: 10 });
console.log(phraseMatches);

const firstPage = await indexedDataset.searchFtsPage(body.id, {
  match: { terms: 'Lance columnar format', operator: 'or' },
}, { k: 10 });
if (firstPage.nextCursor !== undefined) {
  const nextPage = await indexedDataset.searchFtsPage(body.id, {
    match: { terms: 'Lance columnar format', operator: 'or' },
  }, { k: 10, searchAfter: firstPage.nextCursor });
  console.log(nextPage.batch);
}
```

The writer stores the analyzer settings with the index and supports the
`simple`, `whitespace`, `raw`, `ngram`, and `code` tokenizers. Text tokenizers
write compressed V2 postings, while code tokenization writes compressed V3
postings. `targetPartitionBytes` sets the estimated partition target and
defaults to 256 MiB. Select n-gram lengths with `minNgramLength` and
`maxNgramLength`, and use `prefixOnly` for prefix matching. Code indexes can
split identifiers and numbers, preserve original tokens, and include operator
tokens. Choose a language and customize stemming or stop-word removal through
the tokenizer options. `withPosition` stores token positions for phrase
searches. `searchFts` accepts structured `match`, `phrase`, `boolean`, and
`boost` queries. Phrase `slop` defaults to zero; nonzero slop allows positional
movement, with transpositions costing two. Boolean queries combine required
(`must`), optional (`should`), and excluded (`mustNot`) clauses; boost queries
adjust positive matches with a weighted negative clause. Results use BM25
ranking, return projected Arrow rows with `_score`, and include uncovered or
updated rows from the current snapshot. `searchFtsPage` returns a page and an
opaque `nextCursor` for the next request. Pages are ordered by score descending,
then physical row address ascending, and cursors are bound to the dataset
snapshot, query, filter, and projected fields. Use `predicate` or `filter` to
restrict text results before ranking. BM25 scores continue to use the full
snapshot's document statistics.

## Build an IVF_FLAT vector index

Create and publish a V3 IVF_FLAT index for a top-level floating-point or
`lance.bfloat16` vector field:

```ts
import { createLanceIvfFlatIndex, LanceDataset } from 'lance-typescript';
import { NodeLanceStorage } from 'lance-typescript/node';

const storage = new NodeLanceStorage('./my-table');
const dataset = await LanceDataset.open(storage);
const embedding = dataset.schema.find((field) => field.name === 'embedding');
if (embedding === undefined) throw new Error('embedding field is missing');

const indexedDataset = await createLanceIvfFlatIndex(storage, embedding.id, {
  metric: 'cosine',
  targetPartitionSize: 8192,
});
console.log(indexedDataset.indices);
```

The default target partition size is 8192 rows. Set `numPartitions` to choose an
explicit partition count, or tune Lloyd training with `maxIterations`,
`sampleRate`, and `seed`.

## Build an IVF_HNSW_FLAT vector index

Create a V3 IVF_HNSW_FLAT index with an HNSW graph in each IVF partition:

```ts
import { createLanceIvfHnswFlatIndex, LanceDataset } from 'lance-typescript';
import { NodeLanceStorage } from 'lance-typescript/node';

const storage = new NodeLanceStorage('./my-table');
const dataset = await LanceDataset.open(storage);
const embedding = dataset.schema.find((field) => field.name === 'embedding');
if (embedding === undefined) throw new Error('embedding field is missing');

const indexedDataset = await createLanceIvfHnswFlatIndex(storage, embedding.id, {
  metric: 'cosine',
  targetPartitionSize: 8192,
  hnsw: { maxConnections: 20, constructionEf: 150, maxLevel: 7 },
});
console.log(indexedDataset.indices);
```

HNSW defaults are 20 connections, a construction effort of 150, and seven
levels. Set `ef` on `searchVector` to control how many graph candidates are
explored at query time.

## Build an IVF_PQ vector index

Create and publish a compressed V3 IVF_PQ index for a top-level floating-point
or `lance.bfloat16` vector field:

```ts
import { createLanceIvfPqIndex, LanceDataset } from 'lance-typescript';
import { NodeLanceStorage } from 'lance-typescript/node';

const storage = new NodeLanceStorage('./my-table');
const dataset = await LanceDataset.open(storage);
const embedding = dataset.schema.find((field) => field.name === 'embedding');
if (embedding === undefined) throw new Error('embedding field is missing');

const indexedDataset = await createLanceIvfPqIndex(storage, embedding.id, {
  metric: 'cosine',
  numSubVectors: 16,
  numBits: 8,
  targetPartitionSize: 8192,
});
console.log(indexedDataset.indices);
```

The defaults are 16 subvectors and 8 bits per code. Choose a subvector count that
divides the vector dimension. Four-bit codes are also available with an even
subvector count.

## Build an IVF_HNSW_PQ or IVF_HNSW_SQ vector index

Combine per-partition HNSW graphs with product quantization:

```ts
import { createLanceIvfHnswPqIndex, LanceDataset } from 'lance-typescript';
import { NodeLanceStorage } from 'lance-typescript/node';

const storage = new NodeLanceStorage('./my-table');
const dataset = await LanceDataset.open(storage);
const embedding = dataset.schema.find((field) => field.name === 'embedding');
if (embedding === undefined) throw new Error('embedding field is missing');

const indexedDataset = await createLanceIvfHnswPqIndex(storage, embedding.id, {
  metric: 'cosine',
  numSubVectors: 16,
  numBits: 8,
  targetPartitionSize: 8192,
  hnsw: { maxConnections: 20, constructionEf: 150, maxLevel: 7 },
});
console.log(indexedDataset.indices);
```

Use `createLanceIvfHnswSqIndex` for 8-bit scalar quantization with the same HNSW
options. Searches explore each selected graph with `ef` and score candidates
using the compressed vectors.

## Build an IVF_SQ vector index

Create and publish a V3 IVF_SQ index with 8-bit scalar quantization for a
top-level floating-point or `lance.bfloat16` vector field:

```ts
import { createLanceIvfSqIndex, LanceDataset } from 'lance-typescript';
import { NodeLanceStorage } from 'lance-typescript/node';

const storage = new NodeLanceStorage('./my-table');
const dataset = await LanceDataset.open(storage);
const embedding = dataset.schema.find((field) => field.name === 'embedding');
if (embedding === undefined) throw new Error('embedding field is missing');

const indexedDataset = await createLanceIvfSqIndex(storage, embedding.id, {
  metric: 'cosine',
  targetPartitionSize: 8192,
});
console.log(indexedDataset.indices);
```

Each vector coordinate is stored as one byte. The default target partition size
is 8192 rows, and the index supports `l2`, `cosine`, and `dot` metrics.

## Build an IVF_RQ vector index

Create an IVF_RQ index with RabitQ binary and multi-bit codes for a top-level
floating-point or `lance.bfloat16` vector field:

```ts
import { createLanceIvfRqIndex, LanceDataset } from 'lance-typescript';
import { NodeLanceStorage } from 'lance-typescript/node';

const storage = new NodeLanceStorage('./my-table');
const dataset = await LanceDataset.open(storage);
const embedding = dataset.schema.find((field) => field.name === 'embedding');
if (embedding === undefined) throw new Error('embedding field is missing');

const indexedDataset = await createLanceIvfRqIndex(storage, embedding.id, {
  metric: 'cosine',
  numBits: 5,
  rotationType: 'fast',
  targetPartitionSize: 8192,
});
console.log(indexedDataset.indices);
```

IVF_RQ defaults to five bits per dimension and fast rotation. Choose any bit
width from 1 through 9 and use `matrix` rotation when a dense rotation matrix
fits your workload.

For a V4 L2 index, add PCA training parameters. The output dimension is smaller
than the vector field dimension; sampling defaults to 65,536 finite vectors with
seed 42:

```ts
const indexedDataset = await createLanceIvfRqIndex(storage, embedding.id, {
  metric: 'l2',
  numBits: 5,
  pca: { dimension: 128, sampleSize: 65_536, samplingSeed: 42 },
});
```

## Build a BTree index

Create a BTree index for a top-level primitive field and publish it as a new
table version. Scalar predicate scans use covered BTree pages to narrow their
candidate rows and check the predicate against the current row values:

```ts
import { createLanceBTreeIndex, LanceDataset } from 'lance-typescript';
import { NodeLanceStorage } from 'lance-typescript/node';

const storage = new NodeLanceStorage('./my-table');
const dataset = await LanceDataset.open(storage);
const id = dataset.schema.find((field) => field.name === 'id');
if (id === undefined) throw new Error('id field is missing');

const indexedDataset = await createLanceBTreeIndex(storage, id.id);
console.log(indexedDataset.indices);
```

## Build a Bitmap index

Create a Bitmap index for a low-cardinality primitive field. Covered predicate
scans combine the selected value bitmaps and check each candidate against the
current row value:

```ts
import { createLanceBitmapIndex, LanceDataset } from 'lance-typescript';
import { NodeLanceStorage } from 'lance-typescript/node';

const storage = new NodeLanceStorage('./my-table');
const dataset = await LanceDataset.open(storage);
const category = dataset.schema.find((field) => field.name === 'category');
if (category === undefined) throw new Error('category field is missing');

const indexedDataset = await createLanceBitmapIndex(storage, category.id);
console.log(indexedDataset.indices);
```

## Build a Bloom Filter index

Create and publish a Bloom Filter v0 index for a supported top-level scalar
field. Scalar predicate scans use its zones to prune equality, `IN`, and
`IS NULL` queries, then check each candidate row against the current value.

```ts
import { createLanceBloomFilterIndex, LanceDataset } from 'lance-typescript';

const dataset = await LanceDataset.open(storage);
const id = dataset.manifest.fields.find((field) => field.name === 'id')!;
const indexedDataset = await createLanceBloomFilterIndex(storage, id.id, {
  numberOfItems: 8192,
  probability: 0.00057,
});
console.log(indexedDataset.indices);
```

The defaults match Lance's expected rows per block and false-positive target.

## Build a Zone Map index

Create a Zone Map index for a top-level primitive field and publish it as a new
table version:

```ts
import { createLanceZoneMapIndex, LanceDataset } from 'lance-typescript';
import { NodeLanceStorage } from 'lance-typescript/node';

const storage = new NodeLanceStorage('./my-table');
const dataset = await LanceDataset.open(storage);
const score = dataset.schema.find((field) => field.name === 'score');
if (score === undefined) throw new Error('score field is missing');

const indexedDataset = await createLanceZoneMapIndex(storage, score.id, {
  rowsPerZone: 8192,
});
console.log(indexedDataset.indices);
```

Zone Map indexes store exact null row positions by default, so `IS NULL` and
`IS NOT NULL` scans can use precise row candidates. Set `storeNullBitmap: false`
to keep the index smaller and use its zone-level null counts instead.
Bloom Filter, Bitmap, BTree, and Zone Map builders read top-level primitive fields from legacy
V1 and supported V2 data files.

Open a named branch at its latest version or select a branch version directly.
Tags resolve to their recorded branch and version:

```ts
const branch = await LanceDataset.open(new NodeLanceStorage('./my-table'), {
  branch: 'feature/search',
});
const snapshot = await LanceDataset.open(new NodeLanceStorage('./my-table'), {
  branch: 'feature/search',
  version: 7n,
});
const release = await LanceDataset.open(new NodeLanceStorage('./my-table'), {
  tag: 'release-1',
});
```

Create shallow branches and inspect their metadata:

```ts
import {
  completeLanceBranch,
  createLanceBranch,
  deleteLanceBranch,
  listLanceBranches,
  reserveLanceBranch,
} from 'lance-typescript';

const storage = new NodeLanceStorage('./my-table');
const experiment = await createLanceBranch(storage, 'feature/search', {
  fromBranch: 'main',
  version: 7n,
  metadata: { owner: 'search-team' },
});
const reservation = await reserveLanceBranch(storage, 'feature/next', {
  fromBranch: 'feature/search',
});
const next = await completeLanceBranch(storage, reservation);
const branches = await listLanceBranches(storage);
console.log(experiment.version, next.version, branches);
await deleteLanceBranch(storage, 'feature/next');
```

Append, schema projection, column add and replace, row deletion, and row update
operations accept a `branch` option. Their new files and manifest versions are
published within the selected branch.

For a source using experimental data overlays or Lance 2.3 files, pass
`enableUnstableDataOverlayFiles: true` or `enableUnstableFileVersion23: true`
to branch creation or reservation. Completion retains these options from the reservation.

Create and inspect tags for committed versions:

```ts
import { createLanceTag, deleteLanceTag, listLanceTags, readLanceTag, updateLanceTag } from 'lance-typescript';

const storage = new NodeLanceStorage('./my-table');
await createLanceTag(storage, 'release-2', {
  branch: 'feature/search',
  version: 7n,
  metadata: { owner: 'search-team' },
});
const tags = await listLanceTags(storage);
const release = await readLanceTag(storage, 'release-2');
console.log(tags, release.version);
await updateLanceTag(storage, 'release-2', { version: 8n });
await deleteLanceTag(storage, 'release-2');
```

To scan typed Arrow batches, select fields by their Lance field IDs:

```ts
for await (const batch of dataset.scanBatches([score.id], {
  batchSize: 1024,
  batchSizeBytes: 16 * 1024 * 1024,
})) {
  for (const row of batch) console.log(row);
}

for await (const batch of dataset.scanBatches([score.id], {
  batchSize: 1024,
  predicate: { fieldId: score.id, operator: 'gte', value: 50 },
})) {
  for (const row of batch) console.log(row);
}

const selected = await dataset.take([4n, 0n, 4n], [score.id]);
for (const row of selected) console.log(row);
```

The byte target estimates the selected Arrow output buffers. Each batch closes
at the byte target or row cap, whichever comes first; a row larger than the
byte target stays intact in its own batch.

`scanBatchesWithRowIndices` yields each batch alongside its zero-based visible
row indices as `bigint` values:

```ts
for await (const { batch, rowIndices } of dataset.scanBatchesWithRowIndices([score.id])) {
  console.log(rowIndices, batch);
}
```

The reserved field IDs `-3`, `-4`, and `-5` project `_rowid`,
`_row_created_at_version`, and `_row_last_updated_at_version` through the same
scan and selection APIs. `_rowid` returns stable IDs on enabled tables and row
addresses on standard tables.

Blob v2 columns can be read as payload bytes or as their stored descriptors:

```ts
const image = dataset.schema.find((field) => field.name === 'image');
if (image === undefined) throw new Error('image field is missing');

for await (const bytes of dataset.scanBlobColumn(image.id)) {
  console.log(bytes?.byteLength ?? null);
}

for await (const descriptor of dataset.scanBlobDescriptors(image.id)) {
  console.log(descriptor);
}
```

Convert legacy `lance-encoding:blob=true` columns to Blob v2 before scanning
their payloads with this reader.

Top-level Blob v2 fields and Blob fields nested beneath nullable or non-nullable
Structs, Lists, and LargeLists can be created and appended with Arrow tables.
Complete-row updates and column replacements use the same byte and URI input
shape and Blob placement options, including nested Blob fields.
Opt-in Lance 2.3 files write and scan descriptor values with Planar pages across
those nested paths, including interleaved Struct layers:

```ts
import { appendLanceDataset, createLanceDataset } from 'lance-typescript';

const dataset = await createLanceDataset(storage, arrowTable, {
  fileVersion: { major: 2, minor: 2 },
});

const appended = await appendLanceDataset(storage, arrowTable, {
  externalBlobMode: 'reference',
  allowExternalBlobOutsideBases: true,
});
```

Blob input fields use the `lance.blob.v2` Arrow extension. Byte values default
to Inline through 64 KiB, Packed sidecars through 4 MiB, and Dedicated sidecars
above 4 MiB. Set `externalBlobMode: 'ingest'` to copy URI payloads into Lance;
reference mode is the default. Managed output is enabled with schema metadata
`lance.blob.managed=true`. The inline and dedicated thresholds are configurable
through their Blob field metadata, and `blobPackFileSizeThreshold` controls
Packed sidecar rollover.

Arrow batch scans materialize Blob v2 values as `LargeBinary` and preserve
their surrounding List, LargeList, and nullable or non-nullable Struct values.
The Node storage
adapter resolves absolute `file:` Blob URIs; other object-store adapters can
implement `openExternalBlob` to supply credentialed random-access reads.

Row selection uses zero-based indices among visible table rows. Results follow
the requested order and preserve repeated indices.
Direct primitive, FixedSizeList, and page-oriented List projections decode
only pages containing requested rows. Stable Lance 2.2 Map selections with
primitive, nested List, Struct, List-of-Struct, and recursive Map values also
decode only selected pages. Struct projections with primitive scalar leaves or
stable List children decode selected pages, including nullable parent validity
and PackedStruct data.
Stable Map children with primitive scalar values use selected-page reads under
nullable or non-nullable Struct ancestors. Primitive-list Map values use
selected-page reads beneath non-nullable Struct ancestors. Lance 2.0 List
projections also read selected offset and child pages, including nested
primitive Lists and recursive all-valid Struct items with primitive leaves
under non-nullable Struct ancestors.
Top-level Lance 2.2 and 2.3 Map values also support FixedSizeLists, including Arrow
`Null` items, and nested Lists ending in FixedSizeLists, preserving each
FixedSizeList item field's nullability.

The table reader resolves manifest snapshots, fragment files, field-to-column
mappings, deletion metadata, index metadata, and local or storage-adapter-backed
external base paths. Primitive scans stream leaf values across fragments and
filter deleted row offsets from inline Roaring bitmaps, external Roaring bitmap
files, and Arrow IPC deletion files. External deletion files are limited to
256 MiB by default; set `maxDeletionFileBytes` when opening the dataset to
choose a different bound. `countRows()` uses the deleted-row count in the
manifest when available and reads deletion vectors otherwise.

Primitive dataset scans read top-level columns from legacy Lance 0.x data files
using their manifest schema. This includes fixed-width values, strings and
binary values, and scalar dictionaries. List scans read top-level Lists and
nested Lists of primitive values, including Struct items with primitive leaves.
FixedSizeList scans decode fixed-width primitive items, including nested
dimensions and packed boolean items. Arrow batch scans assemble recursive V1
Struct fields from their child pages, including Lists nested beneath Structs.
These scans retain deletion filtering and overlay values. V1 Struct parents
and FixedSizeList rows and items follow the all-valid behavior of the legacy
reader.

Arrow batches preserve primitive column types and nested lists of primitive
values in stable MiniBlock pages, including null and empty lists at each level
and nullable list elements. Stable Lance 2.1/2.2 pages also scan Lists of
recursive Struct items with primitive leaves, including nullable Struct values.
Lance 2.0 multi-column List pages are also scanned across their offsets and
child columns, including nested primitive lists and recursive all-valid Struct
items with primitive leaves. Struct fields are assembled from child columns or
PackedStruct root columns into Arrow Struct vectors; Lance 2.0 `SimpleStruct`
parent pages are validated during the scan. Stable Lance 2.1/2.2 MiniBlock
pages support PackedStruct values with primitive children, including nullable
schemas when all packed child values are present. Lance 2.0 PackedStruct
values also preserve FixedSizeList item validity across nested dimensions. Stable
Lance 2.2 FullZip pages also support
fixed and variable-width scalar children, including strings, binary values, and
FSST-compressed values. Unpacked Struct paths preserve nullable
parent validity across nested Structs and primitive child columns in stable
Lance 2.1/2.2 pages. Stable Lance 2.2 Map fields with unordered primitive
scalar keys and primitive, nested primitive-list, or recursive Struct values
with primitive leaves, including Lists of recursive Struct items, are scanned
as Arrow Map vectors. Scans preserve null and empty maps, nullable values,
nullable Struct parents, and nested list values.
Lance 2.2 and 2.3 Map values can use Arrow's Null type, preserving null-only value
columns.
Top-level Lance 2.2 and 2.3 Map scans also assemble FixedSizeList values, including
Arrow `Null` items, and nested Lists ending in FixedSizeLists as Arrow Map vectors.
Maps with primitive scalar keys and values can also be nested beneath
nullable or non-nullable Struct fields. Struct fields also scan nested primitive
Lists through five levels beneath nullable and non-nullable Struct ancestors.
Lance 2.0 FixedSizeList columns with primitive items are materialized as Arrow
FixedSizeList vectors. Stable Lance 2.1/2.2 MiniBlock and FullZip FixedSizeList
pages with primitive or Arrow `Null` items are also materialized as Arrow
vectors, including nullable rows and nullable items.
Deleted physical rows are filtered from both scan APIs.

Overlay-enabled snapshots can be opened with the explicit unstable-feature
option, which resolves dense and sparse Roaring coverage by committed version
and overlay order:

```ts
const dataset = await LanceDataset.open(new NodeLanceStorage('./my-table'), {
  enableUnstableDataOverlayFiles: true,
});
```

Overlay values are supported for primitive fields, FixedSizeList fields, and
List fields, including Lance 2.0 Lists with non-nullable Struct items and nested
List paths; Struct scans resolve overlays on their atomic child fields. Pass
the same option to `appendLanceDataset`, `projectLanceSchema`,
`addLanceColumns`, `deleteLanceRows`, `updateLanceRows`, or
`replaceLanceColumns` when applying those operations to an overlay-enabled
snapshot.

Create an initial fragment-tree snapshot with the opt-in option:

```ts
const treeTable = await createLanceDataset(
  new NodeLanceStorage('./tree-table'),
  table,
  { enableUnstableFragmentTrees: true },
);
```

Open it with the same option:

```ts
const dataset = await LanceDataset.open(new NodeLanceStorage('./my-table'), {
  enableUnstableFragmentTrees: true,
});
```

The reader resolves root and node objects, reads Lance 0.x and Lance 2.0–2.2
leaves using their version-specific column layouts, decodes dictionary-encoded
mapping vectors, and replays buffered mutations in action-sequence order. For
new snapshots, the writer splits sorted fragment records across immutable
leaves and builds a balanced tree of interior nodes. It publishes every tree
object before the manifest. For Lance 0.x leaves whose schema is
external, set `resolveFragmentTreeLeafSchema` to a per-leaf callback returning
`schemaFields` and `fileFieldIds`. The callback receives the leaf path, resolved
base path, manifest, open file, and abort signal. Tree summaries and mutation
deltas are checked against the resulting fragments. `appendLanceDataset`,
`deleteLanceRows`, `updateLanceRows`, `projectLanceSchema`, and
`addLanceColumns`, `replaceLanceColumns`, `compactLanceDataset`, and
`migrateLanceStableRowIds` accept the same opt-in. Fragment changes use the
tree's mutation buffer and reuse immutable leaves. After 512 buffered actions,
the writer publishes a fresh balanced snapshot. Zone Map, FTS, BTree, Bitmap,
Bloom Filter, and IVF index creation also preserve tree-backed manifests.

## Read a Lance file

```ts
import { openLanceFile } from 'lance-typescript';

const file = await openLanceFile(bytes);
console.log(file.version, file.numRows, file.schema.fields);

for await (const value of file.streamPrimitiveColumn(0, 'int64')) {
  console.log(value);
}
```

For legacy Lance 0.x files, use `openLanceV1File`. It reads a file's embedded
schema descriptor when present; external schemas can be supplied with
`schemaFields` and `fileFieldIds` or resolved by a callback.

```ts
import { openLanceV1File } from 'lance-typescript';

const legacyFile = await openLanceV1File(bytes);
console.log(legacyFile.version, legacyFile.numRows, legacyFile.schemaFields);
```

The file reader exposes the stable 2.0–2.2 footer, schema, column metadata,
global buffers, page buffers, and supported primitive page values. Primitive
streaming covers Lance 2.0 Flat, Constant, Binary and FixedSizeBinary
string/binary pages, dictionary-encoded strings, FSST strings/binary, and
bitpacked integers with basic nullable wrappers. Stable 2.1/2.2 pages cover
fixed-width values in Constant and FullZip layouts, variable-width FullZip
scalars with Variable, FSST, or per-value General compression, FullZip
FixedSizeList values, and MiniBlock layouts. MiniBlock dictionary reads cover
primitive scalars with Flat or InlineBitpacking 32-bit indices, fixed-width or
variable-width dictionary entries, FSST-compressed string/binary entries, and
optional General compression.
RepDef-level streaming also reads nullable Struct parent levels from MiniBlock,
Constant, and scalar FullZip pages.
Stable Lance 2.1/2.2 PackedStruct pages preserve nullable root Struct rows with
primitive children whose packed values are valid. Lance 2.2 FullZip adds variable-width primitive
children, FixedSizeList children with primitive or Arrow `Null` items, and
recursively nested Structs.
Lance 2.3 Planar PackedStruct pages preserve nullable root Struct rows while
packing recursively nested non-nullable Structs and primitive leaves. Primitive
and Arrow `Null` FixedSizeList children retain nested dimensions and nullable
item validity.
Stable 2.2 FullZip pages also support fixed and variable-width scalar children,
including strings, binary values, and FSST-compressed values. Supply runtime-specific
LZ4 or Zstandard callbacks through `compressionCodecs` to read compressed 2.0
Flat and Binary buffers, stable MiniBlock chunks, dictionary values, flat
value, repetition, or definition buffers, and FullZip General scalar values.
MiniBlocks also cover string and binary values, including nullable pages. The
input can be a byte array or any implementation of `RandomAccessFile`.

For evolving Lance 2.3 files, opt in explicitly when opening a file or dataset:

```ts
import { LanceDataset, openLanceFile } from 'lance-typescript';
import { NodeLanceStorage } from 'lance-typescript/node';

const file = await openLanceFile(bytes, { enableUnstableFileVersion23: true });
const dataset = await LanceDataset.open(new NodeLanceStorage('./my-table'), {
  enableUnstableFileVersion23: true,
});
```

Dataset write operations also accept `enableUnstableFileVersion23` for reading
2.3 files and for the dataset they return. Selecting `fileVersion` 2.3 enables
the same option for that operation.

The 2.3 reader supports dense and sparse fixed-width and variable-width
string/binary scalar pages, including nullable zipped values, sparse validity
positions, inline fixed-width constants, repeated string/binary values, and
indexed string/binary values, sparse None values for all-null scalar pages, and
fixed-length `Variable(Range)` frames in dense and sparse Zipped pages. It also
supports per-value General compression for fixed-width Zipped scalars and
variable-width scalar values and FixedSizeList rows, plus AxisDelta reading and
writing for integer FixedSizeList tensors. Variable-width scalar fields can
select General compression with `lance-encoding:compression`; with matching
`compressionEncoders`, values at least 32 KiB are considered automatically.
General, Variable, FSST, and Chunked candidates compete by complete serialized
page size. Chunked scalar pages compare Flat, InlineBitpacking,
IntegerBitpacking for eligible integer and temporal values, and RLE for repeated
8/16/32/64-bit values. IntegerBitpacking selects frame-of-reference or delta
modes per 1,024-value chunk. RLE supports Flat or General(Flat) run-value and
run-length buffers. Float and double scalar pages and sparse structured float
leaves also compare ALP in 1,024-value chunks, including decimal ALP exceptions
and ALP-RD for doubles. The writer chooses the encoding by complete serialized page size.
Planar Chunked scalar values also compare ByteStreamSplit for 32- and 64-bit
values when General compression is configured. Field metadata
`lance-encoding:bss` accepts `off`, `on`, or `auto`; the default `auto` samples
up to 64 float values and considers ByteStreamSplit when average byte-position
entropy is below 4 bits. Sixteen-bit ByteStreamSplit candidates apply to
Float16 and `lance.bfloat16` values. Explicit `on` also considers eligible
32- and 64-bit integer and temporal values. Candidates compete by complete
serialized page size, including sparse scalar leaves.
For Lance 2.3, the default `lance-encoding:planar-codecs` setting is
`pylance-15`. Set it to `current` on a leaf field to also consider the latest
IntegerBitpacking, ShiftedBitpacking, fixed-length variable, and optimized tensor
encodings when your readers support the current 2.3 format.
Fixed-width leaves beneath sparse List, FixedSizeList, Struct, and Map
structures also compare Chunked Flat, InlineBitpacking, IntegerBitpacking,
RLE, and shared-dictionary candidates. Sparse Chunked values cover the terminal slot
domain, keep null validity in the structure plane, and include structural buffers
in page-size selection.
The writer honors `lance-encoding:alp` field metadata with `off`, `on`, and
`auto` modes; `auto` gates the ALP scan on byte-position entropy below 4.6.
Float and double FixedSizeList tensors also compare Chunked ALP pages,
including root and child validity.
Integer FixedSizeList tensors also honor `lance-encoding:axis-delta` with
`off`, `auto`, `auto:<axis>`, and `on:<axis>` modes. Axes are zero-based;
`auto` uses the longest dimension and prefers the innermost axis on ties when
LZ4 or Zstandard compression is configured. The writer compares complete page
sizes for raw values, direct compression, and compression with axis prediction.
FixedSizeList rows compare Flat, shared-dictionary, eligible integer AxisDelta,
and leaf codecs including RLE and ShiftedBitpacking by complete page size.
Their descriptors preserve nested dimensions and child validity. Pcodec can
also be selected for floating-point tensors with valid child items.
Pass synchronous `compressionEncoders` callbacks to `writePrimitiveLanceFile`
or the dataset create, append, add-column, replace-column, and update-row
operations when selecting LZ4 or Zstandard; the writer supplies Lance's frame
length prefixes and honors `lance-encoding:compression-level`. For variable-
width FullZip scalars, set `lance-encoding:compression` to `lz4` or `zstd` on
the field to consider General for smaller values.
Stable Lance 2.1/2.2 FullZip FixedSizeList rows use the same setting to compare
independently compressed row frames with their plain Zipped form.
For Planar Chunked fields, the same metadata opts into General-compressed
chunk candidates; the writer compares plain, compressed, and codec-specific
variants by complete serialized page size. RLE chunks can independently
compress their run values and run lengths, and honor
`lance-encoding:compression-level`. Zstandard level metadata accepts values
from 0 through 22 for regular and dictionary-value compression. LZ4 uses the
encoder callback's default.
The reader also supports ALP for f32/f64 scalar and FixedSizeList
leaves (including decimal ALP and ALP-RD), Pcodec for float16/32/64 scalars and
FixedSizeList leaves, or Variable string/binary compression. For Planar
Chunked float16/32/64 scalar and FixedSizeList fields, set
`lance-encoding:compression=pcodec` to write a Pco standalone v3 / format 4.1
candidate. It compares complete serialized page sizes with the raw Chunked
page, supports null rows, and uses Pcodec's item-major ordering for
FixedSizeList values whose child items are all valid. Pcodec reads use the
matching TypeScript decoder and restore FixedSizeList chunks to row-major
values. Nested float scalar leaves in sparse List, Struct, and Map pages also
consider Pcodec over their terminal value sequence. Nested FixedSizeList rows
in those sparse shapes use Pcodec item-major order when their child items are
all valid. The sparse structure carries row validity, the value descriptor carries
the dimensions, and masked slots retain their place in each chunk. The writer compares
Classic range, FloatQuant, and Dict-mode candidates per chunk;
`lance-encoding:compression-level` (0–12, default 8) sets the maximum distinct
values considered by Dict mode to `ceil(chunk-items × level / 12)`, with a
minimum of two and a maximum of 2^24. The level also bounds FloatQuant shifts
to `ceil(mantissa-bits × level / 12)`; up to four shifts with the smallest
sampled latent ranges are compared by exact serialized size. Consecutive delta
orders from one through `ceil(7 × level / 12)` are considered for Classic and
the best sampled FloatQuant shift, with candidates for the primary latent and
for both FloatQuant latents. Dict mode compares first-seen and sorted/remapped
value orderings, with the same level-bounded consecutive search on its indices.
Lookback candidates include level-selected window sizes and up to two additional
sizes selected from repeated-value distances in a sample of up to 4,096 latent
values.
The reader and writer support General around RLE chunks and independent
General compression for either RLE child buffer.
Shared Chunked dictionaries support fixed-width scalar entries and complete
FixedSizeList rows with nested dimensions and child validity. The reader also
decodes ByteStreamSplit scalar entries, all-null and non-null Constant leaves,
and InlineBitpacking, OutOfLineBitpacking, and ShiftedBitpacking tensor leaves.
General wrappers around ByteStreamSplit scalar buffers are decoded before the
values are restored. UInt32 indices and row shapes are validated.
Variable MiniBlocks support interleaved offsets and generic unsigned offset
blocks on read. Lance 2.3 Planar dictionary entries also decode generic unsigned
offset codecs, including RLE children with General(Flat) compression.
For opted-in 2.3 variable columns, Planar zipped and chunked pages, including
FSST and shared dictionaries, compete by complete serialized size.
Chunked pages also support shared dictionaries for primitive scalar values,
General wrappers, and block RLE entries. String and binary pages can use FSST,
and the reader also supports FSST-compressed dictionary entries.
The 2.3 writer compares Flat, single-item Constant, and eligible ByteStreamSplit
or InlineBitpacking dictionary entries. Complete serialized page size selects
the item encoding and compares Flat, bitpacked, and RLE UInt32 index chunks on
dense and sparse pages. Sparse dictionary index chunks cover every terminal
slot, with null validity restored from the structure plane.
The reader supports direct and General-compressed Pcodec dictionary items for
float16, float32, and float64, including FixedSizeList rows with valid child
scalar slots.
Top-level FixedSizeList pages also compare shared dictionary rows with nested
child validity, Flat leaves, all-null Constant leaves, and eligible integer
AxisDelta leaves. Planar Chunked string and binary dictionaries compare
offset encodings for plain and FSST-compressed entries by complete serialized
page size.
Dictionary values honor `lance-encoding:dict-values-compression` and
`lance-encoding:dict-values-compression-level`, with matching environment
fallbacks and LZ4 as the default scheme. Runtime codec callbacks are optional;
matching callbacks make General-compressed dictionary candidates eligible,
while uncompressed candidates remain in page-size selection.
Sparse IndexedValues also compose with nested List, Struct, Map, and FixedSizeList
structures for string and binary leaves. Index and item buffers compete with the
plain zipped values by complete serialized page size.
Sparse positions can use Flat, Constant, Range, InlineBitpacking,
OutOfLineBitpacking, MonotonicDelta, General(Flat), RLE, or Dictionary
compression. Sparse primitive List scans support up to five List layers and
FixedSizeList leaves. Lance 2.1 and 2.2 List pages preserve Arrow `Null` leaves
with definition levels. Lance 2.3 List pages also preserve them with sparse `None`
value planes. Top-level primitive FixedSizeList scans support nested dimensions, nullable rows,
nullable scalar items, Arrow `Null` items, and value-plane descriptors in Chunked
and fixed-width Zipped pages with nested child-validity bitmaps, ShiftedBitpacking
leaves, and ALP leaves. Sparse Struct scans
preserve nullable nested Struct paths for top-level Structs with primitive
leaves. Sparse Map scans support top-level Maps with primitive scalar, nested
primitive-list, or recursive Struct values with primitive leaves.

The reader decodes LZ4 blocks by default. Node.js 22.15 or later also decodes
Zstandard frames using its built-in codec. Pass `compressionCodecs` to
`openLanceFile` or `LanceDataset.open` to use custom codecs, or to decode
Zstandard in a browser. Each codec receives a raw compressed block and its expected
output length when the Lance frame carries one. The reader handles Lance's
length prefixes and checks the decoded byte count.
Arrow IPC deletion files can use Zstandard or LZ4 frame compression. Supply
`lz4Frame` to read LZ4 frame buffers. Uncompressed buffers are read
directly. The configured `maxDecompressedBufferBytes` limit applies to
both Lance pages and Arrow deletion buffers.

For example, a custom Zstandard codec can be supplied as follows.

```ts
import { zstdDecompressSync } from 'node:zlib';

const dataset = await LanceDataset.open(storage, {
  compressionCodecs: {
    zstd: (frame, _expected, maxOutputLength) =>
      zstdDecompressSync(frame, maxOutputLength === undefined ? {} : { maxOutputLength }),
  },
});
```

## Create a table

Create a table with a fixed-size floating-point vector column as follows.

```ts
import * as arrow from 'arrow-typescript';
import { createLanceDataset } from 'lance-typescript';
import { NodeLanceStorage } from 'lance-typescript/node';

const embeddingType = arrow.fixedSizeList('float32', 3, false);
const schema = arrow.schema([
  arrow.field('id', 'int32', false),
  arrow.field('embedding', embeddingType, true),
]);
const table = arrow.tableFromArrays({
  id: arrow.vectorFromArray([1, 2], 'int32'),
  embedding: arrow.vectorFromArray([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], embeddingType),
}, schema);
const dataset = await createLanceDataset(new NodeLanceStorage('./my-table'), table, {
  fileVersion: { major: 2, minor: 2 },
});
console.log(await dataset.countRows());
```

Each vector has three elements. The `embedding` field may be null, and its
elements are non-nullable.

`createLanceDataset` writes an Arrow table as a version 1 Lance dataset and
returns an opened `LanceDataset`. The current table writer accepts primitive
columns, including Arrow `utf8` and `binary` arrays for string and binary
fields, nested primitive lists, Lists of recursive Struct items with primitive
leaves, fixed-size lists with fixed-width primitive or Arrow `Null` items, plus root Struct
fields with nested Structs, primitive leaves, and
nullable Struct parents. Struct fields also support nested primitive Lists
through five levels beneath nullable and non-nullable Struct ancestors. Stable Lance 2.2
data files also support unordered Arrow Map fields with primitive scalar keys
and primitive, nested
primitive-list, recursive Struct, or List-of-Struct values with primitive
leaves, including Arrow Null value columns.
View arrays map to Lance's existing `string` and `binary` logical types; scans
continue to return the standard Utf8 and Binary arrays.
Top-level Lance 2.2 and 2.3 Map values also support FixedSizeLists and nested Lists ending in
FixedSizeLists.
Map fields with primitive scalar keys and values can also be nested under
nullable or non-nullable Struct ancestors.
Arrow Decimal32 and Decimal64 columns are available in Lance 2.3 files and
tables. Pass `{ fileVersion: { major: 2, minor: 3 } }` when creating a table;
the writer validates decimal precision and scale and writes the paired table
feature flags. Add Decimal32 and Decimal64 columns to tables created with data
storage version 2.3.
Root Struct fields can use stable PackedStruct pages by setting the Arrow field
metadata entry `lance-encoding:packed`. Lance 2.1 writes MiniBlock pages for
non-nullable fixed-width primitive children. Lance 2.2 writes FullZip pages and
also supports variable-width primitive children, FixedSizeList children with
primitive or Arrow `Null` items, and recursively nested non-nullable Structs.
Table creation, append, and scans preserve the encoded
root column and descendant field mappings for these stable pages.

Root Struct fields can use Lance 2.3 Planar PackedStruct pages by setting the
Arrow field metadata entry `lance-encoding:packed` and passing
`{ fileVersion: { major: 2, minor: 3 } }` to table creation. Packed writes
preserve nullable root rows and support recursively nested non-nullable Structs
with primitive leaves and primitive or Arrow `Null` FixedSizeList children. FixedSizeList
children retain nested dimensions and per-layer nullable items; their Planar
rows compare Flat and eligible integer AxisDelta codecs by complete page size.
Append the same schema with the 2.3 file version to preserve root validity,
layout, and field mapping. For nullable roots, the writer chooses dense definition
levels or sparse validity positions by complete page size. Packed child fields
use fixed-width Flat values or length-prefixed variable-width values. Nested
Structs retain their field descriptors, and Boolean tensor leaves use byte-sized
values within packed rows.
Packed child values can use per-value General compression by setting
`lance-encoding:compression` to `lz4` or `zstd` on the child field and
supplying the matching `compressionEncoders` callback. The optional
`lance-encoding:compression-level` metadata sets its level. When callbacks
are supplied, values of at least 32 KiB are also considered automatically;
the writer keeps General only when it reduces the complete serialized page.
FixedSizeList columns use MiniBlock pages for compact rows and select FullZip
pages for large non-null rows, preserving nullable item validity.
Variable-width columns select FullZip pages when any value reaches 256 bytes,
including nullable strings and binary values. For shorter string and binary
values, repeated values use dictionary MiniBlocks when the aligned page buffers
and serialized page metadata are smaller than the plain MiniBlock candidate.
Primitive dictionary-encoded Arrow fields are written using their value type.

```ts
import { tableFromArrays } from 'arrow-typescript';
import { createLanceDataset } from 'lance-typescript';
import { NodeLanceStorage } from 'lance-typescript/node';

const table = tableFromArrays({
  id: [1, 2, 3],
  label: ['oak', 'elm', 'ash'],
});
const dataset = await createLanceDataset(
  new NodeLanceStorage('./my-table'),
  table,
);
console.log(await dataset.countRows());
```

Pass `{ enableStableRowIds: true }` to assign stable row IDs at creation time.
Appends allocate new IDs from the manifest and stamp row lineage with the
version created by each commit.

Existing tables can migrate to stable row IDs with one atomic Merge commit.
The migration assigns fresh IDs in fragment order to every physical row
position, including deleted offsets, starting at the manifest's `next_row_id`.
Quiesce data writes and index builds, and drop existing indexes before
migration. The operation is idempotent and returns a snapshot with stable IDs
enabled. If another commit wins the next version, reopen the table and retry.

```ts
import { migrateLanceStableRowIds } from 'lance-typescript';
import { NodeLanceStorage } from 'lance-typescript/node';

const migrated = await migrateLanceStableRowIds(
  new NodeLanceStorage('./my-table'),
);
console.log(await migrated.countRows());
```

`appendLanceDataset` adds an Arrow table or a stream of batches in one
version. The input schema must match the dataset schema in field order, type, nullability, and
metadata. Compatible concurrent commits are retried against the latest manifest
when the schema remains unchanged.
Value-writing operations use Lance data format 2.1 or 2.2, or the opt-in 2.3
format. Tables in format 2.0 also support deletion and metadata changes.
Include at least one child field when creating Struct columns.
The append writer preserves existing manifest fields and index sections while
publishing the new fragments. Search combines the existing index with
a scan of the new fragments.

Append, row deletion, and row update accept `expectedVersion` to require a
specific current version. A competing commit produces a conflict so the caller
can refresh its view before retrying.

```ts
import { appendLanceDataset } from 'lance-typescript';

const nextBatch = tableFromArrays({
  id: [4, 5],
  label: ['fir', 'yew'],
});
const updated = await appendLanceDataset(
  new NodeLanceStorage('./my-table'),
  nextBatch,
);
console.log(await updated.countRows());
```

`compactLanceDataset` rewrites selected fragments into fragments with at most
1,000,000 visible rows by default. It materializes deletion vectors and data
overlays, preserves stable row lineage, and preserves Blob bytes, nullness, and
nesting. Inline payloads move into replacement data files. Schemas using
Managed storage retain existing Managed and External references and adopt
Packed or Dedicated sidecars as Managed references; other schemas use the
regular byte-input placement policy for Lance-owned payloads. Compaction works
with flat manifests. Set
`targetRowsPerFragment` to choose a different row target, or pass `fragmentIds`
to select fragments. Fragments are combined when they are adjacent and share
the same fragment metadata.

```ts
import { compactLanceDataset } from 'lance-typescript';
import { NodeLanceStorage } from 'lance-typescript/node';

const compacted = await compactLanceDataset(
  new NodeLanceStorage('./my-table'),
  { targetRowsPerFragment: 500_000 },
);
console.log(compacted.numFragments, await compacted.countRows());
```

When replacement fragments are created, compaction publishes a fragment-ID
reservation version followed by the rewrite version. Supported BTree v0/v1,
Bitmap v0/v1, Bloom Filter v0, Zone Map v0/v1, IVF v1/v3/v4, and FTS v0/v2/v3 segments are rebuilt against
the replacement fragments and committed with the rewrite. V4 IVF_RQ rebuilds
reuse their stored PCA transform, and coverage for untouched fragments is
retained. Index readers translate local fragment aliases for these index
families, and retained segment files keep their alias metadata while rebuilt
files use committed fragment IDs. Compaction requires every affected
index to be preserved by default. Set `allowIndexCoverageLoss` to `true` to retain external-base
segments at their locations and use scans for rewritten fragments outside their
coverage. Unknown index feature flags remain protected.

Compaction and column replacement retry up to eight times by default when a
concurrent commit is compatible and leaves their source fragments, schema, and
base paths unchanged. Set
`maxCommitRetries` to adjust the limit or to zero to disable retries. A change
to a source fragment requires a new operation against the latest snapshot.
Failed attempts discard their unreferenced staged files when storage supports
deletion. Files stay in storage while publication status is uncertain.
After a process interruption, use retention-aware storage maintenance to
reclaim orphaned files after checking references across versions and branches.

`deleteLanceRows` marks physical row offsets as deleted and publishes a new
table version. Selections identify a fragment and its row offsets. Offsets may
be supplied as safe integers or `bigint` values. Row deletion and update
selections are validated before storage is opened.

```ts
import { deleteLanceRows } from 'lance-typescript';
import { NodeLanceStorage } from 'lance-typescript/node';

const updated = await deleteLanceRows(
  new NodeLanceStorage('./my-table'),
  [{ fragmentId: 0n, rowOffsets: [1, 4, 9] }],
);
console.log(await updated.countRows());
```

Existing deletion vectors are merged with each selection. Compatible appends,
deletes, and index creation commits can be rebased when selected fragments
retain their data.

`updateLanceRows` replaces complete rows in place by adding replacement rows
as new fragments and marking their source offsets deleted. Each patch uses an
Arrow table with the dataset schema; its rows correspond to `rowOffsets` in
the supplied order. Compatible appends, non-overlapping deletes, and index
creation commits can be rebased when the selected fragments retain their data.

```ts
import { tableFromArrays } from 'arrow-typescript';
import { updateLanceRows } from 'lance-typescript';
import { NodeLanceStorage } from 'lance-typescript/node';

const updatedRows = tableFromArrays({
  id: [2, 5],
  label: ['maple', 'pine'],
});
const updated = await updateLanceRows(
  new NodeLanceStorage('./my-table'),
  [{ fragmentId: 0n, rowOffsets: [1, 4], rows: updatedRows }],
);
console.log(await updated.countRows());
```

`projectLanceSchema` renames and drops fields in one metadata-only version. Field
IDs stay stable across renames, and dropping a nested field also drops its
descendants. Structs retain at least one child. Lists and Maps retain their
required children, and Blob descriptors retain their fields. Packed Struct
children can be renamed, and the complete packed field can be dropped.

```ts
import { projectLanceSchema } from 'lance-typescript';
import { NodeLanceStorage } from 'lance-typescript/node';

const projected = await projectLanceSchema(
  new NodeLanceStorage('./my-table'),
  {
    renames: [{ fieldId: 1, name: 'record_id' }],
    dropFieldIds: [2],
  },
);
console.log(projected.schema.map((field) => field.name));
```

Use `renameLanceField` or `dropLanceField` for a single field operation.
Schema projections publish a Project transaction and can be combined with
compatible concurrent table changes.

## Update table metadata

`updateLanceDatasetMetadata` applies config, table, schema, and field metadata
changes in one metadata-only `UpdateConfig` transaction. Each map update uses
`null` to delete a key and `{ replace: true }` to replace that map. Schema and
field metadata values are stored as UTF-8 bytes. Config-only updates can rebase
across disjoint config keys and restores. The config-specific
`updateLanceDatasetConfig` helper is also available. Known zone-write-seed
settings are validated; merge updates preserve unspecified settings, including
unknown keys for other Lance writers. Setting
`lance.zone_write_seeds.version` to `1` enables version 1 seeds and records the
required reader and writer feature flags in the same table version.

```ts
import { LanceDataset, updateLanceDatasetMetadata } from 'lance-typescript';
import { NodeLanceStorage } from 'lance-typescript/node';

const storage = new NodeLanceStorage('./my-table');
const dataset = await LanceDataset.open(storage);
const field = dataset.schema[0];
if (field === undefined) throw new Error('table has no fields');

const updated = await updateLanceDatasetMetadata(
  storage,
  {
    config: { updates: new Map([['example.app.embedding_model', 'v3']]) },
    tableMetadata: { updates: new Map([['owner', 'analytics']]) },
    schemaMetadata: { updates: new Map([['source', 'event-ingest']]) },
    fieldMetadata: new Map([
      [field.id, { updates: new Map([['description', 'event identifier']]) }],
    ]),
  },
);
console.log(updated.manifest.tableMetadata.get('owner'));
```

## Zone write seeds

Zone write seeds store per-zone statistics in data files, so later Zone Map
index builds can use those statistics. Enable collection and choose the seed
format through table config:

```ts
import { updateLanceDatasetMetadata } from 'lance-typescript';
import { NodeLanceStorage } from 'lance-typescript/node';

const storage = new NodeLanceStorage('./my-table');
const configured = await updateLanceDatasetMetadata(storage, {
  config: {
    updates: new Map([
      ['lance.zone_write_seeds.enabled', 'true'],
      ['lance.zone_write_seeds.rows_per_zone', '8192'],
      ['lance.zone_write_seeds.store_null_bitmap', 'true'],
      ['lance.zone_write_seeds.version', '1'],
    ]),
  },
});
console.log(configured.manifest.config.get('lance.zone_write_seeds.version'));
```

Appends, column backfills and replacements, compaction, and row updates write
seeds for supported scalar fields. Zone Map index creation consumes matching
seeds when `useSeeds` is enabled; its default follows the indexed field type.
Version 1 seeds record exact null and NaN counts, ordinary-value bounds, and
optional null positions.

`addLanceColumns` adds fields with a Merge transaction. Pass an Arrow schema
containing only the new fields. Optional backfills are Arrow tables keyed by
fragment ID; each table has one value for every physical row in that fragment,
including deleted row offsets. A nullable field awaiting backfill reads as
NULL for that fragment. Non-nullable fields need a backfill for every fragment.
Schema metadata from the added Arrow schema is merged into the existing schema
metadata, with the added values taking precedence for matching keys.

```ts
import { tableFromArrays } from 'arrow-typescript';
import { addLanceColumns } from 'lance-typescript';
import { NodeLanceStorage } from 'lance-typescript/node';

const newColumns = tableFromArrays({ rank: [0] });
const rankValues = tableFromArrays({ rank: [1, 2, 3] });
const updated = await addLanceColumns(
  new NodeLanceStorage('./my-table'),
  newColumns.schema,
  { backfills: [{ fragmentId: 0n, rows: rankValues }] },
);
console.log(updated.schema.map((field) => field.name));
```

Added columns currently support primitive values, one-level primitive lists,
and fixed-size lists with fixed-width primitive or Arrow `Null` items, matching the table
writer's supported Arrow shapes.

`replaceLanceColumns` rewrites selected fields in place for existing fragments.
Each Arrow table contains only the fields to replace and one row for every
physical row in the fragment, including deleted offsets. Field names, types,
nullability, and field metadata match the current Lance schema. The writer
replaces files with an exact field mapping and file version, or tombstones
replaced field IDs before adding the new file. Multiple selections may target
one fragment when each carries a disjoint field subset; those groups apply in
input order.

`dataChange` defaults to `true`. Changed values withdraw affected fragments
from indexes that key or carry those fields and supersede older overlays for
the replaced fields. Set `dataChange: false` when the base values are unchanged
and only their file layout moves; index coverage and overlays stay in place.
Layout-only replacements use `dataChange: false`. Value-changing replacements
are supported on stable-row-ID tables; each physical row in an affected
fragment receives the new version as its last-updated version.

For a table with data overlays, include
`enableUnstableDataOverlayFiles: true` in the replacement options.

```ts
import { tableFromArrays } from 'arrow-typescript';
import { replaceLanceColumns } from 'lance-typescript';
import { NodeLanceStorage } from 'lance-typescript/node';

const replacement = tableFromArrays({ label: ['spruce', 'cedar', 'fir'] });
const updated = await replaceLanceColumns(
  new NodeLanceStorage('./my-table'),
  [{ fragmentId: 0n, rows: replacement }],
  { dataChange: true },
);
console.log(updated.version);
```

Writable storage adapters implement `LanceWritableStorage`, extending
`LanceStorage` with atomic `writeIfAbsent` and optional `writeIfAbsentStream`
operations. Node, Google Cloud Storage, and S3 adapters stream primitive data
file chunks through atomic creation. The adapter publishes the version manifest
after its data and transaction files are available.

## Write a Lance file

`writeLanceFile` assembles a Lance file from a schema, column/page metadata,
encoded payloads, and global buffers. It is useful for building higher-level
writers and file tooling around the Lance container format.

Use `writeLanceFileChunks` or `writePrimitiveLanceFileChunks` to emit the file
in aligned chunks. The corresponding `writeLanceFileToSink` and
`writePrimitiveLanceFileToSink` APIs await each chunk callback before emitting
the next one and return the exact output size as a `bigint`. This supports
stream-capable destinations for files larger than a single in-memory byte
array, while the byte-returning functions remain convenient for in-memory
workflows.

`writePrimitiveLanceFile` accepts flat primitive fields, FixedSizeList fields
with fixed-width primitive or Arrow `Null` items, nested primitive Lists through
five levels, Lists of recursive Struct items
with primitive leaves, recursive Struct fields with primitive leaves, and
scalar-valued Maps beneath nullable or non-nullable Struct ancestors. Struct
fields also support nested primitive Lists beneath nullable and non-nullable
Struct ancestors. It writes stable 2.1 or 2.2 files with MiniBlock
pages and 2.2 inline Constant pages. FixedSizeList fields
use the leaf logical type `fixed_size_list:<item_type>:<dimension>` and take one
exact-length array per row; nullable rows and items are supported, and Null item
types preserve null values in every child slot. String fields
use JS strings; binary fields use `Uint8Array`. Nullable fields can mix values
and nulls, and 2.2 supports large variable-width chunks. Supply one column per
top-level schema field, keyed by field ID. Repeated short string and binary
values use dictionary MiniBlocks when their encoded page cost is smaller.
Repeated fixed-width scalar values also use deterministic first-seen dictionary
MiniBlocks when the configured cardinality and size-ratio controls are met.
Dictionary pages compare Flat and InlineBitpacking 32-bit indices and use the
smaller complete page encoding.
Fixed-width dictionary items compare Flat storage with OutOfLineBitpacking and
use the smaller complete page encoding when it meets the size-ratio control.
When a matching `compressionEncoders` callback is supplied, the writer also
compares General-compressed fixed-width dictionary items and stable variable-
width dictionary buffers using the configured
`lance-encoding:dict-values-compression` scheme (LZ4 by default, or Zstandard
and `none`). The optional level is set with
`lance-encoding:dict-values-compression-level`; environment fallbacks are
`LANCE_ENCODING_DICT_VALUES_COMPRESSION` and
`LANCE_ENCODING_DICT_VALUES_COMPRESSION_LEVEL`.
For lists, use the repeated field ID and provide one array per row; a nullable
list can use `null` for the whole row:

Select `{ major: 2, minor: 3 }` explicitly to write top-level primitive
scalars, primitive Lists through five levels, top-level primitive FixedSizeLists
including nested dimensions and Arrow `Null` items, Struct roots with primitive leaves,
including nested Struct paths, opt-in PackedStruct roots with recursively nested Structs,
primitive leaves, and FixedSizeList children with primitive or Null items, plus top-level Maps with primitive scalar, primitive-list,
FixedSizeList, nested List-of-FixedSizeList, or recursive Struct values with
primitive leaves. Sparse List, Map,
FixedSizeList, and nullable Struct pages record their
structural domains and validity in the 2.3 structure plane. Scalar pages choose dense or sparse
validity layouts based on encoded size. Sparse value pages use zipped
fixed-width or variable-width values, inline Constant values for fixed-width
scalars and repeated string/binary values, indexed string/binary values when the
encoded page is smaller, or None when every scalar is null. Dense and sparse
string/binary pages compare variable-width frames by complete serialized size.
Dense scalar Chunked pages use Flat or eligible InlineBitpacking values. The
writer also considers deterministic first-seen dictionaries with Flat
fixed-width items or Variable string/binary items and selects them when the
complete page encoding is smaller. The 2.3 scalar reader also decodes Chunked FSST strings and binary, ByteStreamSplit,
and inline or out-of-line bitpacking values.

Dictionary selection uses Lance's page-size and cardinality controls. Set
`lance-encoding:dict-divisor` to choose the unique-value budget as
`num_values / divisor` (default divisor `2`), and
`lance-encoding:dict-size-ratio` to set the maximum dictionary page size
relative to the raw page (default `0.8`). The corresponding environment
fallbacks are `LANCE_ENCODING_DICT_DIVISOR` and
`LANCE_ENCODING_DICT_SIZE_RATIO`. `LANCE_ENCODING_DICT_TOO_SMALL` sets the
minimum page size before dictionary evaluation (default `100`), and
`LANCE_ENCODING_DICT_MAX_CARDINALITY` sets the unique-value cap (default
`100000`). Field metadata takes precedence over environment values for the two
field-level controls. These settings apply to variable MiniBlock dictionaries,
Planar scalar and FixedSizeList Chunked dictionaries, and sparse Indexed
string/binary values.

```ts
import { writePrimitiveLanceFile } from 'lance-typescript';

const bytes = writePrimitiveLanceFile({
  schema: {
    fields: [{
      id: 1,
      parentId: -1,
      name: 'score',
      logicalType: 'int64',
      nullable: false,
      kind: 'leaf',
      metadata: new Map(),
    }],
    metadata: new Map(),
  },
  columns: [{ fieldId: 1, values: [10n, 20n, 30n] }],
});
```

List schemas contain a top-level `repeated` field with logical type `list` or
`large_list`, plus one primitive `leaf` child. Mark the list and child nullable
when their values can be null:

```ts
const bytes = writePrimitiveLanceFile({
  schema: {
    fields: [
      {
        id: 10,
        parentId: -1,
        name: 'scores',
        logicalType: 'list',
        nullable: true,
        kind: 'repeated',
        metadata: new Map(),
      },
      {
        id: 11,
        parentId: 10,
        name: 'item',
        logicalType: 'int32',
        nullable: true,
        kind: 'leaf',
        metadata: new Map(),
      },
    ],
    metadata: new Map(),
  },
  columns: [{ fieldId: 10, values: [[1, 2], [], null, [null, 3]] }],
});
```

## Directory Catalog V1

LanceDirectoryCatalogV1 discovers root-level tables from a catalog storage
root. It lists created and reserved tables, checks table existence, describes
table locations, registers tables, reserves names, and deregisters tables while
preserving their data. `dropTable` removes a table and its files, including
tables that were previously deregistered.

~~~ts
import { LanceDirectoryCatalogV1 } from 'lance-typescript';
import { NodeLanceStorage } from 'lance-typescript/node';

const catalog = new LanceDirectoryCatalogV1(new NodeLanceStorage('./catalog'));

await catalog.declareTable({ id: ['events'] });
const { tables } = await catalog.listTables({ id: [] });
const { location } = await catalog.describeTable({
  id: ['events'],
  checkDeclared: true,
});
~~~

Directory Catalog V1 stores tables in directories named with the table name
and the Lance suffix. It uses reserved and deregistered marker files. Table
identifiers contain one name, and listTables accepts the empty identifier for
the root namespace.

## Storage adapters

Directory Catalog V1 storage adapters provide recursive file listing.
Table deletion and re-registering a deregistered table use `deleteIfExists` to
remove table files or the deregistration marker.

Implement `LanceStorage` to connect the reader to an object store or another
runtime. Adapters that support manifest `base_id` references can also implement
`openBasePath(basePath, path)`. To create tables, implement
`LanceWritableStorage` and provide atomic `writeIfAbsent`; `NodeLanceStorage`
supports recursive local listing, local external base paths, and atomic local file
creation.

## Directory Catalog V2

`LanceDirectoryCatalogV2` stores nested namespace and table metadata in the
catalog's `__manifest` Lance table. Root-level V1 directory discovery remains
enabled by default, so existing `.lance` tables stay visible while new entries
are tracked in the manifest. `dropTable` removes manifest-backed table files and
uses V1 discovery for legacy root tables.

~~~ts
import { LanceDirectoryCatalogV2 } from 'lance-typescript';
import { NodeLanceStorage } from 'lance-typescript/node';

const catalog = new LanceDirectoryCatalogV2(new NodeLanceStorage('./catalog'));

await catalog.createNamespace({ id: ['analytics'], properties: { owner: 'data' } });
await catalog.declareTable({ id: ['analytics', 'events'] });

const { namespaces } = await catalog.listNamespaces({ id: [] });
const { tables } = await catalog.listTables({ id: ['analytics'] });
~~~

Nested tables use hash-prefixed paths under the catalog root. Set
`directoryListingEnabled: false` to use V2 manifest discovery for root tables as
well.

Namespace creation supports `Create`, `ExistOk`, and `Overwrite` modes.
Overwriting a namespace clears its descendants and replaces its properties.
Namespace deletion supports `Restrict` and `Cascade`; cascade removes descendant
catalog entries and child table files. Cascade and overwrite require storage
adapters with recursive listing and file deletion for namespaces that contain
tables.
Table deletion also checks for shared or overlapping catalog locations. Deregister
other entries that reference those files before deleting the table or namespace.

## REST Catalog

`LanceRestCatalog` connects namespace and table metadata operations to a Lance
REST Catalog. It supports namespace creation, listing, description, existence
checks, and deletion, along with table listing, description, existence checks,
declaration, registration, deregistration, and table deletion. Arrow table
creation, insert,
merge insert, row updates and deletion, index, version and tag management,
column add, alter, and drop operations, vector and full-text queries, and row
counts use the Catalog's REST routes. Computed-column backfills and materialized
view creation for query, UDTF, and chunker kinds, plus view refreshes, are
available through the Catalog. Creation returns the view version and any
initial refresh job ID. Query plans can be explained and analyzed through the
Catalog. Branches can be created, listed, and deleted through the same catalog
interface. It can also list tables across all namespaces, rename tables, restore
table versions, report table statistics, and replace schema metadata.
Field metadata can be merged, replaced, or deleted by key on nested fields.
Namespace-managed versioning supports version creation, atomic multi-table
version creation, version lookup, range deletion, mixed-operation atomic
commits, and transaction inspection and updates.
Authentication, context headers, custom delimiters, and a custom `fetch`
implementation are configurable.

The Namespace version API can also back direct Lance dataset reads and writes.
Create a `LanceNamespaceExternalManifestStore` for the table identifier and pass
it when opening or mutating the table. The supplied `LanceStorage` must be
rooted at the same table storage location used by the Catalog. The example uses
an existing `LanceStorage` named `storage` and an Arrow table named
`incomingRows`.

~~~ts
import {
  appendLanceDataset,
  LanceDataset,
  LanceNamespaceExternalManifestStore,
  LanceRestCatalog,
} from 'lance-typescript';

const catalog = new LanceRestCatalog('https://catalog.example.com');
const manifestStore = new LanceNamespaceExternalManifestStore(
  catalog,
  ['analytics', 'events'],
);
const dataset = await LanceDataset.open(storage, { externalManifestStore: manifestStore });
const updated = await appendLanceDataset(storage, incomingRows, {
  externalManifestStore: manifestStore,
});
console.log(await dataset.countRows(), await updated.countRows());
~~~

~~~ts
import { LanceRestCatalog } from 'lance-typescript';
import { fixedSizeList, tableFromArrays, vectorFromArray } from 'arrow-typescript';

const authToken = process.env.LANCE_CATALOG_TOKEN;
const catalog = new LanceRestCatalog('https://catalog.example.com', {
  ...(authToken === undefined ? {} : { authToken }),
  context: { 'header.X-Trace-Id': 'batch-42' },
});

const vectorType = fixedSizeList('float32', 3);
const eventRows = (id: number, title: string, embedding: readonly number[]) => tableFromArrays({
  event_id: [id],
  title: [title],
  embedding: vectorFromArray([embedding], vectorType),
});
const input = eventRows(1, 'New event', [0.1, 0.2, 0.3]);
await catalog.createTable({ id: ['analytics', 'events'], data: input });
await catalog.insertIntoTable({
  id: ['analytics', 'events'],
  data: eventRows(2, 'Follow-up', [0.2, 0.1, 0.4]),
});
const mergeResult = await catalog.mergeInsertIntoTable({
  id: ['analytics', 'events'],
  data: eventRows(2, 'Updated follow-up', [0.2, 0.1, 0.4]),
  whenMatchedUpdateAll: true,
  whenNotMatchedInsertAll: true,
  on: ['event_id'],
});
await catalog.updateTable({
  id: ['analytics', 'events'],
  updates: [['title', "'Reviewed event'"]],
  predicate: 'event_id = 2',
});
await catalog.deleteFromTable({ id: ['analytics', 'events'], predicate: 'event_id = 1' });
let schemaVersion = (await catalog.alterTableAddColumns({
  id: ['analytics', 'events'],
  newColumns: [{ name: 'event_number', expression: 'event_id + 1' }],
})).version;
schemaVersion = (await catalog.alterTableAlterColumns({
  id: ['analytics', 'events'],
  alterations: [{ path: 'title', rename: 'event_title' }],
})).version;
schemaVersion = (await catalog.alterTableDropColumns({
  id: ['analytics', 'events'],
  columns: ['event_number'],
})).version;
await catalog.createTableBranch({
  id: ['analytics', 'events'],
  name: 'feature/search',
  fromVersion: schemaVersion,
});
const { branches } = await catalog.listTableBranches({ id: ['analytics', 'events'] });
const stats = await catalog.getTableStats({ id: ['analytics', 'events'] });
await catalog.updateTableSchemaMetadata({
  id: ['analytics', 'events'],
  metadata: { source: 'event-stream' },
});
await catalog.deleteTableBranch({ id: ['analytics', 'events'], name: 'feature/search' });
const versions = await catalog.listTableVersions({ id: ['analytics', 'events'], limit: 20 });
await catalog.createTableTag({
  id: ['analytics', 'events'],
  tag: 'reviewed',
  version: schemaVersion,
});
await catalog.createTableIndex({
  id: ['analytics', 'events'],
  column: 'event_id',
  indexType: 'BTREE',
  name: 'event_id_idx',
});
const indexes = await catalog.listTableIndices({ id: ['analytics', 'events'] });
const indexStats = await catalog.describeTableIndexStats({
  id: ['analytics', 'events'],
  indexName: 'event_id_idx',
});

const { tables } = await catalog.listTables({ id: ['analytics'], limit: 100 });
const allTables = await catalog.listAllTables({ limit: 100 });
const details = await catalog.describeTable({
  id: ['analytics', 'events'],
  withTableUri: true,
  loadDetailedMetadata: true,
});
const results = await catalog.queryTable({
  id: ['analytics', 'events'],
  vector: { singleVector: [0.1, 0.2, 0.3] },
  vectorColumn: 'embedding',
  k: 10,
  columns: { columnNames: ['event_id', 'event_title'] },
});
const plan = await catalog.explainTableQueryPlan({
  id: ['analytics', 'events'],
  verbose: true,
  query: { vector: { singleVector: [0.1, 0.2, 0.3] }, vectorColumn: 'embedding', k: 10 },
});
const analysis = await catalog.analyzeTableQueryPlan({
  id: ['analytics', 'events'],
  query: { vector: { singleVector: [0.1, 0.2, 0.3] }, vectorColumn: 'embedding', k: 10 },
});
const rowCount = await catalog.countRows({ id: ['analytics', 'events'] });
~~~

REST requests follow the Lance REST Catalog routes and map authentication and
context to HTTP headers. `LanceRestError` preserves the HTTP status and remote
Namespace error details alongside the library error code. `countRows` returns an
exact `bigint` count.
`mergeInsertIntoTable` returns exact `bigint` inserted, updated, and deleted row
counts when the catalog provides them.
`updateTable` returns its updated-row count and version as exact `bigint` values.
Version metadata and tag versions also retain their exact `bigint` values.
Index row, size, segment, and version counters retain their exact `bigint` values.
Schema add, alter, and drop operations return their resulting table version as an
exact `bigint` value.
Branch metadata preserves parent versions, creation times, and manifest sizes as
exact `bigint` values.
`updateTableSchemaMetadata` replaces the schema metadata with the supplied map;
`getTableStats` returns deleted-row and fragment counts.

## Build

```sh
npm install
npm run build
npm test
npm run coverage
```

The coverage command reports line, branch, and function coverage and writes a
JSON summary to `coverage/coverage-summary.json`. Temporary V8 data is removed
after the run.

To check Lance 2.1–2.3 compatibility in both directions, install
`pylance==15.0.0` and `pyarrow` in a Python environment, build the project, and run
`python scripts/check-release-interop.py` in that environment. The check creates
temporary datasets, compares TypeScript output with the Python reader, and scans
and selects Python-written datasets in TypeScript.

Run `PYTHON=/path/to/python node scripts/check-vector-interop.mjs` to verify
IVF_PQ searches against a Python-built index and a TypeScript-built index.
The check uses the same Python environment. Run
`node benchmarks/vector-search.mjs 100000 128 --index` to measure exact search,
index construction, indexed search, and recall on a deterministic dataset.

To compare two builds, build an earlier checkout in `../lance-base` and run
`node benchmarks/vector-search.mjs 16384 128 --baseline=../lance-base`.
Both builds read the same data and IVF_FLAT index. The benchmark alternates
the run order and checks all result columns. After three warmups it reports
the median of 11 runs for exact search with vectors included and omitted
from the output, eight-query batches, ten-row vector selection and IVF_FLAT search
with 8 or 32 probes.

For a closer look at one workload, run
`node --expose-gc benchmarks/vector-search.mjs 8192 384 --baseline=../lance-base --case=ivf32 --rounds=27`.
With `--expose-gc`, the benchmark runs garbage collection between builds,
outside the timed section. The report includes median elapsed time, median
process CPU time and the number of pairs where the current build was faster.

Run `node benchmarks/vector-search.mjs 20000 64 --hnsw` to compare the first
IVF_HNSW_FLAT search with the median of ten fresh queries on the same open
dataset. The benchmark checks recall against an exact scan. Repeated searches
reuse validated graph partitions and decoded vectors within a bounded cache.
Each query applies its own visibility filters and computes fresh distances.

Use `node benchmarks/vector-search.mjs 100000 32 --baseline=../lance-base --case=hnsw`
to compare two builds on one 100-partition index with default search settings.
The benchmark checks IDs and distances for 13 seeded queries, reports recall
against exact top-10 results and times the last 11 queries.

## Specification layers

The implementation follows Lance file, table, index, catalog, and namespace
specifications as separate modules. The development roadmap tracks additional
file encodings, table mutations, indices, catalogs, and namespaces.

## License

Apache License 2.0. See [LICENSE](../LICENSE) and [THIRD_PARTY_NOTICES](../THIRD_PARTY_NOTICES).
