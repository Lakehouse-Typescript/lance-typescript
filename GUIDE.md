# Lance storage, column scans and file integrity

[Project overview](README.md) · [Quick start](README.md#quick-start) · [Features](FEATURES.md)

- [Arrow columns](#arrow-columns)
- [Read compressed objects from S3](#read-compressed-objects-from-s3)
- [Inspect a single file](#inspect-a-single-file)
- [Narrow caught errors](#narrow-caught-errors)
- [Development](#development)

## Arrow columns

Arrow APIs use `Table`, `RecordBatch`, and `Schema` from `arrow-typescript`.
Rows are plain objects, list values are arrays, and maps are ordered pairs.
Timestamps expose integer ticks in the declared unit and decimals expose
unscaled `bigint` values.

Use `dataset.scanBatches([field.id])` to pass Arrow batches to another columnar reader.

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

### Dataset buffer integrity

New dataset data files include an IEEE CRC-32 per encoded page and column
buffer in optional protobuf field 51001 of the page and column metadata.
Reads through the buffer APIs check the stored bytes before decoding and
raise `CORRUPT_FILE` on mismatch. Readers also support older files that predate checksums.
Verification covers only the buffers a query reads. Check other columns,
external blobs and index files separately. Standalone file writers can request the same
metadata with `bufferChecksums: true`.

## Narrow caught errors

Import `isLanceError` from `lance-typescript` or `lance-typescript/errors` to
narrow a caught value. `isLanceError(error, 'CORRUPT_FILE')` checks the class
and the exact `lanceCode`. Pass several values to handle a group, or just the
error to match the whole class.

For errors from another bundle, `getLanceErrorCode(error)` reads the
recognized outer code directly from the error's own data properties.

## Development

```sh
npm install
npm test
```

See the [build and package notes](docs/guide.md#build).

### Check batch sizing after filtering

Use nested fixed-size lists to exercise sizing across column boundaries. The
fixtures verify the selected row indices and compare JSON batch sizes for
each output mode.

```sh
npm run build
node --test test/batch-size.test.mjs
```
