# Lance TypeScript features

[Project overview](README.md) · [Quick start](README.md#quick-start) · [Guide](GUIDE.md)

## Work with datasets

- Create tables, write records and query stored rows with SQL.
- Read and write `arrow-typescript` batches with field metadata, nested values and exact timestamps.
- [Create and append from Arrow IPC bytes](docs/guide.md#search-vectors-from-arrow-ipc) and validate embedding dimensions before publication.
- [Stream Arrow batches](docs/guide.md#stream-arrow-batches-into-one-version) from async iterables, Node.js streams or Web response bodies into one atomic version.
- Organize datasets using the catalog API and build indexes for repeated queries.

## Search records

- [Write packed embeddings](docs/guide.md#write-packed-embeddings) from row-major Float32 matrices or typed rows alongside exact 64-bit IDs.
- Find nearby vectors and search text fields for matching terms.
- [Combine filtered text and vector results](docs/guide.md#combine-text-and-vector-search) with reciprocal rank fusion.

## Choose a storage layer

- Read individual files through the file API or open a dataset through the main package.
- Use local storage, HTTP, S3 or Google Cloud Storage adapters.

[Quick start](README.md#quick-start) · [Read compressed objects from S3](GUIDE.md#read-compressed-objects-from-s3) · [Inspect a single file](GUIDE.md#inspect-a-single-file) · [Storage and query guide](docs/guide.md)
