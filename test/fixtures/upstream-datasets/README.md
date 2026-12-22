# Upstream dataset fixtures

These small datasets were written with `pylance==15.0.0` and
`pyarrow==26.0.1`. They cover stable file versions 2.0, 2.1, and 2.2, including
nullable scalar values, nested fields, fixed-size lists, and Arrow deletion
files. The `v2.2-deletions` table contains both an uncompressed buffer and a
Zstandard compressed buffer in Arrow IPC files. The root-order variants
exercise nested fields whose parent has field ID zero.
The seeded `v2.2-rle` table and its Arrow IPC reference exercise compressed
structural levels across nullable nested values.
The `v2.2-masked-list` table covers non-nullable Lists beneath nullable Structs.
The `v2.2-nested-maps` table covers Maps inside Lists and Structs.
The `v2.2-masked-fields`, `v2.2-masked-struct`, and `v2.2-constant-levels`
tables cover masked non-nullable fields and compressed Constant page levels.
The `v2.0-struct-list` table covers selection through legacy nested Lists.
The `v2.0-lists` table covers page-directed selection of legacy Lists and Struct items.
The `lz4-deletions.arrow` file exercises Arrow IPC LZ4 frame decoding.
The `v2.2-shapes` and `v2.3-shapes` tables cover nested Lists, Maps, and Structs.
The 2.3 table also covers metadata-only Range offsets in Map keys.
The `v2.3-empty-lists` table covers sparse Lists whose counts are omitted at zero.
The `v2.3-masked-fixed` table covers masked FixedSizeLists and non-nullable fields beneath null Structs.
The `v2.3-masked-struct` table covers non-nullable scalar fields masked by nested Structs.
The `v0.2-legacy` table covers legacy page tables, dictionaries, and nested values.
The `v0.2-fixed-lists` and `v2.0-fixed-lists` tables cover FixedSizeLists inside
legacy Lists and Structs.
The `v2.1-constant-tensors` and `v2.2-constant-tensors` tables cover null
FixedSizeLists and values masked by nullable Structs.
The `v2.2-jsonb` table covers JSONB values written by Lance.
The `v2.2-blobs` and `v2.2-nested-blobs` tables cover inline, packed, dedicated, and nested Blob v2 storage.
The `v2.2-masked-blob` table covers required Lists of Blobs beneath nullable Structs.
The `v2.3-planar` table covers the unstable 2.3 layout written by pylance 15.
The `v2.1-temporal`, `v2.2-temporal`, and `v2.3-temporal` tables cover temporal
bitpacking and binary offsets. The 2.3 table also covers Null values.
The `v2.1-null-struct` and `v2.2-null-struct` tables cover Null fields under
nullable Structs.
The `v2.0-nullable-struct-schema` table covers all-valid SimpleStruct markers
with nullable schemas and zero-row List child pages.
The `v2.1-null-tensors` and `v2.2-null-tensors` tables cover Null
FixedSizeLists nested in Lists and Structs.
The `v2.0-packed`, `v2.1-packed`, and `v2.2-packed` tables cover packed Structs
whose file mappings contain only the encoded root.
The `fragment-leaf-2.0`, `fragment-leaf-2.2`, and `fragment-leaf-legacy`
files cover fragment-tree leaves with file mappings and overlays.

To generate a fresh copy, install those versions in a Python environment and
run `python generate.py /tmp/lance-fixtures` from this directory. Lance assigns
new file identifiers on each run, so the generated filenames may differ.
Run `python generate-shapes.py /tmp/lance-fixtures` and
`python generate-legacy.py /tmp/lance-fixtures` to regenerate the additional tables.
Run `python generate-fixed-lists.py /tmp/lance-fixtures` to regenerate the
legacy FixedSizeList tables.
Run `python generate-null-structs.py /tmp/lance-fixtures` to regenerate the
nullable Struct fixtures.
Run `python generate-null-tensors.py /tmp/lance-fixtures` to regenerate the
Null FixedSizeList fixtures.
Run `python generate-jsonb.py /tmp/lance-fixtures` to regenerate the JSONB table.
Run `python generate-blobs.py /tmp/lance-fixtures` to regenerate the Blob table.
Run `python generate-planar.py /tmp/lance-fixtures` to regenerate the 2.3 table.
Run `python generate-temporal.py /tmp/lance-fixtures` to regenerate the temporal tables.
Run `python generate-packed.py /tmp/lance-fixtures` to regenerate the packed tables.
Run `python generate-fragment-leaves.py /tmp/lance-fixtures/datasets` to regenerate
the fragment-tree leaf fixtures.

The `v2.*-packed-nullable-schema` tables cover packed Structs whose child
schemas are nullable and whose child values are valid. The 2.1–2.3 tables also
cover null root rows. Run `python generate-packed-nullable.py /tmp/lance-fixtures/datasets`
to regenerate them. Version 2.3 is experimental.
