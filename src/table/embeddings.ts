import {
  field, fixedSizeList, RecordBatch, recordBatchFromArrays, schema, Table, vectorFromBuffers,
  type Columns,
} from 'arrow-typescript';
import { invalidArgument } from '../errors.js';

/** Packed row-major embeddings such as the result of LiteLLM embeddingMatrix. */
export interface LanceEmbeddingMatrix {
  readonly data: Float32Array;
  readonly rows: number;
  readonly dimensions: number;
}

function isRows(input: LanceEmbeddingMatrix | readonly Float32Array[]): input is readonly Float32Array[] {
  return Array.isArray(input);
}

/** Build an Arrow table with a final FixedSizeList column, ready for creation or append. */
export function lanceEmbeddingTable(
  input: LanceEmbeddingMatrix | readonly Float32Array[],
  columns: Columns = {},
  name = 'vector',
): Table {
  if (input === null || typeof input !== 'object') invalidArgument('Expected a matrix or Float32Array rows');
  if (columns === null || typeof columns !== 'object' || Array.isArray(columns)) {
    invalidArgument('Expected named Arrow columns alongside the embeddings');
  }
  if (typeof name !== 'string' || name.length === 0 || Object.hasOwn(columns, name)) {
    invalidArgument('Choose a distinct, nonempty embedding column name');
  }
  const rows = isRows(input) ? input.length : input.rows;
  const width = isRows(input) ? input[0]?.length : input.dimensions;
  if (!Number.isInteger(rows) || rows < 0 || rows > 0x7fff_ffff) {
    invalidArgument('Embedding row count must be a nonnegative 32-bit integer');
  }
  if (width === undefined || !Number.isInteger(width) || width < 1 || width > 0x7fff_ffff) {
    invalidArgument('Embeddings require a positive 32-bit dimension');
  }
  const length = rows * width;
  if (length > 0x7fff_ffff) invalidArgument('Embedding values exceed the Arrow child length limit');

  // Capture the exact subview before validation so the caller can reuse its model output buffer.
  let data: Float32Array;
  if (isRows(input)) {
    data = new Float32Array(length);
    for (let i = 0; i < rows; i++) {
      const row = input[i];
      if (!(row instanceof Float32Array) || row.length !== width) {
        invalidArgument(`Embedding row ${i} must be a Float32Array of length ${width}`);
      }
      data.set(row, i * width);
    }
  } else {
    if (!(input.data instanceof Float32Array) || input.data.length !== length) {
      invalidArgument(`Embedding matrix requires a Float32Array of length ${length}`);
    }
    data = new Float32Array(input.data);
  }
  for (let i = 0; i < length; i++) {
    if (!Number.isFinite(data[i])) {
      invalidArgument(`Embedding row ${Math.floor(i / width)} requires a finite value at coordinate ${i % width}`);
    }
  }

  try {
    const metadata = recordBatchFromArrays(columns);
    const type = fixedSizeList('float32', width, false);
    const child = vectorFromBuffers('float32', { length, data });
    const vector = vectorFromBuffers(type, { length: rows, children: [child] });
    const layout = schema([...metadata.schema.fields, field(name, type, false)]);
    return new Table(layout, [new RecordBatch(layout, [...metadata.columns, vector], rows)]);
  } catch (cause) {
    invalidArgument(`Invalid embedding columns: ${cause instanceof Error ? cause.message : String(cause)}`);
  }
}
