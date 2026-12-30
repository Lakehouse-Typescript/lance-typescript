import { RecordBatch, Table, Vector, recordBatchFromArrays, vectorFromArray, type Columns } from 'arrow-typescript';

// A consumer can have its own compatible installation of arrow-typescript.
// Check the public batch layout at that boundary, independent of module identity.
export function isArrowRows(input: unknown): input is RecordBatch | Table {
  if (input instanceof Table || input instanceof RecordBatch) return true;
  if (input === null || typeof input !== 'object') return false;
  const rows = input as Partial<RecordBatch & Table>;
  return Number.isSafeInteger(rows.numRows) && rows.numRows! >= 0 &&
    Array.isArray(rows.schema?.fields) && rows.numCols === rows.schema.fields.length &&
    typeof rows.getChildAt === 'function' && typeof rows.get === 'function' &&
    (Array.isArray(rows.columns) || Array.isArray(rows.batches));
}

function isVector(value: unknown): value is Vector {
  return value !== null && typeof value === 'object' && 'type' in value &&
    'get' in value && typeof value.get === 'function' &&
    'isValid' in value && typeof value.isValid === 'function' &&
    'toArray' in value && typeof value.toArray === 'function';
}

export function namedBatch(columns: Columns): RecordBatch {
  let local: Record<string, Columns[string]> | undefined;
  for (const [key, column] of Object.entries(columns)) {
    if (column instanceof Vector || Array.isArray(column) || ArrayBuffer.isView(column)) continue;
    // The named-column constructor checks local vector identity. Materialize only
    // foreign vectors here. Table and batch inputs retain their original columns.
    if (isVector(column)) {
      local ??= { ...columns };
      local[key] = vectorFromArray(column.toArray(), column.type);
    }
  }
  return recordBatchFromArrays(local ?? columns);
}
