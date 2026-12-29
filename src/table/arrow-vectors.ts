import type { Field, Schema, Vector } from 'arrow-typescript';
import { invalidArgument } from '../errors.js';
import type { LancePrimitiveColumnValue } from '../file/primitive-writer.js';

/** Only explicitly named Arrow lists become vector columns. */
export function vectorDimensions(
  schema: Schema,
  input: Readonly<Record<string, number>> | undefined,
): ReadonlyMap<string, number> | undefined {
  if (input === undefined) return;
  if (input === null || typeof input !== 'object' ||
      (Object.getPrototypeOf(input) !== null && Object.getPrototypeOf(input) !== Object.prototype)) {
    invalidArgument('vectorDimensions must map Arrow column names to dimensions');
  }
  const dimensions = new Map(Object.entries(input));
  const names = new Set(schema.fields.map((field) => field.name));
  for (const [name, size] of dimensions) {
    if (!names.has(name)) invalidArgument(`Unknown Arrow vector column ${JSON.stringify(name)}`);
    if (!Number.isInteger(size) || size < 1 || size > 0x7fffffff) {
      invalidArgument(`Vector dimension for ${name} must be a positive 32-bit integer`);
    }
  }
  return dimensions;
}

export function vectorField(field: Field, size: number): Field {
  const type = field.type;
  if (typeof type !== 'object' ||
      (type.kind !== 'list' && type.kind !== 'largeList' && type.kind !== 'fixedSizeList') ||
      (type.child.type !== 'float16' && type.child.type !== 'float32' && type.child.type !== 'float64')) {
    invalidArgument(`Vector column ${field.name} requires a list of floating-point numbers`);
  }
  if (type.kind === 'fixedSizeList' && type.size !== size) {
    invalidArgument(`Vector column ${field.name} declares ${size} dimensions but its Arrow type has ${type.size}`);
  }
  // A nullable parent represents an absent embedding. Each present row has
  // exactly the declared number of finite, non-null coordinates.
  return { ...field, type: { kind: 'fixedSizeList', size, child: { ...type.child, nullable: false } } };
}

/** Read each coordinate once, using Arrow offsets for sliced and large lists. */
export function appendVectorRows(
  vector: Vector,
  field: Field,
  size: number,
  output: LancePrimitiveColumnValue[],
): void {
  const child = vector.children[0];
  if (!child) invalidArgument(`Vector column ${field.name} requires a child array`);
  for (let index = 0; index < vector.length; index++) {
    if (!vector.isValid(index)) {
      if (!field.nullable) invalidArgument(`Vector column ${field.name} has a null at row ${output.length}`);
      output.push(null);
      continue;
    }
    const start = vector.valueOffset(index);
    const length = vector.valueOffset(index + 1) - start;
    if (length !== size) {
      invalidArgument(`Vector column ${field.name} row ${output.length} has ${length} coordinates, expected ${size}`);
    }
    const row = new Array<number>(size);
    for (let i = 0; i < size; i++) {
      const value = child.get(start + i);
      if (typeof value !== 'number' || !Number.isFinite(value)) {
        invalidArgument(`Vector column ${field.name} row ${output.length} requires a finite number at coordinate ${i}`);
      }
      row[i] = value;
    }
    output.push(row);
  }
}
