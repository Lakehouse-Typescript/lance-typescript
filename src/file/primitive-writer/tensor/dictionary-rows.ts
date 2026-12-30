import { LanceError } from '../../../errors.js';
import { concatBytes } from '../../../protobuf/writer.js';
import { primitiveByteWidth, type LancePrimitiveValue } from '../../primitive-reader.js';
import { isNullType } from '../fields.js';
import { encodeScalar } from '../scalar.js';
import { miniBlockDictionaryKey } from '../mini-block/variable-dictionary.js';
import { packPlanarTensorBooleans } from './shape.js';

export interface PlanarFixedSizeListDictionaryRow {
  readonly validity: readonly (readonly boolean[])[];
  readonly validityBuffers: readonly Uint8Array[];
  readonly leafValues: Uint8Array;
  readonly allLeafValuesNull: boolean;
  readonly key: string;
}

export interface PlanarFixedSizeListDictionaryStructure { readonly layers: readonly Uint8Array[]; readonly buffers: readonly Uint8Array[]; readonly materialized: readonly boolean[]; readonly numRows: bigint; }

export function planarFixedSizeListDictionaryRow(
  value: unknown,
  dimensions: readonly number[],
  scalarType: string,
  fieldId: number,
): PlanarFixedSizeListDictionaryRow {
  if (value === null) {
    throw new LanceError('INTERNAL_ERROR', 'Null FixedSizeList rows are represented by sparse structure');
  }
  const validity = dimensions.map(() => [] as boolean[]);
  const scalarBytes = isNullType(scalarType) ? 0 : scalarType === 'bool' ? 1 : primitiveByteWidth(scalarType);
  const zero = new Uint8Array(scalarBytes);
  const leafValues: Uint8Array[] = [];
  let allLeafValuesNull = true;
  const visit = (current: unknown, depth: number): void => {
    if (depth === dimensions.length) {
      if (current === null) {
        leafValues.push(zero);
        return;
      }
      if (isNullType(scalarType)) {
        throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${fieldId} must contain null items`);
      }
      if (current === undefined || (typeof current !== 'string' && typeof current !== 'number' &&
          typeof current !== 'bigint' && typeof current !== 'boolean' && !(current instanceof Uint8Array))) {
        throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${fieldId} must contain primitive values`);
      }
      leafValues.push(encodeScalar(current as LancePrimitiveValue, scalarType));
      allLeafValuesNull = false;
      return;
    }

    const dimension = dimensions[depth]!;
    let children: readonly unknown[];
    if (current === null) {
      children = new Array<null>(dimension).fill(null);
    } else if (Array.isArray(current)) {
      if (current.length !== dimension) {
        throw new LanceError(
          'INVALID_ARGUMENT',
          `FixedSizeList field ${fieldId} rows must contain ${dimension} items at dimension ${depth}`,
        );
      }
      children = current;
    } else {
      throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${fieldId} rows must contain arrays or null`);
    }
    for (const child of children) {
      validity[depth]!.push(child !== null);
      visit(child, depth + 1);
    }
  };
  visit(value, 0);

  const validityBuffers = validity.map((layer) => {
    const bitmap = new Uint8Array(Math.ceil(layer.length / 8));
    for (let index = 0; index < layer.length; index += 1) {
      if (layer[index]) bitmap[Math.floor(index / 8)]! |= 1 << (index % 8);
    }
    return bitmap;
  });
  const encodedLeafValues = concatBytes(leafValues);
  const leafBytes = scalarType === 'bool'
    ? packPlanarTensorBooleans(encodedLeafValues)
    : encodedLeafValues;
  return {
    validity,
    validityBuffers,
    leafValues: leafBytes,
    allLeafValuesNull,
    key: miniBlockDictionaryKey(concatBytes([...validityBuffers, leafBytes])),
  };
}

export function planarFixedSizeListDictionaryCandidateBuffers(
  rows: readonly PlanarFixedSizeListDictionaryRow[],
  hasValidityLayers: readonly boolean[],
  encodeLeaf: (bytes: Uint8Array) => Uint8Array,
): Uint8Array | undefined {
  const frames: Uint8Array[] = [];
  let totalBytes = 0;
  for (const row of rows) {
    const buffers = row.validityBuffers.filter((_, index) => hasValidityLayers[index]);
    const leaf = encodeLeaf(row.leafValues);
    const frame = concatBytes([...buffers, leaf]);
    totalBytes += frame.byteLength;
    if (!Number.isSafeInteger(totalBytes) || totalBytes > 0xffff_ffff) return undefined;
    frames.push(frame);
  }
  return concatBytes(frames);
}
