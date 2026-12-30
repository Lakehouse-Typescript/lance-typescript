import { LanceError } from '../../errors.js';
import type { LanceFileReader } from '../reader.js';
import type { LancePageMetadata } from '../column-metadata.js';
import { asBytes, asInteger, readPackedVarints, readProtoFields } from '../../protobuf/wire.js';
import {
  decodeScalar, decodeVariableValues, isVariableWidthType, primitiveByteWidth,
  variableOffsetBits,
} from './scalar.js';
import type {
  LancePrimitiveLevelItem, LancePrimitiveLevelPage, LancePrimitiveValue, LanceRepDefLayer,
} from './types.js';
import { isListRepDefLayer, maxDefinitionLevel } from './page-layout.js';
import { decodeMiniBlockLevelBuffer, miniBlockLevelCompressionLayout } from './mini-block/levels.js';
import { decodeDictionaryScalar } from './dictionary/general.js';

export function readLevelBuffer(chunk: Uint8Array, offset: number, byteLength: number): Uint16Array {
  if ((byteLength & 1) !== 0 || offset < 0 || offset + byteLength > chunk.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'Mini-block structural buffer has an invalid range');
  }
  const values = new Uint16Array(byteLength / 2);
  const view = new DataView(chunk.buffer, chunk.byteOffset, chunk.byteLength);
  for (let index = 0; index < values.length; index += 1) {
    values[index] = view.getUint16(offset + index * 2, true);
  }
  return values;
}

function decodeConstantScalarValueBuffer(bytes: Uint8Array, logicalType: string): LancePrimitiveValue {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let cursor = 0;
  const readLength = (label: string): number => {
    if (cursor + 4 > bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', `Constant scalar ${label} header is truncated`);
    }
    const length = view.getUint32(cursor, true);
    cursor += 4;
    return length;
  };
  const numBuffers = readLength('buffer count');
  if (numBuffers < 1 || numBuffers > 2) {
    throw new LanceError('CORRUPT_FILE', 'Constant scalar buffer has an invalid Arrow buffer count');
  }
  const lengths = Array.from({ length: numBuffers }, (_, index) => readLength(`buffer ${index} length`));
  const arrowBuffers: Uint8Array[] = [];
  for (const length of lengths) {
    const end = cursor + length;
    if (!Number.isSafeInteger(end) || end > bytes.byteLength) {
      throw new LanceError('CORRUPT_FILE', 'Constant scalar Arrow buffer extends past its value buffer');
    }
    arrowBuffers.push(bytes.subarray(cursor, end));
    cursor = end;
  }
  if (cursor !== bytes.byteLength) {
    throw new LanceError('CORRUPT_FILE', 'Constant scalar value buffer has trailing bytes');
  }

  if (isVariableWidthType(logicalType)) {
    if (numBuffers !== 2) {
      throw new LanceError('CORRUPT_FILE', 'Variable-width constant scalar requires offsets and values buffers');
    }
    const offsetBits = variableOffsetBits(logicalType);
    const offsetWidth = offsetBits / 8;
    const arrowOffsets = arrowBuffers[0]!;
    const valueBytes = arrowBuffers[1]!;
    if (arrowOffsets.byteLength !== offsetWidth * 2) {
      throw new LanceError('CORRUPT_FILE', 'Variable-width constant scalar has an invalid offset buffer');
    }
    const offsetView = new DataView(arrowOffsets.buffer, arrowOffsets.byteOffset, arrowOffsets.byteLength);
    const start = offsetBits === 32
      ? BigInt(offsetView.getInt32(0, true))
      : offsetView.getBigInt64(0, true);
    const end = offsetBits === 32
      ? BigInt(offsetView.getInt32(offsetWidth, true))
      : offsetView.getBigInt64(offsetWidth, true);
    if (start !== 0n || end < start || end !== BigInt(valueBytes.byteLength)) {
      throw new LanceError('CORRUPT_FILE', 'Variable-width constant scalar offsets do not match its values buffer');
    }
    const tableBytes = offsetWidth * 2;
    const combined = new Uint8Array(tableBytes + valueBytes.byteLength);
    const combinedView = new DataView(combined.buffer);
    if (offsetBits === 32) {
      combinedView.setInt32(0, tableBytes, true);
      combinedView.setInt32(offsetWidth, tableBytes + valueBytes.byteLength, true);
    } else {
      combinedView.setBigInt64(0, BigInt(tableBytes), true);
      combinedView.setBigInt64(offsetWidth, BigInt(tableBytes + valueBytes.byteLength), true);
    }
    combined.set(valueBytes, tableBytes);

    const [value] = decodeVariableValues(combined, 1n, logicalType, offsetBits);
    if (value === undefined) {
      throw new LanceError('CORRUPT_FILE', 'Variable-width constant scalar has no value');
    }
    return value;
  }

  if (numBuffers !== 1 || arrowBuffers[0]!.byteLength !== primitiveByteWidth(logicalType)) {
    throw new LanceError('CORRUPT_FILE', 'Fixed-width constant scalar has an invalid value buffer');
  }
  if (logicalType === 'bool') return (arrowBuffers[0]![0]! & 1) !== 0;
  return decodeScalar(arrowBuffers[0]!, 0, logicalType);
}

export async function decodeConstantPageLevels(
  reader: LanceFileReader,
  columnIndex: number,
  pageIndex: number,
  page: LancePageMetadata,
  logicalType: string,
  bytes: Uint8Array,
): Promise<LancePrimitiveLevelPage> {
  const rowCount = reader.materializedPageRowCount(page.numRows, 'Constant page');
  let inlineValue: Uint8Array | undefined;
  let repetitionEncoding: Uint8Array | undefined;
  let definitionEncoding: Uint8Array | undefined;
  let numRepetitionValues = 0n;
  let numDefinitionValues: bigint | undefined;
  const layers: LanceRepDefLayer[] = [];
  for (const field of readProtoFields(bytes)) {
    if (field.number === 5) {
      const encodedLayers = field.wireType === 2
        ? readPackedVarints(asBytes(field, 'constant structural layers'))
        : [asInteger(field, 'constant structural layer')];
      layers.push(...encodedLayers.map((layer) => Number(layer) as LanceRepDefLayer));
    } else if (field.number === 6) inlineValue = asBytes(field, 'constant scalar value');
    else if (field.number === 7) repetitionEncoding = asBytes(field, 'constant repetition encoding');
    else if (field.number === 8) definitionEncoding = asBytes(field, 'constant definition encoding');
    else if (field.number === 9) numRepetitionValues = asInteger(field, 'constant repetition value count');
    else if (field.number === 10) numDefinitionValues = asInteger(field, 'constant definition value count');
  }
  if (layers.some((layer) => layer < 1 || layer > 6)) {
    throw new LanceError('CORRUPT_FILE', 'Constant page has an unknown structural layer');
  }
  let scalarBufferIndex: number | undefined;
  let repetitionBufferIndex: number | undefined;
  let definitionBufferIndex: number | undefined;
  if (inlineValue !== undefined) {
    if (page.buffers.length === 2) {
      repetitionBufferIndex = 0;
      definitionBufferIndex = 1;
    }
    else if (page.buffers.length !== 0) {
      throw new LanceError('CORRUPT_FILE', 'Constant page buffer count does not match its inline value');
    }
  } else if (page.buffers.length === 1) {
    scalarBufferIndex = 0;
  } else if (page.buffers.length === 2) {
    repetitionBufferIndex = 0;
    definitionBufferIndex = 1;
  } else if (page.buffers.length === 3) {
    scalarBufferIndex = 0;
    repetitionBufferIndex = 1;
    definitionBufferIndex = 2;
  } else if (page.buffers.length !== 0) {
    throw new LanceError('CORRUPT_FILE', 'Constant page has an unexpected number of value buffers');
  }
  const pageBuffers = page.buffers.length === 0
    ? []
    : await reader.readPageBuffers(columnIndex, pageIndex);
  const scalar = inlineValue !== undefined
    ? decodeDictionaryScalar(inlineValue, logicalType)
    : scalarBufferIndex === undefined
      ? null
      : decodeConstantScalarValueBuffer(pageBuffers[scalarBufferIndex]!, logicalType);
  const readLevels = async (
    bufferIndex: number | undefined,
    encoding: Uint8Array | undefined,
    declaredCount: bigint | undefined,
    label: string,
  ): Promise<Uint16Array | undefined> => {
    const encoded = bufferIndex === undefined ? undefined : pageBuffers[bufferIndex];
    if (encoded === undefined || encoded.byteLength === 0) {
      if (declaredCount !== undefined && declaredCount !== 0n) {
        throw new LanceError('CORRUPT_FILE', `Constant page is missing its ${label} buffer`);
      }
      return undefined;
    }
    // Uncompressed constant pages omit the counts and store raw u16 levels.
    const count = declaredCount === undefined || declaredCount === 0n
      ? encoding === undefined ? encoded.byteLength / 2 : NaN
      : Number(declaredCount);
    if (!Number.isSafeInteger(count) || count < 1 || count > Number.MAX_SAFE_INTEGER / 2) {
      throw new LanceError('CORRUPT_FILE', `Constant page has an invalid ${label} count`);
    }
    const expectedBytes = count * 2;
    if (expectedBytes > reader.maxDecompressedBufferBytes) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Constant levels exceed the configured decompression limit');
    }
    const decoded = encoding === undefined ? encoded : await decodeMiniBlockLevelBuffer(
      reader, encoded, miniBlockLevelCompressionLayout(encoding, 16), BigInt(count),
    );
    if (decoded.byteLength !== expectedBytes) {
      throw new LanceError('CORRUPT_FILE', `Constant ${label} buffer length does not match its value count`);
    }
    return readLevelBuffer(decoded, 0, decoded.byteLength);
  };
  const repetitions = await readLevels(repetitionBufferIndex, repetitionEncoding, numRepetitionValues, 'repetition');
  const definitions = await readLevels(definitionBufferIndex, definitionEncoding, numDefinitionValues, 'definition');
  const levelCount = repetitions?.length ?? rowCount;
  if (definitions !== undefined && definitions.length !== levelCount) {
    throw new LanceError('CORRUPT_FILE', 'Constant definition and repetition counts do not match');
  }
  const maxRepetition = layers.filter(isListRepDefLayer).length;

  const maxDefinition = maxDefinitionLevel(layers);
  let rows = 0;
  const items = Array.from({ length: levelCount }, (_, index): LancePrimitiveLevelItem => {
    const repetition = repetitions?.[index] ?? maxRepetition;
    const definition = definitions?.[index] ?? 0;
    if (repetition > maxRepetition || (index === 0 && repetition !== maxRepetition)) {
      throw new LanceError('CORRUPT_FILE', 'Constant page has an invalid repetition level');
    }
    if (repetition === maxRepetition) rows += 1;
    if (definition > maxDefinition) {
      throw new LanceError('CORRUPT_FILE', 'Constant definition level exceeds its structural layers');
    }
    const value = definition === 0
      ? scalar
      : layers[0] === 3 && definition === 1 ? null : undefined;
    return { repetitionLevel: repetition, definitionLevel: definition, value };
  });
  if (rows !== rowCount) {
    throw new LanceError('CORRUPT_FILE', 'Constant page levels do not cover its rows');
  }
  return { numRows: page.numRows, layers, items };
}

export function assertNullConstantEncoding(bytes: Uint8Array, label: string): void {
  if (readProtoFields(bytes).some((field) => field.number === 1)) {
    throw new LanceError('UNSUPPORTED_FEATURE', `${label} constant leaves must represent all-null values`);
  }
}

export function decodePlanarConstantScalar(
  bytes: Uint8Array,
  logicalType: string,
  label: string,
): LancePrimitiveValue {
  let scalar: Uint8Array | undefined;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) scalar = asBytes(field, `${label} Constant scalar`);
  }
  if (scalar === undefined) return null;
  if (isVariableWidthType(logicalType) || logicalType === 'null' ||
    scalar.byteLength !== primitiveByteWidth(logicalType) ||
    (logicalType === 'bool' && scalar[0]! > 1)) {
    throw new LanceError('CORRUPT_FILE', `${label} Constant scalar does not match its FixedSizeList leaf type`);
  }
  return decodeScalar(scalar, 0, logicalType);
}
