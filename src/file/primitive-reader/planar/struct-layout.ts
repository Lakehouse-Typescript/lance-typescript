import { appendValues } from '../../../append-values.js';
import { LanceError } from '../../../errors.js';
import { asBytes, asInteger, readPackedVarints, readProtoFields } from '../../../protobuf/wire.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import {
  isVariableWidthType, primitiveBitWidth, primitiveByteWidth, variableOffsetBits,
} from '../scalar.js';
import type { LancePackedStructField } from '../types.js';
import { flatCompression } from '../page-layout.js';
import { decodePlanarConstantScalar } from '../constant-page.js';
import {
  type PlanarZippedCompressionLayout, parsePlanarShiftedBitpackingDescriptor,
  parsePlanarZippedCompression,
} from './layout.js';
import {
  planarBitpackingWidths, planarByteStreamSplitWidth, planarEncodingVariant,
} from './encoding.js';
import {
  sparsePlanarLeafLogicalType, validatePlanarFixedSizeListDimensions,
} from './sparse-structure.js';
import type { VariablePackedStructFieldEncoding } from '../full-zip/layout.js';
import { fixedSizeListShape } from '../fixed-size-list-shape.js';

interface PlanarPackedStructEncoding {
  readonly fields: readonly VariablePackedStructFieldEncoding[];
  readonly fixedBitsPerValue: number;
}

function planarPackedStructFixedSizeListRowBytes(
  compression: PlanarZippedCompressionLayout,
  logicalType: string,
  declaredBits: number,
  label: string,
): number {
  let itemCount = 1n;
  let validityBytes = 0n;
  for (const layer of compression.fixedSizeListLayers) {
    itemCount *= BigInt(layer.dimension);
    if (itemCount > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw new LanceError('CORRUPT_FILE', `${label} exceeds the runtime size limit`);
    }
    if (layer.hasValidity) validityBytes += (itemCount + 7n) / 8n;
  }
  const valueBits = logicalType === 'null' ? 0 : logicalType === 'bool' ? 1 : primitiveBitWidth(logicalType);
  const widthBytes = logicalType === 'null' ? 0 : primitiveByteWidth(logicalType);
  const leaf = planarEncodingVariant(compression.leafCompression, `${label} leaf codec`);
  let leafBytes: bigint;

  if (logicalType === 'null' && leaf.number !== 3) {
    throw new LanceError('CORRUPT_FILE', `${label} Null leaves must use Constant encoding`);
  }

  if (compression.axisDelta !== undefined) {
    leafBytes = itemCount * BigInt(widthBytes);
  } else if (leaf.number === 1) {
    let bits: bigint | undefined;
    let hasDataCompression = false;
    for (const field of readProtoFields(leaf.value)) {
      if (field.number === 1) bits = asInteger(field, `${label} Flat width`);
      else if (field.number === 2) hasDataCompression = true;
    }
    const expandedBoolean = logicalType === 'bool' && bits === 8n;
    if ((!expandedBoolean && bits !== BigInt(valueBits)) || hasDataCompression) {
      throw new LanceError('CORRUPT_FILE', `${label} Flat descriptor does not match its leaf type`);
    }
    leafBytes = logicalType === 'bool' && !expandedBoolean
      ? (itemCount + 7n) / 8n
      : itemCount * BigInt(widthBytes);
  } else if (leaf.number === 3) {
    decodePlanarConstantScalar(leaf.value, logicalType, label);
    leafBytes = 0n;
  } else if (leaf.number === 4) {
    const { bits, packedBits, hasBufferCompression } = planarBitpackingWidths(
      leaf.value, `${label} OutOfLineBitpacking`,
    );
    if (bits !== BigInt(valueBits) || packedBits === undefined || packedBits > bits! ||
        hasBufferCompression || ![8, 16, 32, 64, 128].includes(valueBits)) {
      throw new LanceError('CORRUPT_FILE', `${label} OutOfLineBitpacking descriptor is invalid`);
    }
    const fullBlocks = itemCount / 1024n;
    const tailCount = itemCount % 1024n;
    const packedBlockBytes = packedBits * 128n;
    const rawTailBytes = tailCount * BigInt(widthBytes);
    leafBytes = fullBlocks * packedBlockBytes + (rawTailBytes < packedBlockBytes ? rawTailBytes : packedBlockBytes);
  } else if (leaf.number === 5) {
    let bits: bigint | undefined;
    let hasBufferCompression = false;
    for (const field of readProtoFields(leaf.value)) {
      if (field.number === 1) bits = asInteger(field, `${label} InlineBitpacking width`);
      else if (field.number === 2) hasBufferCompression = true;
    }
    const rowBytes = BigInt(declaredBits / 8);
    const encodedLeafBytes = rowBytes - validityBytes;
    const blockCount = (itemCount + 1023n) / 1024n;
    const headerBytes = blockCount * BigInt(widthBytes);
    const payloadBytes = encodedLeafBytes - headerBytes;
    if (bits !== BigInt(valueBits) || hasBufferCompression ||
        ![8, 16, 32, 64, 128].includes(valueBits) || payloadBytes < 0n ||
        payloadBytes % 128n !== 0n || payloadBytes / 128n > blockCount * BigInt(valueBits)) {
      throw new LanceError('CORRUPT_FILE', `${label} InlineBitpacking frame width is invalid`);
    }
    leafBytes = encodedLeafBytes;
  } else if (leaf.number === 8) {
    if (logicalType === 'bool') {
      throw new LanceError('CORRUPT_FILE', `${label} RLE does not support Boolean values`);
    }
    let valuesEncoding: Uint8Array | undefined;
    let runLengthsEncoding: Uint8Array | undefined;
    for (const field of readProtoFields(leaf.value)) {
      if (field.number === 1) valuesEncoding = asBytes(field, `${label} RLE values`);
      else if (field.number === 2) runLengthsEncoding = asBytes(field, `${label} RLE run lengths`);
    }
    if (valuesEncoding === undefined || runLengthsEncoding === undefined) {
      throw new LanceError('CORRUPT_FILE', `${label} RLE descriptor is incomplete`);
    }
    const flatWidth = (encoding: Uint8Array, childLabel: string): number => {
      const variant = planarEncodingVariant(encoding, childLabel);
      let bits: bigint | undefined;
      let hasBufferCompression = false;
      if (variant.number !== 1) {
        throw new LanceError('UNSUPPORTED_FEATURE', `${childLabel} must use Flat encoding`);
      }
      for (const field of readProtoFields(variant.value)) {
        if (field.number === 1) bits = asInteger(field, `${childLabel} width`);
        else if (field.number === 2) hasBufferCompression = true;
      }
      if (bits === undefined || bits === 0n || bits > 256n || hasBufferCompression) {
        throw new LanceError('CORRUPT_FILE', `${childLabel} Flat descriptor is invalid`);
      }
      return Number(bits);
    };
    const valuesBits = flatWidth(valuesEncoding, `${label} RLE values`);
    const runLengthBits = flatWidth(runLengthsEncoding, `${label} RLE run lengths`);
    const leafFrameBytes = BigInt(declaredBits / 8) - validityBytes;
    const runBytes = leafFrameBytes - 8n;
    const bytesPerRun = BigInt(widthBytes + runLengthBits / 8);
    const runCount = bytesPerRun > 0n ? runBytes / bytesPerRun : 0n;
    if (valuesBits !== valueBits || ![8, 16, 32].includes(runLengthBits) ||
        leafFrameBytes < 8n || runBytes <= 0n || runBytes % bytesPerRun !== 0n ||
        runCount < 1n || runCount > itemCount) {
      throw new LanceError('CORRUPT_FILE', `${label} RLE frame width does not match its descriptor`);
    }
    leafBytes = leafFrameBytes;
  } else if (leaf.number === 9) {
    const bits = planarByteStreamSplitWidth(leaf.value, `${label} ByteStreamSplit`);
    if (bits !== BigInt(valueBits) || ![16, 32, 64].includes(valueBits)) {
      throw new LanceError('CORRUPT_FILE', `${label} ByteStreamSplit descriptor is invalid`);
    }
    leafBytes = itemCount * BigInt(widthBytes);
  } else if (leaf.number === 20) {
    if (compression.fixedSizeListLayers.length === 0) {
      throw new LanceError('CORRUPT_FILE', `${label} ShiftedBitpacking requires a FixedSizeList layer`);
    }
    const shifted = parsePlanarShiftedBitpackingDescriptor(leaf.value, logicalType);
    const fullBlocks = itemCount / 1024n;
    const tailCount = itemCount % 1024n;
    leafBytes = fullBlocks * BigInt(shifted.packedBits) * 128n +
      (tailCount * BigInt(shifted.packedBits) + 7n) / 8n;
  } else {
    throw new LanceError('UNSUPPORTED_FEATURE', `${label} leaf codec ${leaf.number} is not supported`);
  }

  const rowBytes = validityBytes + leafBytes;
  if (rowBytes > BigInt(Number.MAX_SAFE_INTEGER) || rowBytes * 8n !== BigInt(declaredBits)) {
    throw new LanceError('CORRUPT_FILE', `${label} width does not match its child codec`);
  }
  return Number(rowBytes);
}

export function parsePlanarPackedStructEncoding(
  bytes: Uint8Array,
  fields: readonly LancePackedStructField[],
  depth = 0,
): PlanarPackedStructEncoding {
  if (depth > 32) {
    throw new LanceError('CORRUPT_FILE', 'Planar VariablePackedStruct is too deeply nested');
  }
  const variant = planarEncodingVariant(bytes, 'Planar PackedStruct value encoding');
  if (variant.number === 12) {
    const widths: bigint[] = [];
    let values: Uint8Array | undefined;
    for (const detail of readProtoFields(variant.value)) {
      if (detail.number === 1) {
        if (detail.wireType === 0) widths.push(asInteger(detail, 'PackedStruct field width'));
        else if (detail.wireType === 2) appendValues(widths, readPackedVarints(asBytes(detail, 'PackedStruct field widths')));
        else throw new LanceError('CORRUPT_FILE', 'PackedStruct field width has an invalid wire type');
      } else if (detail.number === 2) {
        values = asBytes(detail, 'PackedStruct values');
      }
    }
    if (widths.length === 0 || widths.length !== fields.length || values === undefined ||
        widths.some((width) => width === 0n || width > 0xffff_ffffn || width % 8n !== 0n)) {
      throw new LanceError('CORRUPT_FILE', 'PackedStruct fixed field widths are invalid');
    }
    const total = widths.reduce((sum, width) => sum + width, 0n);
    const flat = planarEncodingVariant(values, 'PackedStruct values');
    if (total > 0xffff_ffffn || flat.number !== 1 || flatCompression(flat.value, Number(total)) !== undefined) {
      throw new LanceError('CORRUPT_FILE', 'PackedStruct values must use matching uncompressed Flat encoding');
    }
    const descriptors = fields.map((field, index) => {
      if (field.logicalType === 'struct' || isVariableWidthType(field.logicalType) || field.logicalType === 'null') {
        throw new LanceError('UNSUPPORTED_FEATURE', `Fixed PackedStruct field ${field.name} requires a fixed-width leaf`);
      }
      const shape = field.logicalType.startsWith('fixed_size_list:')
        ? fixedSizeListShape(field.logicalType)
        : undefined;
      const scalarType = shape?.itemType ?? field.logicalType;
      if (scalarType === 'null' || isVariableWidthType(scalarType)) {
        throw new LanceError('UNSUPPORTED_FEATURE', `Fixed PackedStruct field ${field.name} requires fixed-width items`);
      }
      const scalarBits = scalarType === 'bool' && shape === undefined ? 8 : primitiveBitWidth(scalarType);
      const expectedBits = shape === undefined
        ? scalarBits
        : Math.ceil(shape.dimensions.reduce((count, dimension) => count * dimension, 1) * scalarBits / 8) * 8;
      if (!Number.isSafeInteger(expectedBits) || widths[index] !== BigInt(expectedBits)) {
        throw new LanceError('CORRUPT_FILE', `PackedStruct width does not match field ${field.name}`);
      }
      let encoding = encodeProtoBytes(1, encodeProtoUint(1, BigInt(scalarBits)));
      if (shape !== undefined) {
        for (let layer = shape.dimensions.length - 1; layer >= 0; layer -= 1) {
          encoding = encodeProtoBytes(11, concatBytes([
            encodeProtoUint(1, BigInt(shape.dimensions[layer]!)),
            encodeProtoBytes(2, encoding),
          ]));
        }
      }
      return encodeProtoBytes(1, concatBytes([
        encodeProtoBytes(1, encoding),
        encodeProtoUint(2, widths[index]!),
      ]));
    });
    return parsePlanarPackedStructEncoding(encodeProtoBytes(13, concatBytes(descriptors)), fields, depth + 1);
  }
  if (variant.number !== 13) {
    throw new LanceError('CORRUPT_FILE', 'Planar PackedStruct values must use VariablePackedStruct encoding');
  }
  const encodings: VariablePackedStructFieldEncoding[] = [];
  let fixedBitsPerValue = 0;
  for (const field of readProtoFields(variant.value)) {
    if (field.number !== 1) continue;
    let valueEncoding: Uint8Array | undefined;
    let bitsPerValue: bigint | undefined;
    let bitsPerLength: bigint | undefined;
    for (const detail of readProtoFields(asBytes(field, 'Planar VariablePackedStruct field'))) {
      if (detail.number === 1) valueEncoding = asBytes(detail, 'Planar packed field value encoding');
      else if (detail.number === 2) bitsPerValue = asInteger(detail, 'Planar packed field value width');
      else if (detail.number === 3) bitsPerLength = asInteger(detail, 'Planar packed field length width');
    }
    if (valueEncoding === undefined || (bitsPerValue === undefined) === (bitsPerLength === undefined)) {
      throw new LanceError('CORRUPT_FILE', 'Planar VariablePackedStruct field layout is incomplete');
    }
    const bits = bitsPerValue ?? bitsPerLength!;
    if (bits > 0xffff_ffffn || bits % 8n !== 0n ||
        (bitsPerLength !== undefined && bits !== 32n && bits !== 64n)) {
      throw new LanceError('CORRUPT_FILE', 'Planar VariablePackedStruct field width is invalid');
    }
    if (bitsPerValue !== undefined) {
      fixedBitsPerValue += Number(bits);
      if (!Number.isSafeInteger(fixedBitsPerValue) || fixedBitsPerValue > 0xffff_ffff) {
        throw new LanceError('CORRUPT_FILE', 'Planar VariablePackedStruct row width exceeds uint32');
      }
    }
    encodings.push({
      kind: bitsPerValue === undefined ? 'variable' : 'fixed',
      bits: Number(bits),
      valueEncoding,
    });
  }
  if (encodings.length === 0 || encodings.length !== fields.length) {
    throw new LanceError('CORRUPT_FILE', 'Planar VariablePackedStruct field count does not match the schema');
  }
  for (let index = 0; index < fields.length; index += 1) {
    const field = fields[index]!;
    const encoding = encodings[index]!;
    const valueVariant = planarEncodingVariant(encoding.valueEncoding, 'Planar packed field value encoding');
    if (field.logicalType === 'struct') {
      if (field.children === undefined || field.children.length === 0 || valueVariant.number !== 13) {
        throw new LanceError('UNSUPPORTED_FEATURE', `Nested PackedStruct field ${field.name} requires child fields and VariablePackedStruct encoding`);
      }
      const nested = parsePlanarPackedStructEncoding(encoding.valueEncoding, field.children, depth + 1);
      if (encoding.kind === 'fixed') {
        if (nested.fields.some((child) => child.kind === 'variable') ||
            encoding.bits !== nested.fixedBitsPerValue) {
          throw new LanceError('CORRUPT_FILE', `Nested PackedStruct fixed width does not match field ${field.name}`);
        }
      } else if (encoding.bits !== 32 && encoding.bits !== 64) {
        throw new LanceError('CORRUPT_FILE', `Nested PackedStruct variable width does not match field ${field.name}`);
      }
      encodings[index] = { ...encoding, children: nested.fields };
      continue;
    }
    if (field.logicalType.startsWith('fixed_size_list:')) {
      const scalarType = sparsePlanarLeafLogicalType(field.logicalType);
      if (isVariableWidthType(scalarType)) {
        throw new LanceError('UNSUPPORTED_FEATURE', `PackedStruct FixedSizeList field ${field.name} requires fixed-width primitive items`);
      }
      const compression = parsePlanarZippedCompression(
        encoding.valueEncoding,
        `PackedStruct FixedSizeList field ${field.name}`,
        scalarType,
      );
      validatePlanarFixedSizeListDimensions(field.logicalType, [], compression.fixedSizeListLayers);
      if (encoding.kind === 'fixed') {
        if (compression.generalCompressions.length > 0) {
          throw new LanceError('CORRUPT_FILE', `Fixed PackedStruct FixedSizeList field ${field.name} cannot use General compression`);
        }
        planarPackedStructFixedSizeListRowBytes(
          compression,
          scalarType,
          encoding.bits,
          `PackedStruct FixedSizeList field ${field.name}`,
        );
      } else if ((encoding.bits !== 32 && encoding.bits !== 64) ||
          !(planarEncodingVariant(encoding.valueEncoding, `PackedStruct FixedSizeList field ${field.name}`).number === 11 &&
            compression.generalCompressions.length === 0 &&
            planarEncodingVariant(compression.leafCompression, `PackedStruct FixedSizeList field ${field.name} leaf`).number === 8) &&
          !(planarEncodingVariant(encoding.valueEncoding, `PackedStruct FixedSizeList field ${field.name}`).number === 10 &&
            compression.generalCompressions.length > 0)) {
        throw new LanceError('CORRUPT_FILE', `Variable PackedStruct FixedSizeList field ${field.name} has an unsupported value codec`);
      }
      encodings[index] = encoding;
      continue;
    }
    if (encoding.kind === 'fixed') {
      if (encoding.bits === 0) {
        if (valueVariant.number !== 3) {
          throw new LanceError('CORRUPT_FILE', `Zero-width PackedStruct field ${field.name} must use Constant`);
        }
      } else if (isVariableWidthType(field.logicalType)) {
        if (valueVariant.number !== 2) {
          throw new LanceError('UNSUPPORTED_FEATURE', `Fixed-length PackedStruct field ${field.name} must use Variable(Range)`);
        }
      } else {
        const expectedBits = field.logicalType === 'bool' ? 8 : primitiveBitWidth(field.logicalType);
        if (encoding.bits !== expectedBits || valueVariant.number !== 1) {
          throw new LanceError('CORRUPT_FILE', `PackedStruct width or codec does not match field ${field.name}`);
        }
      }
    } else {
      if (isVariableWidthType(field.logicalType) && encoding.bits !== variableOffsetBits(field.logicalType)) {
        throw new LanceError('CORRUPT_FILE', `PackedStruct length width does not match field ${field.name}`);
      }
      if (!isVariableWidthType(field.logicalType) && valueVariant.number !== 10) {
        throw new LanceError('UNSUPPORTED_FEATURE', `Variable PackedStruct field ${field.name} requires a General encoding`);
      }
    }
  }
  return { fields: encodings, fixedBitsPerValue };
}
