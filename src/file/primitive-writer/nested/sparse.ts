import { LanceError } from '../../../errors.js';
import { createFsstEncoder } from '../../fsst.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../../protobuf/writer.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import type { LanceCompressionEncoders } from '../../compression.js';
import { fixedSizeListItemNullability } from '../../fixed-size-list.js';
import {
  isVariableWidthType, primitiveBitWidth, type LancePrimitiveValue,
} from '../../primitive-reader.js';
import { MAX_NESTED_REPEATED_FIELD_DEPTH } from '../../../structure-limits.js';
import { MAX_PLANAR_SPARSE_DOMAIN_SIZE, PLANAR_LAYOUT_TYPE } from '../page-layout.js';
import type { LancePrimitiveColumnValue } from '../types.js';
import {
  bytesEqual, fixedSizeListType, isBlobDescriptorField, isNullType, isStructRecord,
} from '../fields.js';
import { encodeScalar, encodeVariableScalar, integerValue } from '../scalar.js';
import { makeConstantPage } from '../constant-page.js';
import { miniBlockDictionaryKey } from '../mini-block/variable-dictionary.js';
import { normalizeStableFixedSizeListValues } from '../fixed-size-list.js';
import {
  makePlanarVariableBuffers, planarVariableZippedDescriptor, planarVariableZippedValuePlane,
} from '../planar/variable.js';
import {
  planarChunkedValueBuffer, planarChunkedValuePlane, planarIndexedValuePlane,
} from '../planar/value-plane.js';
import { planarChunkedPackedBitWidth } from '../planar/bitpacking.js';
import { makePlanarChunkedPcodecPage, makePlanarChunkedPrimitivePage } from '../planar/chunks.js';
import { planarChunkedGeneralCompressionSettings } from '../planar/chunk-settings.js';
import {
  makePlanarChunkedByteStreamSplitCandidates, makePlanarChunkedPrimitiveCandidates,
} from '../planar/chunk-candidates.js';
import { makePlanarChunkedRleCandidates } from '../planar/rle.js';
import {
  lanceDictionaryCardinalityLimit, lanceDictionarySettings, planarAlpShouldScan,
  planarDictionaryMeetsSizeRatio, planarGeneralCompressionCandidates,
  planarGeneralCompressionSettings, planarPcodecSettings,
} from '../planar/options.js';
import { makePlanarChunkedAlpValueBuffers } from '../planar/alp-pages.js';
import { makePlanarChunkedIntegerBitpackingPage } from '../planar/integer.js';
import { makePlanarChunkedDictionaryPage } from '../planar/dictionary.js';
import { choosePlanarPage } from '../planar/page-size.js';
import {
  assertPlanarSparseWriterDomain, encodePlanarSparseSequence, encodePlanarSparseValiditySet,
} from '../planar/sparse-structure.js';
import { encodePlanarFixedSizeListCompression } from '../tensor/shape.js';
import { planarGeneralCompressionEncoding } from '../tensor/compression.js';
import { planarFixedSizeListDictionaryRow } from '../tensor/dictionary-rows.js';
import { makePlanarSparsePackedStructLeafPage } from '../planar/sparse-struct.js';
import type { PlanarDenseZippedListEvent } from './zipped.js';
import { makePlanarDenseChunkedFixedSizeListNestedPage } from './fixed-size-list.js';

export function makePlanarSparseStructuredPage(
  rows: readonly LancePrimitiveColumnValue[],
  listFields: readonly LanceFieldDescriptor[],
  leafField: LanceFieldDescriptor,
  leadingValidityLayers: readonly (readonly boolean[])[] = [],
  trailingValidityLayers: readonly (readonly boolean[])[] = [],
  compressionEncoders?: LanceCompressionEncoders,
  structuralPath?: readonly LanceFieldDescriptor[],
  packedStructSchemaFields?: readonly LanceFieldDescriptor[],
  inlineBlobOffset?: bigint,
): ReturnType<typeof makeConstantPage> {
  const pathListCount = structuralPath?.filter((field) => field.kind === 'repeated').length ?? listFields.length;
  if (pathListCount > MAX_NESTED_REPEATED_FIELD_DEPTH) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse List writing exceeds the supported nesting depth');
  }
  let scalarType = leafField.logicalType;
  const fixedSizeListDimensions: number[] = [];
  while (fixedSizeListType(scalarType) !== undefined) {
    const fixedSizeList = fixedSizeListType(scalarType)!;
    fixedSizeListDimensions.push(fixedSizeList.dimension);
    scalarType = fixedSizeList.itemType;
  }
  const fixedSizeListItemValidities = fixedSizeListItemNullability(
    leafField.logicalType,
    leafField.metadata,
    'INVALID_ARGUMENT',
  );
  let fixedSizeProduct = 1n;
  for (const dimension of fixedSizeListDimensions) {
    fixedSizeProduct *= BigInt(dimension);
    if (fixedSizeProduct > 0xffff_ffff_ffff_ffffn) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse FixedSizeList dimensions exceed the uint64 page limit');
    }
  }
  const pageRowCount = BigInt(rows.length) * fixedSizeProduct;
  if (pageRowCount > 0xffff_ffff_ffff_ffffn) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse page row count exceeds the uint64 page limit');
  }

  let domainValues: unknown[] = [...rows];
  assertPlanarSparseWriterDomain(domainValues.length, 'outer');
  let materialized = new Array<boolean>(domainValues.length).fill(true);
  const structuralLayers: Uint8Array[] = [];
  const structuralBuffers: Uint8Array[] = [];

  if (structuralPath !== undefined) {
    for (let index = 0; index < structuralPath.length; index += 1) {
      const container = structuralPath[index]!;
      if (container.kind === 'parent' && container.logicalType === 'struct') {
        assertPlanarSparseWriterDomain(domainValues.length, 'Struct parent');
        const valid = new Array<boolean>(domainValues.length);
        const childValues: unknown[] = new Array(domainValues.length);
        const childMaterialized = new Array<boolean>(domainValues.length);
        const child = structuralPath[index + 1] ?? leafField;
        for (let parent = 0; parent < domainValues.length; parent += 1) {
          const value = domainValues[parent];
          if (!materialized[parent]) {
            valid[parent] = true;
            childValues[parent] = undefined;
            childMaterialized[parent] = false;
            continue;
          }
          if (value === null) {
            if (!container.nullable) {
              throw new LanceError('INVALID_ARGUMENT', `Struct field ${container.id} is not nullable`);
            }
            valid[parent] = false;
            childValues[parent] = undefined;
            childMaterialized[parent] = false;
            continue;
          }
          const previous = structuralPath[index - 1];
          const mapEntryTuple = previous?.kind === 'repeated' && previous.logicalType === 'map' &&
            previous.id === container.parentId && Array.isArray(value);
          if (!mapEntryTuple && !isStructRecord(value)) {
            throw new LanceError('INVALID_ARGUMENT', `Struct field ${container.id} values must be objects or null`);
          }
          if (mapEntryTuple) {
            const pair = value as readonly unknown[];
            const pairIndex = child.name === 'key' ? 0 : child.name === 'value' ? 1 : -1;
            if (pair.length !== 2 || pairIndex < 0) {
              throw new LanceError('INVALID_ARGUMENT', `Map field ${previous!.id} entries must contain key and value`);
            }
            childValues[parent] = pair[pairIndex];
          } else {
            const record = value as Readonly<Record<string, unknown>>;
            if (!Object.prototype.hasOwnProperty.call(record, child.name) || record[child.name] === undefined) {
              throw new LanceError('INVALID_ARGUMENT', `Struct field ${container.id} is missing child ${child.name}`);
            }
            childValues[parent] = record[child.name];
          }
          valid[parent] = true;
          childMaterialized[parent] = true;
        }
        const validity = encodePlanarSparseValiditySet(valid, true)!;
        structuralLayers.push(encodeProtoBytes(1, validity.payload));
        if (validity.buffer !== undefined) structuralBuffers.push(validity.buffer);
        domainValues = childValues;
        materialized = childMaterialized;
        continue;
      }
      if (container.kind !== 'repeated' ||
          (container.logicalType !== 'list' && container.logicalType !== 'large_list' &&
            container.logicalType !== 'map')) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse interleaved paths require Struct, List, and Map containers');
      }
      assertPlanarSparseWriterDomain(domainValues.length, 'List parent');
      const positions: number[] = [];
      const counts: number[] = [];
      const valid = new Array<boolean>(domainValues.length);
      const childValues: unknown[] = [];
      const childMaterialized: boolean[] = [];
      for (let parent = 0; parent < domainValues.length; parent += 1) {
        const listValue = domainValues[parent];
        if (!materialized[parent]) {
          valid[parent] = true;
          continue;
        }
        if (listValue === null) {
          if (!container.nullable) {
            throw new LanceError('INVALID_ARGUMENT', `List field ${container.id} is not nullable`);
          }
          valid[parent] = false;
          continue;
        }
        if (!Array.isArray(listValue)) {
          throw new LanceError('INVALID_ARGUMENT', `List field ${container.id} values must be arrays or null`);
        }
        valid[parent] = true;
        if (listValue.length === 0) continue;
        if (childValues.length + listValue.length > MAX_PLANAR_SPARSE_DOMAIN_SIZE) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse List child domain is too large for this runtime');
        }
        positions.push(parent);
        counts.push(listValue.length);
        for (const child of listValue) {
          childValues.push(child);
          childMaterialized.push(materialized[parent]!);
        }
      }

      const positionSequence = encodePlanarSparseSequence(positions);
      const countSequence = encodePlanarSparseSequence(counts);
      const validity = encodePlanarSparseValiditySet(valid, true);
      const listPayload = concatBytes([
        encodeProtoUint(1, BigInt(childValues.length)),
        encodeProtoBytes(2, positionSequence.encoding),
        encodeProtoUint(3, BigInt(positions.length)),
        encodeProtoBytes(4, countSequence.encoding),
        ...(validity === undefined ? [] : [encodeProtoBytes(5, validity.payload)]),
      ]);
      structuralLayers.push(encodeProtoBytes(2, listPayload));
      if (positionSequence.buffer !== undefined) structuralBuffers.push(positionSequence.buffer);
      if (countSequence.buffer !== undefined) structuralBuffers.push(countSequence.buffer);
      if (validity?.buffer !== undefined) structuralBuffers.push(validity.buffer);
      domainValues = childValues;
      materialized = childMaterialized;
      const next = structuralPath[index + 1];
      if (container.logicalType === 'map' && !(next?.kind === 'parent' && next.parentId === container.id)) {
        // Map entries are a non-nullable Struct in Arrow, even when the
        // projected path starts directly at the key or value.
        const entries = encodePlanarSparseValiditySet(new Array<boolean>(childValues.length).fill(true), true)!;
        structuralLayers.push(encodeProtoBytes(1, entries.payload));
      }
    }
  } else {
    for (const valid of leadingValidityLayers) {
      if (valid.length !== domainValues.length) {
        throw new LanceError('INTERNAL_ERROR', 'Sparse Struct validity layers do not match their row domain');
      }
      const validity = encodePlanarSparseValiditySet(valid, true)!;
      structuralLayers.push(encodeProtoBytes(1, validity.payload));
      if (validity.buffer !== undefined) structuralBuffers.push(validity.buffer);
      materialized = materialized.map((wasMaterialized, row) => wasMaterialized && valid[row]!);
    }

    for (const listField of listFields) {
      assertPlanarSparseWriterDomain(domainValues.length, 'List parent');
      const positions: number[] = [];
      const counts: number[] = [];
      const valid = new Array<boolean>(domainValues.length);
      const childValues: unknown[] = [];
      const childMaterialized: boolean[] = [];
      for (let parent = 0; parent < domainValues.length; parent += 1) {
        const listValue = domainValues[parent];
        if (!materialized[parent]) {
          valid[parent] = true;
          continue;
        }
        if (listValue === null) {
          if (!listField.nullable) {
            throw new LanceError('INVALID_ARGUMENT', `List field ${listField.id} is not nullable`);
          }
          valid[parent] = false;
          continue;
        }
        if (!Array.isArray(listValue)) {
          throw new LanceError('INVALID_ARGUMENT', `List field ${listField.id} values must be arrays or null`);
        }
        valid[parent] = true;
        if (listValue.length === 0) continue;
        if (childValues.length + listValue.length > MAX_PLANAR_SPARSE_DOMAIN_SIZE) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse List child domain is too large for this runtime');
        }
        positions.push(parent);
        counts.push(listValue.length);
        for (const child of listValue) {
          childValues.push(child);
          childMaterialized.push(materialized[parent]!);
        }
      }

      const positionSequence = encodePlanarSparseSequence(positions);
      const countSequence = encodePlanarSparseSequence(counts);
      const validity = encodePlanarSparseValiditySet(valid, true);
      const listPayload = concatBytes([
        encodeProtoUint(1, BigInt(childValues.length)),
        encodeProtoBytes(2, positionSequence.encoding),
        encodeProtoUint(3, BigInt(positions.length)),
        encodeProtoBytes(4, countSequence.encoding),
        ...(validity === undefined ? [] : [encodeProtoBytes(5, validity.payload)]),
      ]);
      structuralLayers.push(encodeProtoBytes(2, listPayload));
      if (positionSequence.buffer !== undefined) structuralBuffers.push(positionSequence.buffer);
      if (countSequence.buffer !== undefined) structuralBuffers.push(countSequence.buffer);
      if (validity?.buffer !== undefined) structuralBuffers.push(validity.buffer);
      domainValues = childValues;
      materialized = childMaterialized;
    }

    for (const valid of trailingValidityLayers) {
      if (valid.length !== domainValues.length) {
        throw new LanceError('INTERNAL_ERROR', 'Sparse trailing validity layers do not match their row domain');
      }
      const validity = encodePlanarSparseValiditySet(valid, true)!;
      structuralLayers.push(encodeProtoBytes(1, validity.payload));
      if (validity.buffer !== undefined) structuralBuffers.push(validity.buffer);
      materialized = materialized.map((wasMaterialized, row) => wasMaterialized && valid[row]!);
    }
  }

  if (fixedSizeListDimensions.length > 0 && isNullType(scalarType)) {
    const valid = domainValues.map((value, index) => {
      if (!materialized[index]) return true;
      if (value === null && !leafField.nullable) {
        throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${leafField.id} is not nullable`);
      }
      return value !== null;
    });
    const visible = domainValues.flatMap((value, index) =>
      materialized[index] && value !== null ? [value] : []);
    normalizeStableFixedSizeListValues(
      visible as LancePrimitiveColumnValue[], leafField, fixedSizeListDimensions, scalarType,
    );
    const tensors = visible.map((value) =>
      planarFixedSizeListDictionaryRow(value, fixedSizeListDimensions, scalarType, leafField.id));
    const validity = encodePlanarSparseValiditySet(valid, true)!;
    structuralLayers.push(encodeProtoBytes(1, validity.payload));
    if (validity.buffer !== undefined) structuralBuffers.push(validity.buffer);
    const structure = encodeProtoBytes(2, concatBytes(structuralLayers.map((layer) => encodeProtoBytes(1, layer))));
    if (tensors.length === 0) {
      return {
        numRows: BigInt(rows.length), priority: 0n, typeUrl: PLANAR_LAYOUT_TYPE,
        encoding: concatBytes([encodeProtoBytes(1, structure), encodeProtoBytes(2, encodeProtoBytes(4, new Uint8Array(0)))]),
        buffers: structuralBuffers,
      };
    }
    const hasValidity = fixedSizeListDimensions.map((_, layer) =>
      tensors.some((tensor) => tensor.validity[layer]!.some((item) => !item)));
    const frames = tensors.map((tensor) => concatBytes(tensor.validityBuffers.filter((_, layer) => hasValidity[layer])));
    const frameBytes = frames[0]!.byteLength;
    if (frameBytes === 0 || frameBytes * 8 > 0xffff_ffff) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Null FixedSizeList frame exceeds the Zipped width');
    }
    const zipped = concatBytes([
      encodeProtoBytes(1, encodePlanarFixedSizeListCompression(
        fixedSizeListDimensions, 0, encodeProtoBytes(3, new Uint8Array(0)), hasValidity,
      )),
      encodeProtoUint(3, BigInt(frameBytes * 8)),
      encodeProtoUint(5, BigInt(tensors.length)),
      encodeProtoUint(6, BigInt(tensors.length)),
    ]);
    return {
      numRows: BigInt(rows.length), priority: 0n, typeUrl: PLANAR_LAYOUT_TYPE,
      encoding: concatBytes([encodeProtoBytes(1, structure), encodeProtoBytes(2, encodeProtoBytes(2, zipped))]),
      buffers: [concatBytes(frames), ...structuralBuffers],
    };
  }

  const fixedSizeListStructureStart = structuralLayers.length;
  const fixedSizeListBufferStart = structuralBuffers.length;
  const fixedSizeListDictionaryRows = fixedSizeListDimensions.length === 0
    ? undefined
    : domainValues.slice();
  const fixedSizeListDictionaryMaterialized = materialized.slice();

  for (let dimensionIndex = 0; dimensionIndex < fixedSizeListDimensions.length; dimensionIndex += 1) {
    const dimension = fixedSizeListDimensions[dimensionIndex]!;
    assertPlanarSparseWriterDomain(domainValues.length, 'FixedSizeList parent');
    const childDomainBig = BigInt(domainValues.length) * BigInt(dimension);
    if (childDomainBig > BigInt(MAX_PLANAR_SPARSE_DOMAIN_SIZE)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse FixedSizeList child domain is too large for this runtime');
    }
    const childDomainSize = Number(childDomainBig);
    const valid = new Array<boolean>(domainValues.length);
    const childValues = new Array<unknown>(childDomainSize);
    const childMaterialized = new Array<boolean>(childDomainSize);
    for (let parent = 0; parent < domainValues.length; parent += 1) {
      const listValue = domainValues[parent];
      if (!materialized[parent]) {
        valid[parent] = true;
      } else if (listValue === null) {
        const nullable = dimensionIndex === 0
          ? leafField.nullable
          : fixedSizeListItemValidities[dimensionIndex - 1] ?? true;
        if (!nullable) {
          throw new LanceError('INVALID_ARGUMENT', `FixedSizeList field ${leafField.id} is not nullable`);
        }
        valid[parent] = false;
      } else if (!Array.isArray(listValue) || listValue.length !== dimension) {
        throw new LanceError(
          'INVALID_ARGUMENT',
          `FixedSizeList field ${leafField.id} rows must contain ${dimension} items or null`,
        );
      } else {
        valid[parent] = true;
      }
      const children = Array.isArray(listValue) ? listValue : undefined;
      const start = parent * dimension;
      for (let child = 0; child < dimension; child += 1) {
        const childPosition = start + child;
        childValues[childPosition] = children === undefined ? null : children[child];
        childMaterialized[childPosition] = materialized[parent]! && valid[parent]!;
      }
    }
    const validity = encodePlanarSparseValiditySet(valid, true);
    const fixedSizeListPayload = concatBytes([
      encodeProtoUint(1, BigInt(dimension)),
      ...(validity === undefined ? [] : [encodeProtoBytes(2, validity.payload)]),
    ]);
    structuralLayers.push(encodeProtoBytes(3, fixedSizeListPayload));
    if (validity?.buffer !== undefined) structuralBuffers.push(validity.buffer);
    domainValues = childValues;
    materialized = childMaterialized;
  }

  assertPlanarSparseWriterDomain(domainValues.length, 'terminal');
  if (isBlobDescriptorField(leafField)) {
    if (packedStructSchemaFields === undefined) {
      throw new LanceError('INTERNAL_ERROR', 'Planar Blob descriptor writing requires its schema fields');
    }
    const descriptors: LancePrimitiveColumnValue[] = [];
    const leafValidity = new Array<boolean>(domainValues.length).fill(true);
    let hasMaterializedNull = false;
    for (let index = 0; index < domainValues.length; index += 1) {
      const value = domainValues[index];
      if (!materialized[index]) continue;
      if (value === null) {
        if (!leafField.nullable) {
          throw new LanceError('INVALID_ARGUMENT', `Blob field ${leafField.id} is not nullable`);
        }
        leafValidity[index] = false;
        hasMaterializedNull = true;
        continue;
      }
      if (!isStructRecord(value)) {
        throw new LanceError('INVALID_ARGUMENT', `Blob field ${leafField.id} values must be descriptor objects or null`);
      }
      let descriptor = value as LancePrimitiveColumnValue;
      if (inlineBlobOffset !== undefined) {
        const kind = integerValue(value.kind as LancePrimitiveValue, 'Blob descriptor kind');
        if (kind === 0n) {
          const position = integerValue(value.position as LancePrimitiveValue, 'Inline Blob position');
          descriptor = { ...value, position: position + inlineBlobOffset } as LancePrimitiveColumnValue;
        }
      }
      descriptors.push(descriptor);
    }
    if (hasMaterializedNull) {
      const validity = encodePlanarSparseValiditySet(leafValidity)!;
      structuralLayers.push(encodeProtoBytes(1, validity.payload));
      if (validity.buffer !== undefined) structuralBuffers.push(validity.buffer);
    }
    return makePlanarSparsePackedStructLeafPage(
      pageRowCount,
      structuralLayers,
      structuralBuffers,
      leafField,
      packedStructSchemaFields,
      descriptors,
      compressionEncoders,
    );
  }
  const encodedValues: (Uint8Array | null)[] = new Array(domainValues.length);
  const leafValidity = new Array<boolean>(domainValues.length).fill(true);
  let hasMaterializedNull = false;
  for (let index = 0; index < domainValues.length; index += 1) {
    const value = domainValues[index];
    if (!materialized[index]) {
      encodedValues[index] = null;
      continue;
    }
    if (value === null) {
      const nullable = fixedSizeListDimensions.length === 0
        ? leafField.nullable
        : fixedSizeListItemValidities.at(-1) ?? true;
      if (!nullable) {
        throw new LanceError('INVALID_ARGUMENT', `List child field ${leafField.id} is not nullable`);
      }
      encodedValues[index] = null;
      leafValidity[index] = false;
      hasMaterializedNull = true;
      continue;
    }
    if (value === undefined || (typeof value !== 'string' && typeof value !== 'number' &&
        typeof value !== 'bigint' && typeof value !== 'boolean' && !(value instanceof Uint8Array))) {
      throw new LanceError('INVALID_ARGUMENT', `Sparse leaf field ${leafField.id} must contain primitive values`);
    }
    encodedValues[index] = isVariableWidthType(scalarType)
      ? encodeVariableScalar(value as LancePrimitiveValue, scalarType)
      : encodeScalar(value as LancePrimitiveValue, scalarType);
  }
  // Every primitive in an explicit structural path has a validity layer,
  // including non-nullable fields with all-valid values.
  const includeLeafValidity = structuralPath !== undefined &&
    fixedSizeListDimensions.length === 0;
  if (hasMaterializedNull || includeLeafValidity) {
    const validity = encodePlanarSparseValiditySet(leafValidity, includeLeafValidity)!;
    structuralLayers.push(encodeProtoBytes(1, validity.payload));
    if (validity.buffer !== undefined) structuralBuffers.push(validity.buffer);
  }

  const materializedValues = encodedValues.filter((value): value is Uint8Array => value !== null);
  let valuePlane: Uint8Array;
  let valueBuffers: readonly Uint8Array[];
  if (materializedValues.length === 0) {
    valuePlane = encodeProtoBytes(4, new Uint8Array(0));
    valueBuffers = [];
  } else if (isVariableWidthType(scalarType)) {
    valuePlane = planarVariableZippedValuePlane(materializedValues.length, scalarType);
    valueBuffers = makePlanarVariableBuffers(materializedValues, scalarType, 0);
  } else {
    const bitsPerValue = scalarType === 'bool' ? 8 : primitiveBitWidth(scalarType);
    if (!Number.isSafeInteger(bitsPerValue) || bitsPerValue <= 0 ||
        bitsPerValue > 0xffff_ffff || bitsPerValue % 8 !== 0) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse zipped primitive width must be byte-aligned and fit uint32');
    }
    const valuesEqual = materializedValues.every((value) => bytesEqual(value, materializedValues[0]!));
    if (valuesEqual && materializedValues[0]!.byteLength <= 32) {
      valuePlane = encodeProtoBytes(3, encodeProtoBytes(1, materializedValues[0]!));
      valueBuffers = [];
    } else {
      const flat = encodeProtoUint(1, BigInt(bitsPerValue));
      const zipped = concatBytes([
        encodeProtoBytes(1, encodeProtoBytes(1, flat)),
        encodeProtoUint(3, BigInt(bitsPerValue)),
        encodeProtoUint(5, BigInt(materializedValues.length)),
        encodeProtoUint(6, BigInt(materializedValues.length)),
      ]);
      const byteLength = materializedValues.length * (bitsPerValue / 8);
      if (!Number.isSafeInteger(byteLength) || byteLength > 0xffff_ffff) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse zipped values exceed the in-memory writer limit');
      }
      valuePlane = encodeProtoBytes(2, zipped);
      valueBuffers = [concatBytes(materializedValues)];
    }
  }

  const sparseStructure = concatBytes(structuralLayers.map((layer) => encodeProtoBytes(1, layer)));
  const structuralPlane = encodeProtoBytes(2, sparseStructure);
  const makePage = (
    candidateValuePlane: Uint8Array,
    candidateValueBuffers: readonly Uint8Array[],
  ): ReturnType<typeof makeConstantPage> => ({
    numRows: pageRowCount,
    priority: 0n,
    typeUrl: PLANAR_LAYOUT_TYPE,
    encoding: concatBytes([
      encodeProtoBytes(1, structuralPlane),
      encodeProtoBytes(2, candidateValuePlane),
    ]),
    buffers: [...candidateValueBuffers, ...structuralBuffers],
  });
  const rawPage = makePage(valuePlane, valueBuffers);
  if (fixedSizeListDictionaryRows !== undefined &&
      !isNullType(scalarType) && !isVariableWidthType(scalarType)) {
    const validRows = fixedSizeListDictionaryRows.map((value, index) =>
      fixedSizeListDictionaryMaterialized[index] === true && value !== null);
    const tensors = fixedSizeListDictionaryRows.flatMap((value, index) =>
      fixedSizeListDictionaryMaterialized[index] && value !== null
        ? [planarFixedSizeListDictionaryRow(value, fixedSizeListDimensions, scalarType, leafField.id)]
        : []);
    const childValidity = fixedSizeListDimensions.map((_, index) =>
      tensors.some((tensor) => tensor.validity[index]!.some((valid) => !valid)));
    const frames = tensors.map((tensor) => concatBytes([
      ...tensor.validityBuffers.filter((_, index) => childValidity[index]),
      tensor.leafValues,
    ]));
    const scalarBits = scalarType === 'bool' ? 1 : primitiveBitWidth(scalarType);
    const frameBytes = frames[0]?.byteLength ?? Math.ceil(Number(fixedSizeProduct) * scalarBits / 8);
    if (!Number.isSafeInteger(frameBytes) || frameBytes <= 0 || frameBytes * 8 > 0xffff_ffff ||
        frames.some((frame) => frame.byteLength !== frameBytes)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Nested FixedSizeList frames exceed the Zipped width');
    }
    const validity = encodePlanarSparseValiditySet(validRows, true)!;
    const layers = [
      ...structuralLayers.slice(0, fixedSizeListStructureStart),
      encodeProtoBytes(1, validity.payload),
    ];
    const sparseStructure = concatBytes(layers.map((layer) => encodeProtoBytes(1, layer)));
    const structure = encodeProtoBytes(2, sparseStructure);
    if (tensors.length === 0) {
      return {
        numRows: BigInt(rows.length), priority: 0n, typeUrl: PLANAR_LAYOUT_TYPE,
        encoding: concatBytes([encodeProtoBytes(1, structure), encodeProtoBytes(2, encodeProtoBytes(4, new Uint8Array(0)))]),
        buffers: structuralBuffers.slice(0, fixedSizeListBufferStart),
      };
    }
    if (scalarType === 'bool') {
      let tensorIndex = 0;
      const events: PlanarDenseZippedListEvent[] = validRows.map((valid) => ({
        kind: 'leaf', repetitionLevel: 0, definitionLevel: 0, visible: true, valid,
        ...(valid ? { fixedSizeListRow: tensors[tensorIndex++]! } : {}),
      }));
      const chunked = makePlanarDenseChunkedFixedSizeListNestedPage(
        rows.length, [], [events], leafField, scalarType, fixedSizeListDimensions, undefined,
        { structure, buffers: [
          ...structuralBuffers.slice(0, fixedSizeListBufferStart),
          ...(validity.buffer === undefined ? [] : [validity.buffer]),
        ] },
      );
      if (chunked === undefined) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Boolean FixedSizeList exceeds the Chunked page limits');
      }
      return chunked;
    }
    const zipped = concatBytes([
      encodeProtoBytes(1, encodePlanarFixedSizeListCompression(fixedSizeListDimensions, scalarBits, undefined, childValidity)),
      encodeProtoUint(3, BigInt(frameBytes * 8)),
      encodeProtoUint(5, BigInt(tensors.length)),
      encodeProtoUint(6, BigInt(tensors.length)),
    ]);
    const tensorPage = {
      numRows: BigInt(rows.length),
      priority: 0n,
      typeUrl: PLANAR_LAYOUT_TYPE,
      encoding: concatBytes([encodeProtoBytes(1, structure), encodeProtoBytes(2, encodeProtoBytes(2, zipped))]),
      buffers: [
        concatBytes(frames),
        ...structuralBuffers.slice(0, fixedSizeListBufferStart),
        ...(validity.buffer === undefined ? [] : [validity.buffer]),
      ],
    };
    const pcodec = fixedSizeListStructureStart > 0 ? planarPcodecSettings(leafField, scalarType) : undefined;
    if (pcodec === undefined || childValidity.some(Boolean)) return tensorPage;
    let tensorIndex = 0;
    const emptyTensor = new Uint8Array(frameBytes);
    const pcodecRows = validRows.map((valid) => valid ? tensors[tensorIndex++]!.leafValues : emptyTensor);
    const candidate = makePlanarChunkedPcodecPage(
      leafField,
      pcodecRows,
      scalarType,
      pcodec.width,
      pcodec.compressionLevel,
      fixedSizeListDimensions,
      sparseStructure,
    );
    return candidate === undefined ? tensorPage : choosePlanarPage(tensorPage, {
      ...candidate,
      numRows: BigInt(rows.length),
      buffers: [...candidate.buffers, ...structuralBuffers.slice(0, fixedSizeListBufferStart),
        ...(validity.buffer === undefined ? [] : [validity.buffer])],
    });
  }
  let page = rawPage;

  if (isVariableWidthType(scalarType) && materializedValues.length > 0) {
    const fsst = createFsstEncoder(materializedValues);
    if (fsst !== undefined) {
      page = choosePlanarPage(page, makePage(
        planarVariableZippedValuePlane(materializedValues.length, scalarType, 0, fsst),
        makePlanarVariableBuffers(materializedValues, scalarType, 0, fsst),
      ));
    }
    for (const generalCompression of planarGeneralCompressionCandidates(
      leafField,
      materializedValues,
      compressionEncoders,
    )) {
      const chunked = makePlanarChunkedPrimitivePage(
        { ...leafField, logicalType: scalarType },
        encodedValues.map((value) => value ?? new Uint8Array(0)),
        undefined,
        undefined,
        sparseStructure,
        undefined,
        generalCompression,
        compressionEncoders,
      );
      const compressedChunked = {
        ...chunked,
        numRows: pageRowCount,
        buffers: [...chunked.buffers, ...structuralBuffers],
      };
      if (planarGeneralCompressionSettings(leafField) !== undefined) return compressedChunked;
      page = choosePlanarPage(page, compressedChunked);
      page = choosePlanarPage(page, makePage(
        planarVariableZippedValuePlane(
          materializedValues.length,
          scalarType,
          0,
          undefined,
          generalCompression,
        ),
        makePlanarVariableBuffers(
          materializedValues,
          scalarType,
          0,
          undefined,
          generalCompression,
          compressionEncoders,
        ),
      ));
    }
  }

  if (materializedValues.length > 0 && !isVariableWidthType(scalarType)) {
    const widthBits = scalarType === 'bool' ? 1 : primitiveBitWidth(scalarType);
    if (Number.isSafeInteger(widthBits) && widthBits > 0 && (widthBits === 1 || widthBits % 8 === 0)) {
      const zeroValue = new Uint8Array(widthBits === 1 ? 1 : widthBits / 8);
      const chunkedValues = encodedValues.map((value) => value ?? zeroValue);
      const chunkedField: LanceFieldDescriptor = { ...leafField, logicalType: scalarType };
      const considerCandidate = (candidate: ReturnType<typeof makeConstantPage> | undefined): void => {
        if (candidate === undefined) return;
        page = choosePlanarPage(page, {
          ...candidate,
          numRows: pageRowCount,
          buffers: [...candidate.buffers, ...structuralBuffers],
        });
      };
      const pcodec = planarPcodecSettings(leafField, scalarType);
      if (pcodec !== undefined) {
        considerCandidate(makePlanarChunkedPcodecPage(
          chunkedField,
          chunkedValues,
          scalarType,
          pcodec.width,
          pcodec.compressionLevel,
          [],
          sparseStructure,
        ));
        return page;
      }

      for (const candidate of makePlanarChunkedPrimitiveCandidates(
        chunkedField,
        chunkedValues,
        undefined,
        undefined,
        sparseStructure,
        undefined,
        compressionEncoders,
      )) {
        considerCandidate(candidate);
      }
      for (const candidate of makePlanarChunkedByteStreamSplitCandidates(
        chunkedField,
        chunkedValues,
        sparseStructure,
        compressionEncoders,
      )) {
        considerCandidate(candidate);
      }
      const packedBits = planarChunkedPackedBitWidth(chunkedValues, widthBits);
      if (packedBits !== undefined) {
        for (const candidate of makePlanarChunkedPrimitiveCandidates(
          chunkedField,
          chunkedValues,
          packedBits,
          undefined,
          sparseStructure,
          undefined,
          compressionEncoders,
        )) {
          considerCandidate(candidate);
        }
      }
      for (const candidate of makePlanarChunkedRleCandidates(
        chunkedField,
        chunkedValues,
        sparseStructure,
        undefined,
        compressionEncoders,
      )) {
        considerCandidate(candidate);
      }
      considerCandidate(makePlanarChunkedIntegerBitpackingPage(
        chunkedField,
        chunkedValues,
        sparseStructure,
      ));
      considerCandidate(makePlanarChunkedDictionaryPage(
        chunkedField,
        chunkedValues,
        sparseStructure,
        compressionEncoders,
      ));
    }
  }

  if (isVariableWidthType(scalarType) && materializedValues.length > 1) {
    const dictionarySettings = lanceDictionarySettings(leafField);
    const maxDictionaryItems = lanceDictionaryCardinalityLimit(materializedValues.length, dictionarySettings);
    if (materializedValues.length >= dictionarySettings.minimumValues && maxDictionaryItems > 0) {
      const dictionaryValues: Uint8Array[] = [];
      const dictionaryIndices = new Map<string, number>();
      const indices = new Array<number>(encodedValues.length).fill(0);
      let exceedsMaxCardinality = false;
      let bestDictionaryPage: ReturnType<typeof makeConstantPage> | undefined;
      const rawDictionaryReference = makePage(
        planarVariableZippedValuePlane(materializedValues.length, scalarType),
        makePlanarVariableBuffers(materializedValues, scalarType, 0),
      );
      for (let position = 0; position < encodedValues.length; position += 1) {
        const value = encodedValues[position]!;
        if (value === null) continue;
        const key = miniBlockDictionaryKey(value);
        let index = dictionaryIndices.get(key);
        if (index === undefined) {
          if (dictionaryValues.length >= maxDictionaryItems) {
            exceedsMaxCardinality = true;
            break;
          }
          index = dictionaryValues.length;
          dictionaryIndices.set(key, index);
          dictionaryValues.push(value);
        }
        indices[position] = index;
      }

      if (!exceedsMaxCardinality && dictionaryValues.length > 0 &&
          dictionaryValues.length < materializedValues.length) {
        const indicesByteLength = encodedValues.length * 4;
        if (!Number.isSafeInteger(indicesByteLength) || indicesByteLength > 0xffff_ffff) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Sparse Indexed values exceed the in-memory writer limit');
        }
        let indicesEncoding: Uint8Array;
        let indicesBuffer: Uint8Array;
        if (dictionaryValues.length === 1) {
          indicesEncoding = encodeProtoBytes(3, encodeProtoBytes(1, new Uint8Array(4)));
          indicesBuffer = new Uint8Array(0);
        } else {
          indicesEncoding = encodeProtoBytes(1, encodeProtoUint(1, 32n));
          indicesBuffer = new Uint8Array(indicesByteLength);
          const indexView = new DataView(indicesBuffer.buffer);
          for (let position = 0; position < indices.length; position += 1) {
            indexView.setUint32(position * 4, indices[position]!, true);
          }
        }
        const itemsEncoding = planarVariableZippedDescriptor(dictionaryValues.length, scalarType);
        const indexedValuePlane = planarIndexedValuePlane(indicesEncoding, itemsEncoding);
        const indexedBuffers = [
          indicesBuffer,
          ...makePlanarVariableBuffers(dictionaryValues, scalarType, 0),
        ];
        bestDictionaryPage = makePage(indexedValuePlane, indexedBuffers);
        const fsst = createFsstEncoder(dictionaryValues);
        if (fsst !== undefined) {
          const fsstItems = planarVariableZippedDescriptor(dictionaryValues.length, scalarType, 0, fsst);
          bestDictionaryPage = choosePlanarPage(bestDictionaryPage, makePage(
            planarIndexedValuePlane(indicesEncoding, fsstItems),
            [indicesBuffer, ...makePlanarVariableBuffers(dictionaryValues, scalarType, 0, fsst)],
          ));
        }
        for (const generalCompression of planarGeneralCompressionCandidates(
          leafField,
          dictionaryValues,
          compressionEncoders,
        )) {
          const generalItems = planarVariableZippedDescriptor(
            dictionaryValues.length,
            scalarType,
            0,
            undefined,
            generalCompression,
          );
          bestDictionaryPage = choosePlanarPage(bestDictionaryPage, makePage(
            planarIndexedValuePlane(indicesEncoding, generalItems),
            [
              indicesBuffer,
              ...makePlanarVariableBuffers(
                dictionaryValues,
                scalarType,
                0,
                undefined,
                generalCompression,
                compressionEncoders,
              ),
            ],
          ));
        }
      }
      if (bestDictionaryPage !== undefined &&
          planarDictionaryMeetsSizeRatio(bestDictionaryPage, rawDictionaryReference, dictionarySettings.sizeRatio)) {
        page = choosePlanarPage(page, bestDictionaryPage);
      }
    }
  }

  if (materializedValues.length > 0 && (scalarType === 'float' || scalarType === 'double')) {
    const valueBits = scalarType === 'float' ? 32 : 64;
    const rawValues = planarChunkedValueBuffer(encodedValues, scalarType);
    if (planarAlpShouldScan(leafField, rawValues, valueBits)) {
      const valueCompression = encodeProtoBytes(17, encodeProtoUint(1, BigInt(valueBits)));
      const valuePlane = planarChunkedValuePlane(valueCompression, 0, false, undefined, 4, false, false);
      const valueBuffers = makePlanarChunkedAlpValueBuffers(
        scalarType,
        encodedValues,
        valueBits,
        false,
      );
      page = choosePlanarPage(page, makePage(valuePlane, valueBuffers));
      const generalCompression = planarChunkedGeneralCompressionSettings(leafField, compressionEncoders);
      if (generalCompression !== undefined) {
        const generalValueCompression = planarGeneralCompressionEncoding(
          generalCompression.scheme,
          valueCompression,
        );
        const generalValuePlane = planarChunkedValuePlane(generalValueCompression, 0, false, undefined, 4, false, false);
        const generalValueBuffers = makePlanarChunkedAlpValueBuffers(
          scalarType,
          encodedValues,
          valueBits,
          false,
          generalCompression,
          compressionEncoders,
        );
        page = choosePlanarPage(page, makePage(generalValuePlane, generalValueBuffers));
      }
    }
  }

  return page;
}
