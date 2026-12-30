import { LanceError } from '../../../errors.js';
import {
  concatBytes, encodePackedUint64, encodeProtoBytes, encodeProtoUint,
} from '../../../protobuf/writer.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import type { LanceCompressionEncoders } from '../../compression.js';
import { isVariableWidthType, primitiveBitWidth } from '../../primitive-reader.js';
import { MIN_FULL_ZIP_GENERAL_COMPRESSION_BYTES, PLANAR_LAYOUT_TYPE } from '../page-layout.js';
import type { LancePrimitiveColumnValue } from '../types.js';
import { fieldMetadataText, fixedSizeListType, isNullType, isStructRecord } from '../fields.js';
import { makeConstantPage } from '../constant-page.js';
import { fullZipRowIndexWidth } from '../full-zip/variable.js';
import { planarZipLevels } from './variable.js';
import {
  PLANAR_GENERAL_COMPRESSION_METADATA_KEY, type PlanarGeneralCompressionSettings,
  planarGeneralCompressionSettings,
} from './options.js';
import { choosePlanarPage, serializedPlanarPageSize } from './page-size.js';
import {
  type PlanarPackedStructFieldWrite, type PlanarPackedStructRowWrite, encodePackedLength,
  packedStructFieldDescriptor,
} from './struct-fields.js';
import { makePlanarPackedStructRows } from './struct-rows.js';
import { encodePlanarSparseValiditySet } from './sparse-structure.js';
import type { LanceColumnWriteInputShape } from '../column-pages.js';

export function makePlanarPackedStructPage(
  root: LanceFieldDescriptor,
  schemaFields: readonly LanceFieldDescriptor[],
  rows: readonly LancePrimitiveColumnValue[],
  compressionEncoders?: LanceCompressionEncoders,
): LanceColumnWriteInputShape {
  if (rows.length === 0) return { pages: [] };

  const rowValidity = rows.map((row, rowIndex) => {
    if (row === null) {
      if (!root.nullable) {
        throw new LanceError('INVALID_ARGUMENT', `Packed Struct field ${root.id} row ${rowIndex} is not nullable`);
      }
      return false;
    }
    if (!isStructRecord(row)) {
      throw new LanceError('INVALID_ARGUMENT', `Packed Struct field ${root.id} row ${rowIndex} must be a Struct`);
    }
    return true;
  });
  const visibleRows = rows.filter((row): row is Exclude<LancePrimitiveColumnValue, null> => row !== null);
  const hasNullRows = rowValidity.some((valid) => !valid);

  const childrenByParent = new Map<number, LanceFieldDescriptor[]>();
  for (const field of schemaFields) {
    if (field.parentId === -1) continue;
    const children = childrenByParent.get(field.parentId) ?? [];
    children.push(field);
    childrenByParent.set(field.parentId, children);
  }
  const fields = childrenByParent.get(root.id) ?? [];
  const generalValuesCache = new Map<string, readonly Uint8Array[]>();
  const makePacked = (
    enableFsst: boolean,
    generalCompressionByField: ReadonlyMap<number, PlanarGeneralCompressionSettings>,
    fixedSizeListCodecByField: ReadonlyMap<number, string> = new Map(),
  ): PlanarPackedStructRowWrite => {
    return makePlanarPackedStructRows(
      root,
      fields,
      visibleRows,
      childrenByParent,
      enableFsst,
      generalCompressionByField,
      fixedSizeListCodecByField,
      compressionEncoders,
      generalValuesCache,
    );
  };
  const emptyGeneralCompression = new Map<number, PlanarGeneralCompressionSettings>();
  const plainPacked = makePacked(false, emptyGeneralCompression);
  const pageRowsBig = BigInt(rows.length);
  const makeCandidate = (
    packed: PlanarPackedStructRowWrite,
    structureKind: 'dense' | 'sparse',
    fixedEncoding = false,
  ): ReturnType<typeof makeConstantPage> => {
    const compression = fixedEncoding
      ? encodeProtoBytes(12, concatBytes([
        encodePackedUint64(1, packed.fields.map((field) => BigInt(field.bits))),
        encodeProtoBytes(2, encodeProtoBytes(1, encodeProtoUint(1, BigInt(packed.fixedBitsPerValue)))),
      ]))
      : encodeProtoBytes(13, concatBytes(packed.fields.map(packedStructFieldDescriptor)));
    const sparse = structureKind === 'sparse';
    const storedRows = sparse ? visibleRows.length : rows.length;
    const storedRowPayloads: Array<Uint8Array | undefined> = sparse
      ? [...packed.rows]
      : (() => {
        let visibleIndex = 0;
        return rows.map((row) => row === null ? undefined : packed.rows[visibleIndex++]!);
      })();
    const definitionBits = !sparse && hasNullRows ? 1 : 0;
    const controlWordBytes = definitionBits === 0 ? 0 : 1;
    const structureBuffers: Uint8Array[] = [];
    let structuralPlane: Uint8Array;
    if (sparse) {
      const validity = encodePlanarSparseValiditySet(rowValidity, true)!;
      structuralPlane = encodeProtoBytes(2, encodeProtoBytes(1, encodeProtoBytes(1, validity.payload)));
      if (validity.buffer !== undefined) structureBuffers.push(validity.buffer);
    } else {
      const denseLayers = encodeProtoUint(1, hasNullRows ? 3n : 1n);
      structuralPlane = encodeProtoBytes(1, denseLayers);
    }
    const levels = planarZipLevels(definitionBits, !sparse);
    let zipped: Uint8Array;
    let buffers: readonly Uint8Array[];

    if (fixedEncoding) {
      const bytesPerRow = packed.fixedBitsPerValue / 8;
      const rowStride = bytesPerRow + controlWordBytes;
      const bufferLength = storedRows * rowStride;
      if (!Number.isSafeInteger(bufferLength) || bufferLength > 0xffff_ffff) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct page exceeds the in-memory writer limit');
      }
      const data = new Uint8Array(bufferLength);
      const view = new DataView(data.buffer);
      for (let row = 0; row < storedRows; row += 1) {
        let offset = row * rowStride;
        const payload = storedRowPayloads[row];
        if (controlWordBytes > 0) {
          view.setUint8(offset, payload === undefined ? 1 : 0);
          offset += controlWordBytes;
        }
        if (payload !== undefined) {
          if (payload.byteLength !== bytesPerRow) {
            throw new LanceError('INTERNAL_ERROR', 'Packed Struct fixed row width does not match its child fields');
          }
          data.set(payload, offset);
        }
      }
      zipped = concatBytes([
        encodeProtoBytes(1, compression),
        ...levels,
        encodeProtoUint(3, BigInt(packed.fixedBitsPerValue)),
        encodeProtoUint(5, BigInt(storedRows)),
        encodeProtoUint(6, BigInt(storedRows)),
      ]);
      buffers = [data];
    } else {
      const offsetBits = packed.fields.some((field) => field.kind === 'variable' && field.bits === 64) ? 64 : 32;
      const rowPrefixBytes = offsetBits / 8;
      const rowLengths = storedRowPayloads.map((row) => row?.byteLength ?? 0);
      const totalLength = storedRowPayloads.reduce((total, row) =>
        total + controlWordBytes + (row === undefined ? 0 : rowPrefixBytes + row.byteLength), 0);
      if (!Number.isSafeInteger(totalLength) || totalLength > 0xffff_ffff) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct variable page exceeds the in-memory writer limit');
      }
      const data = new Uint8Array(totalLength);
      const rowOffsets = new Array<number>(storedRows + 1);
      const view = new DataView(data.buffer);
      let offset = 0;
      rowOffsets[0] = 0;
      for (let row = 0; row < storedRows; row += 1) {
        const encoded = storedRowPayloads[row];
        if (controlWordBytes > 0) {
          view.setUint8(offset, encoded === undefined ? 1 : 0);
          offset += controlWordBytes;
        }
        if (encoded !== undefined) {
          data.set(encodePackedLength(rowLengths[row]!, offsetBits), offset);
          offset += rowPrefixBytes;
          data.set(encoded, offset);
          offset += encoded.byteLength;
        }
        rowOffsets[row + 1] = offset;
      }
      const indexWidth = fullZipRowIndexWidth(totalLength);
      const indexLength = rowOffsets.length * indexWidth;
      if (!Number.isSafeInteger(indexLength) || indexLength > 0xffff_ffff) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct row index exceeds the in-memory writer limit');
      }
      const index = new Uint8Array(indexLength);
      const indexView = new DataView(index.buffer);
      for (let entry = 0; entry < rowOffsets.length; entry += 1) {
        const indexOffset = entry * indexWidth;
        const value = rowOffsets[entry]!;
        if (indexWidth === 1) indexView.setUint8(indexOffset, value);
        else if (indexWidth === 2) indexView.setUint16(indexOffset, value, true);
        else if (indexWidth === 4) indexView.setUint32(indexOffset, value, true);
        else indexView.setBigUint64(indexOffset, BigInt(value), true);
      }
      zipped = concatBytes([
        encodeProtoBytes(1, compression),
        ...levels,
        encodeProtoUint(4, BigInt(offsetBits)),
        encodeProtoUint(5, BigInt(storedRows)),
        encodeProtoUint(6, BigInt(storedRows)),
      ]);
      buffers = [data, index];
    }

    return {
      numRows: pageRowsBig,
      priority: 0n,
      typeUrl: PLANAR_LAYOUT_TYPE,
      encoding: concatBytes([
        encodeProtoBytes(1, structuralPlane),
        encodeProtoBytes(2, encodeProtoBytes(2, zipped)),
      ]),
      buffers: [...buffers, ...structureBuffers],
    };
  };

  const fixedFields = plainPacked.fields.map((packedField): PlanarPackedStructFieldWrite | undefined => {
    const { field } = packedField;
    if (field.kind !== 'leaf' || isVariableWidthType(field.logicalType) ||
        isNullType(field.logicalType) || fixedSizeListType(field.logicalType) !== undefined) {
      return undefined;
    }
    const bits = field.logicalType === 'bool' ? 8 : primitiveBitWidth(field.logicalType);
    return { ...packedField, kind: 'fixed', bits, encoding: encodeProtoBytes(1, encodeProtoUint(1, BigInt(bits))) };
  });
  if (fixedFields.length > 0 && fixedFields.every((field): field is PlanarPackedStructFieldWrite => field !== undefined)) {
    const fixedBitsPerValue = fixedFields.reduce((sum, field) => sum + field.bits, 0);
    const packed: PlanarPackedStructRowWrite = {
      fields: fixedFields,
      rows: visibleRows.map((_, index) => concatBytes(fixedFields.map((field) => field.values[index]!))),
      fixedBitsPerValue,
      hasVariableLengthFields: false,
    };
    let selected = makeCandidate(packed, 'dense', true);
    if (hasNullRows) selected = choosePlanarPage(selected, makeCandidate(packed, 'sparse', true));
    return { pages: [selected] };
  }

  const bestPageFor = (
    generalCompressionByField: ReadonlyMap<number, PlanarGeneralCompressionSettings>,
    fixedSizeListCodecByField: ReadonlyMap<number, string> = new Map(),
  ): ReturnType<typeof makeConstantPage> => {
    let selected = makeCandidate(
      makePacked(false, generalCompressionByField, fixedSizeListCodecByField),
      'dense',
    );
    selected = choosePlanarPage(selected, makeCandidate(
      makePacked(true, generalCompressionByField, fixedSizeListCodecByField),
      'dense',
    ));
    if (hasNullRows) {
      selected = choosePlanarPage(selected, makeCandidate(
        makePacked(false, generalCompressionByField, fixedSizeListCodecByField),
        'sparse',
      ));
      selected = choosePlanarPage(selected, makeCandidate(
        makePacked(true, generalCompressionByField, fixedSizeListCodecByField),
        'sparse',
      ));
    }
    return selected;
  };

  let selected = bestPageFor(emptyGeneralCompression);
  let selectedGeneralCompression = emptyGeneralCompression;
  let selectedFixedSizeListCodecs = new Map<number, string>();
  const packedLeafFields: PlanarPackedStructFieldWrite[] = [];
  const collectPackedLeafFields = (packedFields: readonly PlanarPackedStructFieldWrite[]): void => {
    for (const packedField of packedFields) {
      if (packedField.children !== undefined) collectPackedLeafFields(packedField.children);
      else packedLeafFields.push(packedField);
    }
  };
  collectPackedLeafFields(plainPacked.fields);

  const optimizeFixedSizeListCodecs = (): void => {
    for (const packedField of packedLeafFields) {
      for (const codec of packedField.fixedSizeListCodecs ?? []) {
        if (selectedFixedSizeListCodecs.get(packedField.field.id) === codec) continue;
        const trialCodecs = new Map(selectedFixedSizeListCodecs);
        trialCodecs.set(packedField.field.id, codec);
        const trialPage = bestPageFor(selectedGeneralCompression, trialCodecs);
        if (serializedPlanarPageSize(trialPage) < serializedPlanarPageSize(selected)) {
          selected = trialPage;
          selectedFixedSizeListCodecs = trialCodecs;
        }
      }
    }
  };
  optimizeFixedSizeListCodecs();

  const generalCandidates: Array<{
    readonly field: LanceFieldDescriptor;
    readonly settings: PlanarGeneralCompressionSettings;
  }> = [];
  for (const packedField of packedLeafFields) {
    const explicitCompression = fieldMetadataText(packedField.field, PLANAR_GENERAL_COMPRESSION_METADATA_KEY);
    const configured = planarGeneralCompressionSettings(packedField.field);
    if (configured !== undefined) {
      generalCandidates.push({ field: packedField.field, settings: configured });
      continue;
    }
    if (explicitCompression !== undefined || compressionEncoders === undefined ||
        !packedField.values.some((value) => value.byteLength >= MIN_FULL_ZIP_GENERAL_COMPRESSION_BYTES)) {
      continue;
    }
    if (compressionEncoders.lz4 !== undefined) {
      generalCandidates.push({ field: packedField.field, settings: { scheme: 'lz4' } });
    }
    if (compressionEncoders.zstd !== undefined) {
      generalCandidates.push({ field: packedField.field, settings: { scheme: 'zstd' } });
    }
  }

  for (const candidate of generalCandidates) {
    const trialSettings = new Map(selectedGeneralCompression);
    trialSettings.set(candidate.field.id, candidate.settings);
    const trialPage = bestPageFor(trialSettings, selectedFixedSizeListCodecs);
    if (serializedPlanarPageSize(trialPage) < serializedPlanarPageSize(selected)) {
      selected = trialPage;
      selectedGeneralCompression = trialSettings;
    }

    const standaloneSettings = new Map([[candidate.field.id, candidate.settings]]);
    const standalonePage = bestPageFor(standaloneSettings, selectedFixedSizeListCodecs);
    if (serializedPlanarPageSize(standalonePage) < serializedPlanarPageSize(selected)) {
      selected = standalonePage;
      selectedGeneralCompression = standaloneSettings;
    }
  }
  optimizeFixedSizeListCodecs();
  return { pages: [selected] };
}
