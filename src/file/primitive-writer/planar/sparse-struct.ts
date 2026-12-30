import { LanceError } from '../../../errors.js';
import { concatBytes, encodeProtoBytes } from '../../../protobuf/writer.js';
import { readProtoFields } from '../../../protobuf/wire.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import type { LanceCompressionEncoders } from '../../compression.js';
import { PLANAR_LAYOUT_TYPE } from '../page-layout.js';
import type { LancePrimitiveColumnValue } from '../types.js';
import { makeConstantPage } from '../constant-page.js';
import { makePlanarPackedStructPage } from './packed-struct.js';

export function makePlanarSparsePackedStructLeafPage(
  numRows: bigint,
  structuralLayers: readonly Uint8Array[],
  structuralBuffers: readonly Uint8Array[],
  field: LanceFieldDescriptor,
  schemaFields: readonly LanceFieldDescriptor[],
  rows: readonly LancePrimitiveColumnValue[],
  compressionEncoders?: LanceCompressionEncoders,
): ReturnType<typeof makeConstantPage> {
  let valuePlane: Uint8Array;
  let valueBuffers: readonly Uint8Array[];
  if (rows.length === 0) {
    valuePlane = encodeProtoBytes(4, new Uint8Array(0));
    valueBuffers = [];
  } else {
    const packedPage = makePlanarPackedStructPage(field, schemaFields, rows, compressionEncoders).pages[0];
    if (packedPage === undefined) {
      throw new LanceError('INTERNAL_ERROR', 'Planar Blob descriptor values produced no PackedStruct page');
    }
    const valueField = readProtoFields(packedPage.encoding).find((candidate) => candidate.number === 2);
    if (valueField?.bytes === undefined) {
      throw new LanceError('INTERNAL_ERROR', 'Planar PackedStruct page has no value plane');
    }
    const zipped = readProtoFields(valueField.bytes).find((candidate) => candidate.number === 2)?.bytes;
    if (zipped === undefined || rows.some((row) => row === null)) {
      throw new LanceError('INTERNAL_ERROR', 'Sparse PackedStruct values must contain only materialized rows');
    }
    const sparseZipped = concatBytes(readProtoFields(zipped)
      .filter((candidate) => candidate.number !== 2)
      .map((candidate) => candidate.encoded));
    valuePlane = encodeProtoBytes(2, sparseZipped);
    valueBuffers = packedPage.buffers;
  }
  const sparseStructure = concatBytes(structuralLayers.map((layer) => encodeProtoBytes(1, layer)));
  return {
    numRows,
    priority: 0n,
    typeUrl: PLANAR_LAYOUT_TYPE,
    encoding: concatBytes([
      encodeProtoBytes(1, encodeProtoBytes(2, sparseStructure)),
      encodeProtoBytes(2, valuePlane),
    ]),
    buffers: [...valueBuffers, ...structuralBuffers],
  };
}
