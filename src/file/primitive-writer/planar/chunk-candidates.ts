import type { FsstEncoder } from '../../fsst.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import type { LanceCompressionEncoders } from '../../compression.js';
import { isVariableWidthType, primitiveBitWidth } from '../../primitive-reader.js';
import { makeConstantPage } from '../constant-page.js';
import { makePlanarChunkedPrimitivePage } from './chunks.js';
import { planarChunkedGeneralCompressionSettings } from './chunk-settings.js';
import { planarByteStreamSplitShouldUse } from './options.js';

export function makePlanarChunkedPrimitiveCandidates(
  field: LanceFieldDescriptor,
  values: readonly (Uint8Array | null)[],
  packedBits: number | undefined,
  dictionary: { readonly compression: Uint8Array; readonly numItems: number } | undefined,
  sparseStructure: Uint8Array | undefined,
  fsst: FsstEncoder | undefined,
  compressionEncoders: LanceCompressionEncoders | undefined,
): ReturnType<typeof makeConstantPage>[] {
  if (packedBits !== undefined &&
      (field.logicalType === 'bool' || ![8, 16, 32, 64].includes(primitiveBitWidth(field.logicalType)) ||
        packedBits === 0 || packedBits >= primitiveBitWidth(field.logicalType))) {
    return [];
  }
  const candidates = [makePlanarChunkedPrimitivePage(
    field,
    values,
    packedBits,
    dictionary,
    sparseStructure,
    fsst,
  )];
  const generalCompression = planarChunkedGeneralCompressionSettings(field, compressionEncoders);
  if (generalCompression !== undefined) {
    candidates.push(makePlanarChunkedPrimitivePage(
      field,
      values,
      packedBits,
      dictionary,
      sparseStructure,
      fsst,
      generalCompression,
      compressionEncoders,
    ));
  }

  return candidates;
}

export function makePlanarChunkedByteStreamSplitCandidates(
  field: LanceFieldDescriptor,
  values: readonly (Uint8Array | null)[],
  sparseStructure: Uint8Array | undefined,
  compressionEncoders: LanceCompressionEncoders | undefined,
): ReturnType<typeof makeConstantPage>[] {
  if (isVariableWidthType(field.logicalType) || field.logicalType === 'null') return [];
  const widthBits = field.logicalType === 'bool' ? 1 : primitiveBitWidth(field.logicalType);
  if (widthBits !== 16 && widthBits !== 32 && widthBits !== 64) return [];
  if (!planarByteStreamSplitShouldUse(field, values, widthBits)) return [];
  const generalCompression = planarChunkedGeneralCompressionSettings(field, compressionEncoders);
  if (generalCompression === undefined) return [];
  return [makePlanarChunkedPrimitivePage(
    field,
    values,
    undefined,
    undefined,
    sparseStructure,
    undefined,
    generalCompression,
    compressionEncoders,
    true,
  )];
}
