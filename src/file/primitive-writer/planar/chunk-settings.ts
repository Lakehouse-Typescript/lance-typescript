import { LanceError } from '../../../errors.js';
import type { LanceFieldDescriptor } from '../../descriptor.js';
import type { LanceCompressionEncoders } from '../../compression.js';
import { type PlanarGeneralCompressionSettings, planarGeneralCompressionSettings } from './options.js';

export function planarChunkedGeneralCompressionSettings(
  field: LanceFieldDescriptor,
  compressionEncoders: LanceCompressionEncoders | undefined,
): PlanarGeneralCompressionSettings | undefined {
  const settings = planarGeneralCompressionSettings(field);
  if (settings === undefined) return undefined;
  const encoder = settings.scheme === 'lz4' ? compressionEncoders?.lz4 : compressionEncoders?.zstd;
  if (encoder === undefined) {
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      `Writing ${settings.scheme} Planar Chunked values requires a compression encoder`,
    );
  }
  return settings;
}
