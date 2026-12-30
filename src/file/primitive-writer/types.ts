import type { LanceSchemaDescriptor } from '../descriptor.js';
import type { LanceCompressionEncoders } from '../compression.js';
import type { LanceFileVersion } from '../footer.js';
import type { LancePrimitiveValue } from '../primitive-reader.js';

export interface LancePrimitiveColumnInput {
  readonly fieldId: number;
  readonly values: readonly LancePrimitiveColumnValue[];
  readonly inlineBlobPayloads?: Uint8Array;
  readonly inlineBlobPayloadsByFieldPath?: ReadonlyMap<string, Uint8Array>;
}

export type LancePrimitiveColumnValue =
  | LancePrimitiveValue
  | readonly LancePrimitiveColumnValue[]
  | LancePrimitiveColumnObject;

export interface LancePrimitiveColumnObject {
  readonly [key: string]: LancePrimitiveColumnValue;
}

export interface WritePrimitiveLanceFileInput {
  readonly schema: LanceSchemaDescriptor;
  readonly columns: readonly LancePrimitiveColumnInput[];
  readonly globalBuffers?: readonly Uint8Array[];
  /** Include CRC-32 for every page and column buffer. Enabled for dataset writes. */
  readonly bufferChecksums?: boolean;
  readonly version?: LanceFileVersion;
  readonly compressionEncoders?: LanceCompressionEncoders;
}
