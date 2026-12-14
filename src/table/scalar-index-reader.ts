import { LanceError } from '../errors.js';
import { LanceFileReader } from '../file/reader.js';
import type { LanceCompressionCodecs } from '../file/compression.js';
import type { LanceFieldDescriptor } from '../file/descriptor.js';
import type { LancePrimitiveValue } from '../file/primitive-reader.js';
import type { RandomAccessFile } from '../io/random-access-file.js';
import { LanceV1FileReader } from '../file/v1-reader.js';
import type { LanceManifestDataFile } from './manifest.js';

export interface LanceScalarIndexColumnOptions {
  readonly compressionCodecs?: LanceCompressionCodecs;
  readonly enableUnstableFileVersion23?: boolean;
  readonly signal?: AbortSignal;
}

export type LanceScalarIndexColumnMapping =
  | { readonly kind: 'v1' }
  | { readonly kind: 'v2'; readonly columnIndex: number };

export type LanceScalarIndexColumnReader =
  | {
      readonly kind: 'v1';
      readonly values: AsyncIterable<LancePrimitiveValue>;
    }
  | {
      readonly kind: 'v2';
      readonly reader: LanceFileReader;
      readonly storedField: LanceFieldDescriptor;
      readonly columnIndex: number;
      readonly values: AsyncIterable<LancePrimitiveValue>;
    };

export function getLanceScalarIndexColumnMapping(
  dataFile: LanceManifestDataFile,
  fieldId: number,
): LanceScalarIndexColumnMapping | undefined {
  const fieldIndex = dataFile.fieldIds.indexOf(fieldId);
  if (fieldIndex < 0) {
    throw new LanceError('CORRUPT_FILE', `Field ${fieldId} has no data-file mapping`);
  }
  const isV1DataFile = dataFile.fileMajorVersion === 0 && dataFile.fileMinorVersion < 3;
  if (isV1DataFile) {
    return { kind: 'v1' };
  }
  const isV2DataFile = dataFile.fileMajorVersion === 2 ||
    (dataFile.fileMajorVersion === 0 && dataFile.fileMinorVersion === 3);
  if (!isV2DataFile) {
    const version = `${dataFile.fileMajorVersion}.${dataFile.fileMinorVersion}`;
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      `Scalar index creation does not support Lance ${version} data files`,
    );
  }
  const columnIndex = dataFile.columnIndices[fieldIndex];
  if (columnIndex === undefined || columnIndex < 0) return undefined;
  return { kind: 'v2', columnIndex };
}

export async function openLanceScalarIndexColumnReader(
  file: RandomAccessFile,
  dataFile: LanceManifestDataFile,
  mapping: LanceScalarIndexColumnMapping,
  schemaFields: readonly LanceFieldDescriptor[],
  field: LanceFieldDescriptor,
  options: LanceScalarIndexColumnOptions,
): Promise<LanceScalarIndexColumnReader> {
  if (mapping.kind === 'v1') {
    const reader = await LanceV1FileReader.open(
      file,
      schemaFields,
      dataFile.fieldIds,
      options.signal === undefined ? {} : { signal: options.signal },
    );
    const storedField = reader.schemaFields.find((candidate) => candidate.id === field.id);
    if (storedField === undefined || storedField.kind !== 'leaf' || storedField.parentId !== -1 ||
        storedField.logicalType !== field.logicalType) {
      throw new LanceError('CORRUPT_FILE', `Field ${field.id} does not match its stored Lance data column`);
    }
    return { kind: 'v1', values: reader.streamPrimitiveColumn(field.id) };
  }

  const reader = await LanceFileReader.open(file, {
    ...(options.signal === undefined ? {} : { signal: options.signal }),
    ...(options.compressionCodecs === undefined ? {} : { compressionCodecs: options.compressionCodecs }),
    ...(options.enableUnstableFileVersion23 ? { enableUnstableFileVersion23: true } : {}),
  });
  const storedField = reader.schema.fields.find((candidate) => candidate.id === field.id);
  if (storedField === undefined || storedField.kind !== 'leaf' || storedField.parentId !== -1 ||
      storedField.logicalType !== field.logicalType) {
    throw new LanceError('CORRUPT_FILE', `Field ${field.id} does not match its stored Lance data column`);
  }
  return {
    kind: 'v2',
    reader,
    storedField,
    columnIndex: mapping.columnIndex,
    values: reader.streamPrimitiveColumn(mapping.columnIndex, field.logicalType),
  };
}
