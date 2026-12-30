import { LanceError } from '../../errors.js';
import type { LanceFieldDescriptor, LanceSchemaDescriptor } from '../descriptor.js';
import type { LanceFileVersion } from '../footer.js';
import { isVariableWidthType, primitiveByteWidth } from '../primitive-reader.js';

export function isNullType(logicalType: string): boolean {
  return logicalType === 'null';
}

export function isStructRecord(value: unknown): value is Readonly<Record<string, unknown>> {
  return value !== null && typeof value === 'object' &&
    !Array.isArray(value) && !(value instanceof Uint8Array);
}

export function fixedSizeListType(logicalType: string): { readonly itemType: string; readonly dimension: number } | undefined {
  const match = /^fixed_size_list:(.+):(\d+)$/u.exec(logicalType);
  if (match === null) return undefined;
  const dimension = Number(match[2]);
  if (!Number.isSafeInteger(dimension) || dimension < 1) {
    throw new LanceError('INVALID_ARGUMENT', 'FixedSizeList dimension must be a positive safe integer');
  }
  return { itemType: match[1]!, dimension };
}

export function fixedSizeListShape(logicalType: string): {
  readonly dimensions: readonly number[];
  readonly itemType: string;
} {
  const dimensions: number[] = [];
  let itemType = logicalType;
  while (fixedSizeListType(itemType) !== undefined) {
    const layer = fixedSizeListType(itemType)!;
    dimensions.push(layer.dimension);
    itemType = layer.itemType;
    if (dimensions.length > 64) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList nesting exceeds the supported limit');
    }
  }
  if (dimensions.length === 0) {
    throw new LanceError('INVALID_ARGUMENT', `Field type ${logicalType} is not a FixedSizeList`);
  }
  return { dimensions, itemType };
}

export function assertSparseFixedSizeListField(field: LanceFieldDescriptor, version: LanceFileVersion): void {
  if (version.major !== 2 || version.minor < 2) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Nested FixedSizeList writing is supported from Lance 2.2');
  }
  const itemType = fixedSizeListShape(field.logicalType).itemType;
  if (isVariableWidthType(itemType)) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList Map values require fixed-width primitive items');
  }
  if (!isNullType(itemType)) primitiveByteWidth(itemType);
}

export function assertPrimitiveType(field: LanceFieldDescriptor): void {
  if (!isNullType(field.logicalType) && !isVariableWidthType(field.logicalType)) {
    primitiveByteWidth(field.logicalType);
  }
}

export function bytesEqual(left: Uint8Array, right: Uint8Array): boolean {
  if (left.byteLength !== right.byteLength) return false;
  for (let index = 0; index < left.byteLength; index += 1) {
    if (left[index] !== right[index]) return false;
  }
  return true;
}

const PACKED_STRUCT_METADATA_KEY = 'lance-encoding:packed';
const BLOB_DESCRIPTOR_METADATA_KEY = 'lance-encoding:blob';

export function isBlobDescriptorField(field: LanceFieldDescriptor): boolean {
  return field.kind === 'parent' && field.logicalType === 'struct' &&
    fieldMetadataText(field, BLOB_DESCRIPTOR_METADATA_KEY) === 'true';
}

export function hasPackedStructEncodingMetadata(field: LanceFieldDescriptor): boolean {
  return field.metadata.has(PACKED_STRUCT_METADATA_KEY);
}

export function isPackedStructField(field: LanceFieldDescriptor): boolean {
  return hasPackedStructEncodingMetadata(field) && field.kind === 'parent' &&
    field.logicalType === 'struct' && field.parentId === -1;
}

export function primitivePhysicalColumnFields(
  schema: LanceSchemaDescriptor,
): readonly LanceFieldDescriptor[] {
  const packedRootIds = new Set(schema.fields.filter(isPackedStructField).map((field) => field.id));
  const blobDescriptorIds = new Set(schema.fields.filter(isBlobDescriptorField).map((field) => field.id));
  const fieldsById = new Map(schema.fields.map((field) => [field.id, field]));
  const hasPackedStructAncestor = (field: LanceFieldDescriptor): boolean => {
    let parentId = field.parentId;
    while (parentId !== -1) {
      if (packedRootIds.has(parentId) || blobDescriptorIds.has(parentId)) return true;
      const parent = fieldsById.get(parentId);
      if (parent === undefined) return false;
      parentId = parent.parentId;
    }
    return false;
  };
  return schema.fields.filter((field) => packedRootIds.has(field.id) || blobDescriptorIds.has(field.id) ||
    (field.kind === 'leaf' && !hasPackedStructAncestor(field)));
}

export function fieldPathKey(
  field: LanceFieldDescriptor,
  fields: readonly LanceFieldDescriptor[],
): string {
  const parts: string[] = [];
  let current: LanceFieldDescriptor | undefined = field;
  for (let depth = 0; current !== undefined && depth < 64; depth += 1) {
    const siblings = fields.filter((candidate) => candidate.parentId === current!.parentId);
    const index = siblings.findIndex((candidate) => candidate.id === current!.id);
    if (index < 0) throw new LanceError('CORRUPT_FILE', `Field ${current.id} is missing from its parent schema`);
    parts.push(`${index}:${current.name}`);
    if (current.parentId === -1) return JSON.stringify(parts.reverse());
    current = fields.find((candidate) => candidate.id === current!.parentId);
  }
  throw new LanceError('UNSUPPORTED_FEATURE', 'Field path exceeds the supported depth');
}

export function fieldContainers(
  field: LanceFieldDescriptor,
  fieldsById: ReadonlyMap<number, LanceFieldDescriptor>,
): LanceFieldDescriptor[] {
  const containers: LanceFieldDescriptor[] = [];
  let parentId = field.parentId;
  while (parentId !== -1 && containers.length < 64) {
    const parent = fieldsById.get(parentId);
    if (parent === undefined) {
      throw new LanceError('INVALID_ARGUMENT', `Field ${field.id} has a missing parent`);
    }
    containers.push(parent);
    parentId = parent.parentId;
  }
  if (parentId !== -1) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Field path exceeds the supported depth');
  }
  return containers.reverse();
}

export function fieldMetadataText(field: LanceFieldDescriptor, key: string): string | undefined {
  const encodedValue = field.metadata.get(key);
  if (encodedValue === undefined) return undefined;
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(encodedValue);
  } catch {
    throw new LanceError('INVALID_ARGUMENT', `Field metadata ${key} must be valid UTF-8`);
  }
}
