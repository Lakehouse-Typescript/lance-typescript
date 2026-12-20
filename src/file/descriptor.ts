import { LanceError } from '../errors.js';
import { validateLanceDecimalTypesInLogicalType } from './decimal.js';
import {
  asBytes,
  asInteger,
  asString,
  readProtoFields,
  type ProtoField,
} from '../protobuf/wire.js';

export interface LanceFieldDescriptor {
  readonly id: number;
  readonly parentId: number;
  readonly name: string;
  readonly logicalType: string;
  readonly nullable: boolean;
  readonly kind: 'parent' | 'repeated' | 'leaf';
  readonly metadata: ReadonlyMap<string, Uint8Array>;
  readonly legacyEncoding?: number;
  readonly legacyDictionary?: {
    readonly offset: bigint;
    readonly length: bigint;
  };
}

export interface LanceSchemaDescriptor {
  readonly fields: readonly LanceFieldDescriptor[];
  readonly metadata: ReadonlyMap<string, Uint8Array>;
}

export interface LanceFileDescriptor {
  readonly schema: LanceSchemaDescriptor;
  readonly length: bigint;
}

interface EncodedLanceFieldDescriptor {
  readonly fields: readonly ProtoField[];
  readonly name: string;
  readonly metadata: ReadonlyMap<string, Uint8Array>;
}

const encodedFieldDescriptors = new WeakMap<LanceFieldDescriptor, EncodedLanceFieldDescriptor>();

export function getEncodedLanceFieldDescriptorFields(
  field: LanceFieldDescriptor,
): EncodedLanceFieldDescriptor | undefined {
  return encodedFieldDescriptors.get(field);
}

export function copyEncodedLanceFieldDescriptorFields(
  target: LanceFieldDescriptor,
  source: LanceFieldDescriptor,
): void {
  const encodedFields = encodedFieldDescriptors.get(source);
  if (encodedFields !== undefined) encodedFieldDescriptors.set(target, encodedFields);
}

export function validateLanceFieldParentGraph(fields: readonly LanceFieldDescriptor[]): void {
  const fieldsById = new Map(fields.map((field) => [field.id, field]));
  const resolved = new Set<number>();
  for (const field of fields) {
    const path = new Set<number>();
    let current = field;
    while (current.parentId !== -1 && !resolved.has(current.id)) {
      if (path.has(current.id)) {
        throw new LanceError('CORRUPT_FILE', 'Lance schema field parents contain a cycle');
      }
      path.add(current.id);
      const parent = fieldsById.get(current.parentId);
      if (parent === undefined) {
        throw new LanceError('CORRUPT_FILE', `Missing parent field ${current.parentId}`);
      }
      current = parent;
    }
    for (const fieldId of path) resolved.add(fieldId);
  }
}

function signedInt32(value: bigint): number {
  const signed = BigInt.asIntN(32, value);
  const number = Number(signed);
  if (!Number.isInteger(number)) {
    throw new LanceError('CORRUPT_FILE', 'Invalid protobuf int32 value');
  }
  return number;
}

function mapEntry(bytes: Uint8Array): [string, Uint8Array] {
  let key = '';
  let value: Uint8Array<ArrayBufferLike> = new Uint8Array(0);
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) {
      key = asString(field, 'map key');
    } else if (field.number === 2) {
      value = asBytes(field, 'map value');
    }
  }
  return [key, value];
}

function readMetadata(fields: readonly ProtoField[], number: number): Map<string, Uint8Array> {
  const metadata = new Map<string, Uint8Array>();
  for (const field of fields) {
    if (field.number === number) {
      const [key, value] = mapEntry(asBytes(field, 'metadata entry'));
      metadata.set(key, value);
    }
  }
  return metadata;
}

function readLegacyDictionary(bytes: Uint8Array): { offset: bigint; length: bigint } {
  let offset = 0n;
  let length = 0n;
  let hasOffset = false;
  let hasLength = false;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) {
      if (hasOffset) throw new LanceError('CORRUPT_FILE', 'Legacy dictionary offset is repeated');
      hasOffset = true;
      offset = BigInt.asIntN(64, asInteger(field, 'legacy dictionary offset'));
    } else if (field.number === 2) {
      if (hasLength) throw new LanceError('CORRUPT_FILE', 'Legacy dictionary length is repeated');
      hasLength = true;
      length = BigInt.asIntN(64, asInteger(field, 'legacy dictionary length'));
    }
  }
  return { offset, length };
}

function inferredFieldKind(logicalType: string): LanceFieldDescriptor['kind'] {
  if (logicalType === 'struct') return 'parent';
  if (logicalType === 'list' || logicalType === 'large_list' || logicalType === 'map' ||
      logicalType === 'list.struct' || logicalType === 'large_list.struct') return 'repeated';
  return 'leaf';
}

/** Parse a Lance field. The fileSchema option is retained for compatibility. */
export function parseLanceFieldDescriptor(
  bytes: Uint8Array,
  _options: { readonly fileSchema?: boolean } = {},
): LanceFieldDescriptor {
  let id = 0;
  // Protobuf omits the default value when a child belongs to field zero.
  let parentId = 0;
  let name = '';
  let logicalType = '';
  let nullable = false;
  let kindValue = 0;
  let legacyEncoding: number | undefined;
  let legacyDictionary: { offset: bigint; length: bigint } | undefined;
  const fields = readProtoFields(bytes);
  for (const field of fields) {
    if (field.number === 1) {
      kindValue = Number(asInteger(field, 'field kind'));
    } else if (field.number === 2) {
      name = asString(field, 'field name');
    } else if (field.number === 3) {
      id = signedInt32(asInteger(field, 'field id'));
    } else if (field.number === 4) {
      parentId = signedInt32(asInteger(field, 'parent field id'));
    } else if (field.number === 5) {
      logicalType = asString(field, 'logical type');
    } else if (field.number === 6) {
      nullable = asInteger(field, 'nullable') !== 0n;
    } else if (field.number === 7) {
      if (legacyEncoding !== undefined) {
        throw new LanceError('CORRUPT_FILE', 'Legacy field encoding is repeated');
      }
      const value = asInteger(field, 'legacy field encoding');
      if (value > BigInt(Number.MAX_SAFE_INTEGER)) {
        throw new LanceError('CORRUPT_FILE', 'Legacy field encoding is out of range');
      }
      legacyEncoding = Number(value);
    } else if (field.number === 8) {
      if (legacyDictionary !== undefined) {
        throw new LanceError('CORRUPT_FILE', 'Legacy field dictionary is repeated');
      }
      legacyDictionary = readLegacyDictionary(asBytes(field, 'legacy field dictionary'));
    }
  }
  const kinds = ['parent', 'repeated', 'leaf'] as const;
  // Current Lance writers leave the legacy type tag at PARENT (0) for every
  // field. The logical type distinguishes scalar leaves and repeated fields.
  const kind = kindValue === 0
    ? inferredFieldKind(logicalType)
    : kinds[kindValue];
  if (kind === undefined || logicalType.length === 0) {
    throw new LanceError('CORRUPT_FILE', 'Lance field descriptor is incomplete');
  }
  const descriptor: LanceFieldDescriptor = {
    id,
    parentId,
    name,
    logicalType,
    nullable,
    kind,
    metadata: readMetadata(fields, 10),
    ...(legacyEncoding === undefined ? {} : { legacyEncoding }),
    ...(legacyDictionary === undefined ? {} : { legacyDictionary }),
  };
  validateLanceDecimalTypesInLogicalType(descriptor.logicalType);
  encodedFieldDescriptors.set(descriptor, {
    fields,
    name,
    metadata: new Map([...descriptor.metadata].map(([key, value]) => [key, value.slice()])),
  });
  return descriptor;
}

function restoreBlobDescriptorFields(fields: readonly LanceFieldDescriptor[]): LanceFieldDescriptor[] {
  const result = [...fields];
  const expected = [
    ['kind', 'uint8'], ['position', 'uint64'], ['size', 'uint64'], ['blob_id', 'uint32'], ['blob_uri', 'string'],
  ] as const;
  const usedIds = new Set(result.filter((field) => field.id >= 0).map((field) => field.id));
  let nextId = 0;
  for (const root of fields) {
    const blob = root.metadata.get('lance-encoding:blob');
    if (root.kind !== 'parent' || root.logicalType !== 'struct' || blob === undefined ||
        new TextDecoder().decode(blob) !== 'true' || result.some((field) => field.parentId === root.id)) continue;
    const start = result.findIndex((_field, index) => expected.every(([name, logicalType], offset) => {
      const child = result[index + offset];
      return child?.id === -1 && child.parentId === -1 && child.name === name && child.logicalType === logicalType;
    }));
    if (start < 0) throw new LanceError('CORRUPT_FILE', 'Blob descriptor is missing its anonymous children');
    const children = result.splice(start, expected.length).map((child) => {
      while (usedIds.has(nextId)) nextId += 1;
      const id = nextId++;
      usedIds.add(id);
      return { ...child, id, parentId: root.id };
    });
    result.splice(result.indexOf(root) + 1, 0, ...children);
  }
  return result;
}

export function parseLanceSchema(bytes: Uint8Array, options: { readonly fileSchema?: boolean } = {}): LanceSchemaDescriptor {
  const fields = readProtoFields(bytes);
  const schemaFields: LanceFieldDescriptor[] = [];
  for (const field of fields) {
    if (field.number === 1) {
      schemaFields.push(parseLanceFieldDescriptor(asBytes(field, 'schema field')));
    }
  }
  const normalizedFields = options.fileSchema ? restoreBlobDescriptorFields(schemaFields) : schemaFields;
  const ids = new Set<number>();
  for (const field of normalizedFields) {
    if (ids.has(field.id)) {
      throw new LanceError('CORRUPT_FILE', `Duplicate Lance field id ${field.id}`);
    }
    ids.add(field.id);
  }
  for (const field of normalizedFields) {
    if (field.parentId !== -1 && !ids.has(field.parentId)) {
      throw new LanceError('CORRUPT_FILE', `Missing parent field ${field.parentId}`);
    }
  }
  validateLanceFieldParentGraph(normalizedFields);
  return { fields: normalizedFields, metadata: readMetadata(fields, 5) };
}

export function parseLanceFileDescriptor(bytes: Uint8Array): LanceFileDescriptor {
  let schema: LanceSchemaDescriptor | undefined;
  let length = 0n;
  for (const field of readProtoFields(bytes)) {
    if (field.number === 1) {
      schema = parseLanceSchema(asBytes(field, 'file schema'), { fileSchema: true });
    } else if (field.number === 2) {
      length = asInteger(field, 'row count');
    }
  }
  if (schema === undefined) {
    throw new LanceError('CORRUPT_FILE', 'Lance file descriptor has no schema');
  }
  return { schema, length };
}
