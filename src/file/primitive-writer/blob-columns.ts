import { LanceError } from '../../errors.js';
import type { LanceFieldDescriptor } from '../descriptor.js';
import type { LanceCompressionEncoders } from '../compression.js';
import type { LanceFileVersion } from '../footer.js';
import type { LancePrimitiveValue } from '../primitive-reader.js';
import type { LancePrimitiveColumnValue } from './types.js';
import { isStructRecord } from './fields.js';
import { extractListStructLeaf } from './list-struct.js';
import type { WritableListBlob, WritableStructList } from './schema-types.js';
import { integerValue } from './scalar.js';
import { makeConstantPage } from './constant-page.js';
import { makeListBlobFullZipPage } from './full-zip/blob-list.js';
import { makePlanarSparseStructuredPage } from './nested/sparse.js';
import type { LanceColumnWriteInputShape } from './column-pages.js';

export function rebaseInlineBlobListValue(
  value: LancePrimitiveColumnValue,
  listFields: readonly LanceFieldDescriptor[],
  offset: bigint,
  listIndex = 0,
): LancePrimitiveColumnValue {
  if (value === null) return null;
  if (!Array.isArray(value)) {
    throw new LanceError('INVALID_ARGUMENT', `List field ${listFields[listIndex]!.id} values must be arrays or null`);
  }
  return value.map((item) => {
    if (listIndex + 1 < listFields.length) {
      return rebaseInlineBlobListValue(item as LancePrimitiveColumnValue, listFields, offset, listIndex + 1);
    }
    if (item === null) return null;
    if (!isStructRecord(item)) {
      throw new LanceError('INVALID_ARGUMENT', 'Blob list items must be descriptor objects or null');
    }
    const kind = integerValue(item.kind as LancePrimitiveValue, 'Blob descriptor kind');
    if (kind !== 0n) return item as LancePrimitiveColumnValue;
    const position = integerValue(item.position as LancePrimitiveValue, 'Inline Blob position');
    return { ...item, position: position + offset } as LancePrimitiveColumnValue;
  }) as LancePrimitiveColumnValue;
}

export function makeListBlobColumnPages(
  values: readonly LancePrimitiveColumnValue[],
  blob: WritableListBlob,
  schemaFields: readonly LanceFieldDescriptor[],
  version: LanceFileVersion,
  compressionEncoders?: LanceCompressionEncoders,
  inlinePayloads?: Uint8Array,
): LanceColumnWriteInputShape {
  const makePages = (offset?: bigint): ReturnType<typeof makeConstantPage>[] => values.map((value) => {
    if (version.major === 2 && version.minor === 3) {
      return makePlanarSparseStructuredPage(
        [value],
        [],
        blob.field,
        [],
        [],
        compressionEncoders,
        [...blob.listFields, ...blob.structFields.slice().reverse()],
        schemaFields,
        offset,
      );
    }
    const extracted = extractListStructLeaf(value, blob.listFields, blob.structFields, blob.field);
    const projected = offset === undefined
      ? extracted.value
      : rebaseInlineBlobListValue(extracted.value, blob.listFields, offset);
    return makeListBlobFullZipPage(
      projected,
      blob.listFields,
      blob.field,
      schemaFields,
      {
        structFields: blob.structFields,
        structValidityLayers: extracted.validityLayers,
      },
    );
  });
  if (inlinePayloads === undefined) return { pages: makePages() };
  return {
    pages: [],
    buffers: [inlinePayloads],
    pagesFromBuffers: (buffers) => {
      const range = buffers[0];
      if (range === undefined) {
        throw new LanceError('INTERNAL_ERROR', 'Inline Blob payload buffer has no file range');
      }
      return makePages(range.offset);
    },
  };
}

export function makeStructListBlobPage(
  rootValue: LancePrimitiveColumnValue,
  path: WritableStructList,
  schemaFields: readonly LanceFieldDescriptor[],
  inlineOffset?: bigint,
): ReturnType<typeof makeConstantPage> {
  const outerToInner = [...path.ancestors].reverse();
  const outerValidity = new Array<boolean | undefined>(path.ancestors.length);
  let current: unknown = rootValue;
  let hiddenByAncestor = false;
  for (let index = 0; index < outerToInner.length; index += 1) {
    const ancestor = outerToInner[index]!;
    const layerIndex = path.ancestors.findIndex((candidate) => candidate.id === ancestor.id);
    if (hiddenByAncestor) continue;
    if (current === null) {
      if (!ancestor.nullable) {
        throw new LanceError('INVALID_ARGUMENT', `Struct field ${ancestor.id} is not nullable`);
      }
      outerValidity[layerIndex] = false;
      hiddenByAncestor = true;
      continue;
    }
    if (!isStructRecord(current)) {
      throw new LanceError('INVALID_ARGUMENT', `Struct field ${ancestor.id} values containing Lists must be objects or null`);
    }
    outerValidity[layerIndex] = true;
    if (index + 1 < outerToInner.length) {
      const child = outerToInner[index + 1]!;
      if (!Object.prototype.hasOwnProperty.call(current, child.name)) {
        throw new LanceError('INVALID_ARGUMENT', `Struct field ${ancestor.id} is missing child ${child.name}`);
      }
      current = current[child.name];
    }
  }

  let listValue: LancePrimitiveColumnValue = null;
  if (!hiddenByAncestor) {
    if (!isStructRecord(current)) {
      throw new LanceError('INTERNAL_ERROR', 'Visible Struct List path has no parent record');
    }
    if (!Object.prototype.hasOwnProperty.call(current, path.field.name)) {
      throw new LanceError('INVALID_ARGUMENT', `Struct field ${path.field.parentId} is missing child ${path.field.name}`);
    }
    listValue = current[path.field.name] as LancePrimitiveColumnValue;
  }
  const extracted = hiddenByAncestor
    ? { value: null, validityLayers: Array.from({ length: path.structFields.length + 1 }, () => []) }
    : extractListStructLeaf(listValue, path.listFields, path.structFields, path.leaf);
  const projected = inlineOffset === undefined
    ? extracted.value
    : rebaseInlineBlobListValue(extracted.value, path.listFields, inlineOffset);
  return makeListBlobFullZipPage(
    projected,
    path.listFields,
    path.leaf,
    schemaFields,
    {
      structFields: path.structFields,
      structValidityLayers: extracted.validityLayers,
      outerStructFields: path.ancestors,
      outerStructValidity: outerValidity,
    },
  );
}
