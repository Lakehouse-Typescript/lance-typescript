import { appendValues } from '../append-values.js';
import { LanceError } from '../errors.js';
import type { LancePrimitiveValue } from './primitive-reader.js';
import {
  writeLanceFile, writeLanceFileChunks, writeLanceFileToSink, type LanceFileChunkWriter,
  type LancePageWriteInput, type WriteLanceFileInput,
} from './writer.js';
import type {
  LancePrimitiveColumnInput, LancePrimitiveColumnValue, WritePrimitiveLanceFileInput,
} from './primitive-writer/types.js';
import {
  fieldContainers, fieldPathKey, fixedSizeListType, isBlobDescriptorField, isStructRecord,
  primitivePhysicalColumnFields,
} from './primitive-writer/fields.js';
import {
  projectFixedSizeListMapValue, projectListMapLeaf, projectListMapValues,
  projectListRecursiveMapLeaf, projectRecursiveMapLeaf, recursiveMapLeafPaths,
} from './primitive-writer/map-projection.js';
import {
  projectListMapBlobValue, projectListMapListBlobValue,
} from './primitive-writer/blob-projection.js';
import {
  extractListStructLeaf, makeRecursiveMapStructLeafPage,
} from './primitive-writer/list-struct.js';
import { assertSchema } from './primitive-writer/schema.js';
import { integerValue } from './primitive-writer/scalar.js';
import { makePackedStructMiniBlockPage } from './primitive-writer/mini-block/packed-struct.js';
import { makeListMiniBlockPage, makeListMiniBlockPages } from './primitive-writer/mini-block/list.js';
import {
  makeListBlobFullZipPage, makeNestedBlobFullZipPage,
} from './primitive-writer/full-zip/blob-list.js';
import { makeNestedPrimitiveFullZipPage } from './primitive-writer/full-zip/nested.js';
import {
  makeListBlobColumnPages, makeStructListBlobPage, rebaseInlineBlobListValue,
} from './primitive-writer/blob-columns.js';
import { makeFixedSizeListPage, validateVersion } from './primitive-writer/fixed-size-list-pages.js';
import { serializedPlanarPageSize } from './primitive-writer/planar/page-size.js';
import { makeFullZipPackedStructPage } from './primitive-writer/full-zip/packed-struct.js';
import { makePlanarPackedStructPage } from './primitive-writer/planar/packed-struct.js';
import { makePlanarFixedSizeListPage } from './primitive-writer/tensor/page.js';
import { makePlanarDenseNestedPage } from './primitive-writer/nested/zipped.js';
import { makePlanarSparseStructuredPage } from './primitive-writer/nested/sparse.js';
import {
  type LanceColumnWriteInputShape, makeFlatColumnPages, makeStructLeafColumnPages,
} from './primitive-writer/column-pages.js';

export {
  type LancePrimitiveColumnInput, type LancePrimitiveColumnValue,
  type LancePrimitiveColumnObject, type WritePrimitiveLanceFileInput,
} from './primitive-writer/types.js';
export { isPackedStructField, primitivePhysicalColumnFields } from './primitive-writer/fields.js';

function preparePrimitiveLanceFileInput(input: WritePrimitiveLanceFileInput): WriteLanceFileInput {
  const version = input.version ?? { major: 2, minor: 2 };
  validateVersion(version);
  const roots = assertSchema(input.schema, version, input.compressionEncoders);
  if (input.columns.length !== roots.length) {
    throw new LanceError('INVALID_ARGUMENT', 'Primitive writer requires one column for each top-level field');
  }
  const columnsById = new Map<number, LancePrimitiveColumnInput>();
  for (const column of input.columns) {
    if (columnsById.has(column.fieldId)) {
      throw new LanceError('INVALID_ARGUMENT', `Duplicate primitive column for field ${column.fieldId}`);
    }
    columnsById.set(column.fieldId, column);
  }

  const rowCount = input.columns[0]?.values.length ?? 0;
  for (const root of roots) {
    const column = columnsById.get(root.field.id);
    if (column === undefined) {
      throw new LanceError('INVALID_ARGUMENT', `Missing primitive column for field ${root.field.id}`);
    }
    if (column.values.length !== rowCount) {
      throw new LanceError('INVALID_ARGUMENT', `Field ${root.field.id} has a different row count`);
    }
  }

  const columnsByLeafId = new Map<number, LanceColumnWriteInputShape>();
  const schemaFieldsById = new Map(input.schema.fields.map((field) => [field.id, field]));
  const planarMapLeaves = version.minor === 3
    ? primitivePhysicalColumnFields(input.schema).map((field) => ({
      field,
      containers: fieldContainers(field, schemaFieldsById),
    }))
    : [];
  for (const root of roots) {
    const inputColumn = columnsById.get(root.field.id)!;
    for (const blob of root.nestedBlobs ?? []) {
      const inlinePayloads = inputColumn.inlineBlobPayloadsByFieldPath?.get(
        fieldPathKey(blob.field, input.schema.fields),
      );
      const makePages = (inlineOffset?: bigint) => inputColumn.values.map((rootValue) => version.minor === 3
        ? makePlanarSparseStructuredPage(
          [rootValue],
          [],
          blob.field,
          [],
          [],
          input.compressionEncoders,
          blob.containers,
          input.schema.fields,
          inlineOffset,
        )
        : makeNestedBlobFullZipPage(rootValue, blob, input.schema.fields, inlineOffset));
      columnsByLeafId.set(blob.field.id, inlinePayloads === undefined
        ? { pages: makePages() }
        : {
          pages: [],
          buffers: [inlinePayloads],
          pagesFromBuffers: (columnBuffers) => {
            const range = columnBuffers[0];
            if (range === undefined) {
              throw new LanceError('INTERNAL_ERROR', 'Inline Blob payload buffer has no file range');
            }
            return makePages(range.offset);
          },
        });
    }
    for (const path of root.nestedPrimitives ?? []) {
      const sparsePages = inputColumn.values.map((rootValue) => version.minor === 3
        ? makePlanarSparseStructuredPage(
          [rootValue],
          [],
          path.field,
          [],
          [],
          input.compressionEncoders,
          path.containers,
        )
        : makeNestedPrimitiveFullZipPage(rootValue, path, version, input.compressionEncoders));
      let pages = sparsePages;
      if (version.minor === 3) {
        const densePage = makePlanarDenseNestedPage(
          inputColumn.values,
          path.containers,
          path.field,
          input.compressionEncoders,
        );
        const sparseSize = sparsePages.reduce(
          (total, page) => total + serializedPlanarPageSize(page),
          0n,
        );
        if (densePage !== undefined && serializedPlanarPageSize(densePage) < sparseSize) {
          pages = [densePage];
        }
      }
      columnsByLeafId.set(path.field.id, { pages });
    }
  }
  for (const root of roots) {
    const inputColumn = columnsById.get(root.field.id)!;
    if (version.minor === 3 && (root.mapFields !== undefined || root.listMapFields !== undefined)) {
      for (const { field, containers } of planarMapLeaves) {
        if (containers[0]?.id !== root.field.id) continue;
        const inlinePayloads = isBlobDescriptorField(field)
          ? inputColumn.inlineBlobPayloadsByFieldPath?.get(fieldPathKey(field, input.schema.fields))
          : undefined;
        const makePages = (inlineOffset?: bigint) => inputColumn.values.map((value) =>
          makePlanarSparseStructuredPage(
            [value],
            [],
            field,
            [],
            [],
            input.compressionEncoders,
            containers,
            input.schema.fields,
            inlineOffset,
          ));
        columnsByLeafId.set(field.id, inlinePayloads === undefined
          ? { pages: makePages() }
          : {
            pages: [],
            buffers: [inlinePayloads],
            pagesFromBuffers: (buffers) => {
              const range = buffers[0];
              if (range === undefined) {
                throw new LanceError('INTERNAL_ERROR', 'Inline Blob payload buffer has no file range');
              }
              return makePages(range.offset);
            },
          });
      }
      continue;
    }
    if (root.listMapFields !== undefined) {
      const { mapField, entries, key, value, valueListFields, valueBlob, valueListBlob, valueLeaf, valueStructLeaves } = root.listMapFields;
      if (root.listMapFields.recursiveMap !== undefined) {
        for (const path of recursiveMapLeafPaths(root.listMapFields.recursiveMap)) {
          const repeatedPath = [...root.listFields!, ...path.repeatedFields];
          if (path.interleavedContainers !== undefined) {
            const containers = [...root.listFields!, ...path.interleavedContainers];
            const sparsePages = inputColumn.values.map((row) => makeNestedPrimitiveFullZipPage(
              row,
              { field: path.field, containers },
              version,
              input.compressionEncoders,
            ));
            columnsByLeafId.set(path.field.id, { pages: sparsePages });
            continue;
          }
          const projectedRows = inputColumn.values.map((row) => projectListRecursiveMapLeaf(
            row,
            root.listFields!,
            root.listMapFields!.recursiveMap!,
            path.field,
          ));
          if (isBlobDescriptorField(path.field)) {
            const inlinePayloads = inputColumn.inlineBlobPayloadsByFieldPath?.get(
              fieldPathKey(path.field, input.schema.fields),
            );
            const makeBlobPages = (offset?: bigint) => projectedRows.map((projected) => {
              const rebased = offset === undefined
                ? projected
                : rebaseInlineBlobListValue(projected, repeatedPath, offset);
              return makeListBlobFullZipPage(rebased, repeatedPath, path.field, input.schema.fields);
            });
            if (inlinePayloads === undefined) {
              columnsByLeafId.set(path.field.id, { pages: makeBlobPages() });
            } else {
              columnsByLeafId.set(path.field.id, {
                pages: [],
                buffers: [inlinePayloads],
                pagesFromBuffers: (buffers) => {
                  const range = buffers[0];
                  if (range === undefined) {
                    throw new LanceError('INTERNAL_ERROR', 'Inline Blob payload buffer has no file range');
                  }
                  return makeBlobPages(range.offset);
                },
              });
            }
            continue;
          }
          if (path.structFields.length > 0) {
            columnsByLeafId.set(path.field.id, {
              pages: projectedRows.map((projected) => makeRecursiveMapStructLeafPage(
                projected,
                repeatedPath,
                path,
                version,
              )),
            });
            continue;
          }
          const pages = projectedRows.map((projected) => makeListMiniBlockPage(
            projected,
            repeatedPath,
            path.field,
            version,
            { mapEntriesStruct: true },
          ));
          columnsByLeafId.set(path.field.id, { pages });
        }
        continue;
      }
      const keyPath = [...root.listFields!, mapField];
      const projectedKeyRows = inputColumn.values.map((row) => projectListMapLeaf(
        row,
        root.listFields!,
        mapField,
        entries,
        key,
        value,
        valueListFields,
        valueLeaf,
        key,
      ));
      const keyPages = projectedKeyRows.map((projected) => makeListMiniBlockPage(
        projected,
        keyPath,
        key,
        version,
        { mapEntriesStruct: true },
      ));
      columnsByLeafId.set(key.id, { pages: keyPages });

      if (valueBlob !== undefined) {
        const repeatedPath = [...root.listFields!, mapField];
        const inlinePayloads = inputColumn.inlineBlobPayloadsByFieldPath?.get(
          fieldPathKey(valueBlob, input.schema.fields),
        );
        const makePages = (offset?: bigint) => inputColumn.values.map((row) => {
          const projected = projectListMapBlobValue(
            row,
            root.listFields!,
            mapField,
            key,
            valueBlob,
          );
          const rebased = offset === undefined
            ? projected
            : rebaseInlineBlobListValue(projected, repeatedPath, offset);
          return makeListBlobFullZipPage(rebased, repeatedPath, valueBlob, input.schema.fields);
        });
        if (inlinePayloads === undefined) {
          columnsByLeafId.set(valueBlob.id, { pages: makePages() });
        } else {
          columnsByLeafId.set(valueBlob.id, {
            pages: [],
            buffers: [inlinePayloads],
            pagesFromBuffers: (buffers) => {
              const range = buffers[0];
              if (range === undefined) {
                throw new LanceError('INTERNAL_ERROR', 'Inline Blob payload buffer has no file range');
              }
              return makePages(range.offset);
            },
          });
        }
      } else if (valueListBlob !== undefined) {
        const repeatedPath = [...root.listFields!, mapField, ...valueListFields];
        const inlinePayloads = inputColumn.inlineBlobPayloadsByFieldPath?.get(
          fieldPathKey(valueListBlob, input.schema.fields),
        );
        const makePages = (offset?: bigint) => inputColumn.values.map((row) => {
          const projected = projectListMapListBlobValue(
            row,
            root.listFields!,
            mapField,
            key,
            value,
            valueListFields,
            valueListBlob,
          );
          const rebased = offset === undefined
            ? projected
            : rebaseInlineBlobListValue(projected, repeatedPath, offset);
          return makeListBlobFullZipPage(rebased, repeatedPath, valueListBlob, input.schema.fields);
        });
        if (inlinePayloads === undefined) {
          columnsByLeafId.set(valueListBlob.id, { pages: makePages() });
        } else {
          columnsByLeafId.set(valueListBlob.id, {
            pages: [],
            buffers: [inlinePayloads],
            pagesFromBuffers: (buffers) => {
              const range = buffers[0];
              if (range === undefined) {
                throw new LanceError('INTERNAL_ERROR', 'Inline Blob payload buffer has no file range');
              }
              return makePages(range.offset);
            },
          });
        }
      } else if (valueStructLeaves !== undefined) {
        const repeatedPath = [...root.listFields!, mapField, ...valueListFields];
        for (const path of valueStructLeaves) {
          const pages = inputColumn.values.map((row) => {
            const mapValues = projectListMapValues(
              row,
              root.listFields!,
              mapField,
              key,
              value,
            );
            const extracted = extractListStructLeaf(
              mapValues,
              repeatedPath,
              path.ancestors,
              path.field,
            );
            return makeListMiniBlockPage(
              extracted.value,
              repeatedPath,
              path.field,
              version,
              {
                mapEntriesStruct: true,
                structFields: path.ancestors,
                structValidityLayers: extracted.validityLayers,
              },
            );
          });
          columnsByLeafId.set(path.field.id, { pages });
        }
      } else {
        const leaf = valueLeaf!;
        const repeatedPath = [...root.listFields!, mapField, ...valueListFields];
        const projectedRows = inputColumn.values.map((row) => projectListMapLeaf(
          row,
          root.listFields!,
          mapField,
          entries,
          key,
          value,
          valueListFields,
          valueLeaf,
          leaf,
        ));
        const pages = projectedRows.map((projected) => makeListMiniBlockPage(
          projected,
          repeatedPath,
          leaf,
          version,
          { mapEntriesStruct: true },
        ));
        columnsByLeafId.set(leaf.id, { pages });
      }
      continue;
    }
    if (root.listStructLeaves !== undefined || (root.listFields !== undefined &&
        (root.nestedBlobs !== undefined || root.nestedPrimitives !== undefined))) {
      for (const path of root.listStructLeaves ?? []) {
        const containers = [...path.listFields, ...path.structFields.slice().reverse()];
        if (version.minor < 3) {
          const extracted = inputColumn.values.map((value) =>
            extractListStructLeaf(value, path.listFields, path.structFields, path.field));
          const pages = makeListMiniBlockPages(extracted.map((item) => item.value), path.listFields, path.field, version, {
            structFields: path.structFields,
            structValidityLayersByRow: extracted.map((item) => item.validityLayers),
          });
          columnsByLeafId.set(path.field.id, { pages });
          continue;
        }
        const sparsePages = inputColumn.values.map((value) => {
          if (version.minor === 3) {
            return makePlanarSparseStructuredPage(
              [value],
              [],
              path.field,
              [],
              [],
              input.compressionEncoders,
              containers,
            );
          }
          const extracted = extractListStructLeaf(value, path.listFields, path.structFields, path.field);
          return makeListMiniBlockPage(
            extracted.value,
            path.listFields,
            path.field,
            version,
            {
              structFields: path.structFields,
              structValidityLayers: extracted.validityLayers,
            },
          );
        });
        let pages = sparsePages;
        if (version.minor === 3) {
          const densePage = makePlanarDenseNestedPage(
            inputColumn.values,
            containers,
            path.field,
            input.compressionEncoders,
          );
          const sparseSize = sparsePages.reduce(
            (total, page) => total + serializedPlanarPageSize(page),
            0n,
          );
          if (densePage !== undefined && serializedPlanarPageSize(densePage) < sparseSize) {
            pages = [densePage];
          }
        }
        columnsByLeafId.set(path.field.id, { pages });
      }
      for (const blob of root.listBlobs ?? []) {
        const inlinePayloads = inputColumn.inlineBlobPayloadsByFieldPath?.get(
          fieldPathKey(blob.field, input.schema.fields),
        );
        columnsByLeafId.set(blob.field.id, makeListBlobColumnPages(
          inputColumn.values,
          blob,
          input.schema.fields,
          version,
          input.compressionEncoders,
          inlinePayloads,
        ));
      }
      continue;
    }
    if (root.mapFields !== undefined) {
      if (root.mapFields.recursiveMap !== undefined) {
        for (const path of recursiveMapLeafPaths(root.mapFields.recursiveMap)) {
          const repeatedPath = [...path.repeatedFields];
          if (path.interleavedContainers !== undefined) {
            const containers = path.interleavedContainers;
            const sparsePages = inputColumn.values.map((row) => makeNestedPrimitiveFullZipPage(row, {
              field: path.field,
              containers,
            }, version, input.compressionEncoders));
            columnsByLeafId.set(path.field.id, { pages: sparsePages });
            continue;
          }
          const projectedRows = inputColumn.values.map((row) =>
            projectRecursiveMapLeaf(root.mapFields!.recursiveMap!, row, path.field));
          if (isBlobDescriptorField(path.field)) {
            const inlinePayloads = inputColumn.inlineBlobPayloadsByFieldPath?.get(
              fieldPathKey(path.field, input.schema.fields),
            );
            const makeBlobPages = (offset?: bigint) => projectedRows.map((projected) => {
              const rebased = offset === undefined
                ? projected
                : rebaseInlineBlobListValue(projected, repeatedPath, offset);
              return makeListBlobFullZipPage(rebased, repeatedPath, path.field, input.schema.fields);
            });
            if (inlinePayloads === undefined) {
              columnsByLeafId.set(path.field.id, { pages: makeBlobPages() });
            } else {
              columnsByLeafId.set(path.field.id, {
                pages: [],
                buffers: [inlinePayloads],
                pagesFromBuffers: (buffers) => {
                  const range = buffers[0];
                  if (range === undefined) {
                    throw new LanceError('INTERNAL_ERROR', 'Inline Blob payload buffer has no file range');
                  }
                  return makeBlobPages(range.offset);
                },
              });
            }
            continue;
          }
          if (path.structFields.length > 0) {
            columnsByLeafId.set(path.field.id, {
              pages: projectedRows.map((projected) => makeRecursiveMapStructLeafPage(
                projected,
                repeatedPath,
                path,
                version,
              )),
            });
            continue;
          }
          const pages = projectedRows.map((projected) => makeListMiniBlockPage(
            projected,
            repeatedPath,
            path.field,
            version,
            { mapEntriesStruct: true },
          ));
          columnsByLeafId.set(path.field.id, { pages });
        }
        continue;
      }
      const keyRows: LancePrimitiveColumnValue[] = [];
      const valueRows: LancePrimitiveColumnValue[] = [];
      const structValueRows = new Map((root.mapFields.valueStructLeaves ?? []).map(({ field }) => [
        field.id,
        [] as LancePrimitiveColumnValue[],
      ]));
      const structValidityRows = new Map<number, Array<readonly (readonly (boolean | undefined)[])[]>>(
        (root.mapFields.valueStructLeaves ?? []).map(({ field }) => [
          field.id,
          [] as Array<readonly (readonly (boolean | undefined)[])[]>,
        ]),
      );
      const listStructValueRows = new Map<number, LancePrimitiveColumnValue[]>((root.mapFields.valueListStructLeaves ?? []).map(({ field }) => [
        field.id,
        [],
      ]));
      const listStructValidityRows = new Map<number, Array<readonly (readonly (boolean | undefined)[])[]>>(
        (root.mapFields.valueListStructLeaves ?? []).map(({ field }) => [
          field.id,
          [] as Array<readonly (readonly (boolean | undefined)[])[]>,
        ]),
      );
      for (const mapValue of inputColumn.values) {
        if (mapValue === null) {
          if (!root.field.nullable) {
            throw new LanceError('INVALID_ARGUMENT', `Map field ${root.field.id} is not nullable`);
          }
          keyRows.push(null);
          valueRows.push(null);
          for (const path of root.mapFields.valueStructLeaves ?? []) {
            structValueRows.get(path.field.id)!.push(null);
            structValidityRows.get(path.field.id)!.push(
              Array.from({ length: path.ancestors.length + 1 }, () => [] as (boolean | undefined)[]),
            );
          }
          for (const path of root.mapFields.valueListStructLeaves ?? []) {
            listStructValueRows.get(path.field.id)!.push(null);
            listStructValidityRows.get(path.field.id)!.push(
              Array.from({ length: path.structFields.length + 1 }, () => [] as (boolean | undefined)[]),
            );
          }
          continue;
        }
        if (!Array.isArray(mapValue)) {
          throw new LanceError('INVALID_ARGUMENT', `Map field ${root.field.id} values must be entry arrays or null`);
        }
        const keys: LancePrimitiveValue[] = [];
        const values: LancePrimitiveColumnValue[] = [];
        const structValues = new Map((root.mapFields.valueStructLeaves ?? []).map(({ field }) => [
          field.id,
          [] as LancePrimitiveColumnValue[],
        ]));
        const structValidities = new Map((root.mapFields.valueStructLeaves ?? []).map(({ field, ancestors }) => [
          field.id,
          Array.from({ length: ancestors.length + 1 }, () => [] as (boolean | undefined)[]),
        ]));
        const listStructValues = new Map((root.mapFields.valueListStructLeaves ?? []).map(({ field }) => [
          field.id,
          [] as LancePrimitiveColumnValue[],
        ]));
        const listStructValidities = new Map((root.mapFields.valueListStructLeaves ?? []).map(({ field, structFields }) => [
          field.id,
          Array.from({ length: structFields.length + 1 }, () => [] as (boolean | undefined)[]),
        ]));
        for (const entry of mapValue) {
          let keyValue: unknown;
          let childValue: unknown;
          if (Array.isArray(entry)) {
            if (entry.length !== 2) {
              throw new LanceError('INVALID_ARGUMENT', `Map field ${root.field.id} entries must contain key and value`);
            }
            [keyValue, childValue] = entry;
          } else if (isStructRecord(entry)) {
            if (!Object.prototype.hasOwnProperty.call(entry, root.mapFields.key.name) ||
                !Object.prototype.hasOwnProperty.call(entry, root.mapFields.value.name)) {
              throw new LanceError('INVALID_ARGUMENT', `Map field ${root.field.id} entry is missing key or value`);
            }
            keyValue = entry[root.mapFields.key.name];
            childValue = entry[root.mapFields.value.name];
          } else {
            throw new LanceError('INVALID_ARGUMENT', `Map field ${root.field.id} entries must be key/value pairs`);
          }
          if (keyValue === null || (keyValue !== null && typeof keyValue !== 'string' &&
              typeof keyValue !== 'number' && typeof keyValue !== 'bigint' &&
              typeof keyValue !== 'boolean' && !(keyValue instanceof Uint8Array))) {
            throw new LanceError('INVALID_ARGUMENT', `Map field ${root.field.id} keys must be non-null primitive values`);
          }
          if (root.mapFields.valueBlob !== undefined) {
            if (childValue !== null && !isStructRecord(childValue)) {
              throw new LanceError('INVALID_ARGUMENT', `Map Blob value ${root.mapFields.valueBlob.id} must be a descriptor or null`);
            }
            if (childValue === null && !root.mapFields.valueBlob.nullable) {
              throw new LanceError('INVALID_ARGUMENT', `Map Blob value ${root.mapFields.valueBlob.id} is not nullable`);
            }
          } else if (root.mapFields.valueStructLeaves !== undefined) {
            if (childValue !== null && !isStructRecord(childValue)) {
              throw new LanceError('INVALID_ARGUMENT', `Map value field ${root.mapFields.value.id} values must be Struct records or null`);
            }
            if (childValue === null && !root.mapFields.value.nullable) {
              throw new LanceError('INVALID_ARGUMENT', `Map value field ${root.mapFields.value.id} is not nullable`);
            }
            for (const path of root.mapFields.valueStructLeaves) {
              const layerValidities = new Array<boolean | undefined>(path.ancestors.length + 1);
              const outerToInner = [...path.ancestors].reverse();
              let current: Readonly<Record<string, unknown>> | undefined =
                childValue === null ? undefined : childValue;
              const rootLayer = path.ancestors.findIndex((ancestor) => ancestor.id === root.mapFields!.value.id);
              if (rootLayer < 0) {
                throw new LanceError('INTERNAL_ERROR', 'Map Struct path is missing its value field');
              }
              layerValidities[rootLayer + 1] = childValue === null ? false : true;

              for (const ancestor of outerToInner.slice(1)) {
                if (current === undefined) continue;
                if (!Object.prototype.hasOwnProperty.call(current, ancestor.name)) {
                  throw new LanceError('INVALID_ARGUMENT', `Map Struct field ${ancestor.parentId} is missing child ${ancestor.name}`);
                }
                const nestedValue = current[ancestor.name];
                const layerIndex = path.ancestors.findIndex((candidate) => candidate.id === ancestor.id) + 1;
                if (nestedValue === null) {
                  if (!ancestor.nullable) {
                    throw new LanceError('INVALID_ARGUMENT', `Map Struct field ${ancestor.id} is not nullable`);
                  }
                  layerValidities[layerIndex] = false;
                  current = undefined;
                } else if (!isStructRecord(nestedValue)) {
                  throw new LanceError('INVALID_ARGUMENT', `Map Struct field ${ancestor.id} values must be records or null`);
                } else {
                  layerValidities[layerIndex] = true;
                  current = nestedValue;
                }
              }

              let childLeafValue: LancePrimitiveColumnValue = null;
              if (current !== undefined) {
                if (!Object.prototype.hasOwnProperty.call(current, path.field.name)) {
                  throw new LanceError('INVALID_ARGUMENT', `Map Struct field ${path.field.parentId} is missing child ${path.field.name}`);
                }
                const leafValue = current[path.field.name];
                if (fixedSizeListType(path.field.logicalType) !== undefined) {
                  childLeafValue = projectFixedSizeListMapValue(leafValue, path.field);
                } else {
                  if (leafValue !== null && typeof leafValue !== 'string' && typeof leafValue !== 'number' &&
                      typeof leafValue !== 'bigint' && typeof leafValue !== 'boolean' &&
                      !(leafValue instanceof Uint8Array)) {
                    throw new LanceError('INVALID_ARGUMENT', `Map Struct child ${path.field.id} must contain primitive values`);
                  }
                  if (leafValue === null && !path.field.nullable) {
                    throw new LanceError('INVALID_ARGUMENT', `Map Struct child ${path.field.id} is not nullable`);
                  }
                  childLeafValue = leafValue as LancePrimitiveValue;
                }
                layerValidities[0] = childLeafValue === null ? false : true;
              }
              structValues.get(path.field.id)!.push(childLeafValue);
              for (let layer = 0; layer < layerValidities.length; layer += 1) {
                structValidities.get(path.field.id)![layer]!.push(layerValidities[layer]);
              }
            }
          } else if (root.mapFields.valueListStructLeaves !== undefined) {
            for (const path of root.mapFields.valueListStructLeaves) {
              const extracted = extractListStructLeaf(
                childValue as LancePrimitiveColumnValue,
                path.listFields,
                path.structFields,
                path.field,
              );
              listStructValues.get(path.field.id)!.push(extracted.value);
              for (let layer = 0; layer < extracted.validityLayers.length; layer += 1) {
                appendValues(listStructValidities.get(path.field.id)![layer]!, extracted.validityLayers[layer]!);
              }
            }
          } else if (root.mapFields.valueListFields === undefined) {
            if (fixedSizeListType(root.mapFields.value.logicalType) !== undefined) {
              if (childValue !== null && !Array.isArray(childValue)) {
                throw new LanceError('INVALID_ARGUMENT', `Map value field ${root.mapFields.value.id} must contain FixedSizeList values or null`);
              }
            } else if (childValue !== null && typeof childValue !== 'string' && typeof childValue !== 'number' &&
                typeof childValue !== 'bigint' && typeof childValue !== 'boolean' &&
                !(childValue instanceof Uint8Array)) {
              throw new LanceError('INVALID_ARGUMENT', `Map field ${root.field.id} values must be primitive values or null`);
            }
            if (childValue === null && !root.mapFields.value.nullable) {
              throw new LanceError('INVALID_ARGUMENT', `Map value field ${root.mapFields.value.id} is not nullable`);
            }
          } else if (childValue !== null && !Array.isArray(childValue)) {
            throw new LanceError('INVALID_ARGUMENT', `Map field ${root.field.id} list values must be arrays or null`);
          }
          keys.push(keyValue as LancePrimitiveValue);
          if (root.mapFields.valueStructLeaves === undefined && root.mapFields.valueListStructLeaves === undefined) {
            values.push(childValue as LancePrimitiveColumnValue);
          }
        }
        keyRows.push(keys);
        valueRows.push(values);
        for (const path of root.mapFields.valueStructLeaves ?? []) {
          structValueRows.get(path.field.id)!.push(structValues.get(path.field.id)!);
          structValidityRows.get(path.field.id)!.push(structValidities.get(path.field.id)!);
        }
        for (const path of root.mapFields.valueListStructLeaves ?? []) {
          listStructValueRows.get(path.field.id)!.push(listStructValues.get(path.field.id)!);
          listStructValidityRows.get(path.field.id)!.push(listStructValidities.get(path.field.id)!);
        }
      }
      const keyPages = makeListMiniBlockPages(keyRows, [root.field], root.mapFields.key, version,
        { mapEntriesStruct: true });
      columnsByLeafId.set(root.mapFields.key.id, { pages: keyPages });
      if (root.mapFields.valueBlob !== undefined) {
        const blobField = root.mapFields.valueBlob;
        const inlinePayloads = inputColumn.inlineBlobPayloadsByFieldPath?.get(
          fieldPathKey(blobField, input.schema.fields),
        );
        const makePages = (offset?: bigint) => valueRows.map((row) => {
          const projected = offset === undefined
            ? row
            : rebaseInlineBlobListValue(row, [root.field], offset);
          return makeListBlobFullZipPage(projected, [root.field], blobField, input.schema.fields);
        });
        columnsByLeafId.set(blobField.id, inlinePayloads === undefined
          ? { pages: makePages() }
          : {
            pages: [],
            buffers: [inlinePayloads],
            pagesFromBuffers: (buffers) => {
              const range = buffers[0];
              if (range === undefined) {
                throw new LanceError('INTERNAL_ERROR', 'Inline Blob payload buffer has no file range');
              }
              return makePages(range.offset);
            },
          });
      } else if (root.mapFields.valueListBlob !== undefined) {
        const blobField = root.mapFields.valueListBlob;
        const repeatedPath = [root.field, ...(root.mapFields.valueListFields ?? [])];
        const inlinePayloads = inputColumn.inlineBlobPayloadsByFieldPath?.get(
          fieldPathKey(blobField, input.schema.fields),
        );
        const makePages = (offset?: bigint) => valueRows.map((row) => {
          const projected = offset === undefined
            ? row
            : rebaseInlineBlobListValue(row, repeatedPath, offset);
          return makeListBlobFullZipPage(projected, repeatedPath, blobField, input.schema.fields);
        });
        columnsByLeafId.set(blobField.id, inlinePayloads === undefined
          ? { pages: makePages() }
          : {
            pages: [],
            buffers: [inlinePayloads],
            pagesFromBuffers: (buffers) => {
              const range = buffers[0];
              if (range === undefined) {
                throw new LanceError('INTERNAL_ERROR', 'Inline Blob payload buffer has no file range');
              }
              return makePages(range.offset);
            },
          });
      } else if (root.mapFields.valueStructLeaves !== undefined) {
        for (const path of root.mapFields.valueStructLeaves) {
          const valuesByRow = structValueRows.get(path.field.id)!;
          const validityByRow = structValidityRows.get(path.field.id)!;
          const pages = makeListMiniBlockPages(valuesByRow, [root.field], path.field, version, {
            mapEntriesStruct: true, structFields: path.ancestors, structValidityLayersByRow: validityByRow,
          });
          columnsByLeafId.set(path.field.id, { pages });
        }
      } else if (root.mapFields.valueListStructLeaves !== undefined) {
        for (const path of root.mapFields.valueListStructLeaves) {
          const valuesByRow = listStructValueRows.get(path.field.id)!;
          const validityByRow = listStructValidityRows.get(path.field.id)!;
          const pages = makeListMiniBlockPages(valuesByRow, [root.field, ...path.listFields], path.field, version, {
            mapEntriesStruct: true, structFields: path.structFields, structValidityLayersByRow: validityByRow,
          });
          columnsByLeafId.set(path.field.id, { pages });
        }
      } else {
        const valueLeaf = root.mapFields.valueLeaf!;
        const repeatedPath = [root.field, ...(root.mapFields.valueListFields ?? [])];
        const pages = makeListMiniBlockPages(valueRows, repeatedPath, valueLeaf, version, { mapEntriesStruct: true });
        columnsByLeafId.set(valueLeaf.id, { pages });
      }
      for (const path of root.mapFields.valueStructNestedPrimitives ?? []) {
        const pages = inputColumn.values.map((row) => makeNestedPrimitiveFullZipPage(row, path, version, input.compressionEncoders));
        columnsByLeafId.set(path.field.id, { pages });
      }
      continue;
    }
    if (root.packedStructFields !== undefined) {
      const makePackedStructPage = (rows: readonly LancePrimitiveColumnValue[]) => {
        if (version.minor === 3) {
          return makePlanarPackedStructPage(root.field, input.schema.fields, rows, input.compressionEncoders);
        }
        if (version.minor === 1) {
          return makePackedStructMiniBlockPage(root.field, input.schema.fields, rows, version);
        }
        return makeFullZipPackedStructPage(
          root.field,
          input.schema.fields,
          rows,
          {},
          input.compressionEncoders,
        );
      };
      if (isBlobDescriptorField(root.field)) {
        if (inputColumn.inlineBlobPayloads === undefined) {
          columnsByLeafId.set(root.field.id, makePackedStructPage(inputColumn.values));
        } else {
          columnsByLeafId.set(root.field.id, {
            pages: [],
            buffers: [inputColumn.inlineBlobPayloads],
            pagesFromBuffers: (columnBuffers) => {
              const range = columnBuffers[0];
              if (range === undefined) {
                throw new LanceError('INTERNAL_ERROR', 'Inline Blob payload buffer has no file range');
              }
              const rows = inputColumn.values.map((row) => {
                if (row === null) return null;
                if (!isStructRecord(row)) {
                  throw new LanceError('INVALID_ARGUMENT', `Blob descriptor field ${root.field.id} values must be records or null`);
                }
                const kind = integerValue(row.kind as LancePrimitiveValue, 'Blob descriptor kind');
                if (kind !== 0n) return row;
                const relativePosition = integerValue(row.position as LancePrimitiveValue, 'Inline Blob position');
                return { ...row, position: relativePosition + range.offset };
              });
              return makePackedStructPage(rows).pages;
            },
          });
        }
        continue;
      }
      columnsByLeafId.set(root.field.id, makePackedStructPage(inputColumn.values));
      continue;
    }
    if (root.structLeaves !== undefined) {
      const valuesByLeaf = new Map(root.structLeaves.map(({ field }) => [field.id, [] as LancePrimitiveColumnValue[]]));
      const validityByLeaf = new Map(root.structLeaves.map(({ field, ancestors }) => [
        field.id,
        Array.from({ length: ancestors.length + 1 }, () => [] as (boolean | undefined)[]),
      ]));
      for (const rootValue of inputColumn.values) {
        if (rootValue !== null && !isStructRecord(rootValue)) {
          throw new LanceError('INVALID_ARGUMENT', `Struct field ${root.field.id} values must be objects or null`);
        }
        if (rootValue === null && !root.field.nullable) {
          throw new LanceError('INVALID_ARGUMENT', `Struct field ${root.field.id} is not nullable`);
        }
        for (const path of root.structLeaves) {
          const layerValidities = new Array<boolean | undefined>(path.ancestors.length + 1);
          const outerToInner = [...path.ancestors].reverse();
          let current: Readonly<Record<string, unknown>> | undefined =
            rootValue === null ? undefined : rootValue;
          if (rootValue === null) {
            const rootLayer = path.ancestors.findIndex((ancestor) => ancestor.id === root.field.id);
            layerValidities[rootLayer + 1] = false;
          } else {
            layerValidities[path.ancestors.findIndex((ancestor) => ancestor.id === root.field.id) + 1] = true;
          }

          for (const ancestor of outerToInner.slice(1)) {
            if (current === undefined) continue;
            if (!Object.prototype.hasOwnProperty.call(current, ancestor.name)) {
              throw new LanceError('INVALID_ARGUMENT', `Struct field ${ancestor.parentId} is missing child ${ancestor.name}`);
            }
            const nestedValue = current[ancestor.name];
            const layerIndex = path.ancestors.findIndex((candidate) => candidate.id === ancestor.id) + 1;
            if (nestedValue === null) {
              if (!ancestor.nullable) {
                throw new LanceError('INVALID_ARGUMENT', `Struct field ${ancestor.id} is not nullable`);
              }
              layerValidities[layerIndex] = false;
              current = undefined;
            } else if (!isStructRecord(nestedValue)) {
              throw new LanceError('INVALID_ARGUMENT', `Struct field ${ancestor.id} values must be objects or null`);
            } else {
              layerValidities[layerIndex] = true;
              current = nestedValue;
            }
          }

          let childValue: LancePrimitiveColumnValue = null;
          if (current !== undefined) {
            if (!Object.prototype.hasOwnProperty.call(current, path.field.name)) {
              throw new LanceError('INVALID_ARGUMENT', `Struct field ${path.field.parentId} is missing child ${path.field.name}`);
            }
            const value = current[path.field.name];
            if (fixedSizeListType(path.field.logicalType) !== undefined) {
              if (value !== null && !Array.isArray(value)) {
                throw new LanceError('INVALID_ARGUMENT', `Struct child ${path.field.id} must contain FixedSizeList values`);
              }
              childValue = value as LancePrimitiveColumnValue;
            } else if (value !== null && typeof value !== 'string' && typeof value !== 'number' &&
                typeof value !== 'bigint' && typeof value !== 'boolean' &&
                !(value instanceof Uint8Array)) {
              throw new LanceError('INVALID_ARGUMENT', `Struct child ${path.field.id} must contain primitive values`);
            } else {
              childValue = value as LancePrimitiveValue;
            }
            layerValidities[0] = childValue === null ? false : true;
          }
          valuesByLeaf.get(path.field.id)!.push(childValue);
          for (let layer = 0; layer < layerValidities.length; layer += 1) {
            validityByLeaf.get(path.field.id)![layer]!.push(layerValidities[layer]);
          }
        }
      }
      for (const path of root.structLeaves) {
        columnsByLeafId.set(path.field.id, makeStructLeafColumnPages(
          path.field,
          valuesByLeaf.get(path.field.id)!,
          validityByLeaf.get(path.field.id)!,
          [path.field.nullable, ...path.ancestors.map((ancestor) => ancestor.nullable)],
          version,
          input.compressionEncoders,
        ));
      }
      for (const path of root.structBlobs ?? []) {
        const rows: LancePrimitiveColumnValue[] = [];
        const definitions: number[] = [];
        const packedLayers = [path.field, ...path.ancestors].map((field) => field.nullable ? 3 as const : 1 as const);
        const outerToInner = [...path.ancestors].reverse();
        for (let rowIndex = 0; rowIndex < inputColumn.values.length; rowIndex += 1) {
          const rootValue = inputColumn.values[rowIndex];
          if (rootValue === null && !root.field.nullable) {
            throw new LanceError('INVALID_ARGUMENT', `Struct field ${root.field.id} row ${rowIndex} is not nullable`);
          }
          if (rootValue !== null && !isStructRecord(rootValue)) {
            throw new LanceError('INVALID_ARGUMENT', `Struct field ${root.field.id} row ${rowIndex} must be a Struct or null for nested Blob writing`);
          }
          const validityLayers = new Array<boolean | undefined>(path.ancestors.length + 1);
          const rootLayer = path.ancestors.findIndex((ancestor) => ancestor.id === root.field.id) + 1;
          validityLayers[rootLayer] = rootValue !== null;
          let current: Readonly<Record<string, unknown>> | undefined = rootValue === null ? undefined : rootValue;
          for (const ancestor of outerToInner.slice(1)) {
            if (current === undefined) continue;
            if (!Object.prototype.hasOwnProperty.call(current, ancestor.name)) {
              throw new LanceError('INVALID_ARGUMENT', `Struct field ${ancestor.parentId} is missing child ${ancestor.name}`);
            }
            const nested = current[ancestor.name];
            const layerIndex = path.ancestors.findIndex((candidate) => candidate.id === ancestor.id) + 1;
            if (nested === null) {
              if (!ancestor.nullable) {
                throw new LanceError('INVALID_ARGUMENT', `Struct field ${ancestor.id} row ${rowIndex} is not nullable`);
              }
              validityLayers[layerIndex] = false;
              current = undefined;
            } else if (!isStructRecord(nested)) {
              throw new LanceError('INVALID_ARGUMENT', `Struct field ${ancestor.id} row ${rowIndex} must be a Struct or null for nested Blob writing`);
            } else {
              validityLayers[layerIndex] = true;
              current = nested;
            }
          }
          let value: unknown = null;
          if (current !== undefined) {
            if (!Object.prototype.hasOwnProperty.call(current, path.field.name)) {
              throw new LanceError('INVALID_ARGUMENT', `Struct field ${path.field.parentId} is missing child ${path.field.name}`);
            }
            value = current[path.field.name];
            if (value === undefined) {
              throw new LanceError('INVALID_ARGUMENT', `Blob field ${path.field.name} row ${rowIndex} has no descriptor value`);
            }
            if (value === null && !path.field.nullable) {
              throw new LanceError('INVALID_ARGUMENT', `Blob field ${path.field.name} row ${rowIndex} is not nullable`);
            }
            if (value !== null && !isStructRecord(value)) {
              throw new LanceError('INVALID_ARGUMENT', `Blob field ${path.field.name} row ${rowIndex} must be a Struct or null`);
            }
            validityLayers[0] = value !== null;
          }
          rows.push(value as LancePrimitiveColumnValue);
          let definition = 0;
          for (let layer = 0; layer < packedLayers.length; layer += 1) {
            if (packedLayers[layer] !== 3) continue;
            definition += 1;
            if (validityLayers[layer] === false) break;
          }
          if (validityLayers.every((validity) => validity !== false)) definition = 0;
          definitions.push(definition);
        }

        const hasNullableAncestor = path.ancestors.some((ancestor) => ancestor.nullable);
        const makeBlobPage = (blobRows: readonly LancePrimitiveColumnValue[]) => version.minor === 3 && !hasNullableAncestor
          ? makePlanarPackedStructPage(path.field, input.schema.fields, blobRows, input.compressionEncoders)
          : makeFullZipPackedStructPage(path.field, input.schema.fields, blobRows, {
            definitions,
            layers: packedLayers,
          }, input.compressionEncoders);
        const inlinePayloads = inputColumn.inlineBlobPayloadsByFieldPath?.get(
          fieldPathKey(path.field, input.schema.fields),
        );
        if (inlinePayloads === undefined) {
          columnsByLeafId.set(path.field.id, makeBlobPage(rows));
        } else {
          columnsByLeafId.set(path.field.id, {
            pages: [],
            buffers: [inlinePayloads],
            pagesFromBuffers: (columnBuffers) => {
              const range = columnBuffers[0];
              if (range === undefined) {
                throw new LanceError('INTERNAL_ERROR', 'Inline Blob payload buffer has no file range');
              }
              const absoluteRows = rows.map((row) => {
                if (row === null) return null;
                if (!isStructRecord(row)) {
                  throw new LanceError('INVALID_ARGUMENT', `Blob descriptor field ${path.field.id} values must be records or null`);
                }
                const kind = integerValue(row.kind as LancePrimitiveValue, 'Blob descriptor kind');
                if (kind !== 0n) return row;
                const relativePosition = integerValue(row.position as LancePrimitiveValue, 'Inline Blob position');
                return { ...row, position: relativePosition + range.offset };
              });
              return makeBlobPage(absoluteRows).pages;
            },
          });
        }
      }
      for (const map of root.structMaps ?? []) {
        const keyRows: LancePrimitiveColumnValue[] = [];
        const valueRows: LancePrimitiveColumnValue[] = [];
        const structValueRows = new Map((map.valueStructLeaves ?? []).map(({ field }) => [
          field.id,
          [] as LancePrimitiveColumnValue[],
        ]));
        const structValidityRows = new Map((map.valueStructLeaves ?? []).map(({ field }) => [
          field.id,
          [] as Array<readonly (readonly (boolean | undefined)[])[]>,
        ]));
        const outerValidityRows: boolean[][] = [];
        const outerToInner = [...map.ancestors].reverse();
        for (const rootValue of inputColumn.values) {
          const outerValidity = new Map<number, boolean>();
          let current: Readonly<Record<string, unknown>> | undefined;
          if (rootValue === null) {
            if (!root.field.nullable) {
              throw new LanceError('INVALID_ARGUMENT', `Struct field ${root.field.id} is not nullable`);
            }
            outerValidity.set(root.field.id, false);
          } else if (!isStructRecord(rootValue)) {
            throw new LanceError('INVALID_ARGUMENT', `Struct field ${root.field.id} values must be objects or null`);
          } else {
            current = rootValue;
            outerValidity.set(root.field.id, true);
          }
          for (const ancestor of outerToInner.slice(1)) {
            if (current === undefined) break;
            if (!Object.prototype.hasOwnProperty.call(current, ancestor.name)) {
              throw new LanceError(
                'INVALID_ARGUMENT',
                `Struct field ${ancestor.parentId} is missing child ${ancestor.name}`,
              );
            }
            const nestedValue = current[ancestor.name];
            if (nestedValue === null) {
              if (!ancestor.nullable) {
                throw new LanceError('INVALID_ARGUMENT', `Struct field ${ancestor.id} is not nullable`);
              }
              outerValidity.set(ancestor.id, false);
              current = undefined;
            } else if (!isStructRecord(nestedValue)) {
              throw new LanceError(
                'INVALID_ARGUMENT',
                `Struct field ${ancestor.id} values must be objects or null`,
              );
            } else {
              outerValidity.set(ancestor.id, true);
              current = nestedValue;
            }
          }
          outerValidityRows.push(map.ancestors.map((ancestor) =>
            outerValidity.get(ancestor.id) ?? true));
          if (current === undefined) {
            keyRows.push(null);
            valueRows.push(null);
            for (const path of map.valueStructLeaves ?? []) {
              structValueRows.get(path.field.id)!.push(null);
              structValidityRows.get(path.field.id)!.push(
                Array.from({ length: path.ancestors.length + 1 }, () => [] as (boolean | undefined)[]),
              );
            }
            continue;
          }
          if (!Object.prototype.hasOwnProperty.call(current, map.field.name)) {
            throw new LanceError(
              'INVALID_ARGUMENT',
              `Struct field ${map.field.parentId} is missing child ${map.field.name}`,
            );
          }
          const mapValue = current[map.field.name];
          if (mapValue === null) {
            if (!map.field.nullable) {
              throw new LanceError('INVALID_ARGUMENT', `Map field ${map.field.id} is not nullable`);
            }
            keyRows.push(null);
            valueRows.push(null);
            for (const path of map.valueStructLeaves ?? []) {
              structValueRows.get(path.field.id)!.push(null);
              structValidityRows.get(path.field.id)!.push(
                Array.from({ length: path.ancestors.length + 1 }, () => [] as (boolean | undefined)[]),
              );
            }
            continue;
          }
          if (!Array.isArray(mapValue)) {
            throw new LanceError('INVALID_ARGUMENT', `Map field ${map.field.id} values must be entry arrays or null`);
          }
          const keys: LancePrimitiveValue[] = [];
          const values: LancePrimitiveColumnValue[] = [];
          const structValues = new Map((map.valueStructLeaves ?? []).map(({ field }) => [
            field.id,
            [] as LancePrimitiveColumnValue[],
          ]));
          const structValidities = new Map((map.valueStructLeaves ?? []).map(({ field, ancestors }) => [
            field.id,
            Array.from({ length: ancestors.length + 1 }, () => [] as (boolean | undefined)[]),
          ]));
          for (const entry of mapValue) {
            let keyValue: unknown;
            let childValue: unknown;
            if (Array.isArray(entry)) {
              if (entry.length !== 2) {
                throw new LanceError('INVALID_ARGUMENT', `Map field ${map.field.id} entries must contain key and value`);
              }
              [keyValue, childValue] = entry;
            } else if (isStructRecord(entry)) {
              if (!Object.prototype.hasOwnProperty.call(entry, map.key.name) ||
                  !Object.prototype.hasOwnProperty.call(entry, map.value.name)) {
                throw new LanceError('INVALID_ARGUMENT', `Map field ${map.field.id} entry is missing key or value`);
              }
              keyValue = entry[map.key.name];
              childValue = entry[map.value.name];
            } else {
              throw new LanceError('INVALID_ARGUMENT', `Map field ${map.field.id} entries must be key/value pairs`);
            }
            if (keyValue === null || (typeof keyValue !== 'string' && typeof keyValue !== 'number' &&
                typeof keyValue !== 'bigint' && typeof keyValue !== 'boolean' &&
                !(keyValue instanceof Uint8Array))) {
              throw new LanceError('INVALID_ARGUMENT', `Map field ${map.field.id} keys must be non-null primitive values`);
            }
            if (map.nestedValue) {
              keys.push(keyValue as LancePrimitiveValue);
              continue;
            }
            const valueIsStruct = map.value.kind === 'parent' && map.value.logicalType === 'struct';
            if (valueIsStruct) {
              if (childValue !== null && !isStructRecord(childValue)) {
                throw new LanceError('INVALID_ARGUMENT', `Map value field ${map.value.id} values must be Struct records or null`);
              }
              if (childValue === null && !map.value.nullable) {
                throw new LanceError('INVALID_ARGUMENT', `Map value field ${map.value.id} is not nullable`);
              }
              for (const path of map.valueStructLeaves ?? []) {
                const layerValidities = new Array<boolean | undefined>(path.ancestors.length + 1);
                const outerToInner = [...path.ancestors].reverse();
                let current: Readonly<Record<string, unknown>> | undefined =
                  childValue === null ? undefined : childValue;
                const rootLayer = path.ancestors.findIndex((ancestor) => ancestor.id === map.value.id);
                if (rootLayer < 0) {
                  throw new LanceError('INTERNAL_ERROR', 'Nested Map Struct path is missing its value field');
                }
                layerValidities[rootLayer + 1] = childValue === null ? false : true;
                for (const ancestor of outerToInner.slice(1)) {
                  if (current === undefined) continue;
                  if (!Object.prototype.hasOwnProperty.call(current, ancestor.name)) {
                    throw new LanceError('INVALID_ARGUMENT', `Map Struct field ${ancestor.parentId} is missing child ${ancestor.name}`);
                  }
                  const nestedValue = current[ancestor.name];
                  const layerIndex = path.ancestors.findIndex((candidate) => candidate.id === ancestor.id) + 1;
                  if (nestedValue === null) {
                    if (!ancestor.nullable) {
                      throw new LanceError('INVALID_ARGUMENT', `Map Struct field ${ancestor.id} is not nullable`);
                    }
                    layerValidities[layerIndex] = false;
                    current = undefined;
                  } else if (!isStructRecord(nestedValue)) {
                    throw new LanceError('INVALID_ARGUMENT', `Map Struct field ${ancestor.id} values must be records or null`);
                  } else {
                    layerValidities[layerIndex] = true;
                    current = nestedValue;
                  }
                }
                let leafValue: LancePrimitiveColumnValue = null;
                if (current !== undefined) {
                  if (!Object.prototype.hasOwnProperty.call(current, path.field.name)) {
                    throw new LanceError('INVALID_ARGUMENT', `Map Struct field ${path.field.parentId} is missing child ${path.field.name}`);
                  }
                  const value = current[path.field.name];
                  if (fixedSizeListType(path.field.logicalType) !== undefined) {
                    leafValue = projectFixedSizeListMapValue(value, path.field);
                  } else {
                    if (value !== null && typeof value !== 'string' && typeof value !== 'number' &&
                        typeof value !== 'bigint' && typeof value !== 'boolean' && !(value instanceof Uint8Array)) {
                      throw new LanceError('INVALID_ARGUMENT', `Map Struct child ${path.field.id} must contain primitive values`);
                    }
                    if (value === null && !path.field.nullable) {
                      throw new LanceError('INVALID_ARGUMENT', `Map Struct child ${path.field.id} is not nullable`);
                    }
                    leafValue = value as LancePrimitiveValue;
                  }
                  layerValidities[0] = leafValue !== null;
                }
                structValues.get(path.field.id)!.push(leafValue);
                for (let layer = 0; layer < layerValidities.length; layer += 1) {
                  structValidities.get(path.field.id)![layer]!.push(layerValidities[layer]);
                }
              }
            } else {
              if (fixedSizeListType(map.value.logicalType) !== undefined) {
                projectFixedSizeListMapValue(childValue, map.value);
              } else if (map.valueListFields !== undefined) {
                if (childValue !== null && !Array.isArray(childValue)) {
                  throw new LanceError('INVALID_ARGUMENT', `Map field ${map.field.id} List values must be arrays or null`);
                }
              } else if (childValue !== null && typeof childValue !== 'string' && typeof childValue !== 'number' &&
                  typeof childValue !== 'bigint' && typeof childValue !== 'boolean' &&
                  !(childValue instanceof Uint8Array)) {
                throw new LanceError('INVALID_ARGUMENT', `Map field ${map.field.id} values must be primitive values or null`);
              }
              if (childValue === null && !map.value.nullable) {
                throw new LanceError('INVALID_ARGUMENT', `Map value field ${map.value.id} is not nullable`);
              }
              values.push(childValue as LancePrimitiveColumnValue);
            }
            keys.push(keyValue as LancePrimitiveValue);
          }
          keyRows.push(keys);
          valueRows.push(values);
          for (const path of map.valueStructLeaves ?? []) {
            structValueRows.get(path.field.id)!.push(structValues.get(path.field.id)!);
            structValidityRows.get(path.field.id)!.push(structValidities.get(path.field.id)!);
          }
        }
        const mapEntryContainers = [
          ...map.ancestors.slice().reverse(),
          map.field,
          map.entries,
        ];
        const keyPages = keyRows.map((row, rowIndex) => version.minor === 3
          ? makePlanarSparseStructuredPage(
            [inputColumn.values[rowIndex]!],
            [],
            map.key,
            [],
            [],
            input.compressionEncoders,
            mapEntryContainers,
          )
          : makeListMiniBlockPage(
            row,
            [map.field],
            map.key,
            version,
            {
              mapEntriesStruct: true,
              outerStructFields: map.ancestors,
              outerStructValidity: outerValidityRows[rowIndex]!,
            },
          ));
        let selectedKeyPages = keyPages;
        if (version.minor === 3) {
          const densePage = makePlanarDenseNestedPage(
            inputColumn.values,
            mapEntryContainers,
            map.key,
            input.compressionEncoders,
          );
          const sparseSize = keyPages.reduce((total, page) => total + serializedPlanarPageSize(page), 0n);
          if (densePage !== undefined && serializedPlanarPageSize(densePage) < sparseSize) {
            selectedKeyPages = [densePage];
          }
        }
        columnsByLeafId.set(map.key.id, { pages: selectedKeyPages });

        if (map.nestedValue) continue;
        const valueContainers = [...mapEntryContainers, ...(map.valueListFields ?? [])];
        if (map.value.kind === 'parent' && map.value.logicalType === 'struct') {
          for (const path of map.valueStructLeaves ?? []) {
            const valueContainers = [
              ...mapEntryContainers,
              ...path.ancestors.slice().reverse(),
            ];
            const valuesByRow = structValueRows.get(path.field.id)!;
            const validityByRow = structValidityRows.get(path.field.id)!;
            const valuePages = valuesByRow.map((row, rowIndex) => version.minor === 3
              ? makePlanarSparseStructuredPage(
                [inputColumn.values[rowIndex]!],
                [],
                path.field,
                [],
                [],
                input.compressionEncoders,
                valueContainers,
              )
              : makeListMiniBlockPage(
                row,
                [map.field],
                path.field,
                version,
                {
                  mapEntriesStruct: true,
                  structFields: path.ancestors,
                  structValidityLayers: validityByRow[rowIndex]!,
                  outerStructFields: map.ancestors,
                  outerStructValidity: outerValidityRows[rowIndex]!,
                },
              ));
            let selectedValuePages = valuePages;
            if (version.minor === 3) {
              const densePage = makePlanarDenseNestedPage(
                inputColumn.values,
                valueContainers,
                path.field,
                input.compressionEncoders,
              );
              const sparseSize = valuePages.reduce((total, page) => total + serializedPlanarPageSize(page), 0n);
              if (densePage !== undefined && serializedPlanarPageSize(densePage) < sparseSize) {
                selectedValuePages = [densePage];
              }
            }
            columnsByLeafId.set(path.field.id, { pages: selectedValuePages });
          }
          continue;
        }

        const valueLeaf = map.valueLeaf;
        if (valueLeaf === undefined) {
          throw new LanceError('INTERNAL_ERROR', `Map field ${map.field.id} has no primitive value leaf`);
        }
        const valuePages = valueRows.map((row, rowIndex) => version.minor === 3
          ? makePlanarSparseStructuredPage(
            [inputColumn.values[rowIndex]!],
            [],
            valueLeaf,
            [],
            [],
            input.compressionEncoders,
            valueContainers,
          )
          : makeListMiniBlockPage(
            row,
            [map.field, ...(map.valueListFields ?? [])],
            valueLeaf,
            version,
            {
              mapEntriesStruct: true,
              outerStructFields: map.ancestors,
              outerStructValidity: outerValidityRows[rowIndex]!,
            },
          ));
        let selectedValuePages = valuePages;
        if (version.minor === 3) {
          const densePage = makePlanarDenseNestedPage(
            inputColumn.values,
            valueContainers,
            valueLeaf,
            input.compressionEncoders,
          );
          const sparseSize = valuePages.reduce((total, page) => total + serializedPlanarPageSize(page), 0n);
          if (densePage !== undefined && serializedPlanarPageSize(densePage) < sparseSize) {
            selectedValuePages = [densePage];
          }
        }
        columnsByLeafId.set(valueLeaf.id, { pages: selectedValuePages });
      }
      for (const path of root.structLists ?? []) {
        if (version.minor === 3 && !isBlobDescriptorField(path.leaf)) {
          const containers = [
            ...path.ancestors.slice().reverse(),
            ...path.listFields,
            ...path.structFields.slice().reverse(),
          ];
          const sparsePages = inputColumn.values.map((rootValue) => makePlanarSparseStructuredPage(
            [rootValue],
            [],
            path.leaf,
            [],
            [],
            input.compressionEncoders,
            containers,
          ));
          let pages = sparsePages;
          const densePage = makePlanarDenseNestedPage(
            inputColumn.values,
            containers,
            path.leaf,
            input.compressionEncoders,
          );
          const sparseSize = sparsePages.reduce(
            (total, page) => total + serializedPlanarPageSize(page),
            0n,
          );
          if (densePage !== undefined && serializedPlanarPageSize(densePage) < sparseSize) {
            pages = [densePage];
          }
          columnsByLeafId.set(path.leaf.id, { pages });
          continue;
        }
        if (isBlobDescriptorField(path.leaf)) {
          const inlinePayloads = inputColumn.inlineBlobPayloadsByFieldPath?.get(
            fieldPathKey(path.leaf, input.schema.fields),
          );
          if (version.major === 2 && version.minor === 3) {
            const structuralPath = [
              ...path.ancestors.slice().reverse(),
              ...path.listFields,
              ...path.structFields.slice().reverse(),
            ];
            const makePlanarPages = (inlineOffset?: bigint) => inputColumn.values.map((rootValue) =>
              makePlanarSparseStructuredPage(
                [rootValue],
                [],
                path.leaf,
                [],
                [],
                input.compressionEncoders,
                structuralPath,
                input.schema.fields,
                inlineOffset,
              ));
            if (inlinePayloads === undefined) {
              columnsByLeafId.set(path.leaf.id, { pages: makePlanarPages() });
            } else {
              columnsByLeafId.set(path.leaf.id, {
                pages: [],
                buffers: [inlinePayloads],
                pagesFromBuffers: (columnBuffers) => {
                  const range = columnBuffers[0];
                  if (range === undefined) {
                    throw new LanceError('INTERNAL_ERROR', 'Inline Blob payload buffer has no file range');
                  }
                  return makePlanarPages(range.offset);
                },
              });
            }
            continue;
          }
          if (inlinePayloads === undefined) {
            columnsByLeafId.set(path.leaf.id, {
              pages: inputColumn.values.map((rootValue) => makeStructListBlobPage(
                rootValue,
                path,
                input.schema.fields,
              )),
            });
          } else {
            columnsByLeafId.set(path.leaf.id, {
              pages: [],
              buffers: [inlinePayloads],
              pagesFromBuffers: (columnBuffers) => {
                const range = columnBuffers[0];
                if (range === undefined) {
                  throw new LanceError('INTERNAL_ERROR', 'Inline Blob payload buffer has no file range');
                }
                return inputColumn.values.map((rootValue) => makeStructListBlobPage(
                  rootValue,
                  path,
                  input.schema.fields,
                  range.offset,
                ));
              },
            });
          }
          continue;
        }
        const outerToInner = [...path.ancestors].reverse();
        columnsByLeafId.set(path.leaf.id, {
          pages: inputColumn.values.map((rootValue) => {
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
                throw new LanceError(
                  'INVALID_ARGUMENT',
                  `Struct field ${ancestor.id} values containing Lists must be objects or null`,
                );
              }
              outerValidity[layerIndex] = true;
              if (index + 1 < outerToInner.length) {
                const child = outerToInner[index + 1]!;
                if (!Object.prototype.hasOwnProperty.call(current, child.name)) {
                  throw new LanceError(
                    'INVALID_ARGUMENT',
                    `Struct field ${ancestor.id} is missing child ${child.name}`,
                  );
                }
                current = current[child.name];
              }
            }

            let value: LancePrimitiveColumnValue = null;
            if (!hiddenByAncestor) {
              if (!isStructRecord(current)) {
                throw new LanceError('INTERNAL_ERROR', 'Visible Struct List path has no parent record');
              }
              if (!Object.prototype.hasOwnProperty.call(current, path.field.name)) {
                throw new LanceError(
                  'INVALID_ARGUMENT',
                  `Struct field ${path.field.parentId} is missing child ${path.field.name}`,
                );
              }
              value = current[path.field.name] as LancePrimitiveColumnValue;
            }
            const extracted = hiddenByAncestor
              ? { value: null, validityLayers: Array.from({ length: path.structFields.length + 1 }, () => []) }
              : extractListStructLeaf(value, path.listFields, path.structFields, path.leaf);
            return makeListMiniBlockPage(
              extracted.value,
              path.listFields,
              path.leaf,
              version,
              {
                ...(path.structFields.length === 0 ? {} : {
                  structFields: path.structFields,
                  structValidityLayers: extracted.validityLayers,
                }),
                outerStructFields: path.ancestors,
                outerStructValidity: outerValidity,
              },
            );
          }),
        });
      }
      continue;
    }
    if (!root.repeated) {
      if (root.fixedSizeList !== undefined) {
        if (version.minor === 3) {
          const rawPage = inputColumn.values.length === 0
            ? undefined
            : makePlanarSparseStructuredPage(
              inputColumn.values,
              [],
              root.leaf,
              [],
              [],
              input.compressionEncoders,
            );
          const pages = rawPage === undefined
            ? []
            : [makePlanarFixedSizeListPage(
              inputColumn.values,
              root.field,
              rawPage,
              input.compressionEncoders,
            )];
          columnsByLeafId.set(root.leaf.id, { pages });
          continue;
        }
        const pages = inputColumn.values.length === 0
          ? []
          : [makeFixedSizeListPage(
            inputColumn.values,
            root.field,
            root.fixedSizeList.dimensions,
            root.fixedSizeList.itemType,
            version,
            undefined,
            undefined,
            input.compressionEncoders,
          )];
        columnsByLeafId.set(root.leaf.id, { pages });
        continue;
      }
      const values: LancePrimitiveValue[] = [];
      for (const value of inputColumn.values) {
        if (Array.isArray(value) || (value !== null && typeof value === 'object' &&
            !(value instanceof Uint8Array))) {
          throw new LanceError('INVALID_ARGUMENT', `Primitive field ${root.field.id} must contain scalar values`);
        }
        values.push(value as LancePrimitiveValue);
      }
      columnsByLeafId.set(root.leaf.id, makeFlatColumnPages(
        root.leaf,
        values,
        version,
        input.compressionEncoders,
      ));
      continue;
    }
    if (root.listBlobs !== undefined) {
      for (const blob of root.listBlobs) {
        const inlinePayloads = inputColumn.inlineBlobPayloadsByFieldPath?.get(
          fieldPathKey(blob.field, input.schema.fields),
        );
        columnsByLeafId.set(blob.field.id, makeListBlobColumnPages(
          inputColumn.values,
          blob,
          input.schema.fields,
          version,
          input.compressionEncoders,
          inlinePayloads,
        ));
      }
      continue;
    }
    const sparsePages = version.minor === 3
      ? inputColumn.values.map((value) => makePlanarSparseStructuredPage(
        [value],
        root.listFields!,
        root.leaf,
        [],
        [],
        input.compressionEncoders,
      ))
      : makeListMiniBlockPages(inputColumn.values, root.listFields!, root.leaf, version);
    let pages = sparsePages;
    if (version.minor === 3) {
      const densePage = makePlanarDenseNestedPage(
        inputColumn.values,
        root.listFields!,
        root.leaf,
        input.compressionEncoders,
      );
      const sparseSize = sparsePages.reduce(
        (total, page) => total + serializedPlanarPageSize(page),
        0n,
      );
      if (densePage !== undefined && serializedPlanarPageSize(densePage) < sparseSize) {
        pages = [densePage];
      }
    }
    columnsByLeafId.set(root.leaf.id, { pages });
  }

  const columns = primitivePhysicalColumnFields(input.schema)
    .map((field) => {
      const column = columnsByLeafId.get(field.id);
      if (column === undefined) {
        throw new LanceError('UNSUPPORTED_FEATURE', `Physical field ${field.id} has no writable column`);
      }
      return {
        pages: column.pages,
        ...(column.buffers === undefined ? {} : { buffers: column.buffers }),
        ...(column.pagesFromBuffers === undefined ? {} : { pagesFromBuffers: column.pagesFromBuffers }),
      };
    });

  return {
    schema: input.schema,
    numRows: BigInt(rowCount),
    columns,
    bufferChecksums: input.bufferChecksums === true,
    ...(input.globalBuffers === undefined ? {} : { globalBuffers: input.globalBuffers }),
    version,
  };
}

/** @internal Keep IVF row addresses and vectors independently readable per partition. */
export function writePartitionedVectorFile(
  input: Omit<WritePrimitiveLanceFileInput, 'columns'>,
  partitions: Iterable<readonly LancePrimitiveColumnInput[]>,
): Uint8Array {
  const columns = input.schema.fields.map(() => ({ pages: [] as LancePageWriteInput[] }));
  let numRows = 0n;
  for (const partition of partitions) {
    const part = preparePrimitiveLanceFileInput({ ...input, columns: partition });
    for (const [index, column] of part.columns.entries()) {
      if (column.buffers?.length || column.pagesFromBuffers) {
        throw new LanceError('INTERNAL_ERROR', 'IVF_FLAT partitions require page-local buffers');
      }
      for (const page of column.pages) columns[index]!.pages.push({ ...page, priority: numRows });
    }
    numRows += part.numRows;
  }
  return writeLanceFile({ ...input, numRows, columns });
}

/** Write a Lance file containing primitive, Struct, FixedSizeList, List, and Map fields. */
export function writePrimitiveLanceFile(input: WritePrimitiveLanceFileInput): Uint8Array {
  return writeLanceFile(preparePrimitiveLanceFileInput(input));
}

/** Emit a primitive Lance file as aligned chunks without collecting its full output. */
export function* writePrimitiveLanceFileChunks(
  input: WritePrimitiveLanceFileInput,
): Generator<Uint8Array, void, void> {
  yield* writeLanceFileChunks(preparePrimitiveLanceFileInput(input));
}

/** Write primitive Lance file chunks sequentially and return the exact output size. */
export function writePrimitiveLanceFileToSink(
  input: WritePrimitiveLanceFileInput,
  writeChunk: LanceFileChunkWriter,
): Promise<bigint> {
  return writeLanceFileToSink(preparePrimitiveLanceFileInput(input), writeChunk);
}
