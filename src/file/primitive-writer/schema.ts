import { LanceError } from '../../errors.js';
import type { LanceFieldDescriptor, LanceSchemaDescriptor } from '../descriptor.js';
import type { LanceCompressionEncoders } from '../compression.js';
import { fixedSizeListItemNullability } from '../fixed-size-list.js';
import type { LanceFileVersion } from '../footer.js';
import { isVariableWidthType, primitiveBitWidth, primitiveByteWidth } from '../primitive-reader.js';
import { MAX_NESTED_REPEATED_FIELD_DEPTH } from '../../structure-limits.js';
import {
  assertPrimitiveType, assertSparseFixedSizeListField, fieldMetadataText, fixedSizeListShape,
  fixedSizeListType, hasPackedStructEncodingMetadata, isBlobDescriptorField, isNullType,
  isPackedStructField,
} from './fields.js';
import { recursiveMapRepeatedDepth } from './map-projection.js';
import type {
  WritableListStructLeaf, WritableNestedBlobPath, WritableNestedPrimitivePath,
  WritablePrimitiveRoot, WritableRecursiveMapNode, WritableStructBlob, WritableStructLeaf,
  WritableStructList, WritableStructMap,
} from './schema-types.js';
import {
  PLANAR_AXIS_DELTA_MODE_METADATA_KEY, PLANAR_BYTE_STREAM_SPLIT_MODE_METADATA_KEY,
  PLANAR_CODECS_METADATA_KEY, PLANAR_GENERAL_COMPRESSION_LEVEL_METADATA_KEY,
  PLANAR_GENERAL_COMPRESSION_METADATA_KEY, planarAxisDeltaMode, planarByteStreamSplitMode,
  planarDictionaryValuesCompressionSettings, planarFixedSizeListScalarType,
  planarGeneralCompressionSettings, planarPcodecSettings, planarUsesCurrentCodecs,
} from './planar/options.js';
import { isPlanarAxisDeltaIntegerType } from './tensor/shape.js';

export function assertSchema(
  schema: LanceSchemaDescriptor,
  version: LanceFileVersion,
  compressionEncoders?: LanceCompressionEncoders,
): readonly WritablePrimitiveRoot[] {
  const fieldIds = new Set<number>();
  const children = new Map<number, LanceFieldDescriptor[]>();
  for (const field of schema.fields) {
    if (fixedSizeListType(field.logicalType) !== undefined) {
      fixedSizeListItemNullability(field.logicalType, field.metadata, 'INVALID_ARGUMENT');
    }
    if (fieldIds.has(field.id)) {
      throw new LanceError('INVALID_ARGUMENT', `Duplicate schema field id ${field.id}`);
    }
    fieldIds.add(field.id);
    if (field.parentId !== -1) {
      const siblings = children.get(field.parentId) ?? [];
      siblings.push(field);
      children.set(field.parentId, siblings);
    }
  }
  const roots = schema.fields.filter((field) => field.parentId === -1);
  const rootFieldIds = new Set(roots.map((field) => field.id));
  for (const field of schema.fields) {
    if (field.parentId !== -1 && !fieldIds.has(field.parentId)) {
      throw new LanceError('INVALID_ARGUMENT', `Field ${field.id} references missing parent ${field.parentId}`);
    }
    if (field.metadata.has(PLANAR_CODECS_METADATA_KEY)) {
      if (version.major !== 2 || version.minor !== 3 || field.kind !== 'leaf') {
        throw new LanceError('UNSUPPORTED_VERSION', 'Planar codec selection requires a Lance 2.3 leaf field');
      }
      planarUsesCurrentCodecs(field);
    }
    const compressionMode = fieldMetadataText(field, PLANAR_GENERAL_COMPRESSION_METADATA_KEY);
    if (compressionMode === 'fsst') {
      if (version.major !== 2 || version.minor < 1) {
        throw new LanceError('UNSUPPORTED_VERSION', 'FSST writing requires stable Lance file version 2.1 or later');
      }
      if (field.kind !== 'leaf' || !isVariableWidthType(field.logicalType)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'FSST compression requires a variable-width leaf field');
      }
      if (fieldMetadataText(field, PLANAR_GENERAL_COMPRESSION_LEVEL_METADATA_KEY) !== undefined) {
        throw new LanceError(
          'INVALID_ARGUMENT',
          'Field metadata lance-encoding:compression-level requires lz4 or zstd compression',
        );
      }
    }
    if (fieldMetadataText(field, PLANAR_GENERAL_COMPRESSION_METADATA_KEY) === 'pcodec') {
      if (version.major !== 2 || version.minor !== 3) {
        throw new LanceError('UNSUPPORTED_VERSION', 'Pcodec writing requires opt-in Lance file version 2.3');
      }
      if (field.kind !== 'leaf') {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Pcodec requires a float scalar or FixedSizeList leaf');
      }
      planarPcodecSettings(field, planarFixedSizeListScalarType(field.logicalType));
    }
    if (field.metadata.has(PLANAR_BYTE_STREAM_SPLIT_MODE_METADATA_KEY)) {
      if (version.major !== 2 || version.minor < 1) {
        throw new LanceError('UNSUPPORTED_VERSION', 'ByteStreamSplit mode metadata requires Lance file version 2.1 or later');
      }
      if (field.kind !== 'leaf') {
        throw new LanceError('INVALID_ARGUMENT', 'ByteStreamSplit mode metadata requires a leaf field');
      }
      const bssMode = planarByteStreamSplitMode(field);
      if (version.minor < 3 && bssMode === 'on' &&
          (fixedSizeListType(field.logicalType) !== undefined || isVariableWidthType(field.logicalType) ||
            isNullType(field.logicalType) || ![32, 64].includes(primitiveBitWidth(field.logicalType)))) {
        throw new LanceError(
          'UNSUPPORTED_FEATURE',
          'Stable ByteStreamSplit mode requires a fixed-width scalar with 32- or 64-bit values',
        );
      }
    }
    if (field.metadata.has(PLANAR_AXIS_DELTA_MODE_METADATA_KEY)) {
      if (version.major !== 2 || version.minor !== 3) {
        throw new LanceError('UNSUPPORTED_VERSION', 'AxisDelta writing requires opt-in Lance file version 2.3');
      }
      if (!rootFieldIds.has(field.id) || field.kind !== 'leaf' ||
          fixedSizeListType(field.logicalType) === undefined) {
        throw new LanceError(
          'INVALID_ARGUMENT',
          `Field metadata lance-encoding:axis-delta on field ${field.id} requires a top-level FixedSizeList tensor`,
        );
      }
      const dimensions: number[] = [];
      let scalarType = field.logicalType;
      while (fixedSizeListType(scalarType) !== undefined) {
        const fixed = fixedSizeListType(scalarType)!;
        dimensions.push(fixed.dimension);
        scalarType = fixed.itemType;
      }
      const mode = planarAxisDeltaMode(field);
      if (mode.kind !== 'off' && mode.axis !== undefined && mode.axis >= dimensions.length) {
        throw new LanceError('INVALID_ARGUMENT', 'AxisDelta axis is outside the tensor dimensions');
      }
      if (mode.kind === 'on' && !isPlanarAxisDeltaIntegerType(scalarType)) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'AxisDelta requires an integer FixedSizeList tensor');
      }
    }
    if (version.major === 2 && version.minor === 3 && field.kind === 'leaf') {
      const usesPcodec = fieldMetadataText(field, PLANAR_GENERAL_COMPRESSION_METADATA_KEY) === 'pcodec';
      const usesFsst = fieldMetadataText(field, PLANAR_GENERAL_COMPRESSION_METADATA_KEY) === 'fsst';
      const generalCompression = usesPcodec || usesFsst ? undefined : planarGeneralCompressionSettings(field);
      if (generalCompression !== undefined) {
        const hasEncoder = generalCompression.scheme === 'lz4'
          ? compressionEncoders?.lz4 !== undefined
          : compressionEncoders?.zstd !== undefined;
        if (!hasEncoder) {
          throw new LanceError(
            'UNSUPPORTED_FEATURE',
            `Writing ${generalCompression.scheme} Planar values requires a compression encoder`,
          );
        }
      }
    }
    if (version.major === 2 && version.minor === 3 && field.kind === 'leaf') {
      planarDictionaryValuesCompressionSettings(field);
    }
    if (hasPackedStructEncodingMetadata(field) && !isPackedStructField(field) &&
        !isBlobDescriptorField(field)) {
      throw new LanceError(
        'INVALID_ARGUMENT',
        `Packed Struct encoding metadata on field ${field.id} requires a root Struct field`,
      );
    }
    if (isPackedStructField(field) && !isBlobDescriptorField(field) &&
        (version.major !== 2 || version.minor < 1)) {
      throw new LanceError('UNSUPPORTED_VERSION', 'Packed Struct writing requires stable Lance file version 2.1 or later');
    }
    if (isBlobDescriptorField(field) && (version.major !== 2 || version.minor < 2)) {
      throw new LanceError('UNSUPPORTED_VERSION', 'Blob v2 descriptors require Lance file version 2.2 or later');
    }
  }

  const validatePackedStructChildren = (parent: LanceFieldDescriptor, depth = 0): void => {
    if (depth > 32) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct nesting exceeds the supported depth');
    }
    const nestedFields = children.get(parent.id) ?? [];
    if (nestedFields.length === 0) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct writing requires at least one child field');
    }
    const childNames = new Set<string>();
    for (const child of nestedFields) {
      if (childNames.has(child.name)) {
        throw new LanceError('INVALID_ARGUMENT', `Packed Struct field ${parent.id} has duplicate child name ${child.name}`);
      }
      childNames.add(child.name);
      if (child.nullable) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct children must be non-nullable');
      }
      if (child.kind === 'leaf') {
        if (fixedSizeListType(child.logicalType) !== undefined) {
          if (version.major !== 2 || (version.minor !== 2 && version.minor !== 3)) {
            throw new LanceError(
              'UNSUPPORTED_FEATURE',
              'Packed Struct FixedSizeList children require Lance 2.2 FullZip or Lance 2.3 Planar pages',
            );
          }
          const { itemType } = fixedSizeListShape(child.logicalType);
          if (isVariableWidthType(itemType)) {
            throw new LanceError(
              'UNSUPPORTED_FEATURE',
              'Packed Struct FixedSizeList children require fixed-width primitive items',
            );
          }
          if (!isNullType(itemType)) primitiveByteWidth(itemType);
          if (version.major === 2 && version.minor === 3 &&
              fieldMetadataText(child, PLANAR_GENERAL_COMPRESSION_METADATA_KEY) === 'pcodec') {
            throw new LanceError(
              'UNSUPPORTED_FEATURE',
              'Pcodec cannot encode a Packed Struct FixedSizeList child per value',
            );
          }
          if (version.major === 2 && (version.minor === 2 || version.minor === 3)) {
            const generalCompression = planarGeneralCompressionSettings(child);
            if (generalCompression !== undefined) {
              const hasEncoder = generalCompression.scheme === 'lz4'
                ? compressionEncoders?.lz4 !== undefined
                : compressionEncoders?.zstd !== undefined;
              if (!hasEncoder) {
                throw new LanceError(
                  'UNSUPPORTED_FEATURE',
                  `Writing ${generalCompression.scheme} PackedStruct FixedSizeList values requires a compression encoder`,
                );
              }
            }
          }
          continue;
        }
        if ((children.get(child.id)?.length ?? 0) > 0 || isNullType(child.logicalType)) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct leaves must be supported primitive fields');
        }
        assertPrimitiveType(child);
        if (version.major === 2 && version.minor === 1 && isVariableWidthType(child.logicalType)) {
          throw new LanceError(
            'UNSUPPORTED_FEATURE',
            'Lance 2.1 Packed Struct pages require fixed-width primitive children',
          );
        }
        if (version.major === 2 && version.minor === 3) {
          const generalCompression = planarGeneralCompressionSettings(child);
          if (generalCompression !== undefined) {
            const hasEncoder = generalCompression.scheme === 'lz4'
              ? compressionEncoders?.lz4 !== undefined
              : compressionEncoders?.zstd !== undefined;
            if (!hasEncoder) {
              throw new LanceError(
                'UNSUPPORTED_FEATURE',
                `Writing ${generalCompression.scheme} PackedStruct child values requires a compression encoder`,
              );
            }
          }
        } else if (version.major === 2 && version.minor === 2 && isVariableWidthType(child.logicalType)) {
          const generalCompression = planarGeneralCompressionSettings(child);
          if (generalCompression !== undefined) {
            const hasEncoder = generalCompression.scheme === 'lz4'
              ? compressionEncoders?.lz4 !== undefined
              : compressionEncoders?.zstd !== undefined;
            if (!hasEncoder) {
              throw new LanceError(
                'UNSUPPORTED_FEATURE',
                `Writing ${generalCompression.scheme} PackedStruct child values requires a compression encoder`,
              );
            }
          }
        }
      } else if (child.kind === 'parent' && child.logicalType === 'struct') {
        if (version.major === 2 && version.minor === 1) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Nested Packed Struct children require Lance 2.2 FullZip pages');
        }
        validatePackedStructChildren(child, depth + 1);
      } else {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Packed Struct children must be primitive leaves or nested Structs');
      }
    }
  };

  const collectStructBlobs = (
    parent: LanceFieldDescriptor,
    ancestors: readonly LanceFieldDescriptor[],
  ): WritableStructBlob[] => {
    const currentAncestors = [parent, ...ancestors];
    const nestedFields = children.get(parent.id) ?? [];
    const blobs: WritableStructBlob[] = [];
    for (const child of nestedFields) {
      if (isBlobDescriptorField(child)) {
        validatePackedStructChildren(child);
        blobs.push({ field: child, ancestors: currentAncestors });
      } else if (child.kind === 'parent' && child.logicalType === 'struct') {
        blobs.push(...collectStructBlobs(child, currentAncestors));
      }
    }
    return blobs;
  };

  const collectNestedBlobPaths = (root: LanceFieldDescriptor): WritableNestedBlobPath[] => {
    const paths: WritableNestedBlobPath[] = [];
    const visit = (
      field: LanceFieldDescriptor,
      containers: readonly LanceFieldDescriptor[],
      depth: number,
    ): void => {
      if (depth > 64) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Nested Blob paths exceed the supported schema depth');
      }
      if (isBlobDescriptorField(field)) {
        let seenList = false;
        let seenStructAfterList = false;
        const interleaved = containers.some((container) => {
          if (container.kind === 'repeated') {
            const matched = seenStructAfterList;
            seenList = true;
            return matched;
          }
          if (seenList && container.kind === 'parent' && container.logicalType === 'struct') {
            seenStructAfterList = true;
          }
          return false;
        });
        if (interleaved) paths.push({ field, containers });
        return;
      }
      if ((field.kind !== 'parent' || field.logicalType !== 'struct') &&
          (field.kind !== 'repeated' ||
            (field.logicalType !== 'list' && field.logicalType !== 'large_list'))) {
        return;
      }
      if (field.kind === 'repeated' && (children.get(field.id)?.length ?? 0) !== 1) {
        throw new LanceError('INVALID_ARGUMENT', `List field ${field.id} must have exactly one child`);
      }
      const nextContainers = [...containers, field];
      for (const child of children.get(field.id) ?? []) {
        visit(child, nextContainers, depth + 1);
      }
    };
    visit(root, [], 0);
    return paths;
  };

  const collectNestedPrimitivePaths = (
    root: LanceFieldDescriptor,
    initialContainers: readonly LanceFieldDescriptor[] = [],
    allowFixedSizeListLeaves = false,
  ): WritableNestedPrimitivePath[] => {
    const paths: WritableNestedPrimitivePath[] = [];
    const visit = (
      field: LanceFieldDescriptor,
      containers: readonly LanceFieldDescriptor[],
      depth: number,
    ): void => {
      if (depth > 64) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Nested primitive paths exceed the supported schema depth');
      }
      if (isBlobDescriptorField(field)) {
        if (containers.filter((container) =>
          container.kind === 'repeated' && container.logicalType === 'map').length > 1) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Nested Map Blob values are not supported in this path');
        }
        return;
      }
      if (field.kind === 'leaf') {
        let seenList = false;
        let seenStructAfterList = false;
        const interleaved = containers.some((container) => {
          if (container.kind === 'repeated') {
            const matched = seenStructAfterList;
            seenList = true;
            return matched;
          }
          if (seenList && container.kind === 'parent' && container.logicalType === 'struct') {
            seenStructAfterList = true;
          }
          return false;
        });
        let seenListBeforeMap = false;
        let mapNestedInList = false;
        for (const container of containers) {
          if (container.kind !== 'repeated') continue;
          if (container.logicalType === 'list' || container.logicalType === 'large_list') {
            seenListBeforeMap = true;
          } else if (container.logicalType === 'map' && seenListBeforeMap) {
            mapNestedInList = true;
          }
        }
        const nestedPath = interleaved || mapNestedInList;
        const fixedSizeList = fixedSizeListType(field.logicalType);
        if (fixedSizeList !== undefined || isNullType(field.logicalType)) {
          if (nestedPath && fixedSizeList !== undefined && !allowFixedSizeListLeaves) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Nested Map values require supported primitive leaves');
          }
          if (fixedSizeList !== undefined && allowFixedSizeListLeaves) {
            assertSparseFixedSizeListField(field, version);
            if (nestedPath) paths.push({ field, containers });
          } else if (isNullType(field.logicalType) && nestedPath) {
            paths.push({ field, containers });
          }
          return;
        }
        assertPrimitiveType(field);
        if (nestedPath) {
          if (containers.filter((container) => container.kind === 'repeated').length > MAX_NESTED_REPEATED_FIELD_DEPTH) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Interleaved primitive paths exceed the supported nesting depth');
          }
          paths.push({ field, containers });
        }
        return;
      }
      if (field.kind === 'repeated' && field.logicalType === 'map') {
        if (version.major !== 2 || version.minor < 2) {
          throw new LanceError('UNSUPPORTED_VERSION', 'Map fields require stable Lance file version 2.2');
        }
        const entries = (children.get(field.id) ?? [])[0];
        const entryChildren = entries === undefined ? [] : children.get(entries.id) ?? [];
        const key = entryChildren[0];
        const value = entryChildren[1];
        if ((children.get(field.id)?.length ?? 0) !== 1 ||
            entries?.kind !== 'parent' || entries.logicalType !== 'struct' ||
            entries.nullable || entryChildren.length !== 2 ||
            key?.kind !== 'leaf' || key.name !== 'key' || key.nullable ||
            (children.get(key.id)?.length ?? 0) > 0 ||
            key.logicalType === 'null' || fixedSizeListType(key.logicalType) !== undefined ||
            value?.name !== 'value') {
          throw new LanceError('INVALID_ARGUMENT', `Map field ${field.id} must contain one non-nullable key/value Struct`);
        }
        assertPrimitiveType(key);
        visit(key, [...containers, field, entries], depth + 1);
        visit(value, [...containers, field, entries], depth + 1);
        return;
      }
      if ((field.kind !== 'parent' || field.logicalType !== 'struct') &&
          (field.kind !== 'repeated' ||
            (field.logicalType !== 'list' && field.logicalType !== 'large_list'))) {
        return;
      }
      if (field.kind === 'repeated' && (children.get(field.id)?.length ?? 0) !== 1) {
        throw new LanceError('INVALID_ARGUMENT', `List field ${field.id} must have exactly one child`);
      }
      const nextContainers = [...containers, field];
      for (const child of children.get(field.id) ?? []) {
        visit(child, nextContainers, depth + 1);
      }
    };
    visit(root, initialContainers, 0);
    return paths;
  };

  const hasValueThroughNestedList = (
    root: LanceFieldDescriptor,
    throughList = false,
  ): boolean => {
    const visit = (field: LanceFieldDescriptor, throughList: boolean, depth: number): boolean => {
      if (depth > 64) return false;
      if (isBlobDescriptorField(field) || field.kind === 'leaf') return throughList;
      if (field.kind === 'repeated' && field.logicalType === 'map') return throughList;
      if ((field.kind !== 'parent' || field.logicalType !== 'struct') &&
          (field.kind !== 'repeated' ||
            (field.logicalType !== 'list' && field.logicalType !== 'large_list'))) {
        return false;
      }
      const nextThroughList = throughList || field.kind === 'repeated';
      return (children.get(field.id) ?? []).some((child) => visit(child, nextThroughList, depth + 1));
    };
    return (children.get(root.id) ?? []).some((child) => visit(child, throughList, 1));
  };
  const assertNestedBlobVersion = (paths: readonly WritableNestedBlobPath[]): void => {
    if (paths.length === 0) return;
    if (version.major !== 2 || version.minor < 2) {
      throw new LanceError('UNSUPPORTED_VERSION', 'Nested Blob paths require Lance file version 2.2 or later');
    }
  };
  const assertNestedPrimitiveVersion = (paths: readonly WritableNestedPrimitivePath[]): void => {
    if (paths.length === 0) return;
    if (version.major !== 2 || version.minor < 1) {
      throw new LanceError('UNSUPPORTED_VERSION', 'Interleaved primitive paths require Lance file version 2.1 or later');
    }
  };

  const collectStructLeaves = (
    parent: LanceFieldDescriptor,
    ancestors: readonly LanceFieldDescriptor[],
  ): WritableStructLeaf[] => {
    const currentAncestors = [parent, ...ancestors];
    const nestedFields = children.get(parent.id) ?? [];
    if (nestedFields.length === 0) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Empty Struct fields are not supported by this writer');
    }
    const leaves: WritableStructLeaf[] = [];
    for (const child of nestedFields) {
      if (isBlobDescriptorField(child)) continue;
      if (child.kind === 'leaf') {
        if ((children.get(child.id)?.length ?? 0) > 0) {
          throw new LanceError('INVALID_ARGUMENT', `Primitive Struct child ${child.id} cannot have children`);
        }
        const fixedSizeList = fixedSizeListType(child.logicalType);
        if (fixedSizeList === undefined) {
          assertPrimitiveType(child);
        } else {
          const scalarType = fixedSizeListShape(child.logicalType).itemType;
          if (version.minor < 3 && isVariableWidthType(scalarType)) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList Struct children require supported primitive items');
          }
          if (!isNullType(scalarType) && !isVariableWidthType(scalarType)) primitiveByteWidth(scalarType);
        }
        leaves.push({ field: child, ancestors: currentAncestors });
      } else if (child.kind === 'parent' && child.logicalType === 'struct') {
        leaves.push(...collectStructLeaves(child, currentAncestors));
      } else if (child.kind === 'repeated' &&
          (child.logicalType === 'map' || child.logicalType === 'list' || child.logicalType === 'large_list')) {
        continue;
      } else {
        throw new LanceError(
          'UNSUPPORTED_FEATURE',
          'Struct writing supports nested Structs with primitive leaves',
        );
      }
    }
    return leaves;
  };

  const collectStructMaps = (
    parent: LanceFieldDescriptor,
    ancestors: readonly LanceFieldDescriptor[],
  ): WritableStructMap[] => {
    const currentAncestors = [parent, ...ancestors];
    const nestedFields = children.get(parent.id) ?? [];
    const maps: WritableStructMap[] = [];
    for (const child of nestedFields) {
      if (isBlobDescriptorField(child)) continue;
      if (child.kind === 'parent' && child.logicalType === 'struct') {
        maps.push(...collectStructMaps(child, currentAncestors));
        continue;
      }
      if (child.kind !== 'repeated' || child.logicalType !== 'map') {
        if (child.kind === 'leaf' || child.kind === 'repeated' &&
            (child.logicalType === 'list' || child.logicalType === 'large_list')) continue;
        throw new LanceError(
          'UNSUPPORTED_FEATURE',
          'Struct Map fields require primitive scalar or nested primitive List values',
        );
      }
      if (version.major !== 2 || version.minor < 2) {
        throw new LanceError('UNSUPPORTED_VERSION', 'Map fields require stable Lance file version 2.2');
      }
      const entries = children.get(child.id)?.[0];
      const entryChildren = entries === undefined ? [] : children.get(entries.id) ?? [];
      const key = entryChildren[0];
      const value = entryChildren[1];
      if (children.get(child.id)?.length !== 1 || entries?.kind !== 'parent' ||
          entries.logicalType !== 'struct' || entries.nullable || entryChildren.length !== 2 ||
          key?.kind !== 'leaf' || key.name !== 'key' || key.nullable ||
          value === undefined || value.name !== 'value' ||
          (children.get(key.id)?.length ?? 0) !== 0 || key.logicalType === 'null' ||
          fixedSizeListType(key.logicalType) !== undefined) {
        throw new LanceError(
          'UNSUPPORTED_FEATURE',
          'Map fields nested in Structs require primitive scalar keys and supported values',
        );
      }
      assertPrimitiveType(key);
      let valueLeaf: LanceFieldDescriptor | undefined;
      let valueListFields: LanceFieldDescriptor[] | undefined;
      let valueStructLeaves: WritableStructLeaf[] | undefined;
      let nestedValue = value.kind === 'repeated' && value.logicalType === 'map';
      if (value.kind === 'repeated' && !nestedValue) {
        let item = value;
        for (let depth = 0; depth < MAX_NESTED_REPEATED_FIELD_DEPTH; depth += 1) {
          const items = children.get(item.id) ?? [];
          if (items.length !== 1) break;
          const child = items[0]!;
          if (child.kind === 'parent' && child.logicalType === 'struct' ||
              child.kind === 'repeated' && child.logicalType === 'map') {
            nestedValue = true;
            break;
          }
          if (child.kind !== 'repeated') break;
          item = child;
        }
      }
      if (nestedValue) {
        if (collectNestedPrimitivePaths(value, [child, entries], true).length === 0) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Nested Map values require primitive leaves');
        }
      } else if (value.kind === 'leaf') {
        if ((children.get(value.id)?.length ?? 0) !== 0) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Map values in Structs require supported primitive values');
        }
        if (fixedSizeListType(value.logicalType) !== undefined) assertSparseFixedSizeListField(value, version);
        else assertPrimitiveType(value);
        valueLeaf = value;
      } else if (value.kind === 'repeated') {
        valueListFields = [];
        let current = value;
        for (let depth = 0; depth < MAX_NESTED_REPEATED_FIELD_DEPTH; depth += 1) {
          if (current.kind !== 'repeated' ||
              (current.logicalType !== 'list' && current.logicalType !== 'large_list')) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Map values in Structs support nested primitive Lists');
          }
          valueListFields.push(current);
          const listChildren = children.get(current.id) ?? [];
          if (listChildren.length !== 1) {
            throw new LanceError('UNSUPPORTED_FEATURE', `List field ${current.id} must have exactly one child`);
          }
          const listChild = listChildren[0]!;
          if (listChild.kind === 'leaf') {
            if ((children.get(listChild.id)?.length ?? 0) !== 0) {
              throw new LanceError('UNSUPPORTED_FEATURE', 'Map List values in Structs require primitive leaves');
            }
            if (fixedSizeListType(listChild.logicalType) !== undefined) assertSparseFixedSizeListField(listChild, version);
            else assertPrimitiveType(listChild);
            valueLeaf = listChild;
            break;
          }
          if (listChild.kind !== 'repeated' || depth === MAX_NESTED_REPEATED_FIELD_DEPTH - 1) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Map values in Structs exceed the supported nesting depth');
          }
          current = listChild;
        }
        if (valueLeaf === undefined) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Map values in Structs require a primitive scalar List leaf');
        }
      } else if (value.kind === 'parent' && value.logicalType === 'struct') {
        if (isBlobDescriptorField(value)) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Map Struct values in Structs require primitive leaves');
        }
        valueStructLeaves = collectStructLeaves(value, []);
        const nestedPrimitivePaths = collectNestedPrimitivePaths(value, [child, entries], true);
        if (valueStructLeaves.length === 0 && nestedPrimitivePaths.length === 0) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Map Struct values require at least one primitive leaf');
        }
        for (const path of valueStructLeaves) {
          if (fixedSizeListType(path.field.logicalType) !== undefined) {
            assertSparseFixedSizeListField(path.field, version);
          } else {
            assertPrimitiveType(path.field);
          }
        }
      } else {
        throw new LanceError(
          'UNSUPPORTED_FEATURE',
          'Map fields nested in Structs require primitive scalar, List, or Struct values',
        );
      }
      if (valueLeaf === undefined && valueStructLeaves === undefined && !nestedValue) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Map fields in Structs require a supported primitive value leaf');
      }
      maps.push({
        field: child,
        entries,
        key,
        value,
        ...(valueLeaf === undefined ? {} : { valueLeaf }),
        ...(valueListFields === undefined ? {} : { valueListFields }),
        ...(valueStructLeaves === undefined || valueStructLeaves.length === 0 ? {} : { valueStructLeaves }),
        ...(nestedValue ? { nestedValue } : {}),
        ancestors: currentAncestors,
      });
    }
    return maps;
  };

  const collectRecursiveMap = (
    mapField: LanceFieldDescriptor,
    parentPath: readonly LanceFieldDescriptor[],
    allowMapsInValueLists = false,
    parentRepeatedPath: readonly LanceFieldDescriptor[] = [],
    parentContainers: readonly LanceFieldDescriptor[] = [],
  ): WritableRecursiveMapNode => {
    if (mapField.kind !== 'repeated' || mapField.logicalType !== 'map') {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map values require nested Map fields');
    }
    if (version.major !== 2 || version.minor < 2) {
      throw new LanceError('UNSUPPORTED_VERSION', 'Map fields require stable Lance file version 2.2');
    }
    const mapChildren = children.get(mapField.id) ?? [];
    const entries = mapChildren[0];
    if (mapChildren.length !== 1 || entries?.kind !== 'parent' ||
        entries.logicalType !== 'struct' || entries.nullable) {
      throw new LanceError('INVALID_ARGUMENT', `Map field ${mapField.id} requires one non-nullable entries Struct`);
    }
    const entryChildren = children.get(entries.id) ?? [];
    const key = entryChildren[0];
    const value = entryChildren[1];
    if (entryChildren.length !== 2 || key?.kind !== 'leaf' || key.name !== 'key' ||
        value === undefined || value.name !== 'value' || key.nullable ||
        (children.get(key.id)?.length ?? 0) > 0) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Maps require a non-nullable primitive key and one value field');
    }
    if (isNullType(key.logicalType)) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map keys require supported scalar types');
    }
    assertPrimitiveType(key);
    const path = [...parentPath, mapField];
    const repeatedPath = [...parentRepeatedPath, mapField];
    const containers = [...parentContainers, mapField, entries];
    if (repeatedPath.length > MAX_NESTED_REPEATED_FIELD_DEPTH) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map nesting exceeds the supported depth');
    }
    let childMap: WritableRecursiveMapNode | undefined;
    let childMapListFields: LanceFieldDescriptor[] | undefined;
    let valueListFields: LanceFieldDescriptor[] | undefined;
    let valueLeaf: LanceFieldDescriptor | undefined;
    let valueBlob: LanceFieldDescriptor | undefined;
    let valueStructLeaves: WritableStructLeaf[] | undefined;
    let valueStructNestedPrimitives: WritableNestedPrimitivePath[] | undefined;
    if (value.kind === 'repeated' && value.logicalType === 'map') {
      childMap = collectRecursiveMap(value, path, allowMapsInValueLists, repeatedPath, containers);
    } else if (value.kind === 'parent' && value.logicalType === 'struct' && isBlobDescriptorField(value)) {
      validatePackedStructChildren(value);
      valueBlob = value;
    } else if (value.kind === 'parent' && value.logicalType === 'struct') {
      valueStructLeaves = collectStructLeaves(value, []);
      const directLeafIds = new Set(valueStructLeaves.map((path) => path.field.id));
      valueStructNestedPrimitives = collectNestedPrimitivePaths(value, containers, true)
        .filter((path) => !directLeafIds.has(path.field.id));
      if (valueStructLeaves.length === 0 && valueStructNestedPrimitives.length === 0) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map Struct values require primitive leaves');
      }
    } else if (value.kind === 'leaf') {
        if ((children.get(value.id)?.length ?? 0) > 0) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map values require supported primitive leaves');
      }
      if (fixedSizeListType(value.logicalType) !== undefined) assertSparseFixedSizeListField(value, version);
      else assertPrimitiveType(value);
      valueLeaf = value;
    } else if (value.kind === 'repeated') {
      valueListFields = [];
      let current = value;
      for (let depth = 0; depth < MAX_NESTED_REPEATED_FIELD_DEPTH; depth += 1) {
        if (current.kind !== 'repeated' ||
            (current.logicalType !== 'list' && current.logicalType !== 'large_list')) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map value path uses an unsupported repeated field');
        }
        valueListFields.push(current);
        const currentChildren = children.get(current.id) ?? [];
        if (currentChildren.length !== 1) {
          throw new LanceError('UNSUPPORTED_FEATURE', `Recursive Map value List ${current.id} must have one child`);
        }
        const child = currentChildren[0]!;
        if (child.kind === 'leaf') {
          if ((children.get(child.id)?.length ?? 0) > 0) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map List values require supported primitive leaves');
          }
          if (fixedSizeListType(child.logicalType) !== undefined) assertSparseFixedSizeListField(child, version);
          else assertPrimitiveType(child);
          valueLeaf = child;
          break;
        }
        if (child.kind === 'parent' && child.logicalType === 'struct' && isBlobDescriptorField(child)) {
          validatePackedStructChildren(child);
          valueBlob = child;
          break;
        }
        if (child.kind === 'parent' && child.logicalType === 'struct') {
          valueStructNestedPrimitives = collectNestedPrimitivePaths(
            child, [...containers, ...valueListFields], true,
          );
          if (valueStructNestedPrimitives.length === 0) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map List Struct values require primitive leaves');
          }
          valueListFields = undefined;
          break;
        }
        if (child.kind === 'repeated' && child.logicalType === 'map') {
          if (!allowMapsInValueLists) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Maps nested in List values are not supported in this context');
          }
          childMapListFields = valueListFields;
          childMap = collectRecursiveMap(
            child,
            path,
            allowMapsInValueLists,
            [...repeatedPath, ...valueListFields],
            [...containers, ...valueListFields],
          );
          valueListFields = undefined;
          break;
        }
        if (child.kind !== 'repeated' || depth === MAX_NESTED_REPEATED_FIELD_DEPTH - 1) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map values exceed the supported nesting depth');
        }
        current = child;
      }
      if (valueLeaf === undefined && valueBlob === undefined && childMap === undefined &&
          valueStructNestedPrimitives === undefined) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map values require a primitive or Blob List leaf');
      }
    } else {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map values require nested Maps or primitive Lists');
    }
    if (repeatedPath.length + (valueListFields?.length ?? 0) > MAX_NESTED_REPEATED_FIELD_DEPTH) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Recursive Map paths exceed the supported nesting depth');
    }
    return {
      field: mapField,
      entries,
      key,
      value,
      path,
      repeatedPath,
      ...(valueListFields === undefined ? {} : { valueListFields }),
      ...(childMapListFields === undefined ? {} : { childMapListFields }),
      ...(valueLeaf === undefined ? {} : { valueLeaf }),
      ...(valueStructLeaves === undefined ? {} : { valueStructLeaves }),
      ...(valueStructNestedPrimitives === undefined || valueStructNestedPrimitives.length === 0
        ? {} : { valueStructNestedPrimitives }),
      ...(valueBlob === undefined ? {} : { valueBlob }),
      ...(childMap === undefined ? {} : { childMap }),
    };
  };

  const collectStructLists = (
    parent: LanceFieldDescriptor,
    ancestors: readonly LanceFieldDescriptor[],
  ): WritableStructList[] => {
    const currentAncestors = [parent, ...ancestors];
    const nestedFields = children.get(parent.id) ?? [];
    const lists: WritableStructList[] = [];
    for (const child of nestedFields) {
      if (isBlobDescriptorField(child)) continue;
      if (child.kind === 'parent' && child.logicalType === 'struct') {
        lists.push(...collectStructLists(child, currentAncestors));
        continue;
      }
      if (child.kind !== 'repeated' ||
          (child.logicalType !== 'list' && child.logicalType !== 'large_list')) {
        if (child.kind === 'leaf' || child.kind === 'repeated' && child.logicalType === 'map') continue;
        throw new LanceError('UNSUPPORTED_FEATURE', 'Struct Lists require nested List fields with supported primitive items');
      }
      if (version.major !== 2 || version.minor < 1) {
        throw new LanceError('UNSUPPORTED_VERSION', 'Lists nested in Structs require stable Lance file version 2.1 or later');
      }
      const listFields: LanceFieldDescriptor[] = [];
      let current = child;
      let leaf: LanceFieldDescriptor | undefined;
      let itemStruct: LanceFieldDescriptor | undefined;
      let nestedMapPath = false;
      for (let depth = 0; depth < 5; depth += 1) {
        if (current.kind !== 'repeated' ||
            (current.logicalType !== 'list' && current.logicalType !== 'large_list')) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Struct Lists require nested List fields with primitive items');
        }
        listFields.push(current);
        const currentChildren = children.get(current.id) ?? [];
        if (currentChildren.length !== 1) {
          throw new LanceError('UNSUPPORTED_FEATURE', `List field ${current.id} must have exactly one child`);
        }
        const listChild = currentChildren[0]!;
        if (listChild.kind === 'leaf') {
          if ((children.get(listChild.id)?.length ?? 0) > 0) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Struct Lists require supported primitive items');
          }
          if (fixedSizeListType(listChild.logicalType) !== undefined) {
            assertSparseFixedSizeListField(listChild, version);
          } else {
            assertPrimitiveType(listChild);
          }
          leaf = listChild;
          break;
        }
        if (listChild.kind === 'parent' && listChild.logicalType === 'struct') {
          itemStruct = listChild;
          break;
        }
        if (listChild.kind === 'repeated' && listChild.logicalType === 'map') {
          nestedMapPath = true;
          break;
        }
        if (listChild.kind !== 'repeated' || depth === 4) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Struct Lists support nested Lists through five levels');
        }
        current = listChild;
      }
      if (nestedMapPath) continue;
      if (itemStruct !== undefined) {
        if (isBlobDescriptorField(itemStruct)) {
          lists.push({
            field: child,
            listFields,
            leaf: itemStruct,
            structFields: [],
            ancestors: currentAncestors,
          });
          continue;
        }
        const structLeaves = collectStructLeaves(itemStruct, []);
        const structBlobs = collectStructBlobs(itemStruct, []);
        if (structLeaves.length === 0 && structBlobs.length === 0 &&
            hasValueThroughNestedList(itemStruct, true)) {
          continue;
        }
        if (structLeaves.length === 0 && structBlobs.length === 0) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Struct List items require supported primitive leaves or Blob descriptors');
        }
        for (const path of structLeaves) {
          lists.push({
            field: child,
            listFields,
            leaf: path.field,
            structFields: path.ancestors,
            ancestors: currentAncestors,
          });
        }
        for (const path of structBlobs) {
          lists.push({
            field: child,
            listFields,
            leaf: path.field,
            structFields: path.ancestors,
            ancestors: currentAncestors,
          });
        }
        continue;
      }
      if (leaf === undefined) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Struct Lists require a primitive or Struct item within five List levels');
      }
      lists.push({ field: child, listFields, leaf, structFields: [], ancestors: currentAncestors });
    }
    return lists;
  };

  const writableRoots = roots.map((field): WritablePrimitiveRoot => {
    const childFields = children.get(field.id) ?? [];
    if (field.kind === 'leaf') {
      if (childFields.length > 0) {
        throw new LanceError('INVALID_ARGUMENT', `Primitive field ${field.id} cannot have children`);
      }
      const fixedSizeList = fixedSizeListType(field.logicalType);
      if (fixedSizeList !== undefined) {
        const shape = fixedSizeListShape(field.logicalType);
        const scalarType = shape.itemType;
        if (version.minor < 3 && isVariableWidthType(scalarType)) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList writer requires supported primitive items');
        }
        if (!isNullType(scalarType) && !isVariableWidthType(scalarType)) primitiveByteWidth(scalarType);
        return { field, leaf: field, repeated: false, fixedSizeList: shape };
      }
      assertPrimitiveType(field);
      return { field, leaf: field, repeated: false };
    }
    if (field.kind === 'parent' && field.logicalType === 'struct') {
      if (isPackedStructField(field)) {
        validatePackedStructChildren(field);
        return { field, leaf: field, repeated: false, packedStructFields: childFields };
      }
      const structBlobs = collectStructBlobs(field, []);
      const nestedBlobs = collectNestedBlobPaths(field);
      const nestedPrimitives = collectNestedPrimitivePaths(field, [], version.minor === 3);
      assertNestedBlobVersion(nestedBlobs);
      assertNestedPrimitiveVersion(nestedPrimitives);
      return {
        field,
        leaf: field,
        repeated: false,
        structLeaves: collectStructLeaves(field, []),
        ...(structBlobs.length === 0 ? {} : { structBlobs }),
        ...(nestedBlobs.length === 0 ? {} : { nestedBlobs }),
        ...(nestedPrimitives.length === 0 ? {} : { nestedPrimitives }),
        structMaps: collectStructMaps(field, []),
        structLists: collectStructLists(field, []),
      };
    }
    if (field.kind !== 'repeated') {
      throw new LanceError('UNSUPPORTED_FEATURE', 'Primitive writer requires leaf, struct, list, or Map root fields');
    }
    if (field.logicalType === 'map') {
      if (version.major !== 2 || version.minor < 2) {
        throw new LanceError('UNSUPPORTED_VERSION', 'Map fields require stable Lance file version 2.2');
      }
      const entries = childFields[0];
      if (childFields.length !== 1 || entries?.kind !== 'parent' ||
          entries.logicalType !== 'struct' || entries.nullable) {
        throw new LanceError('INVALID_ARGUMENT', `Map field ${field.id} requires one non-nullable entries Struct`);
      }
      const entryChildren = children.get(entries.id) ?? [];
      const key = entryChildren[0];
      const value = entryChildren[1];
      if (entryChildren.length !== 2 || key?.kind !== 'leaf' || key.name !== 'key' ||
          value === undefined || value.name !== 'value' || key.nullable ||
          (children.get(key.id)?.length ?? 0) > 0) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Map fields require a non-nullable primitive key and one value field');
      }
      if (key.logicalType === 'null') {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Map keys require a supported scalar type');
      }
      assertPrimitiveType(key);
      let valueLeaf: LanceFieldDescriptor | undefined;
      let valueListFields: LanceFieldDescriptor[] | undefined;
      let valueStructLeaves: WritableStructLeaf[] | undefined;
      let valueListStructLeaves: WritableListStructLeaf[] | undefined;
      let valueListBlob: LanceFieldDescriptor | undefined;
      let valueStructNestedPrimitives: WritableNestedPrimitivePath[] | undefined;
      let recursiveMap: WritableRecursiveMapNode | undefined;
      let valueBlob: LanceFieldDescriptor | undefined;
      if (value.kind === 'repeated' && value.logicalType === 'map') {
        recursiveMap = collectRecursiveMap(field, [], true);
      } else if (value.kind === 'leaf') {
        if ((children.get(value.id)?.length ?? 0) > 0) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Map values require supported scalar or nested-list types');
        }
        if (fixedSizeListType(value.logicalType) !== undefined) assertSparseFixedSizeListField(value, version);
        else assertPrimitiveType(value);
        valueLeaf = value;
      } else if (value.kind === 'parent' && value.logicalType === 'struct') {
        if (isBlobDescriptorField(value)) {
          validatePackedStructChildren(value);
          valueBlob = value;
        } else {
          valueStructLeaves = collectStructLeaves(value, []);
          valueStructNestedPrimitives = collectNestedPrimitivePaths(value, [field, entries], true);
          if (valueStructLeaves.length === 0 && valueStructNestedPrimitives.length === 0) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Map Struct values require at least one primitive leaf');
          }
          for (const path of valueStructLeaves) {
            if (fixedSizeListType(path.field.logicalType) !== undefined) {
              assertSparseFixedSizeListField(path.field, version);
            } else {
              assertPrimitiveType(path.field);
            }
          }
        }
      } else if (value.kind === 'repeated') {
        valueListFields = [];
        let current = value;
        for (let depth = 0; depth < MAX_NESTED_REPEATED_FIELD_DEPTH; depth += 1) {
          if (current.kind !== 'repeated' ||
              (current.logicalType !== 'list' && current.logicalType !== 'large_list')) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Map values support nested primitive lists');
          }
          valueListFields.push(current);
          const currentChildren = children.get(current.id) ?? [];
          if (currentChildren.length !== 1) {
            throw new LanceError('UNSUPPORTED_FEATURE', `Map value list ${current.id} must have exactly one child`);
          }
          const child = currentChildren[0]!;
          if (child.kind === 'leaf') {
            if ((children.get(child.id)?.length ?? 0) > 0) {
              throw new LanceError('UNSUPPORTED_FEATURE', 'Map list values require supported primitive items');
            }
            if (fixedSizeListType(child.logicalType) !== undefined) assertSparseFixedSizeListField(child, version);
            else assertPrimitiveType(child);
            valueLeaf = child;
            break;
          }
          if (child.kind === 'parent' && child.logicalType === 'struct') {
            if (isBlobDescriptorField(child)) {
              validatePackedStructChildren(child);
              valueListBlob = child;
              break;
            }
            const structLeaves = collectStructLeaves(child, []);
            const directLeafIds = new Set(structLeaves.map((path) => path.field.id));
            valueStructNestedPrimitives = collectNestedPrimitivePaths(
              child, [field, entries, ...valueListFields], true,
            ).filter((path) => !directLeafIds.has(path.field.id));
            if (structLeaves.length === 0 && valueStructNestedPrimitives.length === 0) {
              throw new LanceError('UNSUPPORTED_FEATURE', 'Map List Struct values require supported primitive leaves');
            }
            for (const path of structLeaves) {
              if (fixedSizeListType(path.field.logicalType) !== undefined) {
                assertSparseFixedSizeListField(path.field, version);
              } else {
                assertPrimitiveType(path.field);
              }
            }
            valueListStructLeaves = structLeaves.map((path) => ({
              listFields: valueListFields!,
              field: path.field,
              structFields: path.ancestors,
            }));
            break;
          }
          if (child.kind === 'repeated' && child.logicalType === 'map') {
            recursiveMap = collectRecursiveMap(field, [], true);
            valueListFields = undefined;
            break;
          }
          if (child.kind !== 'repeated' || depth === MAX_NESTED_REPEATED_FIELD_DEPTH - 1) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'Map values exceed the supported nesting depth');
          }
          current = child;
        }
        if (recursiveMap === undefined && valueLeaf === undefined &&
            valueListBlob === undefined && valueListStructLeaves === undefined) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'Map values require a primitive scalar or nested primitive lists');
        }
      } else {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Map values support primitive scalars or nested primitive lists');
      }
        if (recursiveMap === undefined && valueLeaf === undefined && valueBlob === undefined &&
            valueListBlob === undefined && valueStructLeaves === undefined && valueListStructLeaves === undefined) {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Map values require a primitive scalar or nested primitive lists');
      }
      return {
        field,
        leaf: key,
        repeated: false,
        mapFields: {
          entries,
          key,
          value,
          ...(recursiveMap === undefined ? {} : { recursiveMap }),
          ...(valueBlob === undefined ? {} : { valueBlob }),
          ...(valueListBlob === undefined ? {} : { valueListBlob }),
          ...(valueLeaf === undefined ? {} : { valueLeaf }),
          ...(valueListFields === undefined ? {} : { valueListFields }),
          ...(valueStructLeaves === undefined ? {} : { valueStructLeaves }),
          ...(valueListStructLeaves === undefined ? {} : { valueListStructLeaves }),
          ...(valueStructNestedPrimitives === undefined ? {} : { valueStructNestedPrimitives }),
        },
      };
    }
    const listFields: LanceFieldDescriptor[] = [];
    let current = field;
    for (let depth = 0; depth < MAX_NESTED_REPEATED_FIELD_DEPTH; depth += 1) {
      if (current.kind !== 'repeated' ||
          (current.logicalType !== 'list' && current.logicalType !== 'large_list')) {
        throw new LanceError('UNSUPPORTED_FEATURE', `Field ${current.id} is not a supported list container`);
      }
      listFields.push(current);
      const currentChildren = children.get(current.id) ?? [];
      if (currentChildren.length !== 1) {
        throw new LanceError('UNSUPPORTED_FEATURE', `List field ${current.id} must have exactly one child`);
      }
      const child = currentChildren[0]!;
      if (child.kind === 'leaf') {
        if ((children.get(child.id)?.length ?? 0) > 0) {
          throw new LanceError('INVALID_ARGUMENT', `Primitive list child ${child.id} cannot have children`);
        }
        const childFixedSizeList = fixedSizeListType(child.logicalType);
        if (childFixedSizeList !== undefined) {
          let itemType = child.logicalType;
          while (fixedSizeListType(itemType) !== undefined) {
            itemType = fixedSizeListType(itemType)!.itemType;
          }
          if (!isNullType(itemType) && !isVariableWidthType(itemType)) primitiveByteWidth(itemType);
        } else if (!isNullType(child.logicalType)) {
          assertPrimitiveType(child);
        }
        return { field, leaf: child, repeated: true, listFields };
      }
      if (child.kind === 'parent' && child.logicalType === 'struct') {
        if (isBlobDescriptorField(child)) {
          if (version.major !== 2 || version.minor < 2) {
            throw new LanceError('UNSUPPORTED_VERSION', 'Blob v2 descriptors require Lance file version 2.2 or later');
          }
          validatePackedStructChildren(child);
          return {
            field,
            leaf: child,
            repeated: true,
            listFields,
            listBlobs: [{ listFields, field: child, structFields: [] }],
          };
        }
        if (version.major !== 2 || version.minor < 1) {
          throw new LanceError('UNSUPPORTED_VERSION', 'List fields with Struct items require stable Lance file version 2.1 or later');
        }
        const structLeaves = collectStructLeaves(child, []);
        const structBlobs = collectStructBlobs(child, []);
        const nestedPrimitives = collectNestedPrimitivePaths(field, [], version.minor === 3);
        assertNestedPrimitiveVersion(nestedPrimitives);
        if (structLeaves.length === 0 && structBlobs.length === 0) {
          const nestedBlobs = collectNestedBlobPaths(field);
          assertNestedBlobVersion(nestedBlobs);
          if (structLeaves.length !== 0 || structBlobs.length !== 0 ||
              nestedBlobs.length === 0 && nestedPrimitives.length === 0) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'List Struct items require supported primitive leaves or Blob descriptors');
          }
          return {
            field,
            leaf: nestedBlobs[0]?.field ?? nestedPrimitives[0]!.field,
            repeated: true,
            listFields,
            ...(nestedBlobs.length === 0 ? {} : { nestedBlobs }),
            nestedPrimitives,
          };
        }
        const nestedBlobs = collectNestedBlobPaths(field);
        assertNestedBlobVersion(nestedBlobs);
        return {
          field,
          leaf: structLeaves[0]?.field ?? structBlobs[0]!.field,
          repeated: true,
          listFields,
          listStructLeaves: structLeaves.map((path) => ({
            listFields,
            field: path.field,
            structFields: path.ancestors,
          })),
          ...(structBlobs.length === 0 ? {} : {
            listBlobs: structBlobs.map((path) => ({
              listFields,
              field: path.field,
              structFields: path.ancestors,
            })),
          }),
          ...(nestedBlobs.length === 0 ? {} : { nestedBlobs }),
          ...(nestedPrimitives.length === 0 ? {} : { nestedPrimitives }),
        };
      }
      if (child.kind === 'repeated' && child.logicalType === 'map') {
        if (version.major !== 2 || version.minor < 2) {
          throw new LanceError('UNSUPPORTED_VERSION', 'Map fields require stable Lance file version 2.2');
        }
        const mapChildren = children.get(child.id) ?? [];
        const entries = mapChildren[0];
        const entryChildren = entries === undefined ? [] : children.get(entries.id) ?? [];
        const key = entryChildren[0];
        const value = entryChildren[1];
        if (mapChildren.length !== 1 || entries?.kind !== 'parent' ||
            entries.logicalType !== 'struct' || entries.nullable || entryChildren.length !== 2 ||
            key?.kind !== 'leaf' || key.name !== 'key' || key.nullable ||
            value === undefined || value.name !== 'value' ||
            (children.get(key.id)?.length ?? 0) !== 0 ||
            key.logicalType === 'null' || fixedSizeListType(key.logicalType) !== undefined) {
          throw new LanceError(
            'UNSUPPORTED_FEATURE',
            'Lists of Maps require primitive scalar keys in one non-nullable entries Struct',
          );
        }
        assertPrimitiveType(key);
        if ((value.kind === 'parent' && value.logicalType === 'struct' ||
            value.kind === 'repeated' &&
            (value.logicalType === 'list' || value.logicalType === 'large_list')) &&
            collectNestedPrimitivePaths(value, [child, entries], true).length > 0) {
          const nestedPrimitives = collectNestedPrimitivePaths(field, [], true);
          assertNestedPrimitiveVersion(nestedPrimitives);
          return { field, leaf: key, repeated: true, listFields, nestedPrimitives };
        }
        const valueListFields: LanceFieldDescriptor[] = [];
        let valueLeaf: LanceFieldDescriptor | undefined;
        let valueBlob: LanceFieldDescriptor | undefined;
        let valueListBlob: LanceFieldDescriptor | undefined;
        let valueStructLeaves: WritableStructLeaf[] | undefined;
        let recursiveMap: WritableRecursiveMapNode | undefined;
        if (value.kind === 'leaf') {
          if ((children.get(value.id)?.length ?? 0) !== 0) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'List Map values require supported primitive values');
          }
          if (fixedSizeListType(value.logicalType) !== undefined) assertSparseFixedSizeListField(value, version);
          else assertPrimitiveType(value);
          valueLeaf = value;
        } else if (value.kind === 'parent' && value.logicalType === 'struct') {
          if (isBlobDescriptorField(value)) {
            validatePackedStructChildren(value);
            valueBlob = value;
          } else {
            const structLeaves = collectStructLeaves(value, []);
            if (structLeaves.length === 0) {
              throw new LanceError('UNSUPPORTED_FEATURE', 'List Map Struct values require primitive leaves');
            }
            for (const path of structLeaves) {
              if (fixedSizeListType(path.field.logicalType) !== undefined) {
                assertSparseFixedSizeListField(path.field, version);
              } else {
                assertPrimitiveType(path.field);
              }
            }
            valueStructLeaves = structLeaves;
          }
        } else if (value.kind === 'repeated' && value.logicalType === 'map') {
          recursiveMap = collectRecursiveMap(child, [], true);
        } else if (value.kind === 'repeated') {
          let currentValue = value;
          let foundValueLeaf = false;
          for (let valueDepth = 0; valueDepth < MAX_NESTED_REPEATED_FIELD_DEPTH; valueDepth += 1) {
            if (currentValue.kind !== 'repeated' ||
                (currentValue.logicalType !== 'list' && currentValue.logicalType !== 'large_list')) {
              throw new LanceError('UNSUPPORTED_FEATURE', 'List Map values support nested primitive Lists');
            }
            valueListFields.push(currentValue);
            const valueChildren = children.get(currentValue.id) ?? [];
            if (valueChildren.length !== 1) {
              throw new LanceError('UNSUPPORTED_FEATURE', `List Map value field ${currentValue.id} must have one child`);
            }
            const valueChild = valueChildren[0]!;
            if (valueChild.kind === 'leaf') {
              if ((children.get(valueChild.id)?.length ?? 0) !== 0) {
                throw new LanceError('UNSUPPORTED_FEATURE', 'List Map values require supported primitive leaves');
              }
              if (fixedSizeListType(valueChild.logicalType) !== undefined) {
                assertSparseFixedSizeListField(valueChild, version);
              } else {
                assertPrimitiveType(valueChild);
              }
              valueLeaf = valueChild;
              foundValueLeaf = true;
              break;
            }
            if (valueChild.kind === 'parent' && valueChild.logicalType === 'struct') {
              if (isBlobDescriptorField(valueChild)) {
                validatePackedStructChildren(valueChild);
                valueListBlob = valueChild;
                foundValueLeaf = true;
                break;
              }
              const structLeaves = collectStructLeaves(valueChild, []);
              if (structLeaves.length === 0) {
                throw new LanceError('UNSUPPORTED_FEATURE', 'List Map List Struct values require primitive leaves');
              }
              for (const path of structLeaves) {
                if (fixedSizeListType(path.field.logicalType) !== undefined) {
                  assertSparseFixedSizeListField(path.field, version);
                } else {
                  assertPrimitiveType(path.field);
                }
              }
              valueStructLeaves = structLeaves;
              foundValueLeaf = true;
              break;
            }
            if (valueChild.kind !== 'repeated' || valueDepth === MAX_NESTED_REPEATED_FIELD_DEPTH - 1) {
              throw new LanceError('UNSUPPORTED_FEATURE', 'List Map values exceed the supported nesting depth');
            }
            currentValue = valueChild;
          }
          if (!foundValueLeaf) {
            throw new LanceError('UNSUPPORTED_FEATURE', 'List Map values require a supported primitive or Struct leaf');
          }
        } else {
          throw new LanceError('UNSUPPORTED_FEATURE', 'List Map values require primitive scalars, Lists, or Structs');
        }
        if (valueLeaf === undefined && valueBlob === undefined && valueListBlob === undefined &&
            valueStructLeaves === undefined && recursiveMap === undefined) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'List Map values require a primitive scalar leaf');
        }
        const mapRepeatedDepth = recursiveMap === undefined
          ? 1 + valueListFields.length
          : recursiveMapRepeatedDepth(recursiveMap);
        if (listFields.length + mapRepeatedDepth > MAX_NESTED_REPEATED_FIELD_DEPTH) {
          throw new LanceError('UNSUPPORTED_FEATURE', 'List Map paths exceed the supported nesting depth');
        }
        return {
          field,
          leaf: key,
          repeated: true,
          listFields,
          listMapFields: {
            mapField: child,
            entries,
            key,
            value,
            valueListFields,
            ...(valueBlob === undefined ? {} : { valueBlob }),
            ...(valueListBlob === undefined ? {} : { valueListBlob }),
            ...(valueLeaf === undefined ? {} : { valueLeaf }),
            ...(valueStructLeaves === undefined ? {} : { valueStructLeaves }),
            ...(recursiveMap === undefined ? {} : { recursiveMap }),
          },
        };
      }
      if (child.kind !== 'repeated') {
        throw new LanceError('UNSUPPORTED_FEATURE', 'Nested list children must be Lists, primitives, or Structs');
      }
      current = child;
    }
    throw new LanceError(
      'UNSUPPORTED_FEATURE',
      `Stable list writing supports nesting through ${MAX_NESTED_REPEATED_FIELD_DEPTH} levels`,
    );
  });
  const representedFields = new Set<number>();
  const markBlobField = (field: LanceFieldDescriptor): void => {
    representedFields.add(field.id);
    for (const child of children.get(field.id) ?? []) markBlobField(child);
  };
  const markNestedBlobPaths = (paths: readonly WritableNestedBlobPath[]): void => {
    for (const path of paths) {
      for (const container of path.containers) representedFields.add(container.id);
      markBlobField(path.field);
    }
  };
  const markNestedPrimitivePaths = (paths: readonly WritableNestedPrimitivePath[]): void => {
    for (const path of paths) {
      for (const container of path.containers) representedFields.add(container.id);
      representedFields.add(path.field.id);
    }
  };
  for (const root of writableRoots) {
    if (root.mapFields !== undefined) {
      representedFields.add(root.field.id);
      representedFields.add(root.mapFields.entries.id);
      representedFields.add(root.mapFields.key.id);
      if (root.mapFields.recursiveMap !== undefined) {
        const markRecursiveMapFields = (node: WritableRecursiveMapNode): void => {
          representedFields.add(node.field.id);
          representedFields.add(node.entries.id);
          representedFields.add(node.key.id);
          for (const listField of node.childMapListFields ?? []) representedFields.add(listField.id);
          if (node.childMap === undefined) {
            representedFields.add(node.value.id);
            for (const listField of node.valueListFields ?? []) representedFields.add(listField.id);
            if (node.valueBlob !== undefined) markBlobField(node.valueBlob);
            else if (node.valueStructLeaves !== undefined) {
              for (const path of node.valueStructLeaves) {
                representedFields.add(path.field.id);
                for (const ancestor of path.ancestors) representedFields.add(ancestor.id);
              }
            } else representedFields.add((node.valueLeaf ?? node.value).id);
            markNestedPrimitivePaths(node.valueStructNestedPrimitives ?? []);
          } else {
            markRecursiveMapFields(node.childMap);
          }
        };
        markRecursiveMapFields(root.mapFields.recursiveMap);
      } else if (root.mapFields.valueStructLeaves !== undefined) {
        representedFields.add(root.mapFields.value.id);
        for (const path of root.mapFields.valueStructLeaves) {
          representedFields.add(path.field.id);
          for (const ancestor of path.ancestors) representedFields.add(ancestor.id);
        }
      } else if (root.mapFields.valueBlob !== undefined) {
        markNestedBlobPaths([{ field: root.mapFields.valueBlob, containers: [] }]);
      } else if (root.mapFields.valueListBlob !== undefined) {
        representedFields.add(root.mapFields.value.id);
        for (const listField of root.mapFields.valueListFields ?? []) representedFields.add(listField.id);
        markBlobField(root.mapFields.valueListBlob);
      } else if (root.mapFields.valueListStructLeaves !== undefined) {
        representedFields.add(root.mapFields.value.id);
        for (const listField of root.mapFields.valueListFields ?? []) representedFields.add(listField.id);
        for (const path of root.mapFields.valueListStructLeaves) {
          representedFields.add(path.field.id);
          for (const structField of path.structFields) representedFields.add(structField.id);
        }
      } else if (root.mapFields.valueListFields === undefined) {
        representedFields.add(root.mapFields.value.id);
      } else {
        for (const listField of root.mapFields.valueListFields) representedFields.add(listField.id);
        representedFields.add(root.mapFields.valueLeaf!.id);
      }
      markNestedPrimitivePaths(root.mapFields.valueStructNestedPrimitives ?? []);
    } else if (root.listMapFields !== undefined) {
      for (const listField of root.listFields ?? []) representedFields.add(listField.id);
      representedFields.add(root.listMapFields.mapField.id);
      representedFields.add(root.listMapFields.entries.id);
      representedFields.add(root.listMapFields.key.id);
      if (root.listMapFields.recursiveMap !== undefined) {
        const markRecursiveMapFields = (node: WritableRecursiveMapNode): void => {
          representedFields.add(node.field.id);
          representedFields.add(node.entries.id);
          representedFields.add(node.key.id);
          for (const listField of node.childMapListFields ?? []) representedFields.add(listField.id);
          if (node.childMap === undefined) {
            representedFields.add(node.value.id);
            for (const listField of node.valueListFields ?? []) representedFields.add(listField.id);
            if (node.valueBlob !== undefined) markBlobField(node.valueBlob);
            else if (node.valueStructLeaves !== undefined) {
              for (const path of node.valueStructLeaves) {
                representedFields.add(path.field.id);
                for (const ancestor of path.ancestors) representedFields.add(ancestor.id);
              }
            } else representedFields.add((node.valueLeaf ?? node.value).id);
            markNestedPrimitivePaths(node.valueStructNestedPrimitives ?? []);
          } else markRecursiveMapFields(node.childMap);
        };
        markRecursiveMapFields(root.listMapFields.recursiveMap);
      } else if (root.listMapFields.valueBlob !== undefined) {
        markNestedBlobPaths([{ field: root.listMapFields.valueBlob, containers: [] }]);
      } else if (root.listMapFields.valueListBlob !== undefined) {
        representedFields.add(root.listMapFields.value.id);
        for (const listField of root.listMapFields.valueListFields) representedFields.add(listField.id);
        markBlobField(root.listMapFields.valueListBlob);
      } else if (root.listMapFields.valueStructLeaves !== undefined) {
        representedFields.add(root.listMapFields.value.id);
        for (const listField of root.listMapFields.valueListFields) representedFields.add(listField.id);
        for (const path of root.listMapFields.valueStructLeaves) {
          representedFields.add(path.field.id);
          for (const ancestor of path.ancestors) representedFields.add(ancestor.id);
        }
      } else {
        for (const listField of root.listMapFields.valueListFields) representedFields.add(listField.id);
        representedFields.add(root.listMapFields.valueLeaf!.id);
      }
    } else if (root.listFields !== undefined) {
      for (const listField of root.listFields) representedFields.add(listField.id);
      if (root.listBlobs !== undefined) {
        const markBlobFields = (field: LanceFieldDescriptor): void => {
          representedFields.add(field.id);
          for (const child of children.get(field.id) ?? []) markBlobFields(child);
        };
        for (const blob of root.listBlobs) {
          for (const structField of blob.structFields) representedFields.add(structField.id);
          markBlobFields(blob.field);
        }
      }
      if (root.listStructLeaves === undefined && root.listBlobs === undefined) {
        representedFields.add(root.leaf.id);
      } else if (root.listStructLeaves !== undefined) {
        for (const path of root.listStructLeaves) {
          representedFields.add(path.field.id);
          for (const structField of path.structFields) representedFields.add(structField.id);
        }
      }
      markNestedBlobPaths(root.nestedBlobs ?? []);
      markNestedPrimitivePaths(root.nestedPrimitives ?? []);
    } else {
      representedFields.add(root.field.id);
      if (root.packedStructFields !== undefined) {
        const markPackedStructField = (field: LanceFieldDescriptor): void => {
          representedFields.add(field.id);
          if (field.kind === 'parent' && field.logicalType === 'struct') {
            for (const child of children.get(field.id) ?? []) markPackedStructField(child);
          }
        };
        for (const field of root.packedStructFields) markPackedStructField(field);
      } else if (root.structLeaves === undefined) representedFields.add(root.leaf.id);
      else {
        for (const leaf of root.structLeaves) {
          representedFields.add(leaf.field.id);
          for (const ancestor of leaf.ancestors) representedFields.add(ancestor.id);
        }
      }
      for (const map of root.structMaps ?? []) {
        representedFields.add(map.field.id);
        representedFields.add(map.entries.id);
        representedFields.add(map.key.id);
        representedFields.add(map.value.id);
        for (const listField of map.valueListFields ?? []) representedFields.add(listField.id);
        if (map.valueLeaf !== undefined) representedFields.add(map.valueLeaf.id);
        for (const path of map.valueStructLeaves ?? []) {
          representedFields.add(path.field.id);
          for (const ancestor of path.ancestors) representedFields.add(ancestor.id);
        }
        for (const ancestor of map.ancestors) representedFields.add(ancestor.id);
      }
      for (const list of root.structLists ?? []) {
        for (const ancestor of list.ancestors) representedFields.add(ancestor.id);
        for (const listField of list.listFields) representedFields.add(listField.id);
        representedFields.add(list.leaf.id);
        for (const structField of list.structFields) representedFields.add(structField.id);
        if (isBlobDescriptorField(list.leaf)) {
          const markBlobChildren = (field: LanceFieldDescriptor): void => {
            representedFields.add(field.id);
            for (const child of children.get(field.id) ?? []) markBlobChildren(child);
          };
          for (const child of children.get(list.leaf.id) ?? []) markBlobChildren(child);
        }
      }
      for (const blob of root.structBlobs ?? []) {
        representedFields.add(blob.field.id);
        for (const ancestor of blob.ancestors) representedFields.add(ancestor.id);
        const markBlobChildren = (field: LanceFieldDescriptor): void => {
          representedFields.add(field.id);
          for (const child of children.get(field.id) ?? []) markBlobChildren(child);
        };
        for (const child of children.get(blob.field.id) ?? []) markBlobChildren(child);
      }
      markNestedBlobPaths(root.nestedBlobs ?? []);
      markNestedPrimitivePaths(root.nestedPrimitives ?? []);
    }
  }
  if (representedFields.size !== schema.fields.length) {
    throw new LanceError('UNSUPPORTED_FEATURE', 'Primitive writer schema contains an unsupported nested field');
  }
  return writableRoots;
}
