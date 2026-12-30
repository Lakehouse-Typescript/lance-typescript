import { LanceError } from '../../errors.js';
import { createFsstEncoder } from '../fsst.js';
import type { LanceFieldDescriptor } from '../descriptor.js';
import type { LanceCompressionEncoders } from '../compression.js';
import type { LanceFileVersion } from '../footer.js';
import { DEFAULT_MAX_MATERIALIZED_PAGE_ROWS } from '../reader.js';
import {
  isVariableWidthType, primitiveByteWidth, type LancePrimitiveValue,
} from '../primitive-reader.js';
import type { LanceBufferRange } from '../writer.js';
import { PAGE_LAYOUT_TYPE } from './page-layout.js';
import type { LancePrimitiveColumnValue } from './types.js';
import { bytesEqual, fixedSizeListShape, fixedSizeListType, isNullType } from './fields.js';
import { encodeScalar, encodeVariableScalar } from './scalar.js';
import {
  makeConstantPage, makeConstantPagesWithDefinitionLevels, splitConstantPage,
} from './constant-page.js';
import { encodeMiniBlockPage } from './mini-block/page.js';
import { encodeStableMiniBlockPage } from './mini-block/stable.js';
import { encodeVariableMiniBlockPage } from './mini-block/variable.js';
import {
  encodeVariableDictionaryMiniBlockPage, encodedMiniBlockPageSize,
} from './mini-block/variable-dictionary.js';
import {
  makeFixedBinaryFullZipPage, makeVariableFullZipPage, needsWideFixedBinaryFullZip,
} from './full-zip/variable.js';
import { makeFixedSizeListPage } from './fixed-size-list-pages.js';
import { planarByteStreamSplitMode } from './planar/options.js';
import { makePlanarFlatColumnPages } from './planar/flat.js';
import { makePlanarFixedSizeListPage } from './tensor/page.js';
import { makePlanarSparseStructuredPage } from './nested/sparse.js';

export function makeFlatColumnPages(
  field: LanceFieldDescriptor,
  values: readonly LancePrimitiveValue[],
  version: LanceFileVersion,
  compressionEncoders?: LanceCompressionEncoders,
): LanceColumnWriteInputShape {
  if (version.minor === 3) return makePlanarFlatColumnPages(field, values, compressionEncoders);
  if (values.length === 0) return { pages: [] };
  if (isNullType(field.logicalType)) {
    if (values.some((value) => value !== null)) {
      throw new LanceError('INVALID_ARGUMENT', 'Null fields can contain only null values');
    }
    return { pages: splitConstantPage(makeConstantPage(BigInt(values.length))) };
  }

  const nullCount = values.reduce<number>((count, value) => count + (value === null ? 1 : 0), 0);
  if (nullCount > 0) {
    if (!field.nullable) {
      throw new LanceError('INVALID_ARGUMENT', `Field ${field.id} is not nullable`);
    }
    if (nullCount === values.length) {
      return { pages: splitConstantPage(makeConstantPage(BigInt(values.length))) };
    }
  }

  const variable = isVariableWidthType(field.logicalType);
  const encoded = values.map((value) => value === null
    ? null
    : variable
      ? encodeVariableScalar(value, field.logicalType)
      : encodeScalar(value, field.logicalType));
  if (needsWideFixedBinaryFullZip(field.logicalType)) {
    return { pages: [makeFixedBinaryFullZipPage(encoded, primitiveByteWidth(field.logicalType))] };
  }
  if (variable) {
    const fsst = createFsstEncoder(encoded.filter((value): value is Uint8Array => value !== null));
    const useFullZip = encoded.some((value) => value !== null && value!.byteLength >= 256);
    let page: ReturnType<typeof makeConstantPage>;
    if (useFullZip) {
      const plain = makeVariableFullZipPage(encoded, field.logicalType);
      const compressed = fsst === undefined
        ? undefined
        : makeVariableFullZipPage(encoded, field.logicalType, undefined, undefined, fsst);
      page = compressed !== undefined &&
        encodedMiniBlockPageSize(compressed, values.length) < encodedMiniBlockPageSize(plain, values.length)
        ? compressed
        : plain;
    } else {
      const plain = encodeVariableMiniBlockPage(encoded, field.logicalType, version);
      const dictionary = encodeVariableDictionaryMiniBlockPage(
        encoded,
        field,
        version,
        compressionEncoders,
      );
      const compressed = fsst === undefined
        ? undefined
        : encodeVariableMiniBlockPage(encoded, field.logicalType, version, undefined, undefined, fsst);
      let selected = plain;
      for (const candidate of [dictionary, compressed]) {
        if (candidate !== undefined &&
          encodedMiniBlockPageSize(candidate, values.length) < encodedMiniBlockPageSize(selected, values.length)) {
          selected = candidate;
        }
      }
      page = {
        numRows: BigInt(values.length),
        priority: 0n,
        typeUrl: PAGE_LAYOUT_TYPE,
        encoding: selected.encoding,
        buffers: selected.buffers,
      };
    }
    return {
      pages: [page],
    };
  }
  const firstScalar = encoded[0];
  if (
    version.minor === 2 &&
    field.logicalType !== 'bool' &&
    planarByteStreamSplitMode(field) !== 'on' &&
    nullCount === 0 &&
    firstScalar !== null &&
    firstScalar !== undefined &&
    firstScalar.byteLength <= 32 &&
    encoded.every((value) => value !== null && bytesEqual(value, firstScalar))
  ) {
    return { pages: splitConstantPage(makeConstantPage(BigInt(values.length), firstScalar)) };
  }
  const page = version.major === 2 && version.minor >= 1
    ? encodeStableMiniBlockPage(encoded, field, version, undefined, undefined, compressionEncoders)
    : encodeMiniBlockPage(encoded, field.logicalType, version);
  return {
    pages: [{
      numRows: BigInt(values.length),
      priority: 0n,
      typeUrl: PAGE_LAYOUT_TYPE,
      encoding: page.encoding,
      buffers: page.buffers,
    }],
  };
}

export interface LanceColumnWriteInputShape {
  readonly pages: ReturnType<typeof makeConstantPage>[];
  readonly buffers?: readonly Uint8Array[];
  readonly pagesFromBuffers?: (columnBuffers: readonly LanceBufferRange[]) => ReturnType<typeof makeConstantPage>[];
}

export function makeStructLeafColumnPages(
  field: LanceFieldDescriptor,
  values: readonly LancePrimitiveColumnValue[],
  validityLayers: readonly (readonly (boolean | undefined)[])[],
  nullableLayers: readonly boolean[],
  version: LanceFileVersion,
  compressionEncoders?: LanceCompressionEncoders,
): LanceColumnWriteInputShape {
  if (validityLayers.length !== nullableLayers.length || validityLayers.length === 0 ||
      validityLayers.some((layer) => layer.length !== values.length)) {
    throw new LanceError('INTERNAL_ERROR', 'Struct validity layers do not match their child values');
  }
  if (values.length === 0) return { pages: [] };
  const fixedSizeList = fixedSizeListType(field.logicalType);
  const hasNullLayers = validityLayers.map((validities, index) => {
    const hasNull = validities.some((validity) => validity === false);
    if (hasNull && !nullableLayers[index]) {
      throw new LanceError(
        'INVALID_ARGUMENT',
        `Struct child ${field.id} has a null in a non-nullable path layer`,
      );
    }
    return hasNull;
  });
  const hasNullableStructAncestor = nullableLayers.slice(1).some(Boolean);
  const layers = hasNullLayers.map((hasNull) => hasNull ? 3 as const : 1 as const);
  const definitions = values.map((_, row) => {
    let definition = 0;
    for (let layer = 0; layer < layers.length; layer += 1) {
      if (layers[layer] === 3) definition += 1;
      if (validityLayers[layer]![row] === false) return definition;
    }
    return 0;
  });
  if (fixedSizeList !== undefined) {
    const shape = fixedSizeListShape(field.logicalType);
    if (version.minor === 3) {
      const leadingValidityLayers: boolean[][] = [];
      for (let layerIndex = validityLayers.length - 1; layerIndex >= 1; layerIndex -= 1) {
        leadingValidityLayers.push(validityLayers[layerIndex]!.map((validity) => validity !== false));
      }
      const rawPage = makePlanarSparseStructuredPage(
        values,
        [],
        field,
        leadingValidityLayers,
        [],
        compressionEncoders,
      );
      return {
        pages: [hasNullableStructAncestor || validityLayers.length > 2
          ? rawPage
          : makePlanarFixedSizeListPage(values, field, rawPage, compressionEncoders)],
      };
    }
    const fixedSizeListRows = values.map((value, row) => {
      if (value !== null || field.nullable ||
          !validityLayers.slice(1).some((layer) => layer[row] === false)) {
        return value;
      }
      return new Array<LancePrimitiveColumnValue>(shape.dimensions[0]!).fill(null);
    });
    return {
      pages: [makeFixedSizeListPage(
        fixedSizeListRows,
        field,
        shape.dimensions,
        shape.itemType,
        version,
        definitions,
        layers,
        compressionEncoders,
      )],
    };
  }
  if (version.minor === 3) {
    const sparseValidityLayers: boolean[][] = [];
    for (let layerIndex = validityLayers.length - 1; layerIndex >= 1; layerIndex -= 1) {
      sparseValidityLayers.push(validityLayers[layerIndex]!.map((validity) => validity !== false));
    }
    const leafValidity = validityLayers[0]!.map((validity) => validity !== false);
    if (isNullType(field.logicalType)) {
      const pages: ReturnType<typeof makeConstantPage>[] = [];
      for (let start = 0; start < values.length; start += DEFAULT_MAX_MATERIALIZED_PAGE_ROWS) {
        const end = Math.min(start + DEFAULT_MAX_MATERIALIZED_PAGE_ROWS, values.length);
        pages.push(makePlanarSparseStructuredPage(
          values.slice(start, end),
          [],
          field,
          sparseValidityLayers.map((layer) => layer.slice(start, end)),
          [leafValidity.slice(start, end)],
          compressionEncoders,
        ));
      }
      return { pages };
    }
    return {
      pages: [makePlanarSparseStructuredPage(
        values,
        [],
        field,
        sparseValidityLayers,
        [leafValidity],
        compressionEncoders,
      )],
    };
  }
  // A nullable leaf still needs its Struct layers when it contains nulls.
  // Upstream readers use the full path to interpret its definition levels.
  if (!hasNullableStructAncestor && !values.some((value) => value === null)) {
    return makeFlatColumnPages(
      field,
      values as readonly LancePrimitiveValue[],
      version,
      compressionEncoders,
    );
  }
  if (definitions.some((definition, row) => definition === 0 && values[row] === null)) {
    throw new LanceError('INTERNAL_ERROR', 'Struct child null values have no nullable definition layer');
  }
  if (isNullType(field.logicalType)) {
    if (values.some((value) => value !== null)) {
      throw new LanceError('INVALID_ARGUMENT', 'Null Struct children can contain only null values');
    }
    return {
      pages: makeConstantPagesWithDefinitionLevels(layers, definitions, version),
    };
  }
  const scalarValues = values as readonly LancePrimitiveValue[];
  const encoded = scalarValues.map((value) => value === null
    ? null
    : isVariableWidthType(field.logicalType)
      ? encodeVariableScalar(value, field.logicalType)
      : encodeScalar(value, field.logicalType));
  let page: ReturnType<typeof makeConstantPage>;
  if (needsWideFixedBinaryFullZip(field.logicalType)) {
    page = makeFixedBinaryFullZipPage(encoded, primitiveByteWidth(field.logicalType), definitions, layers);
  } else if (isVariableWidthType(field.logicalType) &&
      encoded.some((value) => value !== null && value!.byteLength >= 256)) {
    const plain = makeVariableFullZipPage(encoded, field.logicalType, definitions, layers);
    const fsst = createFsstEncoder(encoded.filter((value): value is Uint8Array => value !== null));
    const compressed = fsst === undefined
      ? undefined
      : makeVariableFullZipPage(encoded, field.logicalType, definitions, layers, fsst);
    page = compressed !== undefined &&
      encodedMiniBlockPageSize(compressed, values.length) < encodedMiniBlockPageSize(plain, values.length)
      ? compressed
      : plain;
  } else {
    let miniBlock = isVariableWidthType(field.logicalType)
      ? encodeVariableMiniBlockPage(encoded, field.logicalType, version, definitions, layers)
      : version.major === 2 && version.minor >= 1
        ? encodeStableMiniBlockPage(encoded, field, version, definitions, layers, compressionEncoders)
        : encodeMiniBlockPage(encoded, field.logicalType, version, definitions, layers);
    if (isVariableWidthType(field.logicalType)) {
      const fsst = createFsstEncoder(encoded.filter((value): value is Uint8Array => value !== null));
      if (fsst !== undefined) {
        const compressed = encodeVariableMiniBlockPage(
          encoded,
          field.logicalType,
          version,
          definitions,
          layers,
          fsst,
        );
        if (encodedMiniBlockPageSize(compressed, values.length) <
          encodedMiniBlockPageSize(miniBlock, values.length)) {
          miniBlock = compressed;
        }
      }
    }
    page = {
      numRows: BigInt(values.length),
      priority: 0n,
      typeUrl: PAGE_LAYOUT_TYPE,
      encoding: miniBlock.encoding,
      buffers: miniBlock.buffers,
    };
  }
  return { pages: [page] };
}
