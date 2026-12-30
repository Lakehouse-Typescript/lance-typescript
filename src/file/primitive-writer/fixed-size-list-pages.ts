import { LanceError } from '../../errors.js';
import type { LanceFieldDescriptor } from '../descriptor.js';
import type { LanceCompressionEncoders } from '../compression.js';
import type { LanceFileVersion } from '../footer.js';
import { primitiveByteWidth } from '../primitive-reader.js';
import { MAX_MINI_BLOCK_BYTES } from './page-layout.js';
import type { LancePrimitiveColumnValue } from './types.js';
import { isNullType } from './fields.js';
import { makeConstantPage } from './constant-page.js';
import {
  makeNullFixedSizeListFullZipPage, normalizeStableFixedSizeListValues,
} from './fixed-size-list.js';
import { makeFixedSizeListMiniBlockPage } from './mini-block/fixed-size-list.js';
import { makeFixedSizeListFullZipPage } from './full-zip/fixed-size-list.js';

export function makeFixedSizeListPage(
  inputValues: readonly LancePrimitiveColumnValue[],
  field: LanceFieldDescriptor,
  dimensions: readonly number[],
  itemType: string,
  version: LanceFileVersion,
  definitionLevels?: readonly number[],
  structuralLayers?: readonly number[],
  compressionEncoders?: LanceCompressionEncoders,
): ReturnType<typeof makeConstantPage> {
  const data = normalizeStableFixedSizeListValues(inputValues, field, dimensions, itemType);
  if (isNullType(itemType)) {
    const levels = structuralLayers ?? [data.rootValidity.some((valid) => !valid) ? 3 : 1];
    const events = data.rootValidity.map((valid, index) => ({
      repetition: 0,
      definition: definitionLevels?.[index] ?? (valid ? 0 : 1),
    }));
    return makeNullFixedSizeListFullZipPage(data, levels, events, BigInt(data.rowCount), false);
  }
  const itemsPerRow = dimensions.reduce((total, dimension) => total * dimension, 1);
  const hasNullRow = data.rootValidity.some((valid) => !valid);
  const allItemsNull = isNullType(itemType);
  const itemBytes = allItemsNull
    ? 0
    : itemType === 'bool'
      ? Math.ceil(itemsPerRow / 8)
      : itemsPerRow * primitiveByteWidth(itemType);
  const validityBytes = dimensions.reduce((total, _, index) => {
    if (!data.hasValidityByLayer[index]) return total;
    const childCount = dimensions.slice(0, index + 1)
      .reduce((count, layerDimension) => count * layerDimension, 1);
    return total + Math.ceil(childCount / 8);
  }, 0);
  const rowBytes = itemBytes + validityBytes;
  const needsWideFullZip = rowBytes >= MAX_MINI_BLOCK_BYTES / 2 - 16;
  const fullZipEligible = rowBytes > 256 &&
    ((!hasNullRow && definitionLevels === undefined && structuralLayers === undefined) || needsWideFullZip) &&
    (itemType !== 'bool' || itemsPerRow % 8 === 0);
  return fullZipEligible
    ? makeFixedSizeListFullZipPage(data, field, compressionEncoders, definitionLevels, structuralLayers)
    : makeFixedSizeListMiniBlockPage(
      data,
      version,
      definitionLevels,
      structuralLayers,
    );
}

export function validateVersion(version: LanceFileVersion): void {
  if (version.major !== 2 || version.minor < 1 || version.minor > 3 || !Number.isInteger(version.minor)) {
    throw new LanceError('UNSUPPORTED_VERSION', 'Primitive writer supports stable Lance file versions 2.1 and 2.2 plus opt-in Lance 2.3');
  }
}
