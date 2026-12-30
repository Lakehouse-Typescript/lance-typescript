import { LanceError } from '../../errors.js';
import type { LanceFixedSizeListValue, LancePackedStructField } from './types.js';

export function validatePackedStructFixedSizeListNullability(
  value: LanceFixedSizeListValue,
  dimensions: readonly number[],
  field: LancePackedStructField,
): void {
  const itemNullability = field.fixedSizeListItemNullability ?? dimensions.map(() => true);
  if (dimensions.length === 0 || itemNullability.length !== dimensions.length || value === null) {
    throw new LanceError('CORRUPT_FILE', `PackedStruct FixedSizeList field ${field.name} has an invalid shape`);
  }
  let parents: unknown[] = [value];
  for (let layer = 0; layer < dimensions.length; layer += 1) {
    const children: unknown[] = [];
    for (const parent of parents) {
      if (parent === null) continue;
      if (!Array.isArray(parent) || parent.length !== dimensions[layer]) {
        throw new LanceError('CORRUPT_FILE', `PackedStruct FixedSizeList field ${field.name} does not match its dimensions`);
      }
      for (const child of parent) {
        if (child === null) {
          if (!itemNullability[layer]) {
            throw new LanceError('CORRUPT_FILE', `PackedStruct FixedSizeList field ${field.name} has a null in a non-nullable item layer`);
          }
        } else {
          children.push(child);
        }
      }
    }
    parents = children;
  }
}

export function fixedSizeListLogicalType(logicalType: string): { readonly itemType: string; readonly dimension: number } {
  const match = /^fixed_size_list:(.+):(\d+)$/u.exec(logicalType);
  if (match === null) {
    throw new LanceError('UNSUPPORTED_FEATURE', `FixedSizeList type ${logicalType} is not supported`);
  }
  const dimension = Number(match[2]);
  if (!Number.isSafeInteger(dimension) || dimension < 1) {
    throw new LanceError('CORRUPT_FILE', 'FixedSizeList dimension must be a positive safe integer');
  }
  return { itemType: match[1]!, dimension };
}

export function fixedSizeListShape(logicalType: string): {
  readonly dimensions: readonly number[];
  readonly itemType: string;
} {
  const dimensions: number[] = [];
  let itemType = logicalType;
  while (itemType.startsWith('fixed_size_list:')) {
    const layer = fixedSizeListLogicalType(itemType);
    dimensions.push(layer.dimension);
    itemType = layer.itemType;
    if (dimensions.length > 64) {
      throw new LanceError('UNSUPPORTED_FEATURE', 'FixedSizeList nesting exceeds the supported limit');
    }
  }
  if (dimensions.length === 0) {
    throw new LanceError('UNSUPPORTED_FEATURE', `FixedSizeList type ${logicalType} is not supported`);
  }
  return { dimensions, itemType };
}
