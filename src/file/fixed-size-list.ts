import { LanceError } from '../errors.js';

export const FIXED_SIZE_LIST_ITEM_NULLABILITY_METADATA_KEY =
  'lance:fixed-size-list-item-nullability';

export function fixedSizeListItemNullability(
  logicalType: string,
  metadata: ReadonlyMap<string, Uint8Array>,
  errorCode: 'CORRUPT_FILE' | 'INVALID_ARGUMENT' = 'CORRUPT_FILE',
): readonly boolean[] {
  let itemType = logicalType;
  let depth = 0;
  while (true) {
    const match = /^fixed_size_list:(.+):(\d+)$/u.exec(itemType);
    if (match === null) break;
    depth += 1;
    itemType = match[1]!;
  }
  if (depth === 0) return [];

  const encoded = metadata.get(FIXED_SIZE_LIST_ITEM_NULLABILITY_METADATA_KEY);
  if (encoded === undefined) return new Array<boolean>(depth).fill(true);

  const value = new TextDecoder().decode(encoded);
  const items = value.split(',');
  if (items.length !== depth || items.some((item) => item !== '0' && item !== '1')) {
    throw new LanceError(errorCode, 'FixedSizeList item nullability metadata does not match its logical type');
  }
  return items.map((item) => item === '1');
}
