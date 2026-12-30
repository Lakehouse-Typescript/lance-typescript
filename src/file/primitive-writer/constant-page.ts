import { LanceError } from '../../errors.js';
import { concatBytes, encodeProtoBytes, encodeProtoUint } from '../../protobuf/writer.js';
import type { LanceFileVersion } from '../footer.js';
import { DEFAULT_MAX_MATERIALIZED_PAGE_ROWS } from '../reader.js';
import { PAGE_LAYOUT_TYPE } from './page-layout.js';

function constantPage(value?: Uint8Array): Uint8Array {
  const constant = value === undefined
    ? encodeProtoUint(5, 3n)
    : concatBytes([encodeProtoUint(5, 1n), encodeProtoBytes(6, value)]);
  return encodeProtoBytes(2, constant);
}

export function makeConstantPage(numRows: bigint, value?: Uint8Array): {
  readonly numRows: bigint;
  readonly priority: bigint;
  readonly typeUrl: string;
  readonly encoding: Uint8Array;
  readonly buffers: readonly Uint8Array[];
} {
  return {
    numRows,
    priority: 0n,
    typeUrl: PAGE_LAYOUT_TYPE,
    encoding: constantPage(value),
    buffers: [],
  };
}

export function splitConstantPage(page: ReturnType<typeof makeConstantPage>): ReturnType<typeof makeConstantPage>[] {
  if (page.numRows <= BigInt(DEFAULT_MAX_MATERIALIZED_PAGE_ROWS)) return [page];
  if (page.buffers.length !== 0) {
    throw new LanceError('INTERNAL_ERROR', 'Only bufferless constant pages can be split without re-encoding');
  }
  const pages: ReturnType<typeof makeConstantPage>[] = [];
  let remainingRows = page.numRows;
  while (remainingRows > 0n) {
    const numRows = remainingRows > BigInt(DEFAULT_MAX_MATERIALIZED_PAGE_ROWS)
      ? BigInt(DEFAULT_MAX_MATERIALIZED_PAGE_ROWS)
      : remainingRows;
    pages.push({ ...page, numRows });
    remainingRows -= numRows;
  }
  return pages;
}

function makeConstantPageWithDefinitionLevels(
  numRows: bigint,
  layers: readonly number[],
  definitions: readonly number[],
  version: LanceFileVersion,
): ReturnType<typeof makeConstantPage> {
  if (BigInt(definitions.length) !== numRows) {
    throw new LanceError('INTERNAL_ERROR', 'Constant definition count does not match its rows');
  }
  const definitionValues = new Uint8Array(definitions.length * 2);
  const view = new DataView(definitionValues.buffer);
  for (let index = 0; index < definitions.length; index += 1) {
    const definition = definitions[index]!;
    if (!Number.isInteger(definition) || definition < 0 || definition > 0xffff) {
      throw new LanceError('INTERNAL_ERROR', 'Constant definition level is outside the supported range');
    }
    view.setUint16(index * 2, definition, true);
  }
  const definitionEncoding = encodeProtoBytes(1, encodeProtoUint(1, 16n));
  const constant = concatBytes([
    ...layers.map((layer) => encodeProtoUint(5, BigInt(layer))),
    // Lance 2.1 stores raw levels without a compression descriptor.
    ...(version.minor >= 2 ? [encodeProtoBytes(8, definitionEncoding), encodeProtoUint(10, numRows)] : []),
  ]);
  return {
    numRows,
    priority: 0n,
    typeUrl: PAGE_LAYOUT_TYPE,
    encoding: encodeProtoBytes(2, constant),
    // The scalar buffer is empty for Null values.
    buffers: [new Uint8Array(0), definitionValues],
  };
}

export function makeConstantPagesWithDefinitionLevels(
  layers: readonly number[],
  definitions: readonly number[],
  version: LanceFileVersion,
): ReturnType<typeof makeConstantPage>[] {
  const pages: ReturnType<typeof makeConstantPage>[] = [];
  for (let start = 0; start < definitions.length; start += DEFAULT_MAX_MATERIALIZED_PAGE_ROWS) {
    const pageDefinitions = definitions.slice(start, start + DEFAULT_MAX_MATERIALIZED_PAGE_ROWS);
    pages.push(makeConstantPageWithDefinitionLevels(BigInt(pageDefinitions.length), layers, pageDefinitions, version));
  }
  return pages;
}
