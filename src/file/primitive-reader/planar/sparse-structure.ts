import { LanceError } from '../../../errors.js';
import type { LanceFileReader } from '../../reader.js';
import { decodeLanceGenericUnsignedBlock } from '../../generic-unsigned.js';
import type { LanceSparseStructurePage, LanceSparseStructurePageLayer } from '../types.js';
import type {
  PlanarSparseStructuralLayer, PlanarSparseValidityLayer, PlanarValueFixedSizeListLayer,
} from './layout.js';
import { fixedSizeListLogicalType } from '../fixed-size-list-shape.js';

interface DecodedPlanarSparseStructure {
  readonly structure: LanceSparseStructurePage;
  readonly materializedTerminalPositions: readonly number[];
  readonly buffersConsumed: number;
}

export function safePlanarSparseDomainSize(value: bigint, label: string): number {
  // Sparse decoding materializes domain-sized JavaScript arrays. Keep the
  // largest domain below both the safe-integer and Array length limits; List
  // offsets need one additional entry.
  const maxArrayDomainSize = 0xffff_fffen;
  if (value < 0n || value > BigInt(Number.MAX_SAFE_INTEGER) || value > maxArrayDomainSize) {
    throw new LanceError('UNSUPPORTED_FEATURE', `Sparse ${label} domain is too large for this runtime`);
  }
  return Number(value);
}

async function decodePlanarSparseValidity(
  reader: LanceFileReader,
  descriptor: PlanarSparseValidityLayer,
  domainSize: number,
  buffers: readonly Uint8Array[],
): Promise<{ readonly valid: readonly boolean[]; readonly buffersConsumed: number }> {
  if (descriptor.numPositions > BigInt(domainSize)) {
    throw new LanceError('CORRUPT_FILE', 'Sparse validity position count exceeds its domain');
  }
  const decoded = await decodeLanceGenericUnsignedBlock(
    reader,
    descriptor.positionsEncoding,
    descriptor.numPositions,
    64,
    buffers,
  );
  if (decoded.values.length !== Number(descriptor.numPositions) || decoded.buffersConsumed > 1) {
    throw new LanceError('CORRUPT_FILE', 'Sparse validity positions do not match their declared count');
  }
  const valid = new Array<boolean>(domainSize).fill(descriptor.meaning === 1);
  let previous = -1n;
  for (const position of decoded.values) {
    if (position <= previous || position >= BigInt(domainSize)) {
      throw new LanceError('CORRUPT_FILE', 'Sparse validity positions must be strictly increasing and within their domain');
    }
    valid[Number(position)] = descriptor.meaning === 2;
    previous = position;
  }
  return { valid, buffersConsumed: decoded.buffersConsumed };
}

export async function decodePlanarSparseStructure(
  reader: LanceFileReader,
  descriptors: readonly PlanarSparseStructuralLayer[],
  pageRowCount: bigint,
  buffers: readonly Uint8Array[],
  valueBufferCount: number,
): Promise<DecodedPlanarSparseStructure> {
  const fixedSizeProduct = descriptors.reduce(
    (scale, descriptor) => descriptor.kind === 'fixed_size_list' ? scale * descriptor.dimension : scale,
    1n,
  );
  if (fixedSizeProduct <= 0n || pageRowCount % fixedSizeProduct !== 0n) {
    throw new LanceError('CORRUPT_FILE', 'Sparse FixedSizeList dimensions do not divide the page row count');
  }
  const outerDomainSize = safePlanarSparseDomainSize(pageRowCount / fixedSizeProduct, 'outer');
  let domainSize = outerDomainSize;
  let materialized = new Array<boolean>(domainSize).fill(true);
  let bufferOffset = valueBufferCount;
  const layers: LanceSparseStructurePageLayer[] = [];

  for (const descriptor of descriptors) {
    const parentDomainSize = domainSize;
    if (descriptor.kind === 'validity') {
      const decoded = await decodePlanarSparseValidity(
        reader,
        descriptor.validity,
        parentDomainSize,
        buffers.slice(bufferOffset),
      );
      bufferOffset += decoded.buffersConsumed;
      const childMaterialized = materialized.map((parentValid, index) => parentValid && decoded.valid[index]!);
      layers.push({
        kind: 'validity',
        parentDomainSize,
        childDomainSize: parentDomainSize,
        valid: decoded.valid,
      });
      materialized = childMaterialized;
      continue;
    }

    if (descriptor.kind === 'list') {
      const childDomainSize = safePlanarSparseDomainSize(descriptor.numChildSlots, 'list child');
      if (descriptor.numNonEmptyPositions > BigInt(parentDomainSize)) {
        throw new LanceError('CORRUPT_FILE', 'Sparse List non-empty position count exceeds its parent domain');
      }
      const decodedPositions = await decodeLanceGenericUnsignedBlock(
        reader,
        descriptor.nonEmptyPositions,
        descriptor.numNonEmptyPositions,
        64,
        buffers.slice(bufferOffset),
      );
      bufferOffset += decodedPositions.buffersConsumed;
      const decodedCounts = await decodeLanceGenericUnsignedBlock(
        reader,
        descriptor.counts,
        descriptor.numNonEmptyPositions,
        64,
        buffers.slice(bufferOffset),
      );
      bufferOffset += decodedCounts.buffersConsumed;
      if (decodedPositions.values.length !== Number(descriptor.numNonEmptyPositions) ||
        decodedCounts.values.length !== Number(descriptor.numNonEmptyPositions) ||
        decodedPositions.buffersConsumed > 1 || decodedCounts.buffersConsumed > 1) {
        throw new LanceError('CORRUPT_FILE', 'Sparse List sequences do not match their declared cardinality');
      }
      let valid: readonly boolean[];
      if (descriptor.validity === undefined) {
        valid = new Array<boolean>(parentDomainSize).fill(true);
      } else {
        const decoded = await decodePlanarSparseValidity(
          reader,
          descriptor.validity,
          parentDomainSize,
          buffers.slice(bufferOffset),
        );
        bufferOffset += decoded.buffersConsumed;
        valid = decoded.valid;
      }
      const offsets = new Array<number>(parentDomainSize + 1).fill(0);
      let positionIndex = 0;
      let childOffset = 0n;
      let previous = -1n;
      const nonEmptyCounts: number[] = [];
      for (let index = 0; index < decodedPositions.values.length; index += 1) {
        const position = decodedPositions.values[index]!;
        const count = decodedCounts.values[index]!;
        if (position <= previous || position >= BigInt(parentDomainSize) || count <= 0n) {
          throw new LanceError('CORRUPT_FILE', 'Sparse List positions must be ordered and counts must be positive');
        }
        if (!valid[Number(position)]) {
          throw new LanceError('CORRUPT_FILE', 'Sparse List marks a null parent as non-empty');
        }
        if (childOffset > descriptor.numChildSlots - count) {
          throw new LanceError('CORRUPT_FILE', 'Sparse List counts exceed the declared child domain');
        }
        childOffset += count;
        nonEmptyCounts.push(Number(count));
        previous = position;
      }
      if (childOffset !== descriptor.numChildSlots) {
        throw new LanceError('CORRUPT_FILE', 'Sparse List counts do not sum to its child domain');
      }
      let nextChildOffset = 0;
      const childMaterialized = new Array<boolean>(childDomainSize);
      for (let parent = 0; parent < parentDomainSize; parent += 1) {
        offsets[parent] = nextChildOffset;
        if (positionIndex < decodedPositions.values.length &&
          decodedPositions.values[positionIndex] === BigInt(parent)) {
          const count = nonEmptyCounts[positionIndex]!;
          const parentMaterialized = materialized[parent]! && valid[parent]!;
          for (let child = 0; child < count; child += 1) {
            childMaterialized[nextChildOffset + child] = parentMaterialized;
          }
          nextChildOffset += count;
          positionIndex += 1;
        }
      }
      offsets[parentDomainSize] = nextChildOffset;
      if (positionIndex !== decodedPositions.values.length || nextChildOffset !== childDomainSize) {
        throw new LanceError('CORRUPT_FILE', 'Sparse List child offsets do not cover the declared child domain');
      }
      layers.push({
        kind: 'list',
        parentDomainSize,
        childDomainSize,
        offsets,
        valid,
      });
      domainSize = childDomainSize;
      materialized = childMaterialized;
      continue;
    }

    let valid: readonly boolean[];
    if (descriptor.validity === undefined) {
      valid = new Array<boolean>(parentDomainSize).fill(true);
    } else {
      const decoded = await decodePlanarSparseValidity(
        reader,
        descriptor.validity,
        parentDomainSize,
        buffers.slice(bufferOffset),
      );
      bufferOffset += decoded.buffersConsumed;
      valid = decoded.valid;
    }

    const dimension = safePlanarSparseDomainSize(descriptor.dimension, 'FixedSizeList dimension');
    const childDomainSize = safePlanarSparseDomainSize(
      BigInt(parentDomainSize) * descriptor.dimension,
      'FixedSizeList child',
    );
    const childMaterialized = new Array<boolean>(childDomainSize);
    for (let parent = 0; parent < parentDomainSize; parent += 1) {
      const parentMaterialized = materialized[parent]! && valid[parent]!;
      const start = parent * dimension;
      for (let child = 0; child < dimension; child += 1) {
        childMaterialized[start + child] = parentMaterialized;
      }
    }
    layers.push({
      kind: 'fixed_size_list',
      parentDomainSize,
      childDomainSize,
      dimension,
      valid,
    });
    domainSize = childDomainSize;
    materialized = childMaterialized;
  }

  const materializedTerminalPositions = materialized.reduce<number[]>((positions, isMaterialized, index) => {
    if (isMaterialized) positions.push(index);
    return positions;
  }, []);
  return {
    structure: { outerDomainSize, terminalDomainSize: domainSize, layers },
    materializedTerminalPositions,
    buffersConsumed: bufferOffset - valueBufferCount,
  };
}

export function sparsePlanarLeafLogicalType(logicalType: string): string {
  let current = logicalType;
  while (current.startsWith('fixed_size_list:')) {
    current = fixedSizeListLogicalType(current).itemType;
  }
  return current;
}

export function validatePlanarFixedSizeListDimensions(
  logicalType: string,
  structureLayers: readonly LanceSparseStructurePageLayer[],
  valueLayers: readonly PlanarValueFixedSizeListLayer[],
  allowAbsentValues = false,
): readonly number[] {
  const expected: number[] = [];
  let current = logicalType;
  while (current.startsWith('fixed_size_list:')) {
    const fixed = fixedSizeListLogicalType(current);
    expected.push(fixed.dimension);
    current = fixed.itemType;
  }
  const structural = structureLayers
    .filter((layer): layer is Extract<LanceSparseStructurePageLayer, { readonly kind: 'fixed_size_list' }> =>
      layer.kind === 'fixed_size_list')
    .map((layer) => layer.dimension);
  // A None plane has no value codec to carry masked FixedSizeList dimensions.
  if (allowAbsentValues && valueLayers.length === 0 && structural.length <= expected.length &&
      structural.every((dimension, index) => dimension === expected[index])) {
    return expected.slice(structural.length);
  }
  const actual = [...structural, ...valueLayers.map((layer) => layer.dimension)];
  if (actual.length !== expected.length || actual.some((dimension, index) => dimension !== expected[index])) {
    throw new LanceError('CORRUPT_FILE', 'Planar FixedSizeList descriptors do not match the schema dimensions');
  }
  return valueLayers.map((layer) => layer.dimension);
}
