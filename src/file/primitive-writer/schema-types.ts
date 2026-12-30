import type { LanceFieldDescriptor } from '../descriptor.js';

export interface WritablePrimitiveRoot {
  readonly field: LanceFieldDescriptor;
  readonly leaf: LanceFieldDescriptor;
  readonly repeated: boolean;
  readonly packedStructFields?: readonly LanceFieldDescriptor[];
  readonly listFields?: readonly LanceFieldDescriptor[];
  readonly listMapFields?: {
    readonly mapField: LanceFieldDescriptor;
    readonly entries: LanceFieldDescriptor;
    readonly key: LanceFieldDescriptor;
    readonly value: LanceFieldDescriptor;
    readonly valueListFields: readonly LanceFieldDescriptor[];
    readonly valueBlob?: LanceFieldDescriptor;
    readonly valueListBlob?: LanceFieldDescriptor;
    readonly valueLeaf?: LanceFieldDescriptor;
    readonly valueStructLeaves?: readonly WritableStructLeaf[];
    readonly recursiveMap?: WritableRecursiveMapNode;
  };
  readonly mapFields?: {
    readonly entries: LanceFieldDescriptor;
    readonly key: LanceFieldDescriptor;
    readonly value: LanceFieldDescriptor;
    readonly recursiveMap?: WritableRecursiveMapNode;
    readonly valueBlob?: LanceFieldDescriptor;
    readonly valueListBlob?: LanceFieldDescriptor;
    readonly valueLeaf?: LanceFieldDescriptor;
    readonly valueListFields?: readonly LanceFieldDescriptor[];
    readonly valueStructLeaves?: readonly WritableStructLeaf[];
    readonly valueListStructLeaves?: readonly WritableListStructLeaf[];
    readonly valueStructNestedPrimitives?: readonly WritableNestedPrimitivePath[];
  };
  readonly structLeaves?: readonly WritableStructLeaf[];
  readonly structBlobs?: readonly WritableStructBlob[];
  readonly structMaps?: readonly WritableStructMap[];
  readonly structLists?: readonly WritableStructList[];
  readonly listStructLeaves?: readonly WritableListStructLeaf[];
  readonly listBlobs?: readonly WritableListBlob[];
  readonly nestedBlobs?: readonly WritableNestedBlobPath[];
  readonly nestedPrimitives?: readonly WritableNestedPrimitivePath[];
  readonly fixedSizeList?: { readonly itemType: string; readonly dimensions: readonly number[] };
}

export interface WritableStructLeaf {
  readonly field: LanceFieldDescriptor;
  /** Struct ancestors ordered from the leaf's immediate parent out to the root. */
  readonly ancestors: readonly LanceFieldDescriptor[];
}

export interface WritableStructBlob {
  readonly field: LanceFieldDescriptor;
  /** Struct ancestors ordered from the Blob field's immediate parent out to the root. */
  readonly ancestors: readonly LanceFieldDescriptor[];
}

export interface WritableStructMap {
  readonly field: LanceFieldDescriptor;
  readonly entries: LanceFieldDescriptor;
  readonly key: LanceFieldDescriptor;
  readonly value: LanceFieldDescriptor;
  readonly valueLeaf?: LanceFieldDescriptor;
  readonly valueListFields?: readonly LanceFieldDescriptor[];
  readonly valueStructLeaves?: readonly WritableStructLeaf[];
  readonly nestedValue?: boolean;
  /** Struct ancestors ordered from the Map's immediate parent out to the root. */
  readonly ancestors: readonly LanceFieldDescriptor[];
}

export interface WritableRecursiveMapNode {
  readonly field: LanceFieldDescriptor;
  readonly entries: LanceFieldDescriptor;
  readonly key: LanceFieldDescriptor;
  readonly value: LanceFieldDescriptor;
  readonly path: readonly LanceFieldDescriptor[];
  readonly repeatedPath: readonly LanceFieldDescriptor[];
  readonly valueListFields?: readonly LanceFieldDescriptor[];
  readonly childMapListFields?: readonly LanceFieldDescriptor[];
  readonly valueLeaf?: LanceFieldDescriptor;
  readonly valueStructLeaves?: readonly WritableStructLeaf[];
  readonly valueStructNestedPrimitives?: readonly WritableNestedPrimitivePath[];
  readonly valueBlob?: LanceFieldDescriptor;
  readonly childMap?: WritableRecursiveMapNode;
}

export interface WritableRecursiveMapLeaf {
  readonly field: LanceFieldDescriptor;
  readonly mapFields: readonly LanceFieldDescriptor[];
  readonly listFields: readonly LanceFieldDescriptor[];
  readonly repeatedFields: readonly LanceFieldDescriptor[];
  readonly structFields: readonly LanceFieldDescriptor[];
  readonly interleavedContainers?: readonly LanceFieldDescriptor[];
}

export interface WritableStructList {
  readonly field: LanceFieldDescriptor;
  readonly listFields: readonly LanceFieldDescriptor[];
  readonly leaf: LanceFieldDescriptor;
  readonly structFields: readonly LanceFieldDescriptor[];
  /** Struct ancestors ordered from the List's immediate parent out to the root. */
  readonly ancestors: readonly LanceFieldDescriptor[];
}

export interface WritableListStructLeaf {
  readonly listFields: readonly LanceFieldDescriptor[];
  readonly field: LanceFieldDescriptor;
  /** Struct fields ordered from the leaf's immediate parent out to the List item. */
  readonly structFields: readonly LanceFieldDescriptor[];
}

export interface WritableListBlob {
  readonly listFields: readonly LanceFieldDescriptor[];
  readonly field: LanceFieldDescriptor;
  /** Struct fields between the innermost List item and the Blob field. */
  readonly structFields: readonly LanceFieldDescriptor[];
}

export interface WritableNestedBlobPath {
  readonly field: LanceFieldDescriptor;
  /** Struct and List containers ordered from the top-level root to the Blob parent. */
  readonly containers: readonly LanceFieldDescriptor[];
}

export interface WritableNestedPrimitivePath {
  readonly field: LanceFieldDescriptor;
  /** Struct, List, and Map containers ordered from the top-level root to the primitive field. */
  readonly containers: readonly LanceFieldDescriptor[];
}
