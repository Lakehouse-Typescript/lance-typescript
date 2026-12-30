export type LancePrimitiveValue = number | bigint | boolean | null | string | Uint8Array;
export type LanceFixedSizeListValue = readonly (LancePrimitiveValue | LanceFixedSizeListValue)[] | null;

export interface LanceFixedSizeListDecodeOptions {
  /** Number of leading sparse validity layers supplied by nullable Struct ancestors. */
  readonly outerValidityLayerCount?: number;
}
export interface LancePackedStructValue {
  readonly [key: string]: LancePrimitiveValue | LanceFixedSizeListValue | LancePackedStructValue | null;
}

export interface LancePackedStructField {
  readonly name: string;
  readonly logicalType: string;
  readonly nullable: boolean;
  readonly children?: readonly LancePackedStructField[];
  readonly fixedSizeListItemNullability?: readonly boolean[];
}

export type LanceRepDefLayer = 1 | 2 | 3 | 4 | 5 | 6;

export interface LancePrimitiveLevelItem {
  readonly repetitionLevel: number;
  readonly definitionLevel: number;
  /** Undefined marks a null or empty container without a value in the leaf column. */
  readonly value: LancePrimitiveValue | LanceFixedSizeListValue | LancePackedStructValue | undefined;
}

export interface LancePrimitiveLevelPage {
  readonly numRows: bigint;
  /** Layers are ordered from the primitive leaf out toward its parent containers. */
  readonly layers: readonly LanceRepDefLayer[];
  readonly items: readonly LancePrimitiveLevelItem[];
  /** Sparse 2.3 layers are ordered from the outer row domain toward leaf slots. */
  readonly sparseStructure?: LanceSparseStructurePage;
  /** FixedSizeList dimensions represented by value-plane compression, outermost first. */
  readonly valueFixedSizeListDimensions?: readonly number[];
}

export type LanceSparseStructurePageLayer =
  | {
    readonly kind: 'validity';
    readonly parentDomainSize: number;
    readonly childDomainSize: number;
    readonly valid: readonly boolean[];
  }
  | {
    readonly kind: 'list';
    readonly parentDomainSize: number;
    readonly childDomainSize: number;
    readonly offsets: readonly number[];
    readonly valid: readonly boolean[];
  }
  | {
    readonly kind: 'fixed_size_list';
    readonly parentDomainSize: number;
    readonly childDomainSize: number;
    readonly dimension: number;
    readonly valid: readonly boolean[];
  };

export interface LanceSparseStructurePage {
  readonly outerDomainSize: number;
  readonly terminalDomainSize: number;
  readonly layers: readonly LanceSparseStructurePageLayer[];
}

export interface LanceLegacyListRowRange {
  readonly start: bigint;
  readonly end: bigint;
  readonly isNull: boolean;
}

export interface LanceLegacyListPageRanges {
  readonly numRows: bigint;
  readonly numItems: bigint;
  readonly rows: readonly LanceLegacyListRowRange[];
}

/** A validated, row-major view of a dense FullZip float column. */
export class DenseFloatPage {
  constructor(
    readonly values: Float32Array | Float64Array,
    readonly dimension: number,
  ) {}

  get length(): number {
    return this.values.length / this.dimension;
  }

  row(index: number): number[] {
    const start = index * this.dimension;
    const result = new Array<number>(this.dimension);
    for (let i = 0; i < this.dimension; i += 1) result[i] = this.values[start + i]!;
    return result;
  }
}

export type FixedSizeListPage = DenseFloatPage | readonly LanceFixedSizeListValue[];
