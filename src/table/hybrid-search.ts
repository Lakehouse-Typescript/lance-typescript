import { LanceError } from '../errors.js';
import type { LanceFtsQuery } from './fts-index-search.js';
import type { LanceVectorCandidate, LanceVectorQuery, LanceVectorSearchOptions } from './vector-index-search.js';

export interface LanceHybridQuery {
  readonly text: { readonly fieldId: number; readonly query: LanceFtsQuery };
  readonly vector: { readonly fieldId: number; readonly query: LanceVectorQuery };
}

export interface LanceHybridSearchOptions extends LanceVectorSearchOptions {
  /** Maximum candidates per retriever, before fusion. Defaults to k. */
  readonly candidateLimit?: number;
  /** Offset added to each one-based rank. Defaults to 60. */
  readonly rrfK?: number;
}

interface TextHit {
  readonly rowAddress: bigint;
  readonly rowIndex: bigint;
  readonly score: number;
}

interface FusedHit {
  readonly rowAddress: bigint;
  readonly rowIndex: bigint;
  readonly score: number | null;
  readonly distance: number | null;
  readonly relevance: number;
}

// A physical address identifies the same visible row for both retrievers in
// one snapshot, including after deletions or stable row ID remapping.
export function fuseLanceRanks(
  text: readonly TextHit[],
  vectors: readonly LanceVectorCandidate[],
  indices: readonly bigint[],
  k: number,
  rrfK: number,
): FusedHit[] {
  const hits: FusedHit[] = [];
  const positions = new Map<bigint, number>();
  for (const [i, { rowAddress, rowIndex, score }] of text.entries()) {
    positions.set(rowAddress, i);
    hits.push({ rowAddress, rowIndex, score, distance: null, relevance: 1 / (rrfK + i + 1) });
  }
  for (const [i, { rowAddress, distance }] of vectors.entries()) {
    const position = positions.get(rowAddress);
    const rowIndex = indices[i];
    if (rowIndex === undefined || (position !== undefined && hits[position]!.rowIndex !== rowIndex)) {
      throw new LanceError('CORRUPT_FILE', 'Hybrid search returned inconsistent visible row indices');
    }
    const b = rrfK + i + 1;
    if (position === undefined) {
      positions.set(rowAddress, hits.length);
      hits.push({ rowAddress, rowIndex, distance, score: null, relevance: 1 / b });
    } else if (hits[position]!.distance === null) {
      // Combine the fractions before rounding so equal sums tie by address.
      // Each denominator is at most 2,000,000, so their product is exact.
      const a = rrfK + position + 1;
      hits[position] = { ...hits[position]!, distance, relevance: (a + b) / (a * b) };
    }
  }
  return hits.sort((a, b) => b.relevance - a.relevance ||
    (a.rowAddress < b.rowAddress ? -1 : a.rowAddress > b.rowAddress ? 1 : 0)).slice(0, k);
}
