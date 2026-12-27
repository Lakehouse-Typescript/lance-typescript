import { LanceError } from './errors.js';

export { LanceRestError } from './catalog/rest-catalog.js';
export { LanceError, getLanceErrorCode } from './errors.js';
export type { LanceErrorCode } from './errors.js';

/** Match LanceError and optionally narrow its code. */
export function isLanceError<Code extends LanceError['lanceCode']>(
  error: unknown, lanceCode: Code, ...others: Code[]
): error is LanceError & { readonly lanceCode: Code };
export function isLanceError(
  error: unknown, ...codes: LanceError['lanceCode'][]
): error is LanceError;
export function isLanceError(
  error: unknown, ...codes: LanceError['lanceCode'][]
): error is LanceError {
  return error instanceof LanceError &&
    (codes.length === 0 || codes.includes(error.lanceCode));
}
