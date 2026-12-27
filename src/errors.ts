const errorCodes = {
  CORRUPT_FILE: true,
  CONFLICT: true,
  INTERNAL_ERROR: true,
  INVALID_ARGUMENT: true,
  IO_FAILURE: true,
  NOT_FOUND: true,
  UNSUPPORTED_FEATURE: true,
  UNSUPPORTED_VERSION: true,
} as const;

export type LanceErrorCode = keyof typeof errorCodes;

export class LanceError<Code extends LanceErrorCode = LanceErrorCode> extends Error {
  constructor(
    readonly lanceCode: Code,
    message: string,
    options?: ErrorOptions,
  ) {
    super(message, options);
    this.name = 'LanceError';
  }
}

export function corruptFile(message: string): never {
  throw new LanceError('CORRUPT_FILE', message);
}

export function invalidArgument(message: string): never {
  throw new LanceError('INVALID_ARGUMENT', message);
}

/** Read a recognized Lance code even when the error came from another bundle. */
export function getLanceErrorCode(error: unknown): LanceErrorCode | undefined {
  if (typeof error !== 'object' || error === null) return;
  try {
    const code: unknown = Object.getOwnPropertyDescriptor(error, 'lanceCode')?.value;
    if (typeof code === 'string' && Object.hasOwn(errorCodes, code)) {
      return code as LanceErrorCode;
    }
  } catch {
    // Some thrown objects reject property inspection.
  }
}
