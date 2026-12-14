import { LanceError, type LanceErrorCode } from '../errors.js';

export interface LanceDecimalType {
  readonly bitWidth: 32 | 64 | 128 | 256;
  readonly precision: number;
  readonly scale: number;
}

export function parseLanceDecimalType(
  logicalType: string,
  errorCode: LanceErrorCode = 'CORRUPT_FILE',
): LanceDecimalType | undefined {
  if (!logicalType.startsWith('decimal:')) return undefined;
  const match = /^decimal:(32|64|128|256):(\d+):(-?\d+)$/u.exec(logicalType);
  if (match === null) {
    throw new LanceError(errorCode, `Invalid Lance decimal logical type ${logicalType}`);
  }

  const bitWidth = Number(match[1]) as LanceDecimalType['bitWidth'];
  const precision = Number(match[2]);
  const scale = Number(match[3]);
  const maximumPrecision = bitWidth === 32 ? 9 : bitWidth === 64 ? 18 : bitWidth === 128 ? 38 : 76;
  const minimumScale = bitWidth <= 64 ? 0 : -128;
  if (!Number.isSafeInteger(precision) || precision < 1 || precision > maximumPrecision ||
      !Number.isSafeInteger(scale) || scale < minimumScale || scale > precision) {
    throw new LanceError(errorCode, `Lance decimal logical type ${logicalType} has an invalid precision or scale`);
  }
  return { bitWidth, precision, scale };
}

export function validateLanceDecimalTypesInLogicalType(
  logicalType: string,
  errorCode: LanceErrorCode = 'CORRUPT_FILE',
): void {
  if (parseLanceDecimalType(logicalType, errorCode) !== undefined) return;
  if (!logicalType.startsWith('fixed_size_list:')) return;
  const match = /^fixed_size_list:(.+):(\d+)$/u.exec(logicalType);
  if (match !== null) validateLanceDecimalTypesInLogicalType(match[1]!, errorCode);
}

export function lanceLogicalTypeUsesDecimal32Or64(
  logicalType: string,
  errorCode: LanceErrorCode = 'CORRUPT_FILE',
): boolean {
  const decimal = parseLanceDecimalType(logicalType, errorCode);
  if (decimal !== undefined) return decimal.bitWidth === 32 || decimal.bitWidth === 64;
  if (!logicalType.startsWith('fixed_size_list:')) return false;
  const match = /^fixed_size_list:(.+):(\d+)$/u.exec(logicalType);
  return match === null ? false : lanceLogicalTypeUsesDecimal32Or64(match[1]!, errorCode);
}
