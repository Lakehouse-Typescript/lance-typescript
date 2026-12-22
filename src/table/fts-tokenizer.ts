import { LanceError } from '../errors.js';
import { createStemmer, type IsoCode } from 'multilingual-stemmer';
import { stopWordsForLanceFtsLanguage } from './fts-stop-words.js';

export type LanceFtsBaseTokenizer = 'simple' | 'whitespace' | 'raw' | 'code' | 'ngram';
export type LanceFtsLanguage =
  | 'Arabic'
  | 'Danish'
  | 'Dutch'
  | 'English'
  | 'Finnish'
  | 'French'
  | 'German'
  | 'Greek'
  | 'Hungarian'
  | 'Italian'
  | 'Norwegian'
  | 'Portuguese'
  | 'Romanian'
  | 'Russian'
  | 'Spanish'
  | 'Swedish'
  | 'Tamil'
  | 'Turkish';

export interface LanceFtsToken {
  readonly text: string;
  readonly position: number;
  readonly positionLength: number;
  /** UTF-8 byte offset of the first source character. */
  readonly offsetFrom: number;
  /** UTF-8 byte offset after the last source character. */
  readonly offsetTo: number;
}

export interface LanceFtsTokenizerOptions {
  readonly baseTokenizer?: LanceFtsBaseTokenizer;
  readonly language?: LanceFtsLanguage;
  readonly stem?: boolean;
  readonly removeStopWords?: boolean;
  readonly customStopWords?: readonly string[];
  readonly lowerCase?: boolean;
  readonly asciiFolding?: boolean;
  /** Drop tokens whose UTF-8 byte length is greater than or equal to this value. */
  readonly maxTokenLength?: number | null;
  readonly splitIdentifiers?: boolean;
  readonly splitOnNumerics?: boolean;
  readonly preserveOriginal?: boolean;
  readonly indexOperators?: boolean;
  readonly minNgramLength?: number;
  readonly maxNgramLength?: number;
  readonly prefixOnly?: boolean;
}

interface SourceToken extends LanceFtsToken {}

interface SourceChar {
  readonly text: string;
  readonly start: number;
  readonly end: number;
  readonly byteStart: number;
  readonly byteEnd: number;
}

const encoder = new TextEncoder();
const identifierCharacter = /^[\p{Alphabetic}\p{N}_]$/u;
const alphanumericCharacter = /^[\p{Alphabetic}\p{N}]$/u;
const wordMark = /^\p{M}$/u;
const asciiWhitespaceCharacter = /^[\t\n\v\f\r ]$/u;
const LANGUAGES: readonly LanceFtsLanguage[] = [
  'Arabic', 'Danish', 'Dutch', 'English', 'Finnish', 'French', 'German', 'Greek', 'Hungarian',
  'Italian', 'Norwegian', 'Portuguese', 'Romanian', 'Russian', 'Spanish', 'Swedish', 'Tamil', 'Turkish',
];

export function isLanceFtsLanguage(value: unknown): value is LanceFtsLanguage {
  return typeof value === 'string' && LANGUAGES.includes(value as LanceFtsLanguage);
}

const SNOWBALL_LANGUAGE_CODES = {
  Arabic: 'ar',
  Danish: 'da',
  Dutch: 'nl',
  English: 'en',
  Finnish: 'fi',
  French: 'fr',
  German: 'de',
  Greek: 'el',
  Hungarian: 'hu',
  Italian: 'it',
  Norwegian: 'no',
  Portuguese: 'pt',
  Romanian: 'ro',
  Russian: 'ru',
  Spanish: 'es',
  Swedish: 'sv',
  Tamil: 'ta',
  Turkish: 'tr',
} satisfies Record<LanceFtsLanguage, IsoCode>;

const stemmers = new Map<LanceFtsLanguage, (word: string) => string>();
const customStopWordSets = new WeakMap<readonly string[], ReadonlySet<string>>();

function stemmerFor(language: LanceFtsLanguage): (word: string) => string {
  let stemmer = stemmers.get(language);
  if (stemmer === undefined) {
    stemmer = createStemmer(SNOWBALL_LANGUAGE_CODES[language]);
    stemmers.set(language, stemmer);
  }
  return stemmer;
}

function stopWordsForOptions(
  options: LanceFtsTokenizerOptions,
  language: LanceFtsLanguage,
): ReadonlySet<string> {
  const custom = options.customStopWords;
  if (custom === undefined) return stopWordsForLanceFtsLanguage(language);
  let words = customStopWordSets.get(custom);
  if (words === undefined) {
    words = new Set(custom);
    customStopWordSets.set(custom, words);
  }
  return words;
}

export type ResolvedLanceFtsTokenizerOptions = LanceFtsTokenizerOptions & {
  readonly baseTokenizer: LanceFtsBaseTokenizer;
  readonly language: LanceFtsLanguage;
  readonly stem: boolean;
  readonly removeStopWords: boolean;
};

/** Resolve the analyzer defaults for the selected Lance base tokenizer. */
export function resolveLanceFtsTokenizerOptions(
  options: LanceFtsTokenizerOptions = {},
): ResolvedLanceFtsTokenizerOptions {
  const baseTokenizer = options.baseTokenizer ?? 'simple';
  const textAnalyzer = baseTokenizer !== 'code' && baseTokenizer !== 'ngram';
  return {
    ...options,
    baseTokenizer,
    language: options.language ?? 'English',
    stem: options.stem ?? textAnalyzer,
    removeStopWords: options.removeStopWords ?? textAnalyzer,
    maxTokenLength: options.maxTokenLength === undefined ? 40 : options.maxTokenLength,
    lowerCase: options.lowerCase ?? true,
    asciiFolding: options.asciiFolding ?? true,
  };
}

const MULTI_CHAR_OPERATORS = [
  '>>>=', '<<=', '>>=', '&&=', '||=', '??=', '**=', '//=', '===', '!==', '>>>', '<=>', '::',
  '->', '=>', '==', '!=', '<=', '>=', '&&', '||', '++', '--', '+=', '-=', '*=', '/=', '%=',
  '&=', '|=', '^=', '<<', '>>', '**', '//', '??', ':=', '<-', '|>', '~=',
];

const SPECIAL_ASCII_FOLDS = new Map<string, string>([
  ['ß', 'ss'], ['ẞ', 'SS'], ['Æ', 'AE'], ['æ', 'ae'], ['Œ', 'OE'], ['œ', 'oe'],
  ['Ø', 'O'], ['ø', 'o'], ['Ł', 'L'], ['ł', 'l'], ['Đ', 'D'], ['Ð', 'D'],
  ['đ', 'd'], ['ð', 'd'], ['Þ', 'TH'], ['þ', 'th'], ['Ħ', 'H'], ['ħ', 'h'],
  ['Ŧ', 'T'], ['ŧ', 't'], ['Ŋ', 'N'], ['ŋ', 'n'], ['ı', 'i'], ['ĸ', 'k'], ['ſ', 's'],
]);

function sourceCharacters(text: string): SourceChar[] {
  const chars: SourceChar[] = [];
  let byteOffset = 0;
  for (let offset = 0; offset < text.length;) {
    const point = text.codePointAt(offset)!;
    const value = String.fromCodePoint(point);
    const end = offset + value.length;
    const byteEnd = byteOffset + encoder.encode(value).byteLength;
    chars.push({ text: value, start: offset, end, byteStart: byteOffset, byteEnd });
    offset = end;
    byteOffset = byteEnd;
  }
  return chars;
}

function scanDelimitedTokens(
  text: string,
  chars: readonly SourceChar[],
  isDelimiter: (value: string) => boolean,
  isContinuation?: (value: string) => boolean,
): SourceToken[] {
  const result: SourceToken[] = [];
  let start: SourceChar | undefined;
  let previous: SourceChar | undefined;
  for (const current of chars) {
    if (isDelimiter(current.text) && !(start !== undefined && isContinuation?.(current.text))) {
      if (start !== undefined && previous !== undefined) {
        result.push({
          text: text.slice(start.start, previous.end),
          position: result.length,
          positionLength: 1,
          offsetFrom: start.byteStart,
          offsetTo: previous.byteEnd,
        });
      }
      start = undefined;
      previous = undefined;
    } else {
      start ??= current;
      previous = current;
    }
  }
  if (start !== undefined && previous !== undefined) {
    result.push({
      text: text.slice(start.start, previous.end),
      position: result.length,
      positionLength: 1,
      offsetFrom: start.byteStart,
      offsetTo: previous.byteEnd,
    });
  }
  return result;
}

function tokenizeCode(text: string, chars: readonly SourceChar[], indexOperators: boolean): SourceToken[] {
  const result: SourceToken[] = [];
  for (let index = 0; index < chars.length;) {
    const current = chars[index]!;
    if (identifierCharacter.test(current.text)) {
      let endIndex = index + 1;
      while (endIndex < chars.length && identifierCharacter.test(chars[endIndex]!.text)) endIndex += 1;
      const last = chars[endIndex - 1]!;
      result.push({
        text: text.slice(current.start, last.end),
        position: result.length,
        positionLength: 1,
        offsetFrom: current.byteStart,
        offsetTo: last.byteEnd,
      });
      index = endIndex;
      continue;
    }
    if (indexOperators && "!%&*+-/:<=>?^|~".includes(current.text)) {
      const remaining = text.slice(current.start);
      const operator = MULTI_CHAR_OPERATORS.find((candidate) => remaining.startsWith(candidate)) ?? current.text;
      let endIndex = index + 1;
      while (endIndex < chars.length && chars[endIndex]!.start < current.start + operator.length) endIndex += 1;
      const last = chars[endIndex - 1]!;
      result.push({
        text: operator,
        position: result.length,
        positionLength: 1,
        offsetFrom: current.byteStart,
        offsetTo: last.byteEnd,
      });
      index = endIndex;
      continue;
    }
    index += 1;
  }
  return result;
}

function splitIdentifier(token: SourceToken, splitOnNumerics: boolean): SourceToken[] {
  const parts: { start: number; end: number; text: string }[] = [];
  const chars = sourceCharacters(token.text);
  let segmentStart: SourceChar | undefined;
  let segmentChars: SourceChar[] = [];
  const appendSegment = (): void => {
    if (segmentStart === undefined || segmentChars.length === 0) return;
    let partStart = 0;
    for (let index = 1; index < segmentChars.length; index += 1) {
      const previous = segmentChars[index - 1]!.text;
      const current = segmentChars[index]!.text;
      const next = segmentChars[index + 1]?.text;
      const numericBoundary = splitOnNumerics && /^[0-9]$/u.test(previous) !== /^[0-9]$/u.test(current);
      const camelBoundary = /^[\p{Ll}]$/u.test(previous) && /^[\p{Lu}]$/u.test(current);
      const acronymBoundary = /^[\p{Lu}]$/u.test(previous) && /^[\p{Lu}]$/u.test(current) &&
        next !== undefined && /^[\p{Ll}]$/u.test(next);
      if (numericBoundary || camelBoundary || acronymBoundary) {
        parts.push({
          start: segmentChars[partStart]!.start,
          end: segmentChars[index - 1]!.end,
          text: token.text.slice(segmentChars[partStart]!.start, segmentChars[index - 1]!.end),
        });
        partStart = index;
      }
    }
    const first = segmentChars[partStart]!;
    const last = segmentChars[segmentChars.length - 1]!;
    parts.push({ start: first.start, end: last.end, text: token.text.slice(first.start, last.end) });
    segmentStart = undefined;
    segmentChars = [];
  };

  for (const char of chars) {
    if (char.text === '_') appendSegment();
    else {
      segmentStart ??= char;
      segmentChars.push(char);
    }
  }
  appendSegment();
  if (parts.length <= 1) return [token];

  return parts.map((part, index) => ({
    text: part.text,
    position: token.position + index,
    positionLength: 1,
    offsetFrom: token.offsetFrom + encoder.encode(token.text.slice(0, part.start)).byteLength,
    offsetTo: token.offsetFrom + encoder.encode(token.text.slice(0, part.end)).byteLength,
  }));
}

function applyCodeIdentifierSplitting(
  tokens: readonly SourceToken[],
  splitOnNumerics: boolean,
  preserveOriginal: boolean,
): SourceToken[] {
  const result: SourceToken[] = [];
  let positionOffset = 0;
  for (const token of tokens) {
    const parts = splitIdentifier(token, splitOnNumerics);
    const position = token.position + positionOffset;
    if (parts.length <= 1) {
      result.push({ ...token, position });
      continue;
    }
    if (preserveOriginal) result.push({ ...token, position, positionLength: parts.length });
    result.push(...parts.map((part, index) => ({ ...part, position: position + index })));
    positionOffset += parts.length - 1;
  }
  return result;
}

function tokenizeNgrams(
  chars: readonly SourceChar[],
  minLength: number,
  maxLength: number,
  prefixOnly: boolean,
): SourceToken[] {
  const result: SourceToken[] = [];
  const lastStart = prefixOnly ? Math.min(0, chars.length - minLength) : chars.length - minLength;
  for (let start = 0; start <= lastStart; start += 1) {
    for (let length = minLength; length <= maxLength && start + length <= chars.length; length += 1) {
      const first = chars[start]!;
      const last = chars[start + length - 1]!;
      result.push({
        text: chars.slice(start, start + length).map((char) => char.text).join(''),
        position: 0,
        positionLength: 1,
        offsetFrom: first.byteStart,
        offsetTo: last.byteEnd,
      });
    }
  }
  return result;
}

function foldAscii(value: string): string {
  let result = '';
  for (const char of value) {
    const special = SPECIAL_ASCII_FOLDS.get(char);
    if (special !== undefined) {
      result += special;
      continue;
    }
    const decomposed = char.normalize('NFKD');
    let folded = '';
    for (const part of decomposed) {
      if (part.codePointAt(0)! <= 0x7f) folded += part;
      else if (/^\p{M}$/u.test(part)) continue;
      else folded += SPECIAL_ASCII_FOLDS.get(part) ?? '';
    }
    result += folded.length === 0 ? char : folded;
  }
  return result;
}

function validateOptions(options: LanceFtsTokenizerOptions): void {
  const baseTokenizer = options.baseTokenizer ?? 'simple';
  if (!['simple', 'whitespace', 'raw', 'code', 'ngram'].includes(baseTokenizer)) {
    throw new LanceError('INVALID_ARGUMENT', `Unsupported Lance FTS base tokenizer ${String(baseTokenizer)}`);
  }
  if (options.language !== undefined && !isLanceFtsLanguage(options.language)) {
    throw new LanceError('INVALID_ARGUMENT', `Unsupported Lance FTS language ${String(options.language)}`);
  }
  if (options.stem !== undefined && typeof options.stem !== 'boolean') {
    throw new LanceError('INVALID_ARGUMENT', 'FTS stem must be a boolean');
  }
  if (options.removeStopWords !== undefined && typeof options.removeStopWords !== 'boolean') {
    throw new LanceError('INVALID_ARGUMENT', 'FTS removeStopWords must be a boolean');
  }
  if (options.customStopWords !== undefined &&
      (!Array.isArray(options.customStopWords) || options.customStopWords.some((word) => typeof word !== 'string'))) {
    throw new LanceError('INVALID_ARGUMENT', 'FTS customStopWords must be an array of strings');
  }
  if (options.maxTokenLength !== undefined && options.maxTokenLength !== null &&
      (!Number.isSafeInteger(options.maxTokenLength) || options.maxTokenLength < 0)) {
    throw new LanceError('INVALID_ARGUMENT', 'Maximum FTS token length must be a non-negative safe integer');
  }
  if (baseTokenizer !== 'code' && (
    options.splitIdentifiers !== undefined || options.splitOnNumerics !== undefined ||
    options.preserveOriginal !== undefined || options.indexOperators !== undefined
  )) {
    throw new LanceError('INVALID_ARGUMENT', 'Code tokenizer options require baseTokenizer="code"');
  }
  if (baseTokenizer !== 'ngram' && (
    options.minNgramLength !== undefined || options.maxNgramLength !== undefined || options.prefixOnly !== undefined
  )) {
    throw new LanceError('INVALID_ARGUMENT', 'N-gram options require baseTokenizer="ngram"');
  }
  const minLength = options.minNgramLength ?? 3;
  const maxLength = options.maxNgramLength ?? 3;
  if (baseTokenizer === 'ngram' && (!Number.isSafeInteger(minLength) || !Number.isSafeInteger(maxLength) ||
      minLength <= 0 || maxLength < minLength)) {
    throw new LanceError('INVALID_ARGUMENT', 'N-gram lengths must be positive integers with max at least min');
  }
}

/**
 * Tokenize text with Lance's base tokenizers and analyzer filters. Offsets are
 * UTF-8 byte offsets, matching Lance token records.
 */
export function tokenizeLanceBaseText(
  text: string,
  options: LanceFtsTokenizerOptions = {},
): LanceFtsToken[] {
  if (typeof text !== 'string') {
    throw new LanceError('INVALID_ARGUMENT', 'Lance FTS input must be a string');
  }
  validateOptions(options);
  const baseTokenizer = options.baseTokenizer ?? 'simple';
  const chars = sourceCharacters(text);
  let tokens: SourceToken[];
  if (baseTokenizer === 'simple') {
    tokens = scanDelimitedTokens(text, chars, (char) => !alphanumericCharacter.test(char), (char) => wordMark.test(char));
  } else if (baseTokenizer === 'whitespace') {
    tokens = scanDelimitedTokens(text, chars, (char) => asciiWhitespaceCharacter.test(char));
  } else if (baseTokenizer === 'raw') {
    tokens = [{ text, position: 0, positionLength: 1, offsetFrom: 0, offsetTo: encoder.encode(text).byteLength }];
  } else if (baseTokenizer === 'code') {
    tokens = tokenizeCode(text, chars, options.indexOperators ?? false);
    if (options.splitIdentifiers === true) {
      tokens = applyCodeIdentifierSplitting(
        tokens,
        options.splitOnNumerics ?? true,
        options.preserveOriginal ?? true,
      );
    }
  } else {
    tokens = tokenizeNgrams(
      chars,
      options.minNgramLength ?? 3,
      options.maxNgramLength ?? 3,
      options.prefixOnly ?? false,
    );
  }

  const maxTokenLength = options.maxTokenLength;
  if (maxTokenLength !== undefined && maxTokenLength !== null) {
    tokens = tokens.filter((token) => encoder.encode(token.text).byteLength < maxTokenLength);
  }
  if (options.lowerCase === true) tokens = tokens.map((token) => ({ ...token, text: token.text.toLowerCase() }));
  if (options.stem === true) {
    const stemmer = stemmerFor(options.language ?? 'English');
    tokens = tokens.map((token) => ({ ...token, text: stemmer(token.text) }));
  }
  if (options.removeStopWords === true) {
    const stopWords = stopWordsForOptions(options, options.language ?? 'English');
    tokens = tokens.filter((token) => !stopWords.has(token.text));
  }
  if (options.asciiFolding === true) tokens = tokens.map((token) => ({ ...token, text: foldAscii(token.text) }));
  return tokens;
}
