import { DEFAULT_GREETING_WORDS, DEFAULT_RETRIEVER, DEFAULT_STOPWORDS } from './defaults.js';
import type { ChatConfig } from './types.js';

export function normalize(value: string): string {
  return value
    .normalize('NFD')
    .replace(/[̀-ͯ]/g, '')
    .toLowerCase();
}

/**
 * Naive plural stemmer applied identically to corpus and query text so both
 * sides agree. Only a trailing "s" is stripped: vowel-final plurals dominate
 * most corpora, and stripping "es" as well would split them into mismatched
 * stems.
 */
export function stemPlural(token: string): string {
  if (token.endsWith('s') && token.length >= 4) return token.slice(0, -1);
  return token;
}

/** Normalizes and stems a configured word the same way the corpus is processed. */
export function normalizeWord(word: string): string {
  return stemPlural(
    normalize(word)
      .replace(/[^a-z0-9]+/g, ' ')
      .trim()
  );
}

export interface WeightedToken {
  token: string;
  weight: number;
}

export interface Tokenizer {
  tokenize(value: string): string[];
  expand(tokens: readonly string[], weight?: number): WeightedToken[];
  isGreeting(query: string): boolean;
  genericTitleTokens: ReadonlySet<string>;
}

export interface TokenizerOptions {
  stopwords?: Iterable<string>;
  synonyms?: Record<string, readonly string[]>;
  synonymWeight?: number;
  minTokenLength?: number;
  greetingWords?: Iterable<string>;
  genericTitleTokens?: Iterable<string>;
}

/** Pure builder, independent of ChatConfig, so it can be used on its own. */
export function createTokenizer(options: TokenizerOptions = {}): Tokenizer {
  const stopwords = new Set<string>();
  for (const word of options.stopwords ?? []) stopwords.add(normalize(word));
  const minLength = options.minTokenLength ?? DEFAULT_RETRIEVER.minTokenLength;
  const synonymWeight = options.synonymWeight ?? DEFAULT_RETRIEVER.synonymWeight;

  const synonymTable = new Map<string, string[]>();
  for (const [key, list] of Object.entries(options.synonyms ?? {})) {
    synonymTable.set(
      normalizeWord(key),
      list.map(normalizeWord).filter((entry) => entry.length > 0)
    );
  }
  const greetingWords = new Set<string>();
  const greetingPhrases: string[][] = [];
  for (const entry of options.greetingWords ?? []) {
    const parts = normalize(entry)
      .replace(/[^a-z0-9]+/g, ' ')
      .split(' ')
      .filter((part) => part.length > 0);
    if (parts.length === 1) greetingWords.add(parts[0]!);
    else if (parts.length > 1) greetingPhrases.push(parts);
  }
  greetingPhrases.sort((left, right) => right.length - left.length);
  const genericTitleTokens = new Set<string>();
  for (const word of options.genericTitleTokens ?? []) genericTitleTokens.add(normalizeWord(word));

  function tokenize(value: string): string[] {
    return normalize(value)
      .replace(/[^a-z0-9]+/g, ' ')
      .split(' ')
      .filter((token) => token.length >= minLength && !stopwords.has(token))
      .map(stemPlural);
  }

  function expand(tokens: readonly string[], weight = 1): WeightedToken[] {
    const weighted: WeightedToken[] = tokens.map((token) => ({ token, weight }));
    const seen = new Set(tokens);
    for (const token of tokens) {
      for (const synonym of synonymTable.get(token) ?? []) {
        if (seen.has(synonym)) continue;
        seen.add(synonym);
        weighted.push({ token: synonym, weight: weight * synonymWeight });
      }
    }
    return weighted;
  }

  function isGreeting(query: string): boolean {
    const tokens = normalize(query)
      .replace(/[^a-z0-9]+/g, ' ')
      .split(' ')
      .filter((token) => token.length > 0);
    if (tokens.length === 0) return false;
    let sawGreeting = false;
    let index = 0;
    while (index < tokens.length) {
      let matchedPhrase = 0;
      for (const phrase of greetingPhrases) {
        if (index + phrase.length > tokens.length) continue;
        let ok = true;
        for (let offset = 0; offset < phrase.length; offset += 1) {
          if (tokens[index + offset] !== phrase[offset]) {
            ok = false;
            break;
          }
        }
        if (ok) {
          matchedPhrase = phrase.length;
          break;
        }
      }
      if (matchedPhrase > 0) {
        sawGreeting = true;
        index += matchedPhrase;
        continue;
      }
      if (greetingWords.has(tokens[index]!)) {
        sawGreeting = true;
        index += 1;
        continue;
      }
      return false;
    }
    return sawGreeting;
  }

  return { tokenize, expand, isGreeting, genericTitleTokens };
}

function flatten(value: string[] | Record<string, string[]> | undefined, locales: string[]): string[] {
  if (!value) return [];
  if (Array.isArray(value)) return value;
  return locales.flatMap((locale) => value[locale] ?? []);
}

function defaultsFor(table: Record<string, readonly string[]>, locales: string[]): string[] {
  return locales.flatMap((locale) => [...(table[locale] ?? [])]);
}

/**
 * Builds the tokenizer a ChatConfig describes. Built-in stopword and greeting
 * lists exist for a few languages and are looked up from `locales.supported`;
 * consumer lists are added on top (or replace them).
 */
export function tokenizerFromConfig(config: ChatConfig, locale?: string): Tokenizer {
  const retriever = config.retriever ?? {};
  const activeLocale = locale && locale.trim() ? locale : config.locales.default;
  const stopwordLocales = [activeLocale];
  const custom = flatten(retriever.stopwords, stopwordLocales);
  const defaultStopwords = defaultsFor(DEFAULT_STOPWORDS, stopwordLocales);
  const fallbackStopwords =
    defaultStopwords.length > 0
      ? defaultStopwords
      : defaultsFor(DEFAULT_STOPWORDS, [config.locales.default]);
  const stopwords = retriever.replaceDefaultStopwords
    ? custom
    : [...fallbackStopwords, ...custom];
  const greetingLocales = config.locales.supported;
  const greetingWords = [
    ...defaultsFor(DEFAULT_GREETING_WORDS, greetingLocales),
    ...flatten(config.greeting?.words, greetingLocales),
  ];
  return createTokenizer({
    stopwords,
    synonyms: retriever.synonyms,
    synonymWeight: retriever.synonymWeight,
    minTokenLength: retriever.minTokenLength,
    greetingWords,
    genericTitleTokens: retriever.genericTitleTokens,
  });
}

/**
 * Optimal string alignment distance (Levenshtein plus adjacent transposition
 * as a single edit), giving up as soon as every alignment exceeds `max`.
 * Returns the distance, or `max + 1` when it is larger than `max`.
 */
export function boundedEditDistance(a: string, b: string, max: number): number {
  if (a === b) return 0;
  if (max <= 0) return 1;
  if (Math.abs(a.length - b.length) > max) return max + 1;
  const rows = a.length;
  const cols = b.length;
  let prev2: number[] = [];
  let prev: number[] = Array.from({ length: cols + 1 }, (_, j) => j);
  for (let i = 1; i <= rows; i += 1) {
    const current: number[] = [i];
    let rowMin = i;
    for (let j = 1; j <= cols; j += 1) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      let value = Math.min(
        (prev[j] ?? 0) + 1,
        (current[j - 1] ?? 0) + 1,
        (prev[j - 1] ?? 0) + cost
      );
      if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) {
        value = Math.min(value, (prev2[j - 2] ?? 0) + 1);
      }
      current.push(value);
      if (value < rowMin) rowMin = value;
    }
    if (rowMin > max) return max + 1;
    prev2 = prev;
    prev = current;
  }
  const distance = prev[cols] ?? max + 1;
  return distance > max ? max + 1 : distance;
}

/**
 * Edit budget for typo tolerance: none below 4 characters, 1 for 4-7
 * characters, 2 from 8 characters.
 */
export function typoBudget(token: string): number {
  if (token.length < 4) return 0;
  return token.length <= 7 ? 1 : 2;
}
