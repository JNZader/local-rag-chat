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
  const greetings = new Set<string>();
  for (const word of options.greetingWords ?? []) greetings.add(normalize(word));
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
    for (const token of tokens) {
      if (greetings.has(token)) {
        sawGreeting = true;
        continue;
      }
      if (token.length < 3) continue;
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
export function tokenizerFromConfig(config: ChatConfig): Tokenizer {
  const retriever = config.retriever ?? {};
  const locales = config.locales.supported;
  const custom = flatten(retriever.stopwords, locales);
  const stopwords = retriever.replaceDefaultStopwords
    ? custom
    : [...defaultsFor(DEFAULT_STOPWORDS, locales), ...custom];
  const greetingWords = [
    ...defaultsFor(DEFAULT_GREETING_WORDS, locales),
    ...flatten(config.greeting?.words, locales),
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
