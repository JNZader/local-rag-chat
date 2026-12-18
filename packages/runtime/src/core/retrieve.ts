import { DEFAULT_RETRIEVER } from './defaults.js';
import { normalizeWord, type Tokenizer, tokenizerFromConfig } from './text.js';
import type {
  ChatConfig,
  QaChunk,
  RetrievalOptions,
  RetrievalResult,
  ScoredChunk,
} from './types.js';

/**
 * Pluggable retrieval contract. Custom implementations (e.g. Orama hybrid,
 * vector search, static embeddings) only need to implement `retrieve`.
 * When `tokenizer` is omitted, `prepareTurn` falls back to the config tokenizer
 * for greeting detection.
 */
export interface Retriever {
  readonly tokenizer?: Tokenizer;
  retrieve(
    query: string,
    chunks: readonly QaChunk[],
    locale: string,
    options?: RetrievalOptions
  ): RetrievalResult;
}

export interface Bm25Retriever extends Retriever {
  readonly tokenizer: Tokenizer;
}

function titleText(chunk: QaChunk): string {
  return `${chunk.title} ${chunk.heading ?? ''}`;
}

function haystack(chunk: QaChunk): string {
  return `${titleText(chunk)} ${chunk.text}`;
}

/**
 * Deterministic lexical retrieval with idf-weighted ranking.
 *
 * Ranking: BM25-style saturation over the query tokens (synonyms and the
 * prior turn's tokens discounted), a bonus for title/heading matches, a boost
 * for the slug the user is viewing, and optional per-kind / per-slug
 * multipliers. Qualification: a chunk must contain at least `coreTokenFloor`
 * of the CURRENT question's tokens, so neither prior context nor ubiquitous
 * tokens alone can rescue an unrelated chunk.
 */
export function createBm25Retriever(config: ChatConfig): Bm25Retriever {
  const tokenizer = tokenizerFromConfig(config);
  const settings = config.retriever ?? {};
  const topK = settings.topK ?? DEFAULT_RETRIEVER.topK;
  const floor = settings.coreTokenFloor ?? DEFAULT_RETRIEVER.coreTokenFloor;
  const k1 = settings.k1 ?? DEFAULT_RETRIEVER.k1;
  const b = settings.b ?? DEFAULT_RETRIEVER.b;
  const priorWeight = settings.priorQueryWeight ?? DEFAULT_RETRIEVER.priorQueryWeight;
  const titleBonus = settings.boosters?.titleBonus ?? DEFAULT_RETRIEVER.titleBonus;
  const preferBoost = settings.boosters?.preferSlug ?? DEFAULT_RETRIEVER.preferSlug;
  const kindBoosts = settings.boosters?.kinds ?? {};
  const slugBoosts = settings.boosters?.slugs ?? {};
  const shortcuts = (settings.shortcuts ?? []).map((shortcut) => ({
    ...shortcut,
    triggerSet: new Set(shortcut.triggers.map(normalizeWord)),
    requirePure: shortcut.requirePure ?? true,
    skipWhenRankedHasKind: shortcut.skipWhenRankedHasKind ?? true,
  }));

  function retrieve(
    query: string,
    chunks: readonly QaChunk[],
    locale: string,
    options?: RetrievalOptions
  ): RetrievalResult {
    const scoped = chunks.filter((chunk) => chunk.locale === locale);
    const coreTokens = [...new Set(tokenizer.tokenize(query))];
    const limit = options?.topK ?? topK;
    const empty: RetrievalResult = { chunks: [], scored: [], coreTokens, shortcut: null };
    if (coreTokens.length === 0 || scoped.length === 0) return empty;

    const priorTokens = options?.priorQuery
      ? [...new Set(tokenizer.tokenize(options.priorQuery))].filter(
          (token) => !coreTokens.includes(token)
        )
      : [];
    const scoringTokens = [
      ...tokenizer.expand(coreTokens, 1),
      ...tokenizer.expand(priorTokens, priorWeight),
    ];

    const documents = scoped.map((chunk) => {
      const tokens = tokenizer.tokenize(haystack(chunk));
      const terms = new Map<string, number>();
      for (const token of tokens) terms.set(token, (terms.get(token) ?? 0) + 1);
      const titleTerms = new Set(
        tokenizer.tokenize(titleText(chunk)).filter((token) => !tokenizer.genericTitleTokens.has(token))
      );
      return { chunk, terms, titleTerms, length: tokens.length };
    });
    const averageLength =
      documents.reduce((total, entry) => total + entry.length, 0) / documents.length || 1;

    const documentFrequency = new Map<string, number>();
    for (const entry of documents) {
      for (const token of entry.terms.keys()) {
        documentFrequency.set(token, (documentFrequency.get(token) ?? 0) + 1);
      }
    }
    const idf = (token: string): number => {
      const df = documentFrequency.get(token) ?? 0;
      return Math.log(1 + (scoped.length - df + 0.5) / (df + 0.5));
    };

    const preferSlug = options?.preferSlug ?? null;
    const scored = documents.map((entry) => {
      const matchedCore = new Set(
        coreTokens.filter((token) => entry.terms.has(token) || entry.titleTerms.has(token))
      );

      let score = 0;
      for (const { token, weight } of scoringTokens) {
        const tf = entry.terms.get(token);
        if (!tf && !entry.titleTerms.has(token)) continue;
        const frequency = tf ?? 0;
        const saturation =
          (frequency * (k1 + 1)) / (frequency + k1 * (1 - b + (b * entry.length) / averageLength));
        const bonus = entry.titleTerms.has(token) ? titleBonus : 0;
        score += weight * idf(token) * (saturation + bonus);
      }

      const qualified = matchedCore.size / coreTokens.length >= floor;
      let multiplier = 1;
      if (preferSlug !== null && entry.chunk.slug === preferSlug) multiplier *= preferBoost;
      multiplier *= kindBoosts[entry.chunk.kind] ?? 1;
      multiplier *= slugBoosts[entry.chunk.slug] ?? 1;
      return { chunk: entry.chunk, qualified, score: score * multiplier };
    });

    const rankedEntries: ScoredChunk[] = scored
      .filter((entry) => entry.qualified && entry.score > 0)
      .sort((left, right) => right.score - left.score)
      .slice(0, limit)
      .map((entry) => ({ chunk: entry.chunk, score: entry.score }));
    const ranked = rankedEntries.map((entry) => entry.chunk);

    for (const shortcut of shortcuts) {
      if (!coreTokens.some((token) => shortcut.triggerSet.has(token))) continue;
      if (shortcut.requirePure && !coreTokens.every((token) => shortcut.triggerSet.has(token))) continue;
      if (shortcut.skipWhenRankedHasKind && ranked.some((chunk) => shortcut.kinds.includes(chunk.kind))) {
        continue;
      }
      const needles = (shortcut.titleIncludes ?? []).map((needle) => needle.toLowerCase());
      const match = scoped.find((chunk) => {
        if (!shortcut.kinds.includes(chunk.kind)) return false;
        if (needles.length === 0) return true;
        const heading = titleText(chunk).toLowerCase();
        return needles.some((needle) => heading.includes(needle));
      });
      if (match) {
        return {
          chunks: [match],
          scored: [{ chunk: match, score: 1 }],
          coreTokens,
          shortcut: shortcut.id,
        };
      }
    }

    return { chunks: ranked, scored: rankedEntries, coreTokens, shortcut: null };
  }

  return { tokenizer, retrieve };
}

/** Default retriever factory (zero-dependency BM25). */
export function createRetriever(config: ChatConfig): Bm25Retriever {
  return createBm25Retriever(config);
}

/** Returns `custom` when provided, otherwise builds the default BM25 retriever. */
export function resolveRetriever(config: ChatConfig, custom?: Retriever): Retriever {
  return custom ?? createRetriever(config);
}

/** One-shot convenience wrapper. Prefer `createRetriever` when answering many queries. */
export function retrieveChunks(
  query: string,
  chunks: readonly QaChunk[],
  locale: string,
  config: ChatConfig,
  options?: RetrievalOptions
): QaChunk[] {
  return createRetriever(config).retrieve(query, chunks, locale, options).chunks;
}
