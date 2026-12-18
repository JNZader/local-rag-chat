import { DEFAULT_RETRIEVER } from './defaults.js';
import {
  boundedEditDistance,
  normalizeWord,
  typoBudget,
  type Tokenizer,
  tokenizerFromConfig,
} from './text.js';
import type {
  ChatConfig,
  QaChunk,
  RetrievalFallback,
  RetrievalOptions,
  RetrievalResult,
  ScoredChunk,
} from './types.js';

/**
 * Pluggable retrieval contract. Custom implementations (e.g. Orama hybrid,
 * vector search, static or neural embeddings) only need to implement `retrieve`,
 * which may return its result synchronously or as a Promise.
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
  ): RetrievalResult | Promise<RetrievalResult>;
}

export interface Bm25Retriever extends Retriever {
  readonly tokenizer: Tokenizer;
  retrieve(
    query: string,
    chunks: readonly QaChunk[],
    locale: string,
    options?: RetrievalOptions
  ): RetrievalResult;
}

function titleText(chunk: QaChunk): string {
  return `${chunk.title} ${chunk.heading ?? ''}`;
}

function haystack(chunk: QaChunk): string {
  return `${titleText(chunk)} ${chunk.text}`;
}

interface IndexedDocument {
  chunk: QaChunk;
  terms: Map<string, number>;
  titleTerms: Set<string>;
  length: number;
}

/** Tokenized view of one locale of a corpus, built once and reused across queries. */
interface LocaleIndex {
  documents: IndexedDocument[];
  averageLength: number;
  documentFrequency: Map<string, number>;
  /** Sorted distinct terms of the locale, for prefix lookups. */
  vocabulary: string[];
}

function buildLocaleIndex(
  chunks: readonly QaChunk[],
  locale: string,
  tokenizer: Tokenizer
): LocaleIndex {
  const scoped = chunks.filter((chunk) => chunk.locale === locale);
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
  return {
    documents,
    averageLength,
    documentFrequency,
    vocabulary: [...documentFrequency.keys()].sort(),
  };
}

/**
 * Per-retriever cache of locale indexes keyed by the corpus array identity and
 * then by locale. Entries disappear with the corpus array (WeakMap).
 */
export class CorpusIndexCache<T> {
  private readonly byCorpus = new WeakMap<readonly QaChunk[], Map<string, T>>();

  get(chunks: readonly QaChunk[], locale: string, build: () => T): T {
    let byLocale = this.byCorpus.get(chunks);
    if (!byLocale) {
      byLocale = new Map();
      this.byCorpus.set(chunks, byLocale);
    }
    if (byLocale.has(locale)) return byLocale.get(locale) as T;
    const built = build();
    byLocale.set(locale, built);
    return built;
  }
}

/** How a query token is matched against the indexed vocabulary. */
interface TokenMatch {
  /** Indexed term the query token stands for. */
  term: string;
  /** Multiplier applied to the token weight (1 for exact matches). */
  factor: number;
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
 *
 * Fallback: when exact matching returns no chunk at all, prefix matching and
 * bounded typo tolerance are tried once, with reduced weights. A fallback
 * result is kept only when EVERY informative token of the question resolves
 * to corpus vocabulary, so junk or off-topic tokens still lead to abstention.
 *
 * The tokenized corpus is cached per corpus array and locale; treat chunk
 * objects as immutable after they are first searched.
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
  const fallbackSettings = settings.fallback ?? {};
  const typoEnabled = fallbackSettings.typoTolerance ?? DEFAULT_RETRIEVER.fallback.typoTolerance;
  const prefixEnabled = fallbackSettings.prefixMatching ?? DEFAULT_RETRIEVER.fallback.prefixMatching;
  const typoWeight = fallbackSettings.typoWeight ?? DEFAULT_RETRIEVER.fallback.typoWeight;
  const prefixWeight = fallbackSettings.prefixWeight ?? DEFAULT_RETRIEVER.fallback.prefixWeight;
  const minPrefixLength = fallbackSettings.minPrefixLength ?? DEFAULT_RETRIEVER.fallback.minPrefixLength;
  const maxPrefixExpansions =
    fallbackSettings.maxPrefixExpansions ?? DEFAULT_RETRIEVER.fallback.maxPrefixExpansions;
  const shortcuts = (settings.shortcuts ?? []).map((shortcut) => ({
    ...shortcut,
    triggerSet: new Set(shortcut.triggers.map(normalizeWord)),
    requirePure: shortcut.requirePure ?? true,
    skipWhenRankedHasKind: shortcut.skipWhenRankedHasKind ?? true,
  }));
  const cache = new CorpusIndexCache<LocaleIndex>();

  function indexFor(chunks: readonly QaChunk[], locale: string): LocaleIndex {
    return cache.get(chunks, locale, () => buildLocaleIndex(chunks, locale, tokenizer));
  }

  function prefixExpansions(token: string, index: LocaleIndex): string[] {
    if (token.length < minPrefixLength) return [];
    const found: string[] = [];
    for (const term of index.vocabulary) {
      if (term.length > token.length && term.startsWith(token)) {
        found.push(term);
        if (found.length > maxPrefixExpansions) return [];
      }
    }
    return found;
  }

  function typoCorrections(token: string, index: LocaleIndex): string[] {
    const budget = typoBudget(token);
    if (budget === 0) return [];
    let best = budget + 1;
    let found: string[] = [];
    for (const term of index.vocabulary) {
      if (Math.abs(term.length - token.length) > budget) continue;
      const distance = boundedEditDistance(token, term, budget);
      if (distance > budget || distance > best) continue;
      if (distance < best) {
        best = distance;
        found = [term];
      } else {
        found.push(term);
      }
    }
    return found;
  }

  /** Resolves one unmatched query token to prefix or typo variants, or null. */
  function resolveFallback(
    token: string,
    index: LocaleIndex
  ): { matches: TokenMatch[]; kind: RetrievalFallback } | null {
    if (prefixEnabled) {
      const expansions = prefixExpansions(token, index);
      if (expansions.length > 0) {
        return {
          matches: expansions.map((term) => ({ term, factor: prefixWeight })),
          kind: 'prefix',
        };
      }
    }
    if (typoEnabled) {
      const corrections = typoCorrections(token, index);
      if (corrections.length > 0) {
        return {
          matches: corrections.map((term) => ({ term, factor: typoWeight })),
          kind: 'typo',
        };
      }
    }
    return null;
  }

  function rank(
    index: LocaleIndex,
    coreTokens: readonly string[],
    scoringTokens: ReadonlyArray<{ token: string; weight: number }>,
    resolved: ReadonlyMap<string, TokenMatch[]> | null,
    limit: number,
    preferSlug: string | null
  ): ScoredChunk[] {
    const { documents, averageLength, documentFrequency } = index;
    const idf = (token: string): number => {
      const df = documentFrequency.get(token) ?? 0;
      return Math.log(1 + (documents.length - df + 0.5) / (df + 0.5));
    };
    // Fallback qualification is strict: every core token must be accounted for.
    const required = resolved ? 1 : floor;

    const scored = documents.map((entry) => {
      const has = (term: string) => entry.terms.has(term) || entry.titleTerms.has(term);
      const variants = (token: string): TokenMatch[] =>
        resolved?.get(token) ?? [{ term: token, factor: 1 }];

      const matchedCore = new Set(
        coreTokens.filter((token) => variants(token).some((match) => has(match.term)))
      );

      let score = 0;
      for (const { token, weight } of scoringTokens) {
        let best = 0;
        for (const match of variants(token)) {
          const tf = entry.terms.get(match.term);
          if (!tf && !entry.titleTerms.has(match.term)) continue;
          const frequency = tf ?? 0;
          const saturation =
            (frequency * (k1 + 1)) / (frequency + k1 * (1 - b + (b * entry.length) / averageLength));
          const bonus = entry.titleTerms.has(match.term) ? titleBonus : 0;
          best = Math.max(best, match.factor * idf(match.term) * (saturation + bonus));
        }
        score += weight * best;
      }

      const qualified = matchedCore.size / coreTokens.length >= required;
      let multiplier = 1;
      if (preferSlug !== null && entry.chunk.slug === preferSlug) multiplier *= preferBoost;
      multiplier *= kindBoosts[entry.chunk.kind] ?? 1;
      multiplier *= slugBoosts[entry.chunk.slug] ?? 1;
      return { chunk: entry.chunk, qualified, score: score * multiplier };
    });

    return scored
      .filter((entry) => entry.qualified && entry.score > 0)
      .sort((left, right) => right.score - left.score)
      .slice(0, limit)
      .map((entry) => ({ chunk: entry.chunk, score: entry.score }));
  }

  function applyShortcuts(
    coreTokens: readonly string[],
    index: LocaleIndex,
    ranked: readonly QaChunk[],
    limit: number
  ): RetrievalResult | null {
    for (const shortcut of shortcuts) {
      if (!coreTokens.some((token) => shortcut.triggerSet.has(token))) continue;
      if (shortcut.requirePure && !coreTokens.every((token) => shortcut.triggerSet.has(token))) continue;
      if (shortcut.skipWhenRankedHasKind && ranked.some((chunk) => shortcut.kinds.includes(chunk.kind))) {
        continue;
      }
      const needles = (shortcut.titleIncludes ?? []).map((needle) => needle.toLowerCase());
      const match = index.documents.find(({ chunk }) => {
        if (!shortcut.kinds.includes(chunk.kind)) return false;
        if (needles.length === 0) return true;
        const heading = titleText(chunk).toLowerCase();
        return needles.some((needle) => heading.includes(needle));
      });
      if (match) {
        return {
          chunks: [match.chunk],
          scored: [{ chunk: match.chunk, score: 1 }],
          coreTokens: [...coreTokens],
          shortcut: shortcut.id,
        };
      }
    }
    return null;
  }

  function retrieve(
    query: string,
    chunks: readonly QaChunk[],
    locale: string,
    options?: RetrievalOptions
  ): RetrievalResult {
    const coreTokens = [...new Set(tokenizer.tokenize(query))];
    const limit = options?.topK ?? topK;
    const empty: RetrievalResult = { chunks: [], scored: [], coreTokens, shortcut: null };
    if (coreTokens.length === 0 || chunks.length === 0) return empty;
    const index = indexFor(chunks, locale);
    if (index.documents.length === 0) return empty;

    const priorTokens = options?.priorQuery
      ? [...new Set(tokenizer.tokenize(options.priorQuery))].filter(
          (token) => !coreTokens.includes(token)
        )
      : [];
    const scoringTokens = [
      ...tokenizer.expand(coreTokens, 1),
      ...tokenizer.expand(priorTokens, priorWeight),
    ];
    const preferSlug = options?.preferSlug ?? null;

    const rankedEntries = rank(index, coreTokens, scoringTokens, null, limit, preferSlug);
    const ranked = rankedEntries.map((entry) => entry.chunk);
    const shortcut = applyShortcuts(coreTokens, index, ranked, limit);
    if (shortcut) return shortcut;
    if (rankedEntries.length > 0 || (!typoEnabled && !prefixEnabled)) {
      return { chunks: ranked, scored: rankedEntries, coreTokens, shortcut: null };
    }

    // Fallback pass: only reached when exact matching (and shortcuts) found nothing.
    const resolved = new Map<string, TokenMatch[]>();
    const kinds = new Set<RetrievalFallback>();
    for (const token of coreTokens) {
      if (index.documentFrequency.has(token)) {
        resolved.set(token, [{ term: token, factor: 1 }]);
        continue;
      }
      const resolution = resolveFallback(token, index);
      if (!resolution) return empty;
      resolved.set(token, resolution.matches);
      kinds.add(resolution.kind);
    }
    if (kinds.size === 0) return empty;

    // Synonym and prior-turn tokens keep their exact behaviour in the fallback pass.
    const fallbackRanked = rank(index, coreTokens, scoringTokens, resolved, limit, preferSlug);
    if (fallbackRanked.length === 0) return empty;
    return {
      chunks: fallbackRanked.map((entry) => entry.chunk),
      scored: fallbackRanked,
      coreTokens,
      shortcut: null,
      fallback: kinds.size > 1 ? 'mixed' : ([...kinds][0] as RetrievalFallback),
    };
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

