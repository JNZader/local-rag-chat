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

export const FOLLOW_UP_MARKERS = new Set([
  'eso', 'esto', 'ese', 'esa', 'esos', 'esas', 'estos', 'estas', 'ellos', 'ellas', 'aquello', 'mismo', 'misma',
  'it', 'its', 'that', 'this', 'they', 'them', 'those', 'these',
]);
const FOLLOW_UP_STARTERS = new Set(['y', 'and', 'pero', 'but']);
const FOLLOW_UP_PREFIXES = [
  'what about ', 'how about ', 'tell me more', 'and what ', 'and how ',
  'que hay de ', 'y sobre ', 'contame mas', 'cuentame mas',
];
export const GENERIC_FOLLOW_UP_TOKENS = new Set([
  'me', 'us', 'you', 'him', 'her', 'te', 'le', 'les', 'nos', 'lo', 'la', 'los', 'las', 'se',
  'work', 'works', 'working', 'more', 'tell', 'detail', 'details', 'explain',
  'example', 'examples', 'use', 'used', 'using', 'help', 'mean', 'means',
  'funciona', 'funcionan', 'mas', 'detalle', 'detalles', 'explica', 'explicame',
  'contame', 'cuentame', 'ejemplo', 'ejemplos', 'usa', 'usan', 'usar', 'sirve',
  'sirven', 'hace', 'hacen', 'ayuda',
]);

const STEMMED_FOLLOW_UP_MARKERS = new Set([...FOLLOW_UP_MARKERS].map(normalizeWord));
const STEMMED_GENERIC_FOLLOW_UP_TOKENS = new Set([...GENERIC_FOLLOW_UP_TOKENS].map(normalizeWord));

export function isFollowUpFillerToken(token: string): boolean {
  const stemmed = normalizeWord(token);
  return (
    FOLLOW_UP_MARKERS.has(token) ||
    STEMMED_FOLLOW_UP_MARKERS.has(token) ||
    STEMMED_FOLLOW_UP_MARKERS.has(stemmed) ||
    GENERIC_FOLLOW_UP_TOKENS.has(token) ||
    STEMMED_GENERIC_FOLLOW_UP_TOKENS.has(token) ||
    STEMMED_GENERIC_FOLLOW_UP_TOKENS.has(stemmed)
  );
}

function rawNormalizedWords(text: string): string[] {
  return text
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .split(/[^\p{L}\p{N}]+/u)
    .filter(Boolean);
}

/**
 * Detects whether `query` is a short multi-turn follow-up to `priorQuery`
 * (0 content tokens, a 1-token interrogative follow-up, or a short question
 * containing an anaphora/continuation marker in EN/ES). Standalone topic
 * shifts and bare unrelated single-word queries return false.
 */
function hasFollowUpSignal(raw: readonly string[]): boolean {
  if (raw.length === 0) return false;
  if (FOLLOW_UP_STARTERS.has(raw[0] ?? '')) return true;
  if (raw.some((word) => FOLLOW_UP_MARKERS.has(word))) return true;
  const joined = raw.join(' ');
  return FOLLOW_UP_PREFIXES.some((prefix) => joined.startsWith(prefix));
}

export function isShortFollowUp(
  query: string,
  coreTokens: readonly string[],
  priorQuery?: string | null
): boolean {
  if (!priorQuery || !priorQuery.trim()) return false;
  const raw = rawNormalizedWords(query);
  if (raw.length === 0) return false;
  if (coreTokens.length === 0) return hasFollowUpSignal(raw);
  if (coreTokens.length <= 3) return hasFollowUpSignal(raw);
  return false;
}

/**
 * Selects up to `limit` scored chunks while capping each slug to `maxPerSlug`
 * during the first pass. If fewer than `limit` chunks were picked (e.g. a
 * single-slug page), remaining slots are backfilled from deferred chunks.
 * Pass `maxPerSlug <= 0` to disable the cap.
 */
export function selectWithSlugCap(
  scored: readonly ScoredChunk[],
  limit: number,
  maxPerSlug: number
): ScoredChunk[] {
  if (limit <= 0) return [];
  if (maxPerSlug <= 0) return scored.slice(0, limit);
  const counts = new Map<string, number>();
  const selected: ScoredChunk[] = [];
  const deferred: ScoredChunk[] = [];
  for (const entry of scored) {
    const slug = entry.chunk.slug;
    const count = counts.get(slug) ?? 0;
    if (selected.length < limit && count < maxPerSlug) {
      counts.set(slug, count + 1);
      selected.push(entry);
    } else {
      deferred.push(entry);
    }
  }
  for (const entry of deferred) {
    if (selected.length >= limit) break;
    selected.push(entry);
  }
  return selected;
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
  positions: Map<string, number[]>;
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
    const positions = new Map<string, number[]>();
    for (let i = 0; i < tokens.length; i += 1) {
      const token = tokens[i]!;
      terms.set(token, (terms.get(token) ?? 0) + 1);
      const list = positions.get(token);
      if (list) list.push(i);
      else positions.set(token, [i]);
    }
    const titleTerms = new Set(
      tokenizer.tokenize(titleText(chunk)).filter((token) => !tokenizer.genericTitleTokens.has(token))
    );
    return { chunk, terms, positions, titleTerms, length: tokens.length };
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

function pairProximityWeight(
  posA: readonly number[] | undefined,
  posB: readonly number[] | undefined
): number {
  if (!posA || !posB || posA.length === 0 || posB.length === 0) return 0;
  let best = 0;
  let i = 0;
  let j = 0;
  while (i < posA.length && j < posB.length) {
    const a = posA[i]!;
    const b = posB[j]!;
    const diff = b - a;
    if (diff === 1) return 1;
    if (diff !== 0 && Math.abs(diff) <= 2) best = 0.5;
    if (a < b) i += 1;
    else j += 1;
  }
  return best;
}

/**
 * Deterministic lexical retrieval with idf-weighted ranking.
 *
 * Ranking: BM25-style saturation over the query tokens (synonyms and the
 * prior turn's tokens discounted), a bonus for title/heading matches, a
 * lightweight phrase/proximity and title co-occurrence boost, a boost for
 * the slug the user is viewing, per-kind / per-slug multipliers, and a
 * per-slug diversity cap with backfill.
 *
 * Qualification: a chunk must contain at least `coreTokenFloor` of the
 * qualifying tokens (current question tokens, plus prior-turn tokens only
 * for genuine short follow-ups), so topic shifts still abstain.
 */
export function createBm25Retriever(config: ChatConfig): Bm25Retriever {
  const defaultTokenizer = tokenizerFromConfig(config, config.locales.default);
  const tokenizers = new Map<string, Tokenizer>([[config.locales.default, defaultTokenizer]]);
  function tokenizerFor(locale: string): Tokenizer {
    let cached = tokenizers.get(locale);
    if (!cached) {
      cached = tokenizerFromConfig(config, locale);
      tokenizers.set(locale, cached);
    }
    return cached;
  }
  const settings = config.retriever ?? {};
  const topK = settings.topK ?? DEFAULT_RETRIEVER.topK;
  const floor = settings.coreTokenFloor ?? DEFAULT_RETRIEVER.coreTokenFloor;
  const k1 = settings.k1 ?? DEFAULT_RETRIEVER.k1;
  const b = settings.b ?? DEFAULT_RETRIEVER.b;
  const priorWeight = settings.priorQueryWeight ?? DEFAULT_RETRIEVER.priorQueryWeight;
  const maxPerSlug = settings.maxPerSlug ?? DEFAULT_RETRIEVER.maxPerSlug;
  const titleBonus = settings.boosters?.titleBonus ?? DEFAULT_RETRIEVER.titleBonus;
  const preferBoost = settings.boosters?.preferSlug ?? DEFAULT_RETRIEVER.preferSlug;
  const phraseBoost = settings.boosters?.phraseBoost ?? DEFAULT_RETRIEVER.phraseBoost;
  const titleCooccurrenceBoost =
    settings.boosters?.titleCooccurrenceBoost ?? DEFAULT_RETRIEVER.titleCooccurrenceBoost;
  const kindBoosts = settings.boosters?.kinds ?? {};
  const slugBoosts = settings.boosters?.slugs ?? {};
  const fallbackSettings = settings.fallback ?? {};
  const fallbackEnabled = fallbackSettings.enabled !== false;
  const typoEnabled =
    fallbackEnabled && (fallbackSettings.typoTolerance ?? DEFAULT_RETRIEVER.fallback.typoTolerance);
  const prefixEnabled =
    fallbackEnabled && (fallbackSettings.prefixMatching ?? DEFAULT_RETRIEVER.fallback.prefixMatching);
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
    return cache.get(chunks, locale, () => buildLocaleIndex(chunks, locale, tokenizerFor(locale)));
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
    qualifyingTokens: readonly string[],
    orderedQueryTokens: readonly string[],
    scoringTokens: ReadonlyArray<{ token: string; weight: number }>,
    resolved: ReadonlyMap<string, TokenMatch[]> | null,
    limit: number,
    preferSlug: string | null,
    slugCap: number,
    requiredCurrentTokens: readonly string[] = []
  ): ScoredChunk[] {
    const { documents, averageLength, documentFrequency } = index;
    const idf = (token: string): number => {
      const df = documentFrequency.get(token) ?? 0;
      return Math.log(1 + (documents.length - df + 0.5) / (df + 0.5));
    };
    // Fallback qualification is strict: every qualifying token must be accounted for.
    const required = resolved ? 1 : floor;

    const scored = documents.map((entry) => {
      const has = (term: string) => entry.terms.has(term) || entry.titleTerms.has(term);
      const variants = (token: string): TokenMatch[] =>
        resolved?.get(token) ?? [{ term: token, factor: 1 }];

      const matchedCore = new Set(
        qualifyingTokens.filter((token) => variants(token).some((match) => has(match.term)))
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

      const matchesCurrentTopic =
        requiredCurrentTokens.length === 0 ||
        requiredCurrentTokens.some((token) => variants(token).some((match) => has(match.term)));
      const qualified = matchesCurrentTopic && matchedCore.size / qualifyingTokens.length >= required;
      if (qualified && score > 0) {
        if (phraseBoost > 0 && orderedQueryTokens.length >= 2) {
          let pairSum = 0;
          let pairCount = 0;
          for (let i = 0; i < orderedQueryTokens.length - 1; i += 1) {
            const a = orderedQueryTokens[i]!;
            const bTok = orderedQueryTokens[i + 1]!;
            if (a === bTok) continue;
            pairCount += 1;
            let bestPair = 0;
            for (const va of variants(a)) {
              const posA = entry.positions.get(va.term);
              if (!posA) continue;
              for (const vb of variants(bTok)) {
                const w = pairProximityWeight(posA, entry.positions.get(vb.term));
                if (w > bestPair) bestPair = w;
                if (bestPair === 1) break;
              }
              if (bestPair === 1) break;
            }
            pairSum += bestPair;
          }
          if (pairCount > 0 && pairSum > 0) {
            score *= 1 + phraseBoost * (pairSum / pairCount);
          }
        }
        if (titleCooccurrenceBoost > 0 && qualifyingTokens.length >= 2) {
          let titleHits = 0;
          for (const token of qualifyingTokens) {
            if (variants(token).some((match) => entry.titleTerms.has(match.term))) {
              titleHits += 1;
            }
          }
          if (titleHits >= 2) {
            score *= 1 + titleCooccurrenceBoost * (titleHits / qualifyingTokens.length);
          }
        }
      }

      let multiplier = 1;
      if (preferSlug !== null && entry.chunk.slug === preferSlug) multiplier *= preferBoost;
      multiplier *= Object.hasOwn(kindBoosts, entry.chunk.kind) ? (kindBoosts[entry.chunk.kind] ?? 1) : 1;
      multiplier *= Object.hasOwn(slugBoosts, entry.chunk.slug) ? (slugBoosts[entry.chunk.slug] ?? 1) : 1;
      return { chunk: entry.chunk, qualified, score: score * multiplier };
    });

    const sorted = scored
      .filter((entry) => entry.qualified && entry.score > 0)
      .sort((left, right) => right.score - left.score)
      .map((entry) => ({ chunk: entry.chunk, score: entry.score }));

    return selectWithSlugCap(sorted, limit, slugCap);
  }

  function applyShortcuts(
    coreTokens: readonly string[],
    index: LocaleIndex,
    ranked: readonly QaChunk[],
    limit: number
  ): RetrievalResult | null {
    if (coreTokens.length === 0 || limit <= 0) return null;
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
    const activeTokenizer = tokenizerFor(locale);
    const orderedQueryTokens = activeTokenizer.tokenize(query);
    const coreTokens = [...new Set(orderedQueryTokens)];
    const limit = options?.topK ?? topK;
    const slugCap = options?.maxPerSlug ?? maxPerSlug;
    const followUp = isShortFollowUp(query, coreTokens, options?.priorQuery);
    const empty: RetrievalResult = { chunks: [], scored: [], coreTokens, shortcut: null };
    if ((coreTokens.length === 0 && !followUp) || chunks.length === 0) return empty;
    const index = indexFor(chunks, locale);
    if (index.documents.length === 0) return empty;

    const priorTokens = options?.priorQuery
      ? [...new Set(activeTokenizer.tokenize(options.priorQuery))].filter(
          (token) => !coreTokens.includes(token)
        )
      : [];
    const requiredCurrentTokens = followUp
      ? coreTokens.filter((token) => !isFollowUpFillerToken(token))
      : [];
    const qualifyingTokens =
      followUp && priorTokens.length > 0
        ? [...requiredCurrentTokens, ...priorTokens]
        : coreTokens;
    if (qualifyingTokens.length === 0) return empty;

    const scoringTokens = [
      ...activeTokenizer.expand(coreTokens, 1),
      ...activeTokenizer.expand(priorTokens, coreTokens.length === 0 ? 1 : priorWeight),
    ];
    const preferSlug = options?.preferSlug ?? null;

    const rankedEntries = rank(
      index,
      qualifyingTokens,
      orderedQueryTokens,
      scoringTokens,
      null,
      limit,
      preferSlug,
      slugCap,
      requiredCurrentTokens
    );
    const ranked = rankedEntries.map((entry) => entry.chunk);
    const shortcut = applyShortcuts(coreTokens, index, ranked, limit);
    if (shortcut) return shortcut;
    if (rankedEntries.length > 0 || (!typoEnabled && !prefixEnabled)) {
      return { chunks: ranked, scored: rankedEntries, coreTokens, shortcut: null };
    }

    // Fallback pass: only reached when exact matching (and shortcuts) found nothing.
    const resolved = new Map<string, TokenMatch[]>();
    const kinds = new Set<RetrievalFallback>();
    for (const token of qualifyingTokens) {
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
    const fallbackRanked = rank(
      index,
      qualifyingTokens,
      orderedQueryTokens,
      scoringTokens,
      resolved,
      limit,
      preferSlug,
      slugCap,
      requiredCurrentTokens
    );
    if (fallbackRanked.length === 0) return empty;
    return {
      chunks: fallbackRanked.map((entry) => entry.chunk),
      scored: fallbackRanked,
      coreTokens,
      shortcut: null,
      fallback: kinds.size > 1 ? 'mixed' : ([...kinds][0] as RetrievalFallback),
    };
  }

  return { tokenizer: defaultTokenizer, retrieve };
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
