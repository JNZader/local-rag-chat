import { DEFAULT_RETRIEVER } from './defaults.js';
import {
  CorpusIndexCache,
  createBm25Retriever,
  isFollowUpFillerToken,
  isShortFollowUp,
  selectWithSlugCap,
  type Bm25Retriever,
} from './retrieve.js';
import { normalizeWord, tokenizerFromConfig, type Tokenizer } from './text.js';
import type {
  ChatConfig,
  HybridRetrieverConfig,
  QaChunk,
  RetrievalOptions,
  RetrievalResult,
  ScoredChunk,
} from './types.js';

/**
 * Lightweight static token embedding table (Model2Vec / potion-base-8M style).
 * Zero runtime ML dependencies: mean-pools normalized token vectors in plain JS.
 */
export interface StaticEmbeddingModel {
  dim: number;
  /** Normalized token vectors keyed by lowercase/normalized token. */
  vectors: Record<string, readonly number[] | Float32Array>;
  /** Optional precomputed chunk vectors keyed by `chunk.id`. */
  chunkVectors?: Record<string, readonly number[] | Float32Array>;
}

export interface HybridRetrieverOptions extends HybridRetrieverConfig {
  /** Reuse precomputed chunk embeddings across calls when the corpus is static. */
  chunkEmbeddings?: ReadonlyMap<string, Float32Array>;
}

export const DEFAULT_HYBRID_RETRIEVER = {
  fusion: 'rrf' as const,
  bm25Weight: 0.5,
  semanticWeight: 0.5,
  rrfK: 60,
  minCosineScore: 0.25,
  minHybridScore: 0,
  semanticLexicalFloor: 0,
};

/** Returns a unit-length Float32Array copy, or a zero vector if the norm is 0. */
export function l2Normalize(vector: ArrayLike<number>): Float32Array {
  const out = new Float32Array(vector.length);
  let sumSq = 0;
  for (let i = 0; i < vector.length; i += 1) {
    const v = vector[i] ?? 0;
    sumSq += v * v;
  }
  const norm = Math.sqrt(sumSq);
  if (norm === 0 || !Number.isFinite(norm)) return out;
  for (let i = 0; i < vector.length; i += 1) {
    out[i] = (vector[i] ?? 0) / norm;
  }
  return out;
}

/** Cosine similarity in [-1, 1]. Returns 0 when either vector has zero norm or mismatched length. */
export function cosineSimilarity(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length === 0 || a.length !== b.length) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i += 1) {
    const va = a[i] ?? 0;
    const vb = b[i] ?? 0;
    dot += va * vb;
    normA += va * va;
    normB += vb * vb;
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  if (denom === 0 || !Number.isFinite(denom)) return 0;
  return dot / denom;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function parseVectorRecord(
  value: unknown,
  dim: number,
  label: string
): Record<string, Float32Array> {
  if (!isRecord(value)) throw new Error(`${label} must be an object`);
  const out: Record<string, Float32Array> = {};
  for (const [key, raw] of Object.entries(value)) {
    if (!Array.isArray(raw) || raw.length !== dim) {
      throw new Error(`${label}["${key}"] must be a number array of length ${dim}`);
    }
    const floats = new Float32Array(dim);
    for (let i = 0; i < dim; i += 1) {
      const n = raw[i];
      if (typeof n !== 'number' || !Number.isFinite(n)) {
        throw new Error(`${label}["${key}"][${i}] must be a finite number`);
      }
      floats[i] = n;
    }
    out[key] = l2Normalize(floats);
  }
  return out;
}

/** Validates and L2-normalizes a parsed static-embeddings JSON object. */
export function parseStaticEmbeddings(value: unknown): StaticEmbeddingModel {
  if (!isRecord(value)) throw new Error('static embeddings must be an object');
  const dim = value.dim;
  if (typeof dim !== 'number' || !Number.isInteger(dim) || dim <= 0) {
    throw new Error('static embeddings dim must be a positive integer');
  }
  const vectors = parseVectorRecord(value.vectors, dim, 'vectors');
  const model: StaticEmbeddingModel = { dim, vectors };
  if (value.chunkVectors !== undefined) {
    model.chunkVectors = parseVectorRecord(value.chunkVectors, dim, 'chunkVectors');
  }
  return model;
}

function rawTokens(text: string, tokenizer?: Tokenizer): string[] {
  const words = text
    .toLowerCase()
    .split(/[^\p{L}\p{N}_-]+/u)
    .filter(Boolean);
  if (!tokenizer) return words.map(normalizeWord).filter(Boolean);
  const stemmed = tokenizer.tokenize(text);
  const combined = new Set<string>(stemmed);
  for (const word of words) {
    combined.add(word);
    const norm = normalizeWord(word);
    if (norm) combined.add(norm);
  }
  return [...combined];
}

/**
 * Computes an L2-normalized static embedding for `text` by mean-pooling all
 * matching token vectors from `model.vectors`. Returns `null` when no token
 * appears in the static vocabulary.
 */
function embedTokenList(
  tokens: readonly string[],
  model: StaticEmbeddingModel
): Float32Array | null {
  if (tokens.length === 0) return null;
  const unique = new Set<string>();
  for (const token of tokens) {
    if (!token) continue;
    unique.add(token);
    const norm = normalizeWord(token);
    if (norm) unique.add(norm);
  }
  const sum = new Float32Array(model.dim);
  let matched = 0;
  for (const token of unique) {
    const vec = Object.hasOwn(model.vectors, token) ? model.vectors[token] : undefined;
    if (!vec || vec.length !== model.dim) continue;
    for (let i = 0; i < model.dim; i += 1) {
      sum[i] = (sum[i] ?? 0) + (vec[i] ?? 0);
    }
    matched += 1;
  }
  if (matched === 0) return null;
  for (let i = 0; i < model.dim; i += 1) {
    sum[i] = (sum[i] ?? 0) / matched;
  }
  return l2Normalize(sum);
}

export function embedText(
  text: string,
  model: StaticEmbeddingModel,
  tokenizer?: Tokenizer
): Float32Array | null {
  return embedTokenList(rawTokens(text, tokenizer), model);
}

/** Precomputes normalized chunk embeddings (using `model.chunkVectors` when present). */
export function buildChunkEmbeddings(
  chunks: readonly QaChunk[],
  model: StaticEmbeddingModel,
  tokenizer?: Tokenizer
): Map<string, Float32Array> {
  const map = new Map<string, Float32Array>();
  for (const chunk of chunks) {
    const precomputed =
      model.chunkVectors && Object.hasOwn(model.chunkVectors, chunk.id)
        ? model.chunkVectors[chunk.id]
        : undefined;
    if (precomputed && precomputed.length === model.dim) {
      map.set(chunk.id, l2Normalize(precomputed));
      continue;
    }
    const text = `${chunk.title} ${chunk.heading ?? ''} ${chunk.text}`;
    const vec = embedText(text, model, tokenizer);
    if (vec) map.set(chunk.id, vec);
  }
  return map;
}

/**
 * Hybrid BM25 + static-embedding cosine retriever.
 *
 * - Keeps lexical BM25 precision and intent shortcuts.
 * - Incorporates priorQuery into the query embedding for short follow-ups.
 * - Uses lightweight static token embeddings to rescue synonym/paraphrase queries.
 * - Guards semantic-only candidates with `minSemanticOnlyCosine` and optional
 *   `semanticLexicalFloor` to prevent cross-locale false positives.
 * - Respects `maxPerSlug` diversity capping.
 */
export function createHybridRetriever(
  config: ChatConfig,
  embeddings: StaticEmbeddingModel,
  options: HybridRetrieverOptions = {}
): Bm25Retriever {
  const bm25 = createBm25Retriever(config);
  const cfg = { ...DEFAULT_HYBRID_RETRIEVER, ...(config.retriever?.hybrid ?? {}), ...options };
  if (cfg.fusion !== 'rrf' && cfg.fusion !== 'weighted') {
    throw new Error("retriever.hybrid.fusion must be 'rrf' or 'weighted'");
  }
  const tokenizers = new Map<string, Tokenizer>([[config.locales.default, bm25.tokenizer]]);
  function tokenizerFor(locale: string): Tokenizer {
    let cached = tokenizers.get(locale);
    if (!cached) {
      cached = tokenizerFromConfig(config, locale);
      tokenizers.set(locale, cached);
    }
    return cached;
  }
  const topK = config.retriever?.topK ?? DEFAULT_RETRIEVER.topK;
  const maxPerSlug = config.retriever?.maxPerSlug ?? DEFAULT_RETRIEVER.maxPerSlug;
  const cachedVectors = options.chunkEmbeddings ?? null;
  const vectorCache = new CorpusIndexCache<Map<string, Float32Array>>();
  const tokenSetCache = new CorpusIndexCache<Map<string, Set<string>>>();

  function retrieve(
    query: string,
    chunks: readonly QaChunk[],
    locale: string,
    retrievalOptions?: RetrievalOptions
  ): RetrievalResult {
    const limit = retrievalOptions?.topK ?? topK;
    const slugCap = retrievalOptions?.maxPerSlug ?? maxPerSlug;
    const scoped = chunks.filter((chunk) => chunk.locale === locale);
    const activeTokenizer = tokenizerFor(locale);
    const coreTokens = [...new Set(activeTokenizer.tokenize(query))];
    const followUp = isShortFollowUp(query, coreTokens, retrievalOptions?.priorQuery);
    if (scoped.length === 0 || (coreTokens.length === 0 && !followUp)) {
      return { chunks: [], scored: [], coreTokens, shortcut: null };
    }

    const lexical = bm25.retrieve(query, chunks, locale, {
      ...retrievalOptions,
      topK: scoped.length,
      maxPerSlug: 0,
    });
    if (lexical.shortcut !== null) {
      return lexical;
    }

    const topicTokens = followUp
      ? coreTokens.filter((token) => !isFollowUpFillerToken(token))
      : [];
    const semanticQuery =
      followUp && retrievalOptions?.priorQuery
        ? `${retrievalOptions.priorQuery} ${query}`
        : query;
    const queryVec = embedText(semanticQuery, embeddings, activeTokenizer);
    const currentTopicVec =
      topicTokens.length > 0 ? embedTokenList(topicTokens, embeddings) : null;
    const chunkVectors =
      cachedVectors ??
      vectorCache.get(chunks, locale, () => buildChunkEmbeddings(scoped, embeddings, activeTokenizer));

    const lexicalScored = lexical.scored ?? lexical.chunks.map((chunk, i) => ({
      chunk,
      score: Math.max(0.001, lexical.chunks.length - i),
    }));
    const lexicalIds = new Set(lexicalScored.map((entry) => entry.chunk.id));
    const semanticOnlyFloor = Math.max(cfg.minCosineScore, cfg.minSemanticOnlyCosine ?? cfg.minCosineScore);
    const lexicalFloor = cfg.semanticLexicalFloor ?? 0;

    let chunkTokensById: Map<string, Set<string>> | null = null;
    const qualifyingTokens =
      followUp && retrievalOptions?.priorQuery
        ? [...new Set([...coreTokens, ...activeTokenizer.tokenize(retrievalOptions.priorQuery)])]
        : coreTokens;

    const semanticScored: Array<{ chunk: QaChunk; score: number }> = [];
    if (queryVec) {
      for (const chunk of scoped) {
        const vec = chunkVectors.get(chunk.id);
        if (!vec) continue;
        const sim = cosineSimilarity(queryVec, vec);
        const hasLexical = lexicalIds.has(chunk.id);
        if (!hasLexical && topicTokens.length > 0) {
          if (!currentTopicVec || cosineSimilarity(currentTopicVec, vec) < cfg.minCosineScore) {
            continue;
          }
        }
        const requiredCosine = hasLexical ? cfg.minCosineScore : semanticOnlyFloor;
        if (sim < requiredCosine) continue;
        if (!hasLexical && lexicalFloor > 0 && qualifyingTokens.length > 0) {
          if (!chunkTokensById) {
            chunkTokensById = tokenSetCache.get(chunks, locale, () => {
              const map = new Map<string, Set<string>>();
              for (const item of scoped) {
                const text = `${item.title} ${item.heading ?? ''} ${item.text}`;
                map.set(item.id, new Set(activeTokenizer.tokenize(text)));
              }
              return map;
            });
          }
          const docTokens = chunkTokensById.get(chunk.id);
          let hits = 0;
          if (docTokens) {
            for (const token of qualifyingTokens) {
              if (docTokens.has(token)) hits += 1;
            }
          }
          if (hits / qualifyingTokens.length < lexicalFloor) continue;
        }
        semanticScored.push({ chunk, score: sim });
      }
      semanticScored.sort((left, right) => right.score - left.score);
    }

    // Abstention gate: neither lexical qualification nor semantic threshold passed.
    if (lexicalScored.length === 0 && semanticScored.length === 0) {
      return { chunks: [], scored: [], coreTokens, shortcut: null };
    }

    const byId = new Map<
      string,
      { chunk: QaChunk; bm25Score: number; bm25Rank: number | null; semScore: number; semRank: number | null }
    >();
    lexicalScored.forEach((entry, index) => {
      byId.set(entry.chunk.id, {
        chunk: entry.chunk,
        bm25Score: entry.score,
        bm25Rank: index + 1,
        semScore: 0,
        semRank: null,
      });
    });
    semanticScored.forEach((entry, index) => {
      const existing = byId.get(entry.chunk.id);
      if (existing) {
        existing.semScore = entry.score;
        existing.semRank = index + 1;
      } else {
        byId.set(entry.chunk.id, {
          chunk: entry.chunk,
          bm25Score: 0,
          bm25Rank: null,
          semScore: entry.score,
          semRank: index + 1,
        });
      }
    });

    const maxBm25 = lexicalScored[0]?.score ?? 0;
    const fused: ScoredChunk[] = [];
    for (const entry of byId.values()) {
      let score = 0;
      if (cfg.fusion === 'weighted') {
        const normBm25 = maxBm25 > 0 ? entry.bm25Score / maxBm25 : 0;
        const clampedSem = Math.max(0, entry.semScore);
        score = cfg.bm25Weight * normBm25 + cfg.semanticWeight * clampedSem;
      } else {
        if (entry.bm25Rank !== null) score += cfg.bm25Weight / (cfg.rrfK + entry.bm25Rank);
        if (entry.semRank !== null) score += cfg.semanticWeight / (cfg.rrfK + entry.semRank);
      }
      if (score >= cfg.minHybridScore && score > 0) {
        fused.push({ chunk: entry.chunk, score });
      }
    }

    fused.sort((left, right) => right.score - left.score);
    const top = selectWithSlugCap(fused, limit, slugCap);
    return {
      chunks: top.map((entry) => entry.chunk),
      scored: top,
      coreTokens,
      shortcut: null,
      ...(lexical.fallback ? { fallback: lexical.fallback } : {}),
    };
  }

  return { tokenizer: bm25.tokenizer, retrieve };
}
