/** A retrievable unit of consumer content. Locale and kind are free-form strings. */
export interface QaChunk {
  id: string;
  locale: string;
  kind: string;
  slug: string;
  title: string;
  heading: string | null;
  text: string;
  href: string;
  citation: string;
}

export interface LocaleConfig {
  /** Locale used when a path or request does not name one. */
  default: string;
  supported: string[];
  /** Display names used in the "Reply in X" rule. Falls back to built-in names, then the code. */
  names?: Record<string, string>;
}

/**
 * A rule that returns one chunk directly for questions made only of the trigger
 * vocabulary, when ranking found nothing of the wanted kind. It replaces
 * hard-coded "education" style shortcuts with consumer data.
 */
export interface IntentShortcut {
  id: string;
  /** Query tokens (normalized and stemmed like the corpus) that activate the rule. */
  triggers: string[];
  /** The rule applies only when every informative query token is a trigger. Default true. */
  requirePure?: boolean;
  /** Chunk kinds to look for. */
  kinds: string[];
  /** Optional case-insensitive substrings; the chunk title/heading must include one. */
  titleIncludes?: string[];
  /** Skip the rule when the ranked list already holds a chunk of one of `kinds`. Default true. */
  skipWhenRankedHasKind?: boolean;
}

export interface RetrieverBoosters {
  /** Added to a token's saturation term when the token also matches title/heading. */
  titleBonus?: number;
  /** Ranking multiplier for chunks whose slug equals the page the user is viewing. */
  preferSlug?: number;
  /** Multiplicative boost when consecutive query tokens appear adjacent or nearby. Default 0.35. */
  phraseBoost?: number;
  /** Multiplicative boost when 2+ query tokens co-occur in the chunk title/heading. Default 0.25. */
  titleCooccurrenceBoost?: number;
  /** Ranking multiplier per chunk kind. */
  kinds?: Record<string, number>;
  /** Ranking multiplier per chunk slug. */
  slugs?: Record<string, number>;
}

/**
 * Approximate matching tried only when exact BM25 retrieval returns no chunk.
 * Both passes are on by default; a fallback result is kept only when every
 * informative query token resolves to corpus vocabulary.
 */
export interface RetrieverFallbackConfig {
  /** Master switch for fallback matching (defaults to true). */
  enabled?: boolean;
  /** Correct misspelled tokens within a bounded edit distance. Default true. */
  typoTolerance?: boolean;
  /** Expand tokens of at least `minPrefixLength` characters to indexed terms they prefix. Default true. */
  prefixMatching?: boolean;
  /** Score multiplier for typo-corrected tokens. Default 0.5. */
  typoWeight?: number;
  /** Score multiplier for prefix-expanded tokens. Default 0.6. */
  prefixWeight?: number;
  /** Shortest token that may be expanded as a prefix. Default 4. */
  minPrefixLength?: number;
  /** Skip a prefix that expands to more indexed terms than this. Default 8. */
  maxPrefixExpansions?: number;
}

export interface RetrieverConfig {
  topK?: number;
  /** Fraction of the current question's tokens a chunk must contain to qualify. */
  coreTokenFloor?: number;
  k1?: number;
  b?: number;
  minTokenLength?: number;
  /** Weight of prior-turn tokens. Context only, never qualification. */
  priorQueryWeight?: number;
  /** Weight of synonym expansions relative to the token they expand. */
  synonymWeight?: number;
  /** Maximum chunks from the same slug before backfilling remaining slots. 0 disables the cap. Default 2. */
  maxPerSlug?: number;
  /** Extra stopwords, merged with the built-in lists unless `replaceDefaultStopwords`. */
  stopwords?: string[] | Record<string, string[]>;
  replaceDefaultStopwords?: boolean;
  /** Query-side synonyms keyed by token. */
  synonyms?: Record<string, string[]>;
  /** Tokens that appear on several chunks' titles and must not select one. */
  genericTitleTokens?: string[];
  boosters?: RetrieverBoosters;
  shortcuts?: IntentShortcut[];
  /** Optional static-embedding hybrid BM25 + cosine retrieval settings. */
  hybrid?: HybridRetrieverConfig;
  /** Prefix and typo fallback used only when exact matching finds nothing. */
  fallback?: RetrieverFallbackConfig;
}

export interface HybridRetrieverConfig {
  enabled?: boolean;
  /** Score fusion mode: Reciprocal Rank Fusion ('rrf') or weighted sum ('weighted'). Default 'rrf'. */
  fusion?: 'rrf' | 'weighted';
  /** Weight for lexical BM25 signal. Default 0.5. */
  bm25Weight?: number;
  /** Weight for semantic cosine signal. Default 0.5. */
  semanticWeight?: number;
  /** Reciprocal Rank Fusion k constant. Default 60. */
  rrfK?: number;
  /** Minimum cosine similarity for semantic candidates and out-of-domain abstention. Default 0.25. */
  minCosineScore?: number;
  /** Minimum fused score required to return a chunk. Default 0. */
  minHybridScore?: number;
  /** Stricter cosine floor for semantic-only candidates without BM25 qualification. Defaults to minCosineScore. */
  minSemanticOnlyCosine?: number;
  /** Optional minimum fraction of query core tokens required for semantic-only candidates. Default 0. */
  semanticLexicalFloor?: number;
  /** Optional path to a static-embeddings JSON file (used by local-rag-bridge). */
  embeddingsPath?: string;
}

export interface PromptConfig {
  /** One line describing the assistant, e.g. "a documentation assistant for Acme". */
  assistantRole?: string;
  /** Style guidance, e.g. "Engineer-to-peer. No hype." */
  tone?: string;
  /** Extra rules appended after the grounding rules. They cannot remove the built-in ones. */
  systemInstructions?: string[];
  /**
   * Refusal wording per locale. Used by the refusal rules in the prompt and by
   * the trainer as the target answer for refused questions.
   */
  refusal?: Record<string, string>;
  /** Template for the off-topic rule. Placeholders: {refusal}. */
  offTopicRule?: string;
  /** Template for the insufficient-sources rule. Placeholders: {refusal}. */
  insufficientRule?: string;
  /** Template for the citation rule. */
  citationRule?: string;
  /**
   * Citation format for prompts and post-processing:
   * - 'markdown' (default): [title](href)
   * - 'passage': numeric [1], [2] referencing retrieved passageId
   * - 'both': numeric [1] alongside [title](href)
   */
  citationStyle?: 'markdown' | 'passage' | 'both';
  /** Template for the language rule. Placeholders: {language}. */
  languageRule?: string;
  /** Template for the page-context rule. Placeholders: {slug}. */
  viewingRule?: string;
}

export interface GreetingConfig {
  /** Words that, alone, make a question a greeting. Per locale or flat. */
  words?: string[] | Record<string, string[]>;
  /** Replies the trainer teaches for greetings, per locale. */
  replies?: Record<string, string>;
}

/** Assistant texts the runtime returns instead of calling the model. */
export interface SentinelConfig {
  noEvidence?: string;
  greeting?: string;
  unavailable?: string;
}

export interface LinkConfig {
  /** Static paths that are always valid link targets. A trailing `*` matches a prefix. */
  allowedPaths?: string[];
}

export interface GenerationConfig {
  maxNewTokens?: number;
  temperature?: number;
  topK?: number;
  repetitionPenalty?: number;
  /** Passed to the chat template as `enable_thinking`. */
  enableThinking?: boolean;
  /** When true, the worker sends one user turn that starts with the system text. */
  foldSystemIntoUser?: boolean;
}

export interface BrowserModelConfig {
  /** Cache API bucket Transformers.js writes to. */
  cacheName?: string;
  /** Human labels shown before a download, per dtype. */
  downloadLabels?: Partial<Record<'q4' | 'q4f16', string>>;
  /** Minimum `navigator.deviceMemory` (GB) to try single-thread WASM. */
  wasmMinMemoryGb?: number;
  generation?: GenerationConfig;
  /**
   * Fold the system prompt into the first user turn before generation.
   * Keep this aligned with `trainer.foldSystemIntoUser`.
   */
  foldSystemIntoUser?: boolean;
  /** Same-origin ONNX Runtime files. Omit to let Transformers.js use its default CDN. */
  wasmPaths?: { mjs: string; wasm: string };
}

export interface ChatConfig {
  version?: number;
  locales: LocaleConfig;
  retriever?: RetrieverConfig;
  prompt?: PromptConfig;
  greeting?: GreetingConfig;
  sentinels?: SentinelConfig;
  links?: LinkConfig;
  browser?: BrowserModelConfig;
  /** Path conventions used by the CLI bridge to derive a locale and slug from a URL path. */
  paths?: PathRulesConfig;
  /** Trainer settings. The runtime ignores this section. */
  trainer?: Record<string, unknown>;
}

export interface PathRulesConfig {
  /** Whether the first path segment can be a locale code. Default true. */
  localePrefix?: boolean;
  /** Sections whose second segment is a slug, e.g. ["projects", "blog"]. */
  slugSections?: string[];
}

export interface PathContext {
  locale: string;
  preferSlug: string | null;
  /** Free-form label for the matched section, or "site". */
  kind: string;
}

export type PathParser = (pathname: string) => PathContext;

export interface SourceRef {
  title: string;
  href: string;
  citation: string;
  /** Optional 1-based passage number when passage citations are enabled. */
  passageId?: number;
}

export type RetrievalOptions = {
  preferSlug?: string | null;
  priorQuery?: string | null;
  /** Optional per-query override for the number of returned chunks. */
  topK?: number;
  /** Optional per-query override for the per-slug diversity cap (0 disables). */
  maxPerSlug?: number;
};

export interface ScoredChunk {
  chunk: QaChunk;
  score: number;
}

/** Which approximate pass produced a fallback result. */
export type RetrievalFallback = 'prefix' | 'typo' | 'mixed';

/** What retrieval produced for one query. */
export interface RetrievalResult {
  chunks: QaChunk[];
  /** Optional ranked scores aligned with `chunks`. */
  scored?: ScoredChunk[];
  /** Tokens of the current question after stopword removal and stemming. */
  coreTokens: string[];
  /** True when a shortcut rule produced the result instead of ranking. */
  shortcut: string | null;
  /** Set when the result came from the prefix/typo fallback instead of exact matching. */
  fallback?: RetrievalFallback | null;
}

export type PreparedTurn =
  | { kind: 'canned'; reason: 'greeting' | 'no-evidence'; text: string }
  | { kind: 'generate'; system: string; question: string; chunks: QaChunk[] };

export interface HistoryEntry {
  role: string;
  text: string;
}

export interface SmallModelVariant {
  revision?: string;
  file?: string;
  downloadLabel?: string;
}

export interface SmallModelManifest {
  id: string;
  revision: string;
  dtype: 'q4' | 'q4f16' | 'auto';
  baseModel: string;
  publishedAt: string | null;
  /** Optional per-quantization metadata when both q4 and q4f16 are published. */
  variants?: Partial<Record<'q4' | 'q4f16', SmallModelVariant>>;
  exportBackend?: string;
  usefulScore?: number;
  fixedTotal?: number;
}
