/**
 * Language-level defaults only. Nothing here knows about a particular site,
 * product or corpus.
 */

export const DEFAULT_STOPWORDS: Record<string, readonly string[]> = {
  es: [
    'que', 'cual', 'cuales', 'como', 'donde', 'cuando', 'el', 'la', 'los', 'las', 'lo', 'un', 'una',
    'unos', 'unas', 'de', 'del', 'al', 'en', 'es', 'son', 'por', 'con', 'para', 'sobre', 'me', 'te',
    'se', 'mi', 'mis', 'tu', 'tus', 'su', 'sus', 'tenes', 'tienes', 'tengo', 'tiene', 'tienen', 'hace',
    'hiciste', 'hizo', 'era', 'ya', 'yo', 'si', 'ni', 'no', 'ok', 'va', 've', 'oy', 'eh',
  ],
  en: [
    'the', 'and', 'for', 'with', 'your', 'you', 'what', 'how', 'where', 'when', 'which', 'who', 'whom',
    'whose', 'why', 'does', 'did', 'have', 'has', 'about', 'from', 'that', 'this', 'are', 'was', 'do',
    'or', 'if', 'at', 'on', 'in', 'of', 'to', 'is', 'it', 'be', 'as', 'an', 'my', 'we', 'he', 'so',
  ],
};

export const DEFAULT_GREETING_WORDS: Record<string, readonly string[]> = {
  es: ['hola', 'holis', 'buenas', 'buen', 'buenos', 'tardes', 'dias', 'noches', 'que tal', 'como estas'],
  en: ['hello', 'hey', 'hi', 'morning', 'afternoon', 'evening', 'good morning', 'good afternoon', 'good evening', 'hi there', 'hello there', 'hey there'],
};

export const DEFAULT_LOCALE_NAMES: Record<string, string> = {
  es: 'Spanish',
  en: 'English',
  pt: 'Portuguese',
  fr: 'French',
  de: 'German',
  it: 'Italian',
};

export const DEFAULT_SENTINELS = {
  noEvidence: 'NO_EVIDENCE',
  greeting: 'GREETING',
  unavailable: 'UNAVAILABLE',
} as const;

export const DEFAULT_REFUSAL = 'I have no published source for that.';

export const DEFAULT_PROMPT_RULES = {
  offTopicRule: 'If the question is not about the provided material, reply: {refusal}',
  insufficientRule: 'If the sources are insufficient, reply: {refusal}',
  citationRule:
    'Cite each source inline as [short title](href) markdown links using the given hrefs. Never output bare bracketed paths or raw URLs.',
  languageRule: 'Reply in {language}.',
  viewingRule: 'The user is viewing {slug}. Prefer sources for that slug; you may still use the others.',
} as const;

export const DEFAULT_RETRIEVER = {
  topK: 4,
  coreTokenFloor: 0.25,
  k1: 1.2,
  b: 0.75,
  minTokenLength: 2,
  priorQueryWeight: 0.7,
  synonymWeight: 0.75,
  maxPerSlug: 2,
  titleBonus: 0.5,
  preferSlug: 1.25,
  phraseBoost: 0.35,
  titleCooccurrenceBoost: 0.25,
  fallback: {
    typoTolerance: true,
    prefixMatching: true,
    typoWeight: 0.5,
    prefixWeight: 0.6,
    minPrefixLength: 4,
    maxPrefixExpansions: 8,
  },
} as const;

export const DEFAULT_GENERATION = {
  maxNewTokens: 320,
  temperature: 0.2,
  topK: 50,
  repetitionPenalty: 1.1,
  enableThinking: false,
  foldSystemIntoUser: false,
} as const;

export const DEFAULT_DOWNLOAD_LABELS = { q4f16: 'download', q4: 'download' } as const;
export const DEFAULT_CACHE_NAME = 'transformers-cache';
export const DEFAULT_WASM_MIN_MEMORY_GB = 8;
