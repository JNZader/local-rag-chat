import {
  DEFAULT_GENERATION,
  DEFAULT_PROMPT_RULES,
  DEFAULT_REFUSAL,
  DEFAULT_SENTINELS,
} from './defaults.js';
import type { ChatConfig } from './types.js';

export class ConfigError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ConfigError';
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function stringArray(value: unknown, path: string): string[] {
  if (!Array.isArray(value) || value.some((item) => typeof item !== 'string')) {
    throw new ConfigError(`${path} must be an array of strings`);
  }
  return value as string[];
}

function optionalNumber(source: Record<string, unknown>, key: string, path: string, min = 0): void {
  const value = source[key];
  if (value === undefined) return;
  if (typeof value !== 'number' || !Number.isFinite(value) || value < min) {
    throw new ConfigError(`${path}.${key} must be a number >= ${min}`);
  }
}

function stringRecord(value: unknown, path: string): void {
  if (!isRecord(value)) throw new ConfigError(`${path} must be an object`);
  for (const [key, entry] of Object.entries(value)) {
    if (typeof entry !== 'string') throw new ConfigError(`${path}.${key} must be a string`);
  }
}

/**
 * Validates an untrusted value (usually parsed `rag-chat.config.json`) and
 * returns it typed. Unknown keys are kept so consumers can extend the file.
 */
export function parseChatConfig(value: unknown): ChatConfig {
  if (!isRecord(value)) throw new ConfigError('config must be an object');
  const locales = value.locales;
  if (!isRecord(locales)) throw new ConfigError('locales is required');
  if (typeof locales.default !== 'string' || locales.default.length === 0) {
    throw new ConfigError('locales.default is required');
  }
  const supported = stringArray(locales.supported, 'locales.supported');
  if (supported.length === 0) throw new ConfigError('locales.supported must not be empty');
  if (!supported.includes(locales.default)) {
    throw new ConfigError('locales.default must be listed in locales.supported');
  }
  if (locales.names !== undefined) stringRecord(locales.names, 'locales.names');

  const retriever = value.retriever;
  if (retriever !== undefined) {
    if (!isRecord(retriever)) throw new ConfigError('retriever must be an object');
    for (const key of [
      'topK',
      'coreTokenFloor',
      'k1',
      'b',
      'minTokenLength',
      'priorQueryWeight',
      'synonymWeight',
      'maxPerSlug',
    ]) {
      optionalNumber(retriever, key, 'retriever');
    }
    const floor = retriever.coreTokenFloor;
    if (typeof floor === 'number' && floor > 1) {
      throw new ConfigError('retriever.coreTokenFloor must be <= 1');
    }
    if (retriever.synonyms !== undefined) {
      if (!isRecord(retriever.synonyms)) throw new ConfigError('retriever.synonyms must be an object');
      for (const [key, list] of Object.entries(retriever.synonyms)) {
        stringArray(list, `retriever.synonyms.${key}`);
      }
    }
    if (retriever.boosters !== undefined) {
      const boosters = retriever.boosters;
      if (!isRecord(boosters)) throw new ConfigError('retriever.boosters must be an object');
      for (const key of ['titleBonus', 'preferSlug', 'phraseBoost', 'titleCooccurrenceBoost']) {
        optionalNumber(boosters, key, 'retriever.boosters');
      }
    }
    if (retriever.hybrid !== undefined) {
      const hybrid = retriever.hybrid;
      if (!isRecord(hybrid)) throw new ConfigError('retriever.hybrid must be an object');
      if (hybrid.enabled !== undefined && typeof hybrid.enabled !== 'boolean') {
        throw new ConfigError('retriever.hybrid.enabled must be a boolean');
      }
      if (
        hybrid.embeddingsPath !== undefined &&
        (typeof hybrid.embeddingsPath !== 'string' || hybrid.embeddingsPath.trim().length === 0)
      ) {
        throw new ConfigError('retriever.hybrid.embeddingsPath must be a non-empty string');
      }
      for (const key of [
        'bm25Weight',
        'semanticWeight',
        'rrfK',
        'minCosineScore',
        'minHybridScore',
        'minSemanticOnlyCosine',
        'semanticLexicalFloor',
      ]) {
        optionalNumber(hybrid, key, 'retriever.hybrid');
      }
      if (typeof hybrid.semanticLexicalFloor === 'number' && hybrid.semanticLexicalFloor > 1) {
        throw new ConfigError('retriever.hybrid.semanticLexicalFloor must be <= 1');
      }
      if (hybrid.fusion !== undefined && hybrid.fusion !== 'rrf' && hybrid.fusion !== 'weighted') {
        throw new ConfigError("retriever.hybrid.fusion must be 'rrf' or 'weighted'");
      }
    }
    if (retriever.fallback !== undefined) {
      const fallback = retriever.fallback;
      if (!isRecord(fallback)) throw new ConfigError('retriever.fallback must be an object');
      for (const key of ['enabled', 'typoTolerance', 'prefixMatching']) {
        if (fallback[key] !== undefined && typeof fallback[key] !== 'boolean') {
          throw new ConfigError(`retriever.fallback.${key} must be a boolean`);
        }
      }
      for (const key of ['typoWeight', 'prefixWeight', 'minPrefixLength', 'maxPrefixExpansions']) {
        optionalNumber(fallback, key, 'retriever.fallback');
      }
    }
    if (retriever.shortcuts !== undefined) {
      if (!Array.isArray(retriever.shortcuts)) throw new ConfigError('retriever.shortcuts must be an array');
      retriever.shortcuts.forEach((shortcut: unknown, index: number) => {
        const path = `retriever.shortcuts[${index}]`;
        if (!isRecord(shortcut) || typeof shortcut.id !== 'string') {
          throw new ConfigError(`${path}.id is required`);
        }
        stringArray(shortcut.triggers, `${path}.triggers`);
        stringArray(shortcut.kinds, `${path}.kinds`);
      });
    }
  }

  const prompt = value.prompt;
  if (prompt !== undefined) {
    if (!isRecord(prompt)) throw new ConfigError('prompt must be an object');
    if (prompt.refusal !== undefined) stringRecord(prompt.refusal, 'prompt.refusal');
    if (prompt.systemInstructions !== undefined) {
      stringArray(prompt.systemInstructions, 'prompt.systemInstructions');
    }
  }

  const links = value.links;
  if (links !== undefined) {
    if (!isRecord(links)) throw new ConfigError('links must be an object');
    if (links.allowedPaths !== undefined) stringArray(links.allowedPaths, 'links.allowedPaths');
  }

  const browser = value.browser;
  if (browser !== undefined) {
    if (!isRecord(browser)) throw new ConfigError('browser must be an object');
    if (browser.foldSystemIntoUser !== undefined && typeof browser.foldSystemIntoUser !== 'boolean') {
      throw new ConfigError('browser.foldSystemIntoUser must be a boolean');
    }
    const generation = browser.generation;
    if (generation !== undefined) {
      if (!isRecord(generation)) throw new ConfigError('browser.generation must be an object');
      if (generation.enableThinking !== undefined && typeof generation.enableThinking !== 'boolean') {
        throw new ConfigError('browser.generation.enableThinking must be a boolean');
      }
      if (generation.foldSystemIntoUser !== undefined && typeof generation.foldSystemIntoUser !== 'boolean') {
        throw new ConfigError('browser.generation.foldSystemIntoUser must be a boolean');
      }
    }
  }

  return value as unknown as ChatConfig;
}

export function refusalText(config: ChatConfig, locale: string): string {
  const table = config.prompt?.refusal ?? {};
  if (Object.hasOwn(table, locale) && table[locale] !== undefined) return table[locale];
  const fallback = config.locales.default;
  if (Object.hasOwn(table, fallback) && table[fallback] !== undefined) return table[fallback];
  return DEFAULT_REFUSAL;
}

export function sentinels(config: ChatConfig) {
  return {
    noEvidence: config.sentinels?.noEvidence ?? DEFAULT_SENTINELS.noEvidence,
    greeting: config.sentinels?.greeting ?? DEFAULT_SENTINELS.greeting,
    unavailable: config.sentinels?.unavailable ?? DEFAULT_SENTINELS.unavailable,
  };
}

export function promptRules(config: ChatConfig) {
  return {
    offTopicRule: config.prompt?.offTopicRule ?? DEFAULT_PROMPT_RULES.offTopicRule,
    insufficientRule: config.prompt?.insufficientRule ?? DEFAULT_PROMPT_RULES.insufficientRule,
    citationRule: config.prompt?.citationRule ?? DEFAULT_PROMPT_RULES.citationRule,
    languageRule: config.prompt?.languageRule ?? DEFAULT_PROMPT_RULES.languageRule,
    viewingRule: config.prompt?.viewingRule ?? DEFAULT_PROMPT_RULES.viewingRule,
  };
}

export function generationConfig(config: ChatConfig) {
  return {
    ...DEFAULT_GENERATION,
    ...(config.browser?.generation ?? {}),
    foldSystemIntoUser:
      config.browser?.foldSystemIntoUser ??
      config.browser?.generation?.foldSystemIntoUser ??
      DEFAULT_GENERATION.foldSystemIntoUser,
  };
}

/** Coerces any locale string to a supported one, falling back to the default. */
export function asLocale(config: ChatConfig, locale: string | null | undefined): string {
  if (locale && config.locales.supported.includes(locale)) return locale;
  return config.locales.default;
}
