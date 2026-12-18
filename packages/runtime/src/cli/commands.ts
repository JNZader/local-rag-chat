import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { parseChatConfig, asLocale } from '../core/config.js';
import { createPathParser } from '../core/path.js';
import { prepareTurn } from '../core/prepare.js';
import { buildQuestion, buildSystemPrompt, safePreferSlug } from '../core/prompt.js';
import {
  buildChunkEmbeddings,
  createHybridRetriever,
  parseStaticEmbeddings,
  type StaticEmbeddingModel,
} from '../core/embeddings.js';
import { resolveRetriever, type Retriever } from '../core/retrieve.js';
import { tokenizerFromConfig } from '../core/text.js';
import type { ChatConfig, PathParser, QaChunk } from '../core/types.js';

export class BridgeError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'BridgeError';
  }
}

export interface RenderItemOutput {
  id: string;
  system: string;
  question: string;
}

export type PrepareItemOutput =
  | { id: string; kind: 'canned'; reason: 'greeting' | 'no-evidence'; text: string; chunks: QaChunk[] }
  | { id: string; kind: 'generate'; system: string; question: string; chunks: QaChunk[] };

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

const FALLBACK_KEYS = new Set([
  'enabled',
  'typoTolerance',
  'prefixMatching',
  'typoWeight',
  'prefixWeight',
  'minPrefixLength',
  'maxPrefixExpansions',
]);

const HYBRID_KEYS = new Set([
  'enabled',
  'embeddingsPath',
  'fusion',
  'bm25Weight',
  'semanticWeight',
  'rrfK',
  'minCosineScore',
  'minHybridScore',
  'minSemanticOnlyCosine',
  'semanticLexicalFloor',
]);

const BOOSTER_KEYS = new Set([
  'titleBonus',
  'preferSlug',
  'phraseBoost',
  'titleCooccurrenceBoost',
]);

/**
 * Merges flat or nested retriever overrides into `config` and validates the
 * resulting ChatConfig. Supports shorthand keys like `typoWeight`,
 * `prefixWeight`, `minCosineScore`, `minHybridScore`, `coreTokenFloor`, etc.
 */
export function applyRetrieverOverrides(config: ChatConfig, overrides: unknown): ChatConfig {
  if (overrides === undefined || overrides === null) return config;
  if (!isRecord(overrides)) throw new BridgeError('retrieverOverrides must be an object');
  const base = config.retriever ?? {};
  const nextRetriever: Record<string, unknown> = { ...base };
  const nextFallback: Record<string, unknown> = { ...(base.fallback ?? {}) };
  const nextHybrid: Record<string, unknown> = { ...(base.hybrid ?? {}) };
  const nextBoosters: Record<string, unknown> = { ...(base.boosters ?? {}) };
  let touchedFallback = false;
  let touchedHybrid = false;
  let touchedBoosters = false;

  for (const [key, value] of Object.entries(overrides)) {
    if (value === undefined) continue;
    if (key === 'fallback') {
      if (!isRecord(value)) throw new BridgeError('retrieverOverrides.fallback must be an object');
      Object.assign(nextFallback, value);
      touchedFallback = true;
    } else if (key === 'hybrid') {
      if (!isRecord(value)) throw new BridgeError('retrieverOverrides.hybrid must be an object');
      Object.assign(nextHybrid, value);
      touchedHybrid = true;
    } else if (key === 'boosters') {
      if (!isRecord(value)) throw new BridgeError('retrieverOverrides.boosters must be an object');
      Object.assign(nextBoosters, value);
      touchedBoosters = true;
    } else if (FALLBACK_KEYS.has(key)) {
      nextFallback[key] = value;
      touchedFallback = true;
    } else if (HYBRID_KEYS.has(key)) {
      nextHybrid[key] = value;
      touchedHybrid = true;
    } else if (BOOSTER_KEYS.has(key)) {
      nextBoosters[key] = value;
      touchedBoosters = true;
    } else {
      nextRetriever[key] = value;
    }
  }

  if (touchedFallback) nextRetriever.fallback = nextFallback;
  if (touchedHybrid) nextRetriever.hybrid = nextHybrid;
  if (touchedBoosters) nextRetriever.boosters = nextBoosters;

  return parseChatConfig({ ...config, retriever: nextRetriever });
}

function items(payload: unknown, command: string): Record<string, unknown>[] {
  if (!isRecord(payload) || !Array.isArray(payload.items)) {
    throw new BridgeError(`${command} input needs an "items" array`);
  }
  return payload.items.map((item, index) => {
    if (!isRecord(item) || typeof item.id !== 'string' || typeof item.query !== 'string') {
      throw new BridgeError(`${command} item ${index} needs string "id" and "query"`);
    }
    return item;
  });
}

function chunkList(value: unknown): QaChunk[] {
  if (!Array.isArray(value)) throw new BridgeError('chunks must be an array');
  return value.map((chunk, index) => {
    if (!isRecord(chunk)) throw new BridgeError(`chunk ${index} must be an object`);
    for (const key of ['id', 'locale', 'kind', 'slug', 'title', 'text', 'href', 'citation']) {
      if (typeof chunk[key] !== 'string') {
        throw new BridgeError(`chunk ${index} is missing string field "${key}"`);
      }
    }
    if (chunk.heading !== null && typeof chunk.heading !== 'string') {
      throw new BridgeError(`chunk ${index} heading must be a string or null`);
    }
    return chunk as unknown as QaChunk;
  });
}

/** Accepts `{ "chunks": [...] }` or a bare array. */
export function readCorpus(value: unknown): QaChunk[] {
  const list = Array.isArray(value) ? value : isRecord(value) ? value.chunks : undefined;
  return chunkList(list);
}

export function pathParserFor(config: ChatConfig): PathParser {
  return createPathParser({
    locales: config.locales.supported,
    defaultLocale: config.locales.default,
    localePrefix: config.paths?.localePrefix,
    slugSections: config.paths?.slugSections,
  });
}

/** Same system prompt and question wrapper the browser sends to the worker. */
export function renderCommand(config: ChatConfig, payload: unknown): { items: RenderItemOutput[] } {
  const output = items(payload, 'render').map((item) => {
    const locale = asLocale(config, typeof item.locale === 'string' ? item.locale : null);
    const preferSlug = typeof item.preferSlug === 'string' ? item.preferSlug : null;
    const chunks = chunkList(item.chunks ?? []);
    return {
      id: item.id as string,
      system: buildSystemPrompt(config, locale, chunks, safePreferSlug(preferSlug)),
      question: buildQuestion(item.query as string),
    };
  });
  return { items: output };
}

/** Same gates the browser applies: greeting, retrieval floor, grounded prompt. */
export interface PrepareCommandOptions {
  retriever?: Retriever;
}

export async function prepareCommand(
  config: ChatConfig,
  corpus: readonly QaChunk[],
  payload: unknown,
  options: PrepareCommandOptions = {}
): Promise<{ items: PrepareItemOutput[] }> {
  const effectiveConfig =
    isRecord(payload) && payload.retrieverOverrides !== undefined
      ? applyRetrieverOverrides(config, payload.retrieverOverrides)
      : config;
  const retriever = resolveRetriever(effectiveConfig, options.retriever);
  const parsePath = pathParserFor(effectiveConfig);
  const output: PrepareItemOutput[] = [];
  for (const item of items(payload, 'prepare')) {
    const locale = asLocale(effectiveConfig, typeof item.locale === 'string' ? item.locale : null);
    const turn = await prepareTurn({
      config: effectiveConfig,
      query: item.query as string,
      priorQuery: typeof item.priorQuery === 'string' ? item.priorQuery : null,
      locale,
      path: typeof item.path === 'string' ? item.path : '/',
      chunks: corpus,
      parsePath,
      retriever,
    });
    if (turn.kind === 'canned') {
      output.push({ id: item.id as string, kind: 'canned', reason: turn.reason, text: turn.text, chunks: [] });
    } else {
      output.push({
        id: item.id as string,
        kind: 'generate',
        system: turn.system,
        question: turn.question,
        chunks: turn.chunks,
      });
    }
  }
  return { items: output };
}

export const USAGE = `usage: local-rag-bridge <render|prepare> --config <rag-chat.config.json> [--corpus <corpus.json>] [--embeddings <embeddings.json>] [--retriever <module.mjs>]

Reads a JSON request on stdin and writes a JSON response on stdout.

  render    stdin  {"items":[{"id","locale","preferSlug","query","chunks":[...]}]}
            stdout {"items":[{"id","system","question"}]}
  prepare   stdin  {"items":[{"id","query","locale","path","priorQuery"}],"retrieverOverrides":{...}}
                   or {"runs":[{"id","retrieverOverrides":{...},"items":[...]}]}
            stdout {"items":[{"id","kind":"canned"|"generate",...}]}
                   or {"runs":[{"id","items":[...]}]}
            needs --corpus (a {"chunks":[...]} file or a bare array)

Errors go to stderr as {"error": "..."} with exit code 1.
`;

function flag(argv: readonly string[], name: string): string | undefined {
  const index = argv.indexOf(name);
  if (index < 0) return undefined;
  const value = argv[index + 1];
  if (!value || value.startsWith('--')) throw new BridgeError(`missing value for ${name}`);
  return value;
}

function readJsonFile(path: string, label: string): unknown {
  try {
    return JSON.parse(readFileSync(path, 'utf8')) as unknown;
  } catch (error) {
    const reason = error instanceof Error ? error.message : String(error);
    throw new BridgeError(`cannot read ${label} ${path}: ${reason}`);
  }
}

export interface BridgeResult {
  exitCode: number;
  stdout: string;
  stderr: string;
}

export interface BridgeRunOptions {
  retriever?: Retriever;
  retrieverFactory?: (config: ChatConfig) => Promise<Retriever>;
}

function isRetrieverLike(value: unknown): value is Retriever {
  return isRecord(value) && typeof value.retrieve === 'function';
}

export async function loadCustomRetriever(modulePath: string, config: ChatConfig): Promise<Retriever> {
  const url = pathToFileURL(resolve(modulePath)).href;
  let mod: Record<string, unknown>;
  try {
    mod = (await import(url)) as Record<string, unknown>;
  } catch (error) {
    const reason = error instanceof Error ? error.message : String(error);
    throw new BridgeError(`cannot load retriever ${modulePath}: ${reason}`);
  }
  const factory =
    typeof mod.createRetriever === 'function'
      ? mod.createRetriever
      : typeof mod.default === 'function'
        ? mod.default
        : null;
  const candidate = factory ? await (factory as (c: ChatConfig) => unknown)(config) : mod.default;
  if (!isRetrieverLike(candidate)) {
    throw new BridgeError(
      `retriever module ${modulePath} must export createRetriever(config) or a default Retriever`
    );
  }
  return candidate;
}

/**
 * Entry point: argv and the stdin text in, stdout/stderr text and exit code out.
 * Async because retrievers may resolve asynchronously. Custom retriever modules
 * passed with `--retriever` are loaded only by `runBridgeAsync`.
 */
export async function runBridge(
  argv: readonly string[],
  stdin: () => string,
  options: BridgeRunOptions = {}
): Promise<BridgeResult> {
  const [command, ...rest] = argv;
  if (!command || command === '--help' || command === '-h' || command === 'help') {
    return { exitCode: command ? 0 : 1, stdout: command ? USAGE : '', stderr: command ? '' : USAGE };
  }
  try {
    if (command !== 'render' && command !== 'prepare') {
      throw new BridgeError(`unknown command "${command}"`);
    }
    const configPath = flag(rest, '--config');
    if (!configPath) throw new BridgeError('missing --config');
    const config = parseChatConfig(readJsonFile(configPath, 'config'));
    let payload: unknown;
    try {
      payload = JSON.parse(stdin()) as unknown;
    } catch {
      throw new BridgeError('stdin is not valid JSON');
    }
    if (command === 'render') {
      return { exitCode: 0, stdout: `${JSON.stringify(renderCommand(config, payload))}\n`, stderr: '' };
    }
    const corpusPath = flag(rest, '--corpus');
    if (!corpusPath) throw new BridgeError('prepare needs --corpus');
    const corpus = readCorpus(readJsonFile(corpusPath, 'corpus'));

    const embeddingsFlag = flag(rest, '--embeddings');
    const baseConfigEmbeddings = config.retriever?.hybrid?.embeddingsPath;
    const embeddingsModelCache = new Map<string, StaticEmbeddingModel>();
    const resolveEffectiveEmbeddingsPath = (effectiveConfig: ChatConfig): string | null => {
      const effectivePath = effectiveConfig.retriever?.hybrid?.embeddingsPath;
      if (effectivePath !== undefined && effectivePath !== baseConfigEmbeddings) {
        return resolve(dirname(configPath), effectivePath);
      }
      if (embeddingsFlag) return embeddingsFlag;
      return effectivePath ? resolve(dirname(configPath), effectivePath) : null;
    };
    const getEmbeddingsModel = (resolvedPath: string | null): StaticEmbeddingModel | null => {
      if (!resolvedPath) return null;
      let cached = embeddingsModelCache.get(resolvedPath);
      if (!cached) {
        cached = parseStaticEmbeddings(readJsonFile(resolvedPath, 'embeddings'));
        embeddingsModelCache.set(resolvedPath, cached);
      }
      return cached;
    };
    const chunkEmbeddingCache = new Map<string, Map<string, Float32Array>>();
    const chunkEmbeddingsFor = (
      resolvedPath: string,
      effectiveConfig: ChatConfig,
      model: StaticEmbeddingModel
    ): Map<string, Float32Array> => {
      const key = JSON.stringify({
        resolvedPath,
        stopwords: effectiveConfig.retriever?.stopwords ?? null,
        replaceDefaultStopwords: effectiveConfig.retriever?.replaceDefaultStopwords ?? false,
        minTokenLength: effectiveConfig.retriever?.minTokenLength ?? null,
        synonyms: effectiveConfig.retriever?.synonyms ?? null,
      });
      let cached = chunkEmbeddingCache.get(key);
      if (!cached) {
        cached = new Map<string, Float32Array>();
        const locales = [...new Set(corpus.map((chunk) => chunk.locale))];
        for (const locale of locales) {
          const subset = corpus.filter((chunk) => chunk.locale === locale);
          const vectors = buildChunkEmbeddings(subset, model, tokenizerFromConfig(effectiveConfig, locale));
          for (const [id, vec] of vectors) cached.set(id, vec);
        }
        chunkEmbeddingCache.set(key, cached);
      }
      return cached;
    };

    const buildRetriever = async (effectiveConfig: ChatConfig): Promise<Retriever | undefined> => {
      if (options.retrieverFactory) return await options.retrieverFactory(effectiveConfig);
      if (options.retriever) return options.retriever;
      const hybridEnabled = effectiveConfig.retriever?.hybrid?.enabled;
      if (hybridEnabled === false) return undefined;
      const resolvedPath = resolveEffectiveEmbeddingsPath(effectiveConfig);
      const model = getEmbeddingsModel(resolvedPath);
      if (hybridEnabled === true && !model) {
        throw new BridgeError('hybrid retriever enabled but no embeddingsPath was configured');
      }
      if (model && resolvedPath) {
        return createHybridRetriever(effectiveConfig, model, {
          chunkEmbeddings: chunkEmbeddingsFor(resolvedPath, effectiveConfig, model),
        });
      }
      return undefined;
    };

    if (isRecord(payload) && Array.isArray(payload.runs)) {
      const runsOutput: Array<{ id: string; items: PrepareItemOutput[] }> = [];
      for (let i = 0; i < payload.runs.length; i += 1) {
        const run = payload.runs[i];
        if (!isRecord(run) || typeof run.id !== 'string') {
          throw new BridgeError(`prepare run ${i} needs string "id"`);
        }
        const effectiveConfig = applyRetrieverOverrides(config, run.retrieverOverrides);
        const retriever = await buildRetriever(effectiveConfig);
        const runItems = run.items ?? payload.items;
        const result = await prepareCommand(
          effectiveConfig,
          corpus,
          { items: runItems },
          { retriever }
        );
        runsOutput.push({ id: run.id, items: result.items });
      }
      return { exitCode: 0, stdout: `${JSON.stringify({ runs: runsOutput })}\n`, stderr: '' };
    }

    const effectiveConfig =
      isRecord(payload) && payload.retrieverOverrides !== undefined
        ? applyRetrieverOverrides(config, payload.retrieverOverrides)
        : config;
    const retriever = await buildRetriever(effectiveConfig);
    return {
      exitCode: 0,
      stdout: `${JSON.stringify(await prepareCommand(effectiveConfig, corpus, payload, { retriever }))}\n`,
      stderr: '',
    };
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    return { exitCode: 1, stdout: '', stderr: `${JSON.stringify({ error: message })}\n` };
  }
}

/** Async entry point supporting `--retriever <module.mjs>` for custom retriever parity. */
export async function runBridgeAsync(
  argv: readonly string[],
  stdin: () => string,
  options: BridgeRunOptions = {}
): Promise<BridgeResult> {
  const [command, ...rest] = argv;
  if (command === 'prepare' && !options.retriever && !options.retrieverFactory) {
    try {
      const retrieverPath = flag(rest, '--retriever');
      if (retrieverPath) {
        return await runBridge(argv, stdin, {
          retrieverFactory: (cfg) => loadCustomRetriever(retrieverPath, cfg),
        });
      }
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      return { exitCode: 1, stdout: '', stderr: `${JSON.stringify({ error: message })}\n` };
    }
  }
  return await runBridge(argv, stdin, options);
}
