import { readFileSync } from 'node:fs';
import { parseChatConfig, asLocale } from '../core/config.js';
import { createPathParser } from '../core/path.js';
import { prepareTurn } from '../core/prepare.js';
import { buildQuestion, buildSystemPrompt, safePreferSlug } from '../core/prompt.js';
import { createRetriever } from '../core/retrieve.js';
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
export function prepareCommand(
  config: ChatConfig,
  corpus: readonly QaChunk[],
  payload: unknown
): { items: PrepareItemOutput[] } {
  const retriever = createRetriever(config);
  const parsePath = pathParserFor(config);
  const output = items(payload, 'prepare').map((item): PrepareItemOutput => {
    const locale = asLocale(config, typeof item.locale === 'string' ? item.locale : null);
    const turn = prepareTurn({
      config,
      query: item.query as string,
      priorQuery: typeof item.priorQuery === 'string' ? item.priorQuery : null,
      locale,
      path: typeof item.path === 'string' ? item.path : '/',
      chunks: corpus,
      parsePath,
      retriever,
    });
    if (turn.kind === 'canned') {
      return { id: item.id as string, kind: 'canned', reason: turn.reason, text: turn.text, chunks: [] };
    }
    return {
      id: item.id as string,
      kind: 'generate',
      system: turn.system,
      question: turn.question,
      chunks: turn.chunks,
    };
  });
  return { items: output };
}

export const USAGE = `usage: local-rag-bridge <render|prepare> --config <rag-chat.config.json> [--corpus <corpus.json>]

Reads a JSON request on stdin and writes a JSON response on stdout.

  render    stdin  {"items":[{"id","locale","preferSlug","query","chunks":[...]}]}
            stdout {"items":[{"id","system","question"}]}
  prepare   stdin  {"items":[{"id","query","locale","path","priorQuery"}]}
            stdout {"items":[{"id","kind":"canned"|"generate",...}]}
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

/** Pure entry point: argv and the stdin text in, stdout/stderr text and exit code out. */
export function runBridge(argv: readonly string[], stdin: () => string): BridgeResult {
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
    return {
      exitCode: 0,
      stdout: `${JSON.stringify(prepareCommand(config, corpus, payload))}\n`,
      stderr: '',
    };
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    return { exitCode: 1, stdout: '', stderr: `${JSON.stringify({ error: message })}\n` };
  }
}
