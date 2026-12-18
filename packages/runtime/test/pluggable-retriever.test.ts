import { spawnSync } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it, vi } from 'vitest';
import { runLocalAnswer } from '../src/browser/run.js';
import { prepareCommand, runBridgeAsync } from '../src/cli/commands.js';
import { createPathParser } from '../src/core/path.js';
import { prepareTurn } from '../src/core/prepare.js';
import { createBm25Retriever, resolveRetriever, type Retriever } from '../src/core/retrieve.js';
import { CONFIG_PATH, CORPUS_PATH, config, corpus } from './helpers.js';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const BIN = join(root, 'dist', 'cli', 'bridge.js');

describe('pluggable Retriever interface', () => {
  it('createBm25Retriever returns ranked scored chunks and honors per-call topK', () => {
    const bm25 = createBm25Retriever(config);
    const res = bm25.retrieve('widgets', corpus, 'en', { topK: 1 });
    expect(res.chunks).toHaveLength(1);
    expect(res.scored).toHaveLength(1);
    expect(res.scored?.[0]?.chunk.id).toBe(res.chunks[0]?.id);
    expect(res.scored?.[0]?.score).toBeGreaterThan(0);
  });

  it('prepareTurn accepts a minimal custom Retriever without a tokenizer and preserves greeting gating', async () => {
    const custom: Retriever = {
      retrieve: vi.fn<Retriever['retrieve']>((_query, chunks, locale) => {
        const picked = chunks.filter((c) => c.locale === locale).slice(0, 1);
        return {
          chunks: picked,
          scored: picked.map((chunk) => ({ chunk, score: 0.99 })),
          coreTokens: ['custom'],
          shortcut: null,
        };
      }),
    };

    const greeting = await prepareTurn({
      config,
      query: 'hello',
      locale: 'en',
      chunks: corpus,
      retriever: custom,
    });
    expect(greeting.kind).toBe('canned');
    if (greeting.kind === 'canned') expect(greeting.reason).toBe('greeting');
    expect(custom.retrieve).not.toHaveBeenCalled();

    const turn = await prepareTurn({
      config,
      query: 'completely unrelated query',
      locale: 'en',
      chunks: corpus,
      retriever: custom,
    });
    expect(turn.kind).toBe('generate');
    expect(custom.retrieve).toHaveBeenCalledTimes(1);
    if (turn.kind === 'generate') {
      expect(turn.chunks).toHaveLength(1);
      expect(turn.chunks[0]?.locale).toBe('en');
    }
  });

  it('runLocalAnswer uses an injected custom Retriever', async () => {
    const target = corpus.find((c) => c.locale === 'en')!;
    const custom: Retriever = {
      retrieve: () => ({
        chunks: [target],
        scored: [{ chunk: target, score: 1 }],
        coreTokens: ['custom'],
        shortcut: null,
      }),
    };
    const generate = vi.fn(async () => `Grounded answer [${target.title}](${target.href}).`);
    const result = await runLocalAnswer({
      engine: { generate },
      config,
      loadChunks: () => corpus,
      parsePath: createPathParser({ locales: config.locales.supported, defaultLocale: 'en' }),
      query: 'synonym query that bm25 would miss',
      priorQuery: null,
      locale: 'en',
      path: '/',
      onToken: () => {},
      retriever: custom,
    });

    expect(result.kind).toBe('generated');
    expect(result.sources[0]?.href).toBe(target.href);
    expect(generate).toHaveBeenCalledTimes(1);
  });

  it('resolveRetriever falls back to BM25 when no custom retriever is passed', async () => {
    const fallback = resolveRetriever(config);
    expect(fallback.tokenizer).toBeDefined();
    expect((await fallback.retrieve('widgets', corpus, 'en')).chunks.length).toBeGreaterThan(0);
  });

  it('prepareCommand and local-rag-bridge --retriever maintain exact prompt/retrieval parity', async () => {
    const target = corpus.find((c) => c.locale === 'en')!;
    const custom: Retriever = {
      retrieve: () => ({
        chunks: [target],
        coreTokens: ['custom'],
        shortcut: null,
      }),
    };
    const payload = { items: [{ id: 'q1', query: 'unmatched phrase', locale: 'en', path: '/' }] };
    const inProcess = await prepareCommand(config, corpus, payload, { retriever: custom });
    expect(inProcess.items[0]?.kind).toBe('generate');

    const dir = mkdtempSync(join(tmpdir(), 'rag-retriever-'));
    try {
      const modPath = join(dir, 'custom-retriever.mjs');
      writeFileSync(
        modPath,
        `export function createRetriever() {
          return {
            retrieve(_query, chunks, locale) {
              const first = chunks.find((c) => c.locale === locale);
              return { chunks: first ? [first] : [], coreTokens: ['custom'], shortcut: null };
            },
          };
        }
`,
        'utf8'
      );

      const viaAsync = await runBridgeAsync(
        ['prepare', '--config', CONFIG_PATH, '--corpus', CORPUS_PATH, '--retriever', modPath],
        () => JSON.stringify(payload)
      );
      expect(viaAsync.exitCode).toBe(0);
      expect(JSON.parse(viaAsync.stdout)).toEqual(inProcess);

      const cli = spawnSync(
        process.execPath,
        [BIN, 'prepare', '--config', CONFIG_PATH, '--corpus', CORPUS_PATH, '--retriever', modPath],
        { input: JSON.stringify(payload), encoding: 'utf8' }
      );
      expect(cli.status).toBe(0);
      expect(JSON.parse(cli.stdout)).toEqual(inProcess);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
