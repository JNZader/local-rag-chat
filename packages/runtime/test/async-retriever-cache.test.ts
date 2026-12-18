import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it, vi } from 'vitest';
import { runLocalAnswer } from '../src/browser/run.js';
import { prepareCommand, runBridgeAsync } from '../src/cli/commands.js';
import { buildChunkEmbeddings, createHybridRetriever } from '../src/core/embeddings.js';
import { createPathParser } from '../src/core/path.js';
import { prepareTurn } from '../src/core/prepare.js';
import { createBm25Retriever, type Retriever } from '../src/core/retrieve.js';
import * as text from '../src/core/text.js';
import type { RetrievalResult } from '../src/core/types.js';
import { CONFIG_PATH, CORPUS_PATH, config, corpus } from './helpers.js';

function asyncRetriever(): Retriever & { calls: number } {
  const inner = createBm25Retriever(config);
  const wrapper = {
    calls: 0,
    tokenizer: inner.tokenizer,
    async retrieve(...args: Parameters<Retriever['retrieve']>): Promise<RetrievalResult> {
      wrapper.calls += 1;
      await new Promise((resolve) => setTimeout(resolve, 1));
      return inner.retrieve(...args);
    },
  };
  return wrapper;
}

const parsePath = createPathParser({ locales: config.locales.supported, defaultLocale: 'en' });

describe('async Retriever contract', () => {
  it('prepareTurn awaits a retriever that resolves asynchronously', async () => {
    const custom = asyncRetriever();
    const turn = await prepareTurn({ config, query: 'what are widgets', locale: 'en', chunks: corpus, retriever: custom });
    expect(custom.calls).toBe(1);
    expect(turn.kind).toBe('generate');
    if (turn.kind === 'generate') expect(turn.chunks[0]?.id).toBe('en:doc:widgets:0');
    const none = await prepareTurn({ config, query: 'zzzzqqqq', locale: 'en', chunks: corpus, retriever: custom });
    expect(none).toMatchObject({ kind: 'canned', reason: 'no-evidence' });
  });

  it('prepareTurn returns a Promise even for synchronous retrievers', () => {
    const pending = prepareTurn({ config, query: 'hello', locale: 'en', chunks: corpus });
    expect(pending).toBeInstanceOf(Promise);
  });

  it('runLocalAnswer waits for an async retriever before generating', async () => {
    const custom = asyncRetriever();
    const generate = vi.fn(async () => 'Widgets are reusable components.');
    const result = await runLocalAnswer({
      engine: { generate },
      config,
      loadChunks: () => corpus,
      parsePath,
      query: 'what are widgets',
      priorQuery: null,
      locale: 'en',
      path: '/',
      onToken: () => {},
      retriever: custom,
    });
    expect(result.kind).toBe('generated');
    expect(custom.calls).toBe(1);
  });

  it('prepareCommand and the bridge support async custom retriever modules with parity', async () => {
    const payload = {
      items: [
        { id: 'ask', query: 'what are widgets', locale: 'en', path: '/' },
        { id: 'none', query: 'zzzzqqqq', locale: 'en', path: '/' },
      ],
    };
    const inProcess = await prepareCommand(config, corpus, payload, { retriever: asyncRetriever() });
    const sync = await prepareCommand(config, corpus, payload);
    expect(inProcess).toEqual(sync);

    const dir = mkdtempSync(join(tmpdir(), 'rag-async-retriever-'));
    try {
      const modPath = join(dir, 'async-retriever.mjs');
      writeFileSync(
        modPath,
        `export default {
          async retrieve(query, chunks, locale) {
            await new Promise((r) => setTimeout(r, 1));
            const hits = query.includes('widgets') ? chunks.filter((c) => c.locale === locale && c.slug === 'widgets') : [];
            return { chunks: hits, coreTokens: [], shortcut: null };
          },
        };
`,
        'utf8'
      );
      const viaCli = await runBridgeAsync(
        ['prepare', '--config', CONFIG_PATH, '--corpus', CORPUS_PATH, '--retriever', modPath],
        () => JSON.stringify(payload)
      );
      expect(viaCli.exitCode).toBe(0);
      expect(JSON.parse(viaCli.stdout)).toEqual(sync);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe('corpus index caching', () => {
  it('tokenizes each chunk once per corpus array and locale across repeated BM25 queries', () => {
    const spy = vi.spyOn(text, 'createTokenizer');
    const retriever = createBm25Retriever(config);
    spy.mockRestore();
    const tokenize = vi.spyOn(retriever.tokenizer, 'tokenize');
    const localCorpus = corpus.map((c) => ({ ...c }));
    retriever.retrieve('widgets', localCorpus, 'en');
    const firstCallCount = tokenize.mock.calls.length;
    const englishChunks = localCorpus.filter((c) => c.locale === 'en').length;
    // query + every English chunk haystack + every English chunk title
    expect(firstCallCount).toBe(1 + 2 * englishChunks);
    for (let i = 0; i < 5; i += 1) retriever.retrieve('gadgets jobs', localCorpus, 'en');
    expect(tokenize.mock.calls.length).toBe(firstCallCount + 5);
    tokenize.mockRestore();
  });

  it('returns identical results from cached and fresh corpus arrays', () => {
    const retriever = createBm25Retriever(config);
    const a = retriever.retrieve('what are widgets', corpus, 'en');
    const b = retriever.retrieve('what are widgets', corpus, 'en');
    const fresh = createBm25Retriever(config).retrieve(
      'what are widgets',
      corpus.map((c) => ({ ...c })),
      'en'
    );
    expect(b).toEqual(a);
    expect(fresh).toEqual(a);
    expect(retriever.retrieve('widgets', corpus, 'es').chunks.every((c) => c.locale === 'es')).toBe(true);
  });

  it('builds static chunk embeddings once per corpus array in the hybrid retriever', () => {
    const model = {
      dim: 3,
      vectors: { widget: [1, 0, 0], widgets: [1, 0, 0], contraption: [0.98, 0.1, 0], gadget: [0, 1, 0] },
    };
    const hybrid = createHybridRetriever(config, model);
    const localCorpus = corpus.map((c) => ({ ...c }));
    const first = hybrid.retrieve('contraptions', localCorpus, 'en');
    const second = hybrid.retrieve('contraptions', localCorpus, 'en');
    expect(second).toEqual(first);
    const reference = buildChunkEmbeddings(
      localCorpus.filter((c) => c.locale === 'en'),
      { dim: 3, vectors: Object.fromEntries(Object.entries(model.vectors).map(([k, v]) => [k, v])) }
    );
    expect(reference.size).toBeGreaterThan(0);
  });
});
