import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it, vi } from 'vitest';
import { createLocalEngine } from '../src/browser/engine.js';
import type { MainToWorker, WorkerToMain } from '../src/browser/protocol.js';
import { createWorkerController } from '../src/browser/worker-core.js';
import { runBridge } from '../src/cli/commands.js';
import {
  checkCitationGrounding,
  extractPassageCitations,
  filterUngroundedCitations,
} from '../src/core/citations.js';
import { ConfigError, parseChatConfig } from '../src/core/config.js';
import {
  buildChunkEmbeddings,
  createHybridRetriever,
  embedText,
  type StaticEmbeddingModel,
} from '../src/core/embeddings.js';
import { buildSystemPrompt } from '../src/core/prompt.js';
import { createRetriever, isShortFollowUp } from '../src/core/retrieve.js';
import { tokenizerFromConfig } from '../src/core/text.js';
import type { ChatConfig, QaChunk } from '../src/core/types.js';

function makeChunk(overrides: Partial<QaChunk> & { id: string }): QaChunk {
  const slug = overrides.slug ?? overrides.id;
  return {
    locale: 'en',
    kind: 'doc',
    slug,
    title: 'Doc',
    heading: null,
    text: 'default content',
    href: `/${slug}`,
    citation: 'Doc',
    ...overrides,
  };
}

describe('Round-2 High 2: filterUngroundedCitations spacing + ~~~ fences + multi-backtick spans', () => {
  it('preserves space before inline code spans', () => {
    expect(filterUngroundedCitations('Use `arr[9]` and see [1].', 1)).toBe(
      'Use `arr[9]` and see [1].'
    );
    expect(filterUngroundedCitations('See [9] `arr[9]` and [1].', 1)).toBe(
      'See `arr[9]` and [1].'
    );
  });

  it('ignores citations inside ~~~ fenced blocks and double-backtick spans', () => {
    const fenced = 'Intro [1].\n~~~ts\nconst x = arr[9];\n~~~\nOutro [9].';
    expect(extractPassageCitations(fenced)).toEqual([1, 9]);
    expect(filterUngroundedCitations(fenced, 1)).toBe(
      'Intro [1].\n~~~ts\nconst x = arr[9];\n~~~\nOutro.'
    );

    const dbl = 'Check ``code `inner` [9]`` and cite [1] not [8].';
    expect(extractPassageCitations(dbl)).toEqual([1, 8]);
    expect(filterUngroundedCitations(dbl, 1)).toBe(
      'Check ``code `inner` [9]`` and cite [1] not.'
    );
  });
});

describe('Round-2 High 3: multi-citation numeric grounding', () => {
  it('validates sentence numbers against the union of all cited passages in that sentence', () => {
    const chunks = [
      makeChunk({
        id: 'c1',
        title: 'Release',
        text: 'Version 2.0 shipped in 2024 with major improvements.',
      }),
      makeChunk({
        id: 'c2',
        title: 'Perf',
        text: 'The new runtime reduced latency to 50 ms on benchmarks.',
      }),
    ];
    const report = checkCitationGrounding(
      'Version 2.0 shipped in 2024 [1] and reduced latency to 50 ms [2].',
      chunks
    );
    expect(report.groundedSentences).toBe(1);
    expect(report.ungroundedSentences).toBe(0);
    expect(report.groundingRate).toBe(1);

    // Truly invented number still fails
    const bad = checkCitationGrounding(
      'Version 2.0 shipped in 2025 [1] and reduced latency to 50 ms [2].',
      chunks
    );
    expect(bad.ungroundedSentences).toBe(1);
    expect(bad.checks.some((c) => c.reason === 'number-mismatch')).toBe(true);
  });
});

describe('Round-2 High 4: follow-ups introducing a new topic or stopword soup abstain', () => {
  const k8sChunks = [
    makeChunk({
      id: 'k8s-en',
      locale: 'en',
      slug: 'kubernetes',
      title: 'Kubernetes',
      text: 'Kubernetes orchestrates container workloads and autoscaling clusters.',
    }),
    makeChunk({
      id: 'k8s-es',
      locale: 'es',
      slug: 'kubernetes',
      title: 'Kubernetes',
      text: 'Kubernetes orquesta contenedores y escala clusters automaticamente.',
    }),
  ];
  const cfg: ChatConfig = { locales: { default: 'en', supported: ['en', 'es'] } };

  it('abstains on new-topic follow-ups and stopword soup in BM25', () => {
    const retriever = createRetriever(cfg);
    expect(isShortFollowUp('the and', [], 'Tell me about Kubernetes')).toBe(false);
    expect(
      retriever.retrieve('the and', k8sChunks, 'en', { priorQuery: 'Tell me about Kubernetes' }).chunks
    ).toEqual([]);
    expect(
      retriever.retrieve('What about bitcoin?', k8sChunks, 'en', {
        priorQuery: 'Tell me about Kubernetes',
      }).chunks
    ).toEqual([]);
    expect(
      retriever.retrieve('And bitcoin?', k8sChunks, 'en', {
        priorQuery: 'Tell me about Kubernetes',
      }).chunks
    ).toEqual([]);
    expect(
      retriever.retrieve('¿Y bitcoin?', k8sChunks, 'es', {
        priorQuery: 'Contame sobre Kubernetes',
      }).chunks
    ).toEqual([]);

    // Genuine follow-ups still retrieve Kubernetes
    expect(
      retriever.retrieve('¿y cómo funciona?', k8sChunks, 'es', {
        priorQuery: 'Contame sobre Kubernetes',
      }).chunks.map((c) => c.id)
    ).toEqual(['k8s-es']);
    expect(
      retriever.retrieve('and how does it work?', k8sChunks, 'en', {
        priorQuery: 'Tell me about Kubernetes',
      }).chunks.map((c) => c.id)
    ).toEqual(['k8s-en']);
    expect(
      retriever.retrieve('tell me more', k8sChunks, 'en', {
        priorQuery: 'Tell me about Kubernetes',
      }).chunks.map((c) => c.id)
    ).toEqual(['k8s-en']);
  });

  it('abstains on new-topic follow-ups in Hybrid retriever', () => {
    const emb: StaticEmbeddingModel = {
      dim: 2,
      vectors: {
        kubernetes: [1, 0],
        container: [1, 0],
        workloads: [1, 0],
        bitcoin: [0, 1],
      },
    };
    const hybrid = createHybridRetriever(
      { ...cfg, retriever: { hybrid: { enabled: true, minCosineScore: 0.3 } } },
      emb
    );
    expect(
      hybrid.retrieve('What about bitcoin?', k8sChunks, 'en', {
        priorQuery: 'Tell me about Kubernetes',
      }).chunks
    ).toEqual([]);
    expect(
      hybrid.retrieve('the and', k8sChunks, 'en', {
        priorQuery: 'Tell me about Kubernetes',
      }).chunks
    ).toEqual([]);
    expect(
      hybrid.retrieve('tell me more', k8sChunks, 'en', {
        priorQuery: 'Tell me about Kubernetes',
      }).chunks.map((c) => c.id)
    ).toEqual(['k8s-en']);
  });
});

describe('Round-2 Medium 3: no cross-locale stopword fallback', () => {
  it('does not strip ES "son" or EN "or" when tokenizing unknown locale fr', () => {
    const cfg: ChatConfig = { locales: { default: 'es', supported: ['es', 'en', 'fr'] } };
    const frTok = tokenizerFromConfig(cfg, 'fr');
    expect(frTok.tokenize('son projet')).toContain('son');

    const cfgEn: ChatConfig = { locales: { default: 'en', supported: ['en', 'fr'] } };
    const frTok2 = tokenizerFromConfig(cfgEn, 'fr');
    expect(frTok2.tokenize('or pur')).toContain('or');
  });
});

describe('Round-2 Medium 6: bridge lazy hybrid.enabled: true override', () => {
  it('loads embeddings lazily when base config has hybrid.enabled: false and override sets true', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'lrc-bridge-r2-'));
    try {
      const embPath = join(dir, 'emb.json');
      writeFileSync(
        embPath,
        JSON.stringify({
          dim: 2,
          vectors: { autoscaling: [1, 0], elasticity: [1, 0], kubernetes: [1, 0] },
        })
      );
      const cfgPath = join(dir, 'config.json');
      writeFileSync(
        cfgPath,
        JSON.stringify({
          locales: { default: 'en', supported: ['en'] },
          retriever: { hybrid: { enabled: false, embeddingsPath: 'emb.json', minCosineScore: 0.5 } },
        })
      );
      const corpusPath = join(dir, 'corpus.json');
      writeFileSync(
        corpusPath,
        JSON.stringify([
          makeChunk({
            id: 'k1',
            title: 'Kubernetes',
            text: 'Kubernetes provides autoscaling for workloads.',
          }),
        ])
      );

      // Base config (hybrid disabled): "elasticity" does not match lexically
      const bm25Res = await runBridge(
        ['prepare', '--config', cfgPath, '--corpus', corpusPath],
        () => JSON.stringify({ items: [{ id: 'q1', query: 'elasticity', locale: 'en' }] })
      );
      expect(bm25Res.exitCode).toBe(0);
      expect(JSON.parse(bm25Res.stdout).items[0].kind).toBe('canned');

      // Override hybrid.enabled: true -> lazily loads emb.json and retrieves k1
      const hybRes = await runBridge(
        ['prepare', '--config', cfgPath, '--corpus', corpusPath],
        () =>
          JSON.stringify({
            retrieverOverrides: { hybrid: { enabled: true } },
            items: [{ id: 'q1', query: 'elasticity', locale: 'en' }],
          })
      );
      expect(hybRes.exitCode).toBe(0);
      const hybItem = JSON.parse(hybRes.stdout).items[0];
      expect(hybItem.kind).toBe('generate');
      expect(hybItem.chunks.map((c: { id: string }) => c.id)).toEqual(['k1']);

      // Override hybrid.enabled: true with no embeddingsPath -> clear error
      const cfgNoEmbPath = join(dir, 'config-no-emb.json');
      writeFileSync(
        cfgNoEmbPath,
        JSON.stringify({ locales: { default: 'en', supported: ['en'] } })
      );
      const errRes = await runBridge(
        ['prepare', '--config', cfgNoEmbPath, '--corpus', corpusPath],
        () =>
          JSON.stringify({
            retrieverOverrides: { hybrid: { enabled: true } },
            items: [{ id: 'q1', query: 'elasticity', locale: 'en' }],
          })
      );
      expect(errRes.exitCode).toBe(1);
      expect(errRes.stderr).toContain('no embeddingsPath');
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe('Round-2 Medium 8: worker serialization and engine postMessage recovery', () => {
  it('serializes overlapping worker handle() calls sequentially', async () => {
    const order: string[] = [];
    let releaseFirst: () => void = () => {};
    const firstGate = new Promise<void>((resolve) => {
      releaseFirst = resolve;
    });
    const posted: WorkerToMain[] = [];
    let calls = 0;

    const controller = createWorkerController(
      {
        env: { allowLocalModels: false, allowRemoteModels: false, useBrowserCache: false, backends: { onnx: { wasm: { numThreads: 1, wasmPaths: '' } } } },
        pipeline: async () => {
          const fn = async () => {
            calls += 1;
            const myCall = calls;
            order.push(`start-${myCall}`);
            if (myCall === 1) await firstGate;
            order.push(`end-${myCall}`);
            return [{ generated_text: [{ role: 'assistant', content: `ans-${myCall}` }] }];
          };
          return Object.assign(fn, { tokenizer: {} });
        },
        createStreamer: () => ({}),
      },
      (msg) => posted.push(msg)
    );

    await controller.handle({
      type: 'load',
      requestId: 1,
      device: 'wasm',
      dtype: 'q4',
      model: { id: 'm', revision: 'r' },
      generation: { maxNewTokens: 32, repetitionPenalty: 1.1, temperature: 0, topK: 1, enableThinking: false },
    });

    const p1 = controller.handle({ type: 'generate', requestId: 2, system: 's', question: 'q1' });
    const p2 = controller.handle({ type: 'generate', requestId: 3, system: 's', question: 'q2' });
    await Promise.resolve();
    expect(order).toEqual(['start-1']);
    releaseFirst();
    await Promise.all([p1, p2]);
    expect(order).toEqual(['start-1', 'end-1', 'start-2', 'end-2']);
  });

  it('clears pending slot when worker.postMessage throws', async () => {
    let shouldThrow = true;
    const worker = {
      onmessage: null as ((event: MessageEvent<WorkerToMain>) => void) | null,
      onerror: null as ((event: ErrorEvent) => void) | null,
      postMessage: vi.fn((msg: MainToWorker) => {
        if (shouldThrow) {
          shouldThrow = false;
          throw new Error('DataCloneError');
        }
        if (msg.type === 'generate') {
          queueMicrotask(() => {
            worker.onmessage?.({
              data: { type: 'done', requestId: msg.requestId, text: 'recovered' },
            } as MessageEvent<WorkerToMain>);
          });
        }
      }),
      terminate: vi.fn(),
    };

    const engine = createLocalEngine({
      model: { id: 'm', revision: 'r' },
      createWorker: () => worker as unknown as Worker,
    });

    await expect(
      engine.generate({ system: 's', question: 'q1', onToken: () => {} })
    ).rejects.toThrow('DataCloneError');
    // Slot must be free now so a retry succeeds
    await expect(
      engine.generate({ system: 's', question: 'q2', onToken: () => {} })
    ).resolves.toBe('recovered');
    engine.dispose();
  });
});

describe('Round-2 Low 1 & 2: strict boolean config validation + Object.hasOwn guards', () => {
  it('rejects string "false" for hybrid.enabled and fallback.enabled', () => {
    expect(() =>
      parseChatConfig({
        locales: { default: 'en', supported: ['en'] },
        retriever: { hybrid: { enabled: 'false' } },
      })
    ).toThrow(ConfigError);

    expect(() =>
      parseChatConfig({
        locales: { default: 'en', supported: ['en'] },
        retriever: { fallback: { enabled: 'true' } },
      })
    ).toThrow(ConfigError);
  });

  it('does not interpolate Object.prototype keys in prompt templates', () => {
    const prompt = buildSystemPrompt(
      {
        locales: { default: 'en', supported: ['en'] },
        prompt: { offTopicRule: 'Off-topic {refusal} {toString} {constructor}' },
      },
      'en',
      [makeChunk({ id: 'c1', text: 'hello' })],
      null
    );
    expect(prompt).toContain('{toString}');
    expect(prompt).toContain('{constructor}');
    expect(prompt).not.toContain('function toString');
  });

  it('ignores prototype properties in static embedding vectors and chunkVectors', () => {
    const model: StaticEmbeddingModel = {
      dim: 2,
      vectors: { alpha: [1, 0] },
      chunkVectors: {},
    };
    expect(embedText('toString constructor valueOf', model)).toBeNull();
    const map = buildChunkEmbeddings(
      [makeChunk({ id: 'toString', text: 'alpha' })],
      model
    );
    expect(map.get('toString')).toBeDefined();
  });
});
