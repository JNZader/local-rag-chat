// @vitest-environment happy-dom
import { act, createElement, type ReactElement } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import { copyOrtWasm } from '../src/browser/copy-ort-wasm.js';
import { ORT_ASYNCIFY_MJS, ORT_ASYNCIFY_WASM } from '../src/browser/ort.js';
import type { LocalEngine } from '../src/browser/contract.js';
import { resolveSmallModel } from '../src/browser/small-model.js';
import { createWorkerController, type TransformersLike } from '../src/browser/worker-core.js';
import { runBridge } from '../src/cli/commands.js';
import { checkCitationGrounding, filterUngroundedCitations } from '../src/core/citations.js';
import { ConfigError, parseChatConfig } from '../src/core/config.js';
import { createHybridRetriever, type StaticEmbeddingModel } from '../src/core/embeddings.js';
import { filterUngroundedLinks, type GroundedSource } from '../src/core/links.js';
import { createBm25Retriever } from '../src/core/retrieve.js';
import { createTokenizer } from '../src/core/text.js';
import type { ChatConfig, QaChunk, SmallModelManifest } from '../src/core/types.js';
import { type UseLocalQaConfig, useLocalQa } from '../src/react/use-local-qa.js';

type Api = ReturnType<typeof useLocalQa>;

beforeAll(() => {
  (globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
});

const BASE_CONFIG: ChatConfig = {
  locales: { default: 'en', supported: ['en', 'es'] },
  prompt: { refusal: { en: 'No evidence.', es: 'Sin evidencia.' } },
};

const K8S_CHUNK: QaChunk = {
  id: 'k8s-1',
  locale: 'en',
  kind: 'doc',
  slug: 'kubernetes',
  href: '/docs/kubernetes',
  title: 'Kubernetes Guide',
  heading: 'Pods',
  citation: 'Kubernetes Guide — Pods',
  text: 'Kubernetes orchestrates containers in pods and manages deployments across nodes.',
};

const K8S_CHUNK_ES: QaChunk = {
  id: 'k8s-es-1',
  locale: 'es',
  kind: 'doc',
  slug: 'kubernetes',
  href: '/es/docs/kubernetes',
  title: 'Guía de Kubernetes',
  heading: 'Pods',
  citation: 'Guía de Kubernetes — Pods',
  text: 'Kubernetes orquesta contenedores en pods y administra despliegues en nodos.',
};

const tmpDirs: string[] = [];
let root: Root | null = null;

afterEach(() => {
  if (root) act(() => root?.unmount());
  root = null;
  while (tmpDirs.length > 0) {
    const dir = tmpDirs.pop()!;
    rmSync(dir, { recursive: true, force: true });
  }
});

function mountHook(cfg: UseLocalQaConfig) {
  const latest: { api: Api | null } = { api: null };
  function Probe(): ReactElement | null {
    latest.api = useLocalQa(cfg);
    return null;
  }
  root = createRoot(document.createElement('div'));
  act(() => root?.render(createElement(Probe)));
  return { get api() { return latest.api as Api; } };
}

const flush = () => act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)); });

describe('Carbon audit regressions — High', () => {
  it('High #1: blocks CommonMark javascript:/data: XSS link bypasses and preserves balanced-paren URLs', () => {
    const sources: GroundedSource[] = [
      {
        href: '/docs/api(v2)',
        text: 'See /docs/api(v2) and /docs/(auth)/login for details.',
        citation: 'API',
        title: 'API',
        heading: null,
      },
    ];
    expect(filterUngroundedLinks('[here]( javascript:alert(1))', sources)).toBe('here');
    expect(filterUngroundedLinks('[here](javascript:alert(1) "hover")', sources)).toBe('here');
    expect(filterUngroundedLinks('[here](<javascript:alert(1)>)', sources)).toBe('here');
    expect(filterUngroundedLinks('[Start [1]](javascript:alert(1))', sources)).toBe('Start [1]');
    expect(filterUngroundedLinks('[click](data:text/html,<script>x</script>)', sources)).toBe('click');
    expect(filterUngroundedLinks('Visit [API](/docs/api(v2)) and [Login](/docs/(auth)/login).', sources)).toBe(
      'Visit [API](/docs/api(v2)) and [Login](/docs/(auth)/login).'
    );
  });

  it('High #2: attaches post-period citations (". [1]") to preceding sentence for grounding', () => {
    const badNum = checkCitationGrounding(
      'Bitcoin cost 999999 dollars on Mars yesterday. [1]',
      [K8S_CHUNK]
    );
    expect(badNum.groundingRate).toBe(0);
    expect(badNum.ungroundedSentences).toBe(1);
    expect(badNum.checks[0]?.reason).toBe('number-mismatch');

    const badLex = checkCitationGrounding(
      'Bitcoin traded on Mars yesterday. [1]',
      [K8S_CHUNK]
    );
    expect(badLex.groundingRate).toBe(0);
    expect(badLex.checks[0]?.reason).toBe('low-overlap');

    const good = checkCitationGrounding(
      'Kubernetes orchestrates containers in pods. [1]',
      [K8S_CHUNK]
    );
    expect(good.groundingRate).toBe(1);
  });

  it('High #3: hybrid currentTopicVec embeds only topicTokens without stopwords from query', () => {
    const embeddings: StaticEmbeddingModel = {
      dim: 2,
      vectors: {
        kubernetes: [1, 0],
        container: [1, 0],
        pod: [1, 0],
        what: [1, 0],
        about: [1, 0],
        work: [1, 0],
        how: [1, 0],
        does: [1, 0],
        and: [1, 0],
        bitcoin: [0, 1],
      },
    };
    const retriever = createHybridRetriever(BASE_CONFIG, embeddings, {
      minCosineScore: 0.3,
    });
    const r1 = retriever.retrieve('What about bitcoin?', [K8S_CHUNK], 'en', {
      priorQuery: 'Tell me about Kubernetes',
    });
    const r2 = retriever.retrieve('And how does bitcoin work?', [K8S_CHUNK], 'en', {
      priorQuery: 'Tell me about Kubernetes',
    });
    expect(r1.chunks).toEqual([]);
    expect(r2.chunks).toEqual([]);
  });
});

describe('Carbon audit regressions — Medium', () => {
  it('Medium #1: Spanish plural pronouns in follow-ups retrieve prior topic', () => {
    const retriever = createBm25Retriever(BASE_CONFIG);
    for (const q of [
      '¿Y ellos?',
      '¿Y ellas?',
      '¿Y estas?',
      'Contame más de ellos',
      '¿Y sobre ellas?',
    ]) {
      const res = retriever.retrieve(q, [K8S_CHUNK_ES], 'es', {
        priorQuery: '¿Qué es Kubernetes?',
      });
      expect(res.chunks.map((c) => c.id), `query: ${q}`).toEqual(['k8s-es-1']);
    }
  });

  it('Medium #2: useLocalQa.ask() race across toggle off/on does not clobber new generation', async () => {
    let rejectA!: (err: unknown) => void;
    let resolveB!: (value: string) => void;
    let engineCount = 0;
    const disposedEngines: number[] = [];

    const createEngine = vi.fn(async (): Promise<LocalEngine> => {
      engineCount += 1;
      const id = engineCount;
      return {
        load: vi.fn(async () => {}),
        generate: vi.fn(async ({ question }) => {
          if (id === 1 && question.includes('question A')) {
            return await new Promise<string>((_res, rej) => {
              rejectA = rej;
            });
          }
          if (id === 2 && question.includes('question B')) {
            return await new Promise<string>((res) => {
              resolveB = res;
            });
          }
          return 'unexpected';
        }),
        dispose: vi.fn(() => {
          disposedEngines.push(id);
        }),
      };
    });

    const hook = mountHook({
      chat: BASE_CONFIG,
      model: { id: 'org/model', dtype: 'q4' },
      loadChunks: () => [K8S_CHUNK],
      parsePath: () => ({ locale: 'en', preferSlug: null, kind: 'home' }),
      probe: async () => ({
        supported: true,
        device: 'wasm',
        dtype: 'q4',
        downloadLabel: '~200 MB',
      }),
      isCached: async () => true,
      createEngine,
    });

    await act(async () => hook.api.toggle());
    await flush();
    expect(hook.api.session.phase).toBe('ready');

    let promiseA!: Promise<'handled' | 'fallback'>;
    await act(async () => {
      promiseA = hook.api.ask('kubernetes question A', {
        locale: 'en',
        path: '/',
        priorQuery: null,
      });
    });
    await flush();

    // Toggle off (disposes engine 1), then toggle on (creates engine 2)
    await act(async () => hook.api.toggle());
    await act(async () => hook.api.toggle());
    await flush();
    expect(hook.api.session.phase).toBe('ready');
    expect(engineCount).toBe(2);

    // Start ask B on engine 2
    let promiseB!: Promise<'handled' | 'fallback'>;
    await act(async () => {
      promiseB = hook.api.ask('kubernetes question B', {
        locale: 'en',
        path: '/',
        priorQuery: null,
      });
    });
    await flush();

    // Stale A rejects -> must NOT dispose engine 2 or clear askingRef!
    await act(async () => {
      rejectA(new Error('late stale failure'));
      await promiseA;
    });
    expect(disposedEngines).toEqual([1]);
    expect(hook.api.session.phase).toBe('ready');

    // Concurrent ask C while B is still running must be ignored without touching engine 2
    const resC = await act(async () =>
      hook.api.ask('kubernetes question C', {
        locale: 'en',
        path: '/',
        priorQuery: null,
      })
    );
    expect(resC).toBe('handled');
    expect(disposedEngines).toEqual([1]);

    // Finish B cleanly
    await act(async () => {
      resolveB('Answer B');
      await promiseB;
    });
    expect(hook.api.pending).toBe(false);
    expect(disposedEngines).toEqual([1]);
  });

  it('Medium #4: config validates embeddingsPath string and bridge resolves override embeddingsPath', async () => {
    expect(() =>
      parseChatConfig({
        ...BASE_CONFIG,
        retriever: { hybrid: { embeddingsPath: 123 as unknown as string } },
      })
    ).toThrow(ConfigError);
    expect(() =>
      parseChatConfig({
        ...BASE_CONFIG,
        retriever: { hybrid: { embeddingsPath: '   ' } },
      })
    ).toThrow(ConfigError);

    const dir = mkdtempSync(join(tmpdir(), 'lrc-carbon-'));
    tmpDirs.push(dir);
    const configPath = join(dir, 'config.json');
    const corpusPath = join(dir, 'corpus.json');
    const embPath = join(dir, 'emb.json');
    writeFileSync(configPath, JSON.stringify(BASE_CONFIG));
    writeFileSync(corpusPath, JSON.stringify([K8S_CHUNK]));
    writeFileSync(
      embPath,
      JSON.stringify({
        dim: 2,
        vectors: { kubernetes: [1, 0], k8s: [1, 0], container: [1, 0] },
      })
    );

    const res = await runBridge(
      ['prepare', '--config', configPath, '--corpus', corpusPath],
      () =>
        JSON.stringify({
          items: [{ id: 'q1', query: 'k8s', locale: 'en' }],
          retrieverOverrides: {
            hybrid: { enabled: true, embeddingsPath: 'emb.json', minCosineScore: 0.2 },
          },
        })
    );
    expect(res.exitCode).toBe(0);
    const parsed = JSON.parse(res.stdout);
    expect(parsed.items[0].chunks.map((c: QaChunk) => c.id)).toEqual(['k8s-1']);
  });

  it('Medium #5 & #7: preserves code blocks/spans in links.ts and handles 4+ backtick / tilde fences', () => {
    const answerWithCode = [
      'Check `[/a-z]+` and [bad](https://evil.test).',
      '',
      '````md',
      '  indented [9] and [fake](https://evil.test) and [/regex]',
      '````',
      'Outside [9] and `inline [9]`.',
      '',
      '~~~js',
      'const re = [/a-z]+; // [9]',
      '~~~',
    ].join('\n');

    const filteredLinks = filterUngroundedLinks(answerWithCode, []);
    expect(filteredLinks).toContain('`[/a-z]+`');
    expect(filteredLinks).toContain('  indented [9] and [fake](https://evil.test) and [/regex]');
    expect(filteredLinks).toContain('const re = [/a-z]+; // [9]');
    expect(filteredLinks).not.toContain('[bad](https://evil.test)');

    const filteredCites = filterUngroundedCitations(answerWithCode, 1);
    expect(filteredCites).toContain('  indented [9] and [fake](https://evil.test) and [/regex]');
    expect(filteredCites).toContain('`inline [9]`');
    expect(filteredCites).toContain('const re = [/a-z]+; // [9]');
    expect(filteredCites).toContain('Outside and `inline [9]`.');
  });

  it('Medium #8: fallback.enabled: false disables typo and prefix matching', () => {
    const retriever = createBm25Retriever({
      ...BASE_CONFIG,
      retriever: { fallback: { enabled: false } },
    });
    expect(retriever.retrieve('kubernetez', [K8S_CHUNK], 'en').chunks).toEqual([]);
    expect(retriever.retrieve('kubernet', [K8S_CHUNK], 'en').chunks).toEqual([]);
  });

  it('Medium #10: resolveSmallModel and useLocalQa wire manifest.variants', async () => {
    const manifest: SmallModelManifest = {
      id: 'org/model-ONNX',
      revision: 'main-rev',
      dtype: 'auto',
      baseModel: 'base/model',
      publishedAt: '2026-12-01T00:00:00Z',
      variants: {
        q4: { revision: 'rev-q4', downloadLabel: '~180 MB (q4)' },
      },
    };
    const resolved = resolveSmallModel(manifest);
    expect(resolved.variants).toEqual(manifest.variants);

    const capturedOptions: Array<{ revision?: string }> = [];
    const hook = mountHook({
      chat: BASE_CONFIG,
      model: resolved,
      loadChunks: () => [K8S_CHUNK],
      parsePath: () => ({ locale: 'en', preferSlug: null, kind: 'home' }),
      probe: async () => ({
        supported: true,
        device: 'webgpu',
        dtype: 'q4f16',
        downloadLabel: '~350 MB',
      }),
      isCached: async () => false,
      createEngine: async (opts) => {
        capturedOptions.push({ revision: opts.model.revision });
        return { load: async () => {}, generate: async () => 'ok', dispose: () => {} };
      },
    });

    await act(async () => hook.api.toggle());
    await flush();
    expect(hook.api.session.phase).toBe('confirm');
    expect(hook.api.session.dtype).toBe('q4');
    expect(hook.api.session.downloadLabel).toBe('~180 MB (q4)');

    await act(async () => hook.api.confirm());
    await flush();
    expect(capturedOptions[0]?.revision).toBe('rev-q4');
  });
});

describe('Carbon audit regressions — Low', () => {
  it('Low #1: Unicode-aware tokenization preserves Straße and non-Latin scripts', () => {
    const tok = createTokenizer();
    expect(tok.tokenize('Straße')).toEqual(['straße']);
    expect(tok.tokenize('Привет мир')).toEqual(['привет', 'мир']);
  });

  it('Low #2: worker-core sets do_sample=false when temperature is 0', async () => {
    const calls: Array<Record<string, unknown>> = [];
    const fakePipe = Object.assign(
      async (_msgs: unknown, opts: Record<string, unknown>) => {
        calls.push(opts);
        return [{ generated_text: [{ role: 'assistant', content: 'ok' }] }];
      },
      { tokenizer: {} }
    );
    const lib: TransformersLike = {
      env: {
        allowLocalModels: false,
        allowRemoteModels: true,
        useBrowserCache: true,
        backends: { onnx: {} },
      },
      pipeline: async () => fakePipe,
      createStreamer: () => ({}),
    };
    const ctrl = createWorkerController(lib, () => {});
    await ctrl.handle({
      type: 'load',
      device: 'wasm',
      dtype: 'q4',
      model: { id: 'm' },
      generation: {
        maxNewTokens: 32,
        temperature: 0,
        topK: 10,
        repetitionPenalty: 1.1,
        enableThinking: false,
      },
    });
    await ctrl.handle({ type: 'generate', system: 'sys', question: 'hi' });
    expect(calls[0]?.do_sample).toBe(false);
    expect(calls[0]?.temperature).toBeUndefined();
  });

  it('Low #6: copyOrtWasm honors absolute outDir', () => {
    const fakeRoot = mkdtempSync(join(tmpdir(), 'lrc-ort-root-'));
    const absOut = mkdtempSync(join(tmpdir(), 'lrc-ort-abs-'));
    tmpDirs.push(fakeRoot, absOut);
    writeFileSync(join(fakeRoot, 'package.json'), '{"name":"consumer"}');
    const pkg = join(fakeRoot, 'node_modules', 'onnxruntime-web');
    mkdirSync(join(pkg, 'dist'), { recursive: true });
    writeFileSync(
      join(pkg, 'package.json'),
      JSON.stringify({ name: 'onnxruntime-web', version: '0.0.0', exports: { './webgpu': './dist/ort.webgpu.min.js' } })
    );
    writeFileSync(join(pkg, 'dist', 'ort.webgpu.min.js'), '');
    for (const name of [ORT_ASYNCIFY_MJS, ORT_ASYNCIFY_WASM]) {
      writeFileSync(join(pkg, 'dist', name), `content-${name}`);
    }
    const written = copyOrtWasm({ root: fakeRoot, outDir: absOut });
    expect(written).toHaveLength(2);
    for (const file of written) {
      expect(file.startsWith(absOut)).toBe(true);
    }
  });

  it('Low #7: retrieve() is prototype-safe for locale="constructor"', () => {
    const retriever = createBm25Retriever(BASE_CONFIG);
    const res = retriever.retrieve('kubernetes', [K8S_CHUNK], 'constructor');
    expect(res.chunks).toEqual([]);
  });
});
